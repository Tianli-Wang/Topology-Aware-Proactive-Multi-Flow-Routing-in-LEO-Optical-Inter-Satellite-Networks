"""配置驱动的双态场景（均匀场景 A / 热点+异构瓶颈带宽场景 B）统一评测、零样本摸底与成本拆解脚本。

支持三个阶段（通过 `--config` 自动适配场景 A 或场景 B）：
1. `--stage probe`：零样本摸底与基线分级验证，运行四级工程基线：
   - `reactive_sp`（无星历前瞻反应式）
   - `btrdr_reactive`（有前瞻但无主动预切）
   - `btrdr_rand`（强域内前瞻基线）
   - `btrdr_bw_greedy`（瓶颈带宽与传输时长感知贪心强基线）
   以及任意 `--zero-shot-ckpt name=path`（如均质场景训练好的旧检查点），
   输出完整的成本分项、有效瓶颈速率 `EffRate(Mbps)` 与大象流/老鼠流分群完成时长；
2. `--stage val`：在验证种子 `301-305` 上挑出各训练臂最优检查点；
3. `--stage test` / `--stage all`：在 20 个盲测种子 `1101-1120` 上完成双口径评估、配对检验与同伴消融对照。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from eval_purerl_v3 import (
    _load_clean_eval_raw,
    _paired_stats,
    _select_arm_ckpts,
    _summary_by_method,
    _verify_eval_integrity,
)
from eval_purerl_v4 import decompose_summary_row
from leo_routing.experiment.phase3 import evaluate_methods_parallel, write_eval_outputs


def decompose_hetbw_row(row: dict, *, until_s: float = 600.0) -> dict:
    """在标准成本拆解基础上追加异构带宽场景关心的并发流数、有效速率与大小象流完成时间。"""
    base = decompose_summary_row(row, until_s=until_s)
    eff_bps = row.get("mean_effective_rate_bps_mean")
    eleph_s = row.get("elephant_mean_completion_seconds_mean")
    mice_s = row.get("mice_mean_completion_seconds_mean")
    base.update(
        {
            "mean_k_flows": float(row.get("mean_k_flows_mean") or 0.0),
            "mean_effective_rate_mbps": float(eff_bps) / 1e6 if eff_bps is not None else None,
            "elephant_completions": float(row.get("elephant_completions_mean") or 0.0),
            "mice_completions": float(row.get("mice_completions_mean") or 0.0),
            "elephant_mean_completion_s": float(eleph_s) if eleph_s is not None else None,
            "mice_mean_completion_s": float(mice_s) if mice_s is not None else None,
        }
    )
    return base


def print_hetbw_table(title: str, rows: list[dict]) -> None:
    """以紧凑对照表打印场景 B/A 全部核心指标与成本分项。"""
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"{'Method':<22} | {'Total/s':>8} | {'Wait/s':>7} | {'2*Intr/s':>8} | "
        f"{'LatBase/s':>9} | {'MeanK':>6} | {'Comp%':>6} | {'EffMbps':>7} | "
        f"{'Eleph(s)':>8} | {'Mice(s)':>7} | {'Timely':>7} | {'PAT':>7} | {'E2E(ms)':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in rows:
        eff_str = f"{r['mean_effective_rate_mbps']:7.3f}" if r["mean_effective_rate_mbps"] is not None else "    N/A"
        el_str = f"{r['elephant_mean_completion_s']:8.2f}" if r["elephant_mean_completion_s"] is not None else "     N/A"
        mi_str = f"{r['mice_mean_completion_s']:7.2f}" if r["mice_mean_completion_s"] is not None else "    N/A"
        e2e_str = f"{r['mean_end_to_end_ms']:7.2f}" if r["mean_end_to_end_ms"] is not None else "    N/A"
        print(
            f"{r['method']:<22} | {r['total_cost_per_s']:8.3f} | {r['waiting_cost_per_s']:7.3f} | "
            f"{r['interruption_cost_per_s']:8.3f} | {r['latency_cost_per_s']:9.3f} | "
            f"{r['mean_k_flows']:6.1f} | {r['completion_rate']*100:5.1f}% | {eff_str} | "
            f"{el_str} | {mi_str} | {r['proactive_timely_ready_rate']*100:6.1f}% | "
            f"{r['pat_starts']:7.1f} | {e2e_str}",
            flush=True,
        )


def _parse_kv_specs(items: list[str] | None) -> dict[str, Path]:
    """解析 `alias=path` 格式的模型或目录参数列表。"""
    parsed: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"参数必须采用 name=path 格式：{item!r}")
        name, raw_p = item.split("=", 1)
        name = name.strip()
        p = Path(raw_p.strip())
        if not name:
            raise ValueError(f"别名不能为空：{item!r}")
        if not p.exists():
            raise FileNotFoundError(f"找不到路径 ({name})：{p}")
        parsed[name] = p
    return parsed


def _make_baseline_methods(order_seed: int, *, deterministic: bool = True) -> dict[str, dict]:
    """构造场景 B/A 通用四级非学习工程对比基线。"""
    del deterministic
    return {
        "reactive_sp": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": False,
            "proactive_trigger_s": 0.0,
            "bw_greedy": False,
        },
        "btrdr_reactive": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 0.0,
            "bw_greedy": False,
        },
        "btrdr_rand": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
            "bw_greedy": False,
        },
        "btrdr_bw_greedy": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
            "bw_greedy": True,
        },
    }


def _decomposed_rows(summary_rows, *, until_s: float) -> list[dict]:
    rows = list(summary_rows.values()) if isinstance(summary_rows, dict) else list(summary_rows)
    return [decompose_hetbw_row(r, until_s=until_s) for r in rows]


def run_probe_stage(args) -> dict:
    """阶段 0：零样本与四级基线摸底（验证场景负载健康度、瓶颈速率分化及旧模型零样本泛化表现）。"""
    order_seed = int(args.order_seeds[0])
    raw_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods = _make_baseline_methods(order_seed)
    zero_shots = _parse_kv_specs(args.zero_shot_ckpt)
    for name, ckpt_path in zero_shots.items():
        methods[name] = {
            "kind": "checkpoint",
            "path": str(ckpt_path),
            "deterministic": True,
            "order_seed": order_seed,
        }

    print(f"[hetbw_probe] 运行 {len(args.test_seeds)} 种子零样本与四级基线摸底 ({list(methods)})...", flush=True)
    rep = evaluate_methods_parallel(
        raw_clean,
        methods,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep, float(args.until))
    write_eval_outputs(rep, args.output_dir / "probe_eval")

    rows = _decomposed_rows(rep["summary"], until_s=float(args.until))
    print_hetbw_table(
        f"零样本与四级基线摸底 ({len(args.test_seeds)} 种子, {args.until:g}s)", rows
    )

    paired = {
        "btrdr_bw_greedy_vs_btrdr_rand": _paired_stats(rep["runs"], "btrdr_bw_greedy", "btrdr_rand"),
        "btrdr_rand_vs_reactive_sp": _paired_stats(rep["runs"], "btrdr_rand", "reactive_sp"),
        "btrdr_bw_greedy_vs_reactive_sp": _paired_stats(rep["runs"], "btrdr_bw_greedy", "reactive_sp"),
    }
    for zs_name in zero_shots:
        paired[f"{zs_name}_vs_btrdr_rand"] = _paired_stats(rep["runs"], zs_name, "btrdr_rand")
        paired[f"{zs_name}_vs_btrdr_bw_greedy"] = _paired_stats(rep["runs"], zs_name, "btrdr_bw_greedy")

    report = {
        "config": str(args.config),
        "has_hetbw": bool((raw_clean.get("environment") or {}).get("link_bandwidth_profile") is not None),
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "paired_arrivals_verified": rep["paired_arrivals_verified"],
        "complete_seeds": rep["complete_seeds"],
        "truncated_seeds": rep["truncated_seeds"],
        "total_invalid": rep["total_invalid"],
        "summary": rep["summary"],
        "decomposed": rows,
        "paired_comparisons": paired,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "probe_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[hetbw_probe] 报告已写入：{out_file}", flush=True)
    return report


def run_val_stage(args) -> dict:
    """阶段一：在验证种子上为指定的实验臂挑选最佳检查点（无稳态掩码臂按温和切换成本选点，有稳态掩码臂按纯零切换成本选点）。"""
    t1_dirs = _parse_kv_specs(args.t1_dir)
    t2_dirs = _parse_kv_specs(args.t2_dir)
    best_by_arm: dict[str, dict] = {}

    if t1_dirs:
        raw_t1 = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
        methods_t1: dict[str, dict] = {}
        paths_t1: dict[str, str] = {}
        t1_arms: dict[str, tuple[list[str], str]] = {}
        for arm_name, arm_dir in t1_dirs.items():
            spec = _select_arm_ckpts(arm_dir, arm_name, tuple(args.t1_checkpoints))
            if spec is None:
                continue
            m_dict, p_dict, tags, final_p = spec
            methods_t1.update(m_dict)
            paths_t1.update(p_dict)
            t1_arms[arm_name] = (tags, final_p)
        if methods_t1:
            print(f"[val_t1] 验证挑选轨道 1 实验臂：{list(methods_t1)}...", flush=True)
            rep_t1 = evaluate_methods_parallel(
                raw_t1,
                methods_t1,
                args.val_seeds,
                until_s=float(args.until),
                max_steps=int(args.max_steps),
                order_seeds=list(args.order_seeds),
                num_workers=int(args.workers),
                compute_delay_mode="none",
                show_progress=True,
            )
            _verify_eval_integrity(rep_t1, float(args.until))
            write_eval_outputs(rep_t1, args.output_dir / "val_eval_t1")
            smap_t1 = _summary_by_method(rep_t1["summary"])
            for arm_name, (tags, final_p) in t1_arms.items():
                best_tag = min(tags, key=lambda t: float(smap_t1[t]["cost_per_physical_second_mean"]))
                best_by_arm[arm_name] = {
                    "regime": "t1_masked",
                    "best_tag": best_tag,
                    "best_path": paths_t1[best_tag],
                    "best_val_cost": float(smap_t1[best_tag]["cost_per_physical_second_mean"]),
                    "final_path": final_p,
                    "all_tags": tags,
                }

    if t2_dirs:
        raw_t2 = _load_clean_eval_raw(
            args.config, switch_weight=float(args.switch_weight), exempt_proactive_s=10.0
        )
        methods_t2: dict[str, dict] = {}
        paths_t2: dict[str, str] = {}
        t2_arms: dict[str, tuple[list[str], str]] = {}
        for arm_name, arm_dir in t2_dirs.items():
            spec = _select_arm_ckpts(arm_dir, arm_name, tuple(args.t2_checkpoints))
            if spec is None:
                continue
            m_dict, p_dict, tags, final_p = spec
            methods_t2.update(m_dict)
            paths_t2.update(p_dict)
            t2_arms[arm_name] = (tags, final_p)
        if methods_t2:
            print(f"[val_t2] 验证挑选轨道 2 实验臂：{list(methods_t2)}...", flush=True)
            rep_t2 = evaluate_methods_parallel(
                raw_t2,
                methods_t2,
                args.val_seeds,
                until_s=float(args.until),
                max_steps=int(args.max_steps),
                order_seeds=list(args.order_seeds),
                num_workers=int(args.workers),
                compute_delay_mode="none",
                show_progress=True,
            )
            _verify_eval_integrity(rep_t2, float(args.until))
            write_eval_outputs(rep_t2, args.output_dir / "val_eval_t2")
            smap_t2 = _summary_by_method(rep_t2["summary"])
            for arm_name, (tags, final_p) in t2_arms.items():
                best_tag = min(tags, key=lambda t: float(smap_t2[t]["cost_per_physical_second_mean"]))
                best_by_arm[arm_name] = {
                    "regime": "t2_hier",
                    "best_tag": best_tag,
                    "best_path": paths_t2[best_tag],
                    "best_val_cost": float(smap_t2[best_tag]["cost_per_physical_second_mean"]),
                    "final_path": final_p,
                    "all_tags": tags,
                }

    selection = {
        "config": str(args.config),
        "val_seeds": list(args.val_seeds),
        "switch_weight_t2": float(args.switch_weight),
        "best_by_arm": best_by_arm,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sel_file = args.output_dir / "val_selection.json"
    sel_file.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[val] 已保存挑点结果：{sel_file}", flush=True)
    return selection


def run_test_stage(args, selection: dict | None = None) -> dict:
    """阶段二：在 20 个盲测种子上评估工程基线、零样本旧模型与新训练策略/消融对照。"""
    if selection is None:
        sel_file = args.output_dir / "val_selection.json"
        if not sel_file.exists():
            raise FileNotFoundError(f"请先运行 --stage val 生成 {sel_file}")
        selection = json.loads(sel_file.read_text(encoding="utf-8"))

    order_seed = int(args.order_seeds[0])
    best_by_arm = selection["best_by_arm"]
    methods = _make_baseline_methods(order_seed)
    for name, ckpt_path in _parse_kv_specs(args.zero_shot_ckpt).items():
        methods[name] = {
            "kind": "checkpoint",
            "path": str(ckpt_path),
            "deterministic": True,
            "order_seed": order_seed,
        }
    for arm_name, info in best_by_arm.items():
        methods[arm_name] = {
            "kind": "checkpoint",
            "path": info["best_path"],
            "deterministic": True,
            "order_seed": order_seed,
        }

    # 默认在统一干净 QoS 口径（switch=0）上横向比较全部方法
    raw_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    print(f"[test] 20 种子盲测干净 QoS 口径 ({list(methods)})...", flush=True)
    rep_clean = evaluate_methods_parallel(
        raw_clean,
        methods,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep_clean, float(args.until))
    write_eval_outputs(rep_clean, args.output_dir / "test_eval_clean")

    rows_clean = _decomposed_rows(rep_clean["summary"], until_s=float(args.until))
    print_hetbw_table(f"20 种子盲测结果 ({len(args.test_seeds)} 种子, {args.until:g}s)", rows_clean)

    paired = {
        "btrdr_bw_greedy_vs_btrdr_rand": _paired_stats(rep_clean["runs"], "btrdr_bw_greedy", "btrdr_rand"),
    }
    for m_name in methods:
        if m_name in ("reactive_sp", "btrdr_reactive", "btrdr_rand", "btrdr_bw_greedy"):
            continue
        paired[f"{m_name}_vs_btrdr_rand"] = _paired_stats(rep_clean["runs"], m_name, "btrdr_rand")
        paired[f"{m_name}_vs_btrdr_bw_greedy"] = _paired_stats(rep_clean["runs"], m_name, "btrdr_bw_greedy")

    report = {
        "config": str(args.config),
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "paired_arrivals_verified": rep_clean["paired_arrivals_verified"],
        "total_invalid": rep_clean["total_invalid"],
        "selected_checkpoints": best_by_arm,
        "summary": rep_clean["summary"],
        "decomposed": rows_clean,
        "paired_comparisons": paired,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "hetbw_eval_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[test] 总结报告已写入：{out_file}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="配置驱动的场景 A/B 摸底验证与盲测评估工具")
    parser.add_argument("--stage", choices=("probe", "val", "test", "all"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=7200)
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(1101, 1121)))
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--t1-dir", action="append", default=[], help="轨道 1 实验目录，格式 name=dir")
    parser.add_argument("--t2-dir", action="append", default=[], help="轨道 2 实验目录，格式 name=dir")
    parser.add_argument("--t1-checkpoints", type=int, nargs="+", default=[100, 140])
    parser.add_argument("--t2-checkpoints", type=int, nargs="+", default=[80, 120])
    parser.add_argument("--zero-shot-ckpt", action="append", default=[], help="零样本旧检查点，格式 name=checkpoint.pt")
    args = parser.parse_args(argv)

    if args.stage == "probe":
        run_probe_stage(args)
    elif args.stage == "val":
        run_val_stage(args)
    elif args.stage == "test":
        run_test_stage(args)
    else:
        sel = run_val_stage(args)
        run_test_stage(args, sel)


if __name__ == "__main__":
    main(sys.argv[1:])
