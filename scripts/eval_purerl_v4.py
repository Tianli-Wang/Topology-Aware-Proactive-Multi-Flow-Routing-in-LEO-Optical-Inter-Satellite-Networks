"""纯 RL v4 梯度基线对照、成本分项拆解与双轨统一验证盲测脚本。

核心能力：
1. --stage baselines（建议 1 立即验证）：在 20 盲测种子 (1101–1120) 上运行三级工程基线梯度：
   - reactive_sp（无星历前瞻反应式最短路：use_lookahead=False, proactive_trigger_s=0.0）
   - btrdr_reactive（有前瞻但无主动预切换：use_lookahead=True, proactive_trigger_s=0.0）
   - btrdr_rand（强域内基线：use_lookahead=True, proactive_trigger_s=5.0）
   并自动结合已有 v3 报告输出分项拆解（光速与转发底板 vs 等待+2×中断净拥塞成本）；
2. --stage val / --stage test / --stage all：完成纯 RL v4 双轨双种子验证挑点、
   双口径 20 种子盲测（含成本分项拆解）与 22 个竞争态评分。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from eval_purerl_v3 import (
    _ckpt_path,
    _load_clean_eval_raw,
    _paired_stats,
    _select_arm_ckpts,
    _summary_by_method,
    _verify_eval_integrity,
    score_learn_key_v3,
)
import counterfactual_replay as cf
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.experiment.phase3 import evaluate_methods_parallel, write_eval_outputs
from leo_routing.learning.graph import has_cpp_graph
from leo_routing.learning.hetero_model import has_cpp_r3_actor
from leo_routing.learning.trainer import load_policy


def decompose_summary_row(row: dict, *, until_s: float = 600.0) -> dict:
    """将评估均值行拆解为“光速时延底板”与“可优化等待/中断净拥塞成本”。

    物理定义严格对齐 environment.py 成本积分口径：
    - 等待成本/s = waiting_flow_seconds_mean / until_s * 1.0
    - 中断成本/s = interruption_flow_seconds_mean / until_s * 2.0
    - 净拥塞+中断成本/s = 等待成本/s + 中断成本/s
    - 传播与中继时延成本/s = qos_cost_per_physical_second_mean - 净拥塞+中断成本/s
    """
    t = max(1e-9, float(until_s))
    total_per_s = float(row["cost_per_physical_second_mean"])
    qos_per_s = float(row.get("qos_cost_per_physical_second_mean", total_per_s))
    wait_s = float(row["waiting_flow_seconds_mean"])
    intr_s = float(row["interruption_flow_seconds_mean"])
    wait_cost_per_s = wait_s / t
    intr_cost_per_s = 2.0 * intr_s / t
    net_congestion_per_s = wait_cost_per_s + intr_cost_per_s
    latency_cost_per_s = qos_per_s - net_congestion_per_s
    switch_cost_per_s = float(row.get("switch_cost_mean", 0.0)) / t
    e2e_s = row.get("mean_end_to_end_seconds_mean")
    prop_s = row.get("mean_propagation_seconds_mean")
    comp_s = row.get("mean_completion_seconds_mean")
    return {
        "method": str(row["method"]),
        "total_cost_per_s": total_per_s,
        "total_cost_std_per_s": float(row.get("cost_per_physical_second_std", 0.0)),
        "qos_cost_per_s": qos_per_s,
        "waiting_cost_per_s": wait_cost_per_s,
        "interruption_cost_per_s": intr_cost_per_s,
        "net_congestion_cost_per_s": net_congestion_per_s,
        "latency_cost_per_s": latency_cost_per_s,
        "switch_cost_per_s": switch_cost_per_s,
        "waiting_flow_s": wait_s,
        "interruption_flow_s": intr_s,
        "completion_rate": float(row.get("completion_rate_mean") or 0.0),
        "switches": float(row.get("switches_mean") or 0.0),
        "pat_starts": float(row.get("pat_starts_mean") or 0.0),
        "isl_starts": float(row.get("isl_starts_mean") or 0.0),
        "tx_utilization": float(row.get("tx_utilization_mean") or 0.0),
        "proactive_timely_ready_rate": float(row.get("proactive_timely_ready_rate_mean") or 0.0),
        "mean_end_to_end_ms": float(e2e_s) * 1000.0 if e2e_s is not None else None,
        "mean_propagation_ms": float(prop_s) * 1000.0 if prop_s is not None else None,
        "mean_completion_s": float(comp_s) if comp_s is not None else None,
    }


def _print_decomposed_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"{'Method':<22} | {'Total/s':>8} | {'Wait/s':>7} | {'2*Intr/s':>8} | "
        f"{'NetCong/s':>9} | {'LatBase/s':>9} | {'Intr(s)':>8} | {'Timely':>7} | {'PAT':>7} | {'E2E(ms)':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in rows:
        e2e_str = f"{r['mean_end_to_end_ms']:7.2f}" if r["mean_end_to_end_ms"] is not None else "    N/A"
        print(
            f"{r['method']:<22} | {r['total_cost_per_s']:8.3f} | {r['waiting_cost_per_s']:7.3f} | "
            f"{r['interruption_cost_per_s']:8.3f} | {r['net_congestion_cost_per_s']:9.3f} | "
            f"{r['latency_cost_per_s']:9.3f} | {r['interruption_flow_s']:8.1f} | "
            f"{r['proactive_timely_ready_rate']*100:6.1f}% | {r['pat_starts']:7.1f} | {e2e_str}",
            flush=True,
        )


def _decomposed_list(summary_rows, *, until_s: float) -> list[dict]:
    rows = list(summary_rows.values()) if isinstance(summary_rows, dict) else list(summary_rows)
    return [decompose_summary_row(r, until_s=until_s) for r in rows]


def run_baselines_stage(args) -> dict:
    """建议 1：在 20 盲测种子上评估三级梯度工程基线，并关联纯 RL v3 分项拆解。"""
    order_seed = int(args.order_seeds[0])
    raw_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_grad = {
        "reactive_sp": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": False,
            "proactive_trigger_s": 0.0,
        },
        "btrdr_reactive": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 0.0,
        },
        "btrdr_rand": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
        },
    }
    print(f"[baselines] 20 种子三级梯度基线盲测 ({list(methods_grad)})...", flush=True)
    rep = evaluate_methods_parallel(
        raw_clean,
        methods_grad,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep, float(args.until))
    write_eval_outputs(rep, args.output_dir / "gradient_baselines")

    paired = {
        "btrdr_rand_vs_reactive_sp": _paired_stats(rep["runs"], "btrdr_rand", "reactive_sp"),
        "btrdr_rand_vs_btrdr_reactive": _paired_stats(rep["runs"], "btrdr_rand", "btrdr_reactive"),
        "btrdr_reactive_vs_reactive_sp": _paired_stats(rep["runs"], "btrdr_reactive", "reactive_sp"),
    }
    decomposed_grad = _decomposed_list(rep["summary"], until_s=float(args.until))
    _print_decomposed_table("三级工程基线成本分项拆解 (20种子, 600s)", decomposed_grad)

    v3_ref_decomposed: dict[str, list[dict]] = {}
    if args.v3_report is not None and args.v3_report.exists():
        v3_data = json.loads(args.v3_report.read_text(encoding="utf-8"))
        for key, label in (
            ("table_a_low_switch", "已有 Pure-RL v3 表 A 成本分项拆解"),
            ("table_b_gentle_switch", "已有 Pure-RL v3 表 B 成本分项拆解"),
        ):
            if key in v3_data:
                rows_dec = _decomposed_list(
                    v3_data[key]["summary"], until_s=float(v3_data.get("until_s", args.until))
                )
                v3_ref_decomposed[key] = rows_dec
                _print_decomposed_table(label, rows_dec)

    out = {
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "paired_arrivals_verified": rep["paired_arrivals_verified"],
        "total_invalid": rep["total_invalid"],
        "gradient_baselines_summary": rep["summary"],
        "gradient_baselines_decomposed": decomposed_grad,
        "gradient_paired_comparisons": paired,
        "v3_reference_decomposed": v3_ref_decomposed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "baselines_decomposition_report.json"
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[baselines] 已写入：{out_file}", flush=True)
    return out


def run_val_stage(args) -> dict:
    """阶段一：在独立验证种子 301–305 上为轨道 1 v4 与轨道 2 v4 挑选最优检查点。"""
    t1_steps = tuple(args.t1_checkpoints)
    t2_steps = tuple(args.t2_checkpoints)

    raw_a = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_a: dict[str, dict] = {}
    paths_a: dict[str, str] = {}
    t1_arms: dict[str, tuple[list[str], str]] = {}

    for arm_prefix, arm_dir in (("t1_v4_s7", args.t1_s7_dir), ("t1_v4_s17", args.t1_s17_dir)):
        spec = _select_arm_ckpts(arm_dir, arm_prefix, t1_steps)
        if spec is None:
            continue
        m_dict, p_dict, tags, final_p = spec
        methods_a.update(m_dict)
        paths_a.update(p_dict)
        t1_arms[arm_prefix] = (tags, final_p)

    best_by_arm: dict[str, dict] = {}
    val_summary_a: list[dict] = []
    if methods_a:
        print(f"[1/2] 轨道 1 v4 验证集挑点 ({list(methods_a)})...", flush=True)
        rep_a = evaluate_methods_parallel(
            raw_a,
            methods_a,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_a, float(args.until))
        write_eval_outputs(rep_a, args.output_dir / "val_eval_track1")
        val_summary_a = rep_a["summary"]
        smap_a = _summary_by_method(val_summary_a)
        for arm_prefix, (tags, final_p) in t1_arms.items():
            best_tag = min(tags, key=lambda t: float(smap_a[t]["cost_per_physical_second_mean"]))
            best_by_arm[arm_prefix] = {
                "regime": "low_switch_masked",
                "best_tag": best_tag,
                "best_path": paths_a[best_tag],
                "best_val_cost": float(smap_a[best_tag]["cost_per_physical_second_mean"]),
                "final_path": final_p,
                "all_tags": tags,
            }

    raw_b = _load_clean_eval_raw(
        args.config, switch_weight=float(args.switch_weight), exempt_proactive_s=10.0
    )
    methods_b: dict[str, dict] = {}
    paths_b: dict[str, str] = {}
    t2_arms: dict[str, tuple[list[str], str]] = {}
    for arm_prefix, arm_dir in (("t2_v4_hier_s7", args.t2_s7_dir), ("t2_v4_hier_s17", args.t2_s17_dir)):
        spec = _select_arm_ckpts(arm_dir, arm_prefix, t2_steps)
        if spec is None:
            continue
        m_dict, p_dict, tags, final_p = spec
        methods_b.update(m_dict)
        paths_b.update(p_dict)
        t2_arms[arm_prefix] = (tags, final_p)

    val_summary_b: list[dict] = []
    if methods_b:
        print(
            f"[2/2] 轨道 2 v4 验证集挑点 ({list(methods_b)}, sw={args.switch_weight}, 两阶段分层解码)...",
            flush=True,
        )
        rep_b = evaluate_methods_parallel(
            raw_b,
            methods_b,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_b, float(args.until))
        write_eval_outputs(rep_b, args.output_dir / "val_eval_track2")
        val_summary_b = rep_b["summary"]
        smap_b = _summary_by_method(val_summary_b)
        for arm_prefix, (tags, final_p) in t2_arms.items():
            best_tag = min(tags, key=lambda t: float(smap_b[t]["cost_per_physical_second_mean"]))
            best_by_arm[arm_prefix] = {
                "regime": f"gentle_switch_{args.switch_weight}_two_stage_decode",
                "best_tag": best_tag,
                "best_path": paths_b[best_tag],
                "best_val_cost": float(smap_b[best_tag]["cost_per_physical_second_mean"]),
                "final_path": final_p,
                "all_tags": tags,
            }

    sel = {
        "val_seeds": list(args.val_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "switch_weight_table_b": float(args.switch_weight),
        "bc_path": str(args.bc),
        "base_path": str(args.base_ckpt),
        "t1_v3_best_path": str(args.t1_v3_best) if args.t1_v3_best else None,
        "t2_v3_best_path": str(args.t2_v3_best) if args.t2_v3_best else None,
        "best_by_arm": best_by_arm,
        "val_summary_track1": val_summary_a,
        "val_summary_track2": val_summary_b,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "val_selection.json").write_text(
        json.dumps(sel, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(sel, ensure_ascii=False, indent=2), flush=True)
    return sel


def run_test_stage(args) -> dict:
    """阶段二：在 20 盲测种子 (1101–1120) 上运行三级梯度基线 + 纯 RL v4 双口径主对照 + 22 竞争态评分。"""
    sel = json.loads(args.val_selection.read_text(encoding="utf-8"))
    best_by_arm = sel["best_by_arm"]
    bc_path = str(sel["bc_path"])
    base_path = str(sel["base_path"])
    t1_v3_best = sel.get("t1_v3_best_path")
    t2_v3_best = sel.get("t2_v3_best_path")
    switch_w = float(sel.get("switch_weight_table_b", args.switch_weight))
    order_seed = int(args.order_seeds[0])

    probe_paths: dict[str, str] = {"bc": bc_path, "base_50": base_path}
    if t1_v3_best:
        probe_paths["t1_v3_s17_best"] = str(t1_v3_best)
    if t2_v3_best:
        probe_paths["t2_v3_hier_best"] = str(t2_v3_best)
    for arm_key, info in best_by_arm.items():
        probe_paths[f"{arm_key}_best"] = str(info["best_path"])
        if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
            probe_paths[f"{arm_key}_final"] = str(info["final_path"])

    # ==================== 表 A：统一低切换掩码口径 (含三级工程基线对照) ====================
    raw_a = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_a: dict[str, dict] = {
        "reactive_sp": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": False,
            "proactive_trigger_s": 0.0,
        },
        "btrdr_reactive": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 0.0,
        },
        "btrdr_rand": {
            "kind": "btrdr_rand",
            "order_seed": order_seed,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
        },
        "bc_masked": {"kind": "checkpoint", "path": bc_path, "safe_keep_min_life_s": 10.0},
        "base_50_masked": {"kind": "checkpoint", "path": base_path, "safe_keep_min_life_s": 10.0},
    }
    if t1_v3_best:
        methods_a["t1_v3_s17_best"] = {
            "kind": "checkpoint",
            "path": str(t1_v3_best),
            "safe_keep_min_life_s": 10.0,
        }
    for arm_key in ("t1_v4_s7", "t1_v4_s17"):
        if arm_key in best_by_arm:
            info = best_by_arm[arm_key]
            methods_a[f"{arm_key}_best"] = {
                "kind": "checkpoint",
                "path": str(info["best_path"]),
                "safe_keep_min_life_s": 10.0,
            }
            if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
                methods_a[f"{arm_key}_final"] = {
                    "kind": "checkpoint",
                    "path": str(info["final_path"]),
                    "safe_keep_min_life_s": 10.0,
                }

    print(f"[1/3] 表 A 统一低切换口径 20 种子盲测 ({list(methods_a)})...", flush=True)
    rep_a = evaluate_methods_parallel(
        raw_a,
        methods_a,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep_a, float(args.until))
    write_eval_outputs(rep_a, args.output_dir / "table_a_lowsw")

    paired_a: dict[str, dict] = {}
    for target in ("t1_v4_s7_best", "t1_v4_s17_best", "t1_v4_s17_final"):
        if target in methods_a:
            for ref in (
                "reactive_sp",
                "btrdr_reactive",
                "btrdr_rand",
                "bc_masked",
                "base_50_masked",
                "t1_v3_s17_best",
                "t1_v4_s7_best",
            ):
                if ref in methods_a and ref != target:
                    paired_a[f"{target}_vs_{ref}"] = _paired_stats(rep_a["runs"], target, ref)

    dec_a = _decomposed_list(rep_a["summary"], until_s=float(args.until))
    _print_decomposed_table("Pure-RL v4 表 A 成本分项拆解 (20种子, 600s)", dec_a)

    # ==================== 表 B：统一温和切换代价口径 (switch=0.5, exempt=10s, pat_start=0.0) ====================
    raw_b = _load_clean_eval_raw(args.config, switch_weight=switch_w, exempt_proactive_s=10.0)
    methods_b: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": order_seed},
        "bc_raw": {"kind": "checkpoint", "path": bc_path},
        "base_50_raw": {"kind": "checkpoint", "path": base_path},
    }
    if "t1_v4_s17" in best_by_arm:
        methods_b["t1_v4_s17_best"] = {
            "kind": "checkpoint",
            "path": str(best_by_arm["t1_v4_s17"]["best_path"]),
        }
    if t2_v3_best:
        methods_b["t2_v3_hier_best"] = {"kind": "checkpoint", "path": str(t2_v3_best)}
    for arm_key in ("t2_v4_hier_s7", "t2_v4_hier_s17"):
        if arm_key in best_by_arm:
            info_b = best_by_arm[arm_key]
            methods_b[f"{arm_key}_best"] = {"kind": "checkpoint", "path": str(info_b["best_path"])}
            if Path(str(info_b["final_path"])).resolve() != Path(str(info_b["best_path"])).resolve():
                methods_b[f"{arm_key}_final"] = {"kind": "checkpoint", "path": str(info_b["final_path"])}

    print(
        f"[2/3] 表 B 统一温和切换代价口径 (sw={switch_w}, 两阶段分层解码) 20 种子盲测 ({list(methods_b)})...",
        flush=True,
    )
    rep_b = evaluate_methods_parallel(
        raw_b,
        methods_b,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep_b, float(args.until))
    write_eval_outputs(rep_b, args.output_dir / "table_b_gentle_sw")

    paired_b: dict[str, dict] = {}
    for target in ("t2_v4_hier_s7_best", "t2_v4_hier_s17_best", "t1_v4_s17_best"):
        if target in methods_b:
            for ref in (
                "btrdr_rand",
                "bc_raw",
                "base_50_raw",
                "t1_v4_s17_best",
                "t2_v3_hier_best",
                "t2_v4_hier_s7_best",
            ):
                if ref in methods_b and ref != target:
                    paired_b[f"{target}_vs_{ref}"] = _paired_stats(rep_b["runs"], target, ref)

    dec_b = _decomposed_list(rep_b["summary"], until_s=float(args.until))
    _print_decomposed_table("Pure-RL v4 表 B 成本分项拆解 (20种子, 600s)", dec_b)

    # ==================== 22 个 BC 排错竞争态评分 ====================
    print("[3/3] 在 learn-key-1213 (22 个 BC 排错竞争态) 上评分各检查点...", flush=True)
    raw_probe = deepcopy(raw_a)
    probe_models = {name: load_policy(p, device="cpu") for name, p in probe_paths.items()}
    for pol in probe_models.values():
        pol.model.eval()
    learn_key_summary = score_learn_key_v3(
        probe_models, raw_probe, Path("outputs/studio_jobs/learn-key-1213")
    )

    report = {
        "val_selection": best_by_arm,
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "table_a_low_switch": {
            "paired_arrivals_verified": rep_a["paired_arrivals_verified"],
            "total_invalid": rep_a["total_invalid"],
            "summary": rep_a["summary"],
            "decomposed": dec_a,
            "paired_comparisons": paired_a,
        },
        "table_b_gentle_switch": {
            "switch_weight": switch_w,
            "exempt_proactive_s": 10.0,
            "paired_arrivals_verified": rep_b["paired_arrivals_verified"],
            "total_invalid": rep_b["total_invalid"],
            "summary": rep_b["summary"],
            "decomposed": dec_b,
            "paired_comparisons": paired_b,
        },
        "learn_key_bc_failed_22": learn_key_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "purerl_v4_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="纯 RL v4 梯度基线对照与双轨盲测评估")
    parser.add_argument("--stage", choices=("baselines", "val", "test", "all"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--switch-weight", type=float, default=0.5)
    # baselines 参数
    parser.add_argument("--v3-report", type=Path, default=None)
    # val 参数
    parser.add_argument("--bc", type=Path, default=None)
    parser.add_argument("--base-ckpt", type=Path, default=None)
    parser.add_argument("--t1-v3-best", type=Path, default=None)
    parser.add_argument("--t2-v3-best", type=Path, default=None)
    parser.add_argument("--t1-s7-dir", type=Path, default=None)
    parser.add_argument("--t1-s17-dir", type=Path, default=None)
    parser.add_argument("--t2-s7-dir", type=Path, default=None)
    parser.add_argument("--t2-s17-dir", type=Path, default=None)
    parser.add_argument("--t1-checkpoints", type=int, nargs="+", default=[120, 160, 200])
    parser.add_argument("--t2-checkpoints", type=int, nargs="+", default=[80, 120, 160])
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    # test 参数
    parser.add_argument("--val-selection", type=Path, default=None)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(1101, 1121)))
    args = parser.parse_args(argv)

    cf._configure_worker_threads()
    cf._ensure_cpp_backend(True)
    cpp_flags = {
        "btrdr": has_cpp_btrdr(),
        "pat": has_cpp_pat(),
        "graph": has_cpp_graph(),
        "r3_actor": has_cpp_r3_actor(),
    }
    print(f"[cpp_backends] {json.dumps(cpp_flags)}", flush=True)
    if not all(cpp_flags.values()):
        raise RuntimeError(f"C++17 扩展未完全加载：{cpp_flags}")

    if args.stage == "baselines":
        run_baselines_stage(args)
    elif args.stage == "val":
        if not (args.bc and args.base_ckpt):
            parser.error("--stage val 需要 --bc 和 --base-ckpt")
        run_val_stage(args)
    elif args.stage == "test":
        if args.val_selection is None:
            args.val_selection = args.output_dir / "val_selection.json"
        run_test_stage(args)
    else:
        if not (args.bc and args.base_ckpt):
            parser.error("--stage all 需要 --bc 和 --base-ckpt")
        run_val_stage(args)
        args.val_selection = args.output_dir / "val_selection.json"
        run_test_stage(args)


if __name__ == "__main__":
    main(sys.argv[1:])
