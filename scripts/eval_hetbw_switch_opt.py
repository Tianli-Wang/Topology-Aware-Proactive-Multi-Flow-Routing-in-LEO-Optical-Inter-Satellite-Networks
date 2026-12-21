"""场景 B 切换效率三项优化（早停非零捕获退火 + 切换惩罚 0.35 + 封堵半路改目标豁免漏洞）自动验证与盲测脚本。

包含两个串行阶段（共 60 局闭环仿真，全部启用进度条并按 [done/total] 上报 Studio）：
1. 在验证种子 301–305 上（含 0.25 非豁免切换费与 10 秒临期豁免口径）评估
   `update-0080.pt`, `update-0120.pt`, `update-0160.pt`, `checkpoint.pt`（20 局），
   按五种子验证成本均值最低选出最优检查点并落盘 `val_selection.json`。
2. 在干净服务成本口径（switch=0.0, pat_start=0.0）下，仅对最优检查点评测：
   - `unseen_20`（未见种子 2101–2120，20 局）
   - `load_1.3x`（重载压力 2101–2110，10 局）
   - `pat_slow_2.0x`（2 倍慢捕获压力 2101–2110，10 局）
   严格核验到达指纹并输出与旧 `hetero_s7`、旧 `Hetero-MAPPO` 三种子均值及
   允许提前升级 `BTRDR-BW`（t=2s）的配对统计与切换/捕获效率对照。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from eval_hetbw_robustness import build_scenario_b_variant
from eval_hetbw_step1_strong_baseline import (
    HETERO_MEMBERS,
    HORIZON,
    MAX_STEPS,
    ORDER_SINGLE,
    SENS_SEEDS,
    TEST_SEEDS,
    UP2_KEY,
    VAL_SEEDS,
    _compare_pair,
    _group_summary_from_rows,
    _group_unit_metric,
    _summarize_rows,
    check_pairing_units,
    read_csv_rows,
)
from eval_purerl_v3 import _load_clean_eval_raw, _verify_eval_integrity
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs


CANDIDATE_CKPTS = (
    ("u80", "update-0080.pt"),
    ("u120", "update-0120.pt"),
    ("u160", "update-0160.pt"),
    ("u200", "checkpoint.pt"),
)
NEW_METHOD_KEY = "sw_opt_s7"


def _parse_candidate_ckpts(items: list[str] | None) -> tuple[tuple[str, str], ...]:
    """解析 tag:filename 格式的候选检查点列表；缺省时沿用旧 u80/u120/u160/u200。"""
    if not items:
        return CANDIDATE_CKPTS
    parsed: list[tuple[str, str]] = []
    for raw in items:
        if ":" not in raw:
            raise ValueError(f"--candidate-ckpts 参数须采用 tag:filename 格式：{raw!r}")
        tag, fname = raw.split(":", 1)
        tag = tag.strip()
        fname = fname.strip()
        if not tag or not fname:
            raise ValueError(f"候选检查点标签与文件名均不能为空：{raw!r}")
        parsed.append((tag, fname))
    return tuple(parsed)


def _build_eval_compare(
    label: str,
    new_rows: list[dict],
    ref_csv: Path,
    up2_csv: Path,
    *,
    method_key: str = NEW_METHOD_KEY,
    seed_label: str = "s7",
) -> dict:
    """汇总新模型相对同种子旧模型、旧三种子均值和提前升级 BTRDR-BW 的成本与切换/捕获对比。"""
    ref_rows = read_csv_rows(ref_csv)
    up2_rows = read_csv_rows(up2_csv)
    old_seed_key = f"hetero_{seed_label}"

    new_cost = _group_unit_metric(new_rows, (method_key,))
    old_seed_cost = _group_unit_metric(ref_rows, (old_seed_key,))
    old_hm_cost = _group_unit_metric(ref_rows, HETERO_MEMBERS)
    up2_cost = _group_unit_metric(up2_rows, (UP2_KEY,))

    g_new = _summarize_rows([r for r in new_rows if str(r["method"]) == method_key])
    g_old = _group_summary_from_rows(ref_rows, (old_seed_key,))
    g_hm = _group_summary_from_rows(ref_rows, HETERO_MEMBERS)
    g_up2 = _group_summary_from_rows(up2_rows, (UP2_KEY,))

    p_vs_old = _compare_pair(f"{method_key}_vs_old_{seed_label}", new_cost, old_seed_cost)
    p_vs_hm = _compare_pair(f"{method_key}_vs_old_hm3", new_cost, old_hm_cost)
    p_vs_up2 = _compare_pair(f"{method_key}_vs_up2", new_cost, up2_cost)

    sw_delta_vs_old = g_new["switches"] - g_old["switches"]
    isl_delta_vs_old = g_new["isl_starts"] - g_old["isl_starts"]
    print(
        f"[switch_opt] {label:<14s} | "
        f"new={g_new['cost_per_s']:.3f} (sw={g_new['switches']:.1f}, isl={g_new['isl_starts']:.1f}) | "
        f"old_{seed_label}={g_old['cost_per_s']:.3f} (sw={g_old['switches']:.1f}, isl={g_old['isl_starts']:.1f}) | "
        f"up2={g_up2['cost_per_s']:.3f} (sw={g_up2['switches']:.1f}, isl={g_up2['isl_starts']:.1f}) | "
        f"new-old={p_vs_old['diff_mean']:+.3f} (Δsw={sw_delta_vs_old:+.1f}, Δisl={isl_delta_vs_old:+.1f}) | "
        f"new-up2={p_vs_up2['diff_mean']:+.3f} CI=[{p_vs_up2['ci95_low']:.3f},{p_vs_up2['ci95_high']:.3f}] "
        f"p={p_vs_up2['p_value']:.4g} wins={p_vs_up2['wins']}/{p_vs_up2['n_pairs']}",
        flush=True,
    )
    return {
        "regime": label,
        "seed_label": seed_label,
        "method_key": method_key,
        "groups": {
            method_key: g_new,
            f"old_{old_seed_key}": g_old,
            "old_Hetero-MAPPO_3seed": g_hm,
            UP2_KEY: g_up2,
        },
        "paired": {
            f"new_vs_old_{seed_label}": p_vs_old,
            "new_vs_old_hm3": p_vs_hm,
            "new_vs_up2": p_vs_up2,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"))
    parser.add_argument("--reference-root", type=Path, default=Path("outputs/hetbw-b-1217-w5"))
    parser.add_argument("--upgrade-archive-root", type=Path, default=Path("outputs/bw-upgrade-1219-r1"))
    parser.add_argument("--stress-archive-root", type=Path, default=Path("outputs/bw-upgrade-stress-1221-r1/stress"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed-label", default="s7", help="匹配既有存档 hetero_<seed_label> 的标签")
    parser.add_argument("--method-key", default=NEW_METHOD_KEY, help="新模型内部运行键")
    parser.add_argument(
        "--candidate-ckpts",
        nargs="+",
        default=None,
        help="候选检查点列表，格式 tag:filename（如 u10:update-0010.pt）",
    )
    args = parser.parse_args()

    if not (has_cpp_btrdr() and has_cpp_pat()):
        raise RuntimeError("须使用原有 C++ 搜索与捕获扩展")
    if not 1 <= args.workers <= 20:
        raise ValueError("工作进程数须在 1 至 20 之间")

    method_key = str(args.method_key).strip()
    seed_label = str(args.seed_label).strip()
    candidates = _parse_candidate_ckpts(args.candidate_ckpts)

    ckpt_methods: dict[str, dict] = {}
    ckpt_paths: dict[str, Path] = {}
    for tag, fname in candidates:
        fp = args.train_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"缺少候选检查点：{fp}")
        key = f"{method_key}_{tag}"
        ckpt_paths[key] = fp
        ckpt_methods[key] = {
            "kind": "checkpoint",
            "path": str(fp.resolve()),
            "deterministic": True,
            "order_seed": ORDER_SINGLE,
        }

    total_all = len(ckpt_methods) * len(VAL_SEEDS) + len(TEST_SEEDS) + 2 * len(SENS_SEEDS)
    done_offset = 0
    print(f"[0/{total_all}] 切换效率三项优化 · 验证选模与配对盲测", flush=True)

    # 1) 验证选模（301–305，含 0.25 非豁免切换费与 10 秒临期豁免）
    val_raw = _load_clean_eval_raw(args.config, switch_weight=0.25, exempt_proactive_s=10.0)
    val_rep = evaluate_methods_parallel(
        val_raw,
        ckpt_methods,
        list(VAL_SEEDS),
        until_s=HORIZON,
        max_steps=MAX_STEPS,
        order_seeds=[ORDER_SINGLE],
        num_workers=args.workers,
        compute_delay_mode="none",
        show_progress=True,
        on_run_complete=lambda n, _k, tot=total_all: print(f"[{n}/{tot}] val_select", flush=True),
    )
    _verify_eval_integrity(val_rep, HORIZON)
    val_dir = args.output_dir / "val_select"
    write_eval_outputs(val_rep, val_dir)
    val_ref = args.reference_root / "eval_w5_3seed" / "val_eval_t2" / "main_perf_runs.csv"
    check_pairing_units(val_rep["runs"], val_ref, VAL_SEEDS, [ORDER_SINGLE])
    done_offset += len(ckpt_methods) * len(VAL_SEEDS)

    val_scores: dict[str, dict] = {}
    for key in ckpt_methods:
        rows_k = [r for r in val_rep["runs"] if str(r["method"]) == key]
        val_scores[key] = {
            "path": str(ckpt_paths[key]),
            "val_cost_mean": fmean(float(r["cost_per_physical_second"]) for r in rows_k),
            "val_switches_mean": fmean(float(r["switches"]) for r in rows_k),
            "val_isl_starts_mean": fmean(float(r["isl_starts"]) for r in rows_k),
        }
    # 完全同分时取较早的检查点，避免过度拟合尾段
    best_key = min(
        [f"{method_key}_{tag}" for tag, _ in candidates],
        key=lambda k: val_scores[k]["val_cost_mean"],
    )
    best_path = ckpt_paths[best_key]
    val_selection = {"best_key": best_key, "best_path": str(best_path), "scores": val_scores}
    (val_dir / "val_selection.json").write_text(
        json.dumps(val_selection, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[val] 最优检查点={best_key} ({best_path}), 均值={val_scores[best_key]['val_cost_mean']:.4f}", flush=True)

    # 2) 干净口径配对盲测（仅运行最优检查点）
    base_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    eval_spec = {
        method_key: {
            "kind": "checkpoint",
            "path": str(best_path.resolve()),
            "deterministic": True,
            "order_seed": ORDER_SINGLE,
            "action_digest": True,
        }
    }
    regimes = [
        (
            "unseen_20",
            base_clean,
            TEST_SEEDS,
            args.reference_root / "eval_w5_unseen" / "unseen_eval" / "main_perf_runs.csv",
            args.upgrade_archive_root / "test" / "main_perf_runs.csv",
        ),
        (
            "load_1.3x",
            build_scenario_b_variant(base_clean, traffic_scale_mult=1.3, pat_dwell_scale=1.0),
            SENS_SEEDS,
            args.reference_root / "eval_w5_sensitivity" / "load_1.3x" / "main_perf_runs.csv",
            args.stress_archive_root / "load_1.3x" / "main_perf_runs.csv",
        ),
        (
            "pat_slow_2.0x",
            build_scenario_b_variant(base_clean, traffic_scale_mult=1.0, pat_dwell_scale=2.0),
            SENS_SEEDS,
            args.reference_root / "eval_w5_sensitivity" / "pat_slow_2.0x" / "main_perf_runs.csv",
            args.stress_archive_root / "pat_slow_2.0x" / "main_perf_runs.csv",
        ),
    ]
    results: dict[str, dict] = {}
    for r_name, raw_cfg, seeds, ref_csv, up2_csv in regimes:
        rep = evaluate_methods_parallel(
            raw_cfg,
            eval_spec,
            list(seeds),
            until_s=HORIZON,
            max_steps=MAX_STEPS,
            order_seeds=[ORDER_SINGLE],
            num_workers=args.workers,
            compute_delay_mode="none",
            show_progress=True,
            on_run_complete=lambda n, _k, off=done_offset, tot=total_all, rn=r_name: print(
                f"[{off + n}/{tot}] {rn}", flush=True
            ),
        )
        _verify_eval_integrity(rep, HORIZON)
        write_eval_outputs(rep, args.output_dir / r_name)
        check_pairing_units(rep["runs"], ref_csv, seeds, [ORDER_SINGLE])
        results[r_name] = _build_eval_compare(
            r_name,
            rep["runs"],
            ref_csv,
            up2_csv,
            method_key=method_key,
            seed_label=seed_label,
        )
        done_offset += len(seeds)

    summary = {"val_selection": val_selection, "results": results}
    out_json = args.output_dir / "switch_opt_eval_summary.json"
    out_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[{total_all}/{total_all}] 切换效率优化自动验证与盲测完成，汇总已写入 {out_json}", flush=True)


if __name__ == "__main__":
    main()
