"""方案 A+B 热启动微调检查点（u20/u30/u40）帕累托曲线评估脚本。

零重训，仅在干净服务成本口径（switch=0.0, pat_start=0.0）下补测已落盘的
`update-0020.pt`、`update-0030.pt`、`checkpoint.pt`（u40），覆盖：
- `unseen_20`（未见种子 2101–2120，60 局）
- `pat_slow_2.0x`（2 倍慢捕获 2101–2110，30 局）

随后结合已归档的 `old_s27`、`u10` 及允许提前升级 `BTRDR-BW`（t=2s）生成统一
“综合成本 vs. 切换次数 vs. 星间捕获次数”帕累托曲线汇总 `pareto_summary.json`。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_hetbw_robustness import build_scenario_b_variant
from eval_hetbw_step1_strong_baseline import (
    HORIZON,
    MAX_STEPS,
    ORDER_SINGLE,
    SENS_SEEDS,
    TEST_SEEDS,
    UP2_KEY,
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


EXTRA_CKPTS = (
    ("u20", "update-0020.pt"),
    ("u30", "update-0030.pt"),
    ("u40", "checkpoint.pt"),
)


def _summarize_regime(
    label: str,
    new_rows: list[dict],
    u10_csv: Path,
    ref_csv: Path,
    up2_csv: Path,
) -> dict:
    """汇总 old_s27 -> u10 -> u20 -> u30 -> u40 与 BTRDR-BW† 的完整帕累托表与配对检验。"""
    ref_rows = read_csv_rows(ref_csv)
    up2_rows = read_csv_rows(up2_csv)
    u10_rows = read_csv_rows(u10_csv)

    old_cost = _group_unit_metric(ref_rows, ("hetero_s27",))
    up2_cost = _group_unit_metric(up2_rows, (UP2_KEY,))

    entries: list[dict] = []

    def _add(name: str, summary: dict, unit_cost: dict[tuple[int, int], float], *, is_ref: bool = False) -> None:
        item = {"label": name, **summary}
        if not is_ref:
            item["vs_old_s27"] = _compare_pair(f"{name}_vs_old_s27", unit_cost, old_cost)
            item["vs_up2"] = _compare_pair(f"{name}_vs_up2", unit_cost, up2_cost)
        entries.append(item)

    _add("old_s27", _group_summary_from_rows(ref_rows, ("hetero_s27",)), old_cost, is_ref=True)
    _add(
        "u10",
        _summarize_rows([r for r in u10_rows if str(r["method"]) == "retarget_ft_s27"]),
        _group_unit_metric(u10_rows, ("retarget_ft_s27",)),
    )
    for tag, _ in EXTRA_CKPTS:
        key = f"retarget_ft_s27_{tag}"
        rows_k = [r for r in new_rows if str(r["method"]) == key]
        _add(tag, _summarize_rows(rows_k), _group_unit_metric(rows_k, (key,)))
    _add("BTRDR-BW†", _group_summary_from_rows(up2_rows, (UP2_KEY,)), up2_cost, is_ref=True)

    print(f"\n=== 帕累托曲线：{label} ===", flush=True)
    for e in entries:
        vs_u = ""
        if "vs_up2" in e:
            p_o = e["vs_old_s27"]
            p_u = e["vs_up2"]
            vs_u = (
                f" | vs_old={p_o['diff_mean']:+.3f} (p={p_o['p_value']:.3g}, w={p_o['wins']}/{p_o['n_pairs']})"
                f" | vs_up2={p_u['diff_mean']:+.3f} (p={p_u['p_value']:.3g}, w={p_u['wins']}/{p_u['n_pairs']})"
            )
        print(
            f"  {e['label']:<10s} | J_T={e['cost_per_s']:.3f} (W={e['waiting_cost_per_s']:.2f}, "
            f"I={e['interruption_cost_per_s']:.2f}, D={e['latency_cost_per_s']:.2f}) | "
            f"comp={e['completion_rate']*100:.2f}% | sw={e['switches']:.1f} | "
            f"isl={e['isl_starts']:.1f} | pat={e['pat_starts']:.1f}{vs_u}",
            flush=True,
        )
    return {"regime": label, "points": entries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("outputs/hetbw-b-retarget-ft-1221-r1/train_s27"))
    parser.add_argument("--u10-eval-dir", type=Path, default=Path("outputs/hetbw-b-retarget-ft-1221-r1/eval_s27"))
    parser.add_argument("--config", type=Path, default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"))
    parser.add_argument("--reference-root", type=Path, default=Path("outputs/hetbw-b-1217-w5"))
    parser.add_argument("--upgrade-archive-root", type=Path, default=Path("outputs/bw-upgrade-1219-r1"))
    parser.add_argument("--stress-archive-root", type=Path, default=Path("outputs/bw-upgrade-stress-1221-r1/stress"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hetbw-b-retarget-ft-1221-r1/eval_s27_pareto"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()

    if not (has_cpp_btrdr() and has_cpp_pat()):
        raise RuntimeError("须使用原有 C++ 搜索与捕获扩展")
    if not 1 <= args.workers <= 20:
        raise ValueError("工作进程数须在 1 至 20 之间")

    methods: dict[str, dict] = {}
    for tag, fname in EXTRA_CKPTS:
        fp = args.train_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"缺少检查点：{fp}")
        methods[f"retarget_ft_s27_{tag}"] = {
            "kind": "checkpoint",
            "path": str(fp.resolve()),
            "deterministic": True,
            "order_seed": ORDER_SINGLE,
            "action_digest": True,
        }

    base_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    total_all = len(methods) * (len(TEST_SEEDS) + len(SENS_SEEDS))
    done_offset = 0
    print(f"[0/{total_all}] 方案 A+B 热启动帕累托评估（u20/u30/u40）", flush=True)

    regimes = [
        (
            "unseen_20",
            base_clean,
            TEST_SEEDS,
            args.u10_eval_dir / "unseen_20" / "main_perf_runs.csv",
            args.reference_root / "eval_w5_unseen" / "unseen_eval" / "main_perf_runs.csv",
            args.upgrade_archive_root / "test" / "main_perf_runs.csv",
        ),
        (
            "pat_slow_2.0x",
            build_scenario_b_variant(base_clean, traffic_scale_mult=1.0, pat_dwell_scale=2.0),
            SENS_SEEDS,
            args.u10_eval_dir / "pat_slow_2.0x" / "main_perf_runs.csv",
            args.reference_root / "eval_w5_sensitivity" / "pat_slow_2.0x" / "main_perf_runs.csv",
            args.stress_archive_root / "pat_slow_2.0x" / "main_perf_runs.csv",
        ),
    ]
    out_regimes: dict[str, dict] = {}
    for r_name, raw_cfg, seeds, u10_csv, ref_csv, up2_csv in regimes:
        rep = evaluate_methods_parallel(
            raw_cfg,
            methods,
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
        out_regimes[r_name] = _summarize_regime(r_name, rep["runs"], u10_csv, ref_csv, up2_csv)
        done_offset += len(methods) * len(seeds)

    summary = {"regimes": out_regimes}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "pareto_summary.json"
    out_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[{total_all}/{total_all}] 帕累托曲线评估完成，汇总已写入 {out_json}", flush=True)


if __name__ == "__main__":
    main()
