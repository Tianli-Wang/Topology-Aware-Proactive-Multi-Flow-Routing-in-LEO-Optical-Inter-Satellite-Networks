"""Group 2（GRouting / Graph-DQN）验证选点与配对盲测评估脚本。

两阶段自动流水线：
1. 阶段 A（验证选点，seeds 301–305，600 s，order_seed=17）：
   与 `Hetero-MAPPO` 及 `BTRDR-BW‡` 对齐，采用含非豁免切换费口径
   （`switch_weight=0.25`, `exempt_proactive_s=10.0`）评估每个训练目录内的候选检查点
   （`update-0080.pt` / `update-0120.pt` / `update-0160.pt` / `checkpoint.pt`），
   仅保留零违例且未触发步数上限（`invalid == 0`、`hit_max_steps == False`）的完整运行，
   选出每个训练种子的最优检查点并落盘 `val_selection.json`。
2. 阶段 B（配对未见盲测，seeds 2101–2120，600 s，order_seed=17）：
   使用干净未塑形口径（`switch=0.0, pat_start=0.0`）将选中的 `GRouting` 检查点与
   `BTRDR-BW†`（提前升级门槛 2 s）以及可选的 `Hetero-MAPPO` 检查点放在同一套到达序列上并发评测，严格校验到达指纹
   `actual_arrivals_sha256`、`traffic_seed`、`pat_seed`、`order_seed` 完全一致，
   输出 `unseen20_raw.csv` 与含双向配对 t 检验 / 胜负统计的 `unseen20_summary.json`。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_hetbw_robustness import _paired_diff_metrics
from leo_routing.learning.parallel import (
    apply_training_shaping_weights,
    evaluate_methods_parallel,
    write_eval_outputs,
)

VAL_SEEDS = [301, 302, 303, 304, 305]
TEST_SEEDS = list(range(2101, 2121))
ORDER_SEED = 17
HORIZON_S = 600.0
MAX_STEPS = 60000
COST_COL = "cost_per_physical_second"
UPGRADE_THRESHOLD_S = 2
VAL_SWITCH_WEIGHT = 0.25
VAL_EXEMPT_PROACTIVE_S = 10.0
CANDIDATE_FILES = ("update-0080.pt", "update-0120.pt", "update-0160.pt", "checkpoint.pt")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Group 2 GRouting 验证选点与未见盲测评比")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        dest="run_dirs",
        required=True,
        help="GRouting 训练输出目录（可重复传入多个种子目录）",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument(
        "--mappo-checkpoint",
        type=Path,
        action="append",
        dest="mappo_checkpoints",
        default=[],
        help="可选：配对对比的 Hetero-MAPPO 检查点（可重复传入多个种子）",
    )
    parser.add_argument("--val-seeds", type=int, nargs="+", default=VAL_SEEDS)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=TEST_SEEDS)
    parser.add_argument("--horizon", type=float, default=HORIZON_S)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    return parser.parse_args()


def _check_integrity_and_pairing(
    rows: list[dict],
    expected_methods: list[str],
    expected_seeds: list[int],
    order_seed: int,
) -> dict[tuple[int, int], tuple]:
    """核验完整笛卡尔积、零违例、未撞步数上限，并校验跨方法到达指纹严格一致。"""
    expected_keys = {(m, int(s), int(order_seed)) for m in expected_methods for s in expected_seeds}
    seen_keys: set[tuple[str, int, int]] = set()
    ref_sigs: dict[tuple[int, int], tuple] = {}
    bad: list[str] = []
    for row in rows:
        key = (str(row["method"]), int(row["seed"]), int(row["order_seed"]))
        if key in seen_keys:
            bad.append(f"重复行：{key}")
        seen_keys.add(key)
        if int(row.get("invalid", 0)) != 0:
            bad.append(f"{key} invalid={row.get('invalid')}")
        if str(row.get("hit_max_steps", "")).lower() in ("true", "1"):
            bad.append(f"{key} hit_max_steps=True")
        cost = float(row[COST_COL])
        if not math.isfinite(cost):
            bad.append(f"{key} 非有限成本={cost}")
        unit = (int(row["seed"]), int(row["order_seed"]))
        sig = (
            str(row["actual_arrivals_sha256"]),
            int(row["traffic_seed"]),
            int(row["pat_seed"]),
            int(row["order_seed"]),
            int(row["arrivals"]),
        )
        if ref_sigs.setdefault(unit, sig) != sig:
            bad.append(f"{key} 到达指纹不一致：{sig} != {ref_sigs[unit]}")
    missing = sorted(expected_keys - seen_keys)
    if missing:
        bad.append(f"缺失运行单元（共 {len(missing)} 个）：{missing[:5]}")
    if bad:
        raise ValueError("评估完整性或配对校验失败：\n" + "\n".join(bad))
    return ref_sigs


def _summarize_method(rows: list[dict], method_name: str) -> dict:
    """汇总单个方法在当前测试集上的核心物理指标均值。"""
    sub = [r for r in rows if str(r["method"]) == method_name]
    if not sub:
        return {}
    def _mean(col: str) -> float | None:
        vals = [float(r[col]) for r in sub if col in r and r[col] not in ("", None)]
        return fmean(vals) if vals else None
    def _mean_rate(col: str) -> float | None:
        vals = [
            float(r[col]) / float(r["time_seconds"])
            for r in sub
            if col in r and r[col] not in ("", None) and float(r.get("time_seconds", 0.0)) > 0.0
        ]
        return fmean(vals) if vals else None
    return {
        "n_runs": len(sub),
        "cost_per_physical_second": _mean("cost_per_physical_second"),
        "waiting_per_physical_second": _mean_rate("waiting_flow_seconds"),
        "interruption_per_physical_second": _mean_rate("interruption_flow_seconds"),
        "completion_rate": _mean("completion_rate"),
        "switches": _mean("switches"),
        "pat_starts": _mean("pat_starts"),
        "isl_starts": _mean("isl_starts"),
        "gsl_starts": _mean("gsl_starts"),
        "invalid_total": sum(int(r.get("invalid", 0)) for r in sub),
    }


def _progress_printer(prefix: str, total: int):
    def _cb(done: int, tot: int, row: dict) -> None:
        print(
            f"[{done}/{tot}] {prefix} | {row.get('method')} s={row.get('seed')} "
            f"cost={float(row.get(COST_COL, 0.0)):.3f} "
            f"sw={row.get('switches')} inv={row.get('invalid')}",
            flush=True,
        )
    return _cb


def main() -> None:
    args = _parse_args()
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_dir = out_dir / "val"
    test_dir = out_dir / "unseen20"
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # ── 阶段 A：在验证集（301–305）上为每个训练种子筛选最优检查点 ──
    val_methods: dict[str, dict] = {}
    run_candidates: dict[str, list[tuple[str, Path]]] = {}
    for run_dir in args.run_dirs:
        run_tag = run_dir.name
        cands: list[tuple[str, Path]] = []
        for fname in CANDIDATE_FILES:
            ckpt = run_dir / fname
            if ckpt.is_file():
                m_key = f"{run_tag}__{ckpt.stem}"
                val_methods[m_key] = {
                    "kind": "checkpoint",
                    "path": str(ckpt.resolve()),
                    "action_digest": True,
                }
                cands.append((m_key, ckpt))
        if not cands:
            raise FileNotFoundError(f"训练目录 {run_dir} 内未找到任何检查点文件 {CANDIDATE_FILES}")
        run_candidates[run_tag] = cands

    # 验证集选点与 Hetero-MAPPO / BTRDR-BW‡ 严格对齐含非豁免切换费口径；测试集保留干净未塑形口径
    val_raw_config = apply_training_shaping_weights(
        raw_config,
        switch_weight=VAL_SWITCH_WEIGHT,
        exempt_proactive_s=VAL_EXEMPT_PROACTIVE_S,
    )
    val_total = len(val_methods) * len(args.val_seeds)
    print(
        f"[0/{val_total}] 阶段 A：GRouting 验证选点（seeds={args.val_seeds}, candidates={len(val_methods)}, "
        f"sw={VAL_SWITCH_WEIGHT}, exempt={VAL_EXEMPT_PROACTIVE_S}s）",
        flush=True,
    )
    val_rep = evaluate_methods_parallel(
        val_raw_config,
        val_methods,
        list(args.val_seeds),
        until_s=float(args.horizon),
        max_steps=int(args.max_steps),
        order_seeds=[ORDER_SEED],
        num_workers=int(args.workers),
        on_progress=_progress_printer("val", val_total),
    )
    write_eval_outputs(val_rep, val_dir)
    val_rows = val_rep["runs"]
    _check_integrity_and_pairing(val_rows, list(val_methods.keys()), list(args.val_seeds), ORDER_SEED)

    selected: dict[str, dict] = {}
    for run_tag, cands in run_candidates.items():
        scores = {}
        for m_key, ckpt in cands:
            vals = [float(r[COST_COL]) for r in val_rows if str(r["method"]) == m_key]
            scores[ckpt.name] = fmean(vals)
        best_key, best_ckpt = min(cands, key=lambda item: (scores[item[1].name], item[1].name))
        selected[run_tag] = {
            "selected_checkpoint": str(best_ckpt.resolve()),
            "selected_file": best_ckpt.name,
            "val_mean_cost": scores[best_ckpt.name],
            "all_candidate_val_means": scores,
            "val_summary": _summarize_method(val_rows, best_key),
        }
    val_sel_path = out_dir / "val_selection.json"
    val_sel_path.write_text(
        json.dumps(
            {
                "val_seeds": list(args.val_seeds),
                "order_seed": ORDER_SEED,
                "horizon_s": float(args.horizon),
                "val_switch_weight": VAL_SWITCH_WEIGHT,
                "val_exempt_proactive_s": VAL_EXEMPT_PROACTIVE_S,
                "selected": selected,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"验证选点完成，结果已保存：{val_sel_path}", flush=True)
    for tag, info in selected.items():
        print(f"  - {tag}: 选中 {info['selected_file']}（val_mean={info['val_mean_cost']:.3f}）", flush=True)

    # ── 阶段 B：未见测试集（2101–2120）配对盲测对比 ──
    test_methods: dict[str, dict] = {
        "btrdr_bw_t2": {
            "kind": "btrdr_rand",
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
            "bw_greedy": True,
            "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
            "action_digest": True,
        }
    }
    grouting_keys: list[str] = []
    for run_tag, info in selected.items():
        g_key = f"grouting__{run_tag}"
        test_methods[g_key] = {
            "kind": "checkpoint",
            "path": info["selected_checkpoint"],
            "action_digest": True,
        }
        grouting_keys.append(g_key)

    mappo_keys: list[str] = []
    for ckpt_path in args.mappo_checkpoints:
        m_tag = ckpt_path.parent.name
        m_key = f"mappo__{m_tag}"
        test_methods[m_key] = {
            "kind": "checkpoint",
            "path": str(ckpt_path.resolve()),
            "action_digest": True,
        }
        mappo_keys.append(m_key)

    test_total = len(test_methods) * len(args.test_seeds)
    print(
        f"[0/{test_total}] 阶段 B：未见盲测对比（seeds={args.test_seeds[0]}..{args.test_seeds[-1]}, methods={list(test_methods.keys())}）",
        flush=True,
    )
    test_rep = evaluate_methods_parallel(
        raw_config,
        test_methods,
        list(args.test_seeds),
        until_s=float(args.horizon),
        max_steps=int(args.max_steps),
        order_seeds=[ORDER_SEED],
        num_workers=int(args.workers),
        on_progress=_progress_printer("test", test_total),
    )
    write_eval_outputs(test_rep, test_dir)
    test_rows = test_rep["runs"]
    _check_integrity_and_pairing(test_rows, list(test_methods.keys()), list(args.test_seeds), ORDER_SEED)

    # 额外写一份扁平命名副本 unseen20_raw.csv 便于直接分析
    raw_csv_copy = out_dir / "unseen20_raw.csv"
    if test_rows:
        fieldnames = list(test_rows[0].keys())
        with raw_csv_copy.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(test_rows)

    pair_keys = [(int(s), ORDER_SEED) for s in args.test_seeds]
    method_cost_maps: dict[str, dict[tuple[int, int], float]] = {
        m: {
            (int(r["seed"]), int(r["order_seed"])): float(r[COST_COL])
            for r in test_rows
            if str(r["method"]) == m
        }
        for m in test_methods
    }

    method_summaries = {m: _summarize_method(test_rows, m) for m in test_methods}
    grouting_mean_map = {
        k: fmean(method_cost_maps[g][k] for g in grouting_keys) for k in pair_keys
    }
    comparisons: dict[str, dict] = {}
    comparisons["grouting_vs_btrdr_bw_t2"] = _paired_diff_metrics(
        pair_keys, grouting_mean_map, method_cost_maps["btrdr_bw_t2"]
    )
    if mappo_keys:
        mappo_mean_map = {
            k: fmean(method_cost_maps[m][k] for m in mappo_keys) for k in pair_keys
        }
        comparisons["mappo_vs_grouting"] = _paired_diff_metrics(
            pair_keys, mappo_mean_map, grouting_mean_map
        )
        comparisons["mappo_vs_btrdr_bw_t2"] = _paired_diff_metrics(
            pair_keys, mappo_mean_map, method_cost_maps["btrdr_bw_t2"]
        )

    summary_out = {
        "test_seeds": list(args.test_seeds),
        "order_seed": ORDER_SEED,
        "horizon_s": float(args.horizon),
        "max_steps": int(args.max_steps),
        "selected_checkpoints": selected,
        "methods": method_summaries,
        "paired_comparisons": comparisons,
        "grouting_mean_cost": fmean(grouting_mean_map.values()),
    }
    if mappo_keys:
        summary_out["mappo_mean_cost"] = fmean(
            fmean(method_cost_maps[m][k] for m in mappo_keys) for k in pair_keys
        )

    out_summary_path = out_dir / "unseen20_summary.json"
    out_summary_path.write_text(
        json.dumps(summary_out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"未见盲测完成，汇总已保存：{out_summary_path}", flush=True)
    for m, ms in method_summaries.items():
        print(
            f"  - {m}: cost={ms['cost_per_physical_second']:.3f}, "
            f"w={ms['waiting_per_physical_second']:.3f}, "
            f"i={ms['interruption_per_physical_second']:.3f}, "
            f"comp={ms['completion_rate']:.4f}, sw={ms['switches']:.1f}, "
            f"isl={ms['isl_starts']:.1f}, inv={ms['invalid_total']}",
            flush=True,
        )
    for cname, cinfo in comparisons.items():
        print(
            f"  * {cname}: diff={cinfo['diff_mean']:+.3f}, "
            f"wins={cinfo['wins']}/{cinfo['n_pairs']}, p={cinfo['p_value']:.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
