"""场景 B 第一步补充实验：强基线压力/时延对照与同伴等待代价启发式验证。

包含三个可独立通过 Studio 任务卡串行执行的阶段：
1. `--stage stress`：将已冻结的允许提前升级 BTRDR-BW（门槛 2 秒）补跑至
   全部 5 个鲁棒性压力工况（70 局）和 2 个控制面计算延迟工况（20 局），
   与 `eval_w5_sensitivity`、`eval_w5_delay` 中的历史存档严格配对。
2. `--stage pw_val`：在验证集（301–305）上按含非豁免切换费口径（0.25/次，
   10 秒临期豁免）为“允许提前升级 BTRDR-BW + 同伴等待代价罚项”挑选并冻结
   唯一权重 λ ∈ {0.5, 1.0, 2.0, 5.0}。
3. `--stage pw_test`：复核验证冻结记录、程序摘要与原始 CSV 后，在干净口径
   下测试未见测试集（2101–2120，20 局）与 5 个压力工况（70 局），并与
   `btrdr_bw_greedy_t2`、原 `btrdr_bw_greedy` 及 `Hetero-MAPPO` 三种子均值配对比较。

对外汇报遵守固定命名约定，本脚本中的内部运行键仅用于标识参数组合。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys

from eval_hetbw_robustness import _paired_diff_metrics, build_scenario_b_variant
from eval_hetbw_upgrade import source_hash
from eval_purerl_v3 import _load_clean_eval_raw, _verify_eval_integrity
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs


# 固定实验设计参数（沿用 bw-upgrade-1219-r1 冻结的 2 秒提前升级门槛）
UPGRADE_THRESHOLD_S = 2
PW_WEIGHTS = (0.5, 1.0, 2.0, 5.0)
VAL_SEEDS = tuple(range(301, 306))
TEST_SEEDS = tuple(range(2101, 2121))
SENS_SEEDS = tuple(range(2101, 2111))
ORDER_SINGLE = 17
HORIZON = 600.0
MAX_STEPS = 60000
COST_COL = "cost_per_physical_second"

# 与既有存档 eval_w5_unseen / eval_w5_sensitivity / eval_w5_delay 精确对齐的方法键
HETERO_MEMBERS = ("hetero_s7", "hetero_s17", "hetero_s27")
WOPEER_MEMBERS = ("wopeer_s7", "wopeer_s17", "wopeer_s27")
ORIG_BW_KEY = "btrdr_bw_greedy"
UP2_KEY = f"btrdr_bw_greedy_t{UPGRADE_THRESHOLD_S}"

SENS_REGIMES = (
    ("load_0.7x", 0.7, 1.0, [17]),
    ("load_1.3x", 1.3, 1.0, [17]),
    ("pat_fast_0.5x", 1.0, 0.5, [17]),
    ("pat_slow_2.0x", 1.0, 2.0, [17]),
    ("order_multi", 1.0, 1.0, [17, 29, 43]),
)
DELAY_MODES = (
    ("delay_measured", "measured", 1.0, 15.0),
    ("delay_per_flow_15ms", "per_flow", 1.0, 15.0),
)


def pw_method_key(weight: float) -> str:
    """生成含同伴等待代价罚项的内部运行键，避免与对外算法名称混淆。"""
    tag = str(weight).replace(".", "p")
    return f"btrdr_bw_greedy_t{UPGRADE_THRESHOLD_S}_pw{tag}"


def read_csv_rows(path: Path) -> list[dict]:
    """兼容统一评估器写入的 UTF-8 BOM CSV。"""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_pw_weight(rows: list[dict]) -> dict:
    """按 4 档权重 × 5 个验证种子的完整均值选点；同分时取更保守的较小权重。"""
    expected = {(pw_method_key(w), s) for w in PW_WEIGHTS for s in VAL_SEEDS}
    actual = {(str(r["method"]), int(r["seed"])) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("同伴等待权重验证必须是 4 个权重与 5 个种子的完整笛卡尔积，不允许缺行或重复")
    scores: dict[str, float] = {}
    for w in PW_WEIGHTS:
        key = pw_method_key(w)
        vals = [float(r[COST_COL]) for r in rows if r["method"] == key]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"权重 {w} 的验证成本存在非有限值")
        scores[str(w)] = fmean(vals)
    best_w = min(PW_WEIGHTS, key=lambda w: (scores[str(w)], w))
    return {"peer_wait_weight": float(best_w), "mean_validation_cost": scores}


def check_pairing_units(
    rows: list[dict],
    ref_csv: Path,
    expected_seeds: tuple[int, ...] | list[int],
    expected_orders: tuple[int, ...] | list[int],
) -> None:
    """按 (seed, order_seed) 严格核对到达序列指纹、随机种子与仿真完整性。"""
    def pair_sig(row: dict) -> tuple:
        return (
            str(row["actual_arrivals_sha256"]),
            int(row["traffic_seed"]),
            int(row["pat_seed"]),
            int(row["order_seed"]),
            int(row["arrivals"]),
        )

    expected_units = {(int(s), int(o)) for s in expected_seeds for o in expected_orders}
    ref_sigs: dict[tuple[int, int], tuple] = {}
    for row in read_csv_rows(ref_csv):
        unit = (int(row["seed"]), int(row["order_seed"]))
        if unit in expected_units:
            sig = pair_sig(row)
            if ref_sigs.setdefault(unit, sig) != sig:
                raise ValueError(f"参考存档 {ref_csv} 在单元 {unit} 上指纹不一致")
    if set(ref_sigs) != expected_units:
        missing = sorted(expected_units - set(ref_sigs))
        raise ValueError(f"参考存档 {ref_csv} 缺少预期单元：{missing[:5]}")

    seen_per_method: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for row in rows:
        unit = (int(row["seed"]), int(row["order_seed"]))
        method = str(row["method"])
        if unit not in expected_units:
            raise ValueError(f"出现非预期单元 {unit}（method={method}）")
        if unit in seen_per_method[method]:
            raise ValueError(f"方法 {method} 在单元 {unit} 上出现重复记录")
        seen_per_method[method].add(unit)
        sig = pair_sig(row)
        if sig != ref_sigs[unit] or len(sig[0]) != 64:
            raise ValueError(f"单元 {unit}（method={method}）到达指纹或随机种子与参考不匹配")
        if (
            str(row["hit_max_steps"]).lower() != "false"
            or int(row["invalid"]) != 0
            or abs(float(row["time_seconds"]) - HORIZON) > 1e-7
            or not math.isfinite(float(row[COST_COL]))
        ):
            raise ValueError(f"单元 {unit}（method={method}）存在截断、非法动作、时长或成本异常")
    for method, units in seen_per_method.items():
        if units != expected_units:
            raise ValueError(f"方法 {method} 缺少单元：{sorted(expected_units - units)[:5]}")


def _float_or_none(val) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _summarize_rows(rows: list[dict]) -> dict:
    """汇总一组同策略轨迹的关键服务成本分项与工程开销均值。"""
    n = len(rows)
    if n == 0:
        raise ValueError("待汇总轨迹为空")
    horizon_list = [float(r["time_seconds"]) for r in rows]
    wait_s = [float(r["waiting_flow_seconds"]) / t for r, t in zip(rows, horizon_list)]
    intr_s = [2.0 * float(r["interruption_flow_seconds"]) / t for r, t in zip(rows, horizon_list)]
    total_s = [float(r[COST_COL]) for r in rows]
    lat_s = [tot - w - i for tot, w, i in zip(total_s, wait_s, intr_s)]
    out = {
        "n_runs": n,
        "cost_per_s": fmean(total_s),
        "waiting_cost_per_s": fmean(wait_s),
        "interruption_cost_per_s": fmean(intr_s),
        "latency_cost_per_s": fmean(lat_s),
        "completion_rate": fmean(float(r["completion_rate"]) for r in rows),
        "switches": fmean(float(r["switches"]) for r in rows),
        "pat_starts": fmean(float(r["pat_starts"]) for r in rows),
        "isl_starts": fmean(float(r["isl_starts"]) for r in rows),
        "mean_step_wall_ms": fmean(float(r["mean_step_wall_ms"]) for r in rows),
        "p90_step_wall_ms": fmean(float(r["p90_step_wall_ms"]) for r in rows),
        "compute_delay_total_s": fmean(float(r["compute_delay_total_s"]) for r in rows),
    }
    eu_vals = [_float_or_none(r.get("early_upgrade_requests")) for r in rows]
    if all(v is not None for v in eu_vals):
        out["early_upgrade_requests"] = fmean(v for v in eu_vals if v is not None)
    else:
        out["early_upgrade_requests"] = None
    return out


def _group_unit_metric(
    rows: list[dict], members: tuple[str, ...], col: str = COST_COL
) -> dict[tuple[int, int], float]:
    """按 (seed, order_seed) 聚合组内多成员均值。"""
    buckets: dict[str, dict[tuple[int, int], float]] = {m: {} for m in members}
    for r in rows:
        m = str(r["method"])
        if m in buckets:
            buckets[m][(int(r["seed"]), int(r["order_seed"]))] = float(r[col])
    if any(not buckets[m] for m in members):
        missing = [m for m in members if not buckets[m]]
        raise KeyError(f"存档中缺少成员：{missing}")
    common = sorted(set.intersection(*(set(buckets[m]) for m in members)))
    return {k: fmean(buckets[m][k] for m in members) for k in common}


def _group_summary_from_rows(rows: list[dict], members: tuple[str, ...]) -> dict:
    """将多种子成员的所有指标先按单元均值聚合，再取跨单元均值。"""
    selected = [r for r in rows if str(r["method"]) in members]
    if not selected:
        raise KeyError(f"找不到组成员：{members}")
    by_unit: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in selected:
        by_unit[(int(r["seed"]), int(r["order_seed"]))].append(r)
    unit_summaries = [_summarize_rows(urows) for _, urows in sorted(by_unit.items())]
    keys = [k for k in unit_summaries[0] if k not in {"n_runs", "early_upgrade_requests"}]
    out = {"n_units": len(unit_summaries), "members": list(members)}
    for k in keys:
        out[k] = fmean(us[k] for us in unit_summaries)
    return out


def _compare_pair(
    name: str,
    vals_a: dict[tuple[int, int], float],
    vals_b: dict[tuple[int, int], float],
) -> dict:
    common = sorted(set(vals_a) & set(vals_b))
    res = _paired_diff_metrics(common, vals_a, vals_b)
    mean_b = fmean(vals_b[k] for k in common)
    res["rel_pct_vs_b"] = (res["diff_mean"] / mean_b * 100.0) if abs(mean_b) > 1e-12 else 0.0
    res["label"] = name
    return res


def _build_regime_summary(
    label: str,
    new_rows: list[dict],
    new_key: str,
    ref_csv: Path,
    *,
    up2_csv: Path | None = None,
) -> dict:
    """构造单工况下的完整对照统计（含 Hetero-MAPPO 三种子均值与单种子）。"""
    ref_rows = read_csv_rows(ref_csv)
    new_cost = _group_unit_metric(new_rows, (new_key,))
    orig_cost = _group_unit_metric(ref_rows, (ORIG_BW_KEY,))
    hetero_cost = _group_unit_metric(ref_rows, HETERO_MEMBERS)

    summary = {
        "regime": label,
        "groups": {
            new_key: _summarize_rows([r for r in new_rows if str(r["method"]) == new_key]),
            ORIG_BW_KEY: _group_summary_from_rows(ref_rows, (ORIG_BW_KEY,)),
            "Hetero-MAPPO": _group_summary_from_rows(ref_rows, HETERO_MEMBERS),
        },
        "paired": {
            "Hetero-MAPPO_vs_new": _compare_pair("Hetero-MAPPO_vs_new", hetero_cost, new_cost),
            "new_vs_orig_bw": _compare_pair("new_vs_orig_bw", new_cost, orig_cost),
            "Hetero-MAPPO_vs_orig_bw": _compare_pair("Hetero-MAPPO_vs_orig_bw", hetero_cost, orig_cost),
        },
        "per_seed_vs_new": {},
    }
    if all(any(str(r["method"]) == m for r in ref_rows) for m in WOPEER_MEMBERS):
        wopeer_cost = _group_unit_metric(ref_rows, WOPEER_MEMBERS)
        summary["groups"]["w/o Peer"] = _group_summary_from_rows(ref_rows, WOPEER_MEMBERS)
        summary["paired"]["Hetero-MAPPO_vs_wopeer"] = _compare_pair(
            "Hetero-MAPPO_vs_wopeer", hetero_cost, wopeer_cost
        )
    for m in HETERO_MEMBERS:
        m_cost = _group_unit_metric(ref_rows, (m,))
        summary["per_seed_vs_new"][m] = _compare_pair(f"{m}_vs_new", m_cost, new_cost)

    if up2_csv is not None and up2_csv.is_file():
        up2_rows = read_csv_rows(up2_csv)
        up2_cost = _group_unit_metric(up2_rows, (UP2_KEY,))
        summary["groups"][UP2_KEY] = _group_summary_from_rows(up2_rows, (UP2_KEY,))
        summary["paired"]["new_vs_up2"] = _compare_pair("new_vs_up2", new_cost, up2_cost)
        summary["paired"]["Hetero-MAPPO_vs_up2"] = _compare_pair(
            "Hetero-MAPPO_vs_up2", hetero_cost, up2_cost
        )

    # 打印单工况关键对照，便于日志快速审阅
    g = summary["groups"]
    p_hm = summary["paired"]["Hetero-MAPPO_vs_new"]
    p_new = summary["paired"]["new_vs_orig_bw"]
    extra = ""
    if "new_vs_up2" in summary["paired"]:
        p_u2 = summary["paired"]["new_vs_up2"]
        extra = (
            f" | new-up2={p_u2['diff_mean']:+.3f} (p={p_u2['p_value']:.3g}, "
            f"wins={p_u2['wins']}/{p_u2['n_pairs']})"
        )
    print(
        f"[summary] {label:<18s} | orig={g[ORIG_BW_KEY]['cost_per_s']:.3f} | "
        f"new={g[new_key]['cost_per_s']:.3f} (sw={g[new_key]['switches']:.1f}, "
        f"isl={g[new_key]['isl_starts']:.1f}) | "
        f"Hetero={g['Hetero-MAPPO']['cost_per_s']:.3f} | "
        f"H-new={p_hm['diff_mean']:+.3f} [{p_hm['ci95_low']:.3f},{p_hm['ci95_high']:.3f}] "
        f"p={p_hm['p_value']:.3g} wins={p_hm['wins']}/{p_hm['n_pairs']} | "
        f"new-orig={p_new['diff_mean']:+.3f}{extra}",
        flush=True,
    )
    return summary


def freeze_pw_record(val_dir: Path, signature: str, reference_csv: Path) -> dict:
    """从落盘验证 CSV 构造同伴等待权重冻结记录，便于测试阶段独立复核。"""
    csv_path = val_dir / "main_perf_runs.csv"
    rows = read_csv_rows(csv_path)
    check_pairing_units(rows, reference_csv, VAL_SEEDS, [ORDER_SINGLE])
    return {
        **choose_pw_weight(rows),
        "upgrade_threshold_s": UPGRADE_THRESHOLD_S,
        "source_sha256": signature,
        "validation_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "order_seed": ORDER_SINGLE,
        "validation_seeds": list(VAL_SEEDS),
        "horizon": HORIZON,
    }


def run_stress_stage(args) -> dict:
    """阶段一：补跑允许提前升级的 BTRDR-BW（2 秒门槛）在 5 压力工况与 2 时延工况。"""
    base_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    signature = source_hash(args.config)
    total_all = sum(len(SENS_SEEDS) * len(o) for _, _, _, o in SENS_REGIMES) + len(SENS_SEEDS) * len(DELAY_MODES)
    done_offset = 0
    print(f"[0/{total_all}] 场景 B · 允许提前升级 BTRDR-BW（t=2s）压力与时延对照", flush=True)

    regimes_out: dict[str, dict] = {}
    for r_name, t_mult, p_mult, o_seeds in SENS_REGIMES:
        raw_var = build_scenario_b_variant(
            base_clean, traffic_scale_mult=t_mult, pat_dwell_scale=p_mult
        )
        methods = {
            UP2_KEY: {
                "kind": "btrdr_rand",
                "order_seed": int(o_seeds[0]),
                "use_lookahead": True,
                "proactive_trigger_s": 5.0,
                "bw_greedy": True,
                "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
                "action_digest": True,
            }
        }
        cur_total = len(SENS_SEEDS) * len(o_seeds)
        print(f"\n[stress] 工况 {r_name} (load={t_mult}x, pat_dwell={p_mult}x, orders={o_seeds})", flush=True)
        rep = evaluate_methods_parallel(
            raw_var,
            methods,
            list(SENS_SEEDS),
            until_s=HORIZON,
            max_steps=MAX_STEPS,
            order_seeds=o_seeds,
            num_workers=args.workers,
            compute_delay_mode="none",
            show_progress=True,
            on_run_complete=lambda n, _k, off=done_offset, tot=total_all, rn=r_name: print(
                f"[{off + n}/{tot}] {rn}", flush=True
            ),
        )
        _verify_eval_integrity(rep, HORIZON)
        out_dir = args.output_dir / r_name
        write_eval_outputs(rep, out_dir)
        ref_csv = args.reference_root / "eval_w5_sensitivity" / r_name / "main_perf_runs.csv"
        check_pairing_units(rep["runs"], ref_csv, SENS_SEEDS, o_seeds)
        regimes_out[r_name] = _build_regime_summary(r_name, rep["runs"], UP2_KEY, ref_csv)
        done_offset += cur_total

    delays_out: dict[str, dict] = {}
    for m_name, d_mode, d_scale, pf_ms in DELAY_MODES:
        methods = {
            UP2_KEY: {
                "kind": "btrdr_rand",
                "order_seed": ORDER_SINGLE,
                "use_lookahead": True,
                "proactive_trigger_s": 5.0,
                "bw_greedy": True,
                "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
                "action_digest": True,
            }
        }
        cur_total = len(SENS_SEEDS)
        print(f"\n[stress] 计算延迟工况 {m_name} (mode={d_mode})", flush=True)
        rep = evaluate_methods_parallel(
            base_clean,
            methods,
            list(SENS_SEEDS),
            until_s=HORIZON,
            max_steps=MAX_STEPS,
            order_seeds=[ORDER_SINGLE],
            num_workers=args.workers,
            compute_delay_mode=d_mode,
            compute_delay_scale=d_scale,
            per_flow_delay_ms=pf_ms,
            show_progress=True,
            on_run_complete=lambda n, _k, off=done_offset, tot=total_all, mn=m_name: print(
                f"[{off + n}/{tot}] {mn}", flush=True
            ),
        )
        _verify_eval_integrity(rep, HORIZON)
        out_dir = args.output_dir / m_name
        write_eval_outputs(rep, out_dir)
        ref_csv = args.reference_root / "eval_w5_delay" / m_name / "main_perf_runs.csv"
        check_pairing_units(rep["runs"], ref_csv, SENS_SEEDS, [ORDER_SINGLE])
        delays_out[m_name] = _build_regime_summary(m_name, rep["runs"], UP2_KEY, ref_csv)
        done_offset += cur_total

    summary = {
        "stage": "stress",
        "upgrade_threshold_s": UPGRADE_THRESHOLD_S,
        "source_sha256": signature,
        "horizon": HORIZON,
        "seeds": list(SENS_SEEDS),
        "regimes": regimes_out,
        "compute_delay": delays_out,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "stress_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{total_all}/{total_all}] 压力与时延对照完成，汇总已写入 {out_json}", flush=True)
    return summary


def run_pw_val_stage(args) -> dict:
    """阶段二：在验证集 301–305 上筛选并冻结同伴等待代价权重 λ。"""
    val_ref = args.reference_root / "eval_w5_3seed" / "val_eval_t2" / "main_perf_runs.csv"
    if not val_ref.is_file():
        raise FileNotFoundError(val_ref)
    signature = source_hash(args.config)
    raw = _load_clean_eval_raw(args.config, switch_weight=0.25, exempt_proactive_s=10.0)
    methods = {
        pw_method_key(w): {
            "kind": "btrdr_rand",
            "order_seed": ORDER_SINGLE,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
            "bw_greedy": True,
            "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
            "peer_wait_weight": float(w),
            "action_digest": True,
        }
        for w in PW_WEIGHTS
    }
    total = len(methods) * len(VAL_SEEDS)
    print(f"[0/{total}] 场景 B · 同伴等待代价权重验证 λ={PW_WEIGHTS}（门槛 {UPGRADE_THRESHOLD_S}s）", flush=True)
    rep = evaluate_methods_parallel(
        raw,
        methods,
        list(VAL_SEEDS),
        until_s=HORIZON,
        max_steps=MAX_STEPS,
        order_seeds=[ORDER_SINGLE],
        num_workers=args.workers,
        compute_delay_mode="none",
        show_progress=True,
        on_run_complete=lambda n, k: print(f"[{n}/{k}] 同伴等待权重验证", flush=True),
    )
    _verify_eval_integrity(rep, HORIZON)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_eval_outputs(rep, args.output_dir)
    protocol = {
        "stage": "pw_val",
        "seeds": list(VAL_SEEDS),
        "weights": list(PW_WEIGHTS),
        "upgrade_threshold_s": UPGRADE_THRESHOLD_S,
        "methods": methods,
        "environment": raw["environment"],
        "horizon": HORIZON,
        "source_sha256": signature,
        "max_steps": MAX_STEPS,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    record = freeze_pw_record(args.output_dir, signature, val_ref)
    freeze_path = args.output_dir / "frozen_pw.json"
    with freeze_path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"[{total}/{total}] 冻结权重 λ={record['peer_wait_weight']}，记录={record}", flush=True)
    return record


def run_pw_test_stage(args) -> dict:
    """阶段三：复核冻结记录后，在未见集与 5 个压力工况上评测唯一冻结权重 λ。"""
    val_dir = args.output_dir.parent / "pw_val"
    stress_dir = args.output_dir.parent / "stress"
    freeze_path = val_dir / "frozen_pw.json"
    val_ref = args.reference_root / "eval_w5_3seed" / "val_eval_t2" / "main_perf_runs.csv"
    signature = source_hash(args.config)
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if frozen != freeze_pw_record(val_dir, signature, val_ref):
        raise ValueError("同伴等待权重冻结记录与当前程序或原始验证数据不符")
    chosen_w = float(frozen["peer_wait_weight"])
    new_key = pw_method_key(chosen_w)

    base_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    total_all = len(TEST_SEEDS) + sum(len(SENS_SEEDS) * len(o) for _, _, _, o in SENS_REGIMES)
    done_offset = 0
    print(f"[0/{total_all}] 场景 B · 同伴等待代价冻结测试（t={UPGRADE_THRESHOLD_S}s, λ={chosen_w}）", flush=True)

    # 1) 未见测试集 2101–2120（20 局）
    unseen_methods = {
        new_key: {
            "kind": "btrdr_rand",
            "order_seed": ORDER_SINGLE,
            "use_lookahead": True,
            "proactive_trigger_s": 5.0,
            "bw_greedy": True,
            "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
            "peer_wait_weight": chosen_w,
            "action_digest": True,
        }
    }
    rep_u = evaluate_methods_parallel(
        base_clean,
        unseen_methods,
        list(TEST_SEEDS),
        until_s=HORIZON,
        max_steps=MAX_STEPS,
        order_seeds=[ORDER_SINGLE],
        num_workers=args.workers,
        compute_delay_mode="none",
        show_progress=True,
        on_run_complete=lambda n, _k, tot=total_all: print(f"[{n}/{tot}] unseen", flush=True),
    )
    _verify_eval_integrity(rep_u, HORIZON)
    out_u = args.output_dir / "unseen"
    write_eval_outputs(rep_u, out_u)
    unseen_ref = args.reference_root / "eval_w5_unseen" / "unseen_eval" / "main_perf_runs.csv"
    check_pairing_units(rep_u["runs"], unseen_ref, TEST_SEEDS, [ORDER_SINGLE])
    if any(float(r["switch_cost"]) != 0.0 for r in rep_u["runs"]):
        raise ValueError("测试阶段仍包含切换费")
    up2_unseen_csv = args.upgrade_archive_root / "test" / "main_perf_runs.csv"
    unseen_summary = _build_regime_summary(
        "unseen_20", rep_u["runs"], new_key, unseen_ref, up2_csv=up2_unseen_csv
    )
    done_offset += len(TEST_SEEDS)

    # 2) 五个压力工况 2101–2110（70 局）
    regimes_out: dict[str, dict] = {}
    for r_name, t_mult, p_mult, o_seeds in SENS_REGIMES:
        raw_var = build_scenario_b_variant(
            base_clean, traffic_scale_mult=t_mult, pat_dwell_scale=p_mult
        )
        methods = {
            new_key: {
                "kind": "btrdr_rand",
                "order_seed": int(o_seeds[0]),
                "use_lookahead": True,
                "proactive_trigger_s": 5.0,
                "bw_greedy": True,
                "upgrade_min_saving_s": UPGRADE_THRESHOLD_S,
                "peer_wait_weight": chosen_w,
                "action_digest": True,
            }
        }
        cur_total = len(SENS_SEEDS) * len(o_seeds)
        print(f"\n[pw_test] 工况 {r_name} (load={t_mult}x, pat_dwell={p_mult}x, orders={o_seeds})", flush=True)
        rep = evaluate_methods_parallel(
            raw_var,
            methods,
            list(SENS_SEEDS),
            until_s=HORIZON,
            max_steps=MAX_STEPS,
            order_seeds=o_seeds,
            num_workers=args.workers,
            compute_delay_mode="none",
            show_progress=True,
            on_run_complete=lambda n, _k, off=done_offset, tot=total_all, rn=r_name: print(
                f"[{off + n}/{tot}] {rn}", flush=True
            ),
        )
        _verify_eval_integrity(rep, HORIZON)
        write_eval_outputs(rep, args.output_dir / r_name)
        ref_csv = args.reference_root / "eval_w5_sensitivity" / r_name / "main_perf_runs.csv"
        check_pairing_units(rep["runs"], ref_csv, SENS_SEEDS, o_seeds)
        up2_csv = stress_dir / r_name / "main_perf_runs.csv"
        regimes_out[r_name] = _build_regime_summary(
            r_name, rep["runs"], new_key, ref_csv, up2_csv=up2_csv
        )
        done_offset += cur_total

    summary = {
        "stage": "pw_test",
        "frozen_pw": frozen,
        "method_key": new_key,
        "source_sha256": signature,
        "unseen": unseen_summary,
        "regimes": regimes_out,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "pw_test_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{total_all}/{total_all}] 同伴等待代价冻结测试完成，汇总已写入 {out_json}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("stress", "pw_val", "pw_test"))
    parser.add_argument("--config", type=Path, default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"))
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument(
        "--upgrade-archive-root",
        type=Path,
        default=Path("outputs/bw-upgrade-1219-r1"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if not (has_cpp_btrdr() and has_cpp_pat()):
        raise RuntimeError("须使用原有 C++ 搜索与捕获扩展")
    if not 1 <= args.workers <= 20:
        raise ValueError("工作进程数须在 1 至 20 之间")
    if args.output_dir.name != args.stage:
        raise ValueError("任务输出目录末级须与阶段名一致")
    if args.stage == "stress":
        run_stress_stage(args)
    elif args.stage == "pw_val":
        run_pw_val_stage(args)
    else:
        run_pw_test_stage(args)


if __name__ == "__main__":
    main()
