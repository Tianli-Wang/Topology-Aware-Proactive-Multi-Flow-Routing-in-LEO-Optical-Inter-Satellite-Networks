"""场景 B 全新未见种子盲测与系统参数敏感性（负载强度、PAT 捕获时长、随机决策顺序）统一评测脚本。

复用既有干净服务质量口径（switch=0.0, pat_start=0.0）与 C++ 并行闭环评测引擎：
1. `--suite unseen`：在从未参与任何调参与归因的全新业务种子（默认 2101–2120）上，
   同台评估四级工程基线与冻结的模型检查点，输出配对统计与 Holm 多重检验校正。
2. `--suite sensitivity`：在负载倍率（0.7× / 1.3×）、激光扫描驻留时长（0.5× / 2.0×，即快/慢 PAT）
   及多组随机决策顺位（默认 order_seed = 17, 29, 43）五个压力工况下运行冻结模型，
   验证相对强基线与消融对照的鲁棒优势边界。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy import stats

from eval_hetbw import (
    _decomposed_rows,
    _make_baseline_methods,
    _parse_kv_specs,
    print_hetbw_table,
)
from eval_purerl_v3 import _load_clean_eval_raw, _verify_eval_integrity
from leo_routing.core.pat import FOUPATConfig
from leo_routing.experiment.phase3 import evaluate_methods_parallel, write_eval_outputs

DEFAULT_DWELL_S = FOUPATConfig().dwell_s


def build_scenario_b_variant(
    base_raw: dict,
    *,
    traffic_scale_mult: float = 1.0,
    pat_dwell_scale: float = 1.0,
) -> dict:
    """深拷贝干净评估配置并按倍率构造负载强度或 FOU–PAT 扫描时长变体。"""
    if traffic_scale_mult <= 0.0:
        raise ValueError(f"traffic_scale_mult 必须为正数：{traffic_scale_mult}")
    if pat_dwell_scale <= 0.0:
        raise ValueError(f"pat_dwell_scale 必须为正数：{pat_dwell_scale}")

    cfg = deepcopy(base_raw)
    scen = cfg.setdefault("scenario", {})
    base_scale = float(scen.get("traffic_scale", 1.0))
    scen["traffic_scale"] = base_scale * float(traffic_scale_mult)

    env = cfg.setdefault("environment", {})
    if abs(float(pat_dwell_scale) - 1.0) > 1e-12:
        fou_pat = dict(env.get("fou_pat") or {})
        base_dwell = float(fou_pat.get("dwell_s", DEFAULT_DWELL_S))
        fou_pat["dwell_s"] = base_dwell * float(pat_dwell_scale)
        # 构造前即校验证书级物理参数合法性，避免远端跑半途才报错
        FOUPATConfig(**fou_pat)
        env["fou_pat"] = fou_pat
    return cfg


def _parse_group_specs(items: list[str] | None) -> dict[str, list[str]]:
    """解析 `显示组名=成员1,成员2,...` 参数，用于跨训练种子先迹内平均再配对。"""
    groups: dict[str, list[str]] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--group 参数须采用 GROUP=m1,m2 格式：{item!r}")
        name, raw_members = item.split("=", 1)
        name = name.strip()
        members = [m.strip() for m in raw_members.split(",") if m.strip()]
        if not name or not members:
            raise ValueError(f"--group 组名与成员均不能为空：{item!r}")
        groups[name] = members
    return groups


def _paired_diff_metrics(
    pair_keys: list[tuple[int, int]],
    vals_a: dict[tuple[int, int], float],
    vals_b: dict[tuple[int, int], float],
) -> dict:
    """按严格配对单元 (seed, order_seed) 计算双向配对 t 检验、置信区间、胜负与留一敏感性。"""
    diffs = np.asarray([vals_a[k] - vals_b[k] for k in pair_keys], dtype=float)
    n = int(len(diffs))
    if n < 2:
        raise ValueError(f"配对统计至少需要 2 个样本单元，当前为 {n}")
    mean_d = float(diffs.mean())
    med_d = float(np.median(diffs))
    sd_d = float(diffs.std(ddof=1))
    se_d = sd_d / float(np.sqrt(n))
    t_stat, p_val = stats.ttest_1samp(diffs, 0.0)
    if se_d > 0.0:
        ci_low, ci_high = stats.t.interval(0.95, n - 1, loc=mean_d, scale=se_d)
    else:
        ci_low, ci_high = mean_d, mean_d
    wins = int(np.sum(diffs < 0.0))
    losses = int(np.sum(diffs > 0.0))
    ties = int(n - wins - losses)
    loo = (float(diffs.sum()) - diffs) / float(n - 1)
    return {
        "n_pairs": n,
        "diff_mean": mean_d,
        "diff_median": med_d,
        "diff_sd": sd_d,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "loo_min": float(loo.min()),
        "loo_max": float(loo.max()),
    }


def summarize_grouped_paired(
    runs: list[dict],
    groups: dict[str, list[str]],
    *,
    ref_name: str = "btrdr_bw_greedy",
    peer_group_name: str = "w/o Peer",
    main_group_name: str = "Hetero-MAPPO",
) -> dict:
    """将跨训练种子的评估结果先按 (seed, order_seed) 迹内均值聚合，再执行配对对照与 Holm 校正。"""
    # 建立 raw method -> {(seed, order_seed): J_T}
    by_method: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    for row in runs:
        m = str(row["method"])
        s = int(row["seed"])
        o = int(row.get("order_seed", 17))
        by_method[m][(s, o)] = float(row["cost_per_physical_second"])

    resolved_groups: dict[str, list[str]] = dict(groups)
    if ref_name not in resolved_groups and ref_name in by_method:
        resolved_groups[ref_name] = [ref_name]
    # 若某些成员未在任何 group 中但确实出现在 runs 里，保留各自单例比较
    grouped_members = {m for ms in resolved_groups.values() for m in ms}
    for m in sorted(by_method):
        if m not in grouped_members and m not in resolved_groups:
            resolved_groups[m] = [m]

    group_unit_costs: dict[str, dict[tuple[int, int], float]] = {}
    for gname, members in resolved_groups.items():
        missing = [m for m in members if m not in by_method]
        if missing:
            raise KeyError(f"组 {gname} 缺少评测结果成员：{missing}")
        common_keys = set.intersection(*(set(by_method[m].keys()) for m in members))
        if not common_keys:
            raise ValueError(f"组 {gname} 成员间没有公共的 (seed, order_seed) 配对单元")
        group_unit_costs[gname] = {
            k: float(statistics.fmean(by_method[m][k] for m in members))
            for k in sorted(common_keys)
        }

    ref_keys = sorted(group_unit_costs[ref_name].keys())
    group_stats: dict[str, dict] = {}
    for gname, umap in group_unit_costs.items():
        vals = [umap[k] for k in sorted(umap)]
        group_stats[gname] = {
            "members": resolved_groups[gname],
            "n_units": len(vals),
            "cost_mean": float(statistics.fmean(vals)),
            "cost_sd": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        }

    paired_vs_ref: dict[str, dict] = {}
    for gname in resolved_groups:
        if gname == ref_name:
            continue
        common = sorted(set(group_unit_costs[gname]) & set(ref_keys))
        paired_vs_ref[f"{gname}_vs_{ref_name}"] = _paired_diff_metrics(
            common, group_unit_costs[gname], group_unit_costs[ref_name]
        )

    extra_pairs: dict[str, dict] = {}
    if main_group_name in group_unit_costs and peer_group_name in group_unit_costs:
        common_mp = sorted(
            set(group_unit_costs[main_group_name]) & set(group_unit_costs[peer_group_name])
        )
        extra_pairs[f"{main_group_name}_vs_{peer_group_name}"] = _paired_diff_metrics(
            common_mp,
            group_unit_costs[main_group_name],
            group_unit_costs[peer_group_name],
        )

    # 对主方法与关键对照（BTRDR-BW 与 w/o Peer）执行 Holm 逐步拒绝校正
    holm_adjusted: dict[str, float] = {}
    holm_targets: list[tuple[str, float]] = []
    main_ref_key = f"{main_group_name}_vs_{ref_name}"
    main_peer_key = f"{main_group_name}_vs_{peer_group_name}"
    if main_ref_key in paired_vs_ref:
        holm_targets.append((main_ref_key, paired_vs_ref[main_ref_key]["p_value"]))
    if main_peer_key in extra_pairs:
        holm_targets.append((main_peer_key, extra_pairs[main_peer_key]["p_value"]))
    if holm_targets:
        k_num = len(holm_targets)
        raw_p = np.asarray([p for _, p in holm_targets], dtype=float)
        order = np.argsort(raw_p)
        adj = np.maximum.accumulate(raw_p[order] * np.arange(k_num, 0, -1))
        adj = np.minimum(adj, 1.0)
        restored = adj[np.argsort(order)]
        for (lbl, _), p_adj in zip(holm_targets, restored):
            holm_adjusted[lbl] = float(p_adj)

    return {
        "ref_name": ref_name,
        "group_stats": group_stats,
        "paired_vs_ref": paired_vs_ref,
        "extra_pairs": extra_pairs,
        "holm_adjusted_p": holm_adjusted,
    }


def _build_eval_methods(
    *,
    order_seed: int,
    include_all_baselines: bool,
    ckpts: dict[str, Path],
) -> dict[str, dict]:
    """组装评测方法集合（工程对比基线 + 冻结神经网络检查点）。"""
    all_base = _make_baseline_methods(order_seed)
    if include_all_baselines:
        methods = dict(all_base)
    else:
        methods = {
            "btrdr_rand": all_base["btrdr_rand"],
            "btrdr_bw_greedy": all_base["btrdr_bw_greedy"],
        }
    for name, path in ckpts.items():
        methods[name] = {
            "kind": "checkpoint",
            "path": str(path),
            "deterministic": True,
            "order_seed": order_seed,
        }
    return methods


def _print_grouped_summary(title: str, stats_dict: dict) -> None:
    """将聚合后的组均值与配对统计直观打印到日志。"""
    print(f"\n--- {title} 组聚合统计 ---", flush=True)
    for gname, gs in stats_dict["group_stats"].items():
        print(
            f"  {gname:<16s} (n={gs['n_units']}): J_T = {gs['cost_mean']:.3f} +/- {gs['cost_sd']:.3f}",
            flush=True,
        )
    for lbl, p in {**stats_dict["paired_vs_ref"], **stats_dict["extra_pairs"]}.items():
        print(
            f"  {lbl:<32s}: diff={p['diff_mean']:+.3f} CI=[{p['ci95_low']:.3f},{p['ci95_high']:.3f}] "
            f"t={p['t_stat']:.3f} p={p['p_value']:.3e} wins={p['wins']}/{p['n_pairs']} "
            f"LOO=[{p['loo_min']:.3f},{p['loo_max']:.3f}]",
            flush=True,
        )
    if stats_dict["holm_adjusted_p"]:
        print(f"  Holm adjusted p: {stats_dict['holm_adjusted_p']}", flush=True)


def run_unseen_suite(args) -> dict:
    """套件一：在全新未见业务种子（默认 2101–2120）上进行全量盲测验证。"""
    raw_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    ckpts = _parse_kv_specs(args.ckpt)
    groups = _parse_group_specs(args.group)
    methods = _build_eval_methods(
        order_seed=int(args.order_seeds[0]),
        include_all_baselines=True,
        ckpts=ckpts,
    )

    print(
        f"[robust_unseen] 启动 {len(args.seeds)} 未见种子 ({args.seeds[0]}..{args.seeds[-1]}) "
        f"全量盲测，方法={list(methods)}...",
        flush=True,
    )
    rep = evaluate_methods_parallel(
        raw_clean,
        methods,
        list(args.seeds),
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=[int(args.order_seeds[0])],
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep, float(args.until))
    out_eval = args.output_dir / "unseen_eval"
    write_eval_outputs(rep, out_eval)

    rows = _decomposed_rows(rep["summary"], until_s=float(args.until))
    print_hetbw_table(
        f"未见种子盲测结果 ({args.seeds[0]}..{args.seeds[-1]}, {args.until:g}s)", rows
    )
    grouped = summarize_grouped_paired(rep["runs"], groups, ref_name="btrdr_bw_greedy")
    _print_grouped_summary("未见种子", grouped)

    report = {
        "suite": "unseen",
        "config": str(args.config),
        "seeds": list(args.seeds),
        "order_seeds": [int(args.order_seeds[0])],
        "until_s": float(args.until),
        "paired_arrivals_verified": rep["paired_arrivals_verified"],
        "total_invalid": rep["total_invalid"],
        "summary": rep["summary"],
        "decomposed": rows,
        "grouped_stats": grouped,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "unseen_report.json"
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[robust_unseen] 报告已写入：{out_json}", flush=True)
    return report


def run_sensitivity_suite(args) -> dict:
    """套件二：负载倍率、PAT 捕获时长与随机决策顺位鲁棒性压力测试。"""
    base_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    ckpts = _parse_kv_specs(args.ckpt)
    groups = _parse_group_specs(args.group)
    multi_order = list(args.order_seeds) if len(args.order_seeds) > 1 else [17, 29, 43]

    regimes = [
        ("load_0.7x", 0.7, 1.0, [int(multi_order[0])]),
        ("load_1.3x", 1.3, 1.0, [int(multi_order[0])]),
        ("pat_fast_0.5x", 1.0, 0.5, [int(multi_order[0])]),
        ("pat_slow_2.0x", 1.0, 2.0, [int(multi_order[0])]),
        ("order_multi", 1.0, 1.0, multi_order),
    ]

    regime_reports: dict[str, dict] = {}
    for r_name, t_mult, p_mult, o_seeds in regimes:
        raw_var = build_scenario_b_variant(
            base_clean, traffic_scale_mult=t_mult, pat_dwell_scale=p_mult
        )
        methods = _build_eval_methods(
            order_seed=int(o_seeds[0]),
            include_all_baselines=False,
            ckpts=ckpts,
        )
        print(
            f"\n[robust_sens] 运行工况 {r_name} (load={t_mult}x, pat_dwell={p_mult}x, "
            f"seeds={args.seeds[0]}..{args.seeds[-1]}, order_seeds={o_seeds})...",
            flush=True,
        )
        rep = evaluate_methods_parallel(
            raw_var,
            methods,
            list(args.seeds),
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=o_seeds,
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep, float(args.until))
        write_eval_outputs(rep, args.output_dir / r_name)

        rows = _decomposed_rows(rep["summary"], until_s=float(args.until))
        print_hetbw_table(f"敏感性工况：{r_name}", rows)
        grouped = summarize_grouped_paired(rep["runs"], groups, ref_name="btrdr_bw_greedy")
        _print_grouped_summary(r_name, grouped)
        regime_reports[r_name] = {
            "traffic_scale_mult": t_mult,
            "pat_dwell_scale": p_mult,
            "order_seeds": o_seeds,
            "paired_arrivals_verified": rep["paired_arrivals_verified"],
            "total_invalid": rep["total_invalid"],
            "decomposed": rows,
            "grouped_stats": grouped,
        }

    report = {
        "suite": "sensitivity",
        "config": str(args.config),
        "seeds": list(args.seeds),
        "until_s": float(args.until),
        "regimes": regime_reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "sensitivity_report.json"
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[robust_sens] 汇总报告已写入：{out_json}", flush=True)
    return report


def run_compute_delay_suite(args) -> dict:
    """套件三：注入控制面实测决策壁钟时间或固定逐流计算延迟，评估实时控制面鲁棒性。"""
    raw_clean = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    ckpts = _parse_kv_specs(args.ckpt)
    groups = _parse_group_specs(args.group)
    o_seed = int(args.order_seeds[0])
    methods = _build_eval_methods(
        order_seed=o_seed,
        include_all_baselines=False,
        ckpts=ckpts,
    )

    modes = [
        ("delay_measured", "measured", 1.0, 15.0),
        ("delay_per_flow_15ms", "per_flow", 1.0, 15.0),
    ]
    mode_reports: dict[str, dict] = {}
    for m_name, d_mode, d_scale, pf_ms in modes:
        print(
            f"\n[robust_delay] 运行控制面计算延迟工况 {m_name} (mode={d_mode}, "
            f"seeds={args.seeds[0]}..{args.seeds[-1]})...",
            flush=True,
        )
        rep = evaluate_methods_parallel(
            raw_clean,
            methods,
            list(args.seeds),
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=[o_seed],
            num_workers=int(args.workers),
            compute_delay_mode=d_mode,
            compute_delay_scale=d_scale,
            per_flow_delay_ms=pf_ms,
            show_progress=True,
        )
        _verify_eval_integrity(rep, float(args.until))
        write_eval_outputs(rep, args.output_dir / m_name)
        rows = _decomposed_rows(rep["summary"], until_s=float(args.until))
        print_hetbw_table(f"计算延迟工况：{m_name}", rows)
        grouped = summarize_grouped_paired(rep["runs"], groups, ref_name="btrdr_bw_greedy")
        _print_grouped_summary(m_name, grouped)
        mode_reports[m_name] = {
            "compute_delay_mode": d_mode,
            "paired_arrivals_verified": rep["paired_arrivals_verified"],
            "total_invalid": rep["total_invalid"],
            "decomposed": rows,
            "grouped_stats": grouped,
        }

    report = {
        "suite": "compute_delay",
        "config": str(args.config),
        "seeds": list(args.seeds),
        "order_seeds": [o_seed],
        "until_s": float(args.until),
        "modes": mode_reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "compute_delay_report.json"
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[robust_delay] 报告已写入：{out_json}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="场景 B 未见种子盲测与参数敏感性评测")
    parser.add_argument("--suite", choices=("unseen", "sensitivity", "compute_delay"), required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=7200)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--ckpt", action="append", default=[], help="冻结检查点，格式 NAME=PATH")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="多种子归组配对统计，格式 GROUP=m1,m2,m3",
    )
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = (
            list(range(2101, 2121)) if args.suite == "unseen" else list(range(2101, 2111))
        )
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.suite == "unseen":
        run_unseen_suite(args)
    elif args.suite == "sensitivity":
        run_sensitivity_suite(args)
    else:
        run_compute_delay_suite(args)


if __name__ == "__main__":
    main(sys.argv[1:])
