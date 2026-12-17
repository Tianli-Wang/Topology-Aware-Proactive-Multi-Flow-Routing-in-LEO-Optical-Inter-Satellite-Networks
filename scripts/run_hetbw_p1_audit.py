"""场景 B P1 并发编排与聚合脚本：量化主动切换自身/同伴收益分解、分层对比、窗口敏感性与多未来稳定性。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import statistics

from hetbw_switch_replay import main as replay_main
from leo_routing.core.progress import make_progress

_METRICS = (
    "gain",
    "self_gain",
    "peer_gain",
    "self_wait_gain",
    "self_intr_gain",
    "self_delay_gain",
    "peer_wait_gain",
    "peer_elephant_wait_gain",
    "peer_mice_wait_gain",
    "peer_intr_gain",
    "peer_elephant_intr_gain",
    "peer_mice_intr_gain",
    "peer_delay_gain",
    "extra_switches",
    "extra_pat",
    "net",
)

_QUADRANTS = (
    "win_win",
    "selfish_net_pos",
    "selfish_harmful",
    "altruistic_net_pos",
    "altruistic_net_neg",
    "lose_lose",
    "neutral",
)

_DIAGNOSTIC_SEEDS = frozenset({1102, 1113, 1108})


def _sign_label(val: float, eps: float = 1e-9) -> int:
    """将连续收益映射为三值符号 (+1 / 0 / -1)，用于跨窗口与跨未来一致性判定。"""
    if val > eps:
        return 1
    if val < -eps:
        return -1
    return 0


def _summarize_group(rows: list[dict]) -> dict:
    """对一组配对决策样本聚合分项均值、中位数、四象限分布与净伤害占比。"""
    n = len(rows)
    if n == 0:
        return {"count": 0, "means": {}, "medians": {}, "quadrants": {}, "rates": {}}

    means, medians = {}, {}
    for key in _METRICS:
        vals = [float(r[key]) for r in rows if key in r]
        if vals:
            means[key] = statistics.fmean(vals)
            medians[key] = statistics.median(vals)

    quad_counts = {q: 0 for q in _QUADRANTS}
    for r in rows:
        q = r.get("quadrant")
        if q in quad_counts:
            quad_counts[q] += 1
    quad_shares = {q: c / n for q, c in quad_counts.items()}

    gains = [float(r["gain"]) for r in rows if "gain" in r]
    nets = [float(r["net"]) for r in rows if "net" in r]
    rates = {
        "positive_gain_rate": sum(1 for v in gains if v > 0.0) / len(gains) if gains else 0.0,
        "harmful_gain_rate": sum(1 for v in gains if v < 0.0) / len(gains) if gains else 0.0,
        "positive_net_rate": sum(1 for v in nets if v > 0.0) / len(nets) if nets else 0.0,
        "harmful_net_rate": sum(1 for v in nets if v < 0.0) / len(nets) if nets else 0.0,
        "selfish_harmful_rate": quad_counts["selfish_harmful"] / n,
    }
    return {
        "count": n,
        "means": means,
        "medians": medians,
        "quadrants": {"counts": quad_counts, "shares": quad_shares},
        "rates": rates,
    }


def _split_switched(rows: list[dict]) -> dict:
    """分别统计全部、实际主动切换 (switched=True) 与实际保持 (switched=False) 三组样本。"""
    return {
        "all": _summarize_group(rows),
        "switched_true": _summarize_group([r for r in rows if r.get("switched") is True]),
        "switched_false": _summarize_group([r for r in rows if r.get("switched") is False]),
    }


def _horizon_sensitivity(rows: list[dict]) -> dict:
    """统计多时间窗口（如 30/60/120 秒）下总物理收益的稳定性与跨窗口符号一致率。"""
    subset = [r for r in rows if isinstance(r.get("by_horizon_labels"), dict) and r["by_horizon_labels"]]
    if not subset:
        return {"count": 0, "by_horizon": {}, "sign_agreements": {}}

    all_keys = sorted({k for r in subset for k in r["by_horizon_labels"].keys()}, key=lambda x: float(x))
    by_horizon = {}
    for hk in all_keys:
        h_rows = [r["by_horizon_labels"][hk] for r in subset if hk in r["by_horizon_labels"]]
        if not h_rows:
            continue
        by_horizon[hk] = {
            "count": len(h_rows),
            "mean_gain": statistics.fmean(float(x["gain"]) for x in h_rows),
            "mean_self_gain": statistics.fmean(float(x["self_gain"]) for x in h_rows) if "self_gain" in h_rows[0] else None,
            "mean_peer_gain": statistics.fmean(float(x["peer_gain"]) for x in h_rows) if "peer_gain" in h_rows[0] else None,
            "mean_net": statistics.fmean(float(x["net"]) for x in h_rows),
            "positive_gain_rate": sum(1 for x in h_rows if float(x["gain"]) > 0.0) / len(h_rows),
        }

    # 统计常见 30/60/120 窗口两两及全部窗口的符号一致率
    def _agree(keys_to_check: list[str]) -> float | None:
        valid = [r["by_horizon_labels"] for r in subset if all(k in r["by_horizon_labels"] for k in keys_to_check)]
        if not valid:
            return None
        matches = sum(
            1
            for hdict in valid
            if len({_sign_label(float(hdict[k]["gain"])) for k in keys_to_check}) == 1
        )
        return matches / len(valid)

    sign_agreements: dict[str, float | None] = {}
    for a, b in zip(all_keys, all_keys[1:]):
        sign_agreements[f"sign_agree_{a}_{b}"] = _agree([a, b])
    if len(all_keys) >= 2:
        sign_agreements["sign_agree_all"] = _agree(all_keys)

    return {
        "count": len(subset),
        "by_horizon": by_horizon,
        "sign_agreements": sign_agreements,
    }


def _stability_subset(rows: list[dict]) -> dict:
    """对给定样本子集计算跨未来重复采样的符号一致率与信噪比 (between_std / mean_within_std)。"""
    n = len(rows)
    if n == 0:
        return {"count": 0}
    mean_gains = [float(r["stability"]["mean_gain"]) for r in rows]
    within_stds_gain = [float(r["stability"]["std_gain"]) for r in rows]
    mean_nets = [float(r["stability"]["mean_net"]) for r in rows]
    within_stds_net = [float(r["stability"]["std_net"]) for r in rows]

    mean_w_gain = statistics.fmean(within_stds_gain)
    between_gain = statistics.stdev(mean_gains) if n > 1 else 0.0
    mean_w_net = statistics.fmean(within_stds_net)
    between_net = statistics.stdev(mean_nets) if n > 1 else 0.0
    return {
        "count": n,
        "same_sign_gain_rate": sum(1 for r in rows if r["stability"].get("all_same_sign_gain")) / n,
        "same_sign_net_rate": sum(1 for r in rows if r["stability"].get("all_same_sign_net")) / n,
        "mean_within_std_gain": mean_w_gain,
        "between_std_gain": between_gain,
        "snr_gain": (between_gain / mean_w_gain) if mean_w_gain > 1e-12 else None,
        "mean_within_std_net": mean_w_net,
        "between_std_net": between_net,
        "snr_net": (between_net / mean_w_net) if mean_w_net > 1e-12 else None,
    }


def _replica_stability(rows: list[dict], margin: float) -> dict:
    """检验反事实收益标签在多组独立未来 PAT 与决策顺位随机扰动下的稳定度。"""
    subset = [r for r in rows if isinstance(r.get("stability"), dict) and r["stability"].get("gains")]
    if not subset:
        return {"all": {"count": 0}}
    return {
        "all": _stability_subset(subset),
        "r0_abs_gt_margin": _stability_subset(
            [r for r in subset if abs(float(r["stability"]["gains"][0])) > margin]
        ),
        "mean_abs_gt_margin": _stability_subset(
            [r for r in subset if abs(float(r["stability"]["mean_gain"])) > margin]
        ),
    }


def _price_sensitivity(
    rows: list[dict],
    price_grid: tuple[tuple[float, float], ...],
    margin: float,
) -> dict:
    """评估不同资源切换/PAT 惩罚价格下净收益正负例比例变化。"""
    out = {}
    for sw_p, pat_p in price_grid:
        key = f"sw_{sw_p:g}_pat_{pat_p:g}"
        part = {}
        for label_key, grp in (
            ("all", rows),
            ("switched_true", [r for r in rows if r.get("switched") is True]),
            ("switched_false", [r for r in rows if r.get("switched") is False]),
        ):
            n = len(grp)
            if n == 0:
                part[label_key] = {"count": 0}
                continue
            nets = [
                float(r["gain"]) - sw_p * float(r["extra_switches"]) - pat_p * float(r["extra_pat"])
                for r in grp
            ]
            part[label_key] = {
                "count": n,
                "mean_net": statistics.fmean(nets),
                "net_pos_rate": sum(1 for v in nets if v > 0.0) / n,
                "net_neg_margin_rate": sum(1 for v in nets if v < -margin) / n,
            }
        out[key] = part
    return out


def summarize_p1(
    records: list[dict],
    *,
    margin: float = 0.5,
    price_grid: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.25, 0.05), (0.5, 0.1)),
) -> dict:
    """聚合 P1 全量归因统计结果，包含整体分解、分模型明细、决策情境分层与稳定性指标。"""
    models = sorted({str(r.get("model", "unknown")) for r in records})
    by_model = {
        m: _split_switched([r for r in records if str(r.get("model", "unknown")) == m])
        for m in models
    }

    # 按关键业务/链路/种子属性划分对照分层
    def _ctx(r: dict, key: str, default=None):
        return (r.get("context") or {}).get(key, default)

    by_seed = {}
    for s in sorted({int(r["seed"]) for r in records if "seed" in r}):
        by_seed[str(s)] = _split_switched([r for r in records if int(r.get("seed", -1)) == s])

    stratified = {
        "seed_group": {
            "diagnostic": _split_switched([r for r in records if int(r.get("seed", -1)) in _DIAGNOSTIC_SEEDS]),
            "auxiliary": _split_switched([r for r in records if int(r.get("seed", -1)) not in _DIAGNOSTIC_SEEDS]),
        },
        "by_seed": by_seed,
        "expiring": {
            "expiring_necessary": _split_switched([r for r in records if _ctx(r, "is_expiring_necessary") is True]),
            "non_expiring": _split_switched([r for r in records if _ctx(r, "is_expiring_necessary") is False]),
        },
        "flow_class": {
            "elephant": _split_switched([r for r in records if _ctx(r, "flow_class") == "elephant"]),
            "mice": _split_switched([r for r in records if _ctx(r, "flow_class") == "mice"]),
        },
        "throttled": {
            "throttled": _split_switched([r for r in records if _ctx(r, "flow_is_throttled") is True]),
            "unthrottled": _split_switched([r for r in records if _ctx(r, "flow_is_throttled") is False]),
        },
        "wider_target": {
            "wider_target": _split_switched([r for r in records if _ctx(r, "target_is_wider") is True]),
            "non_wider_target": _split_switched([r for r in records if _ctx(r, "target_is_wider") is False]),
        },
    }

    horizon_sens = {
        "all": _horizon_sensitivity(records),
        "switched_true": _horizon_sensitivity([r for r in records if r.get("switched") is True]),
        "switched_false": _horizon_sensitivity([r for r in records if r.get("switched") is False]),
    }

    return {
        "total_records": len(records),
        "overall": _split_switched(records),
        "by_model": by_model,
        "stratified": stratified,
        "horizon_sensitivity": horizon_sens,
        "replica_stability": {
            "all": _replica_stability(records, margin),
            "switched_true": _replica_stability([r for r in records if r.get("switched") is True], margin),
            "switched_false": _replica_stability([r for r in records if r.get("switched") is False], margin),
        },
        "price_sensitivity": _price_sensitivity(records, price_grid, margin),
    }


def _run_shard(task: dict) -> list[dict]:
    """子进程执行单个 (模型, 种子, 时间段分片) 的 P1 配对回放并读取落盘结果。"""
    replay_main(task["argv"])
    rows = []
    with (task["shard_dir"] / "pairs.jsonl").open(encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["model"] = task["method"]
            rows.append(row)
    return rows


def _print_summary(summary: dict) -> None:
    """将核心 P1 自身/同伴收益分解与稳定性结果输出到终端日志。"""
    print("\n================ P1 主动切换自身/同伴收益分解总结 ================")
    print(f"Total records: {summary['total_records']}")
    for tag, grp in (("OVERALL-SWITCHED(True)", summary["overall"]["switched_true"]),
                     ("OVERALL-KEEP(False)", summary["overall"]["switched_false"])):
        m = grp["means"]
        r = grp["rates"]
        qc = grp["quadrants"].get("counts", {})
        print(
            f"[{tag}] n={grp['count']} | gain={m.get('gain', 0):.3f} "
            f"(self={m.get('self_gain', 0):.3f}, peer={m.get('peer_gain', 0):.3f}: "
            f"wait={m.get('peer_wait_gain', 0):.3f}[ele={m.get('peer_elephant_wait_gain', 0):.3f}/mice={m.get('peer_mice_wait_gain', 0):.3f}], "
            f"intr={m.get('peer_intr_gain', 0):.3f}[ele={m.get('peer_elephant_intr_gain', 0):.3f}/mice={m.get('peer_mice_intr_gain', 0):.3f}], "
            f"delay={m.get('peer_delay_gain', 0):.3f}) | "
            f"dSW={m.get('extra_switches', 0):.2f} dPAT={m.get('extra_pat', 0):.2f} net={m.get('net', 0):.3f}"
        )
        print(
            f"  quadrants={qc} | harmful_gain={r.get('harmful_gain_rate', 0):.3f} "
            f"selfish_harmful={r.get('selfish_harmful_rate', 0):.3f} pos_net={r.get('positive_net_rate', 0):.3f}"
        )
    hs = summary["horizon_sensitivity"]["switched_true"]
    print(f"[HORIZON SWITCHED(True)] n={hs['count']} agree={hs['sign_agreements']}")
    for hk, hv in hs.get("by_horizon", {}).items():
        print(f"  H={hk}s: mean_gain={hv['mean_gain']:.3f}, self={hv['mean_self_gain']:.3f}, peer={hv['mean_peer_gain']:.3f}, pos_rate={hv['positive_gain_rate']:.3f}")
    rs = summary["replica_stability"]["all"]
    print(f"[REPLICA STABILITY ALL] {rs}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, action="append", required=True, metavar=("METHOD", "CHECKPOINT"))
    parser.add_argument("--config", type=Path, default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1102, 1113, 1108, 4001, 4002, 4003])
    parser.add_argument("--order-seed", type=int, default=17)
    parser.add_argument("--horizon", type=float, default=60.0)
    parser.add_argument("--horizons", type=float, nargs="+", default=[30.0, 60.0, 120.0])
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--bins-per-shard", type=int, default=2)
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--switch-price", type=float, default=0.25)
    parser.add_argument("--pat-price", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.bins < 1 or args.bins_per_shard < 1 or args.workers < 1:
        parser.error("分片与并发参数必须为正整数")
    for method, ckpt in args.runs:
        if not method or not Path(ckpt).is_file():
            parser.error(f"无效模型检查点: {method}={ckpt}")
    if len({m for m, _ in args.runs}) != len(args.runs):
        parser.error("模型名称不可重复")

    args.output.mkdir(parents=True, exist_ok=False)
    shards_root = args.output / "shards"
    shards_root.mkdir(parents=True, exist_ok=True)
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf8")

    bin_chunks = [list(range(i, min(args.bins, i + args.bins_per_shard))) for i in range(0, args.bins, args.bins_per_shard)]
    tasks = []
    for method, ckpt in args.runs:
        for seed in args.seeds:
            for chunk_id, chunk in enumerate(bin_chunks):
                shard_dir = shards_root / f"{method}-s{seed}-c{chunk_id}"
                cmd = [
                    "--config", str(args.config),
                    "--checkpoint", str(ckpt),
                    "--output", str(shard_dir),
                    "--seeds", str(seed),
                    "--order-seed", str(args.order_seed),
                    "--horizon", str(args.horizon),
                    "--horizons", *[str(h) for h in args.horizons],
                    "--bins", str(args.bins),
                    "--bin-indices", *[str(b) for b in chunk],
                    "--replicas", str(args.replicas),
                    "--switch-price", str(args.switch_price),
                    "--pat-price", str(args.pat_price),
                    "--margin", str(args.margin),
                    "--quiet-progress",
                ]
                tasks.append(dict(method=method, seed=seed, chunk=chunk, shard_dir=shard_dir, argv=cmd))

    all_records: list[dict] = []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_run_shard, t) for t in tasks]
            for fut in make_progress(as_completed(futs), total=len(futs), unit="shard", desc="P1 并发反事实归因"):
                all_records.extend(fut.result())
    else:
        for t in make_progress(tasks, total=len(tasks), unit="shard", desc="P1 串行反事实归因"):
            all_records.extend(_run_shard(t))

    # 按固定关键字排序，保证聚合输出确定可复现。
    all_records.sort(key=lambda r: (str(r.get("model", "")), int(r["seed"]), float(r["time"]), int(r["flow"]), bool(r["switched"])))
    with (args.output / "all_pairs.jsonl").open("x", encoding="utf8") as fh:
        for rec in all_records:
            print(json.dumps(rec, allow_nan=False), file=fh)

    summary = summarize_p1(all_records, margin=args.margin)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    _print_summary(summary)


if __name__ == "__main__":
    main()
