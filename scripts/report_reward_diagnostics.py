"""检查 Heavy 评估的配对完整性，输出原始业务成本、分项及同种子差值。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def compare(report, baseline, methods):
    # 仅接受这次预先指定的 5 个场景，不能在看到结果后丢掉被截断的高负载种子。
    seeds = range(201, 206)
    rows = report["runs"]
    index = {(r["method"], r["seed"]): r for r in rows}
    if (not report["complete_paired_verified"] or not report["paired_arrivals_verified"]
            or report["total_invalid"] or len(index) != len(rows)
            or set(index) != {(m, s) for m in methods for s in seeds}):
        raise ValueError("评估未形成完整的有效配对，拒绝汇总")
    for seed in seeds:
        group = [index[m, seed] for m in methods]
        if (len({r["actual_arrivals_sha256"] for r in group}) != 1
                or any(r["hit_max_steps"] or r["order_seed"] != 17
                       or not math.isclose(r["time_seconds"], 600.0) for r in group)):
            raise ValueError(f"种子 {seed} 的外生到达、顺序或时长不一致")
    pairs = []
    for method in methods:
        for seed in seeds:
            row, ref = index[method, seed], index[baseline, seed]
            # 等待与中断用未加权的流秒除以物理秒，不能直接当作训练中加权后的分项。
            cost = row["cost_per_physical_second"]
            pairs.append(dict(method=method, seed=seed, baseline=baseline, cost=cost,
                              cost_delta=cost - ref["cost_per_physical_second"],
                              completion=row["completion_rate"],
                              completion_delta=row["completion_rate"] - ref["completion_rate"],
                              waiting=row["waiting_flow_seconds"] / row["time_seconds"],
                              interruption=row["interruption_flow_seconds"] / row["time_seconds"],
                              switches_per_second=row["switches_per_second"]))
    summary = []
    for method in methods:
        group = [p for p in pairs if p["method"] == method]
        values = {k: mean(p[k] for p in group) for k in group[0]
                  if k not in ("method", "seed", "baseline")}
        summary.append(dict(method=method, baseline=baseline, **values,
                            lower_cost_seeds=sum(p["cost_delta"] < 0 for p in group)))
    return pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("mode", choices=("reward", "messages", "revert"))
    args = parser.parse_args()
    methods = {
        "reward": ["bc"] + [f"w{w}_{n}" for w in (0, 5, 10, 25) for n in (10, 20, 30)],
        "messages": ["full", "bc", "no_share", "no_port", "no_vectors", "no_messages",
                     "bc_encoder", "bc_head"],
        "revert": ["full", "bc_share", "bc_port", "bc_both"],
    }[args.mode]
    report = json.loads((args.job / "main_perf_report.json").read_text(encoding="utf-8"))
    pairs, summary = compare(report, methods[0], methods)
    for name, rows in (("paired_by_seed", pairs), ("paired_summary", summary)):
        with (args.job / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
