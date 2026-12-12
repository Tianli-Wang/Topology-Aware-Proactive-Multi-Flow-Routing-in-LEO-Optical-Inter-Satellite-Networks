"""汇总物理窗配对实验，绘制相同训练种子的成本曲线，并按评估种子估计配对差异。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("eval_report", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text())
    report = json.loads(args.eval_report.read_text())
    seeds = protocol["eval_seeds"]
    assert report["complete_paired_verified"] and report["paired_arrivals_verified"]
    assert not report["truncated_seeds"] and report["total_invalid"] == 0
    rows = report["runs"]
    data = {(r["method"], r["seed"]): r for r in rows}
    modes = ("bc", "fixed15", "fixed30", "shared15", "shared30")
    assert len(rows) == len(data) == len(modes) * len(seeds)
    for seed in seeds:
        group = [data[m, seed] for m in modes]
        assert len({r["actual_arrivals_sha256"] for r in group}) == 1
        assert all(r["time_seconds"] == protocol["seconds"] and r["order_seed"] == protocol["order_seed"] for r in group)
    # 高负载分组只看外生到达量，在比较策略成本之前确定。
    high = sorted(seeds, key=lambda s: (-data["bc", s]["arrivals"], s))[:4]
    points = []
    for arm, prefix in (("fixed", "fixed"), ("shared_budget", "shared")):
        folder = args.run / arm
        history = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
        assert [r["update"] for r in history] == list(range(1, 31))
        # 训练目录在训练入口创建。其创建时间排除了 Studio 排队，包含初始化和采样池预热。
        birth = int(subprocess.check_output(["stat", "-c", "%W", folder], text=True))
        assert birth > 0
        for update in (0, 15, 30):
            name = f"{prefix}{update}" if update else "bc"
            sample = [data[name, s] for s in seeds]
            file = folder / ("checkpoint.pt" if update == 30 else "update-0015.pt")
            points.append(dict(arm=arm, update=update, elapsed_s=file.stat().st_mtime-birth if update else 0,
                collect_s=sum(x["rollout_collect_s"] for x in history[:update]),
                ppo_s=sum(x["ppo_update_s"] for x in history[:update]),
                events=sum(x["batch_total_events"] for x in history[:update]),
                active=sum(x["active_flows"] for x in history[:update]),
                cost=np.mean([r["cost_per_physical_second"] for r in sample]),
                completion=np.mean([r["completion_rate"] for r in sample])))
    write_rows(args.run / "quality_curve.csv", points)
    differences = []
    for subset, ids in (("all", seeds), ("high_arrivals", high)):
        # 对同一批种子成对重采样，保留相同外生轨迹下的相关性；训练种子间方差另行验证。
        draws = np.random.default_rng(1212).integers(0, len(ids), (10000, len(ids)))
        for u, ref in ((0, "bc"), (15, "fixed15"), (15, "fixed30"), (30, "fixed30")):
            other = f"shared{u}" if u else "bc"
            def values(method, metric):
                return np.array([data[method, s][metric] for s in ids])
            a, b = (values(m, "cost_per_physical_second") for m in (ref, other))
            finish = values(other,"completion_rate") - values(ref,"completion_rate")
            differences.append(dict(group=subset, baseline=ref, candidate=other,
                cost_relative=b.mean()/a.mean()-1,
                cost_upper95=np.quantile(b[draws].mean(1)/a[draws].mean(1)-1, .95),
                completion_delta=finish.mean(), completion_lower95=np.quantile(finish[draws].mean(1),.05),
                waiting_delta=(values(other,"waiting_flow_seconds")-values(ref,"waiting_flow_seconds")).mean(),
                interruption_delta=(values(other,"interruption_flow_seconds")-values(ref,"interruption_flow_seconds")).mean()))
    write_rows(args.run / "paired_comparisons.csv", differences)
    write_rows(args.run / "by_seed.csv", [dict(method=r["method"],seed=r["seed"],high_load=r["seed"] in high,
        arrivals=r["arrivals"],cost=r["cost_per_physical_second"],completion=r["completion_rate"],
        waiting=r["waiting_flow_seconds"],interruption=r["interruption_flow_seconds"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, scale, label in zip(axes, ("elapsed_s","active"),(60,1e6),("Training wall time (min)","Cumulative active decisions (millions)")):
        for arm, name in (("fixed","Fixed 10 s"),("shared_budget","Shared budget")):
            pts = [r for r in points if r["arm"] == arm]
            ax.plot([r[key]/scale for r in pts], [r["cost"] for r in pts], "o-",label=name)
        ax.set(xlabel=label,ylabel="Mean cost per simulated second")
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(args.run / "quality_curve.png",dpi=180)
    print("完成配对汇总和曲线，高到达量种子", high)


if __name__ == "__main__":
    main()
