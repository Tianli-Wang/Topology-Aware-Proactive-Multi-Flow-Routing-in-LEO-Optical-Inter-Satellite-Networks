"""将独立测试未来的配对收益按原始状态层大小加权，并分别报告抽样和未来不确定性。"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance

from scipy.stats import t


def estimate(units):
    """两阶段分层均值估计；有限总体修正只作用于状态抽样，每个状态仍有测试未来方差。"""
    groups = defaultdict(list)
    for state, values in units:
        groups[state["category"], state["stratum"]].append((state, values))
    total = sum(s["weight"] for s, _ in units)
    mu = sum(s["weight"] * mean(vals) for s, vals in units) / total
    terms = []
    for items in groups.values():
        n = len(items)
        w = items[0][0]["weight"]
        share = n * w / total
        if n > 1:
            between = variance(mean(v) for _, v in items)
            terms.append((share**2 * (1 - 1/w) * between / n, n-1))
        for _, values in items:
            terms.append((share**2 * variance(values) / (w * n**2 * len(values)), len(values)-1))
    var = sum(v for v, _ in terms)
    denom = sum(v*v/df for v, df in terms)
    half = t.ppf(.975, var*var/denom) * math.sqrt(var) if denom else 0
    # 在固定抽中状态及所选动作后，测试未来复制对总均值贡献的条件标准误。
    # 与完整设计标准误并列，区分增加未来与增加不同状态的作用。
    conditional = sum((s["weight"]/total)**2 * variance(v)/len(v) for s,v in units)
    return dict(mean=mu, low=mu-half, high=mu+half, design_se=math.sqrt(var),
                test_future_se=math.sqrt(conditional))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    states = json.loads((args.folder / "states.json").read_text())
    records = json.loads((args.folder / "paired_futures.json").read_text())
    units = defaultdict(list)
    rows = []
    for state, result in zip(states, records, strict=True):
        selected = result["selected"]
        baseline = state["btrdr_action"]
        copies = result["copies"]
        assert [f["rep"] for f in copies] == list(range(16))
        assert all(f["gains"][baseline] == 0 for f in copies)
        draws = copies[8:]
        models = state["models"]
        original = max(state["actions"], key=lambda a: state["actions"][a]["delta_c60"])
        labels = {"reference":baseline, "selected":selected, "original_best":original, **models}
        values = {k:[r["gains"][a] for r in draws] for k,a in labels.items()}
        values["hindsight"] = [max(r["gains"].values()) for r in draws]
        values["frozen_mean"] = [mean(r["gains"][a] for a in models.values()) for r in draws]
        values["paired_gap"] = [x-y for x,y in zip(values["selected"], values["frozen_mean"])]
        for k,v in values.items():
            units[k].append((state,v))
        # 单状态区间仅描述选定动作在未见未来的均值，无跨状态多重检验修正。
        vals = values["selected"]
        err = t.ppf(.975, len(vals)-1) * math.sqrt(variance(vals)/len(vals))
        rows.append(dict(seed=state["seed"], time=state["time"], flow_id=state["flow_id"],
                         category=state["category"], stratum=state["stratum"], weight=state["weight"],
                         reference=baseline, selected=selected, train_gain=mean(r["gains"][selected] for r in copies[:8]),
                         test_gain=mean(vals), low=mean(vals)-err, high=mean(vals)+err,
                         model_gain=mean(values["frozen_mean"])))
    with (args.folder/"state_summary.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    summary = {k:estimate(v) for k,v in units.items()}
    summary["by_category"] = {c:{k:estimate([(s,v) for s,v in units[k] if s["category"]==c])
                                 for k in ("selected","frozen_mean","paired_gap")}
                              for c in sorted({s["category"] for s in states})}
    (args.folder/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
