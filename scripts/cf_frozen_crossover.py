"""读取冻结模型的候选评分，逐状态复原偏离判断与候选排序的交叉收益。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_choices(folder):
    """以流量种子、物理时间和业务流为键，重建每个有回放标签的合法动作选择。"""
    report = json.loads((folder / "report.json").read_text())
    choices = {}
    with (folder / "predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (int(row["seed"]), float(row["time"]), int(row["flow_id"]))
            scores = json.loads(row["scores"])
            gains = {int(k): v for k, v in json.loads(row["replayed_gain60"]).items()}
            ref = int(row["ref"])
            best = max(sorted(gains), key=scores.__getitem__)
            alt = max(sorted(gains.keys() - {ref}), key=scores.__getitem__)
            if (key in choices or best != int(row["slot"]) or alt != int(row["alternative_slot"])
                    or gains[best] != float(row["gain60"]) or gains[ref] != 0):
                raise ValueError(f"候选评分与回放记录不一致 {key}")
            choices[key] = (best != ref, alt, ref, gains)
    folds = {k[0] for k in choices}
    if not report["frozen_full"] or any(not (folder / "checkpoints" / f"heldout_{s}.pt").is_file() for s in folds):
        raise ValueError(f"缺少冻结检查点 {folder}")
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--init-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for init in args.init_seeds:
        models = {name: read_choices(args.root / f"cf_frozen_{name}_init{init}") for name in ("dual", "long")}
        if models["dual"].keys() != models["long"].keys():
            raise ValueError("两种监督方案的留出状态不一致")
        for gate_name, gate in models.items():
            for rank_name, rank in models.items():
                # 分流量种子保存结果，避免将同一批状态的多次初始化误计为更多独立流量。
                folds = {}
                for key, (deviate, _, ref, gains) in gate.items():
                    _, alt, other_ref, other_gains = rank[key]
                    if ref != other_ref or gains != other_gains:
                        raise ValueError(f"两模型使用了不同的动作标签 {key}")
                    folds.setdefault(key[0], []).append((deviate, gains[alt] if deviate else gains[ref]))
                for seed, states in [*folds.items(), ("all", sum(folds.values(), []))]:
                    rewards = [reward for _, reward in states]
                    rows.append(dict(init=init, gate=gate_name, ranking=rank_name, traffic_seed=seed,
                                     n=len(states), mean_gain60=mean(rewards), deviations=sum(d for d, _ in states),
                                     harms=sum(v < -1e-8 for v in rewards), worst5_loss=-sum(sorted(rewards)[:5])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
