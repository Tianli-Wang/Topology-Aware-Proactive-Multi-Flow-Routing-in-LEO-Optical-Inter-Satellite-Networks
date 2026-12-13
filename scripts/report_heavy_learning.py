"""只读汇总冻结模型的学习归因实验。运行 python scripts/report_heavy_learning.py。"""
import argparse
from collections import Counter
import csv
import json
from math import exp
from pathlib import Path
from statistics import mean, median


def read(root, job):
    """拒绝把尚未结束的临时分片或预检当成正式结果。"""
    folder = root / f"learn-{job}-1213"
    state = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    assert state["status"] == "COMPLETED", folder
    return json.loads((folder / "result.json").read_text(encoding="utf-8"))


def factorial(rows, seeds, root=None):
    """每个业务种子内交换动作类型与路径排序。两条交换顺序都计入平均边际收益。"""
    cells = {(x["key"], x["mode"], x["seed"]): x for x in rows}
    assert len(cells) == len(rows) == 7 * len(seeds)
    baseline = [cells["bc", "bc", s] for s in seeds]
    assert not any(x["totals"]["invalid"] for x in rows)
    print("BC", mean(x["cost"] for x in baseline))
    for key in ("slow7", "slow17"):
        groups = [[cells[key, mode, s] for s in seeds] for mode in ("gate", "rank", "full")]
        if root is not None:
            # 600 秒复现还要求 BC、完整 RL 成本与旧评估一一匹配，避免顺序或版本漂移。
            folder = root / f"hp01b-1212-g5-s{key[4:]}-eval"
            with (folder / "main_perf_runs.csv").open(encoding="utf-8-sig") as file:
                old = {(r["method"], int(r["seed"])): r for r in csv.DictReader(file)}
            for b, g, r, f in zip(baseline, *groups):
                s = b["seed"]
                for x in (b, g, r, f):
                    assert x["until"] == 600 and x["fingerprint"] == old["bc", s]["actual_arrivals_sha256"]
                    assert x["pat_seed"] == int(old["bc", s]["pat_seed"])
                for x, name in ((b, "bc"), (f, "slow_30")):
                    assert abs(x["cost"]-float(old[name, s]["cost_per_physical_second"])) < 1e-6
        for mode, group in zip(("gate", "rank", "full"), groups):
            assert all(a["totals"]["arrivals"] == b["totals"]["arrivals"] for a,b in zip(group, baseline))
            print(key, mode, "成本、等待、中断、胜场", *(round(mean(x[j] for x in group), 4)
                  for j in ("cost", "wait", "interruption")), sum(x["cost"] < b["cost"] for x,b in zip(group, baseline)))
        diffs = []
        for case in zip(baseline, *groups):
            b, g, r, f = (x["cost"] for x in case)
            # 交互项是联合收益减去两个独立替换收益。前两项各分一半交互，合计等于总收益。
            diffs.append(((b-g+r-f)/2, (b-r+g-f)/2, g+r-b-f))
        print(key, "动作类别、选路的平均边际收益及交互项", *map(mean, zip(*diffs)))
        counts = sum((Counter(x["counts"]) for x in groups[2]), Counter())
        if counts:
            print("同状态动作转移", dict(counts))


def sign(row):
    return 1 if row["gain"] > 0 else -1


def checkpoints(states):
    """先按 BC 的排序出错与否分组，再检查同一状态在不同轮次上的方向及绝对概率。"""
    assert len(states) == 46 and max(x["err"] for x in states) < .001
    failed = [x for x in states if x["scores"]["bc"][0]*sign(x) < 0]
    assert len(failed) == 22
    for key in states[0]["scores"]:
        probs = [r["scores"][key][1+int(r["gain"] > 0)] for r in failed]
        print(key, "纠正数、较优动作概率中位数、低于1%数",
              sum(r["scores"][key][0]*sign(r) > 0 for r in failed), median(probs), sum(p < .01 for p in probs))
    for key in ("slow7", "slow17"):
        def prob(r, field):
            return 1/(1+exp(-r[field][key][0]))
        print(key, "撤去对手候选后条件概率变化中位数、翻转数",
              median(abs(prob(r,"scores")-prob(r,"muted")) for r in failed),
              sum(r["scores"][key][0]*r["muted"][key][0] < 0 for r in failed))
    return failed


def signals(states, failed, rows):
    """按状态先平均三个未来。分别检查原始优势、窗口标准化及可训练流数分母。"""
    assert len(rows) == 276
    for key in ("slow7", "slow17"):
        hist = Counter()
        for r in states:
            trials = [x for x in rows if x["label"] == r["label"] and x["key"] == key]
            assert len(trials) == len({x["digest"] for x in trials}) == 3
            diffs = []
            for x in trials:
                a,b = x["branches"]
                assert a["logit"]*r["scores"][key][0] > 0 and abs(a["logit"]-b["logit"]) < .001
                assert min(a["seconds"], b["seconds"]) >= 10-1e-8
                # 完整训练还乘全批公共系数；本探针只比较相对权重，不声称复原 PPO 更新。
                vals = [b[k]-a[k] for k in ("raw","norm")]
                vals.append(b["norm"]/b["active"]-a["norm"]/a["active"])
                diffs.append(vals)
            if r in failed:
                hist[tuple(mean(v)*sign(r)>0 for v in zip(*diffs))] += 1
        print(key, "原始、标准化、除以流数后的方向联合计数", dict(hist))


def suffix(failed, rows, windows):
    """同一状态同一未来下对比两条路径。对第三动作只计算相对两条已回放路径的可避免损失。"""
    assert len(rows) == 220
    for key in ("slow7", "slow17"):
        out = []
        signal = Counter()
        opportunities = []
        for r in failed:
            group = [x for x in rows if x["label"] == r["label"] and x["key"] == key]
            assert sorted(x["trial"] for x in group) == list(range(5))
            assert len({x["actual"]["actual"] for x in group}) == 1
            a,b = map(mean, zip(*(x["costs"] for x in group)))
            real = mean(x["actual"]["cost"] for x in group)
            base = mean(x["baseline"] for x in group)
            assert abs(base-r["gain"]) < 1e-6
            out.append((sign(r)*base, sign(r)*(a-b), max(0,real-min(a,b)), group[0]["actual"]["actual"]))
            # RL 自己续跑也损失至少 20 流秒的状态，按该模型的五次均值重定方向。
            # 第三动作无法从两分支的优势差归因，单列其代价，排除出方向统计。
            if real-min(a,b) >= 20 and group[0]["actual"]["actual"] != -1:
                direction = 1 if a > b else -1
                opportunities.append(group[0]["actual"]["scores"][1+int(direction>0)])
                trials = [x for x in windows if x["key"] == key and x["label"] == r["label"]]
                for field in ("raw","norm"):
                    margins = [direction*(x["branches"][1][field]-x["branches"][0][field]) for x in trials]
                    signal[field] += int(mean(margins)>0)
                    signal[field+"_all"] += int(min(margins)>0)
            if r["label"].startswith(("ref17-819-", "ref17-846-")):
                print(key, r["label"], "占用成本减绕路成本", base, a-b, "实际动作损失", out[-1][2])
        print(key, "原后缀同向数、RL后缀同向数、仍超20数、第三动作数、实际动作损失超20数",
              sum(x>0 for x,_,_,_ in out), sum(y>0 for _,y,_,_ in out), sum(y>=20 for _,y,_,_ in out),
              sum(a==-1 for *_,a in out), sum(z>=20 for _,_,z,_ in out))
        if opportunities:
            print(key, "实际二选一高损失数、较优动作概率中位数、方向支持数",
                  len(opportunities), median(opportunities), dict(signal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/studio_jobs"))
    root = parser.parse_args().root
    states = [x for t in read(root, "key") for x in t["rows"]]
    failed = checkpoints(states)
    windows = read(root, "signal")
    signals(states, failed, windows)
    factorial(read(root, "cross"), range(901,913))
    suffix(failed, read(root, "suffix")+read(root, "suffix2"), windows)
    factorial(read(root, "formal"), range(201,206), root)
