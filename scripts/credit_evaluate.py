"""逐流信用更新后的新业务独立闭环，逐种子核对所有组的到达序列与捕获种子。"""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from leo_routing.learning.parallel import _record_arrivals_for_fingerprint
from probe_heavy_learning import POL, cf, execute, load_policy
from credit_update import ARMS


def evaluate(raw, spec, directory, source, seed, key, arm, until):
    """各方法按相同物理时域单独闭环。无推理延迟，保留真实动态候选与强制动作。"""
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    tag = f"{key}-{arm}"
    policy = POL[key] if arm=="frozen" else load_policy(source/(tag+".pt"), device="cpu")
    policy.order_rng = random.Random(17)
    seen = {}
    try:
        snap = env.observe()
        _record_arrivals_for_fingerprint(snap, seen)
        rounds = 0
        while env.time < until-1e-9:
            order, actions = policy.decide(env,snap)
            snap = env.step(actions, order=order, until=until).snapshot
            _record_arrivals_for_fingerprint(snap, seen)
            rounds += 1
        assert not env.totals["invalid"] and abs(env.time-until) < 1e-7
        digest = hashlib.sha256(json.dumps(sorted(seen.values()),separators=(",",":")).encode()).hexdigest()
        return dict(id=f"{tag}-{seed}", key=key, arm=arm, seed=seed, digest=digest,
                    pat=env.pat_seed, time=env.time, rounds=rounds, cost=env.total_cost/env.time,
                    waiting=env.waiting_seconds, interruption=env.interruption_seconds,
                    totals=dict(env.totals))
    finally:
        policy.order_rng = None
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def summarize(updates, trials):
    """只报最终轮，比较配对成本率及盲测路径损失。不得按盲测结果回选检查点。"""
    report = {}
    for u in updates:
        key, arm = u["key"], u["arm"]
        test = u["test"]
        assert not set(test).intersection(u["train"])
        assert all(x["train"]==u["train"] and x["test"]==test for x in updates if x["key"]==key)
        gains = {tag:mean(u["gains"][tag]) for tag in test}
        def metric(s):
            losses = [max(g,0.)-g*(s[tag]["margin"]>0) for tag,g in gains.items()]
            return dict(mean_loss=mean(losses), worst=max(losses),
                        third=sum(s[tag]["action"]==-1 for tag in test),
                        preferred_prob=mean(s[tag]["probs"][int(g>0)] for tag,g in gains.items()))
        subset = [x for x in trials if x["key"]==key and x["arm"]==arm]
        comparison = {}
        for other in ("frozen","team","scale"):
            ref = {x["seed"]:x["cost"] for x in trials if x["key"]==key and x["arm"]==other}
            diffs = {x["seed"]:x["cost"]-ref[x["seed"]] for x in subset}
            comparison[other] = dict(diff=mean(diffs.values()), wins=sum(d<0 for d in diffs.values()),
                                     by_seed=diffs)
        report[u["id"]] = dict(n_test=len(test), before=metric(u["states"][0]),
                               after=metric(u["states"][-1]), cost=mean(x["cost"] for x in subset),
                               paired=comparison)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    seeds = [990] if args.pilot else range(1101,1111)
    tasks = [(args.source,s,k,a,5. if args.pilot else 600.) for s in seeds
             for k in ("slow7","slow17") for a in ("frozen",*ARMS)]
    execute(args,evaluate,tasks,full=False)
    trials = json.loads(args.output.read_text())
    for seed in seeds:
        group = [x for x in trials if x["seed"]==seed]
        assert len(group)==10 and len({(x["digest"],x["pat"]) for x in group})==1
    updates = json.loads((args.source/"result.json").read_text())
    report = summarize(updates,trials)
    args.output.with_name("summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("各组均已跑满，配对验证完成。", flush=True)
