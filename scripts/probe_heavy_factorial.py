"""同业务种子下交叉交换 BC 与 RL 的动作类别、路径排序，测量闭环成本。"""
import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path

import torch
from leo_routing.learning.parallel import _record_arrivals_for_fingerprint
from probe_heavy_learning import POL, EventOrder, cf, execute


class CrossPolicy:
    """只在解码时替换选择，不改变图、掩码、出手顺序和仿真规则。"""

    def __init__(self, model, mode, fast=False):
        self.original = model.masked_distribution
        self.mode = mode
        self.counts = Counter()
        self.fast = fast

    def masked_distribution(self, graph, index, mask, **kwargs):
        # 对每个非强制动作，用相同的局部图比较 BC 和 RL，保留完整动作空间。
        if self.fast:
            # 长时域只做闭环，不需要在保持或取消时再算一遍路径排序。
            first = 1 + int(graph.has_cancel[index])
            bc = POL["bc"].model.masked_distribution
            category, route = (self.original, bc) if self.mode == "gate" else (bc, self.original)
            result = category(graph, index, mask, **kwargs)
            if int(result.probs.argmax()) < first or int(mask[first:].sum()) < 2:
                return result
            scores = route(graph, index, mask, **kwargs).logits.clone()
            scores[:first] = -torch.inf
            return torch.distributions.Categorical(logits=scores)
        base = POL["bc"].model.masked_distribution(graph, index, mask, **kwargs)
        if self.mode == "bc":
            return base
        rl = self.original(graph, index, mask, **kwargs)
        b, r = int(base.probs.argmax()), int(rl.probs.argmax())
        first = 1 + int(graph.has_cancel[index])
        # 动作槽顺序为保持、可选的取消、各条候选路径。只有后者参与路径内排序。
        def kind(j):
            return "route" if j >= first else "keep" if j == 0 else "cancel"
        self.counts[kind(b)+"_"+kind(r)] += 1
        self.counts["different"] += int(b != r)
        self.counts["nonforced"] += 1
        self.counts["route_swap"] += int(b != r and min(b, r) >= first)
        if int(mask[first:].sum()) >= 2:
            self.counts["rankable"] += 1
            self.counts["rank_changed"] += int(base.logits[first:].argmax() != rl.logits[first:].argmax())
        if self.mode == "full":
            return rl
        # gate 保留 RL 的动作类别，路径交给 BC。rank 做互补干预。
        gate, rank = (r, base) if self.mode == "gate" else (b, rl)
        j = gate if gate < first else first + int(rank.logits[first:].argmax())
        assert mask[j]
        # 确定性推理只读取 argmax，此处不产生可用于训练的概率。
        out = torch.zeros_like(base.probs)
        out[j] = 1.
        return torch.distributions.Categorical(probs=out)


def run(raw, spec, directory, seed, key, mode, formal):
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    policy = POL[key]
    policy.order_rng = random.Random(17) if formal else EventOrder(env)
    stop = 600. if formal else 120.
    original = policy.model
    cross = CrossPolicy(original, mode, formal)
    # 直接调用原网络的分布函数，保留正式策略的局部图快速通道。
    saved = original.masked_distribution
    if mode != "bc" and not (formal and mode == "full"):
        original.masked_distribution = cross.masked_distribution
    try:
        snap = env.observe()
        seen = {}
        _record_arrivals_for_fingerprint(snap, seen)
        rounds = 0
        while env.time < stop - 1e-9:
            order, actions = policy.decide(env, snap)
            snap = env.step(actions, order=order, until=stop).snapshot
            _record_arrivals_for_fingerprint(snap, seen)
            rounds += 1
            if formal and rounds % 1000 == 0:
                print(f"{key} {mode} {seed} t={env.time:.2f} 成本率={env.total_cost/env.time:.4f}", flush=True)
        assert abs(env.time-stop) < 1e-7 and not env.totals["invalid"]
        arrivals = sorted(seen.values(), key=lambda item: (item[3], item[0]))
        fingerprint = hashlib.sha256(json.dumps(arrivals, separators=(",", ":")).encode()).hexdigest()
        return dict(id=f"{key}-{mode}-{seed}", key=key, mode=mode, seed=seed,
                    until=env.time, fingerprint=fingerprint, pat_seed=env.pat_seed,
                    rounds=rounds, cost=env.total_cost/env.time, wait=env.waiting_seconds,
                    interruption=env.interruption_seconds, counts=dict(cross.counts), totals=dict(env.totals))
    finally:
        if mode != "bc":
            original.masked_distribution = saved
        policy.order_rng = None
        if hasattr(env.geometry, "close"):
            env.geometry.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    tasks = []
    for seed in (range(201, 206) if args.formal else range(901, 913)):
        tasks.append((seed, "bc", "bc", args.formal))
        for key in ("slow7", "slow17"):
            tasks.extend((seed, key, mode, args.formal) for mode in ("full", "gate", "rank"))
    execute(args, run, tasks, full=False)
