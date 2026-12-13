"""在 BC 排错的高代价状态上，以 RL 继续策略复核路径标签及实际第三动作。"""
import argparse
import json
from pathlib import Path
import pickle

import torch
from probe_heavy_learning import POL, EventOrder, cf, execute


def continue_rl(fork, packet, pair, index, policy, *, horizon=60.):
    """锁定出手前缀，按需替换当前流；同一模型负责余下顺位及后续所有事件。"""
    env = cf.clone_env_for_counterfactual(fork)
    class ReplayOrder(EventOrder):
        """首轮复用保存的实际顺位，后续事件仍使用成对的无状态顺序。"""
        def sample(self, ids, n):
            if self.env.time == packet["time"]:
                assert sorted(ids) == sorted(packet["order"])
                return packet["order"]
            return super().sample(ids, n)

    policy.order_rng = ReplayOrder(env)
    model = policy.model
    original = model.masked_distribution
    fixed = dict(packet["prefix_actions"])
    target = packet["fid"]
    if index is not None:
        fixed[target] = pair[index]
    observed = []

    def force(graph, i, mask, **kw):
        fid = graph.flow_ids[i]
        if fid == target:
            d = original(graph, i, mask, **kw)
            opts = graph.actions[i]
            observed.append([float(d.logits[opts.index(pair[1])]-d.logits[opts.index(pair[0])]),
                             float(d.probs[opts.index(pair[0])]), float(d.probs[opts.index(pair[1])])])
        if fid not in fixed:
            return original(graph, i, mask, **kw)
        slot = graph.actions[i].index(fixed[fid])
        assert mask[slot]
        return torch.distributions.Categorical(probs=(torch.arange(len(mask)) == slot).float())

    model.masked_distribution = force
    try:
        order, actions = policy.decide(env, env.observe())
    finally:
        model.masked_distribution = original
    assert tuple(order) == tuple(packet["order"]) and len(observed) == 1
    assert all(actions[f] == act for f, act in fixed.items())
    act = actions[target]
    actual = pair.index(act) if act in pair else -1
    end = env.time + horizon
    while True:
        snap = env.step(actions, order=order, until=end).snapshot
        if env.time >= end-1e-9:
            break
        order, actions = policy.decide(env, snap)
    assert not env.totals["invalid"] and abs(end-env.time) < 1e-7
    policy.order_rng = None
    return dict(cost=env.total_cost-fork.total_cost, actual=actual, kind=act.kind.value, scores=observed[0])


def run(raw, spec, directory, label, key, trial, future):
    """复用独立复测的前三个未来并核验到达哈希。若实际动作在对内，只补跑另一分支。"""
    with (Path("outputs/studio_jobs/learn-key-1213")/(label+".pkl")).open("rb") as stream:
        packet, pair = pickle.load(stream)
    template = cf.build_env_from_raw(packet["seed"], raw, shared_table_spec=spec)
    try:
        env, _ = cf.restore_counterfactual_state(template, packet)
        fork, digest = cf.resample_future_env(env, future["seed"])
        assert digest == future["digest"]
        actual = continue_rl(fork, packet, pair, None, POL[key])
        costs = [actual["cost"] if actual["actual"] == i else
                 continue_rl(fork, packet, pair, i, POL[key])["cost"] for i in (0,1)]
        return dict(id=f"{label}-{key}-{trial}", key=key, label=label, trial=trial,
                    costs=costs, baseline=future["gains"]["60"], actual=actual)
    finally:
        if hasattr(template.geometry, "close"):
            template.geometry.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining", action="store_true",
                        help="补齐原独立复测的第 4、5 个未来，不重复前三个")
    args = parser.parse_args()
    states = json.loads(Path("outputs/studio_jobs/learn-key-1213/result.json").read_text())
    tasks = []
    for item in states:
        source = json.loads((Path("outputs/studio_jobs/heavy-stage1-1213")/(item["id"]+".json")).read_text())
        for row in item["rows"]:
            if (row["scores"]["bc"][0] > 0) == (row["gain"] > 0):
                continue
            original = next(r for r in source["rows"] if r["time"] == row["time"])
            for key in ("slow7", "slow17"):
                for j, future in enumerate(original["extra"]):
                    if (j >= 3) != args.remaining:
                        continue
                    tasks.append((row["label"], key, j, future))
    assert len(tasks) == (88 if args.remaining else 132)
    execute(args, run, tasks, full=False)
