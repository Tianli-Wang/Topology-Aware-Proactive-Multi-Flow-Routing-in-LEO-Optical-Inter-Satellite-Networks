"""用冻结模型复演训练窗口，检查同一争用动作能否获得有区分度的团队优势。"""
import argparse
import json
from pathlib import Path
import pickle
import random
from statistics import mean
import time

import torch
from leo_routing.learning.trainer import TrainConfig, collect_rollout, continuous_time_gae
from probe_heavy_learning import POL, cf, execute


class FirstOrder(random.Random):
    """首轮沿用真实前缀，之后采用与训练相同的随机排列。"""
    def sample(self, ids, n):
        if self.first is not None:
            order, self.first = self.first, None
            assert sorted(order) == sorted(ids)
            return order
        return super().sample(ids, n)


def branch(env, packet, pair, index, model, seed, cfg):
    """保留首轮前缀并干预一个动作。其余选择由冻结策略随机采样，物理事件不截断。"""
    fixed = dict(packet["prefix_actions"])
    fixed[packet["fid"]] = pair[index]
    original = model.masked_distribution
    start = env.time
    rng = FirstOrder(seed)
    rng.first = packet["order"]
    logit = []
    first = True
    step = env.step

    def check(actions, *args, **kwargs):
        nonlocal first
        if first:
            assert all(actions[f] == a for f, a in fixed.items())
            first = False
        return step(actions, *args, **kwargs)

    def force(graph, i, mask, **kwargs):
        dist = original(graph, i, mask, **kwargs)
        fid = graph.flow_ids[i]
        if first and fid in fixed:
            opts = graph.actions[i]
            j = opts.index(fixed[fid])
            assert mask[j]
            if fid == packet["fid"]:
                logit.append(float(dist.logits[opts.index(pair[1])]-dist.logits[opts.index(pair[0])]))
            # 只覆盖抽样结果，保留原策略分数。这里绝不使用干预轨迹更新权重。
            dist.sample = lambda: torch.tensor(j)
        return dist

    torch.manual_seed(seed)
    model.masked_distribution = force
    env.step = check
    try:
        batch = collect_rollout(env, model, cfg.rollout_event_cap, cfg, rng)
    finally:
        model.masked_distribution = original
        env.step = step
    assert len(logit) == 1 and not env.totals["invalid"]
    rewards, values, durations = [torch.tensor(z, dtype=torch.float32)
                                   for z in (batch.rewards, batch.values, batch.durations)]
    adv, _ = continuous_time_gae(rewards, values, durations, batch.bootstrap_value,
                                 cfg.discount_rate, cfg.gae_lambda, gae_decay_rate=cfg.gae_decay_rate)
    std = adv.std(unbiased=False)
    norm = (adv-adv.mean())/(std+1e-8) if std > 1e-8 else adv
    # 只比较相同动作在两条干预分支的信号，不将优势差解释为真实训练梯度。
    active = sum(int(s.mask.sum()) > 1 for s in batch.flow_samples[0])
    assert active and env.time > start
    return dict(logit=logit[0], reward=float(rewards.sum()), raw=float(adv[0]),
                norm=float(norm[0]), active=active, seconds=env.time-start, steps=len(adv))


def run(raw, spec, directory, folder, label, key, j, seq):
    # 每条来源轨迹的 JSON 在状态包全部关闭后才写出，等到该标志再读。
    marker = folder/("-".join(label.split("-")[:2])+".json")
    while not marker.exists():
        if json.loads((folder/"status.json").read_text())["status"] != "RUNNING":
            raise RuntimeError(f"前置任务未生成 {marker}")
        time.sleep(2)
    # 只读取本项目上一项任务新建的本地状态包。
    with (folder/(label+".pkl")).open("rb") as file:
        packet, pair = pickle.load(file)
    template = cf.build_env_from_raw(packet["seed"], raw, shared_table_spec=spec)
    cfg = TrainConfig(**dict(raw["training"], device="cpu", use_amp_bf16=False))
    try:
        env, _ = cf.restore_counterfactual_state(template, packet)
        seed = 49000000000 + 100*seq + j
        fork, digest = cf.resample_future_env(env, seed)
        out = [branch(cf.clone_env_for_counterfactual(fork), packet, pair, i, POL[key].model,
                      seed, cfg) for i in (0, 1)]
        return dict(id=f"{label}-{key}-{j}", label=label, key=key, digest=digest, branches=out)
    finally:
        if hasattr(template.geometry, "close"):
            template.geometry.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    folder = Path("outputs/studio_jobs/learn-key-1213")
    labels = sorted(p.stem for p in folder.glob("*.pkl"))
    if args.pilot:
        labels = labels[:2]
    else:
        # 从固定的第一阶段记录重建编号，随机数与并行完成顺序无关。
        labels = []
        data = json.loads(Path("outputs/studio_jobs/heavy-stage1-1213/result.json").read_text())
        for t in data["results"]:
            idx = 0
            for r in t["rows"]:
                if not r["extra"]:
                    continue
                gain = mean(x["gains"]["60"] for x in r["extra"])
                if abs(gain) >= 20 and gain*r["gains"]["60"] > 0:
                    labels.append(f"{t['source']}-{t['seed']}-{r['flow']}-{r['index']}-{idx}")
                    idx += 1
        labels.sort()
        assert len(set(labels)) == len(labels) == 46
    tasks = [(folder, label, key, j, seq) for j in (range(8,9) if args.pilot else range(3))
             for seq, label in enumerate(labels) for key in ("slow7", "slow17")]
    execute(args, run, tasks, full=False)
