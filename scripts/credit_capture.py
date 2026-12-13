"""P0 信用验证：冻结 Slow 策略，采集真实在线动作，争用触发只使用出手前信息。"""
import argparse
from pathlib import Path
import pickle
import random

import torch
from leo_routing.learning import batching, parallel, trainer
from probe_heavy_learning import POL, cf, competition, execute
from probe_heavy_suffix import continue_rl

KEYS = ("slow7", "slow17")


class TraceOrder(random.Random):
    """记录正式采样器抽出的顺序，不额外抽样。"""
    def sample(self, ids, n):
        self.order = tuple(super().sample(ids, n))
        return self.order


def capture(raw, spec, folder, seed, key, pilot):
    """每条轨迹只取首个命中，保存真实 10 秒窗口中用于 Actor 诊断的事件子集。"""
    torch.manual_seed(120000+seed)
    cfg = trainer.TrainConfig(**dict(raw["training"], device="cpu", use_amp_bf16=False))
    assert cfg.order_mode == "random" and cfg.rollout_physical_seconds == 10 and cfg.clip_mode == "per_flow"
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    policy = POL[key]
    rng = TraceOrder(seed+31000)
    tag = f"{key}-{seed}"
    original = trainer.sample_round
    found = {}
    events = 0

    def observe_round(env, model, snapshot, *args, **kwargs):
        nonlocal events
        prefix = {}

        def inspect(w, fid, options, valid, action, probs):
            # 触发只依赖已经完成的前缀及物理可行性，不用当前抽到的动作或未来收益筛选。
            if not found and probs is not None:
                idx = len(prefix)
                assert rng.order[idx] == fid
                first, _ = cf._fast_btrdr_flow_step(env, w, fid)
                hit = competition(env, w, fid, rng.order[idx+1:], first)
                if hit:
                    alt, peers, category = hit
                    pair = (first, alt)
                    slots = tuple(options.index(a) for a in pair)
                    assert all(valid[i] for i in slots)
                    packet = cf.pack_counterfactual_state(env, set(env.geometry.edges), snapshot.candidates,
                                                           rng.order, idx, prefix, fid)
                    with (folder/(tag+".pkl")).open("wb") as stream:
                        pickle.dump((packet, pair), stream)
                    found.update(event=events, fid=fid, time=env.time, slots=slots,
                                 category=category, peers=peers, sampled=action,
                                 probs=[probs[i] for i in slots])
            prefix[fid] = options[action]

        if not found:
            kwargs["decision_observer"] = inspect
        result = original(env, model, snapshot, *args, **kwargs)
        events += 1
        return result

    try:
        parallel._warmup_env_with_btrdr(env, cfg.warmup_seconds, cfg.order_seed, cfg.use_lookahead)
        trainer.sample_round = observe_round
        for window in range(8):
            events = 0
            roll = trainer.collect_rollout(env, policy.model, cfg.rollout_event_cap, cfg, rng)
            assert roll.batch_physical_s >= 9.999 and events < cfg.rollout_event_cap and not env.totals["invalid"]
            if not found:
                del roll
                continue
            adv, _ = trainer.continuous_time_gae(
                torch.tensor(roll.rewards), torch.tensor(roll.values), torch.tensor(roll.durations),
                roll.bootstrap_value, cfg.discount_rate, cfg.gae_lambda, gae_decay_rate=cfg.gae_decay_rate)
            # 同一个命中事件及固定间隔的背景事件供各组共用。标准化统计仍来自完整窗口。
            records = []
            for e in sorted({found["event"], *(i*events//8 for i in range(8))}):
                active = [s for s in roll.flow_samples[e] if batching.is_trainable_actor_sample(s)]
                if active:
                    target = next((i for i,s in enumerate(active)
                                   if e == found["event"] and s.flow_id == found["fid"]), None)
                    records.append((e, active, target))
            assert sum(i is not None for _,_,i in records) == 1
            with (folder/(tag+".samples")).open("wb") as stream:
                pickle.dump((records, adv), stream)
            return dict(id=tag, key=key, seed=seed, window=window, events=events, hit=found)
        return dict(id=tag, key=key, seed=seed, hit=None)
    finally:
        trainer.sample_round = original
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def replay(raw, spec, folder, source, item, j, pilot):
    """真实前缀可来自随机策略；强制首轮真实顺序，后续使用同模型和无状态公共顺序。"""
    key, seed, tag = item["key"], item["seed"], item["id"]
    with (source/(tag+".pkl")).open("rb") as stream:
        packet, pair = pickle.load(stream)
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    try:
        restored, _ = cf.restore_counterfactual_state(env, packet)
        future = 59000000000 + seed*100 + j
        fork, digest = cf.resample_future_env(restored, future)
        policy = POL[key]
        branches = [continue_rl(fork, packet, pair, i, policy, horizon=1. if pilot else 60.)
                    for i in range(2)]
        err = max(abs(p-q) for b in branches for p,q in zip(b["scores"][1:], item["hit"]["probs"]))
        assert err < .001, (tag, err)
        return dict(id=f"{tag}-{j}", case=tag, trial=j, digest=digest, error=err,
                    gain=branches[0]["cost"]-branches[1]["cost"], branches=branches)
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.source:
        hits = [x for x in json.loads((args.source/"result.json").read_text()) if x["hit"]]
        tasks = [(args.source, x, j, args.pilot) for x in hits
                 for j in range(1 if args.pilot else (3 if x["seed"] < 1049 else 5))]
        assert tasks
        execute(args, replay, tasks, full=False)
    else:
        seeds = range(981,985) if args.pilot else range(1001,1073)
        execute(args, capture, [(seed,k,args.pilot) for seed in seeds for k in KEYS], full=False)
