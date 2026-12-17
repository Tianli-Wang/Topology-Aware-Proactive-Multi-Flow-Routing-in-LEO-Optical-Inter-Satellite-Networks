"""场景 B 的单次主动切换回放与可选离线微调。只在服务器 Studio 任务中运行。"""
import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from counterfactual_replay import clone_env_for_counterfactual, stateless_order
from eval_purerl_v3 import _load_clean_eval_raw
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from leo_routing.experiment.phase3 import _ensure_cpp_backend
from leo_routing.learning.parallel import build_env_from_raw, load_any_policy


class CommonOrder:
    """续航按物理时刻和流号排列，避免分支多一次事件就改变整个后续顺位。"""

    def __init__(self, env, seed):
        self.env, self.seed = env, seed

    def sample(self, population, k):
        assert len(population) == k
        return stateless_order(population, self.env.time, self.seed)


def branch(source, policy, order_rng, fid, action, horizon, order_seed):
    """先重放当前轮相同顺位及决策前缀，只干预焦点流，随后恢复同一模型。"""
    # 若原环境已经计入资源惩罚，直接相减会把开销误归给同伴，且产生双重惩罚。
    w = source.config.weights
    if w.switch or w.pat_start or w.rejection or w.invalid:
        raise ValueError("回放仅接受纯物理成本环境")
    env = clone_env_for_counterfactual(source)
    actor = copy.copy(policy)
    actor.order_rng = copy.deepcopy(order_rng)
    end = env.time + horizon
    hits = []
    own = [0., 0., 0.]

    def intervene(snap, options, sample, probs):
        if sample.flow_id == fid:
            hits.append(fid)
            return options.index(action)
        return None

    def integrate(world, dt):
        # 本流成本严格对齐环境三项积分；流完成后余下时段贡献为零。
        f = world.flows.get(fid)
        if f is None:
            return
        if f.service_path:
            delay = sum(world.geometry.distance(e, world.time + dt/2)
                        for e in f.service_path) / world.config.light_speed
            delay += len(f.service_path) * world.config.relay_processing_s
            own[2] += world.config.weights.latency * dt * delay / world.config.latency_reference
        elif f.ever_served:
            own[1] += world.config.weights.interruption * dt
        else:
            own[0] += world.config.weights.waiting * dt

    env.integration_observer = integrate
    actor.replay_intervention = intervene
    snap = env.observe()
    for step in range(7200):
        order, actions = actor.decide(env, snap)
        snap = env.step(actions, order=order, until=end).snapshot
        if step == 0:
            if hits != [fid] or actions[fid] != action:
                raise RuntimeError("干预未正确执行")
            actor.replay_intervention = None
            actor.order_rng = CommonOrder(env, order_seed)
        if env.time >= end - 1e-9:
            break
    if abs(env.time-end) > 1e-7 or env.totals["invalid"] != source.totals["invalid"]:
        raise RuntimeError("分支未足时或有非法动作")
    cost = env.total_cost - source.total_cost
    return dict(cost=cost, own=sum(own), peer=cost-sum(own),
                wait=env.waiting_seconds-source.waiting_seconds,
                interruption=env.interruption_seconds-source.interruption_seconds,
                switches=env.totals["switches"]-source.totals["switches"],
                pat=env.totals["pat_starts"]-source.totals["pat_starts"])


def label(keep, route, switch_price, pat_price):
    """标签分开记录物理收益和额外资源消耗；价格只用于学习，绝不改写评测成本。"""
    gain = keep["cost"] - route["cost"]
    extra_sw = route["switches"] - keep["switches"]
    extra_pat = route["pat"] - keep["pat"]
    return dict(gain=gain, extra_switches=extra_sw, extra_pat=extra_pat,
                net=gain-switch_price*extra_sw-pat_price*extra_pat)


def gather(args, seed, policy, raw, stream):
    """每个时间段最多取一次切换与一次保持，限制回放成本并覆盖两种行为。"""
    random.seed(seed)
    torch.manual_seed(seed)
    policy.order_rng = random.Random(args.order_seed)
    env = build_env_from_raw(seed, raw)
    snap = env.observe()
    used, examples = set(), []
    # 取每段内随机起点之后的第一个合格决策，和策略本身的随机源分离。
    rng = random.Random(seed)
    width = (600-args.horizon)/args.bins
    starts = [(i+rng.random()*.75)*width for i in range(args.bins)]
    with make_progress(total=600-args.horizon, unit="s", desc=f"配对回放 {seed}") as bar:
        for _ in range(7200):
            t = env.time
            if t >= 600-args.horizon:
                break
            index = min(int(t / width), args.bins-1)
            selected = []

            def capture(state, options, sample, probs):
                # 仅比较在服、无在建目标、KEEP 与实际最优 ROUTE 均合法的子问题。
                if probs is None or selected or not sample.mask[0]:
                    return
                flow = state.flows[sample.flow_id]
                if not flow.service_path or flow.target_path or options[0].kind != ActionKind.KEEP:
                    return
                routes = [i for i, a in enumerate(options)
                          if a.kind == ActionKind.ROUTE and sample.mask[i]]
                if not routes:
                    return
                best = max(routes, key=lambda i: float(probs[i]))
                if options[best].path == flow.service_path or sample.action_index not in (0, best):
                    return
                key = (index, sample.action_index == best)
                if key not in used:
                    used.add(key)
                    selected.append((sample, options[0], options[best], key[1]))

            active = t >= starts[index] and not all((index, b) in used for b in (True, False))
            policy.replay_intervention = capture if active else None
            if active:
                before = copy.deepcopy(policy.order_rng)
            order, actions = policy.decide(env, snap)
            policy.replay_intervention = None
            if selected:
                sample, keep, route, switched = selected[0]
                k, r = [branch(env, policy, before, sample.flow_id, a, args.horizon,
                               args.order_seed) for a in (keep, route)]
                result = label(k, r, args.switch_price, args.pat_price)
                record = dict(seed=seed, time=t, flow=sample.flow_id, switched=switched,
                              keep=k, route=r, **result)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                if args.fit:
                    examples.append((sample, result["net"]))
            snap = env.step(actions, order=order, until=600).snapshot
            bar.update(min(env.time, 600-args.horizon)-t)
    if env.time < 600-args.horizon-1e-8 or env.totals["invalid"]:
        raise RuntimeError("原轨迹截尾或产生非法动作")
    if hasattr(env.geometry, "close"):
        env.geometry.close()
    return examples


def route_logit(model, sample):
    """分层解码比较全部 ROUTE 概率质量与 KEEP。无在建路径时没有 CANCEL。"""
    dist = model.masked_distribution(sample.graph, sample.flow_index, sample.mask,
                                     peer_opp_features=sample.peer_opp_features)
    return torch.logsumexp(dist.logits[1:], dim=0) - dist.logits[0]


def fit(model, examples, margin):
    """仅调整依赖流状态的保持动作头，冻结图编码器和候选排序，并限制偏离原策略。"""
    data = [(s, g) for s, g in examples if abs(g) > margin]
    if len(data) < 8 or len({g > 0 for _, g in data}) < 2:
        raise ValueError("具有明确收益的正负例不足，拒绝导出模型")
    model.eval()
    model.requires_grad_(False)
    model.actor_keep_head.requires_grad_(True)
    params = list(model.actor_keep_head.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    # 保持梯度模式以使用可微 PyTorch 前向，避免无梯度推理缓存复用旧权重。
    ref = [route_logit(model, s).detach() for s, _ in data]
    for _ in make_progress(range(3), desc="切换收益辅助训练", unit="epoch"):
        opt.zero_grad()
        for (sample, gain), old in zip(data, ref):
            z = route_logit(model, sample)
            target = z.new_tensor(float(gain > 0))
            loss = F.binary_cross_entropy_with_logits(z, target) + .5*(z-old).square()
            (loss/len(data)).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
        if norm == 0:
            raise RuntimeError("保持头无梯度")
        opt.step()
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--order-seed", type=int, default=17)
    parser.add_argument("--horizon", type=float, default=60.)
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--switch-price", type=float, default=.25)
    parser.add_argument("--pat-price", type=float, default=.05)
    parser.add_argument("--margin", type=float, default=.5)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if not 0 < args.horizon < 600 or args.bins < 1 or any(
        not math.isfinite(v) or v < 0 for v in (args.switch_price, args.pat_price, args.margin)
    ) or len(set(args.seeds)) != len(args.seeds):
        parser.error("回放参数错误或种子重复")
    if args.fit and not all(4001 <= s <= 4999 for s in args.seeds):
        parser.error("仅允许使用独立的辅助训练种子 4001–4999，禁止从盲测败局学习")
    _ensure_cpp_backend(True)
    torch.set_num_threads(1)
    raw = _load_clean_eval_raw(args.config)
    policy = load_any_policy(args.checkpoint, deterministic=True, order_seed=args.order_seed, device="cpu")
    if (not policy.model.enable_hierarchical_head or policy.safe_keep_min_life_s is not None
            or policy.btrdr_residual_prior != 0):
        parser.error("需要无硬掩码且无先验加分的分层策略")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(vars(args), parent_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    (args.output/"settings.json").write_text(json.dumps(metadata, default=str), encoding="utf8")
    data = []
    with (args.output/"pairs.jsonl").open("x", encoding="utf8") as stream:
        for seed in make_progress(args.seeds, desc="Hetero-MAPPO", unit="seed"):
            data.extend(gather(args, seed, policy, raw, stream))
    if args.fit:
        n = fit(policy.model, data, args.margin)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        # 旧优化器动量和历史评测都不属于此次候选，避免被误用为可续训的原始检查点。
        saved.pop("optimizer_state", None)
        saved["summary"] = {"algorithm": saved.get("summary", {}).get("algorithm", "hetero_mappo")}
        saved["model_state"] = policy.model.state_dict()
        saved["switch_replay"] = dict(parent_sha256=metadata["parent_sha256"], examples=n)
        # 只导出独立候选权重，禁止覆盖已有检查点。
        with (args.output/"candidate.pt").open("xb") as f:
            torch.save(saved, f)


if __name__ == "__main__":
    main()
