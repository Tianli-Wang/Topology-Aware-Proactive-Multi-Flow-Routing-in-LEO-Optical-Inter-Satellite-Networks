"""场景 B 的单次主动切换回放、自身/同伴收益归因与可选离线微调。只在服务器 Studio 任务中运行。"""
import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from counterfactual_replay import clone_env_for_counterfactual, stateless_order
from eval_purerl_v3 import _load_clean_eval_raw
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from leo_routing.experiment.phase3 import _ensure_cpp_backend
from leo_routing.learning.parallel import build_env_from_raw, load_any_policy

# 高带宽大象流划分阈值，与 P0 诊断脚本 trace_stage_interruptions.py 保持一致。
ELEPHANT_RATE_THRESHOLD_BPS = 1.5e6
# 临期主动预切剩余寿命判定阈值（秒），与场景 B 豁免开关窗口对齐。
EXPIRING_LIFE_THRESHOLD_S = 25.0


def _classify_quadrant(self_gain: float, peer_gain: float, eps: float = 1e-6) -> str:
    """按自身收益 ΔJ_self 与同伴收益 ΔJ_peer 对切换效果进行四象限细致归类。"""
    if abs(self_gain) <= eps and abs(peer_gain) <= eps:
        return "neutral"
    if self_gain > eps and peer_gain >= -eps:
        return "win_win"
    if self_gain > eps and peer_gain < -eps:
        return "selfish_net_pos" if (self_gain + peer_gain) > eps else "selfish_harmful"
    if self_gain <= eps and peer_gain > eps:
        return "altruistic_net_pos" if (self_gain + peer_gain) > eps else "altruistic_net_neg"
    return "lose_lose"


def _format_horizon_key(horizon: float) -> str:
    """将时间窗口长度格式化为稳定的 JSON 字符串键。"""
    if abs(horizon - round(horizon)) < 1e-9:
        return str(int(round(horizon)))
    return f"{horizon:g}"


class CommonOrder:
    """续航按物理时刻和流号排列，避免分支多一次事件就改变整个后续顺位。"""

    def __init__(self, env, seed):
        self.env, self.seed = env, seed

    def sample(self, population, k):
        assert len(population) == k
        return stateless_order(population, self.env.time, self.seed)


def branch(
    source,
    policy,
    order_rng,
    fid,
    action,
    horizon,
    order_seed,
    *,
    horizons=None,
    pat_seed_offset: int = 0,
):
    """先重放当前轮相同顺位及决策前缀，只干预焦点流，随后恢复同一模型并分解全网积分收益。"""
    # 若原环境已经计入资源惩罚，直接相减会把开销误归给同伴，且产生双重惩罚。
    w = source.config.weights
    if w.switch or w.pat_start or w.rejection or w.invalid:
        raise ValueError("回放仅接受纯物理成本环境")
    env = clone_env_for_counterfactual(source)
    if pat_seed_offset != 0:
        # 仅偏移后续 PAT 采样种子，不触碰原环境或已采样历史状态。
        env._seed = source._seed + int(pat_seed_offset)
        env.pat_seed = env._seed
    actor = copy.copy(policy)
    actor.order_rng = copy.deepcopy(order_rng)

    primary_h = float(horizon)
    target_horizons = sorted({primary_h} | ({float(h) for h in horizons} if horizons is not None else set()))
    if any(not math.isfinite(h) or h <= 0.0 for h in target_horizons):
        raise ValueError("回放窗口长度必须为正有限数")
    t0 = env.time
    max_h = max(target_horizons)
    end = t0 + max_h

    hits = []
    base_sw = source.totals["switches"]
    base_pat = source.totals["pat_starts"]
    base_comp = source.totals["completions"]
    base_missed = source.handover_missed_expiry
    # 累计字典统一存放相对分支起点 t0 的各项增量。
    acc = {
        "own_wait": 0.0,
        "own_intr": 0.0,
        "own_delay": 0.0,
        "peer_wait": 0.0,
        "peer_intr": 0.0,
        "peer_delay": 0.0,
        "peer_elephant_wait": 0.0,
        "peer_mice_wait": 0.0,
        "peer_elephant_intr": 0.0,
        "peer_mice_intr": 0.0,
        "wait_s": 0.0,
        "intr_s": 0.0,
    }
    snapshots: dict[float, dict] = {}

    def _build_snapshot(vals: dict[str, float], world_obj) -> dict:
        own_val = vals["own_wait"] + vals["own_intr"] + vals["own_delay"]
        peer_val = vals["peer_wait"] + vals["peer_intr"] + vals["peer_delay"]
        return {
            "cost": own_val + peer_val,
            "own": own_val,
            "peer": peer_val,
            "wait": vals["wait_s"],
            "interruption": vals["intr_s"],
            "own_wait": vals["own_wait"],
            "own_intr": vals["own_intr"],
            "own_delay": vals["own_delay"],
            "peer_wait": vals["peer_wait"],
            "peer_intr": vals["peer_intr"],
            "peer_delay": vals["peer_delay"],
            "peer_elephant_wait": vals["peer_elephant_wait"],
            "peer_mice_wait": vals["peer_mice_wait"],
            "peer_elephant_intr": vals["peer_elephant_intr"],
            "peer_mice_intr": vals["peer_mice_intr"],
            "switches": int(world_obj.totals["switches"] - base_sw),
            "pat": int(world_obj.totals["pat_starts"] - base_pat),
            "completions": int(world_obj.totals["completions"] - base_comp),
            "missed_expiry": int(world_obj.handover_missed_expiry - base_missed),
        }

    def intervene(snap, options, sample, probs):
        if sample.flow_id == fid:
            hits.append(fid)
            return options.index(action)
        return None

    def integrate(world, dt):
        # 严格对齐 environment.py 中的权重尺度与中点积分公式，分别累计焦点流与同伴分项成本。
        if dt <= 0.0:
            return
        scale = 1.0 if world.config.event_driven else float(world.config.delta_t)
        weights = world.config.weights
        midpoint = world.time + dt / 2.0
        delta = {k: 0.0 for k in acc}
        for f in world.flows.values():
            is_self = (f.id == fid)
            is_elephant = float(f.rate) >= ELEPHANT_RATE_THRESHOLD_BPS
            if f.service_path:
                delay = sum(world.geometry.distance(e, midpoint) for e in f.service_path) / world.config.light_speed
                delay += len(f.service_path) * world.config.relay_processing_s
                lat_cost = (dt * delay / world.config.latency_reference) / scale * weights.latency
                if is_self:
                    delta["own_delay"] += lat_cost
                else:
                    delta["peer_delay"] += lat_cost
            elif f.ever_served:
                intr_cost = (dt / scale) * weights.interruption
                delta["intr_s"] += dt
                if is_self:
                    delta["own_intr"] += intr_cost
                else:
                    delta["peer_intr"] += intr_cost
                    if is_elephant:
                        delta["peer_elephant_intr"] += intr_cost
                    else:
                        delta["peer_mice_intr"] += intr_cost
            else:
                wait_cost = (dt / scale) * weights.waiting
                delta["wait_s"] += dt
                if is_self:
                    delta["own_wait"] += wait_cost
                else:
                    delta["peer_wait"] += wait_cost
                    if is_elephant:
                        delta["peer_elephant_wait"] += wait_cost
                    else:
                        delta["peer_mice_wait"] += wait_cost

        # 在离散边沿之前截获中间窗口；若窗口恰好落在子区间右端则留给下一个后结算区间或结束态记录。
        for h in target_horizons:
            if h in snapshots:
                continue
            t_target = t0 + h
            if world.time - 1e-9 <= t_target < world.time + dt - 1e-9:
                frac = min(1.0, max(0.0, (t_target - world.time) / dt))
                interp = {k: acc[k] + frac * delta[k] for k in acc}
                snapshots[h] = _build_snapshot(interp, world)

        for k in acc:
            acc[k] += delta[k]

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
    if abs(env.time - end) > 1e-7 or env.totals["invalid"] != source.totals["invalid"]:
        raise RuntimeError("分支未足时或有非法动作")

    # 用环境终点精确状态刷新最大窗口，并执行严格成本与分项守恒校验。
    cost = env.total_cost - source.total_cost
    wait_total = env.waiting_seconds - source.waiting_seconds
    intr_total = env.interruption_seconds - source.interruption_seconds
    final_snap = _build_snapshot(acc, env)
    if (
        not math.isclose(final_snap["own"] + final_snap["peer"], cost, rel_tol=1e-6, abs_tol=1e-5)
        or not math.isclose(final_snap["wait"], wait_total, rel_tol=1e-6, abs_tol=1e-5)
        or not math.isclose(final_snap["interruption"], intr_total, rel_tol=1e-6, abs_tol=1e-5)
        or not math.isclose(
            final_snap["peer_elephant_wait"] + final_snap["peer_mice_wait"],
            final_snap["peer_wait"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        )
        or not math.isclose(
            final_snap["peer_elephant_intr"] + final_snap["peer_mice_intr"],
            final_snap["peer_intr"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        )
    ):
        raise RuntimeError("反事实分项累计未通过全网成本守恒校验")
    final_snap["cost"] = cost
    final_snap["wait"] = wait_total
    final_snap["interruption"] = intr_total
    snapshots[max_h] = final_snap
    for h in target_horizons:
        if h not in snapshots:
            snapshots[h] = copy.deepcopy(final_snap)

    result = copy.deepcopy(snapshots[primary_h])
    if horizons is not None:
        result["by_horizon"] = {
            _format_horizon_key(h): copy.deepcopy(snapshots[h]) for h in target_horizons
        }
    return result


def label(keep, route, switch_price, pat_price):
    """标签分开记录物理收益、自身/同伴拆解与额外资源消耗；价格只用于学习，绝不改写评测成本。"""
    gain = keep["cost"] - route["cost"]
    extra_sw = route["switches"] - keep["switches"]
    extra_pat = route["pat"] - keep["pat"]
    out = dict(
        gain=gain,
        extra_switches=extra_sw,
        extra_pat=extra_pat,
        net=gain - switch_price * extra_sw - pat_price * extra_pat,
    )
    if "own" in keep and "own" in route and "peer" in keep and "peer" in route:
        self_gain = keep["own"] - route["own"]
        peer_gain = keep["peer"] - route["peer"]
        if not math.isclose(self_gain + peer_gain, gain, rel_tol=1e-6, abs_tol=1e-5):
            raise RuntimeError("自身收益与同伴收益之和未守恒于总物理收益")
        out["self_gain"] = self_gain
        out["peer_gain"] = peer_gain
        out["quadrant"] = _classify_quadrant(self_gain, peer_gain)
    if "peer_wait" in keep and "peer_wait" in route:
        peer_wait_gain = keep["peer_wait"] - route["peer_wait"]
        peer_intr_gain = keep["peer_intr"] - route["peer_intr"]
        peer_delay_gain = keep["peer_delay"] - route["peer_delay"]
        if not math.isclose(
            peer_wait_gain + peer_intr_gain + peer_delay_gain,
            out["peer_gain"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ):
            raise RuntimeError("同伴等待/中断/时延收益之和未守恒于同伴总收益")
        out.update(
            self_wait_gain=keep["own_wait"] - route["own_wait"],
            self_intr_gain=keep["own_intr"] - route["own_intr"],
            self_delay_gain=keep["own_delay"] - route["own_delay"],
            peer_wait_gain=peer_wait_gain,
            peer_intr_gain=peer_intr_gain,
            peer_delay_gain=peer_delay_gain,
            peer_elephant_wait_gain=keep["peer_elephant_wait"] - route["peer_elephant_wait"],
            peer_mice_wait_gain=keep["peer_mice_wait"] - route["peer_mice_wait"],
            peer_elephant_intr_gain=keep["peer_elephant_intr"] - route["peer_elephant_intr"],
            peer_mice_intr_gain=keep["peer_mice_intr"] - route["peer_mice_intr"],
            delta_completions=route.get("completions", 0) - keep.get("completions", 0),
            delta_missed_expiry=route.get("missed_expiry", 0) - keep.get("missed_expiry", 0),
        )
    return out


def gather(args, seed, policy, raw, stream):
    """每个时间段最多取一次切换与一次保持，支持窗口敏度、多未来稳定性测试与时间段分片并行。"""
    random.seed(seed)
    torch.manual_seed(seed)
    policy.order_rng = random.Random(args.order_seed)
    env = build_env_from_raw(seed, raw)
    snap = env.observe()
    used, examples = set(), []

    raw_horizons = getattr(args, "horizons", None)
    horizons = sorted({float(h) for h in raw_horizons} | {float(args.horizon)}) if raw_horizons else None
    max_horizon = max(horizons) if horizons is not None else float(args.horizon)
    replicas = int(getattr(args, "replicas", 1))
    quiet_progress = bool(getattr(args, "quiet_progress", False))
    raw_bins = getattr(args, "bin_indices", None)
    target_bins = set(raw_bins) if raw_bins is not None else None
    if target_bins is not None and (not target_bins or any(b < 0 or b >= args.bins for b in target_bins)):
        raise ValueError("--bin-indices 超出 [0, bins) 范围")

    # 取每段内随机起点之后的第一个合格决策，使同一 (seed, bins, max_horizon) 在分片间起止完全一致。
    rng = random.Random(seed)
    width = (600.0 - max_horizon) / args.bins
    starts = [(i + rng.random() * 0.75) * width for i in range(args.bins)]
    required_bins = target_bins if target_bins is not None else set(range(args.bins))
    max_target_bin = max(required_bins)

    with make_progress(
        total=600.0 - max_horizon,
        unit="s",
        desc=f"配对回放 {seed}",
        enabled=not quiet_progress,
    ) as bar:
        for _ in range(7200):
            t = env.time
            if t >= 600.0 - max_horizon:
                break
            if all((b, tf) in used for b in required_bins for tf in (True, False)):
                break
            index = min(int(t / width), args.bins - 1)
            if target_bins is not None and index > max_target_bin:
                break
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
                    cur_eff = float(env.path_effective_rate(flow, flow.service_path))
                    tgt_eff = float(env.path_effective_rate(flow, options[best].path))
                    rem_life = min(
                        (env.geometry.lifetime(e, env.time, env.config.lookahead) for e in flow.service_path),
                        default=0.0,
                    )
                    rem_tx = float(flow.remaining_data) / max(cur_eff, 1e-6)
                    ctx = {
                        "bin": index,
                        "flow_class": "elephant" if float(flow.rate) >= ELEPHANT_RATE_THRESHOLD_BPS else "mice",
                        "flow_rate_bps": float(flow.rate),
                        "cur_eff_rate_bps": cur_eff,
                        "target_eff_rate_bps": tgt_eff,
                        "flow_is_throttled": cur_eff < 0.99 * float(flow.rate),
                        "target_is_wider": tgt_eff > 1.01 * cur_eff,
                        "remaining_life_s": float(rem_life),
                        "remaining_tx_s": float(rem_tx),
                        "is_expiring_necessary": (rem_life <= EXPIRING_LIFE_THRESHOLD_S) and (rem_tx > rem_life),
                        "keep_prob": float(probs[0]),
                        "route_prob": float(probs[best]),
                        "active_waiting_flows": sum(
                            1 for fl in state.flows.values()
                            if fl.service_path is None and not fl.ever_served
                        ),
                        "active_waiting_elephants": sum(
                            1 for fl in state.flows.values()
                            if fl.service_path is None and not fl.ever_served
                            and float(fl.rate) >= ELEPHANT_RATE_THRESHOLD_BPS
                        ),
                        "active_interrupted_flows": sum(
                            1 for fl in state.flows.values()
                            if fl.service_path is None and fl.ever_served
                        ),
                    }
                    selected.append((sample, options[0], options[best], key[1], ctx))

            active = (
                index in required_bins
                and t >= starts[index]
                and not all((index, b) in used for b in (True, False))
            )
            policy.replay_intervention = capture if active else None
            if active:
                before = copy.deepcopy(policy.order_rng)
            order, actions = policy.decide(env, snap)
            policy.replay_intervention = None
            if selected:
                sample, keep, route, switched, ctx = selected[0]
                # r=0 使用主随机源并同时收集多窗口指标；r>=1 仅评估主窗口，检验未来随机性下的标签方差。
                k, r = [
                    branch(
                        env, policy, before, sample.flow_id, a, args.horizon,
                        args.order_seed, horizons=horizons, pat_seed_offset=0,
                    )
                    for a in (keep, route)
                ]
                result = label(k, r, args.switch_price, args.pat_price)
                record = dict(
                    seed=seed,
                    time=t,
                    flow=sample.flow_id,
                    switched=switched,
                    order_seed=args.order_seed,
                    horizon_s=float(args.horizon),
                    context=ctx,
                    keep={key: val for key, val in k.items() if key != "by_horizon"},
                    route={key: val for key, val in r.items() if key != "by_horizon"},
                    **result,
                )
                if horizons is not None:
                    record["by_horizon_labels"] = {
                        _format_horizon_key(h): label(
                            k["by_horizon"][_format_horizon_key(h)],
                            r["by_horizon"][_format_horizon_key(h)],
                            args.switch_price,
                            args.pat_price,
                        )
                        for h in horizons
                    }
                if replicas > 1:
                    rep_labels = [result]
                    for rep in range(1, replicas):
                        rep_order_seed = args.order_seed + rep
                        rep_pat_offset = rep * 1009
                        k_rep, r_rep = [
                            branch(
                                env, policy, before, sample.flow_id, a, args.horizon,
                                rep_order_seed, horizons=None, pat_seed_offset=rep_pat_offset,
                            )
                            for a in (keep, route)
                        ]
                        rep_labels.append(label(k_rep, r_rep, args.switch_price, args.pat_price))
                    gains = [float(x["gain"]) for x in rep_labels]
                    nets = [float(x["net"]) for x in rep_labels]
                    record["replica_labels"] = rep_labels
                    record["stability"] = {
                        "gains": gains,
                        "nets": nets,
                        "mean_gain": statistics.fmean(gains),
                        "std_gain": statistics.stdev(gains),
                        "mean_net": statistics.fmean(nets),
                        "std_net": statistics.stdev(nets),
                        "all_same_sign_gain": (all(v > 0 for v in gains) or all(v < 0 for v in gains)),
                        "all_same_sign_net": (all(v > 0 for v in nets) or all(v < 0 for v in nets)),
                    }
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                if args.fit:
                    examples.append((sample, result["net"]))
            snap = env.step(actions, order=order, until=600).snapshot
            bar.update(min(env.time, 600.0 - max_horizon) - t)
    if env.totals["invalid"]:
        raise RuntimeError("原轨迹产生非法动作")
    if target_bins is None and env.time < 600.0 - max_horizon - 1e-8:
        raise RuntimeError("原轨迹截尾")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--order-seed", type=int, default=17)
    parser.add_argument("--horizon", type=float, default=60.)
    parser.add_argument("--horizons", type=float, nargs="+", default=None,
                        help="同步记录的多评估时间窗口（秒），与 --horizon 共享同一条展开轨迹")
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--bin-indices", type=int, nargs="+", default=None,
                        help="仅回放指定时间段下标列表，用于多进程分片并行")
    parser.add_argument("--replicas", type=int, default=1,
                        help="配对未来随机重采样次数（>1 时检验标签方差与符号一致性）")
    parser.add_argument("--switch-price", type=float, default=.25)
    parser.add_argument("--pat-price", type=float, default=.05)
    parser.add_argument("--margin", type=float, default=.5)
    parser.add_argument("--quiet-progress", action="store_true",
                        help="并发子进程中关闭内层进度条避免日志刷屏")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args(argv)
    all_horizons = [args.horizon] + (list(args.horizons) if args.horizons else [])
    if (
        any(not math.isfinite(h) or not (0 < h < 600) for h in all_horizons)
        or args.bins < 1
        or args.replicas < 1
        or any(not math.isfinite(v) or v < 0 for v in (args.switch_price, args.pat_price, args.margin))
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("回放参数错误或种子重复")
    if args.bin_indices is not None and any(b < 0 or b >= args.bins for b in args.bin_indices):
        parser.error("--bin-indices 超出 [0, bins) 范围")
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
    (args.output / "settings.json").write_text(json.dumps(metadata, default=str), encoding="utf8")
    data = []
    with (args.output / "pairs.jsonl").open("x", encoding="utf8") as stream:
        for seed in make_progress(
            args.seeds,
            desc="Hetero-MAPPO",
            unit="seed",
            enabled=not args.quiet_progress,
        ):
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
        with (args.output / "candidate.pt").open("xb") as f:
            torch.save(saved, f)


if __name__ == "__main__":
    main()
