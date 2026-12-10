"""P0-2 异构图池化升级与竞争感知统一动作头消融对照验证脚本。

在完全冻结 P0-1 异构图特征、Critic 读取结构（留待 P0-3）与训练器配置的前提下，
严格控制变量，使用同一隐藏层宽度（hidden_dim=64）与 3 个初始化种子（7, 19, 43），
系统对比 5 组模型结构配置：
- G1_p01_base:     (alt=False, bottleneck=False, unified=False)  P0-1 基准
- G2_alt_pool:     (alt=True,  bottleneck=False, unified=False)  仅开启备路极值+注意力池化
- G3_bottleneck:   (alt=False, bottleneck=True,  unified=False)  仅开启路径沿途跳瓶颈池化
- G4_unified_head: (alt=False, bottleneck=False, unified=True)   仅开启竞争感知 KEEP/CANCEL 统一头
- P02_full:        (alt=True,  bottleneck=True,  unified=True)   P0-2 完整版

覆盖四组核心验证实验：
- 实验 1：竞争流同均值不同最优备路分辨（验证问题 1：候选池极值+注意力池化）
- 实验 2：跨跳数单点瓶颈争用泛化（仅在 2–3 跳拟合，在 6/10/14 跳留出测试，验证问题 2）
- 实验 3：竞争感知 KEEP/CANCEL 决策（3A 纯 KEEP/CANCEL 取消冗余预留；3B KEEP vs 单可行 ROUTE，验证问题 3）
- 实验 4：Heavy 1584 星稳态场景（60s 预热后 16 步同状态配对）局部子图/合批等价性与耗时开销基准
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.core.progress import make_progress
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.batching import _batched_actor_logprobs_and_entropy
from leo_routing.learning.graph import (
    RoundGraphCache,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import build_env_from_raw
from leo_routing.learning.trainer import FlowSample, split_actor_critic_params
from leo_routing.scenario.traffic import ScriptedTraffic


VARIANTS: tuple[tuple[str, bool, bool, bool], ...] = (
    ("G1_p01_base", False, False, False),
    ("G2_alt_pool", True, False, False),
    ("G3_bottleneck", False, True, False),
    ("G4_unified_head", False, False, True),
    ("P02_full", True, True, True),
)


def _btrdr_pick(env: RoutingEnv, snap, fid: int) -> Action:
    """按 BTRDR-Rand 规则选择当前流在物理可行候选中的默认动作。"""
    flow = snap.flows[fid]
    if flow.target_path is not None:
        return Action.keep()
    for p in snap.candidates.get(fid, ()):
        if env.can_preview_action(snap, fid, Action.route(p)):
            return Action.route(p)
    return Action.keep()


def _predict_rel_scores(model, graph, flow_idx: int, mask: torch.Tensor, slots: list[int]) -> torch.Tensor:
    """用 Actor 动作 logits 减去参考槽打分，构造可微净收益估计。"""
    dist = model.masked_distribution(graph, flow_idx, mask, _is_local=True)
    scores = dist.logits[slots]
    return scores - scores[0]


def _fit_and_eval_variant(
    train_items: list[dict],
    test_items: list[dict],
    *,
    variant_name: str,
    enable_alt_pool: bool,
    enable_bottleneck_pool: bool,
    enable_unified_head: bool,
    seeds: tuple[int, ...] = (7, 19, 43),
    epochs: int = 90,
    lr: float = 5e-4,
) -> list[dict]:
    """在固定反事实监督协议下用多种子拟合指定模型变体并评估留出工况。"""
    results: list[dict] = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_actor_critic(
            "r3_hetero",
            64,
            enable_alt_pool=enable_alt_pool,
            enable_bottleneck_pool=enable_bottleneck_pool,
            enable_unified_head=enable_unified_head,
        )
        actor_params, _ = split_actor_critic_params(model)
        opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
        rng = random.Random(seed)

        model.train()
        for _ in range(epochs):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            opt.zero_grad()
            losses = []
            for idx in order:
                it = train_items[idx]
                scores = _predict_rel_scores(model, it["graph"], it["flow_idx"], it["mask"], it["slots"])
                y = scores.new_tensor(it["rel_gains"]) / 5.0
                ranking = -(torch.softmax(y, dim=0) * torch.log_softmax(scores, dim=0)).sum()
                regression = F.smooth_l1_loss(scores[1:], y[1:])
                losses.append(ranking + regression)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            for it in test_items:
                dist = model.masked_distribution(it["graph"], it["flow_idx"], it["mask"], _is_local=True)
                probs = dist.probs.tolist()
                slot_probs = {lbl: float(probs[s]) for lbl, s in zip(it["labels"], it["slots"])}
                choice = max(slot_probs, key=slot_probs.get)
                costs = it["costs"]
                best_cost = min(costs.values())
                regret = float(costs[choice] - best_cost)
                opt_label = min(costs, key=costs.get)
                pred_rel = (5.0 * (dist.logits[it["slots"]] - dist.logits[it["slots"][0]])).tolist()
                mae = mean(abs(a - b) for a, b in zip(pred_rel[1:], it["rel_gains"][1:]))
                results.append(
                    {
                        "variant": variant_name,
                        "seed": seed,
                        "cond": it["cond"],
                        "group": it.get("group", it["cond"]),
                        "probs": slot_probs,
                        "choice": choice,
                        "optimal": opt_label,
                        "correct": int(regret <= 1e-6),
                        "regret": regret,
                        "mae": mae,
                    }
                )
    return results


# ==============================================================================
# 实验 1：同均值不同最优备路分辨（验证问题 1：候选池极值+注意力池化）
# ==============================================================================

def _build_exp1_item(
    bak_pat_extras: tuple[float, float, float],
    *,
    delta_a: float = 4.0,
    cond_name: str = "",
    group_name: str = "",
) -> dict:
    """构造竞争流 B 拥有 2 条共享终端主路与 3 条备路的受控场景。

    关键设计：
    - B 的两条竞争主路分别使用 (1,0;4,0)（2.0s）与 (1,0;4,1)（2.2s），
      使得单路 alt_regret_s 与单边 edge_avoid_regret_s 始终为 0.2s 常数，无法泄露 3 条独立备路的优劣；
    - 3 条独立备路的额外建链耗时 bak_pat_extras 可构造为“同均值但最小值完全不同”（Easy vs Hard），
      检验纯均值池化（G1）与极值+注意力池化（G2/P02）在同均值配对下的分辨能力。
    """
    e_a_in = Edge(0, 0, 1, 1)
    e_a_prim = Edge(1, 0, 2, 0)
    e_a_d0 = Edge(0, 1, 5, 0)
    e_a_d1 = Edge(2, 1, 5, 1)

    e_b_in0 = Edge(1, 2, 3, 0)
    e_b_in1 = Edge(1, 3, 3, 1)
    e_b_p0 = Edge(1, 0, 4, 0)
    e_b_p1 = Edge(1, 0, 4, 1)

    bak_hops = []
    pat_map: dict[Edge, float] = {
        e_a_in: 0.0,
        e_a_prim: 2.0,
        e_a_d0: 0.0,
        e_a_d1: 2.0 + float(delta_a),
        e_b_in0: 0.0,
        e_b_in1: 0.0,
        e_b_p0: 2.0,
        e_b_p1: 2.2,
    }
    for k, d_val in enumerate(bak_pat_extras):
        relay = 6 + k
        h0 = Edge(3, 2 + k, relay, 0)
        h1 = Edge(4, 2 + k, relay, 1)
        pat_map[h0] = 0.0
        pat_map[h1] = 2.0 + float(d_val)
        bak_hops.append((h0, h1))

    class _Exp1Geom:
        nodes = tuple(range(6 + len(bak_pat_extras)))
        edges = tuple(sorted(pat_map))
        ground_nodes = frozenset()

        def available(self, edge, time):
            return True

        def lifetime(self, edge, time, horizon):
            return float(horizon)

        def distance(self, edge, time):
            return 300_000.0

        def next_event(self, time):
            return time + 100.0

        def phase(self, time):
            return 0.0

        def pat_duration(self, edge, default):
            return pat_map[edge]

    geom = _Exp1Geom()
    cfg = EnvConfig(event_driven=True, delta_t=60.0, channel_slots=4, lookahead=60.0, allow_rejection=False)
    p_a_prim = (e_a_in, e_a_prim)
    p_a_det = (e_a_d0, e_a_d1)
    b_cands = [
        (e_b_in0, e_b_p0),
        (e_b_in1, e_b_p1),
        *bak_hops,
    ]
    cands = {0: [p_a_prim, p_a_det], 1: b_cands}

    def _setup():
        traf = ScriptedTraffic(
            [
                Flow(0, 0, 2, 0.0, 12.0, 12.0, 1.0),
                Flow(1, 3, 4, 0.0, 4.0, 4.0, 1.0),
            ]
        )
        return RoutingEnv(cfg, geom, traf)

    env = _setup()
    snap = replace(env.observe(), candidates=cands)
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    idx_a = g.flow_ids.index(0)
    opts = g.actions[idx_a]
    act_map = {"primary": Action.route(p_a_prim), "detour": Action.route(p_a_det), "keep": Action.keep()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup()
        first = True
        while (0 in e_sim.flows or 1 in e_sim.flows) and e_sim.time < 80.0:
            w = replace(e_sim.observe(), candidates={fid: cands.get(fid, []) for fid in e_sim.flows})
            order = tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid == 0 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            e_sim.step(acts, order=order, until=80.0)
            first = False
        costs[lbl] = sum(e_sim.flow_waiting_seconds.get(fid, 0.0) for fid in (0, 1))

    labels = ["primary", "detour", "keep"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["primary"]
    return {
        "cond": cond_name or f"bak={bak_pat_extras}",
        "group": group_name or "all",
        "graph": g,
        "flow_idx": idx_a,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


# ==============================================================================
# 实验 2：跨跳数单点瓶颈争用泛化（验证问题 2：路径瓶颈跳聚合）
# ==============================================================================

def _build_exp2_item(
    num_hops: int,
    backup_d_s: float,
    *,
    delta_a: float = 3.0,
    cond_name: str = "",
) -> dict:
    """构造焦点流主路长度为 num_hops 跳、仅首跳存在端口争用的跨跳数泛化样本。"""
    assert num_hops >= 2
    # 主路节点链: 0 -> 1 -> 2 -> ... -> (num_hops)
    # 其中仅第 0 跳 (0, 0; 1, 0) 使用与流 B 争用的终端 (1, 0)；
    # 其余 1..num_hops-1 跳为独立终端且零建链耗时（仅传播+OEO 微小固定偏移）。
    dst = num_hops
    b_src = dst + 1
    b_dst = dst + 2
    alt_relay = dst + 3
    b_bak_relay = dst + 4

    prim_edges: list[Edge] = [Edge(0, 0, 1, 0)]
    pat_map: dict[Edge, float] = {prim_edges[0]: 2.0}
    for h in range(1, num_hops):
        u, v = h, h + 1
        # 注意 Edge 严格按 i < j 规范存储；中间链节点编号严格递增 u < v，终端彼此正交
        e = Edge(u, 2, v, 1)
        prim_edges.append(e)
        pat_map[e] = 0.0

    # 流 A 备路：2 跳 0 -> alt_relay -> dst
    e_a_d0 = Edge(0, 1, alt_relay, 0)
    e_a_d1 = Edge(dst, 3, alt_relay, 1)
    pat_map[e_a_d0] = 0.0
    pat_map[e_a_d1] = 2.0 + float(delta_a)

    # 流 B 主路：经 (1, 0) 到 b_dst（与流 A 首跳争用终端 (1, 0)），另配 2 跳备路
    e_b_in = Edge(1, 4, b_src, 0)
    e_b_prim = Edge(1, 0, b_dst, 0)
    e_b_d0 = Edge(b_src, 1, b_bak_relay, 0)
    e_b_d1 = Edge(b_dst, 1, b_bak_relay, 1)
    pat_map[e_b_in] = 0.0
    pat_map[e_b_prim] = 2.0
    pat_map[e_b_d0] = 0.0
    pat_map[e_b_d1] = 2.0 + float(backup_d_s)

    class _Exp2Geom:
        nodes = tuple(range(b_bak_relay + 1))
        edges = tuple(sorted(pat_map))
        ground_nodes = frozenset()

        def available(self, edge, time):
            return True

        def lifetime(self, edge, time, horizon):
            return float(horizon)

        def distance(self, edge, time):
            # 让额外跳的传播时延保持极小值，确保多跳下主路与备路成本差纯粹由瓶颈争用主导
            return 300_000.0 if (edge == prim_edges[0] or edge in (e_a_d0, e_a_d1, e_b_prim, e_b_d1)) else 3_000.0

        def next_event(self, time):
            return time + 100.0

        def phase(self, time):
            return 0.0

        def pat_duration(self, edge, default):
            return pat_map[edge]

    geom = _Exp2Geom()
    cfg = EnvConfig(
        event_driven=True,
        delta_t=60.0,
        channel_slots=4,
        lookahead=60.0,
        relay_processing_s=0.0,
        allow_rejection=False,
    )
    p_a_prim = tuple(prim_edges)
    p_a_det = (e_a_d0, e_a_d1)
    cands = {
        0: [p_a_prim, p_a_det],
        1: [(e_b_in, e_b_prim), (e_b_d0, e_b_d1)],
    }

    def _setup():
        traf = ScriptedTraffic(
            [
                Flow(0, 0, dst, 0.0, 10.0, 10.0, 1.0),
                Flow(1, b_src, b_dst, 0.0, 4.0, 4.0, 1.0),
            ]
        )
        return RoutingEnv(cfg, geom, traf)

    env = _setup()
    snap = replace(env.observe(), candidates=cands)
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    idx_a = g.flow_ids.index(0)
    opts = g.actions[idx_a]
    act_map = {"primary": Action.route(p_a_prim), "detour": Action.route(p_a_det), "keep": Action.keep()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup()
        first = True
        while (0 in e_sim.flows or 1 in e_sim.flows) and e_sim.time < 80.0:
            w = replace(e_sim.observe(), candidates={fid: cands.get(fid, []) for fid in e_sim.flows})
            order = tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid == 0 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            e_sim.step(acts, order=order, until=80.0)
            first = False
        costs[lbl] = sum(e_sim.flow_waiting_seconds.get(fid, 0.0) for fid in (0, 1))

    labels = ["primary", "detour", "keep"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["primary"]
    return {
        "cond": cond_name or f"L={num_hops}_dB={backup_d_s:.1f}",
        "group": f"L={num_hops}",
        "graph": g,
        "flow_idx": idx_a,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


# ==============================================================================
# 实验 3：竞争感知 KEEP / CANCEL 统一动作头（验证问题 3）
# ==============================================================================

def _build_exp3a_cancel_item(backup_d_s: float | None, *, cond_name: str = "") -> dict:
    """构造纯 [KEEP, CANCEL] 场景（无其他 ROUTE 候选），验证 CANCEL 感知跨流槽位释放收益。

    机制设计：
    - e_shared (0,1;1,1) 共有 4 个并发槽位，PAT=5.0s；
    - 时刻 t=0：流 10 占用 e_srv=(0,0;1,0)（寿命仅 4.0s，需传 6.0s），并申请预留 target_path=(e_shared,)（占用第 1 槽）；
    - 同时背景流 20、21 占据 e_shared 的第 2、3 槽，使剩余自由槽位仅剩 1 个；
    - 时刻 t=0.5：两位并行到达者流 1（无备路）与流 2（拥有备路 d_B）均想使用 e_shared；
      * 若流 10 选择 KEEP：保留冗余通道直切无中断，但挤占掉最后一个槽，导致流 2 被迫走 d_B 备路；
      * 若流 10 选择 CANCEL：释放 target_path 槽位使流 1 与流 2 均共享 e_shared（流 2 免于走 d_B 备路），
        而流 10 自身需在 4.0s 服务中断时短暂等待再借用已被流 1/2 建好的 e_shared（恒定中断代价，不随 d_B 变化）。
    - 因此，d_B 较小时 KEEP 最优；d_B 较大时 CANCEL 释放共享槽最优！
    """
    e_srv = Edge(0, 0, 1, 0)
    e_shared = Edge(0, 1, 1, 1)
    e_b2_d0 = Edge(0, 2, 2, 0)
    e_b2_d1 = Edge(1, 2, 2, 1)
    e_bg_other = Edge(0, 3, 3, 0)

    pat_map: dict[Edge, float] = {
        e_srv: 0.0,
        e_shared: 5.0,
        e_b2_d0: 0.0,
        e_b2_d1: (float(backup_d_s) + 5.0) if backup_d_s is not None else 0.0,
        e_bg_other: 0.0,
    }

    class _Exp3aGeom:
        nodes = (0, 1, 2, 3)
        edges = tuple(sorted(pat_map))
        ground_nodes = frozenset()

        def available(self, edge, time):
            if edge == e_srv and time >= 4.0 - 1e-12:
                return False
            return True

        def lifetime(self, edge, time, horizon):
            if edge == e_srv:
                return max(0.0, 4.0 - time)
            return float(horizon)

        def distance(self, edge, time):
            return 300_000.0

        def next_event(self, time):
            return 4.0 if time < 4.0 - 1e-12 else time + 100.0

        def phase(self, time):
            return 0.0

        def pat_duration(self, edge, default):
            return pat_map[edge]

    geom = _Exp3aGeom()
    cfg = EnvConfig(
        event_driven=True,
        delta_t=60.0,
        channel_slots=4,
        lookahead=60.0,
        weights=CostWeights(waiting=1.0, interruption=2.0, switch=0.0, pat_start=0.0),
        allow_rejection=False,
    )
    cands_10_after = [(e_shared,)]
    cands_2 = [(e_shared,)] if backup_d_s is None else [(e_shared,), (e_b2_d0, e_b2_d1)]

    def _setup():
        bg = [
            Flow(10, 0, 1, 0.0, 6.0, 6.0, 1.0),
            Flow(20, 0, 1, 0.0, 100.0, 100.0, 1.0),
            Flow(21, 0, 1, 0.0, 100.0, 100.0, 1.0),
        ]
        e = RoutingEnv(cfg, geom, ScriptedTraffic(bg))
        # 先在 e_srv 与 e_shared 建立背景占用，再于 t=0.5 让流 10 以 MBB 进入 target_path=(e_shared,) 并注入流 1 与流 2
        e.step({10: Action.route((e_srv,)), 20: Action.route((e_shared,)), 21: Action.route((e_shared,))}, order=(10, 20, 21), until=0.5)
        # 为流 10 挂上 target_path=(e_shared,)，此时流 10 在 t=0.5 上同时持有 e_srv 与 target_path=e_shared
        e.flows[10].target_path = (e_shared,)
        e._cleanup()
        e.add_flow(Flow(1, 0, 1, 0.5, 4.0, 4.0, 1.0))
        e.add_flow(Flow(2, 0, 1, 0.5, 2.0, 2.0, 1.0))
        return e

    env = _setup()
    raw_snap = env.observe()
    # 焦点流 10 此刻没有任何其他 ROUTE 候选，actions[10] = (KEEP, CANCEL)
    cands_init = {10: [], 20: [], 21: [], 1: [(e_shared,)], 2: cands_2}
    snap = replace(raw_snap, candidates=cands_init)
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    idx_10 = g.flow_ids.index(10)
    opts = g.actions[idx_10]
    assert opts == (Action.keep(), Action.cancel()), f"预期纯 [KEEP, CANCEL]，实际={opts}"
    act_map = {"keep": Action.keep(), "cancel": Action.cancel()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup()
        cost_before = e_sim.total_cost
        first = True
        while any(fid in e_sim.flows for fid in (10, 1, 2)) and e_sim.time < 80.0:
            cur_cands = {
                fid: (cands_10_after if (fid == 10 and not first) else ([] if fid >= 20 else cands_init.get(fid, [])))
                for fid in e_sim.flows
            }
            w = replace(e_sim.observe(), candidates=cur_cands)
            order = (10, 1, 2, 20, 21) if first else tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid not in w.flows:
                    continue
                if fid >= 20:
                    acts[fid] = Action.keep()
                elif fid == 10 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            e_sim.step(acts, order=order, until=80.0)
            first = False
        costs[lbl] = float(e_sim.total_cost - cost_before)

    labels = ["keep", "cancel"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 10, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["keep"]
    return {
        "cond": cond_name or f"dB={backup_d_s}",
        "group": "3A_pure_keep_cancel",
        "graph": g,
        "flow_idx": idx_10,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


def _build_exp3b_keep_vs_route_item(backup_d_s: float | None, *, pat_a_s: float = 2.5, cond_name: str = "") -> dict:
    """构造仅有 1 条可行候选路径的 KEEP 暂缓 vs 立即 ROUTE 权衡样本（actions[0] = (KEEP, ROUTE)）。"""
    e_a_prim = Edge(0, 0, 1, 0)
    e_b_prim = Edge(1, 0, 2, 0)
    e_b_d0 = Edge(1, 1, 3, 0)
    e_b_d1 = Edge(2, 1, 3, 1)

    pat_map: dict[Edge, float] = {
        e_a_prim: float(pat_a_s),
        e_b_prim: 2.0,
        e_b_d0: 0.0,
        e_b_d1: (2.0 + float(backup_d_s)) if backup_d_s is not None else 0.0,
    }

    class _Exp3bGeom:
        nodes = (0, 1, 2, 3)
        edges = tuple(sorted(pat_map))
        ground_nodes = frozenset()

        def available(self, edge, time):
            return True

        def lifetime(self, edge, time, horizon):
            return float(horizon)

        def distance(self, edge, time):
            return 300_000.0

        def next_event(self, time):
            return time + 100.0

        def phase(self, time):
            return 0.0

        def pat_duration(self, edge, default):
            return pat_map[edge]

    geom = _Exp3bGeom()
    cfg = EnvConfig(event_driven=True, delta_t=60.0, channel_slots=4, lookahead=60.0, allow_rejection=False)
    b_cands = [(e_b_prim,)] if backup_d_s is None else [(e_b_prim,), (e_b_d0, e_b_d1)]
    cands = {0: [(e_a_prim,)], 1: b_cands}

    def _setup():
        traf = ScriptedTraffic(
            [
                Flow(0, 0, 1, 0.0, 8.0, 8.0, 1.0),
                Flow(1, 1, 2, 0.0, 2.0, 2.0, 1.0),
            ]
        )
        return RoutingEnv(cfg, geom, traf)

    env = _setup()
    snap = replace(env.observe(), candidates=cands)
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    idx_0 = g.flow_ids.index(0)
    opts = g.actions[idx_0]
    assert len(opts) == 2
    act_map = {"route": Action.route((e_a_prim,)), "keep": Action.keep()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup()
        first = True
        while (0 in e_sim.flows or 1 in e_sim.flows) and e_sim.time < 80.0:
            w = replace(e_sim.observe(), candidates={fid: cands.get(fid, []) for fid in e_sim.flows})
            order = (0, 1) if first else tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid not in w.flows:
                    continue
                if fid == 0 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            e_sim.step(acts, order=order, until=80.0)
            first = False
        costs[lbl] = sum(e_sim.flow_waiting_seconds.get(fid, 0.0) for fid in (0, 1))

    labels = ["keep", "route"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["keep"]
    return {
        "cond": cond_name or f"dB={backup_d_s}",
        "group": "3B_keep_vs_single_route",
        "graph": g,
        "flow_idx": idx_0,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


# ==============================================================================
# 实验 4：Heavy 1584 星稳态场景局部子图/合批等价性与计算耗时对比
# ==============================================================================

def _run_exp4_heavy_benchmark(steps: int = 16) -> dict:
    """在 1584 星 Heavy 稳态下对比 G1_p01_base 与 P02_full 的推理等价性与计算耗时变化。"""
    raw = _load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    _ensure_cpp_backend(True)
    env = build_env_from_raw(401, raw)
    try:
        policy = BTRDRRandPolicy(order_seed=17, use_lookahead=True, max_paths=env.config.max_paths)
        snap = env.observe()
        for _ in make_progress(range(200), desc="Exp4 预热60s", unit="evt"):
            if env.time >= 60.0 - 1e-9:
                break
            order, acts = policy.decide(env, snap)
            snap = env.step(acts, order=order, until=60.0).snapshot

        torch.manual_seed(7)
        m_g1 = build_actor_critic(
            "r3_hetero", 64, enable_alt_pool=False, enable_bottleneck_pool=False, enable_unified_head=False
        ).eval()
        torch.manual_seed(7)
        m_p02 = build_actor_critic(
            "r3_hetero", 64, enable_alt_pool=True, enable_bottleneck_pool=True, enable_unified_head=True
        ).eval()

        models = {"G1_p01_base": m_g1, "P02_full": m_p02}
        stats = {
            name: {
                "t_local": 0.0,
                "t_infer": 0.0,
                "decisions": 0,
                "max_local_vs_full_logit_err": 0.0,
                "max_batched_vs_single_logprob_err": 0.0,
            }
            for name in models
        }

        cur_snap = env.observe()
        samples_for_batch: dict[str, list[FlowSample]] = {name: [] for name in models}
        for st_idx in make_progress(range(steps), desc="Exp4 Heavy同状态配对基准", unit="step"):
            cand_snap = btrdr_candidate_snapshot(
                cur_snap,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=True,
                max_hops=env.config.max_hops,
            )
            ep = compute_endpoint_avail_ratios(cand_snap)
            rcache: dict = {}
            flow_ids = sorted(cand_snap.flows)
            order = tuple(random.Random(17 + st_idx).sample(flow_ids, len(flow_ids)))

            next_acts = None
            for name, mdl in models.items():
                st = stats[name]
                rc = RoundGraphCache(cand_snap)
                g0 = build_hetero_graph(
                    cand_snap,
                    allow_cancel=True,
                    use_lookahead=True,
                    compact_edges=True,
                    endpoint_avail_ratios=ep,
                    readiness_cache=rcache,
                    round_cache=rc,
                )
                acts = {}
                work = cand_snap
                with torch.no_grad():
                    for k_pos, fid in enumerate(order):
                        idx = g0.flow_ids.index(fid)
                        opts = g0.actions[idx]
                        flags = env.can_preview_actions(work, fid, opts)
                        if sum(flags) <= 1:
                            choice = flags.index(True)
                        else:
                            mask = torch.tensor(flags, dtype=torch.bool)
                            t1 = perf_counter()
                            loc_g, loc_i = rc.build_local_substep_graph(
                                work,
                                idx,
                                allow_cancel=True,
                                use_lookahead=True,
                                compact_edges=True,
                                endpoint_avail_ratios=ep,
                                readiness_cache=rcache,
                            )
                            t2 = perf_counter()
                            st["t_local"] += t2 - t1
                            dist = mdl.masked_distribution(loc_g, loc_i, mask, _is_local=True)
                            st["t_infer"] += perf_counter() - t2
                            st["decisions"] += 1
                            loc_logits = dist.logits
                            if st_idx < 2 and k_pos < 6:
                                ref_g = build_hetero_graph(
                                    work,
                                    allow_cancel=True,
                                    use_lookahead=True,
                                    compact_edges=True,
                                )
                                ref_i = ref_g.flow_ids.index(fid)
                                ref_logits = mdl.masked_distribution(ref_g, ref_i, mask, _is_local=True).logits
                                err = float((loc_logits - ref_logits).abs().max())
                                st["max_local_vs_full_logit_err"] = max(st["max_local_vs_full_logit_err"], err)
                            choice = int(loc_logits.argmax())
                            if len(samples_for_batch[name]) < 32:
                                samples_for_batch[name].append(
                                    FlowSample(
                                        flow_id=fid,
                                        graph=loc_g,
                                        flow_index=loc_i,
                                        mask=mask,
                                        action_index=choice,
                                        old_log_prob=float(dist.log_prob(torch.tensor(choice))),
                                    )
                                )
                        acts[fid] = opts[choice]
                        nxt = env.preview_action(work, fid, acts[fid])
                        assert nxt is not None
                        rc.advance(work, nxt, fid)
                        work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
                if name == "P02_full":
                    next_acts = acts
            assert next_acts is not None
            cur_snap = env.step(next_acts, order=order).snapshot

        out = {}
        for name, mdl in models.items():
            st = stats[name]
            samps = samples_for_batch[name]
            with torch.no_grad():
                lp_b, _ = _batched_actor_logprobs_and_entropy(mdl, samps, chunk_size=16)
                lp_ref = torch.tensor([s.old_log_prob for s in samps], dtype=torch.float32)
                st["max_batched_vs_single_logprob_err"] = float((lp_b - lp_ref).abs().max())
            n_dec = max(1, int(st["decisions"]))
            out[name] = {
                "steps_measured": steps,
                "decisions": int(st["decisions"]),
                "mean_local_build_ms": (st["t_local"] / n_dec) * 1000.0,
                "mean_local_infer_ms": (st["t_infer"] / n_dec) * 1000.0,
                "max_local_vs_full_logit_err": float(st["max_local_vs_full_logit_err"]),
                "max_batched_vs_single_logprob_err": float(st["max_batched_vs_single_logprob_err"]),
            }
        return out
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def _summarize_rows(rows: list[dict]) -> dict:
    return {
        "n_evals": len(rows),
        "accuracy": mean(r["correct"] for r in rows),
        "mean_regret": mean(r["regret"] for r in rows),
        "max_regret": max(r["regret"] for r in rows),
        "mae": mean(r["mae"] for r in rows),
        "by_cond": {
            c: {
                "accuracy": mean(r["correct"] for r in rows if r["cond"] == c),
                "mean_regret": mean(r["regret"] for r in rows if r["cond"] == c),
                "probs_mean": {
                    k: mean(r["probs"][k] for r in rows if r["cond"] == c)
                    for k in rows[0]["probs"]
                },
            }
            for c in dict.fromkeys(r["cond"] for r in rows)
        },
        "by_group": {
            g: {
                "accuracy": mean(r["correct"] for r in rows if r["group"] == g),
                "mean_regret": mean(r["regret"] for r in rows if r["group"] == g),
            }
            for g in dict.fromkeys(r["group"] for r in rows)
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/p0_2_structure_validation"))
    p.add_argument("--heavy-steps", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # 1. 实验 1：同均值不同最优备路分辨
    exp1_train = [
        _build_exp1_item((0.5, 6.5, 6.5), delta_a=4.0, cond_name="m4.5_easy", group_name="train"),
        _build_exp1_item((4.5, 4.5, 4.5), delta_a=4.0, cond_name="m4.5_hard", group_name="train"),
        _build_exp1_item((1.0, 8.5, 8.5), delta_a=4.0, cond_name="m6.0_easy", group_name="train"),
        _build_exp1_item((6.0, 6.0, 6.0), delta_a=4.0, cond_name="m6.0_hard", group_name="train"),
        _build_exp1_item((1.5, 10.5, 10.5), delta_a=4.0, cond_name="m7.5_easy", group_name="train"),
        _build_exp1_item((7.5, 7.5, 7.5), delta_a=4.0, cond_name="m7.5_hard", group_name="train"),
        _build_exp1_item((1.0, 14.5, 14.5), delta_a=4.0, cond_name="m10.0_easy", group_name="train"),
        _build_exp1_item((10.0, 10.0, 10.0), delta_a=4.0, cond_name="m10.0_hard", group_name="train"),
        _build_exp1_item((2.5, 16.75, 16.75), delta_a=4.0, cond_name="m12.0_easy", group_name="train"),
        _build_exp1_item((12.0, 12.0, 12.0), delta_a=4.0, cond_name="m12.0_hard", group_name="train"),
        _build_exp1_item((3.5, 3.5, 3.5), delta_a=4.0, cond_name="m3.5_easy", group_name="train"),
        _build_exp1_item((5.0, 5.0, 5.0), delta_a=4.0, cond_name="m5.0_hard", group_name="train"),
    ]
    exp1_test = [
        _build_exp1_item((2.0, 11.75, 11.75), delta_a=4.0, cond_name="m8.5_easy", group_name="equal_mean_8.5"),
        _build_exp1_item((8.5, 8.5, 8.5), delta_a=4.0, cond_name="m8.5_hard", group_name="equal_mean_8.5"),
        _build_exp1_item((1.5, 12.75, 12.75), delta_a=4.0, cond_name="m9.0_easy", group_name="equal_mean_9.0"),
        _build_exp1_item((9.0, 9.0, 9.0), delta_a=4.0, cond_name="m9.0_hard", group_name="equal_mean_9.0"),
        _build_exp1_item((1.0, 15.25, 15.25), delta_a=4.0, cond_name="m10.5_easy", group_name="equal_mean_10.5"),
        _build_exp1_item((10.5, 10.5, 10.5), delta_a=4.0, cond_name="m10.5_hard", group_name="equal_mean_10.5"),
    ]

    # 2. 实验 2：仅在 2–3 跳拟合，在 6/10/14 跳测试单点瓶颈泛化
    exp2_train = [
        _build_exp2_item(L, d_b, delta_a=3.0)
        for L in (2, 3)
        for d_b in (0.5, 1.5, 5.0, 9.0)
    ]
    exp2_test = [
        _build_exp2_item(L, d_b, delta_a=3.0)
        for L in (6, 10, 14)
        for d_b in (1.0, 8.0)
    ]

    # 3A. 实验 3A：纯 KEEP vs CANCEL
    exp3a_train = [_build_exp3a_cancel_item(d) for d in (0.2, 0.6, 1.2, 3.0, 6.0, 10.0, None)]
    exp3a_test = [_build_exp3a_cancel_item(d) for d in (0.3, 0.8, 4.0, 9.0, None)]

    # 3B. 实验 3B：KEEP 暂缓 vs 单可行 ROUTE 争用权衡
    exp3b_train = [_build_exp3b_keep_vs_route_item(d) for d in (0.2, 0.8, 2.0, 5.0, 8.0, 12.0, None)]
    exp3b_test = [_build_exp3b_keep_vs_route_item(d) for d in (0.3, 1.0, 4.0, 9.0, None)]

    exps = {
        "exp1_alt_pool": (exp1_train, exp1_test, 100),
        "exp2_bottleneck_long_path": (exp2_train, exp2_test, 100),
        "exp3a_pure_keep_cancel": (exp3a_train, exp3a_test, 100),
        "exp3b_keep_vs_single_route": (exp3b_train, exp3b_test, 100),
    }

    all_rows: list[dict] = []
    summary: dict = {}
    for exp_name, (tr, te, ep) in make_progress(exps.items(), desc="P0-2消融实验组", unit="exp"):
        summary[exp_name] = {}
        for v_name, alt_f, bot_f, uni_f in VARIANTS:
            rows = _fit_and_eval_variant(
                tr,
                te,
                variant_name=v_name,
                enable_alt_pool=alt_f,
                enable_bottleneck_pool=bot_f,
                enable_unified_head=uni_f,
                epochs=ep,
            )
            for r in rows:
                r["exp"] = exp_name
            all_rows.extend(rows)
            summary[exp_name][v_name] = _summarize_rows(rows)

    summary["exp4_heavy"] = _run_exp4_heavy_benchmark(steps=args.heavy_steps)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.output / "details.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["exp", "variant", "seed", "group", "cond", "choice", "optimal", "correct", "regret", "mae", "probs"])
        for r in all_rows:
            w.writerow(
                [
                    r["exp"],
                    r["variant"],
                    r["seed"],
                    r["group"],
                    r["cond"],
                    r["choice"],
                    r["optimal"],
                    r["correct"],
                    f"{r['regret']:.4f}",
                    f"{r['mae']:.4f}",
                    json.dumps(r["probs"]),
                ]
            )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
