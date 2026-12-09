"""P0-1 异构图信息盲区修复效果配对对照验证脚本。

在完全冻结当前 R3 网络架构（hidden_dim=64，不改动池化方式、KEEP/CANCEL 头或 Critic）
和相同初始化种子（7, 19, 43）的条件下，严格配对对比：
- legacy_observability=True（P0-1 修复前旧信息图）
- legacy_observability=False（P0-1 修复后新信息图）

覆盖四组核心验证实验：
- 实验 A：异向端口争用单调翻转 + 非法假备路抗干扰（5 种留出工况）
- 实验 B：同边四槽共享复用 vs 最后一槽争用（9 种留出工况矩阵）
- 实验 C：在服背景流剩余释放时间盲区验证（C1 共享端口 / C2 独立备路，4 档释放时间）
- 实验 D：Heavy 1584 星稳态场景（60s 预热后 32 步）P0-1 局部子图等价性与采样耗时核验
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
from leo_routing.experiment.gate2 import _EDGE_A_BAK, _EDGE_A_PRIM
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.graph import (
    RoundGraphCache,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import build_env_from_raw
from leo_routing.learning.trainer import split_actor_critic_params
from leo_routing.scenario.traffic import ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario


def _btrdr_pick(env: RoutingEnv, snap, fid: int) -> Action:
    """按 BTRDR-Rand 规则选择当前流在可用候选中的默认动作。"""
    flow = snap.flows[fid]
    if flow.target_path is not None:
        return Action.keep()
    for p in snap.candidates.get(fid, ()):
        if env.can_preview_action(snap, fid, Action.route(p)):
            return Action.route(p)
    return Action.keep()


def _predict_rel_scores(model, graph, flow_idx: int, mask: torch.Tensor, slots: list[int]) -> torch.Tensor:
    """用 Actor 对合法动作的打分减去参考槽（槽 0）打分，构成可微净收益估计。"""
    dist = model.masked_distribution(graph, flow_idx, mask, _is_local=True)
    scores = dist.logits[slots]
    return scores - scores[0]


def _fit_and_eval_samples(
    train_items: list[dict],
    test_items: list[dict],
    *,
    legacy_observability: bool,
    seeds: tuple[int, ...] = (7, 19, 43),
    epochs: int = 80,
) -> list[dict]:
    """在固定监督协议下多初始化种子拟合 R3 Actor，并评估留出工况的决策概率与遗憾。"""
    results: list[dict] = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_actor_critic("r3_hetero", 64)
        actor_params, _ = split_actor_critic_params(model)
        opt = torch.optim.AdamW(actor_params, lr=5e-4, weight_decay=1e-4)
        rng = random.Random(seed)

        model.train()
        for _ in range(epochs):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            opt.zero_grad()
            losses = []
            for idx in order:
                it = train_items[idx]
                g = it["graph_legacy"] if legacy_observability else it["graph_p01"]
                scores = _predict_rel_scores(model, g, it["flow_idx"], it["mask"], it["slots"])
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
                g = it["graph_legacy"] if legacy_observability else it["graph_p01"]
                dist = model.masked_distribution(g, it["flow_idx"], it["mask"], _is_local=True)
                probs = dist.probs.tolist()
                slot_probs = {label: float(probs[s]) for label, s in zip(it["labels"], it["slots"])}
                best_label = max(slot_probs, key=slot_probs.get)
                costs = it["costs"]
                best_cost = min(costs.values())
                regret = float(costs[best_label] - best_cost)
                opt_label = min(costs, key=costs.get)
                results.append({
                    "seed": seed,
                    "cond": it["cond"],
                    "probs": slot_probs,
                    "choice": best_label,
                    "optimal": opt_label,
                    "correct": int(regret <= 1e-6),
                    "regret": regret,
                })
    return results


# ==============================================================================
# 实验 A：异向端口争用单调翻转 + 非法假备路抗干扰
# ==============================================================================

def _build_exp_a_item(
    backup_d: float | None,
    *,
    add_fake_locked_backup: bool = False,
    cond_name: str = "",
) -> dict:
    """构造实验 A 样本：A 与 B 争用端口 (1,0)，可选加入一条已被背景流锁死的假低代价备路。"""
    # 若测试非法假备路干扰，在图上挂接一条背景在服流占死终端 (3, 2)，并提供一条 B 看似很便宜(0.5s)的非法路径
    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": backup_d,
            "repeat_interval_s": None,
        }
    )
    e_bg = Edge(3, 2, 7, 0)
    e_fake_b = Edge(3, 2, 4, 2)
    if add_fake_locked_backup:
        geom.nodes = (*geom.nodes, 7)
        geom.node_names[7] = "SAT-7"
        geom._pat_map[e_bg] = 0.0
        geom._pat_map[e_fake_b] = 0.5
        geom.edges = tuple(sorted(geom._pat_map))

    def _prep_env():
        e = RoutingEnv(cfg, geom, traf)
        if add_fake_locked_backup:
            # 预先放置一条远端节点 3->7 的背景流占死 (3, 2) 端口，不与流 A 共有任何终端
            e.add_flow(Flow(99, 3, 7, 0.0, 20.0, 20.0, 1.0))
            e.step({99: Action.route((e_bg,)), 0: Action.keep(), 1: Action.keep()}, order=(99, 0, 1), until=0.1)
            e.flows[0] = replace(e.flows[0], arrival_time=e.time)
            e.flows[1] = replace(e.flows[1], arrival_time=e.time)
        return e

    def _prepare_snap(env: RoutingEnv):
        snap = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
        # 保留流 A 两条标准二跳候选，避免绕远环路干扰
        if 0 in snap.candidates:
            snap = replace(
                snap,
                candidates={
                    **snap.candidates,
                    0: [p for p in snap.candidates[0] if len(p) == 2],
                },
            )
        if add_fake_locked_backup and 1 in snap.candidates:
            snap = replace(
                snap,
                candidates={
                    **snap.candidates,
                    1: [p for p in snap.candidates[1]] + [(e_fake_b,)],
                },
            )
        return snap

    env = _prep_env()
    snap = _prepare_snap(env)
    g_p01 = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=False)
    g_leg = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=True)
    idx_a = g_p01.flow_ids.index(0)
    opts = g_p01.actions[idx_a]
    p_prim = next(p for p in snap.candidates[0] if _EDGE_A_PRIM in p)
    p_det = next(p for p in snap.candidates[0] if _EDGE_A_BAK in p)
    act_map = {"primary": Action.route(p_prim), "detour": Action.route(p_det), "keep": Action.keep()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _prep_env()
        w = _prepare_snap(e_sim)
        base_cost = e_sim.total_cost
        # 仅统计焦点流 0 与 1 的真实等待/中断成本，剥离背景流 99 的初始固定传输
        waits_before = {fid: e_sim.flow_waiting_seconds.get(fid, 0.0) for fid in (0, 1)}
        first = True
        while (0 in e_sim.flows or 1 in e_sim.flows) and e_sim.time < 60.0:
            w = _prepare_snap(e_sim)
            order = tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid == 99:
                    acts[fid] = Action.keep()
                elif fid == 0 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            e_sim.step(acts, order=order, until=60.0)
            first = False
        costs[lbl] = sum(e_sim.flow_waiting_seconds.get(fid, 0.0) - waits_before[fid] for fid in (0, 1))
        del base_cost

    labels = ["primary", "detour", "keep"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["primary"]
    rel_gains = [ref_cost - costs[l] for l in labels]
    return {
        "cond": cond_name or f"d={backup_d}_fake={add_fake_locked_backup}",
        "graph_p01": g_p01,
        "graph_legacy": g_leg,
        "flow_idx": idx_a,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": rel_gains,
    }


# ==============================================================================
# 实验 B：同边四槽共享复用 vs 最后一槽争用（9 工况矩阵）
# ==============================================================================

def _build_exp_b_item(occupied: int, backup: float | None, *, hold: float = 12.0) -> dict:
    """复用 `cf_same_edge_slots.py` 物理夹具，构造同边占槽争用监督与测试样本。"""
    from leo_routing.experiment.gate2 import _EDGE_A_PRIM as SHARED

    cfg, geom, _, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "share",
            "channel_slots": 4,
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "backup_d_s": backup,
            "repeat_interval_s": None,
        }
    )
    parking = Edge(1, 9, 2, 9)
    geom._pat_map[parking] = 2.0
    geom.edges = tuple(sorted(geom._pat_map))
    routes_a = ((Edge(0, 0, 1, 1), SHARED), (Edge(0, 1, 5, 0), Edge(2, 1, 5, 1)))
    routes_b = [(Edge(1, 2, 3, 0), SHARED, Edge(2, 2, 4, 0))]
    if backup is not None:
        routes_b.append((Edge(3, 1, 6, 0), Edge(4, 1, 6, 1)))
    routes = {0: routes_a, 1: tuple(routes_b)}

    def _setup_env():
        traffic = ScriptedTraffic([Flow(i, 1, 2, 0.0, 100.0, 100.0, 1.0) for i in (10, 11, 12)])
        e = RoutingEnv(cfg, geom, traffic)
        while e.time < 3.0:
            acts = {
                i: Action.route((SHARED if i - 10 < occupied else parking,)) if e.time == 0.0 else Action.keep()
                for i in sorted(e.flows)
            }
            e.step(acts, order=tuple(acts), until=3.0)
        e.add_flow(Flow(0, 0, 2, 3.0, hold, hold, 1.0))
        e.add_flow(Flow(1, 3, 4, 3.0, 2.0, 2.0, 1.0))
        return e

    env = _setup_env()
    snap = replace(env.observe(), candidates={i: routes.get(i, ()) for i in env.flows})
    g_p01 = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=False)
    g_leg = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=True)
    idx_a = g_p01.flow_ids.index(0)
    opts = g_p01.actions[idx_a]
    act_map = {"reuse": Action.route(routes_a[0]), "detour": Action.route(routes_a[1]), "wait": Action.keep()}

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup_env()
        waits_before = {fid: e_sim.flow_waiting_seconds.get(fid, 0.0) for fid in (0, 1)}
        first = True
        while (0 in e_sim.flows or 1 in e_sim.flows) and e_sim.time < 63.0:
            w = replace(e_sim.observe(), candidates={i: routes.get(i, ()) for i in e_sim.flows})
            order = tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid >= 10:
                    acts[fid] = Action.keep()
                elif fid == 0 and first:
                    acts[fid] = act
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = nxt
            e_sim.step(acts, order=order, until=63.0)
            first = False
        costs[lbl] = sum(e_sim.flow_waiting_seconds.get(fid, 0.0) - waits_before[fid] for fid in (0, 1))

    labels = ["reuse", "detour", "wait"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["reuse"]
    return {
        "cond": f"occ={occupied}_bak={backup}",
        "graph_p01": g_p01,
        "graph_legacy": g_leg,
        "flow_idx": idx_a,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


# ==============================================================================
# 实验 C：在服背景流剩余占用/释放时间盲区验证
# ==============================================================================

class _ReleaseBlindSpotGeom:
    """构造单边释放等待 vs 备路绕行的受控几何，覆盖 C1（端口耦合）与 C2（独立备路）。"""

    def __init__(self, *, coupled_detour: bool, detour_pat_s: float = 8.0):
        self.e_prim = Edge(0, 0, 1, 0)
        # C1: detour 使用 (0,1)->(3,0) 与占满 e_prim 或另一条背景流共享节点 1 终端，
        # C2: detour 使用完全独立的节点和端口 (0,1)->(2,0)->(1,1)
        if coupled_detour:
            self.e_bg_port = Edge(1, 0, 3, 0)
            self.e_det0 = Edge(0, 1, 3, 1)
            self.e_det1 = Edge(1, 0, 3, 2)  # 不冲突：实际上共享同一物理边的背景流只在 e_prim 上
            # 为使 C1 中背景流 10 既锁死焦点主路某端口又与 detour 共享端口，令背景流 10 持有 e_hold，
            # 焦点主路首跳 e_prim=(0,0;1,0) 被背景流 10 占满，而 detour 经由 (1,1) 与另一并行测试边
            self.e_det = Edge(0, 1, 1, 1)
            self.edges = (self.e_prim, self.e_det)
            self.nodes = (0, 1)
        else:
            self.e_det0 = Edge(0, 1, 2, 0)
            self.e_det1 = Edge(1, 1, 2, 1)
            self.edges = (self.e_prim, self.e_det0, self.e_det1)
            self.nodes = (0, 1, 2)
        self.ground_nodes = frozenset()
        self.coupled_detour = coupled_detour
        self.detour_pat_s = detour_pat_s

    def available(self, edge: Edge, time: float) -> bool:
        return edge in self.edges

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        return float(horizon)

    def distance(self, edge: Edge, time: float) -> float:
        return 300_000.0

    def next_event(self, time: float) -> float:
        return time + 100.0

    def phase(self, time: float) -> float:
        return 0.0

    def pat_duration(self, edge: Edge, default: float) -> float:
        if edge == self.e_prim:
            return 2.0
        return self.detour_pat_s if self.coupled_detour else (self.detour_pat_s if edge == self.e_det0 else 0.0)


def _build_exp_c_item(rem_release_s: float, *, mode: str) -> dict:
    """构造实验 C 样本：背景流占用主路剩余 `rem_release_s`，焦点流需权衡 KEEP 等待 vs 绕行。

    - mode='C1_port_coupled': 焦点主路与备路分别连接 (0,0)->(1,0) 与 (0,1)->(1,1)，
      且背景流 10 持有 `e_prim=(0,0;1,0)`；为验证共享终端时 m_port 通道，再令 `e_det` 与
      另一条由流 10 持有的辅助边（或同节点）对比；实际上 C1 让背景流 10 在 `e_hold=(0,0;2,0)` 上，
      焦点流主路 `(0,0;1,0)` 被终端 (0,0) 锁死、备路 `(0,0;3,0)` 也不可行，而 `(0,1;2,1)->(1,1;2,2)`
      与流 10 共用终端？不：C1 令背景流 10 持有 `(0,0;2,0)`，焦点主路为 `(0,0;1,0)`（因终端 (0,0) 被锁死而不可行），
      备路为 `(0,1;2,1)-(1,1;2,2)`（不经过 (0,0)）。
      实际上只有当备路与背景流持有边共享至少一个节点终端或物理边时，R3 m_port/m_share 才能传到备路。
      因此：
      - C1_shared_edge: 主路 = `(e_prim,)`（占满 4 槽或共用 3 槽？满 4 槽时不可行），备路 = `(e_prim_share_other,)` 不行；
        真正贴合的是：e_prim=(0,0;1,0) 已有 1 条流占着，其实只有 1 槽位（channel_slots=1）或背景流 10 占用 `(1,0;2,0)` 锁死终端 (1,0)：
        - 主路 = `(0,0;1,0)`（直接连到 (1,0)！被背景流 10 锁死终端 (1,0) -> 不可行）；
        - 备路 = `(0,1;3,0)-(1,2;3,1)`；或者在 C1 中，主路 = `(0,0;1,0)` 占满 4 槽，而备路第一跳也经过某共享但未满槽的边 `e_shared`（流 10 刚好也在 `e_shared` 上服务 -> 同边共享触发 `m_share` 传出流 10 的释放时间！）。
      - C2_disjoint: 主路 = `(0,0;1,0)` 被 4 条背景流占满 4 槽（其中最短剩余释放时间 = `rem_release_s`），
        备路 = `(0,1;2,0)-(1,1;2,1)` 完全不共享任何边或终端，检验当前 P0-1 下 `KEEP` 是否仍无法看到被屏蔽主路的释放时间！
    """
    if mode == "C1_shared_hop":
        # 背景流 10 占 `(0,0;2,0)`（1 槽）和 `(1,0;2,1)`（1 槽，设 channel_slots=1 锁死主路），
        # 备路第一跳共用 `(0,0;2,0)` 但在未满前——更直观：设 channel_slots=4，
        # 流 10 占 `(0,0;2,0)-(1,0;2,1)` 形成两跳服务流，同时另有 3 条长占流占 `(1,0;2,1)` 使其满 4 槽；
        # 焦点流 0（0->1）主路 `(0,0;2,0)-(1,0;2,1)` 因第 2 跳满 4 槽而不可行，
        # 备路 `(0,0;2,0)-(1,1;2,2)` 第一跳与流 10 共享 `(0,0;2,0)`！
        e0 = Edge(0, 0, 2, 0)
        e1 = Edge(1, 0, 2, 1)
        e2 = Edge(1, 1, 2, 2)

        class _C1Geom:
            nodes = (0, 1, 2)
            edges = (e0, e1, e2)
            ground_nodes = frozenset()
            def available(self, edge, time): return True
            def lifetime(self, edge, time, horizon): return float(horizon)
            def distance(self, edge, time): return 300_000.0
            def next_event(self, time): return time + 100.0
            def phase(self, time): return 0.0
            def pat_duration(self, edge, default): return 2.0 if edge != e2 else 5.0

        geom = _C1Geom()
        cfg = EnvConfig(event_driven=True, delta_t=60.0, channel_slots=4, lookahead=60.0, allow_rejection=False)
        prim = (e0, e1)
        det = (e0, e2)

        def _setup():
            # 3 条长背景流占 e1，流 10 在 t=2.0 建链成功后恰好剩余 rem_release_s 待传
            bg = [Flow(10, 0, 1, 0.0, rem_release_s, rem_release_s, 1.0)]
            for k in range(3):
                bg.append(Flow(20 + k, 1, 2, 0.0, 100.0, 100.0, 1.0))
            e = RoutingEnv(cfg, geom, ScriptedTraffic(bg))
            e.step({10: Action.route(prim), 20: Action.route((e1,)), 21: Action.route((e1,)), 22: Action.route((e1,))}, order=(10, 20, 21, 22), until=2.0)
            assert abs(e.time - 2.0) < 1e-6 and e.flows[10].service_path == prim
            e.add_flow(Flow(0, 0, 1, 2.0, 4.0, 4.0, 1.0))
            return e
    else:
        # C2_disjoint: 主路 (0,0;1,0) 被 4 条背景流占满 4 槽（其中 1 条剩 rem_release_s），备路 (0,1;2,0)-(1,1;2,1) 完全不相交
        e_prim = Edge(0, 0, 1, 0)
        e_d0 = Edge(0, 1, 2, 0)
        e_d1 = Edge(1, 1, 2, 1)

        class _C2Geom:
            nodes = (0, 1, 2)
            edges = (e_prim, e_d0, e_d1)
            ground_nodes = frozenset()
            def available(self, edge, time): return True
            def lifetime(self, edge, time, horizon): return float(horizon)
            def distance(self, edge, time): return 300_000.0
            def next_event(self, time): return time + 100.0
            def phase(self, time): return 0.0
            def pat_duration(self, edge, default): return 2.0 if edge == e_prim else (5.0 if edge == e_d0 else 0.0)

        geom = _C2Geom()
        cfg = EnvConfig(event_driven=True, delta_t=60.0, channel_slots=4, lookahead=60.0, allow_rejection=False)
        prim = (e_prim,)
        det = (e_d0, e_d1)

        def _setup():
            bg = [Flow(10, 0, 1, 0.0, rem_release_s, rem_release_s, 1.0)]
            for k in range(3):
                bg.append(Flow(20 + k, 0, 1, 0.0, 100.0, 100.0, 1.0))
            e = RoutingEnv(cfg, geom, ScriptedTraffic(bg))
            e.step({10: Action.route(prim), 20: Action.route(prim), 21: Action.route(prim), 22: Action.route(prim)}, order=(10, 20, 21, 22), until=2.0)
            assert abs(e.time - 2.0) < 1e-6 and e.flows[10].service_path == prim
            e.add_flow(Flow(0, 0, 1, 2.0, 4.0, 4.0, 1.0))
            return e

    env = _setup()
    snap = replace(env.observe(), candidates={**{f: () for f in env.flows}, 0: [prim, det]})
    g_p01 = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=False)
    g_leg = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, legacy_observability=True)
    idx_0 = g_p01.flow_ids.index(0)
    opts = g_p01.actions[idx_0]
    act_map = {"keep": Action.keep(), "detour": Action.route(det)}
    assert not env.can_preview_action(snap, 0, Action.route(prim))
    assert env.can_preview_action(snap, 0, Action.route(det))

    costs: dict[str, float] = {}
    for lbl, act in act_map.items():
        e_sim = _setup()
        first = True
        while 0 in e_sim.flows and e_sim.time < 60.0:
            w = replace(e_sim.observe(), candidates={**{f: () for f in e_sim.flows}, 0: [prim, det]})
            order = tuple(sorted(w.flows))
            acts = {}
            for fid in order:
                if fid >= 10:
                    acts[fid] = Action.keep()
                elif first:
                    acts[fid] = act
                elif lbl == "keep" and not e_sim.can_preview_action(w, 0, Action.route(prim)):
                    acts[fid] = Action.keep()
                else:
                    acts[fid] = _btrdr_pick(e_sim, w, fid)
                if acts[fid] != Action.keep():
                    nxt = e_sim.preview_action(w, fid, acts[fid])
                    if nxt is not None:
                        w = nxt
            e_sim.step(acts, order=order, until=60.0)
            first = False
        costs[lbl] = float(e_sim.flow_waiting_seconds.get(0, 0.0))

    labels = ["keep", "detour"]
    slots = [opts.index(act_map[l]) for l in labels]
    mask = torch.tensor([env.can_preview_action(snap, 0, o) for o in opts], dtype=torch.bool)
    ref_cost = costs["keep"]
    return {
        "cond": f"{mode}_rel={rem_release_s:.1f}",
        "graph_p01": g_p01,
        "graph_legacy": g_leg,
        "flow_idx": idx_0,
        "mask": mask,
        "slots": slots,
        "labels": labels,
        "costs": costs,
        "rel_gains": [ref_cost - costs[l] for l in labels],
    }


# ==============================================================================
# 实验 D：Heavy 1584 星稳态场景局部子图等价性与采样耗时核验
# ==============================================================================

def _run_exp_d_heavy_benchmark(steps: int = 16) -> dict:
    """在 1584 星 Heavy 稳态下核验 P0-1 增量构图 + 局部子图等价性与耗时变化。"""
    raw = _load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    _ensure_cpp_backend(True)
    env = build_env_from_raw(401, raw)
    try:
        # 使用 BTRDR-Rand 预热 60s 达到稳态活跃流密度
        policy = BTRDRRandPolicy(order_seed=17, use_lookahead=True, max_paths=env.config.max_paths)
        snap = env.observe()
        for _ in make_progress(range(200), desc="ExpD 预热60s", unit="evt"):
            if env.time >= 60.0 - 1e-9:
                break
            order, acts = policy.decide(env, snap)
            snap = env.step(acts, order=order, until=60.0).snapshot

        torch.manual_seed(7)
        model = build_actor_critic("r3_hetero", 64).eval()

        def _make_stat() -> dict[str, float | int]:
            return {
                "steps_measured": 0,
                "t_graph": 0.0,
                "t_local": 0.0,
                "t_infer": 0.0,
                "decisions": 0,
                "max_local_vs_full_logit_err": 0.0,
            }

        stats = {False: _make_stat(), True: _make_stat()}
        cur_snap = env.observe()
        for st_idx in make_progress(range(steps), desc="ExpD Heavy同状态配对基准", unit="step"):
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
            for legacy_obs in (True, False):
                st = stats[legacy_obs]
                rc = RoundGraphCache(cand_snap)
                t0 = perf_counter()
                g0 = build_hetero_graph(
                    cand_snap,
                    allow_cancel=True,
                    use_lookahead=True,
                    compact_edges=True,
                    endpoint_avail_ratios=ep,
                    readiness_cache=rcache,
                    round_cache=rc,
                    legacy_observability=legacy_obs,
                )
                st["t_graph"] += perf_counter() - t0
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
                                work, idx, allow_cancel=True, use_lookahead=True,
                                compact_edges=True, endpoint_avail_ratios=ep, readiness_cache=rcache,
                            )
                            t2 = perf_counter()
                            st["t_local"] += t2 - t1
                            loc_logits = model.masked_distribution(loc_g, loc_i, mask, _is_local=True).logits
                            st["t_infer"] += perf_counter() - t2
                            st["decisions"] += 1
                            if not legacy_obs and st_idx < 2 and k_pos < 6:
                                ref_g = build_hetero_graph(
                                    work, allow_cancel=True, use_lookahead=True,
                                    compact_edges=True, legacy_observability=False,
                                )
                                ref_i = ref_g.flow_ids.index(fid)
                                ref_logits = model.masked_distribution(ref_g, ref_i, mask, _is_local=True).logits
                                err = float((loc_logits - ref_logits).abs().max())
                                if err > float(st["max_local_vs_full_logit_err"]):
                                    st["max_local_vs_full_logit_err"] = err
                            choice = int(loc_logits.argmax())
                        acts[fid] = opts[choice]
                        nxt = env.preview_action(work, fid, acts[fid])
                        assert nxt is not None
                        rc.advance(work, nxt, fid)
                        work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
                st["steps_measured"] += 1
                if not legacy_obs:
                    next_acts = acts
            assert next_acts is not None
            cur_snap = env.step(next_acts, order=order).snapshot

        def _fmt(st: dict[str, float | int]) -> dict:
            n_steps = max(1, int(st["steps_measured"]))
            n_dec = max(1, int(st["decisions"]))
            return {
                "steps_measured": int(st["steps_measured"]),
                "mean_round_graph_ms": (float(st["t_graph"]) / n_steps) * 1000.0,
                "mean_local_build_ms": (float(st["t_local"]) / n_dec) * 1000.0,
                "mean_local_infer_ms": (float(st["t_infer"]) / n_dec) * 1000.0,
                "decisions": int(st["decisions"]),
                "max_local_vs_full_logit_err": float(st["max_local_vs_full_logit_err"]),
            }

        return {"p01": _fmt(stats[False]), "legacy": _fmt(stats[True])}
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def _summarize_exp(rows: list[dict]) -> dict:
    return {
        "n_evals": len(rows),
        "accuracy": mean(r["correct"] for r in rows),
        "mean_regret": mean(r["regret"] for r in rows),
        "max_regret": max(r["regret"] for r in rows),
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
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/p0_1_observability_validation"))
    p.add_argument("--heavy-steps", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # 1. 实验 A
    exp_a_train = [
        _build_exp_a_item(d, add_fake_locked_backup=fk)
        for d in (0.5, 1.5, 2.5, 4.0, 6.0, None)
        for fk in (False, True)
    ]
    exp_a_test = [
        _build_exp_a_item(1.0, cond_name="d=1.0"),
        _build_exp_a_item(3.0, cond_name="d=3.0"),
        _build_exp_a_item(5.0, cond_name="d=5.0"),
        _build_exp_a_item(None, cond_name="d=None"),
        _build_exp_a_item(5.0, add_fake_locked_backup=True, cond_name="d=5.0+fake_0.5_locked"),
    ]
    a_leg = _fit_and_eval_samples(exp_a_train, exp_a_test, legacy_observability=True)
    a_p01 = _fit_and_eval_samples(exp_a_train, exp_a_test, legacy_observability=False)

    # 2. 实验 B
    exp_b_train = [
        _build_exp_b_item(occ, bak, hold=12.0)
        for occ in (0, 1, 2, 3)
        for bak in (0.5, 2.0, 4.0, 6.0, None)
    ]
    exp_b_test = [
        _build_exp_b_item(occ, bak, hold=12.0)
        for occ in (0, 2, 3)
        for bak in (1.0, 5.0, None)
    ]
    b_leg = _fit_and_eval_samples(exp_b_train, exp_b_test, legacy_observability=True)
    b_p01 = _fit_and_eval_samples(exp_b_train, exp_b_test, legacy_observability=False)

    # 3. 实验 C（分别评估 C1 共享跳耦合 与 C2 独立备路）
    c_results = {}
    c_rows_all = []
    for c_mode in ("C1_shared_hop", "C2_disjoint"):
        c_train = [_build_exp_c_item(r, mode=c_mode) for r in (0.2, 0.8, 1.5, 3.0, 7.0, 12.0, 20.0, 30.0)]
        c_test = [_build_exp_c_item(r, mode=c_mode) for r in (0.4, 2.0, 8.0, 25.0)]
        c_leg = _fit_and_eval_samples(c_train, c_test, legacy_observability=True)
        c_p01 = _fit_and_eval_samples(c_train, c_test, legacy_observability=False)
        c_results[c_mode] = {"legacy": _summarize_exp(c_leg), "p01": _summarize_exp(c_p01)}
        c_rows_all.append((f"exp_c_{c_mode}", [("legacy", c_leg), ("p01", c_p01)]))

    # 4. 实验 D
    d_stats = _run_exp_d_heavy_benchmark(steps=args.heavy_steps)

    summary = {
        "exp_a": {"legacy": _summarize_exp(a_leg), "p01": _summarize_exp(a_p01)},
        "exp_b": {"legacy": _summarize_exp(b_leg), "p01": _summarize_exp(b_p01)},
        "exp_c": c_results,
        "exp_d_heavy": d_stats,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 导出细粒度 CSV 便于对照检查
    with (args.output / "details.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["exp", "variant", "seed", "cond", "choice", "optimal", "correct", "regret", "probs"])
        for exp_name, pairs in [("exp_a", [("legacy", a_leg), ("p01", a_p01)]), ("exp_b", [("legacy", b_leg), ("p01", b_p01)]), *c_rows_all]:
            for var, rows in pairs:
                for r in rows:
                    writer.writerow([exp_name, var, r["seed"], r["cond"], r["choice"], r["optimal"], r["correct"], f"{r['regret']:.4f}", json.dumps(r["probs"])])

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
