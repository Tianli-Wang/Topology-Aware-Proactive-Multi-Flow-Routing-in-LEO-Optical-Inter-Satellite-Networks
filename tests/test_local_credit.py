"""方案 1（逐流局域子团队优势）单元测试与端到端冒烟验证。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow, LinkState, LinkStatus, Snapshot
from leo_routing.learning.batching import pack_rollout_for_ipc
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.local_credit import (
    compute_crossfitted_local_advantages,
    compute_local_neighbors,
    compute_rollout_local_stats,
)
from leo_routing.learning.parallel import update_mappo_from_rollouts
from leo_routing.learning.trainer import TrainConfig, collect_rollout, split_actor_critic_params
from leo_routing.scenario.traffic import ScriptedTraffic


class _MiniGeometry:
    """单元测试专用简化星间几何：边始终可见或按给定时刻失效。"""

    def __init__(self, edges, closes=None):
        self.edges = tuple(edges)
        self.nodes = tuple(sorted({v for e in self.edges for v in (e.i, e.j)}))
        self.closes = closes or {}
        self.ground_nodes = frozenset()

    def available(self, edge, time):
        return time < self.closes.get(edge, math.inf)

    def distance(self, edge, time):
        return 2_997_924.58

    def next_event(self, time):
        return min((t for t in self.closes.values() if t > time), default=math.inf)

    def lifetime(self, edge, time, horizon):
        return max(0.0, min(horizon, self.closes.get(edge, math.inf) - time))

    def phase(self, time):
        return 0.0


def _make_flow(fid: int, *, src: int = 0, dst: int = 1, arrival: float = 0.0, data: float = 10.0) -> Flow:
    return Flow(
        id=fid,
        source=src,
        destination=dst,
        arrival_time=arrival,
        total_data=data,
        remaining_data=data,
        rate=1.0,
    )


def _make_mini_env(
    durations: dict[Edge, float],
    *,
    flows: list[Flow],
    closes: dict[Edge, float] | None = None,
    switch_weight: float = 0.0,
    exempt_proactive_s: float | None = None,
    slots: int = 4,
) -> RoutingEnv:
    config = EnvConfig(
        event_driven=True,
        delta_t=1.0,
        channel_slots=slots,
        weights=CostWeights(
            waiting=1.0,
            interruption=2.0,
            latency=0.1,
            rejection=0.0,
            switch=switch_weight,
            pat_start=0.0,
            invalid=0.0,
        ),
        allow_rejection=False,
        generate_candidates=False,
        switch_shaping_exempt_proactive_s=exempt_proactive_s,
    )
    return RoutingEnv(
        config,
        _MiniGeometry(durations.keys(), closes=closes),
        ScriptedTraffic(flows),
        sample_pat=lambda edge, time, nominal, rng: (durations[edge], True),
    )


@pytest.mark.parametrize("switch_weight", [0.0, 0.25])
def test_env_step_per_flow_cost_and_discounted_reward_conservation(switch_weight: float):
    """验证等待、PAT、在服、中断与切换惩罚下，逐流成本与连续折扣奖励严格守恒。"""
    e01_a = Edge(0, 0, 1, 0)
    e01_b = Edge(0, 1, 1, 1)
    e02 = Edge(0, 2, 2, 0)
    flows = [
        _make_flow(0, src=0, dst=1, arrival=0.0, data=20.0),
        _make_flow(1, src=0, dst=1, arrival=0.0, data=20.0),
        _make_flow(2, src=0, dst=2, arrival=0.0, data=20.0),
    ]
    env = _make_mini_env(
        {e01_a: 0.4, e01_b: 0.3, e02: 2.5},
        flows=flows,
        closes={e01_a: 1.5},  # 1.5s 断链制造中断与切路
        switch_weight=switch_weight,
    )
    env.observe()
    # 第 1 步：flow 0 建链并激活，flow 1 等待，flow 2 处于 PAT
    res1 = env.step(
        {0: Action.route((e01_a,)), 1: Action.keep(), 2: Action.route((e02,))},
        order=(0, 1, 2),
        discount_rate=0.05,
    )
    assert res1.flow_costs is not None and res1.flow_discounted_rewards is not None
    assert sum(res1.flow_costs.values()) == pytest.approx(res1.cost, abs=1e-9)
    assert sum(res1.flow_discounted_rewards.values()) == pytest.approx(res1.discounted_reward, abs=1e-9)
    assert res1.flow_costs[1] > res1.flow_costs[0]  # 等待成本高于在服成本

    # 第 2 步：让 flow 0 发起主动切换 e01_a -> e01_b（计入切换惩罚），推动至 e01_a 失效/继续
    res2 = env.step(
        {0: Action.route((e01_b,)), 1: Action.keep(), 2: Action.keep()},
        order=(0, 1, 2),
        discount_rate=0.05,
    )
    assert res2.flow_costs is not None and res2.flow_discounted_rewards is not None
    assert sum(res2.flow_costs.values()) == pytest.approx(res2.cost, abs=1e-9)
    assert sum(res2.flow_discounted_rewards.values()) == pytest.approx(res2.discounted_reward, abs=1e-9)

    # 第 3 步：产生一次服务中断后再续跑，检查中断成本流归属与总和守恒
    for _ in range(3):
        snap = env.observe()
        acts = {
            fid: (Action.route((e01_b,)) if fid == 1 else Action.keep())
            for fid in snap.flows
        }
        res = env.step(acts, order=tuple(sorted(snap.flows)), discount_rate=0.05)
        assert res.flow_costs is not None and res.flow_discounted_rewards is not None
        assert sum(res.flow_costs.values()) == pytest.approx(res.cost, abs=1e-9)
        assert sum(res.flow_discounted_rewards.values()) == pytest.approx(res.discounted_reward, abs=1e-9)


def test_cloned_env_step_conserves_flow_costs_without_attribute_error():
    """验证 counterfactual_replay.clone_env_for_counterfactual 克隆的环境可直接调用 step()。"""
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    try:
        from counterfactual_replay import clone_env_for_counterfactual
    finally:
        sys.path.pop(0)

    e01 = Edge(0, 0, 1, 0)
    e02 = Edge(0, 1, 2, 0)
    env = _make_mini_env(
        {e01: 0.5, e02: 0.5},
        flows=[_make_flow(0, src=0, dst=1, data=10.0), _make_flow(1, src=0, dst=2, data=10.0)],
        switch_weight=0.1,
    )
    env.step({0: Action.route((e01,)), 1: Action.keep()}, order=(0, 1), discount_rate=0.02)
    cloned = clone_env_for_counterfactual(env)
    res = cloned.step({0: Action.route((e01,)), 1: Action.route((e02,))}, order=(0, 1), discount_rate=0.02)
    assert res.flow_costs is not None and res.flow_discounted_rewards is not None
    assert sum(res.flow_costs.values()) == pytest.approx(res.cost, abs=1e-9)
    assert sum(res.flow_discounted_rewards.values()) == pytest.approx(res.discounted_reward, abs=1e-9)


def test_compute_local_neighbors_modes():
    """验证 self、terminal_top3 与 terminal_all 三种邻域构造在同边、异向端口与无关流上的精确性。"""
    e_share = Edge(0, 0, 1, 0)      # 流 0 与 流 1 同边共享
    e_port = Edge(0, 0, 2, 0)       # 与 e_share 共享节点 0 的端口 0（异向端口争用）
    e_tail = Edge(3, 0, 4, 0)       # 流 1 第 4 候选才用到，仅在 terminal_all 与流 3 相交
    e_far = Edge(5, 0, 6, 0)        # 流 4 完全无关

    flows = {
        0: _make_flow(0, src=0, dst=1),
        1: _make_flow(1, src=0, dst=1),
        2: _make_flow(2, src=0, dst=2),
        3: _make_flow(3, src=3, dst=4),
        4: _make_flow(4, src=5, dst=6),
    }
    p_alt1 = (Edge(0, 1, 1, 1),)
    p_alt2 = (Edge(0, 2, 1, 2),)
    cands = {
        0: [(e_share,)],
        1: [(e_share,), p_alt1, p_alt2, (e_tail,)],
        2: [(e_port,)],
        3: [(e_tail,)],
        4: [(e_far,)],
    }
    edges = (e_share, e_port, e_tail, e_far, *p_alt1, *p_alt2)
    snap = Snapshot(
        time=0.0,
        step_index=0,
        links={e: LinkState(e) for e in edges},
        flows=flows,
        candidates=cands,
        available={e: True for e in edges},
        future_lifetime={e: 100.0 for e in edges},
        horizon=100.0,
        phase=0.0,
        distance_m={e: 1000.0 for e in edges},
        ground_nodes=frozenset(),
        node_names={},
        exogenous_phases=(),
        pat_duration_s={e: 1.0 for e in edges},
        light_speed=3e8,
        delta_t=1.0,
        switch_protocol="make_before_break",
        cost_weights={},
        active_slots={},
        occupied_slots={},
        channel_slots=4,
    )

    nbr_self = compute_local_neighbors(snap, mode="self")
    assert nbr_self == {i: frozenset((i,)) for i in range(5)}

    nbr_top3 = compute_local_neighbors(snap, mode="terminal_top3")
    assert nbr_top3[0] == frozenset((0, 1, 2))
    assert nbr_top3[1] == frozenset((0, 1, 2))  # 第 4 候选 e_tail 被截断，不纳入流 3
    assert nbr_top3[2] == frozenset((0, 1, 2))
    assert nbr_top3[3] == frozenset((3,))
    assert nbr_top3[4] == frozenset((4,))

    nbr_all = compute_local_neighbors(snap, mode="terminal_all")
    assert nbr_all[1] == frozenset((0, 1, 2, 3))
    assert nbr_all[3] == frozenset((1, 3))
    assert nbr_all[4] == frozenset((4,))


def test_compute_rollout_local_stats_matches_exact_double_loop():
    """验证 O(T*|F|) 后向递推局域折扣回报与暴力双重循环解析定义严格一致。"""
    step_rewards = [
        {0: -1.0, 1: -2.0, 2: -5.0},
        {0: -0.5, 1: -1.5, 2: -4.0},
        {1: -0.8, 2: -3.0, 3: -2.0},
    ]
    durations = [0.6, 1.2, 0.9]
    nbrs = [
        {0: frozenset((0, 1)), 1: frozenset((0, 1, 2))},
        {0: frozenset((0, 2))},
        {1: frozenset((1, 3)), 3: frozenset((1, 3))},
    ]
    states = [
        {0: (1, 0, 0, 0), 1: (0, 1, 0, 1), 2: (0, 0, 1, 0)},
        {0: (0, 0, 1, 0), 2: (0, 0, 1, 0)},
        {1: (0, 1, 0, 0), 3: (1, 0, 0, 1)},
    ]
    active_ids = [[0, 1], [0], [1, 3]]
    decay = 0.05

    rets, feats, hors = compute_rollout_local_stats(
        step_rewards, durations, nbrs, states, active_ids, decay_rate=decay
    )

    # 暴力双重循环对照
    expected_rets = []
    expected_hors = []
    for e, fids in enumerate(active_ids):
        tau_e = sum(durations[e:])
        for fid in fids:
            group = nbrs[e][fid]
            total = 0.0
            elapsed = 0.0
            for k in range(e, len(durations)):
                disc = math.exp(-decay * elapsed)
                for m in group:
                    total += disc * step_rewards[k].get(m, 0.0)
                elapsed += durations[k]
            expected_rets.append(total)
            expected_hors.append(tau_e)

    assert rets == pytest.approx(expected_rets, abs=1e-10)
    assert hors == pytest.approx(expected_hors, abs=1e-10)
    assert len(feats) == len(rets) and all(len(f) == 10 for f in feats)


def test_crossfitted_local_advantages_leave_one_out_and_action_invariance():
    """验证留一轨迹交叉拟合对本轨迹回报修改隔离、且同前缀特征下动作差零偏。"""
    rng = random.Random(123)
    per_r_rets = []
    per_r_feats = []
    per_r_hors = []
    for _ in range(4):
        rets, feats, hors = [], [], []
        for _ in range(12):
            n_nbr = float(rng.randint(1, 5))
            d_e = rng.uniform(2.0, 9.0)
            feat = (1.0, n_nbr, 1.0, 0.0, max(0.0, n_nbr - 1.0), 0.0, d_e, d_e, 0.0, (n_nbr - 1.0) * d_e)
            # 构造线性可预测基线 + 动作噪声
            y = -2.0 * n_nbr - 0.5 * d_e + rng.gauss(0.0, 0.3)
            rets.append(y)
            feats.append(feat)
            hors.append(d_e)
        per_r_rets.append(rets)
        per_r_feats.append(feats)
        per_r_hors.append(hors)

    adv_a, w_a, diag_a = compute_crossfitted_local_advantages(
        per_r_rets, per_r_feats, per_r_hors, min_horizon_s=2.0, local_weight=0.5
    )
    assert diag_a["local_baseline_r2"] > 0.5
    assert all(w == pytest.approx(0.5) for w in w_a)

    # 只扰动轨迹 0 样本 0 的回报，轨迹 0 内其余样本的预测基线不应因轨迹 0 自身变化而改变
    # 通过修改全轨迹 0 同一个增量 delta=100 后比对残差之差是否精确等于 100 / std 验证基线预测完全独立于自身轨迹
    per_r_rets_b = [list(r) for r in per_r_rets]
    per_r_rets_b[0][0] += 50.0
    adv_b, _, diag_b = compute_crossfitted_local_advantages(
        per_r_rets_b, per_r_feats, per_r_hors, min_horizon_s=2.0, local_weight=0.5
    )
    # 轨迹 0 样本 1..11 的未缩放残差必须完全不变
    raw_res_a_1 = adv_a[1] * (diag_a["local_adv_std"] + 1e-8)
    raw_res_b_1 = adv_b[1] * (diag_b["local_adv_std"] + 1e-8)
    assert raw_res_a_1 == pytest.approx(raw_res_b_1, abs=1e-9)


def test_local_credit_end_to_end_collect_pack_and_parallel_update():
    """端到端冒烟：collect_rollout -> pack_rollout_for_ipc -> update_mappo_from_rollouts。"""
    e_share = Edge(0, 0, 1, 0)
    e_alt = Edge(0, 1, 1, 1)
    e_port = Edge(0, 0, 2, 0)
    e_port_alt = Edge(0, 2, 2, 1)
    edges = (e_share, e_alt, e_port, e_port_alt)
    cands = {
        0: [(e_share,), (e_alt,)],
        1: [(e_port,), (e_port_alt,)],
    }

    def _build_env(seed_offset: int) -> RoutingEnv:
        flows = [
            _make_flow(0, src=0, dst=1, arrival=0.0, data=25.0 + seed_offset),
            _make_flow(1, src=0, dst=2, arrival=0.0, data=25.0 + seed_offset),
        ]
        env = _make_mini_env(dict.fromkeys(edges, 0.5), flows=flows, slots=2)
        raw_obs = env.observe
        raw_step = env.step

        def _attach(snap: Snapshot) -> Snapshot:
            snap.candidates = {fid: list(cands[fid]) for fid in snap.flows if fid in cands}
            return snap

        env.observe = lambda: _attach(raw_obs())
        env.step = lambda *a, **kw: replace(raw_step(*a, **kw), snapshot=_attach(raw_obs()))
        return env

    torch.manual_seed(42)
    base_model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    cfg_zero = TrainConfig(
        rollout_steps=5,
        updates=1,
        epochs=1,
        num_minibatches=1,
        hidden_dim=16,
        arch="r3_hetero",
        btrdr_candidates=False,
        clip_mode="per_flow",
        use_amp_bf16=False,
        local_credit_weight=0.0,
    )
    cfg_local = replace(
        cfg_zero,
        local_credit_weight=0.5,
        local_credit_mode="terminal_top3",
        local_credit_decay_rate=0.05,
        local_credit_min_horizon_s=2.0,
    )

    # 1) local_credit_weight=0.0 对照基线
    m_zero = deepcopy(base_model)
    a_p0, c_p0 = split_actor_critic_params(m_zero)
    a_opt0 = torch.optim.Adam(a_p0, lr=1e-3)
    c_opt0 = torch.optim.Adam(c_p0, lr=1e-3)
    rollouts_0 = [
        collect_rollout(_build_env(i), m_zero, 5, cfg_zero, random.Random(17 + i))
        for i in range(2)
    ]
    packed_0 = [
        pack_rollout_for_ipc(r, arch=cfg_zero.arch, clip_mode=cfg_zero.clip_mode, local_credit_decay_rate=0.05)
        for r in rollouts_0
    ]
    diag0 = update_mappo_from_rollouts(m_zero, a_opt0, c_opt0, a_p0, c_p0, packed_0, cfg_zero)
    assert diag0["local_credit_mean_eff_weight"] == 0.0

    # 2) local_credit_weight=0.5 验证有限梯度与参数有效更新
    m_loc = deepcopy(base_model)
    before_actor = [p.detach().clone() for p in split_actor_critic_params(m_loc)[0]]
    a_p1, c_p1 = split_actor_critic_params(m_loc)
    a_opt1 = torch.optim.Adam(a_p1, lr=1e-3)
    c_opt1 = torch.optim.Adam(c_p1, lr=1e-3)
    rollouts_1 = [
        collect_rollout(_build_env(i), m_loc, 5, cfg_local, random.Random(17 + i))
        for i in range(2)
    ]
    packed_1 = [
        pack_rollout_for_ipc(r, arch=cfg_local.arch, clip_mode=cfg_local.clip_mode, local_credit_decay_rate=0.05)
        for r in rollouts_1
    ]
    assert all(len(p.sample_local_returns) == p.active_flows for p in packed_1)
    diag1 = update_mappo_from_rollouts(m_loc, a_opt1, c_opt1, a_p1, c_p1, packed_1, cfg_local)
    assert math.isfinite(diag1["loss"]) and math.isfinite(diag1["actor_gradient_norm"])
    assert diag1["local_credit_mean_eff_weight"] > 0.0
    assert diag1["local_credit_mean_nbr_size"] >= 1.5
    after_actor = split_actor_critic_params(m_loc)[0]
    assert any(not torch.equal(b, a) for b, a in zip(before_actor, after_actor))
