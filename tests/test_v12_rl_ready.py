"""验证对齐论文 v12 的物理层、异构双通路 GNN、连续时间 MAPPO 与 Gate 2 场景。"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import random

import pytest

torch = pytest.importorskip("torch")

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_readiness_features
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow, LinkStatus
from leo_routing.core.pat import FOUPATConfig, FOUPATModel
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.hetero_model import HeteroFlowActorCritic
from leo_routing.learning.rollout import continuous_time_gae
from leo_routing.learning.trainer import TrainConfig, load_policy, train
from leo_routing.scenario.constellation import CircularConstellation, ConstellationConfig
from leo_routing.scenario.ground_access import GroundAccessGeometry, GroundStation
from leo_routing.scenario.scenario import make_small_constellation
from leo_routing.scenario.traffic import ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario
from test_environment import TestGeometry, task


def test_fou_pat_formula_and_causal_conditional_stats():
    """验证式(6)角方差单调性，以及仅靠冻结描述符与已用时长的因果统计。"""
    model = FOUPATModel(FOUPATConfig())
    low_omega = model.fou_sigma(1_000_000.0, 0.0)
    high_omega = model.fou_sigma(1_000_000.0, 0.005)
    far_dist = model.fou_sigma(2_000_000.0, 0.0)
    assert high_omega > low_omega > far_dist

    desc = model.descriptor(1_000_000.0, 0.005)
    prob0, mean0, p90_0 = desc.conditional_stats(0.0, window_s=5.0)
    near_end = desc.max_scans * desc.scan_fail_s - 0.01
    prob_end, mean_end, p90_end = desc.conditional_stats(near_end, window_s=5.0)
    assert 0.0 < prob0 <= 1.0
    assert mean0 > mean_end >= 0.0
    assert p90_0 >= mean0
    assert p90_end <= 0.02
    assert desc.conditional_stats(desc.max_scans * desc.scan_fail_s + 1.0, window_s=5.0) == (0.0, 0.0, 0.0)


def test_routing_env_fou_mode_hides_true_countdown_and_tracks_utilization():
    """FOU 模式下快照不得泄露内部真实倒计时，且准确率计算与手算一致。"""
    edge = Edge(0, 0, 1, 0)
    geom = TestGeometry({edge: 2.0})
    cfg = EnvConfig(
        event_driven=True,
        delta_t=1.0,
        channel_slots=4,
        pat_mode="fou",
        fou_pat={"min_grid_points": 100, "max_grid_points": 100, "dwell_s": 0.02, "max_scans": 2},
        allow_rejection=False,
        generate_candidates=False,
    )
    env = RoutingEnv(cfg, geom, ScriptedTraffic([task(0, data=2.0)]))
    env.step({0: Action.route((edge,))}, until=0.5)
    snap = env.observe()
    if snap.links[edge].status == LinkStatus.PAT:
        desc = snap.pat_descriptors[edge]
        expected_causal = desc.conditional_stats(snap.pat_elapsed_s[edge], snap.horizon)[1]
        assert snap.links[edge].remaining_pat == pytest.approx(expected_causal)

    # 再用确定性 PAT 精确手算利用率：0->2s PAT（active=0, used=1），2->4s 传输（active=1, used=1）
    det_cfg = EnvConfig(
        event_driven=True,
        delta_t=10.0,
        channel_slots=4,
        allow_rejection=False,
        generate_candidates=False,
    )
    det_env = RoutingEnv(det_cfg, TestGeometry({edge: 2.0}), ScriptedTraffic([task(0, data=2.0)]))
    det_env.step({0: Action.route((edge,))}, until=4.0)
    summary = det_env.summary()
    # 0..4s 内共占用 1 条 4 槽边，capacity_slot_seconds = 4 * 4 = 16；active=2, used=4
    assert summary["tx_utilization"] == pytest.approx(2.0 / 16.0)
    assert summary["used_utilization"] == pytest.approx(4.0 / 16.0)


def test_j2_precession_and_angular_rate():
    """验证开启 J2 摄动后位置与速率变化，以及视线角速度计算。"""
    c_no_j2 = CircularConstellation(ConstellationConfig(use_j2=False))
    c_j2 = CircularConstellation(ConstellationConfig(use_j2=True, atmosphere_margin_km=50.0))
    p1 = c_no_j2.position_eci_m(0, 1000.0)
    p2 = c_j2.position_eci_m(0, 1000.0)
    assert math.dist(p1, p2) > 100.0
    v2 = c_j2.velocity_eci_mps(0, 1000.0)
    assert 6500.0 < math.sqrt(sum(v * v for v in v2)) < 8500.0

    station = GroundStation(72, "TestCity", 39.9, 116.4)
    geom = GroundAccessGeometry(ConstellationConfig(use_j2=True), [station])
    omega = geom.angular_rate_rad_s(Edge(0, 0, 13, 0), 10.0)
    assert math.isfinite(omega) and omega > 0.0


def test_hetero_dual_path_invariance_ablation_and_mask_zero_grad():
    """验证 R3 异构图的置换不变性、m^port / m^share 因果敏感性及仅 KEEP 零梯度。"""
    torch.manual_seed(0)
    # 1. 异向竞争场景：修改流 B 备路代价特征，检查对流 A 路径表征的梯度敏感性及消融
    _, geom_c, traf_c, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_c = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False),
        geom_c,
        traf_c,
    )
    snap_c = btrdr_candidate_snapshot(env_c.observe())
    assert len(snap_c.candidates[0]) == 2 and len(snap_c.candidates[1]) == 2
    g_base = build_hetero_graph(snap_c)

    # 扰动流 B 的第 2 条候选路径特征（备路特征）
    g_pert = deepcopy(g_base)
    b_paths = (g_pert.path_owner_flow == 1).nonzero(as_tuple=True)[0]
    g_pert.path_features[b_paths[1], 8] += 2.0

    r3_full = HeteroFlowActorCritic(16, arch="r3_hetero")
    h_base = r3_full.actor_encoder.encode(g_base)[1][g_base.path_owner_flow == 0]
    h_pert = r3_full.actor_encoder.encode(g_pert)[1][g_pert.path_owner_flow == 0]
    assert not torch.allclose(h_base, h_pert)

    # 摘除 m^port 后，异向竞争流 B 备路变化不再影响流 A 首选表征
    r3_no_port = HeteroFlowActorCritic(16, arch="r3_hetero", ablate_port=True)
    h_np_base = r3_no_port.actor_encoder.encode(g_base)[1][g_base.path_owner_flow == 0]
    h_np_pert = r3_no_port.actor_encoder.encode(g_pert)[1][g_pert.path_owner_flow == 0]
    torch.testing.assert_close(h_np_base, h_np_pert)

    # 2. 同边共享场景：检验 m^share 敏感性与 ablate_share=True 归零
    _, geom_s, traf_s, _ = make_two_flow_contention_scenario(
        parameters={"mode": "share", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_s = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False),
        geom_s,
        traf_s,
    )
    snap_s = btrdr_candidate_snapshot(env_s.observe())
    gs_base = build_hetero_graph(snap_s)
    gs_pert = deepcopy(gs_base)
    gs_pert.flow_features[0, 2] += 3.0  # 修改流 A 特征，观测对流 B 共享路径的影响
    h_sb = r3_full.actor_encoder.encode(gs_base)[1][gs_base.path_owner_flow == 1]
    h_sp = r3_full.actor_encoder.encode(gs_pert)[1][gs_pert.path_owner_flow == 1]
    assert not torch.allclose(h_sb, h_sp)

    r3_no_share = HeteroFlowActorCritic(16, arch="r3_hetero", ablate_share=True)
    h_ns_b = r3_no_share.actor_encoder.encode(gs_base)[1][gs_base.path_owner_flow == 1]
    h_ns_p = r3_no_share.actor_encoder.encode(gs_pert)[1][gs_pert.path_owner_flow == 1]
    torch.testing.assert_close(h_ns_b, h_ns_p)

    # 3. 物理掩码严格屏蔽非法动作，且仅剩 KEEP 时对 Actor 打分参数梯度为零
    mask_only_keep = torch.tensor([True, False, False])
    dist = r3_full.masked_distribution(g_base, 0, mask_only_keep)
    assert float(dist.probs[0]) == pytest.approx(1.0)
    assert float(dist.probs[1]) == 0.0
    r3_full.zero_grad()
    dist.log_prob(torch.tensor(0)).backward()
    for param in r3_full.actor_keep_head.parameters():
        assert param.grad is None or float(param.grad.abs().max()) == 0.0

    # 4. 校验 path_readiness_features 在屏蔽前瞻时归零寿命与就绪概率
    p0 = snap_c.candidates[0][0]
    feat_on = path_readiness_features(snap_c, p0, use_lookahead=True)
    feat_off = path_readiness_features(snap_c, p0, use_lookahead=False)
    assert feat_on["min_lifetime_s"] > 0.0 and feat_on["ready_prob"] == 1.0
    assert feat_off["min_lifetime_s"] == 0.0 and feat_off["ready_prob"] == 0.0


def test_continuous_time_gae_step_frequency_invariance():
    """验证 λ=1 时按物理时间折现与插入纯观察心跳步的时间一致性。"""
    beta = 0.2
    # 单步 2 秒，瞬时成本率 -1.0 -> 连续折扣奖励 = -(1 - exp(-0.4)) / 0.2
    r_single = -(1.0 - math.exp(-beta * 2.0)) / beta
    adv1, _ = continuous_time_gae(
        torch.tensor([r_single]),
        torch.tensor([3.0]),
        torch.tensor([2.0]),
        bootstrap_value=5.0,
        discount_rate=beta,
        gae_lambda=1.0,
    )
    # 拆成两个 1 秒步，首步折扣奖励 r_sub1，次步 r_sub1
    r_sub = -(1.0 - math.exp(-beta * 1.0)) / beta
    adv2, _ = continuous_time_gae(
        torch.tensor([r_sub, r_sub]),
        torch.tensor([3.0, 4.0]),
        torch.tensor([1.0, 1.0]),
        bootstrap_value=5.0,
        discount_rate=beta,
        gae_lambda=1.0,
    )
    torch.testing.assert_close(adv1[0], adv2[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch,clip_mode", [
    ("r3_hetero", "per_flow"),
    ("r2_attention", "per_flow"),
    ("r3_hetero", "joint"),
])
def test_v12_two_flow_end_to_end_train_and_evaluate(tmp_path, arch, clip_mode):
    """验证 Gate 2 两流配置下 R3/R2 与 per_flow/joint 训练及评估全闭环。"""
    raw = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    default, geom, traf, resolved = make_two_flow_contention_scenario(7, raw["scenario"])
    env = RoutingEnv(EnvConfig(**{**vars(default), **raw["environment"], "weights": CostWeights(**raw["environment"]["weights"])}), geom, traf)
    env.scenario_config = resolved

    cfg = TrainConfig(
        **{
            **raw["training"],
            "arch": arch,
            "clip_mode": clip_mode,
            "rollout_steps": 6,
            "updates": 2,
            "epochs": 2,
            "hidden_dim": 16,
        }
    )
    run_dir = tmp_path / f"{arch}_{clip_mode}"
    summary = train(env, cfg, run_dir)
    diag = summary["last_update"]
    for key in ("loss", "clip_fraction", "approx_kl", "explained_variance",
                "only_keep_ratio", "masked_candidate_ratio", "mean_round_decode_ms"):
        assert math.isfinite(diag[key])
    assert summary["environment"]["invalid"] == 0

    policy = load_policy(run_dir / "checkpoint.pt", order_seed=23)
    eval_env = RoutingEnv(env.config, geom, traf)
    eval_env.reset(7)
    for _ in range(6):
        res = policy.step(eval_env, eval_env.observe())
        assert res.events["invalid"] == 0


def test_v12_small_constellation_fou_j2_smoke_train(tmp_path):
    """验证 72 星 + FOU-PAT + J2 + R3 异构双通路配置可直接训练并保存恢复。"""
    raw = json.loads(Path("configs/v12_rl_small.json").read_text(encoding="utf-8"))
    default, geom, traf, resolved = make_small_constellation(7, raw["scenario"])
    env_kwargs = {**vars(default), **raw["environment"], "weights": CostWeights(**raw["environment"]["weights"])}
    env = RoutingEnv(EnvConfig(**env_kwargs), geom, traf)
    env.scenario_config = resolved

    cfg = TrainConfig(**{**raw["training"], "rollout_steps": 4, "updates": 1, "epochs": 1, "hidden_dim": 16})
    summary = train(env, cfg, tmp_path / "rl_small")
    assert summary["environment"]["invalid"] == 0
    assert math.isfinite(summary["last_update"]["loss"])
    policy = load_policy(tmp_path / "rl_small" / "checkpoint.pt")
    assert policy.arch == "r3_hetero"


class _PatMapGeometry(TestGeometry):
    """支持按物理边分别指定建链耗时与固定距离的最小几何辅助类。"""

    def __init__(self, pat_map: dict[Edge, float], *, distance_m: float = 300_000.0):
        super().__init__(tuple(sorted(pat_map)))
        self._pat_map = dict(pat_map)
        self._distance_m = float(distance_m)

    def pat_duration(self, edge: Edge, default: float) -> float:
        return self._pat_map[edge]

    def distance(self, edge: Edge, time: float) -> float:
        return self._distance_m

    def next_event(self, time: float) -> float:
        return time + 10.0


def test_hetero_port_message_cross_column_and_node_relabeling_invariance():
    """验证 R3 异向端口争用消息对跨列端点及任意卫星编号重排严格保持置换不变。"""
    torch.manual_seed(3)
    # 1. 构造典型跨列争用：Edge(0,0,1,0) 将 (1,0) 置于第 1 列，Edge(1,0,2,0) 将 (1,0) 置于第 0 列。
    pat_map = {
        Edge(0, 0, 1, 0): 2.0,  # 流 0 首选第 1 跳（终端 (1,0) 在第 1 列）
        Edge(1, 2, 3, 0): 0.0,  # 流 0 首选第 2 跳
        Edge(0, 1, 5, 0): 0.0,  # 流 0 备路第 1 跳
        Edge(3, 1, 5, 1): 4.0,  # 流 0 备路第 2 跳
        Edge(1, 1, 4, 0): 0.0,  # 流 1 首选第 1 跳
        Edge(1, 0, 2, 0): 2.0,  # 流 1 首选第 2 跳（终端 (1,0) 在第 0 列）
        Edge(4, 1, 6, 0): 0.0,  # 流 1 备路第 1 跳
        Edge(2, 1, 6, 1): 7.0,  # 流 1 备路第 2 跳
    }
    geom = _PatMapGeometry(pat_map)
    traf = ScriptedTraffic([task(0, source=0, destination=3, data=4.0), task(1, source=4, destination=2, data=2.0)])
    env = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), geom, traf)
    snap = btrdr_candidate_snapshot(env.observe())
    assert len(snap.candidates[0]) == 2 and len(snap.candidates[1]) == 2

    g_base = build_hetero_graph(snap)
    g_pert = deepcopy(g_base)
    b_paths = (g_pert.path_owner_flow == 1).nonzero(as_tuple=True)[0]
    g_pert.path_features[b_paths[1], 8] += 2.0

    r3_full = HeteroFlowActorCritic(16, arch="r3_hetero")
    h_base = r3_full.actor_encoder.encode(g_base)[1][g_base.path_owner_flow == 0]
    h_pert = r3_full.actor_encoder.encode(g_pert)[1][g_pert.path_owner_flow == 0]
    assert not torch.allclose(h_base, h_pert)

    # 摘除 m^port 后跨列扰动不再泄漏给流 0
    r3_no_port = HeteroFlowActorCritic(16, arch="r3_hetero", ablate_port=True)
    h_np_base = r3_no_port.actor_encoder.encode(g_base)[1][g_base.path_owner_flow == 0]
    h_np_pert = r3_no_port.actor_encoder.encode(g_pert)[1][g_pert.path_owner_flow == 0]
    torch.testing.assert_close(h_np_base, h_np_pert)

    # 2. 对 two_flow 拓扑做破坏同列对齐的卫星编号重排，验证 R3 输出严格等价。
    _, orig_geom, orig_traf, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0, "repeat_interval_s": None}
    )
    orig_env = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), orig_geom, orig_traf)
    orig_snap = btrdr_candidate_snapshot(orig_env.observe())
    orig_graph = build_hetero_graph(orig_snap)

    # 将节点 1 映射为 3、节点 2 映射为 1，使争用边从同列 (1,0) 变为跨列 (1,0)-(3,0) 与 (3,0)-(6,0)
    node_perm = {0: 0, 1: 3, 2: 1, 3: 5, 4: 6, 5: 2, 6: 4}

    def _remap_edge(edge: Edge) -> Edge:
        u, v = node_perm[edge.i], node_perm[edge.j]
        return Edge(u, edge.k, v, edge.m) if u < v else Edge(v, edge.m, u, edge.k)

    perm_pat_map = {_remap_edge(e): orig_geom.pat_duration(e, 0.0) for e in orig_geom.edges}
    perm_geom = _PatMapGeometry(perm_pat_map)
    perm_traf = ScriptedTraffic([
        task(0, source=node_perm[0], destination=node_perm[2], data=4.0),
        task(1, source=node_perm[3], destination=node_perm[4], data=2.0),
    ])
    perm_env = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), perm_geom, perm_traf)
    perm_snap = btrdr_candidate_snapshot(perm_env.observe())
    perm_graph = build_hetero_graph(perm_snap)

    h_orig_flow, h_orig_path, _ = r3_full.actor_encoder.encode(orig_graph)
    h_perm_flow, h_perm_path, _ = r3_full.actor_encoder.encode(perm_graph)
    torch.testing.assert_close(h_orig_flow, h_perm_flow, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_orig_path, h_perm_path, atol=1e-5, rtol=1e-5)


def test_path_readiness_joint_cdf_matches_monte_carlo_and_beats_naive_max():
    """验证多跳路径就绪统计：确定性退化、单跳一致、多跳异构 FOU 吻合蒙特卡洛且修正逐跳低估。"""
    # 1. 确定性多跳：准确退化为逐跳剩余 PAT 的最大值
    e1, e2, e3 = Edge(0, 0, 1, 0), Edge(1, 1, 2, 0), Edge(2, 1, 3, 0)
    det_geom = _PatMapGeometry({e1: 1.0, e2: 3.5, e3: 2.0})
    det_env = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False),
        det_geom,
        ScriptedTraffic([task(0, source=0, destination=3, data=1.0)]),
    )
    det_snap = det_env.observe()
    det_feat = path_readiness_features(det_snap, (e1, e2, e3), use_lookahead=True)
    assert det_feat["expected_ready_s"] == pytest.approx(3.5)
    assert det_feat["p90_ready_s"] == pytest.approx(3.5)

    # 2. 单跳 FOU-PAT：与 desc.conditional_stats 完全一致
    fou_cfg = {
        "min_grid_points": 80,
        "max_grid_points": 80,
        "dwell_s": 0.02,
        "max_scans": 6,
        "coverage_sigma": 2.0,
    }
    fou_model = FOUPATModel(FOUPATConfig(**fou_cfg))
    desc_single = fou_model.descriptor(1_200_000.0, 0.004)
    fou_env = RoutingEnv(
        EnvConfig(
            event_driven=True,
            delta_t=1.0,
            channel_slots=4,
            pat_mode="fou",
            fou_pat=fou_cfg,
            allow_rejection=False,
        ),
        _PatMapGeometry({e1: 1.0, e2: 1.0, e3: 1.0}),
        ScriptedTraffic([task(0, source=0, destination=3, data=1.0)]),
    )
    snap_1 = fou_env.observe()
    snap_1.pat_descriptors[e1] = desc_single
    snap_1.links[e1].status = LinkStatus.PAT
    snap_1.pat_elapsed_s[e1] = 0.4
    single_feat = path_readiness_features(snap_1, (e1,), use_lookahead=True)
    exp_prob, exp_mean, exp_p90 = desc_single.conditional_stats(0.4, snap_1.future_lifetime[e1])
    assert single_feat["ready_prob"] == pytest.approx(exp_prob)
    assert single_feat["expected_ready_s"] == pytest.approx(exp_mean)
    assert single_feat["p90_ready_s"] == pytest.approx(exp_p90)

    # 3. 3 跳异构 FOU-PAT（含 PAT 中途跳与 OFF 跳）：对比 50,000 次独立采样与旧的逐跳 max
    desc1 = fou_model.descriptor(1_200_000.0, 0.004)
    desc2 = fou_model.descriptor(1_800_000.0, 0.006)
    desc3 = fou_model.descriptor(900_000.0, 0.002)
    snap_3 = fou_env.observe()
    snap_3.pat_descriptors[e1] = desc1
    snap_3.pat_descriptors[e2] = desc2
    snap_3.pat_descriptors[e3] = desc3
    snap_3.links[e1].status = LinkStatus.PAT
    snap_3.pat_elapsed_s[e1] = 0.4
    snap_3.links[e2].status = LinkStatus.OFF
    snap_3.links[e3].status = LinkStatus.OFF

    feat_3 = path_readiness_features(snap_3, (e1, e2, e3), use_lookahead=True)
    naive_mean = max(
        desc1.conditional_stats(0.4, 30.0)[1],
        desc2.conditional_stats(0.0, 30.0)[1],
        desc3.conditional_stats(0.0, 30.0)[1],
    )
    naive_p90 = max(
        desc1.conditional_stats(0.4, 30.0)[2],
        desc2.conditional_stats(0.0, 30.0)[2],
        desc3.conditional_stats(0.0, 30.0)[2],
    )
    assert feat_3["expected_ready_s"] > naive_mean + 0.1
    assert feat_3["p90_ready_s"] > naive_p90 + 0.1

    rng = random.Random(2026)
    samples: list[float] = []
    for _ in range(50_000):
        while True:
            t1, _ = desc1.sample(rng)
            if t1 > 0.4:
                t1 -= 0.4
                break
        t2, _ = desc2.sample(rng)
        t3, _ = desc3.sample(rng)
        samples.append(max(t1, t2, t3))
    samples.sort()
    mc_mean = sum(samples) / len(samples)
    mc_p90 = samples[int(0.9 * len(samples))]
    assert feat_3["expected_ready_s"] == pytest.approx(mc_mean, rel=0.02, abs=0.05)
    assert feat_3["p90_ready_s"] == pytest.approx(mc_p90, rel=0.03, abs=0.1)


def test_two_flow_unbounded_horizon_and_exact_waiting_difference():
    """验证两流无限视野长程可用性、hold_q_s 参数校验与 -delta + min(q, d) 精确等待差。"""
    with pytest.raises(ValueError, match="hold_q_s"):
        make_two_flow_contention_scenario(parameters={"primary_pat_s": 2.0, "hold_q_s": 2.0})

    # 1. 默认无限视野下越过 1500s 后拓扑仍保持有效，流可正常完成且无僵尸堆积
    env_cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={"repeat_interval_s": 15.0}
    )
    env = RoutingEnv(env_cfg, geom, traf)
    while env.time < 1550.0:
        snap = env.observe()
        acts = {}
        for fid, flow in sorted(snap.flows.items()):
            if flow.service_path is not None or flow.target_path is not None:
                acts[fid] = Action.keep()
            elif flow.source == 0:
                acts[fid] = Action.route(snap.candidates[fid][1])  # 流 A 走备路
            else:
                acts[fid] = Action.route(snap.candidates[fid][0])  # 流 B 走主路
        env.step(acts)
    summary = env.summary()
    assert all(geom.available(e, env.time) for e in geom.edges)
    assert summary["completions"] >= 200
    assert summary["unfinished"] <= 4
    assert summary["invalid"] == 0

    # 2. 确定性单次两流在三类区间下精确校验等待差 wait(A_prim) - wait(A_bak) == -delta + min(q, d)
    regimes = [
        (2.0, 2.0, 6.0, 1.0),  # d < delta: -2 + min(6, 1) = -1
        (1.0, 4.0, 3.0, 6.0),  # q < delta < d: -4 + min(3, 6) = -1
        (2.0, 2.0, 6.0, 5.0),  # delta < min(q, d): -2 + min(6, 5) = +3
    ]
    for pat_s, delta_s, hold_q_s, backup_d_s in regimes:
        cfg, g, t, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "contention",
                "primary_pat_s": pat_s,
                "delta_s": delta_s,
                "hold_q_s": hold_q_s,
                "backup_d_s": backup_d_s,
                "repeat_interval_s": None,
            }
        )
        # 分支 1：A 占首选，B 按 d vs q 选择直接走备路或等终端释放后再建主路
        env1 = RoutingEnv(cfg, g, t)
        s1 = btrdr_candidate_snapshot(env1.observe())
        p_a_prim, p_a_bak = s1.candidates[0][0], s1.candidates[0][1]
        p_b_prim, p_b_bak = s1.candidates[1][0], s1.candidates[1][1]
        env1.step({0: Action.route(p_a_prim), 1: Action.route(p_b_bak) if backup_d_s <= hold_q_s else Action.keep()})
        while env1.flows:
            cur = env1.observe()
            acts = {fid: Action.keep() for fid in cur.flows}
            if 1 in cur.flows and cur.flows[1].service_path is None and cur.flows[1].target_path is None:
                if env1.preview_action(cur, 1, Action.route(p_b_prim)) is not None:
                    acts[1] = Action.route(p_b_prim)
            env1.step(acts)

        # 分支 2：A 主动绕行让路，B 占首选
        env2 = RoutingEnv(cfg, g, t)
        env2.step({0: Action.route(p_a_bak), 1: Action.route(p_b_prim)})
        while env2.flows:
            env2.step({fid: Action.keep() for fid in env2.flows})

        diff = env1.summary()["waiting_flow_seconds"] - env2.summary()["waiting_flow_seconds"]
        assert diff == pytest.approx(-delta_s + min(hold_q_s, backup_d_s))


def test_two_flow_handover_contention_proactive_mbb():
    """验证第 I-B 节主动切换模式：长旧路零中断 MBB 切换与短旧路有效端口持有时间。"""
    old_edge = Edge(0, 2, 2, 2)
    crit_edge = Edge(1, 0, 2, 0)

    # 1. 长旧路（L=4s >= r=2s）：零中断 MBB，关键端口实占精确等于 q=6s
    cfg4, geom4, traf4, res4 = make_two_flow_contention_scenario(
        parameters={
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "old_link_lifetime_s": 4.0,
            "handover_lead_s": 1.0,
            "repeat_interval_s": None,
        }
    )
    assert res4["mode"] == "handover_contention"
    assert res4["handover_interruption_s"] == pytest.approx(0.0)
    assert res4["effective_hold_q_s"] == pytest.approx(6.0)
    env4 = RoutingEnv(cfg4, geom4, traf4)
    env4.step({0: Action.route((old_edge,))})
    snap4 = btrdr_candidate_snapshot(env4.observe())
    p_a_prim4 = next(p for p in snap4.candidates[0] if crit_edge in p)
    p_b_bak4 = next(p for p in snap4.candidates[1] if Edge(1, 0, 4, 0) not in p)
    t_start4 = env4.time
    env4.step({0: Action.route(p_a_prim4), 1: Action.route(p_b_bak4)}, order=(0, 1))
    while 0 in env4.flows:
        env4.step({fid: Action.keep() for fid in env4.flows})
    hold4 = env4.time - t_start4
    while env4.flows:
        env4.step({fid: Action.keep() for fid in env4.flows})
    sum4 = env4.summary()
    assert hold4 == pytest.approx(6.0)
    assert sum4["completions"] == 2
    assert sum4["switches"] == 1
    assert sum4["interruption_flow_seconds"] == pytest.approx(0.0)
    assert sum4["invalid"] == 0

    # 2. 短旧路（L=1s < r=2s）：保持流 A 总数据量 7bit 不变，关键端口实占 7s == effective_hold_q_s
    cfg1, geom1, traf1, res1 = make_two_flow_contention_scenario(
        parameters={
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "old_link_lifetime_s": 1.0,
            "handover_lead_s": 1.0,
            "repeat_interval_s": None,
        }
    )
    assert res1["handover_interruption_s"] == pytest.approx(1.0)
    assert res1["effective_hold_q_s"] == pytest.approx(7.0)
    env1 = RoutingEnv(cfg1, geom1, traf1)
    assert env1.flows[0].total_data == pytest.approx(7.0)
    env1.step({0: Action.route((old_edge,))})
    snap1 = btrdr_candidate_snapshot(env1.observe())
    assert snap1.flows[0].service_path == (old_edge,)
    assert snap1.future_lifetime[old_edge] == pytest.approx(1.0)
    p_a_prim1 = next(p for p in snap1.candidates[0] if crit_edge in p)
    p_b_bak1 = next(p for p in snap1.candidates[1] if Edge(1, 0, 4, 0) not in p)
    t_start1 = env1.time
    env1.step({0: Action.route(p_a_prim1), 1: Action.route(p_b_bak1)}, order=(0, 1))
    while 0 in env1.flows:
        env1.step({fid: Action.keep() for fid in env1.flows})
    hold1 = env1.time - t_start1
    while env1.flows:
        env1.step({fid: Action.keep() for fid in env1.flows})
    sum1 = env1.summary()
    assert hold1 == pytest.approx(res1["effective_hold_q_s"])
    assert sum1["completions"] == 2
    assert sum1["switches"] == 1
    assert sum1["interruption_flow_seconds"] == pytest.approx(1.0)
    assert sum1["invalid"] == 0


def test_handover_actor_observes_service_and_target_path_state():
    """验证 R3/R2 Actor 能观测在服旧路寿命与在建目标状态，且受 use_lookahead 门控（E5b）。"""
    old_edge = Edge(0, 2, 2, 2)
    crit_edge = Edge(1, 0, 2, 0)

    def _snapshot_at_b_arrival(old_life_s: float):
        cfg, geom, traf, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "handover_contention",
                "primary_pat_s": 2.0,
                "delta_s": 2.0,
                "hold_q_s": 6.0,
                "backup_d_s": 5.0,
                "old_link_lifetime_s": old_life_s,
                "handover_lead_s": 1.0,
                "repeat_interval_s": None,
            }
        )
        env = RoutingEnv(cfg, geom, traf)
        env.step({0: Action.route((old_edge,))})
        return env, btrdr_candidate_snapshot(env.observe())

    env4, snap4 = _snapshot_at_b_arrival(4.0)
    _, snap1 = _snapshot_at_b_arrival(1.0)

    g4_on = build_hetero_graph(snap4, allow_cancel=True, use_lookahead=True)
    g1_on = build_hetero_graph(snap1, allow_cancel=True, use_lookahead=True)
    assert g4_on.flow_features.shape[1] == 15
    assert float(g4_on.flow_features[0, 10]) == pytest.approx(4.0 / snap4.horizon)
    assert float(g1_on.flow_features[0, 10]) == pytest.approx(1.0 / snap1.horizon)

    g4_off = build_hetero_graph(snap4, allow_cancel=True, use_lookahead=False)
    g1_off = build_hetero_graph(snap1, allow_cancel=True, use_lookahead=False)
    assert float(g4_off.flow_features[0, 10]) == 0.0
    assert float(g1_off.flow_features[0, 10]) == 0.0

    mask_all = torch.tensor([True, True, True])
    for arch in ("r3_hetero", "r2_attention"):
        torch.manual_seed(42)
        policy = HeteroFlowActorCritic(16, arch=arch)
        p4_on = policy.masked_distribution(g4_on, 0, mask_all).probs
        p1_on = policy.masked_distribution(g1_on, 0, mask_all).probs
        assert not torch.allclose(p4_on, p1_on)

        p4_off = policy.masked_distribution(g4_off, 0, mask_all).probs
        p1_off = policy.masked_distribution(g1_off, 0, mask_all).probs
        torch.testing.assert_close(p4_off, p1_off)

    # 启动向新主路切换形成 target_path（处于 PAT 期间），验证流特征 [11..14] 与前瞻门控
    p_a_prim = next(p for p in snap4.candidates[0] if crit_edge in p)
    p_b_bak = next(p for p in snap4.candidates[1] if Edge(1, 0, 4, 0) not in p)
    env4.step({0: Action.route(p_a_prim), 1: Action.route(p_b_bak)}, until=1.5, order=(0, 1))
    snap_tar = btrdr_candidate_snapshot(env4.observe())
    assert snap_tar.flows[0].target_path == p_a_prim

    g_tar_on = build_hetero_graph(snap_tar, allow_cancel=True, use_lookahead=True)
    g_tar_off = build_hetero_graph(snap_tar, allow_cancel=True, use_lookahead=False)
    assert float(g_tar_on.flow_features[0, 11]) == pytest.approx(1.0)
    assert float(g_tar_on.flow_features[0, 12]) == pytest.approx(1.0)
    assert float(g_tar_on.flow_features[0, 13]) == pytest.approx(math.log1p(1.5))
    assert float(g_tar_on.flow_features[0, 14]) == pytest.approx(math.log1p(1.5))
    assert float(g_tar_off.flow_features[0, 11]) == 0.0
    assert float(g_tar_off.flow_features[0, 12]) == 0.0
    assert float(g_tar_off.flow_features[0, 13]) == pytest.approx(math.log1p(1.5))
    assert float(g_tar_off.flow_features[0, 14]) == pytest.approx(math.log1p(1.5))


def test_e5b_no_lookahead_isolates_candidate_pool_and_policy_step():
    """验证 E5b 关闭前瞻时，train rollout 与 LoadedPolicy 评估的 Top-8 候选集不受未来寿命影响。"""
    from leo_routing.learning.trainer import LoadedPolicy, collect_rollout

    class _NineParallelEdgeGeom:
        nodes = (0, 1)
        edges = tuple(Edge(0, k, 1, k) for k in range(9))
        ground_nodes = frozenset()
        node_names = {0: "SAT-0", 1: "SAT-1"}

        def __init__(self, short_idx: int):
            self.short_idx = short_idx

        def available(self, edge: Edge, time: float) -> bool:
            return edge in self.edges

        def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
            return 1.0 if edge == self.edges[self.short_idx] else min(horizon, 10.0)

        def distance(self, edge: Edge, time: float) -> float:
            return 300_000.0

        def next_event(self, time: float) -> float:
            return time + 10.0

        def phase(self, time: float) -> float:
            return 0.0

        def pat_duration(self, edge: Edge, default: float) -> float:
            return 2.0

    def _run_once(short_idx: int):
        cfg = EnvConfig(event_driven=True, delta_t=1.0, pat_duration=2.0, lookahead=30.0, allow_rejection=False)
        geom = _NineParallelEdgeGeom(short_idx)
        traf = ScriptedTraffic([Flow(0, 0, 1, 0.0, 10.0, 10.0, 1.0)])
        env = RoutingEnv(cfg, geom, traf)
        torch.manual_seed(7)
        policy_model = HeteroFlowActorCritic(16, arch="r3_hetero")
        t_cfg = TrainConfig(
            rollout_steps=1,
            updates=1,
            epochs=1,
            hidden_dim=16,
            order_mode="random",
            arch="r3_hetero",
            btrdr_candidates=True,
            use_lookahead=False,
        )
        rollout = collect_rollout(env, policy_model, 1, t_cfg, random.Random(3))
        actions_seen = rollout.flow_samples[0][0].graph.actions[0]

        env_eval = RoutingEnv(cfg, _NineParallelEdgeGeom(short_idx), ScriptedTraffic([Flow(0, 0, 1, 0.0, 10.0, 10.0, 1.0)]))
        loaded = LoadedPolicy(
            policy_model,
            allow_rejection=False,
            deterministic=True,
            order_mode="random",
            order_seed=3,
            btrdr_candidates=True,
            arch="r3_hetero",
            use_lookahead=False,
        )
        res = loaded.step(env_eval, env_eval.observe())
        chosen_target = env_eval.flows[0].target_path
        return actions_seen, chosen_target, res.snapshot.flows[0].target_path

    acts_0, target_0, snap_target_0 = _run_once(0)
    acts_8, target_8, snap_target_8 = _run_once(8)
    assert acts_0 == acts_8
    assert target_0 == target_8 == snap_target_0 == snap_target_8


def test_handover_checkpoint_default_cli_evaluate_roundtrip(tmp_path):
    """验证 handover_contention 派生字段支持场景往返校验与无 --config 的默认 CLI evaluate。"""
    from leo_routing.cli import main as cli_main

    cfg, geom, traf, resolved = make_two_flow_contention_scenario(
        7,
        {
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "old_link_lifetime_s": 1.0,
            "handover_lead_s": 1.0,
            "repeat_interval_s": 15.0,
        },
    )
    # 1. resolved 往返重建成功；篡改或错配模式仍抛出 ValueError
    _, _, _, rebuilt = make_two_flow_contention_scenario(7, resolved)
    assert rebuilt == resolved
    with pytest.raises(ValueError, match="effective_hold_q_s"):
        make_two_flow_contention_scenario(7, {**resolved, "effective_hold_q_s": 6.0})
    with pytest.raises(ValueError, match="handover_contention"):
        make_two_flow_contention_scenario(7, {"mode": "contention", "effective_hold_q_s": 6.0})

    # 2. 训练生成带 resolved scenario_config 的检查点，再直接走默认 evaluate（不传 --config）
    env = RoutingEnv(cfg, geom, traf)
    env.scenario_config = resolved
    run_dir = tmp_path / "handover_train"
    train(
        env,
        TrainConfig(
            rollout_steps=4,
            updates=1,
            epochs=1,
            hidden_dim=16,
            order_mode="random",
            arch="r3_hetero",
            btrdr_candidates=True,
        ),
        run_dir,
    )
    eval_dir = tmp_path / "handover_eval"
    cli_main(["evaluate", "--checkpoint", str(run_dir / "checkpoint.pt"), "--steps", "2", "--output", str(eval_dir)])
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    eval_config = json.loads((eval_dir / "config.json").read_text(encoding="utf-8"))
    assert summary["invalid"] == 0
    assert eval_config["scenario"]["effective_hold_q_s"] == pytest.approx(7.0)


@pytest.mark.parametrize("arch", ["r3_hetero", "r2_attention"])
def test_legacy_10dim_hetero_checkpoint_migration(tmp_path, arch):
    """验证旧版 10 维流特征的 R3/R2 检查点可无损迁移加载，且前向数值严格等价。"""
    from dataclasses import asdict

    torch.manual_seed(11)
    ref_model = HeteroFlowActorCritic(16, arch=arch)
    with torch.no_grad():
        ref_model.actor_encoder.phi_f[0].weight[:, 10:15].zero_()
        ref_model.critic_encoder.phi_f[0].weight[:, 10:15].zero_()

    # 构造旧版 [16, 26] 首层权重的检查点
    legacy_state = {k: v.clone() for k, v in ref_model.state_dict().items()}
    for key in ("actor_encoder.phi_f.0.weight", "critic_encoder.phi_f.0.weight"):
        w = legacy_state[key]
        legacy_state[key] = torch.cat([w[:, :10], w[:, 15:]], dim=1)
        assert legacy_state[key].shape == (16, 26)

    ckpt_path = tmp_path / f"legacy_{arch}.pt"
    t_cfg = TrainConfig(
        rollout_steps=2,
        updates=1,
        epochs=1,
        hidden_dim=16,
        order_mode="random",
        arch=arch,
        btrdr_candidates=True,
    )
    torch.save(
        {
            "model_state": legacy_state,
            "config": asdict(t_cfg),
            "allow_rejection": False,
        },
        ckpt_path,
    )

    loaded = load_policy(ckpt_path)
    assert loaded.model.actor_encoder.phi_f[0].weight.shape == (16, 31)
    assert loaded.model.critic_encoder.phi_f[0].weight.shape == (16, 31)
    torch.testing.assert_close(
        loaded.model.actor_encoder.phi_f[0].weight[:, 10:15], torch.zeros((16, 5))
    )
    torch.testing.assert_close(
        loaded.model.critic_encoder.phi_f[0].weight[:, 10:15], torch.zeros((16, 5))
    )

    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "old_link_lifetime_s": 4.0,
            "handover_lead_s": 1.0,
            "repeat_interval_s": None,
        }
    )
    env = RoutingEnv(cfg, geom, traf)
    env.step({0: Action.route((Edge(0, 2, 2, 2),))})
    snap = btrdr_candidate_snapshot(env.observe())
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    mask = torch.tensor([True, True, True])

    torch.testing.assert_close(loaded.model.value(g), ref_model.value(g))
    torch.testing.assert_close(
        loaded.model.masked_distribution(g, 0, mask).probs,
        ref_model.masked_distribution(g, 0, mask).probs,
    )

    # 扰动新增的 [10..14] 维流特征，迁移后的旧模型输出保持严格不变（中间列已严格置零）
    g_pert = deepcopy(g)
    g_pert.flow_features[:, 10:] += 5.0
    torch.testing.assert_close(loaded.model.value(g_pert), loaded.model.value(g))
    torch.testing.assert_close(
        loaded.model.masked_distribution(g_pert, 0, mask).probs,
        loaded.model.masked_distribution(g, 0, mask).probs,
    )
