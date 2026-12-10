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
from leo_routing.scenario.constellation import CircularConstellation, ConstellationConfig, GroundStation
from leo_routing.scenario.mega_constellation import WalkerMegaGeometry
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
    geom = WalkerMegaGeometry(
        ConstellationConfig(use_j2=True),
        [station],
        geometry_step_seconds=1.0,
        precompute_horizon_s=30.0,
    )
    omega = geom.angular_rate_rad_s(Edge(0, 3, 13, 2), 10.0)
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


def test_gate2_prefix_baseline_can_update_two_flow_policy():
    """确认可选行动前基线能对后行动流做价值回归并完成 PPO 更新。"""
    from leo_routing.experiment.gate2 import train_multi_d_branch

    _, summary = train_multi_d_branch(
        "prefix_smoke", d_values=(1.0, 5.0), replicas_per_d=1,
        updates=1, rollout_steps=4, epochs=2, hidden_dim=8,
        update_device="cpu", prefix_baseline=True,
    )
    assert summary["prefix_baseline"] is True
    assert summary["last_update"]["mean_k_flows"] > 0.0
    assert math.isfinite(summary["last_update"]["loss"])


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

    # 2. 单跳 FOU-PAT：路径统计量与窗口成功条件分布一致。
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
    exp_prob, conditional = desc_single.conditional_rem_cdf(0.4).success_before(snap_1.future_lifetime[e1])
    exp_mean, exp_p90 = conditional.mean(), conditional.quantile(0.9)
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
    # 共享物理边的候选路径复用单跳求值，仍各自按完整路径做积分。
    cdf_evaluators = {}
    assert path_readiness_features(snap_3, (e1, e2, e3), cdf_evaluators=cdf_evaluators) == feat_3
    assert cdf_evaluators
    for path in ((e1, e2), (e2, e3)):
        assert path_readiness_features(snap_3, path, cdf_evaluators=cdf_evaluators) == (
            path_readiness_features(snap_3, path)
        )
    # PAT 已用时长改变后，即使复用缓存，也必须读取新的条件分布。
    snap_3.pat_elapsed_s[e1] = 0.8
    assert path_readiness_features(snap_3, (e1, e2, e3), cdf_evaluators=cdf_evaluators) == (
        path_readiness_features(snap_3, (e1, e2, e3))
    )
    snap_3.pat_elapsed_s[e1] = 0.4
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
            t1, ok1 = desc1.sample(rng)
            if t1 > 0.4:
                t1 -= 0.4
                break
        t2, ok2 = desc2.sample(rng)
        t3, ok3 = desc3.sample(rng)
        # 仅成功且早于几何截止的路径具有条件就绪时间。
        if ok1 and ok2 and ok3 and max(t1, t2, t3) < feat_3["min_lifetime_s"]:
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
        snap = btrdr_candidate_snapshot(env.observe())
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
    from leo_routing.learning.graph import HETERO_FLOW_DIM
    assert g4_on.flow_features.shape[1] == HETERO_FLOW_DIM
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
    """验证旧版 10 维与 15/14 维流/边/路径/终端特征的 R3/R2 检查点可无损迁移加载，且前向数值严格等价。"""
    from dataclasses import asdict
    from leo_routing.learning.graph import (
        HETERO_EDGE_DIM,
        HETERO_FLOW_DIM,
        HETERO_PATH_DIM,
        HETERO_PATH_EDGE_DIM,
        HETERO_TERMINAL_DIM,
        LEGACY_HETERO_EDGE_DIM,
        LEGACY_HETERO_FLOW_DIM_V1,
        LEGACY_HETERO_PATH_DIM,
        LEGACY_HETERO_TERMINAL_DIM,
    )

    torch.manual_seed(11)
    ref_model = HeteroFlowActorCritic(16, arch=arch)
    with torch.no_grad():
        for enc in (ref_model.actor_encoder, ref_model.critic_encoder):
            enc.phi_f[0].weight[:, LEGACY_HETERO_FLOW_DIM_V1:HETERO_FLOW_DIM].zero_()
            enc.path_init[0].weight[:, LEGACY_HETERO_PATH_DIM:].zero_()
            enc.edge_init[0].weight[:, LEGACY_HETERO_EDGE_DIM:].zero_()
            enc.phi_z[0].weight[:, 32 + LEGACY_HETERO_EDGE_DIM : 32 + HETERO_EDGE_DIM].zero_()
            for p in enc.phi_d.parameters():
                p.zero_()
            if arch == "r3_hetero":
                enc.phi_s[0].weight[:, 16 + LEGACY_HETERO_EDGE_DIM :].zero_()
                enc.phi_c[0].weight[:, 16 + LEGACY_HETERO_EDGE_DIM : 16 + HETERO_EDGE_DIM].zero_()
                enc.phi_c[0].weight[:, 16 + HETERO_EDGE_DIM + LEGACY_HETERO_TERMINAL_DIM :].zero_()
                enc.phi_r[0].weight[:, LEGACY_HETERO_EDGE_DIM:HETERO_EDGE_DIM].zero_()
                for pool_m in (enc.flow_pool_ext, enc.demand_pool_ext, enc.hop_pool_ext):
                    for p in pool_m.parameters():
                        p.zero_()
            else:
                enc.q_proj.weight[:, 16 + LEGACY_HETERO_EDGE_DIM :].zero_()
                enc.k_proj.weight[:, 16 + LEGACY_HETERO_EDGE_DIM :].zero_()
                enc.v_proj[0].weight[:, 16 + LEGACY_HETERO_EDGE_DIM :].zero_()
                enc.phi_r[0].weight[:, LEGACY_HETERO_EDGE_DIM:HETERO_EDGE_DIM].zero_()
        for mod in (
            ref_model.actor_post_cand_pool,
            ref_model.actor_keep_act_proj,
            ref_model.actor_cancel_act_proj,
            ref_model.actor_keep_ctx_head,
            ref_model.actor_cancel_ctx_head,
            ref_model.critic_flow_self_head,
            ref_model.critic_flow_comp_head,
        ):
            for p in mod.parameters():
                p.zero_()
        for norm_m in (
            ref_model.actor_keep_act_norm,
            ref_model.actor_cancel_act_norm,
            ref_model.critic_path_norm,
            ref_model.critic_dem_norm,
        ):
            norm_m.weight.fill_(1.0)
            norm_m.bias.zero_()
        ref_model.actor_keep_uni_scale.zero_()
        ref_model.actor_cancel_uni_scale.zero_()

    # 构造旧版 10 维流特征 + 14 维路径/边 + 5 维终端且不含 phi_d 与 P0-2/P0-3 模块的检查点
    p02_p03_skip_tokens = (
        ".flow_pool_ext.",
        ".demand_pool_ext.",
        ".hop_pool_ext.",
        "actor_post_cand_pool.",
        "actor_keep_act_",
        "actor_cancel_act_",
        "actor_keep_ctx_head.",
        "actor_cancel_ctx_head.",
        "actor_keep_uni_scale",
        "actor_cancel_uni_scale",
        "critic_flow_self_head.",
        "critic_path_norm.",
        "critic_dem_norm.",
        "critic_flow_comp_head.",
    )
    legacy_state = {}
    for k, v in ref_model.state_dict().items():
        if ".phi_d." in k or any(tok in k for tok in p02_p03_skip_tokens):
            continue
        if k.endswith("phi_f.0.weight"):
            legacy_state[k] = torch.cat([v[:, :10], v[:, HETERO_FLOW_DIM:]], dim=1)
            assert legacy_state[k].shape == (16, 26)
        elif k.endswith("path_init.0.weight"):
            legacy_state[k] = v[:, :LEGACY_HETERO_PATH_DIM]
        elif k.endswith("edge_init.0.weight"):
            legacy_state[k] = v[:, :LEGACY_HETERO_EDGE_DIM]
        elif k.endswith("phi_z.0.weight"):
            legacy_state[k] = torch.cat(
                [v[:, : 32 + LEGACY_HETERO_EDGE_DIM], v[:, 32 + HETERO_EDGE_DIM :]], dim=1
            )
            assert legacy_state[k].shape == (16, 32 + LEGACY_HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM)
        elif arch == "r3_hetero" and k.endswith("phi_s.0.weight"):
            legacy_state[k] = v[:, : 16 + LEGACY_HETERO_EDGE_DIM]
        elif arch == "r3_hetero" and k.endswith("phi_c.0.weight"):
            legacy_state[k] = torch.cat(
                [
                    v[:, : 16 + LEGACY_HETERO_EDGE_DIM],
                    v[
                        :,
                        16 + HETERO_EDGE_DIM : 16 + HETERO_EDGE_DIM + LEGACY_HETERO_TERMINAL_DIM,
                    ],
                ],
                dim=1,
            )
        elif arch == "r3_hetero" and k.endswith("phi_r.0.weight"):
            legacy_state[k] = torch.cat([v[:, :LEGACY_HETERO_EDGE_DIM], v[:, HETERO_EDGE_DIM:]], dim=1)
        elif arch == "r2_attention" and (
            k.endswith("q_proj.weight") or k.endswith("k_proj.weight") or k.endswith("v_proj.0.weight")
        ):
            legacy_state[k] = v[:, : 16 + LEGACY_HETERO_EDGE_DIM]
        elif arch == "r2_attention" and k.endswith("phi_r.0.weight"):
            legacy_state[k] = torch.cat([v[:, :LEGACY_HETERO_EDGE_DIM], v[:, HETERO_EDGE_DIM:]], dim=1)
        else:
            legacy_state[k] = v.clone()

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
    assert loaded.model.actor_encoder.phi_f[0].weight.shape == (16, HETERO_FLOW_DIM + 16)
    assert loaded.model.critic_encoder.phi_f[0].weight.shape == (16, HETERO_FLOW_DIM + 16)
    torch.testing.assert_close(
        loaded.model.actor_encoder.phi_f[0].weight[:, 10:HETERO_FLOW_DIM],
        torch.zeros((16, HETERO_FLOW_DIM - 10)),
    )
    torch.testing.assert_close(
        loaded.model.critic_encoder.phi_f[0].weight[:, 10:HETERO_FLOW_DIM],
        torch.zeros((16, HETERO_FLOW_DIM - 10)),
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


def test_candidate_pool_diagnostics_and_trainer_diversity_metrics(tmp_path):
    """验证 Phase 2 候选节点序列多样性统计、独立 Actor/Critic 优化器保存及训练器诊断日志。"""
    from leo_routing.core.candidates import candidate_pool_diagnostics, path_node_sequence

    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 15.0,
            "horizon_s": None,
        }
    )
    env = RoutingEnv(cfg, geom, traf)
    snap = btrdr_candidate_snapshot(env.observe())
    diag = candidate_pool_diagnostics(snap)
    assert diag["flow_count"] == 2
    assert diag["mean_candidates_per_flow"] == pytest.approx(2.0)
    assert diag["mean_distinct_node_sequences"] == pytest.approx(2.0)
    assert diag["diversity_ratio"] == pytest.approx(1.0)
    seq0 = path_node_sequence(snap.flows[0].source, snap.candidates[0][0])
    assert seq0[0] == snap.flows[0].source and seq0[-1] == snap.flows[0].destination

    t_cfg = TrainConfig(
        rollout_steps=6,
        updates=2,
        epochs=1,
        learning_rate=5e-4,
        critic_learning_rate=1.5e-3,
        hidden_dim=16,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
    )
    out_dir = tmp_path / "phase2_trainer_diag"
    summary = train(env, t_cfg, out_dir)
    last = summary["last_update"]
    for key in (
        "mean_candidates_per_flow",
        "mean_distinct_node_sequences",
        "only_keep_or_cancel_ratio",
        "mean_candidate_gen_ms",
        "actor_gradient_norm",
        "critic_gradient_norm",
    ):
        assert key in last
        assert math.isfinite(last[key]) and last[key] >= 0.0
    assert 0.0 <= last["only_keep_or_cancel_ratio"] <= 1.0
    assert summary["environment"]["invalid"] == 0

    saved = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert set(saved["optimizer_state"]) == {"actor", "critic"}
    reloaded = load_policy(out_dir / "checkpoint.pt")
    assert reloaded.arch == "r3_hetero"


def test_gate2_tf_verify_and_smoke_pipeline(tmp_path):
    """验证 Gate 2 正常模块入口、TF-Verify 逐边共享核验、真实累计成本统计与 w/o m^port 零翻转极差。"""
    from leo_routing.experiment.gate2 import (
        diagnose_a_first_signal,
        evaluate_flip_curve,
        train_multi_d_branch,
        verify_tf_analytic_and_coverage,
    )

    tf = verify_tf_analytic_and_coverage()
    assert tf["passed"] is True
    assert tf["all_covered"] is True
    assert tf["max_analytic_error_s"] < 1e-9
    assert tf["total_invalid"] == 0
    assert tf["share"]["shared_edge_pat_starts"] == 1
    assert tf["share"]["shared_edge_concurrent_slots"] == 2
    assert tf["share"]["network_pat_starts"] == 4

    model, train_sum = train_multi_d_branch(
        "smoke_wo_port",
        ablate_port=True,
        replicas_per_d=1,
        updates=2,
        rollout_steps=8,
        epochs=1,
        hidden_dim=16,
        output_dir=tmp_path / "wo_port_smoke",
    )
    assert (tmp_path / "wo_port_smoke" / "checkpoint.pt").exists()
    assert "arrival_explained_variance" in train_sum["last_update"]

    curve = evaluate_flip_curve(model, random_seeds=(11, 13))
    det_probs = [row["p_a_detour_a_first"] for row in curve]
    assert max(det_probs) - min(det_probs) < 1e-5
    assert all(row["invalid_random"] == 0 for row in curve)
    assert all(row["mean_total_cost_all_random"] > 0.0 for row in curve)

    paired = diagnose_a_first_signal(model, paired_seeds=(101, 102), periodic_steps=8)
    assert len(paired) == len(curve)
    assert all(math.isfinite(row["single_delta_G_det_minus_prim"]) for row in paired)


def test_progress_bar_wrapper_and_cli_flags(tmp_path, monkeypatch):
    """验证统一 tqdm 进度条封装、非 TTY 静默、TTY 原地刷新及各入口的 --no-progress 参数。"""
    import io
    from types import SimpleNamespace
    from tqdm import tqdm as _tqdm_cls

    from leo_routing.cli import main as cli_main
    from leo_routing.core.progress import _NoOpProgress, make_progress
    from leo_routing.experiment import gate2 as gate2_mod
    from leo_routing.experiment.experiments import run_comparison

    # 1. 验证 make_progress 在启用（tqdm）与禁用（NoOp）模式下的接口一致性
    with make_progress(total=3, desc="test-tqdm", unit="step", enabled=True, leave=False) as bar:
        assert isinstance(bar, _tqdm_cls)
        bar.update(2)
        bar.set_postfix(ev="0.50")
        bar.set_postfix_str("ok")
        bar.update(1)

    # 1b. 非 TTY（重定向日志/管道）必须自动静默且向流写入 0 字节
    log_buf = io.StringIO()
    with make_progress(total=3, desc="log-silent", unit="step", enabled=True, file=log_buf) as silent_bar:
        assert silent_bar.disable is True
        for _ in range(3):
            silent_bar.set_postfix(ev="0.50", refresh=False)
            silent_bar.update(1)
    assert log_buf.getvalue() == ""

    # 1c. 交互式 TTY 下采用 \r 原地刷新，中间更新不产生逐行 \n 刷屏
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_buf = _FakeTTY()
    with make_progress(
        total=3, desc="tty-refresh", unit="step", enabled=True, leave=False, mininterval=0.0, file=tty_buf
    ) as tty_bar:
        assert not tty_bar.disable
        for step_i in range(3):
            tty_bar.set_postfix(step=step_i, refresh=False)
            tty_bar.update(1)
        mid_output = tty_buf.getvalue()
        assert "\r" in mid_output
        assert "\n" not in mid_output

    # 1d. 验证 pytest 进度条插件：非 TTY 零输出，模拟 TTY 原地刷新并抑制标准 '.' 输出
    from conftest import _PytestProgressPlugin

    cfg_stub = SimpleNamespace(option=SimpleNamespace(verbose=0, collectonly=False))
    silent_plug = _PytestProgressPlugin(stream=io.StringIO())
    silent_plug.pytest_collection_modifyitems([object(), object()])
    assert silent_plug.pytest_report_teststatus(
        SimpleNamespace(when="call", passed=True), cfg_stub
    ) is None
    silent_plug.pytest_runtest_logreport(SimpleNamespace(nodeid="a.py::t1", when="call", passed=True))
    silent_plug.pytest_sessionfinish()
    assert silent_plug._stream.getvalue() == ""

    tty_plug = _PytestProgressPlugin(stream=_FakeTTY())
    tty_plug.pytest_collection_modifyitems([object(), object()])
    assert tty_plug.pytest_report_teststatus(
        SimpleNamespace(when="call", passed=True), cfg_stub
    ) == ("passed", "", "PASSED")
    tty_plug.pytest_runtest_logreport(SimpleNamespace(nodeid="a.py::t1", when="call", passed=True))
    tty_plug.pytest_runtest_logreport(SimpleNamespace(nodeid="a.py::t2", when="call", passed=True))
    assert "\r" in tty_plug._stream.getvalue()
    tty_plug.pytest_sessionfinish()

    with make_progress(total=3, desc="test-noop", unit="step", enabled=False) as noop_bar:
        assert isinstance(noop_bar, _NoOpProgress)
        noop_bar.update(2)
        noop_bar.set_postfix(ev="0.50")
        noop_bar.set_postfix_str("ok")
        noop_bar.write("noop-msg", file=io.StringIO())
        assert list(make_progress([1, 2, 3], enabled=False)) == [1, 2, 3]

    # 2. 验证 cli simulate 支持默认进度条及 --no-progress 参数
    sim_prog_dir = tmp_path / "sim_with_progress"
    sim_noop_dir = tmp_path / "sim_no_progress"
    cli_main(["simulate", "--policy", "btrdr_rand", "--steps", "3", "--output", str(sim_prog_dir)])
    cli_main(["simulate", "--policy", "btrdr_rand", "--steps", "3", "--no-progress", "--output", str(sim_noop_dir)])
    assert (sim_prog_dir / "summary.json").exists()
    assert (sim_noop_dir / "summary.json").exists()

    # 3. 验证 run_comparison 与 train 开启 show_progress=True 时正常完成并输出产物
    cmp_dir = tmp_path / "cmp_progress"
    cmp_raw_cfg = {
        "scenario": {
            "kind": "small_constellation",
            "constellation": {"planes": 1, "satellites_per_plane": 3, "phase_factor": 0},
            "stations": [
                {"station_name": "A", "latitude_deg": 0, "longitude_deg": 0, "altitude_km": 0},
                {"station_name": "B", "latitude_deg": 0, "longitude_deg": 10, "altitude_km": 0},
            ],
            "pairs": [
                {
                    "pair_name": "A-B",
                    "source_station": "A",
                    "destination_station": "B",
                    "arrival_rate_per_second": 0.24,
                }
            ],
        },
        "environment": {"pat_duration": 1.0},
    }
    cmp_out = run_comparison(cmp_raw_cfg, ["btrdr_rand"], [0], 3, cmp_dir, show_progress=True)
    assert cmp_out["status"] == "complete"
    assert cmp_out["run_count"] == 1

    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 15.0,
            "horizon_s": None,
        }
    )
    train_dir = tmp_path / "train_progress"
    train_sum = train(
        RoutingEnv(cfg, geom, traf),
        TrainConfig(
            rollout_steps=4,
            updates=1,
            epochs=1,
            hidden_dim=16,
            order_mode="random",
            arch="r3_hetero",
            btrdr_candidates=True,
        ),
        train_dir,
        show_progress=True,
    )
    assert (train_dir / "checkpoint.pt").exists()
    assert train_sum["environment"]["invalid"] == 0

    # 4. 验证 Gate 2 单进程 show_progress=True 正常执行及 CLI --no-progress 参数透传
    g2_dir = tmp_path / "gate2_progress"
    _, g2_sum = gate2_mod.train_multi_d_branch(
        "smoke_pbar",
        ablate_port=True,
        replicas_per_d=1,
        updates=1,
        rollout_steps=4,
        epochs=1,
        hidden_dim=16,
        show_progress=True,
        output_dir=g2_dir,
    )
    assert (g2_dir / "checkpoint.pt").exists()
    assert g2_sum["last_update"]["update"] == 1

    captured: dict[str, object] = {}

    def _fake_run_gate2(output_dir, **kwargs):
        captured["output_dir"] = output_dir
        captured["show_progress"] = kwargs["show_progress"]
        return {
            "verdict": {"all_passed": True},
            "branches": {
                "hetero_full": {"flip_curve": []},
                "wo_port": {"flip_curve": []},
                "wo_share": {"flip_curve": []},
            },
            "share_eval": {},
        }

    monkeypatch.setattr(gate2_mod, "run_gate2_verification", _fake_run_gate2)
    gate2_mod.main(["--output", str(tmp_path / "g2_cli"), "--no-progress"])
    assert captured["show_progress"] is False


def test_actor_score_anti_saturation_batched_equiv_and_saturation_logging(tmp_path):
    """验证 LayerNorm 抗饱和特性、合批评估与逐样本 masked_distribution 等价性及饱和度日志记录。"""
    from leo_routing.experiment.gate2 import _batched_actor_logprobs_and_entropy, train_multi_d_branch
    from leo_routing.learning.trainer import collect_rollout

    torch.manual_seed(23)
    model = HeteroFlowActorCritic(32, arch="r3_hetero")

    # 1. 即便输入激活放大 100 倍，actor_u_norm 仍保持 u 处于单位尺度且几乎无 tanh 饱和单元
    hf_scaled = 100.0 * torch.randn(4, 32)
    hp_scaled = 100.0 * torch.randn(4, 32)
    scores, u = model.score_paths(hf_scaled, hp_scaled)
    sat_ratio = float(((1.0 - torch.tanh(u).pow(2)) < 0.01).to(torch.float32).mean())
    assert scores.shape == (4,)
    assert float(u.abs().mean()) < 2.0
    assert sat_ratio < 0.05

    # 2. 验证 _batched_actor_logprobs_and_entropy 与逐样本 masked_distribution 数值严格等价
    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 15.0,
            "horizon_s": None,
        }
    )
    env = RoutingEnv(cfg, geom, traf)
    t_cfg = TrainConfig(
        rollout_steps=6,
        updates=1,
        epochs=1,
        hidden_dim=32,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
        skip_forced_actor_samples=False,
    )
    rollout = collect_rollout(env, model, 6, t_cfg, random.Random(5))
    flat_samples = [s for step_samples in rollout.flow_samples for s in step_samples]
    assert flat_samples
    batch_lp, batch_ent = _batched_actor_logprobs_and_entropy(model, flat_samples, chunk_size=4)
    ref_lps, ref_ents = [], []
    for s in flat_samples:
        d = model.masked_distribution(s.graph, s.flow_index, s.mask)
        ref_lps.append(d.log_prob(torch.tensor(s.action_index)))
        ref_ents.append(d.entropy())
    torch.testing.assert_close(batch_lp, torch.stack(ref_lps), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch_ent, torch.stack(ref_ents), atol=1e-5, rtol=1e-5)

    # 3. 验证 train_multi_d_branch 输出三项饱和度与敏感度诊断指标
    _, g2_sum = train_multi_d_branch(
        "sat_log_smoke",
        replicas_per_d=1,
        updates=2,
        rollout_steps=6,
        epochs=1,
        hidden_dim=16,
        output_dir=tmp_path / "sat_log_smoke",
    )
    last = g2_sum["last_update"]
    for key in ("actor_tanh_mean_abs_u", "actor_tanh_sat_ratio", "a_first_d_sensitivity"):
        assert key in last
        assert math.isfinite(last[key]) and last[key] >= 0.0
    assert 0.0 <= last["actor_tanh_sat_ratio"] <= 1.0


def _build_synthetic_graph(
    num_flows: int,
    edges_terms: list[tuple[int, int]],
    path_specs: list[tuple[int, list[int]]],
    *,
    term_features: torch.Tensor | None = None,
    edge_features: torch.Tensor | None = None,
    flow_features: torch.Tensor | None = None,
    flow_perm: list[int] | None = None,
    edge_perm: list[int] | None = None,
    term_perm: list[int] | None = None,
):
    """构造用于确定性核验计数、去重、消融隔离、置换不变性与高并发稳定性的合成异构图。"""
    from leo_routing.learning.graph import (
        HETERO_EDGE_DIM,
        HETERO_FLOW_DIM,
        HETERO_GLOBAL_DIM,
        HETERO_PATH_DIM,
        HETERO_PATH_EDGE_DIM,
        HETERO_TERMINAL_DIM,
        HeteroGraphInput,
    )

    num_edges = len(edges_terms)
    num_terms = max(max(t0, t1) for t0, t1 in edges_terms) + 1
    x_flow = (
        flow_features.clone()
        if flow_features is not None
        else torch.ones((num_flows, HETERO_FLOW_DIM), dtype=torch.float32) * 0.25
    )
    x_edge = (
        edge_features.clone()
        if edge_features is not None
        else torch.ones((num_edges, HETERO_EDGE_DIM), dtype=torch.float32) * 0.15
    )
    x_term = (
        term_features.clone()
        if term_features is not None
        else torch.ones((num_terms, HETERO_TERMINAL_DIM), dtype=torch.float32) * 0.10
    )

    f_old_to_new = {old: old for old in range(num_flows)}
    if flow_perm is not None:
        # flow_perm[new_idx] = old_idx
        f_old_to_new = {old: new for new, old in enumerate(flow_perm)}
        x_flow = x_flow[flow_perm]
    e_old_to_new = {old: old for old in range(num_edges)}
    if edge_perm is not None:
        e_old_to_new = {old: new for new, old in enumerate(edge_perm)}
        x_edge = x_edge[edge_perm]
        edges_terms = [edges_terms[old] for old in edge_perm]
    t_old_to_new = {old: old for old in range(num_terms)}
    if term_perm is not None:
        t_old_to_new = {old: new for new, old in enumerate(term_perm)}
        x_term = x_term[term_perm]

    edge_terminal_idx = torch.tensor(
        [[t_old_to_new[t0], t_old_to_new[t1]] for t0, t1 in edges_terms],
        dtype=torch.long,
    )

    path_owner_flow: list[int] = []
    path_action_slot: list[int] = []
    path_rows: list[list[float]] = []
    pe_path_idx: list[int] = []
    pe_edge_idx: list[int] = []
    pe_demand_idx: list[int] = []
    pe_feat_rows: list[list[float]] = []
    demand_flow_idx: list[int] = []
    demand_edge_idx: list[int] = []
    demand_map: dict[tuple[int, int], int] = {}

    flow_slot_cnt = [1] * num_flows
    for p_idx, (old_f, old_edge_list) in enumerate(path_specs):
        new_f = f_old_to_new[old_f]
        path_owner_flow.append(new_f)
        path_action_slot.append(flow_slot_cnt[new_f])
        flow_slot_cnt[new_f] += 1
        hops = len(old_edge_list)
        path_rows.append([hops / 10.0] + [0.1] * (HETERO_PATH_DIM - 1))
        for pos, old_e in enumerate(old_edge_list):
            new_e = e_old_to_new[old_e]
            d_key = (new_f, new_e)
            d_idx = demand_map.get(d_key)
            if d_idx is None:
                d_idx = len(demand_flow_idx)
                demand_map[d_key] = d_idx
                demand_flow_idx.append(new_f)
                demand_edge_idx.append(new_e)
            pe_path_idx.append(p_idx)
            pe_edge_idx.append(new_e)
            pe_demand_idx.append(d_idx)
            pe_feat_rows.append(
                [pos / hops, (pos + 1) / hops, 1.0 / hops, float(pos == 0 or pos == hops - 1)]
            )

    action_lists = tuple(
        (Action.keep(),) + tuple(Action.route(()) for _ in range(cnt - 1))
        for cnt in flow_slot_cnt
    )
    return HeteroGraphInput(
        flow_features=x_flow,
        path_features=torch.tensor(path_rows, dtype=torch.float32),
        edge_features=x_edge,
        terminal_features=x_term,
        global_features=torch.zeros((HETERO_GLOBAL_DIM,), dtype=torch.float32),
        flow_ids=tuple(range(num_flows)),
        actions=action_lists,
        path_owner_flow=torch.tensor(path_owner_flow, dtype=torch.long),
        path_action_slot=torch.tensor(path_action_slot, dtype=torch.long),
        pe_path_idx=torch.tensor(pe_path_idx, dtype=torch.long),
        pe_edge_idx=torch.tensor(pe_edge_idx, dtype=torch.long),
        pe_demand_idx=torch.tensor(pe_demand_idx, dtype=torch.long),
        pe_features=torch.tensor(pe_feat_rows, dtype=torch.float32),
        demand_flow_idx=torch.tensor(demand_flow_idx, dtype=torch.long),
        demand_edge_idx=torch.tensor(demand_edge_idx, dtype=torch.long),
        edge_terminal_idx=edge_terminal_idx,
        flow_counts=(num_flows, num_flows, 0),
        has_cancel=(False,) * num_flows,
    )


def test_cardinality_counts_dedup_ablation_and_invariance():
    """验证去重对数计数在竞争规模区分、多路径/跨端去重、零邻居、消融隔离、置换不变与高并发下的正确性。"""
    from leo_routing.experiment.gate2 import _batched_actor_logprobs_and_entropy
    from leo_routing.learning.graph import HETERO_EDGE_DIM, HETERO_FLOW_DIM, HETERO_TERMINAL_DIM
    from leo_routing.learning.hetero_model import _distinct_port_competitor_counts
    from leo_routing.learning.trainer import FlowSample

    # 1. 确定性计数断言：零邻居、多异向边同流去重与跨两端点去重
    g_zero = _build_synthetic_graph(1, [(0, 1)], [(0, [0])])
    n_zero = _distinct_port_competitor_counts(
        g_zero.demand_flow_idx, g_zero.demand_edge_idx, g_zero.edge_terminal_idx, 1, 2
    )
    assert float(n_zero[0, 0]) == 0.0

    # 流 0 经两条候选路径多次覆盖边 0=(0,1)；流 1 经终端 0 的两条异向边 e1=(0,2), e2=(0,3)
    # 且同时经终端 1 的异向边 e3=(1,4) 构成 3 条有效消息条目，但独立竞争流计数严格为 1.0
    g_dup = _build_synthetic_graph(
        2,
        [(0, 1), (0, 2), (0, 3), (1, 4), (4, 5)],
        [(0, [0]), (0, [0, 4]), (1, [1]), (1, [2]), (1, [3])],
    )
    n_dup = _distinct_port_competitor_counts(
        g_dup.demand_flow_idx, g_dup.demand_edge_idx, g_dup.edge_terminal_idx, 2, 6
    )
    d0 = int(
        ((g_dup.demand_flow_idx == 0) & (g_dup.demand_edge_idx == 0)).nonzero(as_tuple=True)[0][0]
    )
    assert float(n_dup[d0, 0]) == 1.0

    # 2. 1 流 vs 9 条特征完全相同的竞争流：确定性计数与受控权重传播验证
    def _make_k_competitor_graph(k_comp: int, *, share_mode: bool = False):
        # 边 0 为 (0, 1)，被流 0 使用；竞争模式中每条竞争流各占一条连向终端 0 的异向边
        edges = [(0, 1)] + [(0, i + 2) for i in range(k_comp)]
        paths = [(0, [0])]
        for g_idx in range(1, k_comp + 1):
            paths.append((g_idx, [0] if share_mode else [g_idx]))
        return _build_synthetic_graph(1 + k_comp, edges, paths)

    g_1 = _make_k_competitor_graph(1)
    g_9 = _make_k_competitor_graph(9)
    n_1 = _distinct_port_competitor_counts(
        g_1.demand_flow_idx, g_1.demand_edge_idx, g_1.edge_terminal_idx, 2, g_1.terminal_features.shape[0]
    )
    n_9 = _distinct_port_competitor_counts(
        g_9.demand_flow_idx, g_9.demand_edge_idx, g_9.edge_terminal_idx, 10, g_9.terminal_features.shape[0]
    )
    assert float(n_1[0, 0]) == 1.0
    assert float(n_9[0, 0]) == 9.0

    # 固定 phi_r 与 phi_p 权重使得既有非退化基底偏置、又只通过末尾对数计数列注入方向差
    model_ctrl = HeteroFlowActorCritic(8, arch="r3_hetero")
    with torch.no_grad():
        for p in model_ctrl.actor_encoder.phi_r.parameters():
            p.zero_()
        model_ctrl.actor_encoder.phi_r[0].bias.copy_(
            torch.tensor([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0])
        )
        model_ctrl.actor_encoder.phi_r[0].weight[:, -1] = torch.tensor(
            [0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
        )
        model_ctrl.actor_encoder.phi_r[2].weight.copy_(torch.eye(8))
        for p in model_ctrl.actor_encoder.phi_p.parameters():
            p.zero_()
        model_ctrl.actor_encoder.phi_p[0].weight[:, 2 * 8 :].copy_(torch.eye(8))
        model_ctrl.actor_encoder.phi_p[2].weight.copy_(torch.eye(8))

        # 若把对数计数列清零，因各竞争流完全一致、均值 m^port 相等，1 与 9 流输出必须完全相同
        saved_last2 = model_ctrl.actor_encoder.phi_r[0].weight[:, -2:].clone()
        model_ctrl.actor_encoder.phi_r[0].weight[:, -2:].zero_()
        _, hp1_zero, _ = model_ctrl.actor_encoder.encode(g_1)
        _, hp9_zero, _ = model_ctrl.actor_encoder.encode(g_9)
        torch.testing.assert_close(hp1_zero[0], hp9_zero[0], atol=1e-6, rtol=1e-6)

        # 恢复对数计数列后，验证 h_path 与按 log1p(n_port) 手算期望值严格一致，且显著区分 1 流与 9 流
        model_ctrl.actor_encoder.phi_r[0].weight[:, -2:].copy_(saved_last2)
        hf1_cnt, hp1_cnt, _ = model_ctrl.actor_encoder.encode(g_1)
        hf9_cnt, hp9_cnt, _ = model_ctrl.actor_encoder.encode(g_9)
        assert float((hp9_cnt[0] - hp1_cnt[0]).abs().max()) > 0.1
        torch.testing.assert_close(hf1_cnt[0], hf9_cnt[0], atol=1e-6, rtol=1e-6)
        enc = model_ctrl.actor_encoder
        h0_0 = enc.norm_path_init(enc.path_init(g_1.path_features[0]))
        for n_val, hp_obs in ((1.0, hp1_cnt[0]), (9.0, hp9_cnt[0])):
            r_raw = enc.phi_r[0].bias + math.log1p(n_val) * enc.phi_r[0].weight[:, -1]
            e_ctx = enc.norm_edge_ctx(r_raw)
            expected_hp = enc.norm_path(h0_0 + enc.phi_p[2](torch.nn.functional.leaky_relu(e_ctx, 0.1)))
            torch.testing.assert_close(hp_obs, expected_hp, atol=1e-5, rtol=1e-5)

        s1, _ = model_ctrl.score_paths(hf1_cnt[0:1], hp1_cnt[0:1])
        s9, _ = model_ctrl.score_paths(hf9_cnt[0:1], hp9_cnt[0:1])
        assert abs(float(s9[0] - s1[0])) > 1e-3

    # 3. 严格消融隔离：保持流 0 的 x_e, x_t、另一通路与掩码完全固定
    m_wo_port = HeteroFlowActorCritic(16, arch="r3_hetero", ablate_port=True)
    m_wo_share = HeteroFlowActorCritic(16, arch="r3_hetero", ablate_share=True)
    with torch.no_grad():
        torch.testing.assert_close(
            m_wo_port.actor_encoder.encode(g_1)[1][0],
            m_wo_port.actor_encoder.encode(g_9)[1][0],
            atol=1e-6,
            rtol=1e-6,
        )
        gs_1 = _make_k_competitor_graph(1, share_mode=True)
        gs_5 = _make_k_competitor_graph(5, share_mode=True)
        torch.testing.assert_close(
            m_wo_share.actor_encoder.encode(gs_1)[1][0],
            m_wo_share.actor_encoder.encode(gs_5)[1][0],
            atol=1e-6,
            rtol=1e-6,
        )

    # 4. 张量行重排（随重排搬运原有特征，不改变物理槽位编码）置换不变性
    rng_f = torch.Generator().manual_seed(99)
    f_feat = torch.rand((4, HETERO_FLOW_DIM), generator=rng_f)
    e_feat = torch.rand((4, HETERO_EDGE_DIM), generator=rng_f)
    t_feat = torch.rand((5, HETERO_TERMINAL_DIM), generator=rng_f)
    base_edges = [(0, 1), (0, 2), (1, 3), (2, 4)]
    base_paths = [(0, [0, 2]), (1, [1]), (2, [2, 3]), (3, [0])]
    g_orig = _build_synthetic_graph(
        4, base_edges, base_paths, flow_features=f_feat, edge_features=e_feat, term_features=t_feat
    )
    f_perm = [2, 0, 3, 1]
    e_perm = [3, 1, 0, 2]
    t_perm = [4, 2, 0, 3, 1]
    g_perm = _build_synthetic_graph(
        4,
        base_edges,
        base_paths,
        flow_features=f_feat,
        edge_features=e_feat,
        term_features=t_feat,
        flow_perm=f_perm,
        edge_perm=e_perm,
        term_perm=t_perm,
    )
    torch.manual_seed(77)
    m_inv = HeteroFlowActorCritic(16, arch="r3_hetero")
    with torch.no_grad():
        hf_o, hp_o, _ = m_inv.actor_encoder.encode(g_orig)
        hf_p, hp_p, _ = m_inv.actor_encoder.encode(g_perm)
    torch.testing.assert_close(hf_o[f_perm], hf_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hp_o, hp_p, atol=1e-5, rtol=1e-5)

    # 5. 30 流热点端口高并发稳定性与不连通超图合批一致性
    g_hot30 = _make_k_competitor_graph(30)
    mask_hot = torch.tensor([True, True], dtype=torch.bool)
    with torch.no_grad():
        hf_hot, hp_hot, _ = m_inv.actor_encoder.encode(g_hot30)
        assert torch.isfinite(hf_hot).all() and torch.isfinite(hp_hot).all()
        _, u_hot = m_inv.score_paths(hf_hot[0:1], hp_hot[0:1])
        sat_hot = float(((1.0 - torch.tanh(u_hot).pow(2)) < 0.01).to(torch.float32).mean())
        assert sat_hot < 0.05

        samples = [
            FlowSample(
                flow_id=0,
                graph=g_1,
                flow_index=0,
                mask=mask_hot,
                action_index=1,
                old_log_prob=0.0,
            ),
            FlowSample(
                flow_id=0,
                graph=g_hot30,
                flow_index=0,
                mask=mask_hot,
                action_index=1,
                old_log_prob=0.0,
            ),
        ]
        lp_b, ent_b = _batched_actor_logprobs_and_entropy(m_inv, samples, chunk_size=2)
        lp_r = torch.stack(
            [
                m_inv.masked_distribution(s.graph, 0, mask_hot).log_prob(torch.tensor(1))
                for s in samples
            ]
        )
        ent_r = torch.stack(
            [m_inv.masked_distribution(s.graph, 0, mask_hot).entropy() for s in samples]
        )
        torch.testing.assert_close(lp_b, lp_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ent_b, ent_r, atol=1e-5, rtol=1e-5)


def test_phi_r_checkpoint_migration_and_real_checkpoint_equivalence(tmp_path):
    """验证无对数计数的 R3 phi_r 检查点迁移（含 Actor/Critic 及真实 Gate 2 检查点）保持前向概率严格不变。"""
    from dataclasses import asdict
    from leo_routing.learning.graph import HETERO_EDGE_DIM

    # 1. 合成检查点：Actor 与 Critic 的 phi_r 均末尾补零且不影响 R2 模型
    torch.manual_seed(31)
    ref = HeteroFlowActorCritic(16, arch="r3_hetero")
    with torch.no_grad():
        ref.actor_encoder.phi_r[0].weight[:, -2:].zero_()
        ref.critic_encoder.phi_r[0].weight[:, -2:].zero_()
    old_cols = HETERO_EDGE_DIM + 2 * 16
    old_state = {k: v.clone() for k, v in ref.state_dict().items()}
    for key in ("actor_encoder.phi_r.0.weight", "critic_encoder.phi_r.0.weight"):
        old_state[key] = old_state[key][:, :old_cols]
        assert old_state[key].shape == (16, old_cols)

    ckpt = tmp_path / "r3_no_counts.pt"
    t_cfg = TrainConfig(
        rollout_steps=2, updates=1, epochs=1, hidden_dim=16, order_mode="random", arch="r3_hetero"
    )
    torch.save({"model_state": old_state, "config": asdict(t_cfg), "allow_rejection": False}, ckpt)
    loaded = load_policy(ckpt)
    assert loaded.model.actor_encoder.phi_r[0].weight.shape == (16, old_cols + 2)
    assert loaded.model.critic_encoder.phi_r[0].weight.shape == (16, old_cols + 2)

    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "primary_pat_s": 2.0, "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env = RoutingEnv(cfg, geom, traf)
    snap = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
    g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    mask = torch.tensor([True, True, True])
    with torch.no_grad():
        torch.testing.assert_close(loaded.model.value(g), ref.value(g), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            loaded.model.masked_distribution(g, 0, mask).probs,
            ref.masked_distribution(g, 0, mask).probs,
            atol=1e-6,
            rtol=1e-6,
        )

    # 2. 真实 5 种子 Gate 2 检查点迁移一致性（对比原始记录的 CSV 概率）
    real_ckpt = Path("outputs/gate2_multiseed_ln_20261130/hetero_full/seed_7/checkpoint.pt")
    real_csv = Path("outputs/gate2_multiseed_ln_20261130/multiseed_flip_curve.csv")
    if real_ckpt.exists() and real_csv.exists():
        import csv

        expected: dict[float, float] = {}
        with real_csv.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["branch"] == "hetero_full" and int(row["seed"]) == 7:
                    expected[float(row["d_s"])] = float(row["p_a_detour_a_first"])
        real_loaded = load_policy(real_ckpt)
        for d_val in (1.0, 5.0):
            c_i, g_i, t_i, _ = make_two_flow_contention_scenario(
                parameters={
                    "mode": "contention",
                    "primary_pat_s": 2.0,
                    "delta_s": 2.0,
                    "hold_q_s": 6.0,
                    "backup_d_s": d_val,
                    "repeat_interval_s": None,
                }
            )
            e_i = RoutingEnv(c_i, g_i, t_i)
            s_i = btrdr_candidate_snapshot(e_i.observe(), processing_s=c_i.relay_processing_s)
            hg_i = build_hetero_graph(s_i, allow_cancel=True, use_lookahead=True)
            idx_a = hg_i.flow_ids.index(0)
            m_a = torch.tensor(
                [e_i.preview_action(s_i, 0, opt) is not None for opt in hg_i.actions[idx_a]],
                dtype=torch.bool,
            )
            with torch.no_grad():
                probs_a = real_loaded.model.masked_distribution(hg_i, idx_a, m_a).probs
            from leo_routing.experiment.gate2 import _EDGE_A_BAK

            det_slot = next(
                i
                for i, opt in enumerate(hg_i.actions[idx_a])
                if opt.path and _EDGE_A_BAK in opt.path
            )
            assert float(probs_a[det_slot]) == pytest.approx(expected[d_val], abs=1e-5)


def test_gate2_r2_attention_batched_equiv_and_smoke(tmp_path):
    """验证 Gate 2 对 r2_attention（Attn-MAPPO）的合批前向等价性、冒烟训练与翻转评估流程。"""
    from leo_routing.experiment.gate2 import (
        _batched_actor_logprobs_and_entropy,
        _batched_critic_values,
        evaluate_flip_curve,
        train_multi_d_branch,
    )
    from leo_routing.learning.trainer import collect_rollout

    torch.manual_seed(41)
    model = HeteroFlowActorCritic(16, arch="r2_attention")
    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 15.0,
            "horizon_s": None,
        }
    )
    env = RoutingEnv(cfg, geom, traf)
    t_cfg = TrainConfig(
        rollout_steps=6,
        updates=1,
        epochs=1,
        hidden_dim=16,
        order_mode="random",
        arch="r2_attention",
        btrdr_candidates=True,
    )
    rollout = collect_rollout(env, model, 6, t_cfg, random.Random(9))
    flat_samples = [s for step_samples in rollout.flow_samples for s in step_samples]
    assert rollout.graphs and flat_samples

    with torch.no_grad():
        b_vals = _batched_critic_values(model, rollout.graphs, chunk_size=3)
        r_vals = torch.stack([model.value(g) for g in rollout.graphs])
        torch.testing.assert_close(b_vals, r_vals, atol=1e-5, rtol=1e-5)

        b_lp, b_ent = _batched_actor_logprobs_and_entropy(model, flat_samples, chunk_size=3)
        r_lp, r_ent = [], []
        for s in flat_samples:
            d = model.masked_distribution(s.graph, s.flow_index, s.mask)
            r_lp.append(d.log_prob(torch.tensor(s.action_index)))
            r_ent.append(d.entropy())
        torch.testing.assert_close(b_lp, torch.stack(r_lp), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_ent, torch.stack(r_ent), atol=1e-5, rtol=1e-5)

    trained, summary = train_multi_d_branch(
        "smoke_attn",
        arch="r2_attention",
        replicas_per_d=1,
        updates=2,
        rollout_steps=6,
        epochs=1,
        hidden_dim=16,
        output_dir=tmp_path / "attn_smoke",
    )
    assert summary["arch"] == "r2_attention"
    assert trained.arch == "r2_attention"
    last = summary["last_update"]
    for key in ("actor_tanh_mean_abs_u", "actor_tanh_sat_ratio", "a_first_d_sensitivity"):
        assert math.isfinite(last[key]) and last[key] >= 0.0
    curve = evaluate_flip_curve(trained, random_seeds=(11, 13))
    assert all(row["invalid_random"] == 0 for row in curve)


def test_p0_1_observability_held_demands_infeasible_filter_and_lookahead_gate():
    """验证 P0-1 持有需求入图、非法候选消息隔离、局部子图等价性与 E5b 无前瞻因果边界。"""
    from leo_routing.core.candidates import expected_reservation_s
    from leo_routing.learning.graph import (
        HETERO_DEMAND_DIM,
        HETERO_EDGE_DIM,
        HETERO_FLOW_DIM,
        HETERO_PATH_DIM,
        HETERO_TERMINAL_DIM,
        RoundGraphCache,
        _is_snapshot_route_feasible,
        _resolve_occupancy,
    )
    from leo_routing.learning.hetero_model import build_actor_critic, extract_local_actor_subgraph

    # 1. 背景在服流占用 e_a0 锁死终端 (0,0)，验证持有需求入图、释放时间与非法候选屏蔽
    e_bak = Edge(0, 1, 3, 1)
    e_a0 = Edge(0, 0, 1, 0)
    e_locked = Edge(0, 0, 5, 0)  # 与 e_a0 共用终端 (0, 0)
    e_tail = Edge(3, 0, 5, 1)

    class _P01Geom:
        nodes = (0, 1, 3, 5)
        edges = (e_bak, e_a0, e_locked, e_tail)
        ground_nodes = frozenset()

        def available(self, edge, time):
            return True

        def lifetime(self, edge, time, horizon):
            return float(horizon)

        def distance(self, edge, time):
            return 300_000.0

        def next_event(self, time):
            return time + 10.0

        def phase(self, time):
            return 0.0

        def pat_duration(self, edge, default):
            return 2.0

    # 流 10 在 e_a0 在服传 20s（占终端 (0,0)）；流 0 候选有 (e_locked, e_tail)（因终端冲突非法）与 (e_bak,)（合法）
    cfg = EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, lookahead=30.0, allow_rejection=False)
    flows = [
        Flow(10, 0, 1, 0.0, 20.0, 20.0, 1.0),
        Flow(0, 0, 3, 0.0, 4.0, 4.0, 1.0),
    ]
    env = RoutingEnv(cfg, _P01Geom(), ScriptedTraffic(flows))
    env.step({10: Action.route((e_a0,)), 0: Action.keep()}, order=(10, 0))
    env.step({10: Action.keep(), 0: Action.keep()}, order=(10, 0))
    snap = env.observe()
    snap.candidates = {10: [], 0: [(e_locked, e_tail), (e_bak,)]}

    occ, term_idx = _resolve_occupancy(snap)
    for fid_chk, f_chk in snap.flows.items():
        for cand in snap.candidates[fid_chk]:
            assert _is_snapshot_route_feasible(snap, f_chk, cand, occ, term_idx) == env.can_preview_action(
                snap, fid_chk, Action.route(cand)
            )

    g_p01 = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
    assert g_p01.flow_features.shape[1] == HETERO_FLOW_DIM
    assert g_p01.path_features.shape[1] == HETERO_PATH_DIM
    assert g_p01.edge_features.shape[1] == HETERO_EDGE_DIM
    assert g_p01.terminal_features.shape[1] == HETERO_TERMINAL_DIM
    assert g_p01.demand_features is not None and g_p01.demand_features.shape[1] == HETERO_DEMAND_DIM

    # 流 10 无候选但仍因 service_path=(e_a0,) 保留在 demand 图中并带有 >0 释放时间
    idx_f10 = g_p01.flow_ids.index(10)
    idx_f0 = g_p01.flow_ids.index(0)
    d_f10_mask = g_p01.demand_flow_idx == idx_f10
    assert int(d_f10_mask.sum()) == 1
    assert float(g_p01.demand_features[d_f10_mask][0, 0]) == pytest.approx(1.0)
    assert float(g_p01.demand_features[d_f10_mask][0, 3]) > math.log1p(15.0)
    # 流 0 的第 0 条候选路径（非法）应标记 is_feasible=0，且其独有边 e_locked / e_tail 不应进入 demand；同时流级受阻解锁等待摘要大于 0
    p0_idx = (g_p01.path_owner_flow == idx_f0).nonzero(as_tuple=True)[0]
    assert float(g_p01.path_features[p0_idx[0], 14]) == 0.0
    assert float(g_p01.path_features[p0_idx[1], 14]) == 1.0
    assert float(g_p01.path_features[p0_idx[1], 17]) == 1.0  # 唯一可行路径
    assert int(g_p01.pe_path_idx.numel()) == 1  # 仅合法的 (e_bak,) 产生 pe 条目
    assert float(g_p01.flow_features[idx_f0, 18]) > math.log1p(15.0)

    # 修改流 10 剩余数据量（释放时间变化），核验流 10 的需求边特征与流 0 受阻解锁等待时间同步单调更新
    snap_short = deepcopy(snap)
    snap_short.flows[10].remaining_data = 0.5
    g_short = build_hetero_graph(snap_short, allow_cancel=True, use_lookahead=True)
    assert float(g_short.demand_features[g_short.demand_flow_idx == idx_f10][0, 3]) < float(
        g_p01.demand_features[d_f10_mask][0, 3]
    )
    assert float(g_short.flow_features[idx_f0, 18]) < float(g_p01.flow_features[idx_f0, 18])

    # 验证提取的局部子图与全图在有持有需求、无候选背景流下前向分布严格等价
    torch.manual_seed(17)
    model = build_actor_critic("r3_hetero", 16).eval()
    mask_0 = torch.tensor([env.can_preview_action(snap, 0, o) for o in g_p01.actions[idx_f0]])
    with torch.no_grad():
        loc_g, loc_i = extract_local_actor_subgraph(g_p01, idx_f0)
        p_full = model.masked_distribution(g_p01, idx_f0, mask_0, _is_local=True).logits
        p_loc = model.masked_distribution(loc_g, loc_i, mask_0, _is_local=True).logits
    torch.testing.assert_close(p_full, p_loc, atol=1e-5, rtol=1e-5)

    # 验证 expected_reservation_s 与构图在 use_lookahead=False 下不读取 future_lifetime
    snap_a = deepcopy(snap)
    snap_b = deepcopy(snap)
    snap_b.future_lifetime[e_a0] = 1.0
    assert expected_reservation_s(snap_a, (e_a0,), 10.0, 20.0, use_lookahead=False) == pytest.approx(
        expected_reservation_s(snap_b, (e_a0,), 10.0, 20.0, use_lookahead=False)
    )
    ga_off = build_hetero_graph(snap_a, use_lookahead=False)
    gb_off = build_hetero_graph(snap_b, use_lookahead=False)
    torch.testing.assert_close(ga_off.flow_features, gb_off.flow_features)
    torch.testing.assert_close(ga_off.demand_features, gb_off.demand_features)


def test_p0_2_pooling_unified_head_local_and_batch_equivalence(tmp_path):
    """验证 P0-2 极值注意力池化、竞争感知 KEEP/CANCEL 统一头、局部子图/合批等价及 P0-1 检查点迁移。"""
    from dataclasses import asdict
    from leo_routing.learning.batching import _batched_actor_logprobs_and_entropy
    from leo_routing.learning.hetero_model import (
        _ExtremumAttnResidualPool,
        _scatter_mean,
        build_actor_critic,
        extract_local_actor_subgraph,
    )
    from leo_routing.learning.trainer import FlowSample, split_actor_critic_params
    from leo_routing.scenario.traffic import ScriptedTraffic

    # 1. 验证 _ExtremumAttnResidualPool：单元素精确退化为均值，多元素区分同均值不同极值，且置换不变
    torch.manual_seed(5)
    pool = _ExtremumAttnResidualPool(8).eval()
    v_single = torch.randn((3, 8))
    idx_single = torch.tensor([0, 1, 2], dtype=torch.long)
    torch.testing.assert_close(
        pool(v_single, idx_single, 3), _scatter_mean(v_single, idx_single, 3), atol=1e-6, rtol=1e-6
    )

    grp_easy = torch.tensor([[1.0] * 8, [9.0] * 8, [9.0] * 8, [9.0] * 8])  # 均值 7.0，含极值 1.0/9.0
    grp_hard = torch.tensor([[7.0] * 8, [7.0] * 8, [7.0] * 8, [7.0] * 8])  # 同均值 7.0，无低代价成员
    idx_4 = torch.zeros((4,), dtype=torch.long)
    out_easy = pool(grp_easy, idx_4, 1)
    out_hard = pool(grp_hard, idx_4, 1)
    assert float((out_easy - out_hard).abs().max()) > 1e-2

    perm = [2, 0, 3, 1]
    torch.testing.assert_close(pool(grp_easy[perm], idx_4, 1), out_easy, atol=1e-6, rtol=1e-6)

    # 2. 验证纯 [KEEP, CANCEL]（无 ROUTE 候选）时竞争消息仍驱动 CANCEL 概率，且开启前/后对比鲜明
    e_shared = Edge(0, 0, 1, 0)
    e_other = Edge(2, 0, 3, 0)

    class _CancelGeom:
        nodes = (0, 1, 2, 3)
        edges = (e_shared, e_other)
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
            return 2.0

    cfg = EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, lookahead=30.0, allow_rejection=False)
    env_kc = RoutingEnv(
        cfg,
        _CancelGeom(),
        ScriptedTraffic([Flow(0, 0, 1, 0.0, 10.0, 10.0, 1.0), Flow(1, 0, 1, 0.0, 5.0, 5.0, 1.0)]),
    )
    # 仅提交一次以进入在建 PAT 状态：流 0 拥有 target_path=(e_shared,)，允许 CANCEL
    env_kc.step({0: Action.route((e_shared,)), 1: Action.keep()}, order=(0, 1), until=0.5)
    snap_kc = env_kc.observe()
    snap_kc.candidates = {0: [], 1: [(e_shared,)]}
    g_kc = build_hetero_graph(snap_kc, allow_cancel=True, use_lookahead=True)
    idx_0 = g_kc.flow_ids.index(0)
    assert g_kc.actions[idx_0] == (Action.keep(), Action.cancel())
    mask_kc = torch.tensor([True, True], dtype=torch.bool)

    g_kc_pert = deepcopy(g_kc)
    idx_1 = g_kc_pert.flow_ids.index(1)
    g_kc_pert.flow_features[idx_1, 2] += 4.0

    torch.manual_seed(13)
    m_uni = build_actor_critic("r3_hetero", 16, enable_unified_head=True).eval()
    torch.manual_seed(13)
    m_nouni = build_actor_critic("r3_hetero", 16, enable_unified_head=False).eval()
    with torch.no_grad():
        p_uni_b = m_uni.masked_distribution(g_kc, idx_0, mask_kc, _is_local=True).probs[1]
        p_uni_p = m_uni.masked_distribution(g_kc_pert, idx_0, mask_kc, _is_local=True).probs[1]
        assert abs(float(p_uni_p - p_uni_b)) > 1e-4

        p_nouni_b = m_nouni.masked_distribution(g_kc, idx_0, mask_kc, _is_local=True).probs[1]
        p_nouni_p = m_nouni.masked_distribution(g_kc_pert, idx_0, mask_kc, _is_local=True).probs[1]
        assert abs(float(p_nouni_p - p_nouni_b)) < 1e-6

        loc_kc, loc_i_kc = extract_local_actor_subgraph(g_kc, idx_0)
        torch.testing.assert_close(
            m_uni.masked_distribution(g_kc, idx_0, mask_kc, _is_local=True).logits,
            m_uni.masked_distribution(loc_kc, loc_i_kc, mask_kc, _is_local=True).logits,
            atol=1e-5,
            rtol=1e-5,
        )

    # 3. 验证全开 P0-2 在多流竞争图上的参数拆分、局部子图等价、合批等价，以及旧 P0-1 检查点无损迁移
    actor_params, critic_params = split_actor_critic_params(m_uni)
    assert actor_params and critic_params

    _, geom_c, traf_c, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_c = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), geom_c, traf_c)
    snap_c = btrdr_candidate_snapshot(env_c.observe())
    g_c = build_hetero_graph(snap_c, allow_cancel=True, use_lookahead=True)
    mask_c = torch.tensor([env_c.can_preview_action(snap_c, 0, o) for o in g_c.actions[0]])

    with torch.no_grad():
        loc_c, loc_ci = extract_local_actor_subgraph(g_c, 0)
        torch.testing.assert_close(
            m_uni.masked_distribution(g_c, 0, mask_c, _is_local=True).logits,
            m_uni.masked_distribution(loc_c, loc_ci, mask_c, _is_local=True).logits,
            atol=1e-5,
            rtol=1e-5,
        )
        samples = [
            FlowSample(flow_id=0, graph=g_kc, flow_index=idx_0, mask=mask_kc, action_index=1, old_log_prob=0.0),
            FlowSample(flow_id=0, graph=g_c, flow_index=0, mask=mask_c, action_index=1, old_log_prob=0.0),
        ]
        lp_b, ent_b = _batched_actor_logprobs_and_entropy(m_uni, samples, chunk_size=2)
        lp_s = torch.stack(
            [
                m_uni.masked_distribution(s.graph, s.flow_index, s.mask, _is_local=True).log_prob(
                    torch.tensor(s.action_index)
                )
                for s in samples
            ]
        )
        ent_s = torch.stack(
            [m_uni.masked_distribution(s.graph, s.flow_index, s.mask, _is_local=True).entropy() for s in samples]
        )
        torch.testing.assert_close(lp_b, lp_s, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ent_b, ent_s, atol=1e-5, rtol=1e-5)

    # 4. 剥离全部 P0-2/P0-3 键构造 P0-1 检查点并加载，核验与关闭 P0-2/P0-3 的基准完全等价
    torch.manual_seed(23)
    ref_p01 = build_actor_critic(
        "r3_hetero",
        16,
        enable_alt_pool=False,
        enable_bottleneck_pool=False,
        enable_unified_head=False,
        enable_critic_comp_readout=False,
    ).eval()
    p02_only_tokens = (
        ".flow_pool_ext.",
        ".demand_pool_ext.",
        ".hop_pool_ext.",
        "actor_post_cand_pool.",
        "actor_keep_act_",
        "actor_cancel_act_",
        "actor_keep_ctx_head.",
        "actor_cancel_ctx_head.",
        "actor_keep_uni_scale",
        "actor_cancel_uni_scale",
        "critic_flow_self_head.",
        "critic_path_norm.",
        "critic_dem_norm.",
        "critic_flow_comp_head.",
    )
    p01_state = {
        k: v.clone()
        for k, v in ref_p01.state_dict().items()
        if not any(tok in k for tok in p02_only_tokens)
    }
    p01_ckpt = tmp_path / "p01_compat.pt"
    p01_cfg = TrainConfig(rollout_steps=2, updates=1, epochs=1, hidden_dim=16, arch="r3_hetero")
    torch.save({"model_state": p01_state, "config": asdict(p01_cfg), "allow_rejection": False}, p01_ckpt)
    loaded_p02 = load_policy(p01_ckpt)
    with torch.no_grad():
        torch.testing.assert_close(loaded_p02.model.value(g_c), ref_p01.value(g_c), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            loaded_p02.model.masked_distribution(g_c, 0, mask_c).probs,
            ref_p01.masked_distribution(g_c, 0, mask_c).probs,
            atol=1e-6,
            rtol=1e-6,
        )


def test_p0_3_critic_gradient_flow_competition_sensitivity_and_compat(tmp_path):
    """验证 P0-3 Critic 后端梯度打通、同特征竞争拓扑分辨、合批与稳态校准一致性及 P0-2 检查点兼容。"""
    from dataclasses import asdict
    from types import SimpleNamespace
    from leo_routing.learning.batching import _batched_critic_values
    from leo_routing.learning.graph import HETERO_EDGE_DIM, HETERO_FLOW_DIM, HETERO_TERMINAL_DIM
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import calibrate_critic_steady_state_bias
    from leo_routing.learning.trainer import split_actor_critic_params

    # 1. 构造含异向争用(m^port)与同边共享(m^share)的双场景图用于梯度审计
    _, geom_c, traf_c, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_c = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), geom_c, traf_c)
    snap_c = btrdr_candidate_snapshot(env_c.observe())
    g_c = build_hetero_graph(snap_c, allow_cancel=True, use_lookahead=True)

    _, geom_s, traf_s, _ = make_two_flow_contention_scenario(
        parameters={"mode": "share", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_s = RoutingEnv(EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False), geom_s, traf_s)
    snap_s = btrdr_candidate_snapshot(env_s.observe())
    g_s = build_hetero_graph(snap_s, allow_cancel=True, use_lookahead=True)

    torch.manual_seed(7)
    m_old = build_actor_critic("r3_hetero", 16, enable_critic_comp_readout=False)
    m_old.zero_grad()
    (m_old.value(g_c) + m_old.value(g_s)).backward()
    for mod_name in ("phi_z", "phi_d", "phi_s", "phi_c", "phi_r", "phi_p"):
        for p in getattr(m_old.critic_encoder, mod_name).parameters():
            assert p.grad is None or float(p.grad.abs().max()) == 0.0

    torch.manual_seed(7)
    m_new = build_actor_critic("r3_hetero", 16, enable_critic_comp_readout=True)
    m_new.zero_grad()
    (m_new.value(g_c) + m_new.value(g_s)).backward()
    for mod_name in ("path_init", "edge_init", "phi_f", "phi_z", "phi_d", "phi_s", "phi_c", "phi_r", "phi_p"):
        norms = [float(p.grad.norm()) for p in getattr(m_new.critic_encoder, mod_name).parameters() if p.grad is not None]
        assert norms and any(n > 1e-8 for n in norms), f"Critic 编码器模块 {mod_name} 未获得有效梯度"
    self_norms = [float(p.grad.norm()) for p in m_new.critic_flow_self_head.parameters() if p.grad is not None]
    assert self_norms and any(n > 1e-8 for n in self_norms)
    comp_norms = [float(p.grad.norm()) for p in m_new.critic_flow_comp_head.parameters() if p.grad is not None]
    assert comp_norms and any(n > 1e-8 for n in comp_norms)

    # 2. 同节点/路径/边特征，仅 edge_terminal_idx 是否产生同端竞争不同：检验 Critic 拓扑竞争分辨力
    rng_g = torch.Generator().manual_seed(11)
    f_feat = torch.rand((2, HETERO_FLOW_DIM), generator=rng_g)
    e_feat = torch.rand((2, HETERO_EDGE_DIM), generator=rng_g)
    t_feat = torch.rand((4, HETERO_TERMINAL_DIM), generator=rng_g)
    g_disjoint = _build_synthetic_graph(
        2, [(0, 1), (2, 3)], [(0, [0]), (1, [1])],
        flow_features=f_feat, edge_features=e_feat, term_features=t_feat,
    )
    g_contend = _build_synthetic_graph(
        2, [(0, 1), (0, 2)], [(0, [0]), (1, [1])],
        flow_features=f_feat, edge_features=e_feat, term_features=t_feat,
    )
    m_old.eval()
    m_new.eval()
    with torch.no_grad():
        assert abs(float(m_old.value(g_contend) - m_old.value(g_disjoint))) < 1e-6
        assert abs(float(m_new.value(g_contend) - m_new.value(g_disjoint))) > 1e-4

        # 3. 合批 Critic 前向与单图 value() 严格一致，且支持跨无路径/多路径图混合合批
        snap_empty = deepcopy(snap_c)
        snap_empty.candidates = {0: [], 1: []}
        g_empty = build_hetero_graph(snap_empty, allow_cancel=True, use_lookahead=True)
        batch_graphs = [g_c, g_empty, g_contend, g_disjoint]
        v_batch = _batched_critic_values(m_new, batch_graphs, chunk_size=2)
        v_single = torch.stack([m_new.value(g) for g in batch_graphs])
        torch.testing.assert_close(v_batch, v_single, atol=1e-5, rtol=1e-5)

        # 4. calibrate_critic_steady_state_bias 精确平移总价值
        fake_rollouts = [
            SimpleNamespace(
                rewards=[-10.0, -10.0],
                durations=[1.0, 1.0],
                values=[float(m_new.value(g_c)), float(m_new.value(g_contend))],
                bootstrap_value=float(m_new.value(g_disjoint)),
            )
        ]
        cal = calibrate_critic_steady_state_bias(m_new, fake_rollouts, discount_rate=0.01)
        assert cal is not None
        assert float(m_new.value(g_c)) == pytest.approx(fake_rollouts[0].values[0], abs=1e-4)
        assert float(m_new.value(g_contend)) == pytest.approx(fake_rollouts[0].values[1], abs=1e-4)

    # 5. 参数拆分归类检查 & P0-2 检查点向 P0-3 无损迁移
    actor_p, critic_p = split_actor_critic_params(m_new)
    assert actor_p and critic_p

    torch.manual_seed(41)
    ref_p02 = build_actor_critic("r3_hetero", 16, enable_critic_comp_readout=False).eval()
    p03_only_tokens = (
        "critic_flow_self_head.",
        "critic_path_norm.",
        "critic_dem_norm.",
        "critic_flow_comp_head.",
    )
    p02_state = {
        k: v.clone()
        for k, v in ref_p02.state_dict().items()
        if not any(tok in k for tok in p03_only_tokens)
    }
    p02_ckpt = tmp_path / "p02_compat.pt"
    p02_cfg = TrainConfig(rollout_steps=2, updates=1, epochs=1, hidden_dim=16, arch="r3_hetero")
    torch.save({"model_state": p02_state, "config": asdict(p02_cfg), "allow_rejection": False}, p02_ckpt)
    loaded_p03 = load_policy(p02_ckpt)
    with torch.no_grad():
        torch.testing.assert_close(loaded_p03.model.value(g_c), ref_p02.value(g_c), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(loaded_p03.model.value(g_contend), ref_p02.value(g_contend), atol=1e-6, rtol=1e-6)


def test_p1_physical_time_gae_invariance_and_event_warmup_diagnostics(tmp_path):
    """验证 P1 物理时间 GAE 心跳插值不变性、事件级 Critic 预热门控与物理时间诊断日志字段。"""
    import json
    import math
    from pathlib import Path
    from leo_routing.learning.parallel import train_parallel_mappo
    from leo_routing.learning.rollout import continuous_time_gae

    # 1. 验证连续物理时间 GAE 在插入零惩罚、严格一致性的中间心跳节点时对 adv[0] 保持严格不变，
    #    而旧版逐事件折扣 gae_lambda=0.95 会因步数增加引入显著漂移
    r_base = torch.tensor([-2.0, -3.0], dtype=torch.float32)
    v_base = torch.tensor([-10.0, -12.0], dtype=torch.float32)
    dt_base = torch.tensor([0.5, 0.5], dtype=torch.float32)
    beta = 0.01
    v_boot = -11.0
    v_mid = math.exp(-beta * 0.3) * (-12.0)

    r_split = torch.tensor([-2.0, 0.0, -3.0], dtype=torch.float32)
    v_split = torch.tensor([-10.0, v_mid, -12.0], dtype=torch.float32)
    dt_split = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)

    adv_phys_base, _ = continuous_time_gae(
        r_base, v_base, dt_base, v_boot, discount_rate=beta, gae_lambda=0.95, gae_decay_rate=0.05
    )
    adv_phys_split, _ = continuous_time_gae(
        r_split, v_split, dt_split, v_boot, discount_rate=beta, gae_lambda=0.95, gae_decay_rate=0.05
    )
    assert abs(float(adv_phys_base[0] - adv_phys_split[0])) < 1e-6

    adv_evt_base, _ = continuous_time_gae(
        r_base, v_base, dt_base, v_boot, discount_rate=beta, gae_lambda=0.95, gae_decay_rate=None
    )
    adv_evt_split, _ = continuous_time_gae(
        r_split, v_split, dt_split, v_boot, discount_rate=beta, gae_lambda=0.95, gae_decay_rate=None
    )
    assert abs(float(adv_evt_base[0] - adv_evt_split[0])) > 0.05

    # 2. 端到端并行 MAPPO：物理时间 Rollout + critic_warmup_events + actor_equal_active_event_weight
    raw_cfg = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    tr_dict = dict(raw_cfg["training"])
    tr_dict.update(
        rollout_steps=32,
        rollout_physical_seconds=6.0,
        rollout_event_cap=64,
        gae_decay_rate=0.05,
        critic_warmup_updates=0,
        critic_warmup_events=8,
        actor_equal_active_event_weight=True,
        train_event_budget=24,
        updates=10,
        hidden_dim=16,
        device="cpu",
    )
    cfg = TrainConfig(**tr_dict)
    out_dir = tmp_path / "p1_parallel_diag"
    train_parallel_mappo(raw_cfg, cfg, out_dir, num_workers=2, show_progress=False)

    rows = [
        json.loads(line)
        for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 2
    assert any(not row["actor_updated"] for row in rows)
    assert any(row["actor_updated"] for row in rows)
    for row in rows:
        used_before = int(row["steps"]) - int(row["batch_total_events"])
        assert row["actor_updated"] is (used_before >= 8)
        assert row["gae_mode"] == "physical"
        assert row["gae_effective_tau_s"] == pytest.approx(1.0 / (0.01 + 0.05), rel=1e-6)
        assert row["actor_equal_active_event_weight"] is True
        assert row["worker_physical_s_mean"] > 0.0
        assert row["active_flows"] >= 0
        assert "mean_active_flows_per_active_event" in row


def test_cpp_r3_actor_infer_equivalence_and_cache_invalidation():
    """校验 C++17 R3 Actor 推理在全开关组合、空图边界与权重热更新下的数值精确等价性（< 1e-5）。"""
    import itertools
    import os
    from leo_routing.core.models import Action, ActionKind
    from leo_routing.learning.graph import (
        HETERO_DEMAND_DIM,
        HETERO_EDGE_DIM,
        HETERO_FLOW_DIM,
        HETERO_GLOBAL_DIM,
        HETERO_PATH_DIM,
        HETERO_PATH_EDGE_DIM,
        HETERO_TERMINAL_DIM,
        HeteroGraphInput,
    )
    from leo_routing.learning.hetero_model import HeteroFlowActorCritic, has_cpp_r3_actor

    if not has_cpp_r3_actor():
        pytest.skip("r3_actor_infer C++17 extension not built in this environment")

    def _build_synth_graph(seed: int, *, empty_demands: bool = False, empty_paths: bool = False) -> HeteroGraphInput:
        gen = torch.Generator().manual_seed(seed)
        num_flows = 6
        num_edges = 9
        num_terms = 8
        num_paths = 0 if empty_paths else 14
        num_demands = 0 if empty_demands else 12
        edge_terms = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [0, 3], [2, 5]],
            dtype=torch.long,
        )
        x_flow = torch.randn((num_flows, HETERO_FLOW_DIM), generator=gen, dtype=torch.float32)
        x_path = torch.randn((num_paths, HETERO_PATH_DIM), generator=gen, dtype=torch.float32)
        if num_paths > 0:
            x_path[:, 14] = torch.where(
                torch.rand((num_paths,), generator=gen) > 0.25,
                torch.ones((num_paths,)),
                torch.zeros((num_paths,)),
            )
            # 保证每个流至少有多个路径及部分单路径，覆盖单/多组极值池化分支
            owner_flow = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4, 4, 5, 5][:num_paths], dtype=torch.long)
            path_slot = torch.arange(2, 2 + num_paths, dtype=torch.long)
        else:
            owner_flow = torch.zeros((0,), dtype=torch.long)
            path_slot = torch.zeros((0,), dtype=torch.long)
        x_edge = torch.randn((num_edges, HETERO_EDGE_DIM), generator=gen, dtype=torch.float32)
        x_term = torch.randn((num_terms, HETERO_TERMINAL_DIM), generator=gen, dtype=torch.float32)
        if num_demands > 0:
            d_flow = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5], dtype=torch.long)
            d_edge = torch.tensor([0, 1, 7, 1, 2, 3, 0, 8, 2, 5, 4, 6], dtype=torch.long)
            x_dem = torch.zeros((num_demands, HETERO_DEMAND_DIM), dtype=torch.float32)
            x_dem[:6, 0] = 1.0
            x_dem[3:9, 1] = 1.0
            x_dem[:, 2:] = torch.randn((num_demands, HETERO_DEMAND_DIM - 2), generator=gen, dtype=torch.float32)
        else:
            d_flow = torch.zeros((0,), dtype=torch.long)
            d_edge = torch.zeros((0,), dtype=torch.long)
            x_dem = torch.zeros((0, HETERO_DEMAND_DIM), dtype=torch.float32)

        if num_paths > 0 and num_demands > 0:
            pe_path = torch.tensor([0, 0, 1, 2, 3, 4, 6, 7, 8, 10, 12, 13], dtype=torch.long)
            pe_demand = torch.tensor([0, 1, 2, 0, 3, 4, 6, 7, 6, 8, 10, 11], dtype=torch.long)
            pe_edge = d_edge[pe_demand]
            pe_feat = torch.randn((pe_path.shape[0], HETERO_PATH_EDGE_DIM), generator=gen, dtype=torch.float32)
        else:
            pe_path = torch.zeros((0,), dtype=torch.long)
            pe_edge = torch.zeros((0,), dtype=torch.long)
            pe_demand = torch.zeros((0,), dtype=torch.long)
            pe_feat = torch.zeros((0, HETERO_PATH_EDGE_DIM), dtype=torch.float32)

        return HeteroGraphInput(
            flow_features=x_flow,
            path_features=x_path,
            edge_features=x_edge,
            terminal_features=x_term,
            global_features=torch.zeros((HETERO_GLOBAL_DIM,), dtype=torch.float32),
            flow_ids=tuple(range(1, num_flows + 1)),
            actions=tuple((Action(ActionKind.KEEP),) * (2 + int((owner_flow == f).sum())) for f in range(num_flows)),
            path_owner_flow=owner_flow,
            path_action_slot=path_slot,
            pe_path_idx=pe_path,
            pe_edge_idx=pe_edge,
            pe_demand_idx=pe_demand,
            pe_features=pe_feat,
            demand_flow_idx=d_flow,
            demand_edge_idx=d_edge,
            edge_terminal_idx=edge_terms,
            flow_counts=torch.zeros((3,), dtype=torch.float32),
            has_cancel=(True, False, True, False, True, False),
            demand_features=x_dem,
        )

    def _torch_logits(model: HeteroFlowActorCritic, g: HeteroGraphInput, fid: int, mask: torch.Tensor, **kw) -> torch.Tensor:
        prev = os.environ.get("LEO_DISABLE_CPP_ACTOR")
        os.environ["LEO_DISABLE_CPP_ACTOR"] = "1"
        try:
            with torch.no_grad():
                return model.masked_distribution(g, fid, mask, **kw).logits
        finally:
            if prev is None:
                os.environ.pop("LEO_DISABLE_CPP_ACTOR", None)
            else:
                os.environ["LEO_DISABLE_CPP_ACTOR"] = prev

    g_std = _build_synth_graph(101)
    g_no_dem = _build_synth_graph(102, empty_demands=True)
    g_no_path = _build_synth_graph(103, empty_paths=True)

    # 1. 遍历全部 32 组 R3 结构开关组合及两档 hidden_dim，同时核验局部子图与全图直入路径
    max_diff = 0.0
    for h_dim in (16, 64):
        combos = (
            list(itertools.product((False, True), repeat=5))
            if h_dim == 16
            else [(False, False, True, True, True), (True, True, False, False, False)]
        )
        for ab_s, ab_p, alt_p, bot_p, uni_h in combos:
            torch.manual_seed(77 + h_dim)
            model = HeteroFlowActorCritic(
                h_dim,
                arch="r3_hetero",
                ablate_share=ab_s,
                ablate_port=ab_p,
                enable_alt_pool=alt_p,
                enable_bottleneck_pool=bot_p,
                enable_unified_head=uni_h,
            )
            model.eval()
            for g in (g_std, g_no_dem, g_no_path):
                for fid in (0, 1, 2):  # 覆盖 has_cancel=True/False 及单路径流
                    n_acts = 1 + (1 if g.has_cancel[fid] else 0) + int((g.path_owner_flow == fid).sum())
                    mask = torch.ones((n_acts,), dtype=torch.bool)
                    for is_loc in (False, True):
                        with torch.no_grad():
                            l_cpp = model.masked_distribution(g, fid, mask, _is_local=is_loc).logits
                        l_pt = _torch_logits(model, g, fid, mask, _is_local=is_loc)
                        diff = float((l_cpp - l_pt).abs().max().item())
                        max_diff = max(max_diff, diff)
                        assert diff < 1e-5, f"mismatch diff={diff} for h={h_dim}, flags={(ab_s, ab_p, alt_p, bot_p, uni_h)}"

    # 2. 校验 load_state_dict 与原位张量修改（mul_）立即使 C++ 权重缓存失效
    torch.manual_seed(99)
    m_cache = HeteroFlowActorCritic(32, arch="r3_hetero")
    m_cache.eval()
    mask0 = torch.ones((1 + 1 + 3,), dtype=torch.bool)
    with torch.no_grad():
        _ = m_cache.masked_distribution(g_std, 0, mask0, _is_local=True)

    # load_state_dict 切换权重后重测
    new_sd = {k: (v * 0.63 + 0.05 if v.ndim >= 1 else v * 0.5) for k, v in m_cache.state_dict().items()}
    m_cache.load_state_dict(new_sd)
    with torch.no_grad():
        l_cpp_sd = m_cache.masked_distribution(g_std, 0, mask0, _is_local=True).logits
    l_pt_sd = _torch_logits(m_cache, g_std, 0, mask0, _is_local=True)
    assert float((l_cpp_sd - l_pt_sd).abs().max().item()) < 1e-5

    # 原位缩放 Actor 权重后无需调用 load_state_dict 也必须自动感知版本号变更
    with torch.no_grad():
        m_cache.actor_score.weight.mul_(0.37)
        l_cpp_inp = m_cache.masked_distribution(g_std, 0, mask0, _is_local=True).logits
    l_pt_inp = _torch_logits(m_cache, g_std, 0, mask0, _is_local=True)
    assert float((l_cpp_inp - l_pt_inp).abs().max().item()) < 1e-5
    assert max_diff < 1e-5


def test_option2_pat_fast_edge_hash_and_graph_equivalence():
    """校验 Edge 缓存哈希/序列化、C++17 FOU-PAT 数值精度（<1e-11）以及增量构图写时复制不变性。"""
    import json
    import os
    import pickle
    from pathlib import Path
    from leo_routing.core.candidates import btrdr_candidate_snapshot, path_readiness_features
    from leo_routing.core.models import Edge
    from leo_routing.core.pat import (
        ConditionalRemCDF,
        PATDescriptor,
        has_cpp_pat,
        joint_max_mean_and_quantile,
    )
    from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph
    from leo_routing.learning.parallel import build_env_from_raw

    # 1. Edge slots + 缓存哈希 / endpoints / pickle 序列化验证
    e1 = Edge(0, 1, 2, 3)
    e2 = Edge(0, 1, 2, 3)
    e3 = Edge(1, 0, 2, 1)
    assert e1 == e2 and hash(e1) == hash(e2) and e1 < e3
    assert e1.endpoints == ((0, 1), (2, 3))
    e1_unp = pickle.loads(pickle.dumps(e1))
    assert e1_unp == e1 and hash(e1_unp) == hash(e1) and e1_unp.endpoints == e1.endpoints

    # 2. RoundGraphCache 增量流持有释放 + COW 与全量 build_hetero_graph 严格一致验证
    raw_cfg = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    env = build_env_from_raw(7, raw_cfg)
    snap = env.observe()
    for _ in range(4):
        snap = env.step({}).snapshot
    snap = btrdr_candidate_snapshot(snap, max_paths=8, max_hops=8, use_lookahead=True)

    rc = RoundGraphCache(snap)
    rc_eval_cache: dict = {}
    base_g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, readiness_cache=rc_eval_cache, round_cache=rc)
    base_flow_snapshot = base_g.flow_features.clone()
    flow_ids = list(base_g.flow_ids)
    assert len(flow_ids) >= 2

    # 先执行一次 build_substep_graph 验证后续 COW 不会污染该返回张量，再依次执行动作推进并比对全量构图
    sub0 = rc.build_substep_graph(snap, allow_cancel=True, use_lookahead=True, readiness_cache=rc_eval_cache)
    sub0_flow_ref = sub0.flow_features.clone()
    cur_snap = snap
    from dataclasses import replace as dc_replace
    for f_idx, fid in enumerate(flow_ids[:-1]):
        opts = rc.cur_actions[f_idx]
        flags = env.can_preview_actions(cur_snap, fid, opts)
        legal = [o for o, ok in zip(opts, flags) if ok]
        act = legal[-1] if len(legal) > 1 else legal[0]
        next_snap = env.preview_action(cur_snap, fid, act)
        rc.advance(cur_snap, next_snap, fid)
        if fid in next_snap.candidates:
            nc = dict(next_snap.candidates)
            del nc[fid]
            next_snap = dc_replace(next_snap, candidates=nc)
        cur_snap = next_snap
    # 检查既有引用张量未被 COW 污染
    assert torch.equal(base_g.flow_features, base_flow_snapshot)
    assert torch.equal(sub0.flow_features, sub0_flow_ref)

    # 比对末流子步全图、局部子图与完全重新构建的全图在特征张量上严格一致
    last_idx = len(flow_ids) - 1
    loc_g, loc_i = rc.build_local_substep_graph(cur_snap, last_idx, allow_cancel=True, use_lookahead=True, readiness_cache=rc_eval_cache)
    sub_g = rc.build_substep_graph(cur_snap, allow_cancel=True, use_lookahead=True, readiness_cache=rc_eval_cache)
    fresh_g = build_hetero_graph(cur_snap, allow_cancel=True, use_lookahead=True)
    assert float((loc_g.flow_features[loc_i] - sub_g.flow_features[last_idx]).abs().max().item()) < 1e-6
    assert float((sub_g.flow_features[last_idx] - fresh_g.flow_features[last_idx]).abs().max().item()) < 1e-6
    assert float((sub_g.edge_features - fresh_g.edge_features).abs().max().item()) < 1e-6
    assert float((sub_g.terminal_features - fresh_g.terminal_features).abs().max().item()) < 1e-6

    # 3. C++17 pat_fast 与纯 Python 数值严格等价（< 1e-11）
    if not has_cpp_pat():
        pytest.skip("pat_fast C++17 extension not built in this environment")

    d_fast = PATDescriptor(scan_success_prob=0.65, scan_fail_s=0.45, max_scans=5, grid_points=10, fou_sigma_rad=1e-4)
    d_slow = PATDescriptor(scan_success_prob=0.32, scan_fail_s=0.80, max_scans=8, grid_points=10, fou_sigma_rad=2e-4)
    cdfs_le9 = [
        d_fast.conditional_rem_cdf(0.1),
        ConditionalRemCDF.deterministic(0.35),
        d_slow.conditional_rem_cdf(0.95),
        d_fast.conditional_rem_cdf(0.0),
    ]
    cdfs_gt9 = cdfs_le9 * 3  # 12 跳（触发 bisect_subinterval=True 分支）
    for cdfs in (cdfs_le9, cdfs_gt9):
        for q in (0.0, 0.5, 0.9, 1.0):
            cpp_m, cpp_q = joint_max_mean_and_quantile(cdfs, q)
            os.environ["LEO_DISABLE_CPP_PAT"] = "1"
            try:
                py_m, py_q = joint_max_mean_and_quantile(cdfs, q)
            finally:
                os.environ.pop("LEO_DISABLE_CPP_PAT", None)
            assert abs(cpp_m - py_m) < 1e-11
            assert abs(cpp_q - py_q) < 1e-11

    # 校验 path_readiness_features（含 edge_cdf_cache 与 zero-prob 截断分支）
    sample_paths = [p for paths in snap.candidates.values() for p in paths if p][:6]
    edge_cache: dict = {}
    for p in sample_paths:
        for use_la in (True, False):
            res_cpp = path_readiness_features(snap, p, use_lookahead=use_la, edge_cdf_cache=edge_cache)
            os.environ["LEO_DISABLE_CPP_PAT"] = "1"
            try:
                res_py = path_readiness_features(snap, p, use_lookahead=use_la)
            finally:
                os.environ.pop("LEO_DISABLE_CPP_PAT", None)
            for key in ("min_lifetime_s", "ready_prob", "expected_ready_s", "p90_ready_s"):
                assert abs(res_cpp[key] - res_py[key]) < 1e-11


def test_option3_cpp_graph_and_actor_equivalence():
    """校验方案 3A+3B：C++17 整轮构图、局部子图切片及 4 行分块推理与纯 Python/PyTorch 严格等价。"""
    import json
    import os
    from dataclasses import replace as dc_replace
    from pathlib import Path
    from leo_routing.core.candidates import btrdr_candidate_snapshot
    from leo_routing.learning.graph import (
        RoundGraphCache,
        build_hetero_graph,
        has_cpp_graph,
    )
    from leo_routing.learning.parallel import build_env_from_raw

    if not has_cpp_graph():
        pytest.skip("graph_fast C++17 extension not built in this environment")

    raw_cfg = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    env = build_env_from_raw(11, raw_cfg)
    snap = env.observe()
    for _ in range(5):
        snap = env.step({}).snapshot
    snap = btrdr_candidate_snapshot(snap, max_paths=8, max_hops=8, use_lookahead=True)

    # 1. 验证 build_round_graph_cpp（use_lookahead x compact_edges x 有/无 RoundGraphCache）严格一致
    for use_la in (True, False):
        for compact in (False, True):
            rc_cpp = RoundGraphCache(snap)
            g_cpp = build_hetero_graph(
                snap, allow_cancel=True, use_lookahead=use_la, compact_edges=compact, round_cache=rc_cpp
            )
            os.environ["LEO_DISABLE_CPP_GRAPH"] = "1"
            try:
                rc_py = RoundGraphCache(snap)
                g_py = build_hetero_graph(
                    snap, allow_cancel=True, use_lookahead=use_la, compact_edges=compact, round_cache=rc_py
                )
            finally:
                os.environ.pop("LEO_DISABLE_CPP_GRAPH", None)

            assert g_cpp.flow_ids == g_py.flow_ids
            assert g_cpp.actions == g_py.actions
            assert g_cpp.has_cancel == g_py.has_cancel
            assert g_cpp.flow_counts == g_py.flow_counts
            for attr in (
                "path_owner_flow", "path_action_slot", "pe_path_idx", "pe_edge_idx",
                "pe_demand_idx", "demand_flow_idx", "demand_edge_idx", "edge_terminal_idx",
            ):
                assert torch.equal(getattr(g_cpp, attr), getattr(g_py, attr)), attr
            for attr in (
                "flow_features", "path_features", "edge_features", "terminal_features",
                "global_features", "pe_features", "demand_features",
            ):
                diff = float((getattr(g_cpp, attr) - getattr(g_py, attr)).abs().max().item()) if getattr(g_cpp, attr).numel() else 0.0
                assert diff <= 1e-5, (attr, diff)

            # 推进流后检验 build_local_substep_graph（C++ slice_local_substep_cpp vs PyTorch）
            cur_snap = snap
            for f_idx, fid in enumerate(g_cpp.flow_ids[:-1]):
                opts = rc_cpp.cur_actions[f_idx]
                flags = env.can_preview_actions(cur_snap, fid, opts)
                legal = [o for o, ok in zip(opts, flags) if ok]
                act = legal[-1] if len(legal) > 1 else legal[0]
                next_snap = env.preview_action(cur_snap, fid, act)
                rc_cpp.advance(cur_snap, next_snap, fid)
                rc_py.advance(cur_snap, next_snap, fid)
                if fid in next_snap.candidates:
                    nc = dict(next_snap.candidates)
                    del nc[fid]
                    next_snap = dc_replace(next_snap, candidates=nc)
                cur_snap = next_snap

            target_idx = len(g_cpp.flow_ids) - 1
            loc_cpp, li_cpp = rc_cpp.build_local_substep_graph(
                cur_snap, target_idx, allow_cancel=True, use_lookahead=use_la, compact_edges=compact
            )
            os.environ["LEO_DISABLE_CPP_GRAPH"] = "1"
            try:
                loc_py, li_py = rc_py.build_local_substep_graph(
                    cur_snap, target_idx, allow_cancel=True, use_lookahead=use_la, compact_edges=compact
                )
            finally:
                os.environ.pop("LEO_DISABLE_CPP_GRAPH", None)

            assert li_cpp == li_py
            assert loc_cpp.flow_ids == loc_py.flow_ids
            assert loc_cpp.actions == loc_py.actions
            assert loc_cpp.has_cancel == loc_py.has_cancel
            for attr in (
                "path_owner_flow", "path_action_slot", "pe_path_idx", "pe_edge_idx",
                "pe_demand_idx", "demand_flow_idx", "demand_edge_idx", "edge_terminal_idx",
            ):
                assert torch.equal(getattr(loc_cpp, attr), getattr(loc_py, attr)), attr
            for attr in (
                "flow_features", "path_features", "edge_features", "terminal_features",
                "pe_features", "demand_features",
            ):
                t_c = getattr(loc_cpp, attr)
                diff = float((t_c - getattr(loc_py, attr)).abs().max().item()) if t_c.numel() else 0.0
                assert diff <= 1e-6, (attr, diff)

    # 2. 孤立空需求流快路径（len(cpp_out) == 1）一致性验证
    rc_iso = RoundGraphCache(snap)
    _ = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, round_cache=rc_iso)
    # 模拟 0 号流已全部动作完毕（无活跃需求且无未决路径）
    rc_iso.advance(snap, snap, rc_iso.base.flow_ids[0])
    iso_cpp, iso_i_cpp = rc_iso.build_local_substep_graph(snap, 0, allow_cancel=True, use_lookahead=True)
    os.environ["LEO_DISABLE_CPP_GRAPH"] = "1"
    try:
        iso_py, iso_i_py = rc_iso.build_local_substep_graph(snap, 0, allow_cancel=True, use_lookahead=True)
    finally:
        os.environ.pop("LEO_DISABLE_CPP_GRAPH", None)
    assert iso_i_cpp == iso_i_py == 0
    assert iso_cpp.flow_ids == iso_py.flow_ids
    assert torch.equal(iso_cpp.flow_features, iso_py.flow_features)
    assert iso_cpp.path_features.shape == iso_py.path_features.shape == (0, iso_py.path_features.shape[1])










