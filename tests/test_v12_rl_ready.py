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
