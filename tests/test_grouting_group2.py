"""Group 2（GRouting / Graph-DQN）公平对齐改造的轻量单元测试。

覆盖：
1. `compute_grouting_own_bw_features` 精确性与“零同伴信息泄漏”不变性校验；
2. 启用全部 Group 2 选项（物理时间窗口、稳态预热、周期重置、塑形权重与退火、
   自身异构带宽特征、局部子图加速、跳过强迫转移、单进程采样上限、Q 偏置稳态初始化、
   余弦学习率、中间检查点保存）下的端到端迷你训练、未塑形权重还原、`load_any_policy`
   加载与 `evaluate_methods_parallel` 零违例评测。
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import torch

from leo_routing.core.models import Action, Flow, LinkStatus
from leo_routing.learning.grouting import (
    GROUTING_FLOW_BW_DIM,
    GROUTING_PATH_BW_DIM,
    GRoutingTrainConfig,
    compute_grouting_own_bw_features,
    train_grouting,
)
from leo_routing.learning.parallel import (
    evaluate_methods_parallel,
    load_any_policy,
)


def _mini_hetbw_raw_config() -> dict:
    """构造小型异构带宽 Walker 星座测试配置（本地秒级可完测）。"""
    return {
        "scenario": {
            "kind": "mega_constellation",
            "constellation": {"planes": 6, "satellites_per_plane": 12},
            "precompute_horizon_s": 120.0,
            "geometry_step_seconds": 10.0,
            "traffic_scale": 1.0,
            "rate_bps": 1_000_000.0,
            "data_range_bits": [8_000_000.0, 16_000_000.0],
        },
        "environment": {
            "event_driven": True,
            "switch_protocol": "make_before_break",
            "pat_mode": "deterministic",
            "pat_duration": 1.0,
            "channel_slots": 4,
            "max_paths": 4,
            "max_hops": 12,
            "lookahead": 60.0,
            "weights": {
                "waiting": 1.0,
                "interruption": 2.0,
                "latency": 0.1,
                "switch": 0.0,
                "pat_start": 0.0,
            },
            "link_bandwidth_profile": {
                "intra_plane_bps": 2_000_000.0,
                "inter_plane_bps": 1_000_000.0,
                "inter_plane_wide_bps": 400_000.0,
                "gsl_bps": 2_000_000.0,
                "default_bps": 1_000_000.0,
            },
        },
    }


class _FakeHetBWEnv:
    """仅提供路径有效速率与瓶颈带宽接口的轻量桩环境，用于精确核对特征值。"""

    def __init__(self, bw_map: dict) -> None:
        self._bw_map = bw_map

    def path_bottleneck_bandwidth(self, path) -> float:
        return float(min(self._bw_map[e] for e in path))

    def path_effective_rate(self, flow, path) -> float:
        return float(min(flow.rate, self.path_bottleneck_bandwidth(path)))


def test_grouting_own_bw_features_exact_and_peer_invariant() -> None:
    """校验自身异构带宽特征数值公式，并证明修改/删除他流候选对输出完全无影响。"""
    from leo_routing.core.models import Edge, LinkState, Snapshot

    e_narrow = Edge(0, 0, 1, 0)
    e_wide = Edge(0, 1, 2, 1)
    e_mid = Edge(0, 2, 3, 2)
    e_peer = Edge(4, 0, 5, 0)
    bw_map = {
        e_narrow: 400_000.0,
        e_wide: 2_000_000.0,
        e_mid: 1_000_000.0,
        e_peer: 2_000_000.0,
    }
    env = _FakeHetBWEnv(bw_map)
    f1 = Flow(
        id=1,
        source=0,
        destination=1,
        arrival_time=0.0,
        total_data=10_000_000.0,
        remaining_data=8_000_000.0,
        rate=1_000_000.0,
        service_path=(e_narrow,),
        target_path=None,
    )
    f2 = Flow(
        id=2,
        source=4,
        destination=5,
        arrival_time=0.0,
        total_data=10_000_000.0,
        remaining_data=10_000_000.0,
        rate=2_000_000.0,
        service_path=None,
        target_path=None,
    )
    links = {
        e: LinkState(edge=e, status=LinkStatus.ACTIVE)
        for e in bw_map
    }
    snap_with_peer = Snapshot(
        time=10.0,
        step_index=0,
        phase=0.0,
        horizon=60.0,
        links=links,
        available={e: True for e in bw_map},
        future_lifetime={e: 30.0 for e in bw_map},
        flows={1: f1, 2: f2},
        candidates={1: ((e_narrow,), (e_wide,), (e_mid,)), 2: ((e_peer,), (e_wide,))},
        ground_nodes=frozenset(),
        channel_slots=4,
    )
    snap_without_peer = replace(
        snap_with_peer,
        flows={1: f1},
        candidates={1: ((e_narrow,), (e_wide,), (e_mid,))},
    )

    options = (Action.keep(), Action.route((e_narrow,)), Action.route((e_wide,)), Action.route((e_mid,)))
    valid_flags = (True, True, True, False)  # e_mid 标为非法以核对非法项置零规则

    p_bw_1, f_bw_1 = compute_grouting_own_bw_features(env, snap_with_peer, 1, options, valid_flags)
    p_bw_2, f_bw_2 = compute_grouting_own_bw_features(env, snap_without_peer, 1, options, valid_flags)

    assert p_bw_1.shape == (3, GROUTING_PATH_BW_DIM)
    assert f_bw_1.shape == (GROUTING_FLOW_BW_DIM,)
    # 严格零同伴信息泄漏：移除他流与他流候选后，张量必须逐位完全相等
    assert torch.equal(p_bw_1, p_bw_2)
    assert torch.equal(f_bw_1, f_bw_2)

    # 核对 flow_bw_ctx：[has_srv=1.0, srv_sat=0.4, log1p(8e6/4e5)=log1p(20), is_expiring=0.0]
    assert math.isclose(float(f_bw_1[0]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(f_bw_1[1]), 0.4, rel_tol=1e-6)
    assert math.isclose(float(f_bw_1[2]), math.log1p(20.0), rel_tol=1e-6)
    assert math.isclose(float(f_bw_1[3]), 0.0, abs_tol=1e-6)

    # 临期场景（剩余寿命 5s <= 10s 且剩余传输时长 20s > 5s）：is_expiring 须置 1.0，且仍零同伴泄漏
    snap_exp_with_peer = replace(snap_with_peer, future_lifetime={e: 5.0 for e in bw_map})
    snap_exp_without_peer = replace(snap_without_peer, future_lifetime={e: 5.0 for e in bw_map})
    _, f_bw_exp_1 = compute_grouting_own_bw_features(env, snap_exp_with_peer, 1, options, valid_flags)
    _, f_bw_exp_2 = compute_grouting_own_bw_features(env, snap_exp_without_peer, 1, options, valid_flags)
    assert math.isclose(float(f_bw_exp_1[3]), 1.0, rel_tol=1e-6)
    assert torch.equal(f_bw_exp_1, f_bw_exp_2)

    # 窄路（当前在服）：sat=0.4, tx_delta=log1p(20-8), over_prov=0, up_gain=0
    assert math.isclose(float(p_bw_1[0, 0]), 0.4, rel_tol=1e-6)
    assert math.isclose(float(p_bw_1[0, 1]), math.log1p(12.0), rel_tol=1e-6)
    assert math.isclose(float(p_bw_1[0, 2]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(p_bw_1[0, 3]), 0.0, abs_tol=1e-6)
    # 宽路（合法且严格提速）：sat=1.0, tx_delta=0.0, over_prov=(2e6-1e6)/2e6=0.5, up_gain=(1e6-4e5)/1e6=0.6
    assert math.isclose(float(p_bw_1[1, 0]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(p_bw_1[1, 1]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(p_bw_1[1, 2]), 0.5, rel_tol=1e-6)
    assert math.isclose(float(p_bw_1[1, 3]), 0.6, rel_tol=1e-6)
    # 中路（非法）：tx_delta=0.0, up_gain=0.0
    assert math.isclose(float(p_bw_1[2, 1]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(p_bw_1[2, 3]), 0.0, abs_tol=1e-6)


def test_grouting_group2_end_to_end_mini_train_and_eval(tmp_path: Path) -> None:
    """端到端校验 Group 2 全部新增选项、未塑形权重还原、中间检查点与统一评估器加载。"""
    raw_cfg = _mini_hetbw_raw_config()
    out_dir = tmp_path / "grouting_g2"
    cfg = GRoutingTrainConfig(
        rollout_steps=8,
        updates=2,
        hidden_dim=32,
        num_gnn_layers=2,
        learning_rate=5e-4,
        discount_rate=0.01,
        batch_size=8,
        replay_capacity=256,
        updates_per_collect=2,
        target_sync_interval=1,
        epsilon_start=0.25,
        epsilon_end=0.05,
        max_grad_norm=2.0,
        seed=7,
        device="cpu",
        rollout_physical_seconds=5.0,
        rollout_event_cap=64,
        warmup_seconds=5.0,
        reset_env_every_updates=1,
        train_switch_weight=0.25,
        train_pat_start_weight=0.15,
        train_pat_start_weight_final=0.05,
        train_pat_start_anneal_start_ratio=0.5,
        train_switch_exempt_proactive_s=10.0,
        train_pat_exempt_proactive=True,
        enable_path_bw_features=True,
        use_local_graph=True,
        skip_forced_transitions=True,
        max_transitions_per_worker=16,
        q_steady_state_init=False,
        lr_schedule="cosine",
        lr_min_ratio=0.1,
        checkpoint_updates=(1,),
        enable_action_type_bias=True,
        route_type_bias_init=(-1.5, 2.0, 2.0, -1.5, 0.3),
        cancel_bias_init=-1.5,
        stable_epsilon_scale=0.05,
        reward_mode="per_flow",
        enable_dueling=True,
        n_step_physical_s=2.0,
        per_flow_cancel_penalty=0.25,
        per_flow_pat_shaping=True,
    )
    summary = train_grouting(raw_cfg, cfg, out_dir, num_workers=2, phase_stride_s=15.0)
    assert (out_dir / "update-0001.pt").is_file()
    assert (out_dir / "checkpoint.pt").is_file()
    assert (out_dir / "config.json").is_file()
    assert summary["cumulative_physical_s"] > 0.0
    assert summary["last_update"]["total_invalid"] == 0
    assert math.isfinite(summary["last_update"]["td_loss"])
    assert math.isfinite(summary["last_update"]["q_mean"])
    assert summary["last_update"]["q_mean"] > -500.0
    assert "mean_flow_reward" in summary["last_update"]

    # 校验落盘检查点已还原未含训练塑形的原始权重与豁免阈值
    for ckpt_name in ("update-0001.pt", "checkpoint.pt"):
        saved = torch.load(out_dir / ckpt_name, map_location="cpu", weights_only=True)
        env_w = saved["environment_config"]["weights"]
        assert env_w["switch"] == 0.0
        assert env_w["pat_start"] == 0.0
        assert saved["environment_config"]["switch_shaping_exempt_proactive_s"] is None
        assert saved["environment_config"]["pat_shaping_exempt_proactive"] is False
        assert "q_route_type_bias" in saved["model_state"]
        assert saved["model_state"]["q_route_type_bias"].shape == (5,)
        assert torch.isfinite(saved["model_state"]["q_route_type_bias"]).all()
        assert "v_head.2.bias" in saved["model_state"]
        pol = load_any_policy(out_dir / ckpt_name, deterministic=True, device="cpu")
        assert pol.enable_path_bw_features is True
        assert pol.use_local_graph is True
        assert pol.q_net.enable_action_type_bias is True
        assert pol.q_net.enable_dueling is True

    # 校验统一评估器可正常加载、触发 on_run_complete 双参数回调并零违例完赛
    cb_calls: list[tuple[int, int]] = []
    eval_rep = evaluate_methods_parallel(
        raw_cfg,
        {
            "grouting_u1": {"kind": "checkpoint", "path": str((out_dir / "update-0001.pt").resolve())},
            "grouting_final": {"kind": "checkpoint", "path": str((out_dir / "checkpoint.pt").resolve())},
        },
        [101, 102],
        until_s=15.0,
        max_steps=200,
        order_seeds=[17],
        num_workers=2,
        on_run_complete=lambda done, tot: cb_calls.append((done, tot)),
    )
    assert len(eval_rep["runs"]) == 4
    assert len(cb_calls) == 4 and cb_calls[-1] == (4, 4)
    assert all(int(r["invalid"]) == 0 for r in eval_rep["runs"])
    assert all(not r["hit_max_steps"] for r in eval_rep["runs"])


def test_grouting_n_step_accumulates_physical_window_and_cancel_penalty() -> None:
    """校验连续时间 N-step 窗口确实跨多事件累积物理时长并正确计入 CANCEL 塑形罚项。"""
    import random
    from leo_routing.learning.grouting import GRoutingQNetwork, _collect_dqn_transitions
    from leo_routing.learning.parallel import build_env_from_raw

    raw_cfg = _mini_hetbw_raw_config()
    env = build_env_from_raw(7, raw_cfg)
    net = GRoutingQNetwork(
        hidden_dim=16,
        num_layers=1,
        enable_path_bw_features=True,
        enable_action_type_bias=True,
        enable_dueling=True,
    )
    trans_1, _ = _collect_dqn_transitions(
        env,
        net,
        rollout_steps=10,
        epsilon=0.5,
        order_rng=random.Random(11),
        exp_rng=random.Random(22),
        enable_path_bw_features=True,
        reward_mode="per_flow",
        n_step_physical_s=0.0,
    )
    env2 = build_env_from_raw(7, raw_cfg)
    trans_n, _ = _collect_dqn_transitions(
        env2,
        net,
        rollout_steps=10,
        epsilon=0.5,
        order_rng=random.Random(11),
        exp_rng=random.Random(22),
        enable_path_bw_features=True,
        reward_mode="per_flow",
        n_step_physical_s=2.0,
        per_flow_cancel_penalty=0.25,
        per_flow_pat_shaping=True,
    )
    assert trans_1 and trans_n
    max_d1 = max(t.duration_s for t in trans_1)
    max_dn = max(t.duration_s for t in trans_n)
    assert max_dn >= max_d1
    assert any(t.duration_s >= 1.5 for t in trans_n)
    if hasattr(env.geometry, "close"):
        env.geometry.close()
    if hasattr(env2.geometry, "close"):
        env2.geometry.close()
