"""论文 v12 Phase 3（1,584 星巨型星座、并行加速引擎与五方对比基线）综合测试集。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow, LinkStatus
from leo_routing.experiment.phase3 import run_train_method
from leo_routing.learning.dga_ies import (
    DGAIESTrainConfig,
    load_dga_ies_policy,
    train_dga_ies,
)
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.grouting import (
    GRoutingTrainConfig,
    load_grouting_policy,
    train_grouting,
)
from leo_routing.learning.hetero_model import (
    HeteroDualPathEncoder,
    HeteroFlowActorCritic,
    _scatter_sum,
)
from leo_routing.learning.parallel import (
    ParallelRolloutPool,
    evaluate_methods_parallel,
    train_parallel_mappo,
)
from leo_routing.learning.proto_order import (
    CentJointTrainConfig,
    ParallelArbTrainConfig,
    load_cent_joint_policy,
    load_parallel_arb_policy,
    train_cent_joint,
    train_parallel_arb,
)
from leo_routing.learning.trainer import TrainConfig
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.scenario.mega_constellation import make_mega_constellation
from leo_routing.scenario.traffic import ScriptedTraffic


def test_mega_constellation_1584_reachability_lifetime_and_zero_gsl_pat() -> None:
    """验证 1,584 星场景、24 枢纽全覆盖、36 热门 OD 全可达、O(1) 寿命查询及简化 GSL 零 PAT。"""
    default_env, geom, traffic, resolved = make_mega_constellation(
        seed=7,
        parameters={"precompute_horizon_s": 120.0, "traffic_scale": 1.0},
    )
    assert geom.n_sat == 1584
    assert len(geom.stations) == 24
    assert len(resolved["pairs"]) == 36
    assert len(geom.isl_edges) <= 11088
    assert geom.gsl_pat_duration == 0.0

    # 1. 所有 24 地面枢纽在多个代表性时间帧下均有可见卫星且仅连向卫星 4 号 GSL 端口
    for t in (0.0, 30.0, 90.0):
        vis = geom.visible_edges(t)
        gsl_by_gs = {}
        for e in vis:
            if e.j in geom.ground_nodes:
                assert e.k == 4
                assert e.m == e.i
                gsl_by_gs.setdefault(e.j, []).append(e)
        assert len(gsl_by_gs) == 24

    # 2. 验证 O(1) lifetime 查询与逐帧线性检查严格一致
    horizon = 120.0
    sample_isl = geom.visible_edges(0.0)[:15]
    for e in sample_isl:
        fast_life = geom.lifetime(e, 2.0, horizon)
        expected = 0.0
        cur_t = 2.0
        while cur_t < 2.0 + horizon and geom.available(e, cur_t):
            nxt = min(2.0 + horizon, geom.next_event(cur_t))
            expected += nxt - cur_t
            cur_t = nxt
        assert fast_life == pytest.approx(expected, abs=1e-6)

    # 3. 核验全部 36 组热门 OD 均可经 BTRDR 找到可达路径，且 GSL 在 FOU 模式下名义与实建链均为 0 s
    env = RoutingEnv(default_env, geom, traffic)
    for pair in resolved["pairs"]:
        src = geom.stations[1584 + 0].node_id  # dummy check replaced below via ids
        break
    # 直接通过 traffic.rates 的全部 36 对节点构造测试流核验可达性
    for idx, (src, dst) in enumerate(sorted(traffic.rates)):
        env.add_flow(Flow(10_000 + idx, src, dst, 0.0, 20_000_000.0, 20_000_000.0, 1_000_000.0))
    snap = btrdr_candidate_snapshot(
        env.observe(),
        processing_s=env.config.relay_processing_s,
        max_paths=8,
        use_lookahead=True,
        max_hops=24,
    )
    for fid in snap.flows:
        cands = snap.candidates[fid]
        assert len(cands) >= 1
        # 检查星地接入跳名义 PAT 严格为 0 且不带 FOU 描述符
        first_hop = cands[0][0]
        last_hop = cands[0][-1]
        assert snap.pat_duration_s[first_hop] == 0.0
        assert snap.pat_duration_s[last_hop] == 0.0
        assert first_hop not in snap.pat_descriptors
        assert last_hop not in snap.pat_descriptors


def test_sparse_ft_sum_exact_and_compact_graph_equivalence() -> None:
    """验证稀疏键 ft_sum 与稠密 reference 数值等价，且 compact_edges 保持 Actor 输出完全等价。"""
    torch.manual_seed(11)
    model = HeteroFlowActorCritic(hidden_dim=32, arch="r3_hetero")
    model.eval()

    default_env, geom, traffic, _ = make_mega_constellation(
        seed=9,
        parameters={
            "constellation": {"planes": 6, "satellites_per_plane": 12},
            "precompute_horizon_s": 60.0,
            "traffic_scale": 1.5,
        },
    )
    env = RoutingEnv(default_env, geom, traffic)
    policy = BTRDRRandPolicy(order_seed=17)
    snap = env.observe()
    for _ in range(12):
        snap = policy.step(env, snap).snapshot
    snap_cand = btrdr_candidate_snapshot(
        snap, processing_s=env.config.relay_processing_s, max_paths=8, max_hops=18
    )
    if not snap_cand.flows:
        pairs = sorted(traffic.rates)[:4]
        for k, (s, d) in enumerate(pairs):
            env.add_flow(Flow(5000 + k, s, d, env.time, 20e6, 20e6, 1e6))
        snap_cand = btrdr_candidate_snapshot(
            env.observe(), processing_s=env.config.relay_processing_s, max_paths=8, max_hops=18
        )

    g_full = build_hetero_graph(snap_cand, allow_cancel=True, use_lookahead=True, compact_edges=False)
    g_compact = build_hetero_graph(snap_cand, allow_cancel=True, use_lookahead=True, compact_edges=True)

    assert g_compact.edge_features.shape[0] < g_full.edge_features.shape[0]
    with torch.no_grad():
        hf_full, hp_full, _ = model.actor_encoder.encode(g_full)
        hf_cmp, hp_cmp, _ = model.actor_encoder.encode(g_compact)
    assert torch.allclose(hf_full, hf_cmp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hp_full, hp_cmp, atol=1e-5, rtol=1e-5)

    # 额外直接对比稀疏 ft_sum 与稠密 num_flows * num_terms 实现
    enc = model.actor_encoder
    device = torch.device("cpu")
    d_flow = g_compact.demand_flow_idx.to(device)
    d_edge = g_compact.demand_edge_idx.to(device)
    edge_terms = g_compact.edge_terminal_idx.to(device)
    n_f = g_compact.flow_features.shape[0]
    n_t = g_compact.terminal_features.shape[0]
    if d_flow.numel() > 0 and n_t > 0:
        t_both = torch.cat([edge_terms[d_edge, 0], edge_terms[d_edge, 1]], dim=0)
        f_both = torch.cat([d_flow, d_flow], dim=0)
        ft_idx = f_both * n_t + t_both
        vals = torch.randn((ft_idx.shape[0], enc.hidden_dim), dtype=torch.float32)
        dense_ft = _scatter_sum(vals, ft_idx, n_f * n_t)[ft_idx]
        uniq_ft, inv_ft = torch.unique(ft_idx, return_inverse=True)
        sparse_ft = _scatter_sum(vals, inv_ft, uniq_ft.shape[0])[inv_ft]
        assert torch.allclose(dense_ft, sparse_ft, atol=1e-6)


def test_parallel_mappo_grouting_dga_ies_and_paired_eval_smoke(tmp_path: Path) -> None:
    """端到端测试 ParallelRolloutPool（spawn w=2）、GRouting、DGA-IES 与 BTRDR-Rand 配对评估。"""
    raw_cfg = {
        "scenario": {
            "kind": "mega_constellation",
            "constellation": {"planes": 6, "satellites_per_plane": 12},
            "precompute_horizon_s": 120.0,
            "traffic_scale": 0.6,
            "data_range_bits": [15_000_000.0, 30_000_000.0],
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "lookahead": 60.0,
            "max_paths": 6,
            "max_hops": 16,
            "event_driven": True,
            "channel_slots": 4,
            "pat_mode": "fou",
            "generate_candidates": False,
        },
    }
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 并行 MAPPO（spawn num_workers=2 + CUDA/CPU 更新）
    mappo_dir = tmp_path / "hetero_mappo"
    m_cfg = TrainConfig(
        arch="r3_hetero",
        rollout_steps=4,
        updates=2,
        epochs=2,
        hidden_dim=32,
        seed=7,
        order_seed=17,
        device=dev,
    )
    m_sum = train_parallel_mappo(
        raw_cfg, m_cfg, mappo_dir, num_workers=2, phase_stride_s=20.0
    )
    assert (mappo_dir / "checkpoint.pt").exists()
    assert m_sum["last_update"]["total_invalid"] == 0
    assert math.isfinite(m_sum["parameter_l2_change"])

    # 2. GRouting（并行 w=2 + Double-DQN）
    gr_dir = tmp_path / "grouting"
    g_cfg = GRoutingTrainConfig(
        rollout_steps=4,
        updates=2,
        hidden_dim=32,
        batch_size=16,
        updates_per_collect=2,
        seed=7,
        order_seed=17,
        device=dev,
    )
    g_sum = train_grouting(raw_cfg, g_cfg, gr_dir, num_workers=2, phase_stride_s=20.0)
    assert (gr_dir / "checkpoint.pt").exists()
    assert g_sum["last_update"]["total_invalid"] == 0
    gr_loaded = load_grouting_policy(gr_dir / "checkpoint.pt")
    assert gr_loaded is not None

    # 3. DGA-IES（并行种群 w=2）
    dga_dir = tmp_path / "dga_ies"
    d_cfg = DGAIESTrainConfig(
        rollout_steps=4,
        updates=2,
        population_size=4,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        seed=7,
        order_seed=17,
    )
    d_sum = train_dga_ies(raw_cfg, d_cfg, dga_dir, num_workers=2, phase_stride_s=20.0)
    assert (dga_dir / "checkpoint.pt").exists()
    assert d_sum["last_update"]["total_invalid"] == 0
    dga_loaded = load_dga_ies_policy(dga_dir / "checkpoint.pt")
    assert dga_loaded is not None

    # 4. 五方配对并发评估（BTRDR-Rand + Hetero-MAPPO + GRouting + DGA-IES）
    methods = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17},
        "hetero_mappo": {"kind": "checkpoint", "path": str(mappo_dir / "checkpoint.pt")},
        "grouting": {"kind": "checkpoint", "path": str(gr_dir / "checkpoint.pt")},
        "dga_ies": {"kind": "checkpoint", "path": str(dga_dir / "checkpoint.pt")},
    }
    eval_rep = evaluate_methods_parallel(
        raw_cfg, methods, [101, 102], until_s=20.0, order_seeds=[17], num_workers=2
    )
    assert eval_rep["total_invalid"] == 0
    assert eval_rep["paired_arrivals_verified"] is True
    assert len(eval_rep["summary"]) == 4


def test_compute_delay_advance_and_deferred_invalidation() -> None:
    """验证计算延迟物理推进、成本累计与几何失效重规划检测（validate_deferred_actions）。"""
    e_short = Edge(0, 0, 1, 0)
    e_bak = Edge(0, 1, 1, 1)
    geom = ContactPlan(
        nodes=(0, 1),
        contacts=(
            Contact(edge=e_short, distance_m=1_000_000.0, windows=((0.0, 0.4),)),
            Contact(edge=e_bak, distance_m=1_500_000.0, windows=((0.0, 20.0),)),
        ),
    )
    traffic = ScriptedTraffic((Flow(0, 0, 1, 0.0, 10.0, 10.0, 1.0),))
    env = RoutingEnv(
        EnvConfig(delta_t=1.0, pat_duration=0.2, lookahead=10.0, event_driven=True, channel_slots=4),
        geom,
        traffic,
    )
    planned_actions = {0: Action.route((e_short,))}
    planned_order = (0,)

    # 仅推进 0.1 s 时 e_short 仍可见，动作保持可行
    cost1, _, _ = env.advance_for_compute_delay(0.1)
    assert cost1 > 0.0
    ok1, _, _ = env.validate_deferred_actions(planned_actions, planned_order)
    assert ok1 is True

    # 再推进 0.35 s 跨越 t=0.4 几何失效边界，e_short 失效触发延迟动作重规划
    cost2, _, _ = env.advance_for_compute_delay(0.35)
    assert cost2 > 0.0
    ok2, _, _ = env.validate_deferred_actions(planned_actions, planned_order)
    assert ok2 is False
    env.assert_invariants()


def test_proto_order_parallel_arb_cent_joint_and_compute_delay_eval(tmp_path: Path) -> None:
    """验证 Proto-Order（Parallel-Arb / Cent-Joint / Seq-Arrival / Joint-Clip）与计算时延配对评估。"""
    raw_cfg = {
        "scenario": {
            "kind": "mega_constellation",
            "constellation": {"planes": 6, "satellites_per_plane": 12},
            "precompute_horizon_s": 120.0,
            "traffic_scale": 0.6,
            "data_range_bits": [15_000_000.0, 30_000_000.0],
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "lookahead": 60.0,
            "max_paths": 6,
            "max_hops": 16,
            "event_driven": True,
            "channel_slots": 4,
            "pat_mode": "fou",
            "generate_candidates": False,
        },
        "training": {
            "hidden_dim": 32,
            "rollout_steps": 4,
            "updates": 2,
            "epochs": 2,
        },
    }
    cfg_path = tmp_path / "proto_cfg.json"
    cfg_path.write_text(json.dumps(raw_cfg), encoding="utf-8")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Parallel-Arb
    pa_dir = tmp_path / "parallel_arb"
    pa_sum = train_parallel_arb(
        raw_cfg,
        ParallelArbTrainConfig(rollout_steps=4, updates=2, hidden_dim=32, seed=7, device=dev),
        pa_dir,
        num_workers=2,
        phase_stride_s=20.0,
    )
    assert pa_sum["algorithm"] == "parallel_arb_mappo"
    assert load_parallel_arb_policy(pa_dir / "checkpoint.pt") is not None

    # 2. Cent-Joint
    cj_dir = tmp_path / "cent_joint"
    cj_sum = train_cent_joint(
        raw_cfg,
        CentJointTrainConfig(rollout_steps=4, updates=2, hidden_dim=32, seed=7, device=dev),
        cj_dir,
        num_workers=2,
        phase_stride_s=20.0,
    )
    assert cj_sum["algorithm"] == "cent_joint_mappo"
    assert cj_sum["last_update"]["total_invalid"] == 0
    assert load_cent_joint_policy(cj_dir / "checkpoint.pt") is not None

    # 3. Seq-Arrival 与 Joint-Clip 统一入口调度
    seq_dir = tmp_path / "seq_arrival"
    jnt_dir = tmp_path / "joint_clip"
    seq_sum = run_train_method(cfg_path, "seq_arrival", seq_dir, workers=2, seed=7, device=dev)
    jnt_sum = run_train_method(cfg_path, "joint_clip", jnt_dir, workers=2, seed=7, device=dev)
    assert seq_sum["config"]["order_mode"] == "arrival"
    assert jnt_sum["config"]["clip_mode"] == "joint"

    # 4. 配对评估 + 顺位分箱等待遥测 + 计算延迟对照
    methods = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17},
        "parallel_arb": {"kind": "checkpoint", "path": str(pa_dir / "checkpoint.pt")},
        "cent_joint": {"kind": "checkpoint", "path": str(cj_dir / "checkpoint.pt")},
        "seq_arrival": {"kind": "checkpoint", "path": str(seq_dir / "checkpoint.pt")},
        "joint_clip": {"kind": "checkpoint", "path": str(jnt_dir / "checkpoint.pt")},
    }
    eval_rep = evaluate_methods_parallel(
        raw_cfg,
        methods,
        [101, 102],
        until_s=15.0,
        order_seeds=[17],
        num_workers=2,
        compute_delay_mode="per_flow",
        per_flow_delay_ms=20.0,
    )
    assert eval_rep["paired_arrivals_verified"] is True
    for r in eval_rep["runs"]:
        assert math.isfinite(r["cost_per_physical_second"])
        assert math.isfinite(r["early_rank_wait_s"])
        assert math.isfinite(r["mid_rank_wait_s"])
        assert math.isfinite(r["late_rank_wait_s"])
        if r["arrivals"] > 0:
            assert r["compute_delay_total_s"] > 0.0
        if r["method"] != "parallel_arb":
            assert r["invalid"] == 0
