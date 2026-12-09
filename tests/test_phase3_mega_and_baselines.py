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
    _centered_ranks,
    load_dga_ies_policy,
    train_dga_ies,
)
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.grouting import (
    GRoutingQNetwork,
    GRoutingTrainConfig,
    _collect_dqn_transitions,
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
        raw_cfg, m_cfg, mappo_dir, num_workers=2, phase_stride_s=20.0,
        checkpoint_updates=(1,),
    )
    assert (mappo_dir / "checkpoint.pt").exists()
    stage = torch.load(mappo_dir / "update-0001.pt", map_location="cpu", weights_only=True)
    assert stage["summary"]["update"] == 1
    assert stage["model_state"]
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
        "hetero_mappo": {
            "kind": "checkpoint",
            "path": str(mappo_dir / "checkpoint.pt"),
            "action_digest": True,
        },
        "grouting": {"kind": "checkpoint", "path": str(gr_dir / "checkpoint.pt")},
        "dga_ies": {"kind": "checkpoint", "path": str(dga_dir / "checkpoint.pt")},
    }
    progress = []
    eval_rep = evaluate_methods_parallel(
        raw_cfg, methods, [101, 102], until_s=20.0, order_seeds=[17], num_workers=2,
        on_run_complete=lambda completed, total: progress.append((completed, total)),
    )
    assert eval_rep["total_invalid"] == 0
    assert eval_rep["paired_arrivals_verified"] is True
    assert len(eval_rep["summary"]) == 4
    assert progress == [(i, 8) for i in range(1, 9)]
    assert all(
        len(row["actions_sha256"]) == 64
        for row in eval_rep["runs"] if row["method"] == "hetero_mappo"
    )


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


def test_grouting_next_mask_excludes_predecessor_conflict_in_two_flow():
    """两流争用单端口场景下，固定 A 先手在下一轮占用端口后，B 的 next_mask 必须屏蔽冲突主路。"""
    import random
    from leo_routing.scenario.two_flow import make_two_flow_contention_scenario

    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 10.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": None,
        }
    )
    env = RoutingEnv(cfg, geom, traf)
    q_net = GRoutingQNetwork(hidden_dim=16, num_layers=1)

    contested_port = (1, 0)
    call_counter = {"step0_done": False}

    def _scripted_q(graph, flow_index: int) -> torch.Tensor:
        fid = graph.flow_ids[flow_index]
        actions = graph.actions[flow_index]
        scores = torch.zeros((len(actions),), dtype=torch.float32)
        if not call_counter["step0_done"]:
            # 第 0 步：两条流都选 KEEP，确保第 1 步轮首 (1, 0) 尚为空闲
            scores[0] = 10.0
            if fid == 1:
                call_counter["step0_done"] = True
            return scores
        # 第 1 步：A 先手选占用端口 (1, 0) 的首选主路
        if fid == 0:
            for idx, act in enumerate(actions):
                if act.path and any(contested_port in e.endpoints for e in act.path):
                    scores[idx] = 10.0
                    break
        return scores

    q_net.q_values_single = _scripted_q  # type: ignore[method-assign]
    transitions, _ = _collect_dqn_transitions(
        env,
        q_net,
        rollout_steps=2,
        epsilon=0.0,
        order_rng=random.Random(7),
        exp_rng=random.Random(7),
        order_mode="arrival",
        use_lookahead=True,
        discount_rate=0.01,
    )
    # 找出流 B（fid=1）在第 0 步产生并在第 1 步顺位闭合的转移样本
    b_step0 = [
        t
        for t in transitions
        if t.graph.flow_ids[t.flow_index] == 1 and t.next_graph is not None
    ][0]
    b_next_actions = b_step0.next_graph.actions[b_step0.next_flow_index]
    contested_indices = [
        idx
        for idx, act in enumerate(b_next_actions)
        if act.path and any(contested_port in e.endpoints for e in act.path)
    ]
    assert len(contested_indices) == 1
    assert b_step0.next_mask[contested_indices[0]].item() is False


def test_dga_ies_centered_ranks_ties_zero_grad_and_permutation_invariant(tmp_path):
    """验证 DGA-IES 同分回报采用平均秩：全同分梯度严格为零，部分同分置换不变。"""
    assert torch.equal(_centered_ranks([0.0, 0.0, 0.0, 0.0]), torch.zeros(4))
    assert torch.equal(_centered_ranks([3.5, 3.5, 3.5, 3.5]), torch.zeros(4))

    r_a = _centered_ranks([1.0, 3.0, 1.0, 5.0])
    r_b = _centered_ranks([1.0, 1.0, 3.0, 5.0])
    assert r_a[0].item() == pytest.approx(r_a[2].item())
    assert r_a[0].item() == pytest.approx(r_b[0].item())
    assert r_a[1].item() == pytest.approx(r_b[2].item())
    assert r_a[3].item() == pytest.approx(r_b[3].item())

    # 无可用多跳（max_hops=1 且源宿不可直达）使全部个体同分，参数 L2 变化必须严格为 0
    raw = {
        "scenario": {
            "kind": "two_flow",
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
        },
        "environment": {
            "delta_t": 1.0,
            "max_hops": 1,
            "allow_rejection": False,
            "event_driven": True,
        },
        "training": {
            "hidden_dim": 16,
            "rollout_steps": 2,
            "updates": 1,
            "use_lookahead": True,
        },
    }
    res1 = train_dga_ies(
        raw,
        DGAIESTrainConfig(
            hidden_dim=16,
            num_heads=2,
            num_layers=1,
            population_size=4,
            rollout_steps=2,
            updates=1,
            seed=7,
            order_seed=17,
        ),
        tmp_path / "dga_tied_1",
        num_workers=1,
        show_progress=False,
    )
    res2 = train_dga_ies(
        raw,
        DGAIESTrainConfig(
            hidden_dim=16,
            num_heads=2,
            num_layers=1,
            population_size=4,
            rollout_steps=2,
            updates=2,
            seed=7,
            order_seed=17,
        ),
        tmp_path / "dga_tied_2",
        num_workers=1,
        show_progress=False,
    )
    assert res1["last_update"]["max_fitness"] == pytest.approx(res1["last_update"]["min_fitness"])
    p1 = load_dga_ies_policy(tmp_path / "dga_tied_1" / "checkpoint.pt")
    p2 = load_dga_ies_policy(tmp_path / "dga_tied_2" / "checkpoint.pt")
    for w1, w2 in zip(p1.policy.parameters(), p2.policy.parameters()):
        torch.testing.assert_close(w1, w2)


def test_eval_excludes_truncated_seeds_from_formal_summary():
    """评估触发 hit_max_steps 截尾时，正式汇总不得混入不等长样本，并应标记待重跑种子。"""
    raw = {
        "scenario": {
            "kind": "two_flow",
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 5.0,
            "horizon_s": None,
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "max_hops": 6,
            "max_paths": 8,
            "allow_rejection": False,
            "event_driven": True,
            "channel_slots": 4,
        },
    }

    # max_steps=2 远小于跑满 until_s=20.0 所需步数，必然触发 hit_max_steps
    rep = evaluate_methods_parallel(
        raw,
        {"btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17}},
        [7],
        until_s=20.0,
        max_steps=2,
        order_seeds=[17],
        num_workers=1,
    )
    assert rep["runs"][0]["hit_max_steps"] is True
    assert rep["complete_paired_verified"] is False
    assert rep["truncated_seeds"] == [7]
    assert rep["needs_rerun_seeds"] == [7]
    assert rep["complete_seeds"] == []
    assert rep["summary"][0]["n_total_seeds"] == 1
    assert rep["summary"][0]["n_complete_seeds"] == 0
    assert rep["summary"][0]["n_seeds"] == 0
    assert rep["summary"][0]["cost_per_physical_second_mean"] is None

    rep_allow = evaluate_methods_parallel(
        raw,
        {"btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17}},
        [7],
        until_s=20.0,
        max_steps=2,
        order_seeds=[17],
        num_workers=1,
        allow_truncated_in_summary=True,
    )
    assert rep_allow["summary"][0]["n_seeds"] == 1
    assert rep_allow["summary"][0]["cost_per_physical_second_mean"] is not None


def test_rank_wait_bins_match_env_waiting_with_pat_completion_and_compute_delay():
    """验证 Proto-Order 早/中/晚等待分箱与环境总等待流秒严格守恒（含区间末完成 PAT 与延迟期新到达）。"""
    raw_pat_done = {
        "scenario": {
            "kind": "two_flow",
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 10.0,
            "horizon_s": None,
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "max_hops": 6,
            "max_paths": 8,
            "allow_rejection": False,
            "event_driven": True,
            "channel_slots": 4,
        },
    }
    rep_no_delay = evaluate_methods_parallel(
        raw_pat_done,
        {"btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17}},
        [7],
        until_s=10.0,
        order_seeds=[17],
        num_workers=1,
        compute_delay_mode="none",
    )
    row_nd = rep_no_delay["runs"][0]
    assert row_nd["waiting_flow_seconds"] > 0.0
    total_binned_nd = row_nd["early_rank_wait_s"] + row_nd["mid_rank_wait_s"] + row_nd["late_rank_wait_s"]
    assert total_binned_nd == pytest.approx(row_nd["waiting_flow_seconds"], rel=1e-9, abs=1e-9)

    raw_delay = {
        **raw_pat_done,
        "scenario": {**raw_pat_done["scenario"], "repeat_interval_s": 1.5},
    }
    rep_delay = evaluate_methods_parallel(
        raw_delay,
        {"btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17}},
        [7],
        until_s=10.0,
        order_seeds=[17],
        num_workers=1,
        compute_delay_mode="per_flow",
        base_delay_ms=500.0,
        per_flow_delay_ms=1000.0,
    )
    row_d = rep_delay["runs"][0]
    assert row_d["compute_delay_total_s"] > 0.0
    assert row_d["waiting_flow_seconds"] > 0.0
    total_binned_d = row_d["early_rank_wait_s"] + row_d["mid_rank_wait_s"] + row_d["late_rank_wait_s"]
    assert total_binned_d == pytest.approx(row_d["waiting_flow_seconds"], rel=1e-9, abs=1e-9)


def test_btrdr_cpp_matches_python_fast_mode_scores():
    """验证 1,584 星快照下 C++17 BTRDR 核心的候选计数与 Top-1 混合 max-sum 目标与 Python 完全一致。"""
    from leo_routing.core.candidates import has_cpp_btrdr, setup_seconds
    from leo_routing.learning.parallel import build_env_from_raw

    assert has_cpp_btrdr() is True

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v12_phase3_local_smoke.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    env = build_env_from_raw(11, raw_cfg)
    policy = BTRDRRandPolicy(order_seed=17, proactive_trigger_s=5.0, use_lookahead=True, max_paths=env.config.max_paths)
    try:
        # 推进 15 步使 1,584 星网络形成含活跃链路、建链中链路与多流竞争的真实快照
        snap = env.observe()
        assert snap.btrdr_frame is not None
        for _ in range(15):
            order, actions = policy.decide(env, snap)
            snap = env.step(actions, order=order).snapshot
        assert snap.btrdr_frame is not None

        def _mixed_score(s, path, *, use_lookahead: bool):
            add_sum = 0.0
            max_setup = 0.0
            for e in path:
                state = s.links[e]
                desc = s.pat_descriptors.get(e)
                if state.status == LinkStatus.ACTIVE:
                    prob, setup_s = 1.0, 0.0
                elif desc is not None:
                    prob = desc.success_probability()
                    if state.status == LinkStatus.PAT:
                        age = s.pat_elapsed_s.get(e, 0.0)
                        prob, success = desc.conditional_rem_cdf(age).success_before(math.inf)
                        setup_s = success.mean()
                    else:
                        setup_s = desc.nominal_mean_s()
                else:
                    prob, setup_s = 1.0, setup_seconds(s, e)
                stab = (1.0 / s.future_lifetime[e]) if use_lookahead else 0.0
                add_sum += s.distance_m[e] / s.light_speed + s.relay_processing_s - math.log(prob)
                max_setup = max(max_setup, setup_s + stab)
            return add_sum + max_setup

        for lookahead_flag in (True, False):
            cpp_snap = btrdr_candidate_snapshot(
                snap,
                max_paths=env.config.max_paths,
                use_lookahead=lookahead_flag,
                max_hops=env.config.max_hops,
                use_cpp=True,
            )
            py_snap = btrdr_candidate_snapshot(
                snap,
                max_paths=env.config.max_paths,
                use_lookahead=lookahead_flag,
                max_hops=env.config.max_hops,
                use_cpp=False,
            )

            assert set(cpp_snap.candidates.keys()) == set(py_snap.candidates.keys())
            non_empty = [fid for fid, paths in py_snap.candidates.items() if paths]
            assert len(non_empty) >= 1
            for fid in py_snap.candidates:
                cpp_paths = cpp_snap.candidates[fid]
                py_paths = py_snap.candidates[fid]
                # 校验完整有序候选列表一致，防止替补路径变化被漏检
                assert cpp_paths == py_paths
                if py_paths:
                    assert _mixed_score(snap, cpp_paths[0], use_lookahead=lookahead_flag) == pytest.approx(
                        _mixed_score(snap, py_paths[0], use_lookahead=lookahead_flag), rel=1e-6, abs=1e-9
                    )
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def test_shared_walker_geometry_table_zero_copy_and_offset_slice():
    """验证 SharedWalkerGeometryTable 的跨进程只读零拷贝切片与起始时间偏移和独立计算严格一致。"""
    from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable, make_mega_constellation

    raw = {
        "scenario": {
            "kind": "mega_constellation",
            "constellation": {
                "planes": 6,
                "satellites_per_plane": 12,
                "altitude_km": 550.0,
                "inclination_deg": 53.0,
            },
            "precompute_horizon_s": 60.0,
            "geometry_step_seconds": 5.0,
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "max_hops": 12,
            "max_paths": 8,
        },
    }
    standalone_params = {**raw["scenario"], "start_time_offset_s": 30.0}
    _, geom_standalone, _, _ = make_mega_constellation(7, standalone_params)
    with SharedWalkerGeometryTable(raw, max_start_offset_s=30.0, enabled=True) as shared:
        _, geom_shared, _, _ = make_mega_constellation(
            7, standalone_params, shared_table_spec=shared.spec
        )
        assert geom_shared._isl_avail is not None
        assert geom_shared._isl_avail.flags.writeable is False

        for t in (0.0, 5.0, 12.5, 29.0):
            f_sh = geom_shared.frame_static_data(t, 30.0, 2.0)
            f_st = geom_standalone.frame_static_data(t, 30.0, 2.0)
            assert f_sh["edges"] == f_st["edges"]
            for edge in f_st["edges"][:16]:
                assert geom_shared.available(edge, t) is geom_standalone.available(edge, t)
                assert geom_shared.distance(edge, t) == pytest.approx(
                    geom_standalone.distance(edge, t), rel=1e-6, abs=1e-6
                )
                assert geom_shared.angular_rate_rad_s(edge, t) == pytest.approx(
                    geom_standalone.angular_rate_rad_s(edge, t), rel=1e-6, abs=1e-9
                )
                assert geom_shared.lifetime(edge, t, 30.0) == pytest.approx(
                    geom_standalone.lifetime(edge, t, 30.0), rel=1e-6, abs=1e-6
                )

        # 退出 with 释放共享内存前主动解除子视图导出指针，验证 Windows 下无 BufferError
        geom_shared.close()
    geom_standalone.close()


def test_btrdr_cpp_bounds_validation_and_tie_breaking():
    """验证 C++17 原生入口对越界索引/非法 CSR 抛 ValueError，以及 9+ 等价路径竞争 Top-8 时顺序与 Python 一致。"""
    from array import array
    from leo_routing.core import btrdr_search
    from leo_routing.core.models import LinkState, Snapshot

    # 1) ranked_routes_fast_edges 端点越界与查询越界检查
    with pytest.raises(ValueError):
        btrdr_search.ranked_routes_fast_edges(
            4,
            array("i", [0]),
            array("i", [5]),
            array("i", [0]),
            array("i", [0]),
            array("d", [1.0]),
            array("d", [0.0]),
            array("i", [0]),
            bytearray(4),
            [(0, 1, 4, 8, 100)],
            1.0,
        )
    with pytest.raises(ValueError):
        btrdr_search.ranked_routes_fast_edges(
            4,
            array("i", [0]),
            array("i", [1]),
            array("i", [0]),
            array("i", [0]),
            array("d", [1.0]),
            array("d", [0.0]),
            array("i", [0]),
            bytearray(4),
            [(0, 9, 4, 8, 100)],
            1.0,
        )

    # 2) ranked_routes_fast_batch 非单调 indptr / 终点不等长 / 越界邻居检查
    with pytest.raises(ValueError):
        btrdr_search.ranked_routes_fast_batch(
            3,
            array("i", [0, 2, 1, 2]),
            array("i", [1, 0]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("d", [1.0, 1.0]),
            array("d", [0.0, 0.0]),
            array("i", [0, 0]),
            bytearray(3),
            [(0, 1, 4, 8, 100)],
            1.0,
        )
    with pytest.raises(ValueError):
        btrdr_search.ranked_routes_fast_batch(
            2,
            array("i", [0, 1, 1]),
            array("i", [1, 0]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("d", [1.0, 1.0]),
            array("d", [0.0, 0.0]),
            array("i", [0, 0]),
            bytearray(2),
            [(0, 1, 4, 8, 100)],
            1.0,
        )
    with pytest.raises(ValueError):
        btrdr_search.ranked_routes_fast_batch(
            2,
            array("i", [0, 1, 2]),
            array("i", [1, 7]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("i", [0, 0]),
            array("d", [1.0, 1.0]),
            array("d", [0.0, 0.0]),
            array("i", [0, 0]),
            bytearray(2),
            [(0, 1, 4, 8, 100)],
            1.0,
        )

    # 3) 10 条等代价简单路径中 1 条存在端口冲突、其余 9 条纯并列竞争前 8 名，验证 C++ 与 Python 排序严格一致
    links = {}
    available = {}
    distance_m = {}
    lifetime = {}
    pat_s = {}
    for r in range(1, 11):
        e1 = Edge(0, r, r, 0)
        e2 = Edge(r, 1, 11, r)
        for e in (e1, e2):
            links[e] = LinkState(e)
            available[e] = True
            distance_m[e] = 1_000_000.0
            lifetime[e] = 100.0
            pat_s[e] = 2.0
    # 用不可见已占用边占住 (0, 2) 端口，使 r=2 路径冲突计数为 1，其余 9 条路径纯并列抢 8 个槽位
    occ_edge = Edge(0, 2, 12, 0)
    links[occ_edge] = LinkState(occ_edge, LinkStatus.ACTIVE, 0.0)
    available[occ_edge] = False
    distance_m[occ_edge] = 1_000_000.0
    lifetime[occ_edge] = 100.0
    pat_s[occ_edge] = 2.0

    snap = Snapshot(
        time=0.0,
        step_index=0,
        links=links,
        flows={1: Flow(1, 0, 11, 0.0, 1e6, 1e6, 1e6)},
        candidates={},
        available=available,
        future_lifetime=lifetime,
        horizon=300.0,
        phase=0.0,
        distance_m=distance_m,
        ground_nodes=frozenset((0, 11)),
        pat_duration_s=pat_s,
    )
    cpp_paths = btrdr_candidate_snapshot(
        snap, max_paths=8, fast_mode=True, use_cpp=True
    ).candidates[1]
    py_paths = btrdr_candidate_snapshot(
        snap, max_paths=8, fast_mode=True, use_cpp=False
    ).candidates[1]
    assert len(cpp_paths) == 8
    assert cpp_paths == py_paths
    assert all(Edge(0, 2, 2, 0) not in p for p in cpp_paths)


def test_pat_seed_derived_per_trajectory_and_paired_across_methods():
    """验证 build_env_from_raw 从轨迹种子显式派生独立 PAT 种子：同种子配对一致，换种子发生变化。"""
    from leo_routing.learning.parallel import build_env_from_raw

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "constellation_small.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.setdefault("environment", {})["pat_mode"] = "fou"

    e201_a = build_env_from_raw(201, raw)
    e201_b = build_env_from_raw(201, raw)
    e202 = build_env_from_raw(202, raw)

    assert e201_a.pat_seed == e201_b.pat_seed
    assert e201_a.pat_seed != e202.pat_seed
    assert e201_a._seed != 0 and e202._seed != 0

    edge = next(iter(e201_a.geometry.edges))
    assert e201_a._sample_attempt(edge) == e201_b._sample_attempt(edge)
    samples_201 = [e201_a._sample_attempt(e) for e in list(e201_a.geometry.edges)[:8]]
    samples_202 = [e202._sample_attempt(e) for e in list(e202.geometry.edges)[:8]]
    assert samples_201 != samples_202


def test_dga_ies_elite_state_uses_pre_step_center(tmp_path: Path):
    """验证 DGA-IES 保存的 elite_state 精确等于更新前中心+最优扰动，且默认种群按 workers 对齐。"""
    from torch.nn.utils import parameters_to_vector
    from leo_routing.learning.dga_ies import DeepGraphAttentionPolicy

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v12_rl_small.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    # 1) 验证默认 population_size=None 在 run_train_method 下自动按 workers 对齐预算
    out_align = tmp_path / "dga_align"
    sum_align = run_train_method(
        cfg_path, "dga_ies", out_align, workers=4, seed=7, updates=1, rollout_steps=4, show_progress=False
    )
    assert sum_align["config"]["population_size"] == 4
    assert sum_align["total_steps"] == 4 * 1 * 4

    # 2) 验证 elite_state 来自更新前中心 base_vec + delta_vec，而非更新后的 theta_param
    out_elite = tmp_path / "dga_elite"
    cfg = DGAIESTrainConfig(
        rollout_steps=6,
        updates=1,
        population_size=4,
        hidden_dim=16,
        num_heads=2,
        num_layers=1,
        learning_rate=0.5,
        sigma_init=0.25,
        seed=7,
    )
    train_dga_ies(raw, cfg, out_elite, num_workers=1, show_progress=False)

    torch.manual_seed(cfg.seed)
    init_policy = DeepGraphAttentionPolicy(
        hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, num_layers=cfg.num_layers
    ).to("cpu")
    theta_0 = parameters_to_vector(init_policy.parameters()).detach().clone()
    es_rng = torch.Generator(device="cpu")
    es_rng.manual_seed(cfg.seed + 997)
    eps = torch.randn((2, theta_0.numel()), generator=es_rng, dtype=torch.float32)
    cands = [
        theta_0 + cfg.sigma_init * eps[0],
        theta_0 - cfg.sigma_init * eps[0],
        theta_0 + cfg.sigma_init * eps[1],
        theta_0 - cfg.sigma_init * eps[1],
    ]

    ckpt = torch.load(out_elite / "checkpoint.pt", map_location="cpu", weights_only=True)
    elite_p = DeepGraphAttentionPolicy(
        hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, num_layers=cfg.num_layers
    ).to("cpu")
    elite_p.load_state_dict(ckpt["elite_state"])
    elite_vec = parameters_to_vector(elite_p.parameters()).detach()

    min_err = min(float(torch.max(torch.abs(elite_vec - c)).item()) for c in cands)
    assert min_err < 1e-6
