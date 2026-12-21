"""Track A 单元测试：因果同伴机会成本残差头（actor_peer_head）与升级版 PPO 调度验证。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import pytest

torch = pytest.importorskip("torch")

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, ActionKind, Edge, Flow
from leo_routing.learning.batching import (
    _forward_actor_chunk_masked_logits,
    _merge_actor_chunks,
    _prepare_actor_chunks_cpu,
    pack_rollout_for_ipc,
)
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import (
    _actor_groups,
    train_parallel_mappo,
    update_mappo_from_rollouts,
)
from leo_routing.learning.peer_opp import PEER_OPP_DIM, compute_peer_opp_features
from leo_routing.learning.trainer import (
    FlowSample,
    TrainConfig,
    collect_rollout,
    load_policy,
    sample_round,
    split_actor_critic_params,
)
from leo_routing.scenario.traffic import ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario


class _ContentionMiniGeometry:
    """可构造多流端口竞争、同边最后槽位及无冲突绕行的可控迷你几何。"""

    def __init__(self, edges: tuple[Edge, ...]):
        self.edges = edges
        self.nodes = tuple(sorted({v for e in edges for v in (e.i, e.j)}))
        self.ground_nodes = frozenset()

    def available(self, edge, time):
        return True

    def distance(self, edge, time):
        return 2_997_924.58

    def next_event(self, time):
        return math.inf

    def lifetime(self, edge, time, horizon):
        return float(horizon)

    def phase(self, time):
        return 0.0


def test_peer_opp_head_zero_init_equivalence_and_zero_input_invariance():
    """验证零初始化等价旧模型、全零输入严格无偏置，且参数分组保持全速学习率。"""
    base_model = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=False).eval()
    peer_model = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=True).eval()

    incompat = peer_model.load_state_dict(base_model.state_dict(), strict=False)
    assert incompat.unexpected_keys == []
    assert all(k.startswith("actor_peer_head.") for k in incompat.missing_keys)
    assert peer_model.actor_peer_head is not None
    peer_model.actor_peer_head.reset_output_zero()

    default_env, geom, traffic, _ = make_two_flow_contention_scenario(
        7, {"mode": "contention", "delta_s": 2.0, "backup_d_s": 5.0}
    )
    env = RoutingEnv(default_env, geom, traffic)
    snap = btrdr_candidate_snapshot(env.observe(), use_lookahead=True)
    graph = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, compact_edges=False)

    idx = 0
    fid = graph.flow_ids[idx]
    opts = graph.actions[idx]
    valid_flags = env.can_preview_actions(snap, fid, opts)
    mask = torch.tensor(valid_flags, dtype=torch.bool)
    peer_feats = compute_peer_opp_features(env, snap, fid, opts, valid_flags)
    assert peer_feats.shape == (len(opts), PEER_OPP_DIM)

    with torch.no_grad():
        dist_base = base_model.masked_distribution(graph, idx, mask)
        dist_peer = peer_model.masked_distribution(
            graph, idx, mask, peer_opp_features=peer_feats
        )
    assert torch.allclose(dist_base.logits, dist_peer.logits, atol=1e-6)

    # 即使在更新后权重非零，KEEP/CANCEL/补零槽位输入 0 向量也必须严格输出 0.0
    with torch.no_grad():
        for p in peer_model.actor_peer_head.parameters():
            p.fill_(0.5)
        zero_out = peer_model.actor_peer_head(torch.zeros((3, PEER_OPP_DIM), dtype=torch.float32))
    assert torch.allclose(zero_out, torch.zeros((3,), dtype=torch.float32), atol=1e-7)

    # 验证参数归入 actor_params 且不被 actor_encoder_lr_scale 降频
    actor_params, _ = split_actor_critic_params(peer_model)
    peer_param_ids = {id(p) for p in peer_model.actor_peer_head.parameters()}
    assert peer_param_ids.issubset({id(p) for p in actor_params})
    groups = _actor_groups(peer_model, actor_params, 0.1, split_encoder=True)
    for g in groups:
        if any(id(p) in peer_param_ids for p in g["params"]):
            assert g["lr_scale"] == pytest.approx(1.0)
            assert g["is_encoder"] is False


def test_peer_opp_features_contention_vs_detour_and_preview_consistency():
    """验证竞争路径与绕行路径特征显著区分，并与 env.preview_action 物理阻断逐项一致。"""
    default_env, geom, traffic, _ = make_two_flow_contention_scenario(
        7, {"mode": "contention", "primary_pat_s": 2.0, "delta_s": 2.0, "backup_d_s": 5.0}
    )
    env = RoutingEnv(default_env, geom, traffic)
    snap = btrdr_candidate_snapshot(env.observe(), use_lookahead=True)

    fid_a = sorted(snap.flows)[0]
    fid_b = sorted(snap.flows)[1]
    assert snap.flows[fid_a].source == 0
    opts_a = (
        Action.keep(),
        *[Action.route(p) for p in snap.candidates[fid_a]],
    )
    valid_a = env.can_preview_actions(snap, fid_a, opts_a)
    feats = compute_peer_opp_features(env, snap, fid_a, opts_a, valid_a)

    # KEEP 严格全零
    assert torch.allclose(feats[0], torch.zeros((PEER_OPP_DIM,)))

    # 主路经过 (1,0) 会堵死同伴 B 的主路；备路经过卫星 5 与同伴无任何终端冲突
    route_indices = [i for i, opt in enumerate(opts_a) if opt.kind == ActionKind.ROUTE and valid_a[i]]
    assert len(route_indices) == 2
    prim_idx = next(i for i in route_indices if any((1, 0) in e.endpoints for e in opts_a[i].path))
    detour_idx = next(i for i in route_indices if i != prim_idx)

    # 抢占共享终端的主路：own_delta=0，同伴延迟/丢路比例/受困均 > 0，hits_last_slot=1
    assert feats[prim_idx, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert feats[prim_idx, 1].item() > 0.0
    assert feats[prim_idx, 2].item() > 0.0
    assert feats[prim_idx, 4].item() == pytest.approx(1.0)

    # 无冲突绕行路：own_delta > 0，其余同伴惩罚与临期/解堵特征全为 0
    assert feats[detour_idx, 0].item() > 0.0
    assert torch.allclose(feats[detour_idx, 1:], torch.zeros((PEER_OPP_DIM - 1,)), atol=1e-6)

    # 强迫样本（仅 KEEP 合法）必须直接返回全零
    forced_feats = compute_peer_opp_features(env, snap, fid_a, opts_a, [True] + [False] * (len(opts_a) - 1))
    assert torch.allclose(forced_feats, torch.zeros_like(forced_feats))

    # 进一步测试同边满槽（channel_slots=1）+ 逐项与 env.preview_action 一致性
    e_shared = Edge(0, 0, 1, 0)
    e_detour_a = Edge(0, 1, 1, 1)
    e_detour_b = Edge(0, 2, 1, 2)
    geom_slot = _ContentionMiniGeometry((e_shared, e_detour_a, e_detour_b))
    flows_slot = [
        Flow(id=1, source=0, destination=1, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
        Flow(id=2, source=0, destination=1, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
    ]
    env_slot = RoutingEnv(
        EnvConfig(
            event_driven=True,
            delta_t=1.0,
            channel_slots=1,
            pat_duration=2.0,
            lookahead=20.0,
            weights=CostWeights(waiting=1.0, interruption=2.0, latency=0.1, rejection=0.0, switch=0.5),
            max_paths=4,
            max_hops=3,
        ),
        geom_slot,
        ScriptedTraffic(flows_slot),
    )
    snap_s = btrdr_candidate_snapshot(env_slot.observe(), use_lookahead=True)
    fid1, fid2 = sorted(snap_s.flows)
    opts_1 = (Action.keep(), Action.route((e_shared,)), Action.route((e_detour_a,)))
    valid_1 = env_slot.can_preview_actions(snap_s, fid1, opts_1)
    feats_1 = compute_peer_opp_features(env_slot, snap_s, fid1, opts_1, valid_1)
    # 占 e_shared 或 e_detour_a（二者均位列流 2 的 3 条候选）均须与 env.preview_action 一致
    for opt_i, opt in enumerate(opts_1[1:], start=1):
        after_i = env_slot.preview_action(snap_s, fid1, opt)
        assert after_i is not None
        b_opts = [Action.route(p) for p in snap_s.candidates[fid2]]
        blocked_i = [not env_slot.can_preview_action(after_i, fid2, b_opt) for b_opt in b_opts]
        expected_lost_i = sum(blocked_i) / len(b_opts)
        assert feats_1[opt_i, 2].item() == pytest.approx(expected_lost_i, abs=1e-5)
        assert feats_1[opt_i, 4].item() == pytest.approx(1.0 if any(blocked_i) else 0.0)
    # 验证与同伴（3 -> 4）完全不交的独占绕行路径对同伴特征严格为 0
    e_excl_a = Edge(0, 3, 2, 0)
    e_excl_a2 = Edge(1, 3, 2, 1)
    e_peer34 = Edge(3, 0, 4, 0)
    geom_excl = _ContentionMiniGeometry((e_shared, e_detour_b, e_excl_a, e_excl_a2, e_peer34))
    env_excl = RoutingEnv(
        EnvConfig(
            event_driven=True,
            delta_t=1.0,
            channel_slots=1,
            pat_duration=2.0,
            lookahead=20.0,
            weights=CostWeights(waiting=1.0, interruption=2.0, latency=0.1, rejection=0.0, switch=0.5),
            max_paths=2,
            max_hops=2,
        ),
        geom_excl,
        ScriptedTraffic(
            [
                Flow(id=1, source=0, destination=1, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
                Flow(id=2, source=3, destination=4, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
            ]
        ),
    )
    snap_ex = btrdr_candidate_snapshot(env_excl.observe(), use_lookahead=True)
    f_ex1 = next(f for f, fl in snap_ex.flows.items() if fl.source == 0)
    opts_ex = (Action.keep(), Action.route((e_excl_a, e_excl_a2)))
    feats_ex = compute_peer_opp_features(
        env_excl, snap_ex, f_ex1, opts_ex, env_excl.can_preview_actions(snap_ex, f_ex1, opts_ex)
    )
    assert torch.allclose(feats_ex[1, 1:], torch.zeros((PEER_OPP_DIM - 1,)), atol=1e-6)


def test_peer_opp_batched_and_merged_chunk_equivalence():
    """验证单样本 masked_distribution 与分块合批（含跨不同动作数 _merge_actor_chunks）数值严格一致。"""
    default_env, geom, traffic, _ = make_two_flow_contention_scenario(
        7,
        {
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 20.0,
        },
    )
    env = RoutingEnv(default_env, geom, traffic)
    model = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=True).eval()
    assert model.actor_peer_head is not None
    with torch.no_grad():
        model.actor_peer_head.linear.weight.copy_(
            torch.tensor([[0.4, -0.7, -0.5, -0.8, -0.3, 0.25, 0.35, 0.6]])
        )
        model.actor_peer_head.mlp[2].weight.fill_(0.15)

    rollout = collect_rollout(
        env, model, 6, TrainConfig(rollout_steps=6, hidden_dim=32, enable_peer_opp_head=True)
    )
    flat_samples = [
        s for event_samples in rollout.flow_samples for s in event_samples if int(s.mask.sum()) > 1
    ]
    assert len(flat_samples) >= 2
    assert all(s.peer_opp_features is not None for s in flat_samples)

    # 从两个不同拓扑动作数的快照构造真实可变 max_actions 样本：3 动作流 vs 4 动作流
    e_a = Edge(0, 0, 1, 0)
    e_b = Edge(0, 1, 1, 1)
    e_c = Edge(0, 2, 1, 2)
    geom_wide = _ContentionMiniGeometry((e_a, e_b, e_c))
    env_wide = RoutingEnv(
        EnvConfig(
            event_driven=True,
            delta_t=1.0,
            channel_slots=1,
            pat_duration=2.0,
            lookahead=20.0,
            weights=CostWeights(waiting=1.0, interruption=2.0, latency=0.1, rejection=0.0, switch=0.5),
            max_paths=4,
            max_hops=3,
        ),
        geom_wide,
        ScriptedTraffic(
            [
                Flow(id=1, source=0, destination=1, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
                Flow(id=2, source=0, destination=1, arrival_time=0.0, total_data=10.0, remaining_data=10.0, rate=1.0),
            ]
        ),
    )
    snap_wide = btrdr_candidate_snapshot(env_wide.observe(), use_lookahead=True)
    _, _, wide_samples = sample_round(
        env_wide,
        model,
        snap_wide,
        random.Random(3),
        "arrival",
        use_local_actor_graph=False,
    )
    s_wide = next(s for s in wide_samples if int(s.mask.sum()) > 1)
    # 从一个仅 3 动作的快照中再采 1 条样本，确保跨不同 max_actions (4 vs 3) 触发 3D F.pad 对齐合并
    c_env, c_geom, c_traffic, _ = make_two_flow_contention_scenario(
        7, {"mode": "contention", "primary_pat_s": 2.0, "delta_s": 2.0, "backup_d_s": 5.0}
    )
    env_narrow = RoutingEnv(c_env, c_geom, c_traffic)
    _, _, narrow_samples = sample_round(
        env_narrow,
        model,
        btrdr_candidate_snapshot(env_narrow.observe(), use_lookahead=True),
        random.Random(5),
        "arrival",
        use_local_actor_graph=False,
    )
    s_narrow = next(s for s in narrow_samples if int(s.mask.sum()) > 1)
    assert s_wide.mask.shape[0] != s_narrow.mask.shape[0]

    s_none = FlowSample(
        flow_id=flat_samples[1].flow_id,
        graph=flat_samples[1].graph,
        flow_index=flat_samples[1].flow_index,
        mask=flat_samples[1].mask,
        action_index=flat_samples[1].action_index,
        old_log_prob=flat_samples[1].old_log_prob,
        peer_opp_features=None,
    )
    test_samples = [s_wide, s_narrow, s_none]

    chunks = _prepare_actor_chunks_cpu(test_samples, chunk_size=1)
    assert len(chunks) == 3 and chunks[2][11] is None
    metas = [
        {
            "ev_idx": torch.tensor([i], dtype=torch.long),
            "old_lp": torch.tensor([0.0]),
            "adv": torch.tensor([1.0]),
            "n_flows": 1,
            "clip_k_labels": [1],
        }
        for i in range(len(test_samples))
    ]
    merged_chunk, _ = _merge_actor_chunks(chunks, metas, "per_flow")
    with torch.no_grad():
        merged_logits, _, _ = _forward_actor_chunk_masked_logits(model, merged_chunk)
        merged_log_probs = merged_logits.log_softmax(dim=-1)
        for row_i, s in enumerate(test_samples):
            dist_single = model.masked_distribution(
                s.graph, s.flow_index, s.mask, peer_opp_features=s.peer_opp_features
            )
            m_len = int(s.mask.shape[0])
            assert torch.allclose(
                merged_log_probs[row_i, :m_len][s.mask],
                dist_single.logits[s.mask],
                atol=1e-5,
            )


def test_peer_opp_e2e_backprop_bc_reuse_schedules_and_roundtrip(tmp_path: Path):
    """端到端测试：旧 BC 检查点复用、残差头非零梯度更新、余弦/熵/编码器调度及检查点往返加载。"""
    # 1) 保存不含 actor_peer_head 的旧 BC 检查点
    bc_model = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=False)
    bc_ckpt_path = tmp_path / "after_bc.pt"
    base_cfg = TrainConfig(
        arch="r3_hetero",
        hidden_dim=32,
        updates=2,
        rollout_steps=4,
        enable_peer_opp_head=False,
    )
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in bc_model.state_dict().items()},
            "config": {
                "arch": "r3_hetero",
                "hidden_dim": 32,
                "ablate_share": False,
                "ablate_port": False,
                "enable_alt_pool": True,
                "enable_bottleneck_pool": True,
                "enable_unified_head": True,
                "enable_critic_comp_readout": True,
            },
        },
        bc_ckpt_path,
    )
    del base_cfg

    # 2) 使用该旧 BC 检查点启动 Track A 并行训练（num_workers=1）
    raw_cfg = {
        "scenario": {
            "kind": "two_flow",
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 20.0,
        },
        "environment": {
            "event_driven": True,
            "delta_t": 1.0,
            "weights": {
                "waiting": 1.0,
                "interruption": 2.0,
                "latency": 0.1,
                "rejection": 0.0,
                "switch": 0.5,
                "pat_start": 0.0,
                "invalid": 0.0,
            },
        },
    }
    cfg = TrainConfig(
        arch="r3_hetero",
        hidden_dim=32,
        rollout_steps=16,
        updates=6,
        epochs=2,
        learning_rate=1e-3,
        critic_warmup_updates=1,
        actor_warmup_updates=2,
        advantage_mode="pooled",
        bc_kl_coef=0.02,
        init_bc_checkpoint=str(bc_ckpt_path),
        enable_peer_opp_head=True,
        entropy_coefficient=0.01,
        entropy_coefficient_final=0.002,
        lr_schedule="cosine",
        actor_lr_min_ratio=0.1,
        actor_encoder_lr_scale=0.1,
        actor_encoder_lr_scale_after=0.3,
        actor_encoder_lr_switch_actor_step=3,
    )
    out_dir = tmp_path / "run_tracka"
    summary = train_parallel_mappo(raw_cfg, cfg, out_dir, num_workers=1, show_progress=False)
    assert summary["config"]["enable_peer_opp_head"] is True

    rows = [
        json.loads(line)
        for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 6
    # update 1 为 critic warmup，不更新 actor；输出层范数保持精确 0.0
    assert rows[0]["actor_updated"] is False
    assert rows[0]["peer_head_out_l2_norm"] == pytest.approx(0.0)
    # update 2..6 共 5 个 actor step：
    # actor_step=1: ent=0.01, lr=0.5*1e-3, enc_scale=0.1
    assert rows[1]["cur_entropy_coef"] == pytest.approx(0.01, abs=1e-7)
    assert rows[1]["cur_actor_lr"] == pytest.approx(0.5e-3, abs=1e-8)
    assert rows[1]["cur_actor_encoder_lr"] == pytest.approx(0.5e-4, abs=1e-9)
    # actor_step=2 (upd=3): lr warmup 到顶 1e-3
    assert rows[2]["cur_actor_lr"] == pytest.approx(1e-3, abs=1e-8)
    assert rows[2]["cur_actor_encoder_lr"] == pytest.approx(1e-4, abs=1e-9)
    # actor_step=3 (upd=4): 触发 actor_encoder_lr_scale_after=0.3 且进入余弦衰减
    assert rows[3]["cur_actor_encoder_lr"] == pytest.approx(rows[3]["cur_actor_lr"] * 0.3, abs=1e-9)
    # actor_step=5 (upd=6): ent_final=0.002, lr=0.1*1e-3
    assert rows[5]["cur_entropy_coef"] == pytest.approx(0.002, abs=1e-7)
    assert rows[5]["cur_actor_lr"] == pytest.approx(0.1e-3, abs=1e-8)
    assert rows[5]["peer_head_out_l2_norm"] > 0.0

    # 3) 验证检查点加载往返与 evaluate/decide 一致性
    loaded_pol = load_policy(out_dir / "checkpoint.pt", deterministic=True, device="cpu")
    assert loaded_pol.model.enable_peer_opp_head is True
    assert loaded_pol.model.actor_peer_head is not None
    default_env, geom, traffic, _ = make_two_flow_contention_scenario(
        7, {"mode": "handover_contention", "primary_pat_s": 2.0, "delta_s": 2.0, "backup_d_s": 5.0}
    )
    eval_env = RoutingEnv(default_env, geom, traffic)
    order, actions = loaded_pol.decide(eval_env, eval_env.observe())
    assert set(actions) == set(order)


def test_tracka_config_validation():
    """验证新增 PPO 调度与残差头配置参数边界校验。"""
    with pytest.raises(ValueError):
        TrainConfig(entropy_coefficient_final=-0.01)
    with pytest.raises(ValueError):
        TrainConfig(lr_schedule="linear")
    with pytest.raises(ValueError):
        TrainConfig(actor_lr_min_ratio=0.0)
    with pytest.raises(ValueError):
        TrainConfig(actor_lr_min_ratio=1.2)
    with pytest.raises(ValueError):
        TrainConfig(actor_encoder_lr_scale_after=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(actor_encoder_lr_switch_actor_step=0)
    with pytest.raises(ValueError):
        TrainConfig(enable_peer_opp_head="yes")  # type: ignore[arg-type]


def test_pure_rl_periodic_env_reset_and_keep_bias(tmp_path: Path):
    """验证周期性环境重置（reset_env_every_updates）与纯 RL KEEP 初始偏置生效边界。"""
    raw_cfg = {
        "scenario": {
            "kind": "two_flow",
            "mode": "handover_contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "backup_d_s": 5.0,
            "repeat_interval_s": 20.0,
        },
        "environment": {
            "event_driven": True,
            "delta_t": 1.0,
            "weights": {
                "waiting": 1.0,
                "interruption": 2.0,
                "latency": 0.1,
                "rejection": 0.0,
                "switch": 0.5,
                "pat_start": 0.0,
                "invalid": 0.0,
            },
        },
    }
    cfg = TrainConfig(
        arch="r3_hetero",
        hidden_dim=32,
        rollout_steps=6,
        updates=5,
        epochs=1,
        learning_rate=1e-3,
        critic_warmup_updates=1,
        bc_warmup_steps=0,
        reset_env_every_updates=2,
        init_keep_logit_bias=2.5,
        advantage_mode="pooled",
        seed=7,
    )
    out_dir = tmp_path / "purerl_reset"
    train_parallel_mappo(raw_cfg, cfg, out_dir, num_workers=1, show_progress=False)

    rows = [
        json.loads(line)
        for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5
    assert rows[0]["reset_env_every_updates"] == 2
    assert rows[0]["init_keep_logit_bias"] == pytest.approx(2.5)
    # 批 0,1 连续推进；批 2（upd=3）与批 4（upd=5）先重置再采样，因此环境时钟回落
    assert rows[1]["environment_time"] > rows[0]["environment_time"]
    assert rows[2]["environment_time"] < rows[1]["environment_time"]
    assert rows[3]["environment_time"] > rows[2]["environment_time"]
    assert rows[4]["environment_time"] < rows[3]["environment_time"]

    # 校验同种子下 init_keep_logit_bias 确实写入 actor_keep_head 末层偏置并抬高 KEEP logit
    ckpt_bias = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert abs(float(ckpt_bias["model_state"]["actor_keep_head.2.bias"].item())) > 1.5

    # 若提供了 init_bc_checkpoint，则绝不应再叠加 init_keep_logit_bias（防污染 BC 起点）
    bc_model = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=False)
    bc_path = tmp_path / "bc.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in bc_model.state_dict().items()},
            "config": {"arch": "r3_hetero", "hidden_dim": 32},
        },
        bc_path,
    )
    cfg_with_bc = TrainConfig(
        arch="r3_hetero",
        hidden_dim=32,
        rollout_steps=4,
        updates=1,
        epochs=1,
        critic_warmup_updates=1,
        init_bc_checkpoint=str(bc_path),
        init_keep_logit_bias=2.5,
    )
    out_bc = tmp_path / "with_bc"
    train_parallel_mappo(raw_cfg, cfg_with_bc, out_bc, num_workers=1, show_progress=False)
    loaded_after = torch.load(out_bc / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert float(loaded_after["model_state"]["actor_keep_head.2.bias"].item()) == pytest.approx(
        float(bc_model.state_dict()["actor_keep_head.2.bias"].item()), abs=1e-6
    )


def test_purerl_config_validation():
    """验证周期环境重置与 KEEP 初始偏置参数的非法值校验。"""
    with pytest.raises(ValueError):
        TrainConfig(reset_env_every_updates=0)
    with pytest.raises(ValueError):
        TrainConfig(reset_env_every_updates=-3)
    with pytest.raises(ValueError):
        TrainConfig(reset_env_every_updates=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrainConfig(init_keep_logit_bias=math.nan)
    with pytest.raises(ValueError):
        TrainConfig(init_keep_logit_bias=True)  # type: ignore[arg-type]


def test_peer_opp_8dim_expiring_unblock_and_within_route_centering(tmp_path: Path):
    """验证 8 维临期紧迫度/让路解堵特征、临期路径内去均值门控与旧 5 维检查点兼容加载。"""
    from leo_routing.learning.hetero_model import apply_peer_and_hierarchical_logits

    # 1) 构造真实物理过程下的“在服老流让路可解锁受阻新流”场景：
    # 流 1 于 t=0 走 e_busy (0:0 -> 1:0)，经 2s PAT 在 t=2 成为在服流；
    # 此时 t=2 流 2 到达且仅有 e_busy 一条直连边，e_busy 仅 1 槽且剩余寿命 6s <= 10s。
    e_busy = Edge(0, 0, 1, 0)
    e_alt_a = Edge(0, 1, 1, 1)
    geom = _ContentionMiniGeometry((e_busy, e_alt_a))
    geom.lifetime = lambda e, t, h: max(0.0, 8.0 - float(t)) if e == e_busy else float(h)
    cfg = EnvConfig(
        event_driven=True,
        delta_t=1.0,
        channel_slots=1,
        pat_duration=2.0,
        lookahead=30.0,
        weights=CostWeights(waiting=1.0, interruption=2.0, latency=0.1, rejection=0.0, switch=0.5),
        max_paths=4,
        max_hops=2,
        switch_shaping_exempt_proactive_s=10.0,
    )
    flows = [
        Flow(
            id=1,
            source=0,
            destination=1,
            arrival_time=0.0,
            total_data=20.0,
            remaining_data=20.0,
            rate=1.0,
        ),
        Flow(
            id=2,
            source=0,
            destination=1,
            arrival_time=2.0,
            total_data=10.0,
            remaining_data=10.0,
            rate=1.0,
        ),
    ]
    env = RoutingEnv(cfg, geom, ScriptedTraffic(flows))
    env.step({1: Action.route((e_busy,))})
    res1 = env.step({1: Action.keep()})
    assert env.time == pytest.approx(2.0, abs=1e-6)
    snap = res1.snapshot
    assert snap.flows[1].service_path == (e_busy,)
    snap = snap.__class__(
        **{
            **snap.__dict__,
            "candidates": {1: [(e_busy,), (e_alt_a,)], 2: [(e_busy,)]},
        }
    )
    opts1 = (Action.keep(), Action.route((e_busy,)), Action.route((e_alt_a,)))
    valid1 = env.can_preview_actions(snap, 1, opts1)
    feats8 = compute_peer_opp_features(
        env, snap, 1, opts1, valid1, proactive_trigger_s=5.0, expiring_trigger_s=10.0, out_dim=8
    )
    assert feats8.shape == (3, 8)
    # KEEP 保持全 0
    assert torch.allclose(feats8[0], torch.zeros((8,)))
    # ROUTE 槽均被识别为临期流 (min_life=6 <= 10, rem_tx=20 > 6) -> urgency=0.4
    assert feats8[1, 5].item() == pytest.approx(1.0)
    assert feats8[2, 5].item() == pytest.approx(1.0)
    assert feats8[1, 6].item() == pytest.approx(0.4, abs=1e-5)
    # 留在 e_busy 解堵为 0；切换到 e_alt_a 释放 e_busy 可立即解锁流 2 -> relief = log1p(1)
    assert feats8[1, 7].item() == pytest.approx(0.0, abs=1e-6)
    assert feats8[2, 7].item() == pytest.approx(math.log1p(1.0), abs=1e-5)
    # 验证 out_dim=5 向后切片截断
    feats5 = compute_peer_opp_features(
        env, snap, 1, opts1, valid1, expiring_trigger_s=10.0, out_dim=5
    )
    assert torch.allclose(feats5, feats8[:, :5])

    # 2) 验证临期流路径内去均值门控：两合法路由残差均值归零且差值完全保留，KEEP 恒为 0
    m = build_actor_critic(
        "r3_hetero", 32, enable_peer_opp_head=True, peer_opp_dim=8, center_expiring_peer_opp=True
    ).eval()
    with torch.no_grad():
        m.actor_peer_head.linear.weight.copy_(torch.tensor([[-1.0, -1.0, 0.0, 0.0, 0.0, -2.0, -1.0, 1.0]]))
        base_logits = torch.tensor([0.0, 1.0, 1.2])
        centered_logits = apply_peer_and_hierarchical_logits(
            m,
            base_logits,
            torch.tensor([True, True, True]),
            False,
            torch.zeros((20,)),
            feats8,
        )
        raw_res = m.actor_peer_head(feats8)
    # KEEP 未受影响；两合法 ROUTE 修正后均值为 0（之和为 0），且差值等于 raw_res[2] - raw_res[1]
    assert centered_logits[0].item() == pytest.approx(0.0, abs=1e-6)
    delta_routes = centered_logits[1:] - base_logits[1:]
    assert delta_routes.sum().item() == pytest.approx(0.0, abs=1e-5)
    assert (delta_routes[1] - delta_routes[0]).item() == pytest.approx(
        (raw_res[2] - raw_res[1]).item(), abs=1e-5
    )

    # 3) 验证仅 1 条合法预切换路由时去均值后残差严格归零（绝不拦阻唯一保命路）
    single_mask = torch.tensor([True, False, True])
    with torch.no_grad():
        single_logits = apply_peer_and_hierarchical_logits(
            m, base_logits, single_mask, False, torch.zeros((20,)), feats8
        )
    assert single_logits[2].item() == pytest.approx(base_logits[2].item(), abs=1e-6)

    # 4) 验证旧 5 维 ActorPeerHead 检查点通过 load_policy 自动推断 in_dim=5 严格加载
    legacy_m = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=True, peer_opp_dim=5)
    legacy_cfg = TrainConfig(arch="r3_hetero", hidden_dim=32, enable_peer_opp_head=True)
    legacy_cfg_dict = {k: v for k, v in legacy_cfg.__dict__.items() if k != "peer_opp_dim"}
    ckpt_p = tmp_path / "legacy_5d.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in legacy_m.state_dict().items()},
            "config": legacy_cfg_dict,
        },
        ckpt_p,
    )
    pol_loaded = load_policy(ckpt_p, device="cpu")
    assert pol_loaded.model.actor_peer_head is not None
    assert pol_loaded.model.actor_peer_head.in_dim == 5


def test_hierarchical_head_invariance_equivalence_and_grad():
    """验证分层动作头大类概率与候选路径数 M 无关、单样本与合批计算等价且存在端到端梯度。"""
    from leo_routing.learning.hetero_model import apply_peer_and_hierarchical_logits

    model = build_actor_critic(
        "r3_hetero",
        32,
        enable_peer_opp_head=True,
        peer_opp_dim=8,
        center_expiring_peer_opp=True,
        enable_hierarchical_head=True,
        hier_route_bias_init=(-3.5, 1.5, 2.0, -2.5),
    ).eval()
    assert model.actor_hier_route_bias is not None

    # 对称基础 logits=0 下，无论 M=1 还是 M=7，稳态流 (regime=0) P(ROUTE) 均精确等于 sigmoid(-3.5)
    expected_p_stable = 1.0 / (1.0 + math.exp(3.5))
    x_f_stable = torch.zeros((20,), dtype=torch.float32)
    x_f_stable[5] = 1.0
    x_f_stable[10] = 0.5
    with torch.no_grad():
        for m_routes in (1, 3, 7):
            a_len = 1 + m_routes
            logits_0 = torch.zeros((a_len,), dtype=torch.float32)
            mask = torch.ones((a_len,), dtype=torch.bool)
            out = apply_peer_and_hierarchical_logits(
                model, logits_0, mask, False, x_f_stable, torch.zeros((a_len, 8))
            )
            probs = out.softmax(dim=-1)
            assert probs[1:].sum().item() == pytest.approx(expected_p_stable, abs=1e-5)

    # 验证双边随机/真实拓扑上 sample_round + _forward_actor_chunk_masked_logits 严格数值一致且反传梯度非零
    default_env, geom, traffic, _ = make_two_flow_contention_scenario(
        7, {"mode": "handover_contention", "primary_pat_s": 2.0, "delta_s": 2.0, "backup_d_s": 5.0}
    )
    env = RoutingEnv(default_env, geom, traffic)
    with torch.no_grad():
        model.actor_peer_head.linear.weight.fill_(0.2)
        model.actor_peer_head.mlp[2].weight.fill_(0.1)
    rollout = collect_rollout(
        env,
        model,
        6,
        TrainConfig(
            rollout_steps=6,
            hidden_dim=32,
            enable_peer_opp_head=True,
            peer_opp_dim=8,
            center_expiring_peer_opp=True,
            enable_hierarchical_head=True,
        ),
    )
    flat_samples = [
        s for ev in rollout.flow_samples for s in ev if int(s.mask.sum()) > 1
    ]
    assert flat_samples
    chunks = _prepare_actor_chunks_cpu(flat_samples, chunk_size=32)
    with torch.no_grad():
        merged_logits, _, _ = _forward_actor_chunk_masked_logits(model, chunks[0])
        merged_lp = merged_logits.log_softmax(dim=-1)
        for row_i, s in enumerate(flat_samples):
            dist_s = model.masked_distribution(
                s.graph, s.flow_index, s.mask, peer_opp_features=s.peer_opp_features
            )
            m_len = int(s.mask.shape[0])
            assert torch.allclose(merged_lp[row_i, :m_len][s.mask], dist_s.logits[s.mask], atol=1e-5)

    # 校验梯度能顺利回传到 actor_hier_route_bias 与 actor_peer_head
    model.train()
    actor_params, _ = split_actor_critic_params(model)
    assert id(model.actor_hier_route_bias) in {id(p) for p in actor_params}
    logits_tr, acts_t, _ = _forward_actor_chunk_masked_logits(model, chunks[0])
    loss = -logits_tr.log_softmax(dim=-1).gather(1, acts_t.unsqueeze(1)).mean()
    loss.backward()
    assert model.actor_hier_route_bias.grad is not None
    assert float(model.actor_hier_route_bias.grad.abs().sum().item()) > 0.0
    assert model.actor_peer_head.linear.weight.grad is not None
    assert float(model.actor_peer_head.linear.weight.grad.abs().sum().item()) > 0.0


def test_hierarchical_two_stage_greedy_decoding():
    """验证分层动作头确定性评估执行两阶段分层贪心，消除 M 路均摊压死 ROUTE 的缺陷。"""
    from torch.distributions import Categorical
    from leo_routing.learning.trainer import _select_action_index

    # 1) has_cancel=False: KEEP=0.30, 8 条 ROUTE 合计 0.70 (其中槽位 3 为 0.095 略高于其余 0.086428...)
    probs_a = torch.tensor([0.30, 0.0864285, 0.0864285, 0.095, 0.0864285, 0.0864285, 0.0864285, 0.0864285, 0.086429])
    dist_a = Categorical(probs=probs_a)
    # 旧平面 argmax 会误选 KEEP (0)；新两阶段分层贪心先判 P(ROUTE)=0.70 > 0.30 再选最优 ROUTE 槽位 3
    assert int(_select_action_index(dist_a, deterministic=True, enable_hierarchical_head=False, has_cancel=False)) == 0
    assert int(_select_action_index(dist_a, deterministic=True, enable_hierarchical_head=True, has_cancel=False)) == 3

    # 2) has_cancel=True: KEEP=0.25, CANCEL=0.35, 3 条 ROUTE 合计 0.40 -> 应选最高 ROUTE 槽位 4
    dist_b = Categorical(probs=torch.tensor([0.25, 0.35, 0.12, 0.10, 0.18]))
    assert int(_select_action_index(dist_b, deterministic=True, enable_hierarchical_head=True, has_cancel=True)) == 4

    # 3) has_cancel=True 且 P(CANCEL)=0.55 最大 -> 应选 CANCEL (1)
    dist_c = Categorical(probs=torch.tensor([0.20, 0.55, 0.10, 0.15]))
    assert int(_select_action_index(dist_c, deterministic=True, enable_hierarchical_head=True, has_cancel=True)) == 1

    # 4) P(KEEP)=0.80 > P(ROUTE)=0.20 -> 保持稳定不乱切，选 KEEP (0)
    dist_d = Categorical(probs=torch.tensor([0.80, 0.12, 0.08]))
    assert int(_select_action_index(dist_d, deterministic=True, enable_hierarchical_head=True, has_cancel=False)) == 0


def test_pat_annealing_schedule_and_hier_bias_init_passthrough():
    """验证冷建链 PAT 退火调度边界值，以及 TrainConfig 列表形 hier_route_bias_init 透传到模型。"""
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import scheduled_pat_start_weight
    from leo_routing.learning.trainer import TrainConfig

    cfg_none = TrainConfig(updates=10, train_pat_start_weight=None, train_pat_start_weight_final=0.0)
    assert scheduled_pat_start_weight(cfg_none, 0) is None

    cfg_const = TrainConfig(updates=10, train_pat_start_weight=0.15, train_pat_start_weight_final=None)
    assert scheduled_pat_start_weight(cfg_const, 0) == pytest.approx(0.15)
    assert scheduled_pat_start_weight(cfg_const, 9) == pytest.approx(0.15)

    # 11 轮更新 (idx 0..10)，前半程 0..5 维持 0.15，后半程 5..10 线性退火到 0.0
    cfg_anneal = TrainConfig(
        updates=11,
        train_pat_start_weight=0.15,
        train_pat_start_weight_final=0.0,
        train_pat_start_anneal_start_ratio=0.5,
    )
    assert scheduled_pat_start_weight(cfg_anneal, 0) == pytest.approx(0.15)
    assert scheduled_pat_start_weight(cfg_anneal, 5) == pytest.approx(0.15)
    assert scheduled_pat_start_weight(cfg_anneal, 7) == pytest.approx(0.09)
    assert scheduled_pat_start_weight(cfg_anneal, 10) == pytest.approx(0.0)

    # 模拟 JSON 反序列化传入 list，TrainConfig 应规范化为 tuple 且透传给分层偏置参数
    cfg_hier = TrainConfig(
        enable_hierarchical_head=True,
        hier_route_bias_init=[-3.5, 2.5, 2.0, -2.5],  # type: ignore[arg-type]
    )
    assert cfg_hier.hier_route_bias_init == (-3.5, 2.5, 2.0, -2.5)
    model = build_actor_critic(
        hidden_dim=32,
        enable_hierarchical_head=cfg_hier.enable_hierarchical_head,
        hier_route_bias_init=cfg_hier.hier_route_bias_init,
    )
    assert model.actor_hier_route_bias is not None
    assert model.actor_hier_route_bias.detach().tolist() == pytest.approx([-3.5, 2.5, 2.0, -2.5])


def test_pat_start_early_stop_anneal_schedule():
    """验证捕获惩罚早停非零下限退火：25%–50% 线性退火，后 50% 保持终值常量，并拒绝非法区间。"""
    from leo_routing.learning.parallel import scheduled_pat_start_weight
    from leo_routing.learning.trainer import TrainConfig

    cfg_early = TrainConfig(
        updates=201,
        train_pat_start_weight=0.20,
        train_pat_start_weight_final=0.10,
        train_pat_start_anneal_start_ratio=0.25,
        train_pat_start_anneal_end_ratio=0.50,
    )
    assert scheduled_pat_start_weight(cfg_early, 0) == pytest.approx(0.20)
    assert scheduled_pat_start_weight(cfg_early, 50) == pytest.approx(0.20)
    assert scheduled_pat_start_weight(cfg_early, 75) == pytest.approx(0.15)
    assert scheduled_pat_start_weight(cfg_early, 100) == pytest.approx(0.10)
    assert scheduled_pat_start_weight(cfg_early, 150) == pytest.approx(0.10)
    assert scheduled_pat_start_weight(cfg_early, 200) == pytest.approx(0.10)

    with pytest.raises(ValueError):
        TrainConfig(
            train_pat_start_anneal_start_ratio=0.6,
            train_pat_start_anneal_end_ratio=0.4,
        )
    for bad in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError):
            TrainConfig(train_pat_start_anneal_end_ratio=bad)


def test_wo_peer_msg_and_no_peer_head_zero_peer_leak():
    """验证关闭底层同伴消息 (wo_peer_msg) 与顶层同伴头后，同伴存在与否对 Actor 打分零泄漏。"""
    from leo_routing.experiment.phase3 import _build_mappo_config

    cfg_abl = _build_mappo_config(
        {"training": {"enable_peer_opp_head": False}},
        "wo_peer_msg",
        seed=7,
        updates=10,
        rollout_steps=None,
        device="cpu",
    )
    assert cfg_abl.arch == "r3_hetero"
    assert cfg_abl.ablate_share is True and cfg_abl.ablate_port is True
    assert cfg_abl.enable_peer_opp_head is False

    edges = (Edge(0, 0, 1, 0), Edge(0, 1, 2, 0), Edge(0, 1, 1, 1), Edge(1, 0, 2, 1))
    geom = _ContentionMiniGeometry(edges)
    cfg = EnvConfig(delta_t=1.0, pat_duration=1.0, light_speed=1.0, event_driven=True, channel_slots=4)

    env_two = RoutingEnv(cfg, geom, ScriptedTraffic())
    env_two.add_flow(Flow(1, 0, 2, 0.0, 20.0, 20.0, 1.0))
    env_two.add_flow(Flow(2, 0, 2, 0.0, 20.0, 20.0, 1.0))
    snap_two = btrdr_candidate_snapshot(env_two.observe(), max_paths=4)
    g_two = build_hetero_graph(snap_two, allow_cancel=True, use_lookahead=True, compact_edges=True)

    env_one = RoutingEnv(cfg, geom, ScriptedTraffic())
    env_one.add_flow(Flow(1, 0, 2, 0.0, 20.0, 20.0, 1.0))
    snap_one = btrdr_candidate_snapshot(env_one.observe(), max_paths=4)
    g_one = build_hetero_graph(snap_one, allow_cancel=True, use_lookahead=True, compact_edges=True)

    idx_two = g_two.flow_ids.index(1)
    idx_one = g_one.flow_ids.index(1)
    mask_two = torch.tensor(env_two.can_preview_actions(snap_two, 1, g_two.actions[idx_two]), dtype=torch.bool)
    mask_one = torch.tensor(env_one.can_preview_actions(snap_one, 1, g_one.actions[idx_one]), dtype=torch.bool)

    torch.manual_seed(123)
    for use_hier in (False, True):
        model = build_actor_critic(
            hidden_dim=32,
            ablate_share=True,
            ablate_port=True,
            enable_peer_opp_head=False,
            enable_hierarchical_head=use_hier,
            hier_route_bias_init=(-3.5, 2.5, 2.0, -2.5),
        )
        model.eval()
        with torch.no_grad():
            d_two = model.masked_distribution(g_two, idx_two, mask_two)
            d_one = model.masked_distribution(g_one, idx_one, mask_one)
        assert torch.allclose(d_two.logits, d_one.logits, atol=1e-5)


