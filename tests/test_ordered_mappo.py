"""验证 v12 的轮内排列、物理掩码、回放与折扣训练入口。"""

import math
import random

import pytest

torch = pytest.importorskip("torch")

from leo_routing.core.models import Action, Edge
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.learning.hetero_model import HeteroFlowActorCritic
from leo_routing.learning.trainer import TrainConfig, load_policy, sample_round, train
from leo_routing.scenario.traffic import ScriptedTraffic
from test_environment import TestGeometry, task


def make_round_env(durations, *, flows, heartbeat, slots=4):
    """提供确定性 PAT 小场景，便于独立复算轮内资源和成本。"""
    config = EnvConfig(event_driven=True, delta_t=heartbeat, channel_slots=slots,
                       weights=CostWeights(switch=0, pat_start=0, invalid=0, rejection=0),
                       allow_rejection=False, generate_candidates=False)
    return RoutingEnv(config, TestGeometry(durations), ScriptedTraffic(flows),
                      sample_pat=lambda edge, time, nominal, rng: (durations[edge], True))


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_terminal_mask_under_either_order(order):
    """先到轮次的流占用终端，另一个方向立即不可行。"""
    edges = [Edge(0, 0, 1, 0), Edge(0, 0, 2, 0)]
    env = make_round_env(dict.fromkeys(edges, 2), flows=[task(0), task(1, destination=2)], heartbeat=1)
    first, second = order
    snapshot = env.observe()
    preview = env.preview_action(snapshot, first, Action.route((edges[first],)))
    assert env.preview_action(preview, second, Action.route((edges[second],))) is None
    assert snapshot.occupied_slots == {}
    result = env.step({first: Action.route((edges[first],)), second: Action.keep()}, order=order)
    assert result.events["invalid"] == 0
    assert result.snapshot.occupied_slots == {edges[first]: 1}


def test_cancel_releases_slot_and_discounted_wait():
    """取消后可在同一轮重新绑定终端，同时保留真实物理秒计费。"""
    current, other = Edge(0, 0, 1, 0), Edge(0, 0, 2, 0)
    env = make_round_env({current: 8, other: 9}, flows=[task(0), task(1, destination=2)], heartbeat=1)
    env.step({0: Action.route((current,)), 1: Action.keep()}, order=(0, 1))
    result = env.step({0: Action.cancel(), 1: Action.route((other,))}, order=(0, 1), discount_rate=0.5)
    assert result.events["invalid"] == 0
    assert result.snapshot.occupied_slots == {other: 1}
    assert result.discounted_reward == pytest.approx(-2 * (-math.expm1(-0.5)) / 0.5)


def test_random_round_replay_and_training(tmp_path):
    """排序种子独立于 Actor，存下的掩码可精确重放对应概率。"""
    edge = Edge(0, 0, 1, 0)
    env = make_round_env({edge: 1}, flows=[task(0), task(1)], heartbeat=1, slots=1)
    snapshot = env.observe()
    snapshot.candidates = {0: [(edge,)], 1: [(edge,)]}
    model = HeteroFlowActorCritic(8, arch="r3_hetero")
    with torch.no_grad():
        order, actions, samples = sample_round(
            env, model, snapshot, random.Random(3), "random", arch="r3_hetero"
        )
        assert order == tuple(random.Random(3).sample([0, 1], 2))
        for sample in samples:
            distribution = model.masked_distribution(sample.graph, sample.flow_index, sample.mask)
            assert float(distribution.log_prob(torch.tensor(sample.action_index))) == pytest.approx(
                sample.old_log_prob
            )
    assert env.step(actions, order=order).events["invalid"] == 0
    # 测试环境不自动生成候选，显式挂接候选以覆盖 Actor 和 Critic 的梯度路径。
    observe = env.observe

    def observe_with_candidates():
        state = observe()
        state.candidates = {fid: [(edge,)] for fid in state.flows}
        return state

    env.observe = observe_with_candidates
    summary = train(
        env,
        TrainConfig(
            rollout_steps=4,
            updates=1,
            epochs=1,
            hidden_dim=8,
            order_mode="random",
            order_seed=3,
            btrdr_candidates=False,
            arch="r3_hetero",
        ),
        tmp_path,
    )
    assert math.isfinite(summary["last_update"]["loss"])
    policy = load_policy(tmp_path / "checkpoint.pt", order_seed=9)
    assert policy.step(env, env.observe()).events["invalid"] == 0


def test_random_order_respects_shared_slot_capacity():
    """两流共享一条边时，先行动者占用唯一槽位，另一流留在等待态。"""
    edge = Edge(0, 0, 1, 0)
    env = make_round_env({edge: 2}, flows=[task(0), task(1)], heartbeat=1, slots=1)
    order = tuple(random.Random(4).sample([0, 1], 2))
    first, second = order
    preview = env.preview_action(env.observe(), first, Action.route((edge,)))
    assert env.preview_action(preview, second, Action.route((edge,))) is None
    result = env.step({first: Action.route((edge,)), second: Action.keep()}, order=order)
    assert result.snapshot.occupied_slots == {edge: 1}
    assert result.events["invalid"] == 0


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("lookahead", [False, True])
def test_incremental_graph_matches_rebuild(compact, lookahead):
    """逐流比较所有特征及紧凑索引，覆盖取消、共享槽位、候选退出和空路径集。"""
    from dataclasses import fields, replace
    from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph

    shared, alternate = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    env = make_round_env({shared: 8, alternate: 9},
                         flows=[task(0), task(1), task(2)], heartbeat=1)
    env.step({0: Action.route((shared,)), 1: Action.keep(), 2: Action.keep()}, order=(0, 1, 2))
    state = env.observe()
    state.candidates = {0: [(alternate,)], 1: [(shared,)], 2: [(shared,)]}
    cache = RoundGraphCache(state)
    choices = [(0, Action.cancel()), (2, Action.route((shared,))), (1, Action.keep())]
    for step in range(len(choices) + 1):
        kwargs = dict(compact_edges=compact, use_lookahead=lookahead)
        expected = build_hetero_graph(state, **kwargs)
        actual = build_hetero_graph(state, round_cache=cache, **kwargs)
        for field in fields(expected):
            left, right = getattr(expected, field.name), getattr(actual, field.name)
            if isinstance(left, torch.Tensor):
                assert torch.equal(left, right), field.name
            else:
                assert left == right, field.name
        if step < len(choices):
            fid, choice = choices[step]
            after = env.preview_action(state, fid, choice)
            cache.advance(state, after, fid)
            state = replace(after, candidates={k: v for k, v in state.candidates.items() if k != fid})


@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
def test_packed_rollout_update_matches_unpacked(clip_mode):
    """验证 Worker 侧 PackedRollout 打包更新与原始 Rollout 更新参数和诊断严格数值等价。"""
    from copy import deepcopy
    from leo_routing.learning.batching import pack_rollout_for_ipc
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import TrainConfig, collect_rollout, split_actor_critic_params

    edge = Edge(0, 0, 1, 0)
    alt = Edge(0, 1, 1, 1)
    env0 = make_round_env({edge: 8, alt: 9}, flows=[task(0), task(1)], heartbeat=1)
    env1 = make_round_env({edge: 8, alt: 9}, flows=[task(0), task(1)], heartbeat=2)

    torch.manual_seed(11)
    m_ref = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    m_pack = deepcopy(m_ref)

    cfg = TrainConfig(
        rollout_steps=3,
        updates=1,
        epochs=2,
        hidden_dim=16,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        device="cpu",
    )
    r0 = collect_rollout(env0, m_ref, 3, cfg, random.Random(3))
    r1 = collect_rollout(env1, m_ref, 3, cfg, random.Random(5))
    packed = [
        pack_rollout_for_ipc(r, arch=cfg.arch, clip_mode=cfg.clip_mode, chunk_size=2)
        for r in (r0, r1)
    ]

    ap_ref, cp_ref = split_actor_critic_params(m_ref)
    ao_ref = torch.optim.Adam(ap_ref, lr=cfg.learning_rate)
    co_ref = torch.optim.Adam(cp_ref, lr=cfg.learning_rate)
    diag_ref = update_mappo_from_rollouts(
        m_ref, ao_ref, co_ref, ap_ref, cp_ref, [r0, r1], cfg, chunk_size=2
    )

    ap_pack, cp_pack = split_actor_critic_params(m_pack)
    ao_pack = torch.optim.Adam(ap_pack, lr=cfg.learning_rate)
    co_pack = torch.optim.Adam(cp_pack, lr=cfg.learning_rate)
    diag_pack = update_mappo_from_rollouts(
        m_pack, ao_pack, co_pack, ap_pack, cp_pack, packed, cfg, chunk_size=2
    )

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_pack.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    for key in (
        "loss",
        "actor_loss",
        "value_loss",
        "entropy",
        "actor_gradient_norm",
        "critic_gradient_norm",
        "clip_fraction",
        "approx_kl",
        "joint_log_ratio_abs_mean",
        "mean_k_flows",
        "mean_candidates_per_flow",
        "masked_candidate_ratio",
        "only_keep_ratio",
        "only_keep_or_cancel_ratio",
    ):
        assert diag_pack[key] == pytest.approx(diag_ref[key], abs=1e-5, rel=1e-5), key
    assert diag_pack["clip_fraction_by_k"] == diag_ref["clip_fraction_by_k"]


def test_can_preview_action_matches_preview_action_and_execute_ordered():
    """验证 can_preview_action 对 KEEP/ROUTE/CANCEL 均与 preview_action is not None 严格一致。"""
    edge = Edge(0, 0, 1, 0)
    alt = Edge(0, 1, 1, 1)
    bad = Edge(0, 0, 2, 0)
    env = make_round_env({edge: 2, alt: 3}, flows=[task(0), task(1)], heartbeat=1, slots=1)
    snap0 = env.observe()
    for opt in (Action.keep(), Action.route((edge,)), Action.route((alt,)), Action.route((bad,))):
        assert env.can_preview_action(snap0, 0, opt) is (env.preview_action(snap0, 0, opt) is not None)
    assert env.can_preview_action(snap0, 0, Action.route((edge,))) is True
    assert env.can_preview_action(snap0, 0, Action.route((bad,))) is False

    # 流 0 占用 edge 后，流 1 对 edge 冲突而对 alt 可行
    snap1 = env.preview_action(snap0, 0, Action.route((edge,)))
    assert snap1 is not None
    assert env.can_preview_action(snap1, 1, Action.route((edge,))) is False
    assert env.can_preview_action(snap1, 1, Action.route((alt,))) is True
    assert env.can_preview_action(snap1, 0, Action.cancel()) is True

    # _execute_ordered 实际启动 PAT（pat_starts > 0）
    res = env.step({0: Action.route((edge,)), 1: Action.route((alt,))}, order=(0, 1))
    assert res.events["pat_starts"] == 2
    assert res.events["invalid"] == 0


@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
@pytest.mark.parametrize("use_packed", [False, True])
def test_minibatch_ppo_update_in_parallel(clip_mode, use_packed):
    """验证并行引擎支持 per_flow/joint 与未打包/打包路径的多 minibatch PPO 更新及边界截断。"""
    import math
    from copy import deepcopy
    from leo_routing.learning.batching import pack_rollout_for_ipc
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import TrainConfig, collect_rollout, split_actor_critic_params

    for bad_mb in (0, -2, True):
        with pytest.raises(ValueError, match="num_minibatches"):
            TrainConfig(num_minibatches=bad_mb)

    edge = Edge(0, 0, 1, 0)
    alt = Edge(0, 1, 1, 1)
    env0 = make_round_env({edge: 8, alt: 9}, flows=[task(0), task(1)], heartbeat=1)
    env1 = make_round_env({edge: 8, alt: 9}, flows=[task(0), task(1)], heartbeat=2)

    torch.manual_seed(17)
    model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    init_state = deepcopy({k: v.clone() for k, v in model.state_dict().items()})

    cfg = TrainConfig(
        rollout_steps=6,
        updates=1,
        epochs=2,
        hidden_dim=16,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        num_minibatches=4,
        device="cpu",
    )
    r0 = collect_rollout(env0, model, 6, cfg, random.Random(3))
    r1 = collect_rollout(env1, model, 6, cfg, random.Random(5))
    inputs = (
        [pack_rollout_for_ipc(r, arch=cfg.arch, clip_mode=cfg.clip_mode, chunk_size=2) for r in (r0, r1)]
        if use_packed
        else [r0, r1]
    )

    ap, cp = split_actor_critic_params(model)
    ao = torch.optim.Adam(ap, lr=cfg.learning_rate)
    co = torch.optim.Adam(cp, lr=cfg.learning_rate)
    diag = update_mappo_from_rollouts(model, ao, co, ap, cp, inputs, cfg, chunk_size=2)

    assert diag["num_minibatches"] == 4
    for key in (
        "loss",
        "actor_loss",
        "value_loss",
        "entropy",
        "actor_gradient_norm",
        "critic_gradient_norm",
        "clip_fraction",
        "approx_kl",
        "joint_log_ratio_abs_mean",
    ):
        assert math.isfinite(diag[key]), key
    assert 0.0 <= diag["clip_fraction"] <= 1.0
    assert diag["clip_fraction_by_k"]

    actor_steps = int(ao.state[ap[0]]["step"])
    critic_steps = int(co.state[cp[0]]["step"])
    assert actor_steps == cfg.epochs * 4
    assert critic_steps == cfg.epochs * 4
    assert any(
        not torch.equal(init_state[k], v) for k, v in model.state_dict().items()
    )

    # num_minibatches 超过实际分块数时应自动截断为可用块数并保持指标有限
    cfg_over = TrainConfig(
        rollout_steps=6,
        updates=1,
        epochs=1,
        hidden_dim=16,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        num_minibatches=99,
        device="cpu",
    )
    diag_over = update_mappo_from_rollouts(model, ao, co, ap, cp, inputs, cfg_over, chunk_size=2)
    assert diag_over["num_minibatches"] == 99
    assert math.isfinite(diag_over["loss"])
    assert int(ao.state[ap[0]]["step"]) > actor_steps
    assert int(co.state[cp[0]]["step"]) > critic_steps


def test_bc_warmup_actor_from_btrdr(tmp_path):
    """验证 BTRDR-Rand 行为克隆热启字段校验、loss 下降与 train_parallel_mappo 集成。"""
    import math
    from leo_routing.learning.parallel import train_parallel_mappo
    from leo_routing.learning.trainer import TrainConfig

    for bad_val, field in ((-1, "bc_warmup_steps"), (True, "bc_warmup_steps"), (0, "bc_epochs"), (0.0, "bc_learning_rate")):
        with pytest.raises(ValueError, match=field):
            TrainConfig(**{field: bad_val})

    raw_config = {
        "scenario": {
            "kind": "small_constellation",
        },
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "lookahead": 20.0,
            "max_paths": 4,
            "max_hops": 6,
            "switch_protocol": "make_before_break",
            "allow_rejection": False,
            "event_driven": True,
            "channel_slots": 4,
            "weights": {
                "waiting": 1.0,
                "interruption": 2.0,
                "latency": 0.1,
                "rejection": 0.0,
                "switch": 0.1,
                "pat_start": 0.05,
                "invalid": 0.0,
            },
        },
    }
    cfg = TrainConfig(
        rollout_steps=4,
        updates=1,
        epochs=1,
        num_minibatches=2,
        hidden_dim=16,
        arch="r3_hetero",
        btrdr_candidates=True,
        bc_warmup_steps=6,
        bc_epochs=6,
        bc_learning_rate=5e-3,
        device="cpu",
    )
    summary = train_parallel_mappo(raw_config, cfg, tmp_path / "bc_run", num_workers=1)
    assert "bc_warmup" in summary
    bc = summary["bc_warmup"]
    for key in (
        "n_samples",
        "n_keep",
        "n_route",
        "route_weight",
        "init_bc_loss",
        "final_bc_loss",
        "keep_acc",
        "route_acc",
        "bc_seconds",
    ):
        assert key in bc
        assert math.isfinite(bc[key]), key
    assert bc["n_samples"] > 0
    assert bc["final_bc_loss"] < bc["init_bc_loss"]
    assert summary["actor_parameter_l2_change"] > 0.0


def test_critic_warmup_freezes_actor_updates():
    """验证 critic_warmup_updates 校验，且 update_actor=False 时严格冻结 Actor 仅更新 Critic。"""
    import math
    from copy import deepcopy
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import TrainConfig, collect_rollout, split_actor_critic_params

    for bad_val in (-1, True):
        with pytest.raises(ValueError, match="critic_warmup_updates"):
            TrainConfig(critic_warmup_updates=bad_val)

    edge = Edge(0, 0, 1, 0)
    alt = Edge(0, 1, 1, 1)
    env = make_round_env({edge: 8, alt: 9}, flows=[task(0), task(1)], heartbeat=1)

    torch.manual_seed(23)
    model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    init_actor = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("actor_")}
    init_critic = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("critic_")}

    cfg = TrainConfig(
        rollout_steps=6,
        updates=1,
        epochs=2,
        num_minibatches=2,
        hidden_dim=16,
        arch="r3_hetero",
        btrdr_candidates=True,
        critic_warmup_updates=1,
        device="cpu",
    )
    rollout = collect_rollout(env, model, 6, cfg, random.Random(3))
    ap, cp = split_actor_critic_params(model)
    ao = torch.optim.Adam(ap, lr=cfg.learning_rate)
    co = torch.optim.Adam(cp, lr=cfg.learning_rate)

    diag = update_mappo_from_rollouts(
        model, ao, co, ap, cp, [rollout], cfg, chunk_size=2, update_actor=False
    )
    assert diag["actor_updated"] is False
    assert diag["actor_gradient_norm"] == 0.0
    assert math.isfinite(diag["value_loss"]) and diag["value_loss"] >= 0.0
    assert len(ao.state) == 0
    assert int(co.state[cp[0]]["step"]) > 0
    for n, p in model.named_parameters():
        if n.startswith("actor_"):
            assert torch.equal(init_actor[n], p), n
    assert any(not torch.equal(init_critic[n], p) for n, p in model.named_parameters() if n.startswith("critic_"))





def test_deterministic_round_skips_graph_for_forced_keep():
    """首流用完唯一槽位后，次流直接 KEEP，并保留动作掩码及诊断。"""
    edge = Edge(0, 0, 1, 0)
    env = make_round_env({edge: 2}, flows=[task(0), task(1)], heartbeat=1, slots=1)
    snapshot = env.observe()
    snapshot.candidates = {0: [(edge,)], 1: [(edge,)]}

    class PreferRoute:
        def masked_distribution(self, graph, index, mask):
            # 唯一合法动作的流直接提交，模型只应收到首流。
            assert graph.flow_ids[index] == 0
            return torch.distributions.Categorical(logits=torch.tensor([0.0, 1.0]))

    order, actions, samples = sample_round(
        env, PreferRoute(), snapshot, random.Random(17), "arrival",
        deterministic=True, save_forced_graph=False,
    )

    assert order == (0, 1)
    assert actions == {0: Action.route((edge,)), 1: Action.keep()}
    assert samples[1].graph is None
    assert samples[1].mask.tolist() == [True, False]
    assert samples[1].old_log_prob == 0.0
    assert samples[1].only_keep and samples[1].masked_candidates == 1
    assert env.step(actions, order=order).events["invalid"] == 0


def test_parallel_collect_profile_and_r3_chunk_limits():
    """真实 spawn/IPC 路径核对逐 worker 片段、计时开关与预合批配置。"""
    from dataclasses import replace

    from leo_routing.learning.parallel import ParallelRolloutPool

    raw = {"scenario": {"kind": "two_flow"}, "environment": {"event_driven": True}}
    model = HeteroFlowActorCritic(8, arch="r3_hetero")
    base = TrainConfig(hidden_dim=8)
    measured = replace(base, profile_collect=True, r3_chunk_size=2,
                       r3_max_demands_per_chunk=1)
    with ParallelRolloutPool(raw, base, num_workers=2) as normal:
        expected, regular_stats = normal.collect(model, [4, 5])
        assert normal.last_collect_profile is None
        assert all("profile" not in row for row in regular_stats)

    with ParallelRolloutPool(raw, measured, num_workers=2) as profiled:
        actual, stats = profiled.collect(model, [4, 5])
        assert profiled.last_collect_profile["collect_wall_s"] > 0
        for source, packed, row in zip(expected, actual, stats):
            assert packed.rewards == source.rewards
            assert packed.sample_old_lps == source.sample_old_lps
            assert packed.event_sample_ranges == source.event_sample_ranges
            assert all(chunk[3] <= 2 for chunk in packed.critic_chunks_cpu)
            for (start, end), chunk in zip(packed.actor_spans, packed.actor_chunks_cpu):
                assert end - start <= 2
                assert end - start == 1 or chunk[0].demand_flow_idx.numel() <= 1
            timing = row["profile"]
            assert timing["sum_k"] == packed.total_flows
            assert timing["sum_k2"] == sum((end-start)**2 for start, end in packed.event_sample_ranges)
            assert timing["busy_s"] > 0
            assert timing["weight_receive_s"] >= 0
            assert timing["worker_unattributed_s"] >= 0
        assert any(packed.actor_chunks_cpu for packed in actual)


def test_resolve_chunk_limits_by_vram(monkeypatch):
    """验证 CPU 与各档显存 CUDA 设备下 r3_hetero 和 r2_attention 的分块上限选择逻辑。"""
    from types import SimpleNamespace
    from leo_routing.learning.batching import resolve_chunk_limits

    assert resolve_chunk_limits("r3_hetero", torch.device("cpu")) == (32, 4096)
    assert resolve_chunk_limits("r2_attention", torch.device("cpu")) == (32, 1536)

    fake_gib = 12.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=int(fake_gib * (1024**3))),
    )

    expected_r3 = {
        12.0: (64, 8192),
        24.0: (512, 65536),
        40.0: (1024, 131072),
        80.0: (2048, 262144),
    }
    expected_r2 = {
        12.0: (32, 1536),
        24.0: (32, 1536),
        40.0: (48, 3072),
        80.0: (64, 4096),
    }
    cuda_dev = torch.device("cuda", 0)
    for gib in (12.0, 24.0, 40.0, 80.0):
        fake_gib = gib
        assert resolve_chunk_limits("r3_hetero", cuda_dev) == expected_r3[gib]
        assert resolve_chunk_limits("r2_attention", cuda_dev) == expected_r2[gib]


@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
def test_r3_port_cache_and_coalesce_equivalence(clip_mode):
    """验证静态端口缓存、跨块超图合并、零同步 CANCEL 掩码与历史无缓存对象兼容性。"""
    from copy import deepcopy
    from leo_routing.learning.batching import (
        _forward_actor_chunk_masked_logits,
        _merge_batched_graphs,
        _prepare_actor_chunks,
        _prepare_critic_chunks,
        _to_device_graph,
        pack_rollout_for_ipc,
        precompute_r3_port_cache,
    )
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import collect_rollout, split_actor_critic_params

    # 构造含多流并发、不同候选路径数及在建目标（混合 has_cancel=True/False）的两条独立环境
    e0 = Edge(0, 0, 1, 0)
    e1 = Edge(0, 1, 1, 1)
    e2 = Edge(0, 2, 1, 2)
    env0 = make_round_env({e0: 6, e1: 7, e2: 8}, flows=[task(0), task(1)], heartbeat=1)
    # 先为流 0 发起一次 ROUTE 使之进入 PAT 在建态（has_cancel=True），流 1 保持 KEEP（has_cancel=False）
    env0.step({0: Action.route((e0,)), 1: Action.keep()}, order=(0, 1))
    env1 = make_round_env({e0: 6, e1: 7, e2: 8}, flows=[task(1), task(2)], heartbeat=2)

    torch.manual_seed(29)
    m_base = HeteroFlowActorCritic(hidden_dim=16, arch="r3_hetero")
    m_opt = deepcopy(m_base)

    cfg = TrainConfig(
        rollout_steps=4,
        updates=1,
        epochs=2,
        hidden_dim=16,
        order_mode="random",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        num_minibatches=2,
        device="cpu",
    )
    r0 = collect_rollout(env0, m_base, 4, cfg, random.Random(3))
    r1 = collect_rollout(env1, m_base, 4, cfg, random.Random(5))

    # 1) 验证单图与跨块合并后的静态端口缓存与动态计算前向严格等价，且 ft_inv_idx 为 (N_demand, 2)
    critic_chunks_raw = _prepare_critic_chunks(r0.graphs[:2] + r1.graphs[:2], torch.device("cpu"), chunk_size=2)
    assert len(critic_chunks_raw) == 2
    cached_graphs = [precompute_r3_port_cache(c[0]) for c in critic_chunks_raw]
    for raw_c, cg in zip(critic_chunks_raw, cached_graphs):
        nd = int(raw_c[0].demand_flow_idx.shape[0])
        assert cg.ft_inv_idx is not None and cg.ft_inv_idx.shape == (nd, 2)
        assert cg.port_competitor_counts is not None and cg.port_competitor_counts.shape == (nd, 1)
        hf_raw, hp_raw, he_raw = m_base.actor_encoder.encode(raw_c[0])
        hf_c, hp_c, he_c = m_base.actor_encoder.encode(cg)
        torch.testing.assert_close(hf_raw, hf_c, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(hp_raw, hp_c, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(he_raw, he_c, atol=1e-6, rtol=1e-6)

    merged_cached, _, _ = _merge_batched_graphs(cached_graphs)
    merged_uncached, _, _ = _merge_batched_graphs([c[0] for c in critic_chunks_raw])
    assert merged_cached.ft_inv_idx is not None
    assert merged_cached.ft_inv_idx.shape == (int(merged_cached.demand_flow_idx.shape[0]), 2)
    # 与无缓存（触发动态 torch.unique 与 _distinct_port_competitor_counts）前向逐位/高精度一致
    hf_m_ref, hp_m_ref, he_m_ref = m_base.actor_encoder.encode(merged_uncached)
    hf_m_opt, hp_m_opt, he_m_opt = m_base.actor_encoder.encode(merged_cached)
    torch.testing.assert_close(hf_m_ref, hf_m_opt, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(hp_m_ref, hp_m_opt, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(he_m_ref, he_m_opt, atol=1e-6, rtol=1e-6)

    # 2) 验证无同步 torch.where 组装的 Actor 掩码 logits（归一化后即对数概率）与逐流 masked_distribution 严格一致
    samples_mix = r0.flow_samples[0] + r1.flow_samples[0]
    assert any(s.graph.has_cancel[s.flow_index] for s in samples_mix)
    assert any(not s.graph.has_cancel[s.flow_index] for s in samples_mix)
    a_chunks = _prepare_actor_chunks(samples_mix, torch.device("cpu"), chunk_size=len(samples_mix))
    masked_logits, _, _ = _forward_actor_chunk_masked_logits(m_base, a_chunks[0])
    log_probs_chunk = masked_logits - masked_logits.logsumexp(dim=-1, keepdim=True)
    for idx_s, s in enumerate(samples_mix):
        dist = m_base.masked_distribution(s.graph, s.flow_index, s.mask)
        torch.testing.assert_close(
            log_probs_chunk[idx_s, : len(s.mask)], dist.logits, atol=1e-6, rtol=1e-6
        )

    # 3) 验证缺失新字段属性的旧 HeteroGraphInput 对象可被安全前向、迁移与合并
    legacy_g = deepcopy(critic_chunks_raw[0][0])
    for attr in ("port_competitor_counts", "ft_inv_idx", "num_ft_groups"):
        delattr(legacy_g, attr)
    _ = _to_device_graph(legacy_g, torch.device("cpu"))
    _ = precompute_r3_port_cache(legacy_g)
    _ = _merge_batched_graphs([legacy_g, critic_chunks_raw[1][0]])
    hf_leg, _, _ = m_base.actor_encoder.encode(legacy_g)
    torch.testing.assert_close(hf_leg, m_base.actor_encoder.encode(critic_chunks_raw[0][0])[0])

    # 4) 验证跨 worker FFD 二次合并 + 静态端口缓存下完整 PPO 更新与基线严格数值等价
    packed_base = [
        pack_rollout_for_ipc(r, arch=cfg.arch, clip_mode=cfg.clip_mode, chunk_size=1)
        for r in (r0, r1)
    ]
    packed_opt = deepcopy(packed_base)

    ap_b, cp_b = split_actor_critic_params(m_base)
    ao_b = torch.optim.Adam(ap_b, lr=cfg.learning_rate)
    co_b = torch.optim.Adam(cp_b, lr=cfg.learning_rate)
    torch.manual_seed(123)
    diag_b = update_mappo_from_rollouts(
        m_base, ao_b, co_b, ap_b, cp_b, packed_base, cfg,
        chunk_size=2, coalesce_minibatches=False, cache_r3_port=False,
    )

    ap_o, cp_o = split_actor_critic_params(m_opt)
    ao_o = torch.optim.Adam(ap_o, lr=cfg.learning_rate)
    co_o = torch.optim.Adam(cp_o, lr=cfg.learning_rate)
    torch.manual_seed(123)
    diag_o = update_mappo_from_rollouts(
        m_opt, ao_o, co_o, ap_o, cp_o, packed_opt, cfg,
        chunk_size=2, coalesce_minibatches=True, cache_r3_port=True,
    )

    for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_opt.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
    for key in (
        "loss", "actor_loss", "value_loss", "entropy",
        "actor_gradient_norm", "critic_gradient_norm",
        "clip_fraction", "approx_kl", "joint_log_ratio_abs_mean",
    ):
        assert diag_o[key] == pytest.approx(diag_b[key], abs=1e-5, rel=1e-5), key
    assert diag_o["clip_fraction_by_k"] == diag_b["clip_fraction_by_k"]
