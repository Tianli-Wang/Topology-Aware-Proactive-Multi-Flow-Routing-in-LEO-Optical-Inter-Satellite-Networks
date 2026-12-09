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
    from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph, build_hetero_graph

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
        "n_keep_raw",
        "n_route",
        "n_route_init",
        "n_route_recover",
        "n_route_proactive",
        "route_weight",
        "init_bc_loss",
        "final_bc_loss",
        "keep_acc",
        "route_acc",
        "route_init_acc",
        "route_recover_acc",
        "route_proactive_acc",
        "bc_seconds",
    ):
        assert key in bc
        assert math.isfinite(bc[key]), key
    assert bc["n_samples"] > 0
    assert bc["n_keep"] <= bc["n_keep_raw"]
    assert bc["n_route"] == bc["n_route_init"] + bc["n_route_recover"] + bc["n_route_proactive"]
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
    from leo_routing.learning.parallel import train_parallel_mappo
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


def test_train_shaping_weights_isolated_from_checkpoint_and_eval(tmp_path):
    """验证训练期 shaping 权重仅作用于训练采样，不泄露至落盘配置、检查点与评估口径。"""
    import json
    from leo_routing.learning.parallel import apply_training_shaping_weights, train_parallel_mappo

    with pytest.raises(ValueError):
        TrainConfig(train_switch_weight=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(train_pat_start_weight=float("nan"))
    with pytest.raises(ValueError):
        TrainConfig(train_switch_weight=True)

    raw_cfg = {
        "scenario": {
            "kind": "two_flow",
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "channel_slots": 4,
            "repeat_interval_s": 15.0,
        },
        "environment": {
            "event_driven": True,
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "allow_rejection": False,
            "weights": {
                "waiting": 1.0,
                "interruption": 2.0,
                "latency": 0.0,
                "rejection": 0.0,
                "switch": 0.0,
                "pat_start": 0.0,
                "invalid": 0.0,
            },
        },
    }
    shaped = apply_training_shaping_weights(raw_cfg, switch_weight=0.6, pat_start_weight=0.3)
    assert raw_cfg["environment"]["weights"]["switch"] == 0.0
    assert raw_cfg["environment"]["weights"]["pat_start"] == 0.0
    assert shaped["environment"]["weights"]["switch"] == 0.6
    assert shaped["environment"]["weights"]["pat_start"] == 0.3

    cfg = TrainConfig(
        rollout_steps=4,
        updates=1,
        epochs=1,
        hidden_dim=16,
        arch="r3_hetero",
        device="cpu",
        train_switch_weight=0.6,
        train_pat_start_weight=0.3,
    )
    out_dir = tmp_path / "train_shaping_isolated"
    summary = train_parallel_mappo(raw_cfg, cfg, out_dir, num_workers=1)
    assert summary["environment_config"]["weights"]["switch"] == 0.0
    assert summary["environment_config"]["weights"]["pat_start"] == 0.0

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["environment"]["weights"]["switch"] == 0.0
    assert saved_cfg["environment"]["weights"]["pat_start"] == 0.0
    assert saved_cfg["training"]["train_switch_weight"] == 0.6
    assert saved_cfg["training"]["train_pat_start_weight"] == 0.3

    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["environment_config"]["weights"]["switch"] == 0.0
    assert ckpt["environment_config"]["weights"]["pat_start"] == 0.0


def test_critic_steady_state_bias_calibration(tmp_path):
    """验证稳态 Critic 偏置预校准：精确平移 Critic 输出、保持与重新前向数值等价，并正常落盘 summary。"""
    from leo_routing.learning.parallel import (
        calibrate_critic_steady_state_bias,
        collect_rollout,
        train_parallel_mappo,
    )

    e0 = Edge(0, 0, 1, 0)
    env = make_round_env({e0: 1}, flows=[task(0), task(1)], heartbeat=1)
    torch.manual_seed(11)
    model = HeteroFlowActorCritic(hidden_dim=16, arch="r3_hetero")
    cfg = TrainConfig(
        rollout_steps=4,
        updates=1,
        epochs=1,
        hidden_dim=16,
        discount_rate=0.01,
        critic_steady_state_init=True,
        device="cpu",
    )
    rollout = collect_rollout(env, model, 4, cfg, random.Random(5))
    vals_before = list(rollout.values)
    boot_before = float(rollout.bootstrap_value)

    info = calibrate_critic_steady_state_bias(model, [rollout], cfg.discount_rate)
    assert info is not None
    shift = info["shift"]
    expected_target = (sum(rollout.rewards) / sum(rollout.durations)) / cfg.discount_rate
    assert info["target_v0"] == pytest.approx(expected_target, rel=1e-6)
    assert rollout.bootstrap_value == pytest.approx(boot_before + shift, abs=1e-5)

    with torch.no_grad():
        for g, vb, va in zip(rollout.graphs, vals_before, rollout.values):
            assert va == pytest.approx(vb + shift, abs=1e-5)
            re_val = float(model.value(g))
            assert re_val == pytest.approx(va, abs=1e-4)

    raw_cfg = {
        "scenario": {
            "kind": "two_flow",
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": 2.0,
            "hold_q_s": 6.0,
            "backup_d_s": 5.0,
            "channel_slots": 4,
            "repeat_interval_s": 15.0,
        },
        "environment": {
            "event_driven": True,
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "allow_rejection": False,
        },
    }
    out_dir = tmp_path / "train_critic_init"
    summary = train_parallel_mappo(raw_cfg, cfg, out_dir, num_workers=1)
    assert "critic_init" in summary
    assert math.isfinite(summary["critic_init"]["target_v0"])
    assert math.isfinite(summary["critic_init"]["shift"])


@pytest.mark.parametrize(
    "arch,ablate_share,ablate_port",
    [
        ("r3_hetero", False, False),
        ("r3_hetero", True, False),
        ("r3_hetero", False, True),
        ("r2_attention", False, False),
    ],
)
def test_substep_graph_and_local_actor_equivalence(arch, ablate_share, ablate_port):
    """验证增量张量子步图与 R3 精确局部子图推理在多流 ROUTE/CANCEL/KEEP 序列下与全图重算等价。"""
    from dataclasses import replace
    from leo_routing.learning.graph import (
        RoundGraphCache,
        build_hetero_graph,
        compute_endpoint_avail_ratios,
    )
    from leo_routing.learning.hetero_model import build_actor_critic

    # 构造 7 条并发流（触发 flow_features > 4 局部子图分支），涵盖共享边、异向争用与 CANCEL/ROUTE/KEEP
    e01 = Edge(0, 0, 1, 0)
    e02 = Edge(0, 1, 2, 0)
    e03 = Edge(0, 0, 3, 0)  # 与 e01 共用 (0, 0) 终端形成异向端口冲突
    e45 = Edge(4, 0, 5, 0)  # 独立连通分量，验证局部子图隔离无关远端流
    e56 = Edge(5, 1, 6, 0)
    durations = {e01: 4, e02: 5, e03: 4, e45: 4, e56: 5}
    flows = [
        task(0, source=0, destination=1),
        task(1, source=0, destination=3),
        task(2, source=0, destination=2),
        task(3, source=0, destination=1),
        task(4, source=4, destination=5),
        task(5, source=4, destination=6),
        task(6, source=0, destination=1),
    ]
    env = make_round_env(durations, flows=flows, heartbeat=1, slots=4)
    # 先令流 0 发起 PAT（使 has_cancel=True），流 4 发起远端 PAT
    env.step(
        {
            0: Action.route((e01,)),
            1: Action.keep(),
            2: Action.keep(),
            3: Action.keep(),
            4: Action.route((e45,)),
            5: Action.keep(),
            6: Action.keep(),
        },
        order=(0, 4, 1, 2, 3, 5, 6),
    )
    snap = env.observe()
    snap.candidates = {
        0: [(e03,)],
        1: [(e03,), (e01,)],
        2: [(e02,)],
        3: [(e01,), (e02,)],
        4: [(e56,)],
        5: [(e45,), (e56,)],
        6: [],  # 无候选路径流，覆盖局部子图空需求边界
    }

    torch.manual_seed(37)
    model = build_actor_critic(
        arch=arch,
        hidden_dim=16,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
    )
    model.eval()

    cache = RoundGraphCache(snap)
    ep_ratios = compute_endpoint_avail_ratios(snap)
    readiness_cache: dict = {}
    build_hetero_graph(
        snap,
        allow_cancel=True,
        use_lookahead=True,
        compact_edges=True,
        endpoint_avail_ratios=ep_ratios,
        readiness_cache=readiness_cache,
        round_cache=cache,
    )

    sequence = [
        (0, Action.cancel()),
        (2, Action.route((e02,))),
        (5, Action.keep()),
        (1, Action.route((e03,))),
        (4, Action.keep()),
        (6, Action.keep()),
        (3, Action.keep()),
    ]
    for fid, chosen in sequence:
        # 基准：无缓存全图重算 + 开启 grad 模式（强制走全图前向，跳过局部子图分支）
        ref_graph = build_hetero_graph(
            snap, allow_cancel=True, use_lookahead=True, compact_edges=True
        )
        ref_idx = ref_graph.flow_ids.index(fid)
        ref_opts = ref_graph.actions[ref_idx]
        ref_mask = torch.tensor(
            [env.can_preview_action(snap, fid, o) for o in ref_opts], dtype=torch.bool
        )
        with torch.enable_grad():
            ref_logits = model.masked_distribution(ref_graph, ref_idx, ref_mask).logits.detach()

        # 被测：增量张量子步图 + inference/no_grad 局部子图推理
        sub_graph = cache.build_substep_graph(
            snap,
            allow_cancel=True,
            use_lookahead=True,
            compact_edges=True,
            endpoint_avail_ratios=ep_ratios,
            readiness_cache=readiness_cache,
        )
        sub_idx = sub_graph.flow_ids.index(fid)
        sub_opts = sub_graph.actions[sub_idx]
        assert sub_opts == ref_opts
        sub_mask = torch.tensor(
            [env.can_preview_action(snap, fid, o) for o in sub_opts], dtype=torch.bool
        )
        with torch.no_grad():
            sub_logits = model.masked_distribution(sub_graph, sub_idx, sub_mask).logits

        torch.testing.assert_close(sub_logits, ref_logits, atol=1e-5, rtol=1e-5)

        if arch == "r3_hetero":
            loc_graph, loc_idx = cache.build_local_substep_graph(
                snap,
                sub_idx,
                allow_cancel=True,
                use_lookahead=True,
                compact_edges=True,
                endpoint_avail_ratios=ep_ratios,
                readiness_cache=readiness_cache,
            )
            assert loc_graph.actions[loc_idx] == ref_opts
            with torch.no_grad():
                loc_logits = model.masked_distribution(
                    loc_graph, loc_idx, sub_mask, _is_local=True
                ).logits
            torch.testing.assert_close(loc_logits, ref_logits, atol=1e-5, rtol=1e-5)

        nxt = env.preview_action(snap, fid, chosen)
        assert nxt is not None
        cache.advance(snap, nxt, fid)
        snap = replace(nxt, candidates={k: v for k, v in snap.candidates.items() if k != fid})




def test_switch_shaping_exempt_proactive_and_smooth_unfreeze(tmp_path):
    """验证濒断主动预切豁免 switch 惩罚、检查点还原纯净权重，以及平滑解冻 + BC-KL 训练无 NaN。"""
    import math
    from leo_routing.core.config import CostWeights, EnvConfig
    from leo_routing.core.environment import RoutingEnv
    from leo_routing.learning.parallel import train_parallel_mappo
    from leo_routing.learning.trainer import TrainConfig
    from leo_routing.scenario.traffic import ScriptedTraffic

    e_old = Edge(0, 0, 1, 0)
    e_new = Edge(0, 1, 1, 1)
    # 1) t=0 先接入 e_old（pat_duration=0 立即在传），t=1 时 e_old 剩余寿命=2.0 <= 阈值5.0 且剩余传输=9.0 > 2.0：切换应免罚但仍计入真实 switches
    env_nec = RoutingEnv(
        EnvConfig(
            delta_t=1.0, pat_duration=0.0, lookahead=20.0, max_paths=2, max_hops=2,
            event_driven=True, channel_slots=2,
            weights=CostWeights(waiting=0.0, interruption=0.0, latency=0.0, rejection=0.0, switch=1.5, pat_start=0.0, invalid=0.0),
            switch_shaping_exempt_proactive_s=5.0,
        ),
        TestGeometry((e_old, e_new), closes={e_old: 3.0, e_new: 20.0}),
        ScriptedTraffic([task(0)]),
    )
    env_nec.step({0: Action.route((e_old,))}, order=(0,))
    res_nec = env_nec.step({0: Action.route((e_new,))}, order=(0,))
    assert res_nec.events["switches"] == 1
    assert res_nec.components["switch"] == 0.0

    # 2) t=1 时 e_old 剩余寿命=18.0 > 阈值5.0：多余切换应计入 switch 惩罚
    env_unnec = RoutingEnv(
        EnvConfig(
            delta_t=1.0, pat_duration=0.0, lookahead=20.0, max_paths=2, max_hops=2,
            event_driven=True, channel_slots=2,
            weights=CostWeights(waiting=0.0, interruption=0.0, latency=0.0, rejection=0.0, switch=1.5, pat_start=0.0, invalid=0.0),
            switch_shaping_exempt_proactive_s=5.0,
        ),
        TestGeometry((e_old, e_new), closes={e_old: 19.0, e_new: 20.0}),
        ScriptedTraffic([task(0)]),
    )
    env_unnec.step({0: Action.route((e_old,))}, order=(0,))
    res_unnec = env_unnec.step({0: Action.route((e_new,))}, order=(0,))
    assert res_unnec.events["switches"] == 1
    assert res_unnec.components["switch"] == pytest.approx(1.5)

    # 3) 端到端验证 BC + Critic Warmup + Actor LR Warmup + BC-KL 训练与检查点权重隔离
    raw_config = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0, "pat_duration": 2.0, "lookahead": 20.0,
            "max_paths": 4, "max_hops": 6, "switch_protocol": "make_before_break",
            "allow_rejection": False, "event_driven": True, "channel_slots": 4,
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1, "rejection": 0.0, "switch": 0.0, "pat_start": 0.0, "invalid": 0.0},
        },
    }
    cfg = TrainConfig(
        rollout_steps=4, updates=3, epochs=1, num_minibatches=2, hidden_dim=16,
        arch="r3_hetero", btrdr_candidates=True, bc_warmup_steps=6, bc_epochs=4, bc_learning_rate=5e-3,
        critic_warmup_updates=1, actor_warmup_updates=2, bc_kl_coef=0.05,
        train_switch_weight=0.25, train_pat_start_weight=0.0, train_switch_exempt_proactive_s=15.0,
        device="cpu",
    )
    out_dir = tmp_path / "smooth_unfreeze"
    summary = train_parallel_mappo(raw_config, cfg, out_dir, num_workers=1)
    assert math.isfinite(summary["last_update"]["loss"])
    assert math.isfinite(summary["last_update"]["bc_kl"])
    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["environment_config"]["weights"]["switch"] == 0.0
    assert ckpt["environment_config"]["switch_shaping_exempt_proactive_s"] is None


def test_can_preview_action_matches_preview_on_shared_edge_and_constellation():
    """验证多流合法共享同一物理边槽位及小星座多步推进下，can_preview_action 与 preview_action 严格等价。"""
    from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
    from leo_routing.core.candidates import btrdr_candidate_snapshot
    from leo_routing.learning.parallel import build_env_from_raw

    edge = Edge(0, 0, 1, 0)
    env = make_round_env({edge: 4}, flows=[task(0), task(1)], heartbeat=1, slots=4)
    snap = env.observe()
    snap_after = env.preview_action(snap, 0, Action.route((edge,)))
    assert snap_after is not None
    # 第 2 条流复用同边剩余槽位时，can_preview_action 必须与 preview_action 同为 True
    assert env.can_preview_action(snap_after, 1, Action.route((edge,))) is True
    assert env.preview_action(snap_after, 1, Action.route((edge,))) is not None

    sc_env = build_env_from_raw(7, {"scenario": {"kind": "small_constellation"}, "environment": {"event_driven": True}})
    pol = BTRDRRandPolicy(order_seed=17)
    s = sc_env.observe()
    for _ in range(15):
        s_cand = btrdr_candidate_snapshot(s, max_paths=sc_env.config.max_paths, use_lookahead=True, max_hops=sc_env.config.max_hops)
        for fid, cands in s_cand.candidates.items():
            for p in cands:
                act = Action.route(p)
                assert sc_env.can_preview_action(s_cand, fid, act) == (sc_env.preview_action(s_cand, fid, act) is not None)
        order, acts = pol.select_ordered(sc_env, s)
        s = sc_env.step(acts, order=order).snapshot



def test_physical_time_monitoring_and_residual_prior_on_policy(tmp_path):
    """验证训练日志全 worker 物理秒成本分解指标、残差 BTRDR 先验与 on-policy 对数概率严格对齐。"""
    from leo_routing.learning.batching import _forward_actor_chunk_masked_logits, _prepare_actor_chunks
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import build_env_from_raw, train_parallel_mappo
    from leo_routing.learning.trainer import collect_rollout

    raw_config = {
        "scenario": {"kind": "small_constellation"},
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
                "switch": 0.0,
                "pat_start": 0.0,
                "invalid": 0.0,
            },
        },
    }
    cfg = TrainConfig(
        rollout_steps=6,
        updates=2,
        epochs=1,
        num_minibatches=2,
        hidden_dim=16,
        arch="r3_hetero",
        btrdr_candidates=True,
        bc_warmup_steps=0,
        critic_warmup_updates=0,
        train_switch_weight=0.5,
        train_switch_exempt_proactive_s=15.0,
        btrdr_residual_prior=3.0,
        safe_keep_min_life_s=15.0,
        device="cpu",
    )
    out_dir = tmp_path / "mon_res"
    summary = train_parallel_mappo(raw_config, cfg, out_dir, num_workers=2)
    last = summary["last_update"]
    assert last["batch_total_events"] == 12
    assert last["batch_total_physical_s"] > 0.0
    assert last["mean_event_dt_s"] == pytest.approx(
        last["batch_total_physical_s"] / last["batch_total_events"]
    )
    assert last["raw_cost_per_physical_s"] >= 0.0
    assert last["waiting_per_physical_s"] >= 0.0
    assert last["interruption_per_physical_s"] >= 0.0
    assert last["non_exempt_switch_penalty_per_physical_s"] >= 0.0
    assert last["raw_cost_per_physical_s"] >= (
        last["waiting_per_physical_s"] + last["interruption_per_physical_s"] - 1e-9
    )

    # 验证 sample_round 采集到的 old_log_prob 与 batched forward (prior_bonus=3.0) 数值一致
    from leo_routing.learning.parallel import build_env_from_raw

    env = build_env_from_raw(7, raw_config)
    model = build_actor_critic(arch="r3_hetero", hidden_dim=16).eval()
    ro = collect_rollout(env, model, 4, cfg, random.Random(17))
    flat = [s for step_samples in ro.flow_samples for s in step_samples]
    assert any(s.btrdr_ref_slot >= 0 for s in flat)
    for s in flat:
        if s.graph is None:
            assert int(s.mask.sum()) == 1
            assert s.old_log_prob == 0.0
    trainable = [s for s in flat if s.graph is not None]
    assert trainable
    chunks = _prepare_actor_chunks(trainable, torch.device("cpu"))
    lps_list = []
    with torch.no_grad():
        for chunk in chunks:
            logits, acts_t, _ = _forward_actor_chunk_masked_logits(
                model, chunk, prior_bonus=cfg.btrdr_residual_prior
            )
            log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
            lps_list.append(log_probs.gather(1, acts_t.unsqueeze(1)).squeeze(1))
    batched_lps = torch.cat(lps_list, dim=0)
    for sample, batched_lp in zip(trainable, batched_lps.tolist()):
        assert sample.old_log_prob == pytest.approx(batched_lp, abs=1e-5)


def test_safe_keep_min_life_gate_and_residual_matches_btrdr():
    """验证 τ_safe 门控仅对稳定在服流强制 KEEP，对临近断链流仍交由残差策略决策。"""
    from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.trainer import sample_round

    e_long = Edge(0, 0, 1, 0)
    e_short = Edge(0, 1, 1, 1)
    e_alt = Edge(0, 2, 1, 2)
    env = RoutingEnv(
        EnvConfig(
            delta_t=1.0,
            pat_duration=0.0,
            lookahead=40.0,
            max_paths=2,
            max_hops=2,
            event_driven=True,
            channel_slots=2,
            weights=CostWeights(),
        ),
        TestGeometry((e_long, e_short, e_alt), closes={e_long: 35.0, e_short: 4.0, e_alt: 35.0}),
        ScriptedTraffic([task(0), task(1)]),
    )
    # 先让流 0 在长寿命边 e_long 上服役（min_life=35 > 15），流 1 在短寿命边 e_short 上服役（min_life=4 <= 15）
    env.step({0: Action.route((e_long,)), 1: Action.route((e_short,))}, order=(0, 1))
    from leo_routing.core.candidates import btrdr_candidate_snapshot

    snap = btrdr_candidate_snapshot(
        env.observe(),
        processing_s=env.config.relay_processing_s,
        max_paths=env.config.max_paths,
        use_lookahead=True,
        max_hops=env.config.max_hops,
    )
    model = build_actor_critic(arch="r3_hetero", hidden_dim=16).eval()
    with torch.no_grad():
        for layer in (model.actor_score, model.actor_keep_head[-1], model.actor_cancel_head[-1]):
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()

    # 在安全阈值 τ_safe=15.0 + 残差先验 5.0 下确定性采样：流 0 走 only_keep 跳过路径，流 1 对齐 BTRDR 选择
    order, actions, samples = sample_round(
        env,
        model,
        snap,
        random.Random(17),
        "arrival",
        deterministic=True,
        use_lookahead=True,
        btrdr_residual_prior=5.0,
        btrdr_proactive_trigger_s=5.0,
        safe_keep_min_life_s=15.0,
    )
    by_fid = {s.flow_id: s for s in samples}
    assert by_fid[0].only_keep is True
    assert actions[0] == Action.keep()
    b_pol = BTRDRRandPolicy(order_seed=17, proactive_trigger_s=5.0)
    _, b_acts = b_pol.select_ordered(env, snap)
    assert actions[1] == b_acts[1]


@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
def test_skip_forced_actor_samples_exact_equivalence(clip_mode):
    """验证跳过 num_valid==1 强迫样本后（含打包/未打包与全批更新），参数与全部诊断指标严格等价。"""
    from copy import deepcopy
    from leo_routing.learning.batching import pack_rollout_for_ipc
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import collect_rollout, split_actor_critic_params

    e0 = Edge(0, 0, 1, 0)
    e1 = Edge(0, 1, 1, 1)
    e2 = Edge(0, 2, 1, 2)
    e3 = Edge(0, 3, 1, 3)

    def _build_mixed_env(seed_shift: int):
        env = RoutingEnv(
            EnvConfig(
                delta_t=1.0,
                pat_duration=0.0,
                lookahead=40.0,
                max_paths=2,
                max_hops=2,
                event_driven=True,
                channel_slots=2,
                weights=CostWeights(switch=0.0, pat_start=0.0, invalid=0.0, rejection=0.0),
                allow_rejection=False,
                generate_candidates=False,
            ),
            TestGeometry(
                (e0, e1, e2, e3),
                closes={e0: 35.0, e1: 4.0 + seed_shift, e2: 35.0, e3: 35.0},
            ),
            ScriptedTraffic([task(0), task(1)]),
        )
        # 步 0 让流 0 走长寿命边（触发 τ_safe=15.0 强制 KEEP），流 1 走短寿命边（存在多选重路由）
        env.step({0: Action.route((e0,)), 1: Action.route((e1,))}, order=(0, 1))
        return env

    torch.manual_seed(29)
    m_ref = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    m_skip_packed = deepcopy(m_ref)
    m_skip_unpacked = deepcopy(m_ref)

    cfg_ref = TrainConfig(
        rollout_steps=3,
        updates=1,
        epochs=2,
        num_minibatches=1,
        hidden_dim=16,
        order_mode="arrival",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        device="cpu",
        safe_keep_min_life_s=15.0,
        btrdr_residual_prior=2.0,
        skip_forced_actor_samples=False,
    )
    cfg_skip = TrainConfig(
        rollout_steps=3,
        updates=1,
        epochs=2,
        num_minibatches=1,
        hidden_dim=16,
        order_mode="arrival",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        device="cpu",
        safe_keep_min_life_s=15.0,
        btrdr_residual_prior=2.0,
        skip_forced_actor_samples=True,
    )

    # 在相同轨迹上先采样完整参考 Rollout（含被迫样本子图与多选样本子图）
    r0_full = collect_rollout(_build_mixed_env(0), m_ref, 3, cfg_ref, random.Random(3))
    r1_full = collect_rollout(_build_mixed_env(1), m_ref, 3, cfg_ref, random.Random(5))

    # 验证训练期启用 skip_forced_actor_samples 时确实置空了强迫样本的子图（节省构图与传输）
    r0_lean = collect_rollout(_build_mixed_env(0), m_ref, 3, cfg_skip, random.Random(3))
    lean_samples = [s for step in r0_lean.flow_samples for s in step]
    assert any(s.graph is None and int(s.mask.sum()) == 1 for s in lean_samples)
    assert any(s.graph is not None and int(s.mask.sum()) > 1 for s in lean_samples)

    packed_ref = [
        pack_rollout_for_ipc(r, arch=cfg_ref.arch, clip_mode=cfg_ref.clip_mode, chunk_size=2, skip_forced=False)
        for r in (r0_full, r1_full)
    ]
    packed_skip = [
        pack_rollout_for_ipc(r, arch=cfg_skip.arch, clip_mode=cfg_skip.clip_mode, chunk_size=2, skip_forced=True)
        for r in (r0_full, r1_full)
    ]
    assert all(p.active_flows < p.total_flows for p in packed_skip)

    def _run_update(model, rollouts, cfg):
        ap, cp = split_actor_critic_params(model)
        ao = torch.optim.Adam(ap, lr=cfg.learning_rate)
        co = torch.optim.Adam(cp, lr=cfg.learning_rate)
        return update_mappo_from_rollouts(model, ao, co, ap, cp, rollouts, cfg, chunk_size=2)

    diag_ref = _run_update(m_ref, packed_ref, cfg_ref)
    diag_skip_packed = _run_update(m_skip_packed, packed_skip, cfg_skip)
    diag_skip_unpacked = _run_update(m_skip_unpacked, [r0_full, r1_full], cfg_skip)

    for target_model in (m_skip_packed, m_skip_unpacked):
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), target_model.named_parameters()):
            assert n1 == n2
            torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    for diag_opt in (diag_skip_packed, diag_skip_unpacked):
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
            "only_keep_ratio",
            "only_keep_or_cancel_ratio",
        ):
            assert diag_opt[key] == pytest.approx(diag_ref[key], abs=1e-5, rel=1e-5)
        assert diag_opt["clip_fraction_by_k"] == pytest.approx(diag_ref["clip_fraction_by_k"], abs=1e-5)


@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
def test_skip_forced_actor_samples_skips_model_inference_and_handles_all_forced_batch(clip_mode):
    """验证训练期唯一合法动作不触发模型推理，且全批 100% 为强迫样本时 Critic 更新与诊断安全无报错。"""
    from copy import deepcopy
    from leo_routing.learning.batching import pack_rollout_for_ipc
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import update_mappo_from_rollouts
    from leo_routing.learning.trainer import collect_rollout, split_actor_critic_params

    # 1) 验证 sample_round(..., deterministic=False, save_forced_graph=False) 对强迫流不调用 masked_distribution
    edge = Edge(0, 0, 1, 0)
    env_single = make_round_env({edge: 2}, flows=[task(0), task(1)], heartbeat=1, slots=1)
    snap = env_single.observe()
    snap.candidates = {0: [(edge,)], 1: [(edge,)]}

    class GuardedPolicy:
        def masked_distribution(self, graph, index, mask):
            assert graph.flow_ids[index] == 0
            return torch.distributions.Categorical(logits=torch.tensor([-100.0, 100.0]))

    order, actions, samples = sample_round(
        env_single,
        GuardedPolicy(),
        snap,
        random.Random(17),
        "arrival",
        deterministic=False,
        save_forced_graph=False,
    )
    assert order == (0, 1)
    assert actions[1] == Action.keep()
    assert samples[1].graph is None
    assert samples[1].old_log_prob == 0.0

    # 2) 验证全批 100% 为强迫样本（active_flows == 0）时 Critic 正常更新、Actor 梯度为 0 且无空分块异常
    e_long0 = Edge(0, 0, 1, 0)
    e_long1 = Edge(0, 1, 1, 1)
    env_all_forced = RoutingEnv(
        EnvConfig(
            delta_t=1.0,
            pat_duration=0.0,
            lookahead=40.0,
            max_paths=2,
            max_hops=2,
            event_driven=True,
            channel_slots=2,
            weights=CostWeights(switch=0.0, pat_start=0.0, invalid=0.0, rejection=0.0),
            allow_rejection=False,
            generate_candidates=False,
        ),
        TestGeometry((e_long0, e_long1), closes={e_long0: 50.0, e_long1: 50.0}),
        ScriptedTraffic([task(0), task(1)]),
    )
    env_all_forced.step({0: Action.route((e_long0,)), 1: Action.route((e_long1,))}, order=(0, 1))

    torch.manual_seed(7)
    model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    init_actor = [p.detach().clone() for p in split_actor_critic_params(model)[0]]
    init_critic = [p.detach().clone() for p in split_actor_critic_params(model)[1]]
    cfg = TrainConfig(
        rollout_steps=2,
        updates=1,
        epochs=2,
        num_minibatches=4,
        hidden_dim=16,
        order_mode="arrival",
        arch="r3_hetero",
        btrdr_candidates=True,
        clip_mode=clip_mode,
        device="cpu",
        safe_keep_min_life_s=15.0,
        skip_forced_actor_samples=True,
    )
    ro = collect_rollout(env_all_forced, model, 2, cfg, random.Random(11))
    packed = pack_rollout_for_ipc(ro, arch=cfg.arch, clip_mode=cfg.clip_mode, chunk_size=2, skip_forced=True)
    assert packed.total_flows > 0
    assert packed.active_flows == 0
    assert packed.actor_chunks_cpu == []

    ap, cp = split_actor_critic_params(model)
    ao = torch.optim.Adam(ap, lr=cfg.learning_rate)
    co = torch.optim.Adam(cp, lr=cfg.learning_rate)
    diag = update_mappo_from_rollouts(model, ao, co, ap, cp, [packed], cfg, chunk_size=2)
    assert math.isfinite(diag["loss"])
    assert math.isfinite(diag["value_loss"])
    assert diag["actor_gradient_norm"] == 0.0
    assert diag["entropy"] == 0.0
    assert diag["only_keep_ratio"] == pytest.approx(1.0)
    # Actor 参数保持零更新，Critic 参数正常更新
    for p0, p1 in zip(init_actor, ap):
        torch.testing.assert_close(p0, p1)
    assert any(not torch.allclose(p0, p1) for p0, p1 in zip(init_critic, cp))


def test_eval_p90_handover_metrics_and_cf_pretraining_smoke(tmp_path):
    """验证评估汇总包含 p90_step_wall_ms 与 timely_ready，且 CF 排序预训练能提升正收益识别率。"""
    import torch
    from leo_routing.core.models import ActionKind
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.core.candidates import btrdr_candidate_snapshot
    from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph
    from leo_routing.learning.parallel import (
        _pretrain_actor_from_counterfactual,
        evaluate_methods_parallel,
        train_parallel_mappo,
    )
    from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params
    from leo_routing.scenario.two_flow import make_two_flow_contention_scenario

    # 1) 验证 evaluate_methods_parallel 透出 p90_step_wall_ms 与 timely_ready 口径字段
    raw_cfg = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "lookahead": 20.0,
            "max_paths": 4,
            "max_hops": 6,
            "allow_rejection": False,
            "event_driven": True,
            "channel_slots": 4,
            "switch_protocol": "make_before_break",
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1},
        },
    }
    res_eval = evaluate_methods_parallel(
        raw_cfg,
        {"btrdr_rand": {"kind": "btrdr_rand"}},
        seeds=[201],
        until_s=8.0,
        order_seeds=[17],
        num_workers=1,
    )
    s_row = res_eval["summary"][0]
    # 极慢的少数轮次可将均值拉高至 P90 以上，此处直接核对唯一一次运行的 P90。
    assert s_row["p90_step_wall_ms_mean"] == pytest.approx(res_eval["runs"][0]["p90_step_wall_ms"])
    assert "handover_timely_ready_mean" in s_row
    assert "proactive_timely_ready_rate_mean" in s_row

    # 2) 验证 _pretrain_actor_from_counterfactual 能学习到偏离收益并走通 train_parallel_mappo 阶段 0
    e0, e1a, e1b = Edge(0, 0, 1, 0), Edge(0, 1, 2, 0), Edge(1, 1, 2, 1)
    env = make_round_env({e0: 2.0, e1a: 2.0, e1b: 2.0}, flows=[task(0, data=20.0)], heartbeat=1)
    snap_c = env.observe()
    snap_c.candidates = {0: [(e0,), (e1a, e1b)]}
    rc = RoundGraphCache(snap_c)
    base_g = build_hetero_graph(snap_c, allow_cancel=True, use_lookahead=True, round_cache=rc)
    local_g, s_idx = rc.build_local_substep_graph(snap_c, 0, allow_cancel=True, use_lookahead=True)
    opts = local_g.actions[s_idx]
    valid = [env.can_preview_action(snap_c, base_g.flow_ids[0], opt) for opt in opts]
    route_slots = [idx for idx, (o, ok) in enumerate(zip(opts, valid)) if ok and o.kind == ActionKind.ROUTE]
    assert len(route_slots) >= 2
    ref_slot, alt_slot = route_slots[0], route_slots[1]

    # 构造带正收益（选 alt_slot 净赚 +12）的合成反事实数据集（不同 seed 划分 train/val）
    items = []
    for seed_val in (101, 102):
        for _ in range(4):
            items.append(
                {
                    "graph": local_g,
                    "flow_index": int(s_idx),
                    "mask": torch.tensor(valid, dtype=torch.bool),
                    "btrdr_ref_slot": int(ref_slot),
                    "category": "contention_init",
                    "seed": seed_val,
                    "time": 0.0,
                    "eval_actions": [
                        {"slot": int(ref_slot), "label": "CAND_0", "delta_c30": 0.0, "delta_c60": 0.0},
                        {"slot": int(alt_slot), "label": "CAND_1", "delta_c30": 12.0, "delta_c60": 12.0},
                    ],
                }
            )
    ds_path = tmp_path / "cf_smoke.pt"
    torch.save(items, ds_path)

    model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    actor_params, _ = split_actor_critic_params(model)
    cfg = TrainConfig(
        rollout_steps=4,
        updates=2,
        epochs=1,
        hidden_dim=16,
        btrdr_residual_prior=1.0,
        cf_dataset_path=str(ds_path),
        cf_pretrain_epochs=15,
        cf_pretrain_lr=5e-3,
        cf_kl_coef=0.05,
        critic_warmup_updates=1,
        use_amp_bf16=False,
    )
    stats = _pretrain_actor_from_counterfactual(model, actor_params, cfg, torch.device("cpu"))
    assert stats["n_train"] == 4 and stats["n_val"] == 4
    assert stats["final_val_loss"] < stats["init_val_loss"]
    assert stats["val_expected_gain_60"] > 0.0

    # 3) 验证 train_parallel_mappo 支持 checkpoint_updates=(0,) 保存 after_cf.pt
    out_dir = tmp_path / "cf_train"
    summary = train_parallel_mappo(
        raw_cfg,
        cfg,
        out_dir,
        num_workers=1,
        checkpoint_updates=(0,),
    )
    assert (out_dir / "after_cf.pt").exists()
    assert "cf_pretrain" in summary


def test_cf_double_window_labels_and_unreplayed_actions():
    """方向反转仍保留真实 60 秒收益，训练掩码只保留具有明确监督信息的动作。"""
    from leo_routing.learning.parallel import _prepare_cf_entries
    from leo_routing.learning.trainer import TrainConfig

    # 第 3 槽物理上合法但从未回放；第 2 槽晚期才获益；第 1 槽两窗均获益。
    items = [{
        "seed": seed, "mask": torch.ones(4, dtype=torch.bool), "flow_index": 0,
        "graph": None, "btrdr_ref_slot": 0,
        "eval_actions": [{"slot": 0, "delta_c30": 0, "delta_c60": 0},
                         {"slot": 1, "delta_c30": 3, "delta_c60": 7},
                         {"slot": 2, "delta_c30": -1, "delta_c60": 9}],
    } for seed in (101, 102)]
    train, val = _prepare_cf_entries(items, TrainConfig(), val_seed=101)
    assert [entry["seed"] for entry in train] == [102]
    assert [entry["seed"] for entry in val] == [101]
    for entry in (train[0], val[0]):
        assert entry["slot_gains"][2] == -1 and entry["slot_gain60"][2] == 9
        assert entry["eval_mask"].tolist() == [True, True, True, False]
        assert entry["loss_mask"].tolist() == [True, True, False, False]
        assert entry["target_probs"][2:].tolist() == [0, 0]

    # 长窗模式应让 60 秒更好的跨窗反转动作参与排序，继续排除未回放槽位。
    config = TrainConfig(cf_long_horizon_ranking=True, cf_temperature=10.0)
    _, long_val = _prepare_cf_entries(items, config, val_seed=101)
    entry = long_val[0]
    assert entry["loss_mask"].tolist() == [True, True, True, False]
    expected = (0.9 * torch.softmax(torch.tensor([0., 7., 9.]) / 10, 0)
                + 0.1 * torch.softmax(torch.tensor([0., 3., -1.]) / 10, 0))
    torch.testing.assert_close(entry["target_probs"][:3], expected)
    assert entry["target_probs"][3] == 0



@pytest.mark.parametrize("clip_mode", ["per_flow", "joint"])
def test_stage1_local_graph_rollout_equivalence_across_ppo_bc_and_cf(clip_mode):
    """验证随机训练采样、BC 与 CF 预训练启用局部子图直出后，与全图在动作、梯度和权重上严格等价。"""
    from copy import deepcopy
    from leo_routing.learning.batching import _forward_actor_chunk_masked_logits, _prepare_actor_chunks, pack_rollout_for_ipc
    from leo_routing.learning.graph import build_hetero_graph
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import (
        _bc_warmup_actor_from_btrdr,
        _pretrain_actor_from_counterfactual,
        update_mappo_from_rollouts,
    )
    from leo_routing.learning.trainer import collect_rollout, split_actor_critic_params

    # 1) 构造 6 条并发流（>4 触发局部子图直出），覆盖同边共享 m^share、跨边终端争用 m^port 与 CANCEL 槽位
    e_share = Edge(0, 0, 1, 0)
    e_share_alt = Edge(0, 1, 1, 1)
    e_port = Edge(0, 0, 2, 0)
    e_cancel = Edge(2, 0, 3, 0)
    e_other1 = Edge(4, 0, 5, 0)
    e_other2 = Edge(5, 0, 6, 0)
    flows = [
        task(0, source=0, destination=1, data=30.0),
        task(1, source=0, destination=1, data=30.0),
        task(2, source=0, destination=2, data=30.0),
        task(3, source=2, destination=3, data=30.0),
        task(4, source=4, destination=5, data=30.0),
        task(5, source=5, destination=6, data=30.0),
    ]
    cands = {
        0: [(e_share,), (e_share_alt,)],
        1: [(e_share,), (e_share_alt,)],
        2: [(e_port,)],
        3: [(e_cancel,)],
        4: [(e_other1,)],
        5: [(e_other2,)],
    }

    def _make_env():
        env = make_round_env(
            {e_share: 5.0, e_share_alt: 5.0, e_port: 5.0, e_cancel: 5.0, e_other1: 5.0, e_other2: 5.0},
            flows=flows,
            heartbeat=1.0,
            slots=2,
        )
        # 预先让 flow 3 挂起一条在建 target_path，从而触发 CANCEL 动作槽位
        init_actions = {fid: Action.keep() for fid in range(6)}
        init_actions[3] = Action.route((e_cancel,))
        env.step(init_actions, order=(0, 1, 2, 3, 4, 5))
        raw_observe = env.observe
        raw_step = env.step

        def _attach_cands(snap):
            snap.candidates = {fid: list(cands[fid]) for fid in snap.flows if fid in cands}
            return snap

        def _obs_with_cands():
            return _attach_cands(raw_observe())

        def _step_with_cands(*args, **kwargs):
            res = raw_step(*args, **kwargs)
            _attach_cands(res.snapshot)
            return res

        env.observe = _obs_with_cands
        env.step = _step_with_cands
        return env

    torch.manual_seed(2026)
    base_model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    ref_model = deepcopy(base_model)

    cfg_full = TrainConfig(
        rollout_steps=3,
        updates=1,
        epochs=1,
        num_minibatches=1,
        hidden_dim=16,
        order_mode="random",
        order_seed=17,
        arch="r3_hetero",
        btrdr_candidates=False,
        clip_mode=clip_mode,
        btrdr_residual_prior=1.5,
        skip_forced_actor_samples=True,
        use_local_actor_graph=False,
        bc_kl_coef=0.03,
        use_amp_bf16=False,
    )
    cfg_local = TrainConfig(
        rollout_steps=3,
        updates=1,
        epochs=1,
        num_minibatches=1,
        hidden_dim=16,
        order_mode="random",
        order_seed=17,
        arch="r3_hetero",
        btrdr_candidates=False,
        clip_mode=clip_mode,
        btrdr_residual_prior=1.5,
        skip_forced_actor_samples=True,
        use_local_actor_graph=True,
        bc_kl_coef=0.03,
        use_amp_bf16=False,
    )

    torch.manual_seed(99)
    ro_full = collect_rollout(_make_env(), deepcopy(base_model), 3, cfg_full, random.Random(17))
    torch.manual_seed(99)
    ro_local = collect_rollout(_make_env(), deepcopy(base_model), 3, cfg_local, random.Random(17))

    assert ro_full.rewards == pytest.approx(ro_local.rewards)
    assert ro_full.values == pytest.approx(ro_local.values)
    assert len(ro_full.graphs) == len(ro_local.graphs) == 3
    for gf, gl in zip(ro_full.graphs, ro_local.graphs):
        # 集中式全局 Critic 始终保留全图，不被局部裁剪
        assert not gf.is_local_actor_graph
        assert not gl.is_local_actor_graph
        assert gf.flow_ids == gl.flow_ids

    checked_local = 0
    local_samples_flat = []
    full_samples_flat = []
    for ev_f, ev_l in zip(ro_full.flow_samples, ro_local.flow_samples):
        assert len(ev_f) == len(ev_l)
        for sf, sl in zip(ev_f, ev_l):
            assert sf.flow_id == sl.flow_id
            assert sf.action_index == sl.action_index
            assert torch.equal(sf.mask, sl.mask)
            assert sf.old_log_prob == pytest.approx(sl.old_log_prob, abs=1e-5)
            if sf.graph is None:
                assert sl.graph is None
            else:
                assert not sf.graph.is_local_actor_graph
                assert sl.graph.is_local_actor_graph
                assert sl.graph.flow_ids[sl.flow_index] == sl.flow_id
                assert sl.graph.flow_features.shape[0] < sf.graph.flow_features.shape[0]
                full_samples_flat.append(sf)
                local_samples_flat.append(sl)
                checked_local += 1
    assert checked_local > 0

    # 2) 验证单样本与合批前向推理的 logits / log_prob / entropy 一致性
    chunks_f = _prepare_actor_chunks(full_samples_flat, torch.device("cpu"), chunk_size=32)
    chunks_l = _prepare_actor_chunks(local_samples_flat, torch.device("cpu"), chunk_size=32)
    with torch.no_grad():
        logits_f, _, _ = _forward_actor_chunk_masked_logits(
            base_model, chunks_f[0], prior_bonus=cfg_full.btrdr_residual_prior
        )
        logits_l, _, _ = _forward_actor_chunk_masked_logits(
            base_model, chunks_l[0], prior_bonus=cfg_local.btrdr_residual_prior
        )
        torch.testing.assert_close(logits_l, logits_f, atol=1e-5, rtol=1e-5)
        for idx_s, sl in enumerate(local_samples_flat):
            dist_s = base_model.masked_distribution(
                sl.graph, sl.flow_index, sl.mask, prior_slot=sl.btrdr_ref_slot, prior_bonus=cfg_local.btrdr_residual_prior
            )
            torch.testing.assert_close(dist_s.logits, torch.log_softmax(logits_l[idx_s, : sl.mask.shape[0]], dim=-1), atol=1e-5, rtol=1e-5)

    # 3) 验证打包后 PPO 更新的损失及全部 Actor/Critic 反向梯度严格一致
    packed_f = pack_rollout_for_ipc(ro_full, arch=cfg_full.arch, clip_mode=clip_mode, chunk_size=16)
    packed_l = pack_rollout_for_ipc(ro_local, arch=cfg_local.arch, clip_mode=clip_mode, chunk_size=16)

    def _run_ppo_with_grad_capture(packed, cfg):
        m = deepcopy(base_model)
        ap, cp = split_actor_critic_params(m)
        ao = torch.optim.Adam(ap, lr=cfg.learning_rate)
        co = torch.optim.Adam(cp, lr=cfg.learning_rate)
        captured_grads = {}
        hooks = []
        for name, param in m.named_parameters():
            def _make_hook(pname):
                def _hook(grad):
                    captured_grads[pname] = captured_grads.get(pname, 0.0) + grad.detach().clone()
                return _hook
            hooks.append(param.register_hook(_make_hook(name)))
        try:
            torch.manual_seed(77)
            diag = update_mappo_from_rollouts(
                m, ao, co, ap, cp, [packed], cfg, bc_ref_model=ref_model, bc_kl_coef=cfg.bc_kl_coef
            )
        finally:
            for h in hooks:
                h.remove()
        return diag, captured_grads, m

    diag_f, grads_f, model_f = _run_ppo_with_grad_capture(packed_f, cfg_full)
    diag_l, grads_l, model_l = _run_ppo_with_grad_capture(packed_l, cfg_local)
    for k in ("loss", "actor_loss", "value_loss", "entropy", "bc_kl", "actor_gradient_norm", "critic_gradient_norm"):
        assert diag_l[k] == pytest.approx(diag_f[k], abs=1e-5, rel=1e-5)
    assert set(grads_f) == set(grads_l)
    for name in grads_f:
        torch.testing.assert_close(grads_l[name], grads_f[name], atol=1e-5, rtol=1e-5)
    for (_, pf), (_, pl) in zip(model_f.named_parameters(), model_l.named_parameters()):
        torch.testing.assert_close(pl, pf, atol=1e-5, rtol=1e-5)

    # 4) 验证 BC 预热在全图与局部图下损失与训后权重严格一致
    raw_small = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0,
            "pat_duration": 2.0,
            "lookahead": 20.0,
            "max_paths": 4,
            "max_hops": 6,
            "allow_rejection": False,
            "event_driven": True,
            "channel_slots": 4,
            "switch_protocol": "make_before_break",
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1},
        },
    }
    m_bc_f = deepcopy(base_model)
    m_bc_l = deepcopy(base_model)
    cfg_bc_f = TrainConfig(
        seed=7, order_seed=17, arch="r3_hetero", hidden_dim=16,
        warmup_seconds=15.0, bc_warmup_steps=16, bc_epochs=4,
        use_local_actor_graph=False, use_amp_bf16=False,
    )
    cfg_bc_l = TrainConfig(
        seed=7, order_seed=17, arch="r3_hetero", hidden_dim=16,
        warmup_seconds=15.0, bc_warmup_steps=16, bc_epochs=4,
        use_local_actor_graph=True, use_amp_bf16=False,
    )
    torch.manual_seed(55)
    st_bc_f = _bc_warmup_actor_from_btrdr(
        m_bc_f, split_actor_critic_params(m_bc_f)[0], raw_small, cfg_bc_f, torch.device("cpu")
    )
    torch.manual_seed(55)
    st_bc_l = _bc_warmup_actor_from_btrdr(
        m_bc_l, split_actor_critic_params(m_bc_l)[0], raw_small, cfg_bc_l, torch.device("cpu")
    )
    for k in ("n_samples", "n_keep", "n_route", "init_bc_loss", "final_bc_loss", "keep_acc", "route_acc"):
        assert st_bc_l[k] == pytest.approx(st_bc_f[k], abs=1e-5, rel=1e-5)
    for (_, pf), (_, pl) in zip(m_bc_f.named_parameters(), m_bc_l.named_parameters()):
        torch.testing.assert_close(pl, pf, atol=1e-5, rtol=1e-5)

    # 5) 验证 CF 反事实预训练在全图样本自动局部化下损失与权重严格一致
    full_env = _make_env()
    snap_cf = full_env.observe()
    full_g = build_hetero_graph(snap_cf, allow_cancel=True, use_lookahead=True)
    cf_items = []
    for s_val in (101, 102):
        for f_idx in (0, 1):
            opts = full_g.actions[f_idx]
            valid = [full_env.can_preview_action(snap_cf, full_g.flow_ids[f_idx], o) for o in opts]
            r_slots = [idx for idx, ok in enumerate(valid) if ok]
            if len(r_slots) >= 2:
                cf_items.append(
                    {
                        "graph": full_g,
                        "flow_index": f_idx,
                        "mask": torch.tensor(valid, dtype=torch.bool),
                        "btrdr_ref_slot": r_slots[0],
                        "seed": s_val,
                        "eval_actions": [
                            {"slot": r_slots[0], "delta_c30": 0.0, "delta_c60": 0.0},
                            {"slot": r_slots[1], "delta_c30": 8.0, "delta_c60": 10.0},
                        ],
                    }
                )
    m_cf_f = deepcopy(base_model)
    m_cf_l = deepcopy(base_model)
    cfg_cf_f = TrainConfig(
        seed=7, arch="r3_hetero", hidden_dim=16, btrdr_residual_prior=1.0,
        cf_pretrain_epochs=6, cf_pretrain_lr=2e-3, cf_kl_coef=0.05,
        use_local_actor_graph=False, use_amp_bf16=False,
    )
    cfg_cf_l = TrainConfig(
        seed=7, arch="r3_hetero", hidden_dim=16, btrdr_residual_prior=1.0,
        cf_pretrain_epochs=6, cf_pretrain_lr=2e-3, cf_kl_coef=0.05,
        use_local_actor_graph=True, use_amp_bf16=False,
    )
    torch.manual_seed(66)
    st_cf_f = _pretrain_actor_from_counterfactual(
        m_cf_f, split_actor_critic_params(m_cf_f)[0], cfg_cf_f, torch.device("cpu"), raw_items=cf_items
    )
    torch.manual_seed(66)
    st_cf_l = _pretrain_actor_from_counterfactual(
        m_cf_l, split_actor_critic_params(m_cf_l)[0], cfg_cf_l, torch.device("cpu"), raw_items=cf_items
    )
    for k in ("n_train", "n_val", "init_val_loss", "final_val_loss", "val_expected_gain_60"):
        assert st_cf_l[k] == pytest.approx(st_cf_f[k], abs=1e-5, rel=1e-5)
    for (_, pf), (_, pl) in zip(m_cf_f.named_parameters(), m_cf_l.named_parameters()):
        torch.testing.assert_close(pl, pf, atol=1e-5, rtol=1e-5)


def test_stage3_critic_warmup_pruning_and_pretrain_checkpoint_reuse(tmp_path, monkeypatch):
    """阶段3核验：局部子图分块阈值、Critic 预热裁剪 Actor IPC/H2D 位等价性、以及 BC/CF 检查点复用。"""
    from copy import deepcopy
    import math
    from types import SimpleNamespace
    import random
    import torch
    from leo_routing.learning.batching import pack_rollout_for_ipc, resolve_chunk_limits
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.parallel import train_parallel_mappo, update_mappo_from_rollouts
    from leo_routing.learning.trainer import TrainConfig, collect_rollout, split_actor_critic_params

    # 1) 验证 local_actor_graph=True 下大显存分块上限放大且全图路径不受影响
    with monkeypatch.context() as mp:
        fake_gib = 80.0
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(
            torch.cuda,
            "get_device_properties",
            lambda idx: SimpleNamespace(total_memory=int(fake_gib * (1024**3)), major=8, minor=0),
        )
        cuda_dev = torch.device("cuda", 0)
        assert resolve_chunk_limits("r3_hetero", cuda_dev, local_actor_graph=False) == (2048, 262144)
        assert resolve_chunk_limits("r3_hetero", cuda_dev, local_actor_graph=True) == (8192, 1048576)
        fake_gib = 40.0
        assert resolve_chunk_limits("r3_hetero", cuda_dev, local_actor_graph=True) == (4096, 524288)
        fake_gib = 24.0
        assert resolve_chunk_limits("r3_hetero", cuda_dev, local_actor_graph=True) == (2048, 262144)
        fake_gib = 12.0
        assert resolve_chunk_limits("r3_hetero", cuda_dev, local_actor_graph=True) == (512, 65536)

    # 2) Critic 预热期裁剪 Actor 分块：Critic 损失、梯度与参数更新须与保留 Actor 分块位等价
    e0, e1 = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    env = make_round_env(
        {e0: 3.0, e1: 3.0},
        flows=[task(0, data=20.0), task(1, data=20.0)],
        heartbeat=1.0,
        slots=2,
    )
    raw_obs = env.observe
    raw_step = env.step
    env.observe = lambda: (lambda s: setattr(s, "candidates", {fid: [(e0,), (e1,)] for fid in s.flows}) or s)(raw_obs())
    def _step(actions, **kw):
        res = raw_step(actions, **kw)
        res.snapshot.candidates = {fid: [(e0,), (e1,)] for fid in res.snapshot.flows}
        return res
    env.step = _step

    cfg_collect = TrainConfig(
        rollout_steps=3, updates=1, epochs=2, num_minibatches=2,
        arch="r3_hetero", hidden_dim=16, use_amp_bf16=False, use_local_actor_graph=True,
    )
    torch.manual_seed(11)
    base_model = build_actor_critic(arch="r3_hetero", hidden_dim=16)
    rollout = collect_rollout(env, base_model, 3, cfg_collect, random.Random(5))

    packed_keep = pack_rollout_for_ipc(
        rollout, arch="r3_hetero", clip_mode="per_flow", chunk_size=2, include_actor_chunks=True
    )
    packed_prune = pack_rollout_for_ipc(
        rollout, arch="r3_hetero", clip_mode="per_flow", chunk_size=2, include_actor_chunks=False
    )
    assert len(packed_keep.actor_chunks_cpu) > 0
    assert packed_prune.actor_chunks_cpu == []
    assert packed_prune.actor_spans == []
    assert packed_prune.total_flows == packed_keep.total_flows
    assert packed_prune.active_flows == packed_keep.active_flows
    assert packed_prune.sample_old_lps == packed_keep.sample_old_lps
    assert packed_prune.event_sample_ranges == packed_keep.event_sample_ranges

    m_keep = deepcopy(base_model)
    m_prune = deepcopy(base_model)
    ap_k, cp_k = split_actor_critic_params(m_keep)
    ap_p, cp_p = split_actor_critic_params(m_prune)
    torch.manual_seed(21)
    met_k = update_mappo_from_rollouts(
        m_keep,
        torch.optim.Adam(ap_k, lr=1e-3),
        torch.optim.Adam(cp_k, lr=1e-3),
        ap_k, cp_k, [packed_keep], cfg_collect, update_actor=False,
    )
    torch.manual_seed(21)
    met_p = update_mappo_from_rollouts(
        m_prune,
        torch.optim.Adam(ap_p, lr=1e-3),
        torch.optim.Adam(cp_p, lr=1e-3),
        ap_p, cp_p, [packed_prune], cfg_collect, update_actor=False,
    )
    assert met_p["value_loss"] == met_k["value_loss"]
    assert met_p["critic_gradient_norm"] == met_k["critic_gradient_norm"]
    assert met_p["actor_loss"] == 0.0 and met_p["actor_gradient_norm"] == 0.0
    for (_, pk), (_, pp) in zip(m_keep.named_parameters(), m_prune.named_parameters()):
        torch.testing.assert_close(pp, pk, atol=0.0, rtol=0.0)

    # 3) 验证 after_bc.pt / after_cf.pt 检查点复用及架构不匹配校验
    raw_cfg = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0, "pat_duration": 2.0, "lookahead": 20.0,
            "max_paths": 3, "max_hops": 6, "allow_rejection": False,
            "event_driven": True, "channel_slots": 4, "switch_protocol": "make_before_break",
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1},
        },
    }
    base_dir = tmp_path / "run_base"
    cfg_base = TrainConfig(
        rollout_steps=2, updates=2, epochs=1, num_minibatches=1, hidden_dim=16,
        bc_warmup_steps=2, bc_epochs=2, critic_warmup_updates=1, device="cpu", use_amp_bf16=False,
    )
    train_parallel_mappo(
        raw_cfg, cfg_base, num_workers=1, output_dir=base_dir,
        checkpoint_updates=(0,), show_progress=False,
    )
    after_bc = base_dir / "after_bc.pt"
    assert after_bc.exists()

    # 3a) init_bc_checkpoint 跳过 BC 并完成 Critic 预热期训练
    reuse_bc_dir = tmp_path / "run_reuse_bc"
    cfg_reuse_bc = TrainConfig(
        rollout_steps=2, updates=1, epochs=1, num_minibatches=1, hidden_dim=16,
        bc_warmup_steps=2, bc_epochs=2, bc_kl_coef=0.05, critic_warmup_updates=1,
        init_bc_checkpoint=str(after_bc), device="cpu", use_amp_bf16=False,
    )
    res_bc = train_parallel_mappo(
        raw_cfg, cfg_reuse_bc, num_workers=1, output_dir=reuse_bc_dir, show_progress=False,
    )
    assert "bc_warmup" not in res_bc
    assert res_bc["last_update"]["update"] == 1
    assert res_bc["last_update"]["actor_loss"] == 0.0

    # 3b) init_cf_checkpoint 同时跳过 BC 和 CF，即使 cf_dataset_path 指向占位路径也不触发 CF 预训练，并建立 KL 参考
    reuse_cf_dir = tmp_path / "run_reuse_cf"
    cfg_reuse_cf = TrainConfig(
        rollout_steps=2, updates=1, epochs=1, num_minibatches=1, hidden_dim=16,
        bc_warmup_steps=2, cf_dataset_path=str(tmp_path / "nonexistent_cf.pt"),
        cf_kl_coef=0.05, critic_warmup_updates=0, init_cf_checkpoint=str(after_bc),
        device="cpu", use_amp_bf16=False,
    )
    res_cf = train_parallel_mappo(
        raw_cfg, cfg_reuse_cf, num_workers=1, output_dir=reuse_cf_dir, show_progress=False,
    )
    assert "bc_warmup" not in res_cf and "cf_pretrain" not in res_cf
    assert res_cf["last_update"]["update"] == 1
    assert math.isfinite(res_cf["last_update"]["bc_kl"])

    # 3c) 架构/隐藏维度不匹配必须显式报错拒绝复用
    cfg_bad = TrainConfig(
        rollout_steps=2, updates=1, epochs=1, num_minibatches=1, hidden_dim=32,
        init_bc_checkpoint=str(after_bc), device="cpu", use_amp_bf16=False,
    )
    with pytest.raises(ValueError, match="不匹配"):
        train_parallel_mappo(
            raw_cfg, cfg_bad, num_workers=1, output_dir=tmp_path / "run_bad", show_progress=False,
        )



def test_stage5_dynamic_worker_steps_allocator_and_parallel_train(tmp_path):
    """验证 Stage 5.2 动态 worker 步数配额守恒、范围约束及多进程并行训练链路。"""
    from leo_routing.learning.parallel import (
        allocate_dynamic_worker_steps,
        train_parallel_mappo,
        update_worker_step_ema,
    )

    # 1) 默认 Track 1 关闭开关；校验参数非法组合报错
    cfg_default = TrainConfig()
    assert cfg_default.dynamic_worker_steps is False
    assert cfg_default.async_rollout_overlap is False
    assert cfg_default.async_clip_epsilon is None
    with pytest.raises(ValueError):
        TrainConfig(dynamic_worker_min_ratio=1.2)

    # 2) 动态配额守恒性、纯 Python int 类型、上下限边界与负载单调性
    steps = allocate_dynamic_worker_steps(
        128, [0.01, 0.02, 0.04, 0.08], min_ratio=0.5, max_ratio=1.5
    )
    assert sum(steps) == 128
    assert all(type(s) is int and 16 <= s <= 48 for s in steps)
    assert steps[0] >= steps[1] >= steps[2] >= steps[3]

    ema1 = update_worker_step_ema(
        None,
        [{"worker_busy_s": 0.4, "batch_events": 10}, {"worker_busy_s": 1.2, "batch_events": 10}],
        alpha=0.5,
    )
    assert ema1 == pytest.approx([0.04, 0.12])
    ema2 = update_worker_step_ema(
        ema1,
        [{"worker_busy_s": 0.8, "batch_events": 10}, {"worker_busy_s": 0.8, "batch_events": 10}],
        alpha=0.5,
    )
    assert ema2 == pytest.approx([0.06, 0.10])

    # 3) 2-worker 动态步数端到端训练不越界、总事件数守恒
    raw_cfg = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0, "pat_duration": 2.0, "lookahead": 20.0,
            "max_paths": 3, "max_hops": 6, "allow_rejection": False,
            "event_driven": True, "channel_slots": 4, "switch_protocol": "make_before_break",
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1},
        },
    }
    out_dir = tmp_path / "dyn_steps"
    cfg = TrainConfig(
        rollout_steps=6, updates=3, epochs=1, num_minibatches=2, hidden_dim=16,
        bc_warmup_steps=0, critic_warmup_updates=0,
        dynamic_worker_steps=True, dynamic_worker_min_ratio=0.5, dynamic_worker_max_ratio=1.5,
        device="cpu", use_amp_bf16=False,
    )
    res = train_parallel_mappo(raw_cfg, cfg, num_workers=2, output_dir=out_dir, show_progress=False)
    assert res["last_update"]["update"] == 3
    assert math.isfinite(res["last_update"]["loss"])
    assert res["last_update"]["worker_steps_min"] + res["last_update"]["worker_steps_max"] == 12
    # 旧版检查点或不含 Stage 5 字段配置加载向后兼容（默认全关）
    loaded = load_policy(out_dir / "checkpoint.pt", device="cpu")
    assert loaded is not None


def test_stage5_async_rollout_overlap_and_warmup_transition(tmp_path):
    """验证 Stage 5.3 1-step 异步采样重叠跨越预热边界、裁剪覆盖与 stale KL 诊断。"""
    import json
    from leo_routing.learning.parallel import train_parallel_mappo

    raw_cfg = {
        "scenario": {"kind": "small_constellation"},
        "environment": {
            "delta_t": 1.0, "pat_duration": 2.0, "lookahead": 20.0,
            "max_paths": 3, "max_hops": 6, "allow_rejection": False,
            "event_driven": True, "channel_slots": 4, "switch_protocol": "make_before_break",
            "weights": {"waiting": 1.0, "interruption": 2.0, "latency": 0.1},
        },
    }
    out_dir = tmp_path / "async_overlap"
    cfg = TrainConfig(
        rollout_steps=4, updates=4, epochs=1, num_minibatches=2, hidden_dim=16,
        bc_warmup_steps=0, critic_warmup_updates=1,
        async_rollout_overlap=True, async_clip_epsilon=0.25,
        dynamic_worker_steps=True,
        device="cpu", use_amp_bf16=False,
    )
    res = train_parallel_mappo(raw_cfg, cfg, num_workers=2, output_dir=out_dir, show_progress=False)
    assert res["last_update"]["update"] == 4
    rows = [json.loads(line) for line in (out_dir / "training.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    # 第 1 轮（update=1）为初始同步收集；第 2-4 轮启用异步预取并在第 2 轮正确激活 Actor 分块
    assert rows[0]["is_stale_policy"] is False
    assert rows[0]["actor_updated"] is False
    assert rows[1]["is_stale_policy"] is True
    assert rows[1]["actor_updated"] is True
    assert rows[1]["effective_clip_epsilon"] == pytest.approx(0.25)
    assert rows[2]["is_stale_policy"] is True
    assert rows[2]["stale_init_kl"] >= -1e-6 and math.isfinite(rows[2]["stale_init_kl"])
    assert rows[3]["async_collect_span_s"] >= rows[3]["rollout_collect_s"] - 1e-6


def test_p0_1_round_cache_and_batching_with_held_service_and_mbb():
    """验证存在在服背景流与先建后拆切换时，RoundGraphCache 局部直出与合批超图前向严格等价。"""
    from dataclasses import replace
    from leo_routing.learning.batching import _batched_actor_logprobs_and_entropy, _batched_critic_values
    from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph, compute_endpoint_avail_ratios
    from leo_routing.learning.hetero_model import build_actor_critic
    from leo_routing.learning.trainer import FlowSample

    e01 = Edge(0, 0, 1, 0)
    e02 = Edge(0, 1, 2, 0)
    e03 = Edge(0, 0, 3, 0)  # 与 e01 共用 (0, 0)
    e12 = Edge(1, 1, 2, 1)
    e45 = Edge(4, 0, 5, 0)
    durations = {e01: 4, e02: 5, e03: 4, e12: 4, e45: 4}
    flows = [
        task(10, source=0, destination=1),  # 背景在服流
        task(0, source=0, destination=2),
        task(1, source=0, destination=3),
        task(2, source=0, destination=2),
        task(3, source=4, destination=5),
    ]
    env = make_round_env(durations, flows=flows, heartbeat=1, slots=4)
    env.step(
        {
            10: Action.route((e01,)),
            0: Action.route((e02,)),
            1: Action.keep(),
            2: Action.keep(),
            3: Action.route((e45,)),
        },
        order=(10, 0, 1, 2, 3),
    )
    # 推进至 e01 / e02 / e45 均进入 ACTIVE 在服状态
    env.step({f: Action.keep() for f in sorted(env.flows)}, order=tuple(sorted(env.flows)))
    snap = env.observe()
    snap.candidates = {
        10: [],
        0: [(e01, e12)],
        1: [(e03,), (e01, e12)],  # (e03,) 与流 10 的服务边 e01 端口冲突
        2: [(e02,), (e01, e12)],
        3: [],
    }
    torch.manual_seed(23)
    model = build_actor_critic("r3_hetero", 16).eval()
    cache = RoundGraphCache(snap)
    ep = compute_endpoint_avail_ratios(snap)
    rcache: dict = {}
    g0 = build_hetero_graph(
        snap, allow_cancel=True, use_lookahead=True, compact_edges=True, endpoint_avail_ratios=ep, readiness_cache=rcache, round_cache=cache
    )
    samples = []
    graphs_for_critic = [g0]
    for fid, act in [(0, Action.route((e01, e12))), (2, Action.route((e02,))), (1, Action.keep())]:
        ref_g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, compact_edges=True)
        graphs_for_critic.append(ref_g)
        ref_idx = ref_g.flow_ids.index(fid)
        sub_g = cache.build_substep_graph(
            snap, allow_cancel=True, use_lookahead=True, compact_edges=True, endpoint_avail_ratios=ep, readiness_cache=rcache
        )
        sub_idx = sub_g.flow_ids.index(fid)
        loc_g, loc_idx = cache.build_local_substep_graph(
            snap, sub_idx, allow_cancel=True, use_lookahead=True, compact_edges=True, endpoint_avail_ratios=ep, readiness_cache=rcache
        )
        mask = torch.tensor([env.can_preview_action(snap, fid, o) for o in ref_g.actions[ref_idx]])
        with torch.no_grad():
            l_ref = model.masked_distribution(ref_g, ref_idx, mask).logits
            l_sub = model.masked_distribution(sub_g, sub_idx, mask).logits
            l_loc = model.masked_distribution(loc_g, loc_idx, mask, _is_local=True).logits
        torch.testing.assert_close(l_sub, l_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(l_loc, l_ref, atol=1e-5, rtol=1e-5)
        samples.append(FlowSample(fid, loc_g, loc_idx, mask, 0, 0.0))
        nxt = env.preview_action(snap, fid, act)
        assert nxt is not None
        cache.advance(snap, nxt, fid)
        snap = replace(nxt, candidates={k: v for k, v in snap.candidates.items() if k != fid})

    with torch.no_grad():
        bv = _batched_critic_values(model, graphs_for_critic, chunk_size=2)
        rv = torch.stack([model.value(g) for g in graphs_for_critic])
        torch.testing.assert_close(bv, rv, atol=1e-5, rtol=1e-5)
        blp, bent = _batched_actor_logprobs_and_entropy(model, samples, chunk_size=2)
        rlp = torch.stack([model.masked_distribution(s.graph, s.flow_index, s.mask, _is_local=True).log_prob(torch.tensor(s.action_index)) for s in samples])
        rent = torch.stack([model.masked_distribution(s.graph, s.flow_index, s.mask, _is_local=True).entropy() for s in samples])
        torch.testing.assert_close(blp, rlp, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(bent, rent, atol=1e-5, rtol=1e-5)
