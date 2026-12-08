"""验证 GAE 数学边界、异构图特征输入、连续训练状态不重置及策略加载。"""

from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.hetero_model import HeteroFlowActorCritic
from leo_routing.learning.rollout import average_reward_gae, continuous_time_gae, joint_probability_ratio
from leo_routing.learning.trainer import TrainConfig, collect_rollout, load_policy, train
from leo_routing.core.models import Action, Edge, Flow, LinkState, Snapshot


def test_physical_gae_keeps_terminal_residual_weight_when_interval_is_split():
    # 只在最后决策注入 TD 残差。在其前面把同样的 2 秒切成更多事件。
    def advantage(durations, **kwargs):
        times = torch.tensor(durations, dtype=torch.float64)
        rewards = torch.zeros_like(times)
        rewards[-1] = 1.0
        y, _ = continuous_time_gae(rewards, torch.zeros_like(times), times, 0.0,
                                   0.01, 0.95, **kwargs)
        return y[0].item()

    coarse, fine = [2.0, 1.0], [0.5] * 4 + [1.0]
    assert advantage(coarse, gae_decay_rate=0.0513) == pytest.approx(
        advantage(fine, gae_decay_rate=0.0513))
    assert advantage(coarse) > advantage(fine)


@pytest.fixture(autouse=True, scope="module")
def small_graph_threads():
    """小图测试限制线程数，结束后不改变其他测试的 PyTorch 配置。"""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def example_snapshot(with_flows=True):
    """构造两条流共享同一候选物理边，用于验证异构图构图与逐流采样重放。"""
    edge = Edge(0, 0, 1, 0)
    flows = {fid: Flow(fid, 0, 1, 0.0, 10.0, 10.0, 2.0) for fid in (1, 2)}
    if not with_flows:
        flows = {}
    return Snapshot(0.0, 0, {edge: LinkState(edge)}, flows,
                    {fid: [(edge,)] for fid in flows}, {edge: True}, {edge: 12.0},
                    12.0, 0.0, distance_m={edge: 1_000_000.0}, pat_duration_s={edge: 2.0})


def test_lambda_one_retains_continuing_bootstrap():
    """λ=1 应望远镜求和为中心奖励之和加末价值减当前价值。"""
    rewards = torch.tensor([1.0, 4.0, 2.0])
    values = torch.tensor([3.0, 5.0, 7.0])
    advantages, targets = average_reward_gae(rewards, values, 11.0, 2.0, 1.0)
    expected = torch.tensor([9.0, 8.0, 4.0])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(targets, values + expected)


def test_differential_value_constant_shift_does_not_change_advantage():
    """差分价值可加任意共同常数，TD 与优势都必须不变。"""
    rewards = torch.tensor([2.0, -1.0, 4.0])
    values = torch.tensor([3.0, 7.0, 5.0])
    first, _ = average_reward_gae(rewards, values, 9.0, 1.5, 0.7)
    second, _ = average_reward_gae(rewards, values + 100, 109.0, 1.5, 0.7)
    torch.testing.assert_close(first, second)


def test_joint_ratio_is_product_over_flows():
    """两个流的概率比相乘，不能取均值或只选其中一条流。"""
    new_logs = torch.tensor([0.4, 0.6]).log()
    old_logs = torch.tensor([0.2, 0.3]).log()
    ratio = joint_probability_ratio(new_logs.sum(), old_logs.sum())
    assert float(ratio) == pytest.approx(4.0)


def test_original_sample_log_probability_is_replayable():
    torch.manual_seed(42)
    graph = build_hetero_graph(example_snapshot(), allow_cancel=True)
    model = HeteroFlowActorCritic(hidden_dim=8, arch="r3_hetero")
    mask = torch.tensor([True, True])
    dist = model.masked_distribution(graph, 0, mask)
    choice = dist.sample()
    replay_dist = model.masked_distribution(graph, 0, mask)
    torch.testing.assert_close(dist.log_prob(choice), replay_dist.log_prob(choice))
    assert len(graph.actions) == 2
    assert all(len(actions) == 2 for actions in graph.actions)  # KEEP + 一条路径。


def test_graph_exposes_physical_distance_to_policy():
    """相同跳数与资源状态下，传播距离变化也必须能够进入策略输入。"""
    short = example_snapshot()
    long = deepcopy(short)
    edge = next(iter(short.links))
    short.distance_m[edge] = 1_000_000.0
    long.distance_m[edge] = 2_000_000.0
    g_short = build_hetero_graph(short)
    g_long = build_hetero_graph(long)
    assert not torch.equal(g_short.edge_features, g_long.edge_features)
    assert not torch.equal(g_short.path_features, g_long.path_features)


def test_empty_flow_set_has_unit_joint_probability_and_trainable_critic():
    graph = build_hetero_graph(example_snapshot(with_flows=False))
    model = HeteroFlowActorCritic(hidden_dim=8, arch="r3_hetero")
    value = model.value(graph)
    assert graph.flow_ids == ()
    value.backward()
    assert any(parameter.grad is not None for parameter in model.critic_head.parameters())


class ContinuingTestEnv:
    """只检验训练器时间连续性的替身，物理语义由环境测试另外覆盖。"""

    def __init__(self):
        self.time = 0.0
        self.step_index = 0
        self.reset_count = 0
        self.config = SimpleNamespace(
            allow_rejection=False,
            event_driven=True,
            relay_processing_s=0.0,
        )

    def reset(self, seed=None):
        self.reset_count += 1
        self.time = 0.0
        self.step_index = 0
        return self.observe()

    def observe(self):
        snapshot = deepcopy(example_snapshot())
        snapshot.time = self.time
        snapshot.step_index = self.step_index
        snapshot.phase = (self.time % 12) / 12
        return snapshot

    def preview_action(self, snapshot, fid: int, action: Action):
        return snapshot

    def step(self, actions, *, order=None, discount_rate=None):
        del order, discount_rate
        self.time += 1.0
        self.step_index += 1
        return SimpleNamespace(
            discounted_reward=math.sin(self.time) - len(actions),
            duration_s=1.0,
            terminated=False,
            truncated=False,
        )


def test_adjacent_rollouts_do_not_reset_or_zero_bootstrap():
    env = ContinuingTestEnv()
    model = HeteroFlowActorCritic(hidden_dim=8, arch="r3_hetero")
    config = TrainConfig(
        rollout_steps=3,
        hidden_dim=8,
        btrdr_candidates=False,
        arch="r3_hetero",
        order_mode="random",
    )
    first = collect_rollout(env, model, 3, config)
    with torch.no_grad():
        actual_value = float(model.value(build_hetero_graph(env.observe(), allow_cancel=True)))
    assert first.bootstrap_value == pytest.approx(actual_value)
    collect_rollout(env, model, 4, config)
    assert env.time == 7.0
    assert env.reset_count == 0


def test_physical_rollout_stops_at_event_boundary_or_cap():
    model = HeteroFlowActorCritic(hidden_dim=8, arch="r3_hetero")
    cfg = TrainConfig(hidden_dim=8, btrdr_candidates=False, rollout_physical_seconds=2.5,
                      rollout_event_cap=4)
    env = ContinuingTestEnv()
    rollout = collect_rollout(env, model, 8, cfg)
    # 2.5 秒不插入额外决策，等到真实的 3 秒事件；上限可独立截断。
    assert rollout.batch_events == 3 and rollout.batch_physical_s == 3.0
    capped = collect_rollout(env, model, 2, cfg)
    assert capped.batch_events == 2 and capped.batch_physical_s == 2.0
    assert env.time == 5.0 and env.reset_count == 0


def test_training_updates_parameters_and_loads_policy(tmp_path):
    env = ContinuingTestEnv()
    config = TrainConfig(
        rollout_steps=3,
        updates=2,
        epochs=2,
        hidden_dim=8,
        btrdr_candidates=False,
        arch="r3_hetero",
        order_mode="random",
    )
    summary = train(env, config, tmp_path)
    assert env.reset_count == 0
    assert summary["final_environment_time"] == 6.0
    assert summary["final_step_index"] == 6
    assert summary["parameter_l2_change"] > 0
    assert summary["actor_parameter_l2_change"] > 0
    policy = load_policy(tmp_path / "checkpoint.pt", allow_rejection=False)
    assert policy.environment_config == {
        "allow_rejection": False,
        "event_driven": True,
        "relay_processing_s": 0.0,
    }
    step_res = policy.step(env, env.observe())
    assert step_res.duration_s == 1.0
    assert len((tmp_path / "training.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(FileExistsError):
        train(env, config, tmp_path)


@pytest.mark.parametrize("field,value", [("updates", 0), ("rollout_steps", -1),
                                         ("gae_lambda", 1.1), ("learning_rate", float("nan"))])
def test_invalid_training_configuration(field, value):
    with pytest.raises(ValueError):
        TrainConfig(**{field: value})
