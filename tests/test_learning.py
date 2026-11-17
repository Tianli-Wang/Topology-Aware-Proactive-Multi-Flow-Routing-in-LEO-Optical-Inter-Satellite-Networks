"""验证平均奖励数学边界、联合采样和连续训练，不以损失下降冒充收敛。"""

from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from leo_routing.learning.graph import build_graph
from leo_routing.learning.model import GraphActorCritic
from leo_routing.learning.rollout import average_reward_gae, joint_probability_ratio
from leo_routing.learning.trainer import TrainConfig, collect_rollout, load_policy, train
from leo_routing.core.models import Edge, Flow, LinkState, Snapshot


@pytest.fixture(autouse=True, scope="module")
def small_graph_threads():
    """小图测试限制线程数，结束后不改变其他测试的 PyTorch 配置。"""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def example_snapshot(with_flows=True):
    """构造两条流共享同一候选物理边，动作仍由独立分类分布采样。"""
    edge = Edge(0, 0, 1, 0)
    flows = {fid: Flow(fid, 0, 1, 0.0, 10.0, 10.0, 2.0) for fid in (1, 2)}
    if not with_flows:
        flows = {}
    return Snapshot(0.0, 0, {edge: LinkState(edge)}, flows,
                    {fid: [(edge,)] for fid in flows}, {edge: True}, {edge: 12.0},
                    12.0, 0.0)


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
    graph = build_graph(example_snapshot(), allow_rejection=False)
    model = GraphActorCritic(hidden_dim=8, message_steps=1)
    decision = model.act(graph)
    replay_log, replay_value, _ = model.evaluate(graph, decision.action_indices)
    # 原始请求尚未经环境仲裁，重算其概率必须与采样时严格一致。
    torch.testing.assert_close(decision.joint_log_prob, replay_log)
    torch.testing.assert_close(decision.value, replay_value)
    assert len(decision.actions) == 2
    assert all(len(actions) == 2 for actions in graph.actions)  # KEEP + 一条路径。


def test_graph_exposes_physical_distance_to_policy():
    """相同跳数与资源状态下，传播距离变化也必须能够进入策略输入。"""
    short = example_snapshot()
    long = deepcopy(short)
    edge = next(iter(short.links))
    short.distance_m[edge] = 1_000_000.0
    long.distance_m[edge] = 2_000_000.0
    assert not torch.equal(build_graph(short).features, build_graph(long).features)


def test_empty_flow_set_has_unit_joint_probability_and_trainable_critic():
    graph = build_graph(example_snapshot(with_flows=False))
    model = GraphActorCritic(hidden_dim=8, message_steps=1)
    decision = model.act(graph)
    assert decision.actions == {}
    assert decision.action_indices == ()
    assert float(decision.joint_log_prob) == 0.0
    assert float(decision.entropy) == 0.0
    decision.value.backward()
    assert any(parameter.grad is not None for parameter in model.critic_head.parameters())


class ContinuingTestEnv:
    """只检验训练器时间连续性的替身，物理语义由环境测试另外覆盖。"""

    def __init__(self):
        self.time = 0.0
        self.step_index = 0
        self.reset_count = 0
        self.config = SimpleNamespace(allow_rejection=False)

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

    def step(self, actions):
        self.time += 1.0
        self.step_index += 1
        return SimpleNamespace(reward=math.sin(self.time) - len(actions),
                               terminated=False, truncated=False)


def test_adjacent_rollouts_do_not_reset_or_zero_bootstrap():
    env = ContinuingTestEnv()
    model = GraphActorCritic(hidden_dim=8, message_steps=1)
    first = collect_rollout(env, model, 3)
    with torch.no_grad():
        actual_value = float(model.value(build_graph(env.observe(), False)))
    assert first.bootstrap_value == pytest.approx(actual_value)
    collect_rollout(env, model, 4)
    assert env.time == 7.0
    assert env.reset_count == 0


def test_training_updates_parameters_and_loads_policy(tmp_path):
    env = ContinuingTestEnv()
    config = TrainConfig(rollout_steps=3, updates=2, epochs=2,
                         hidden_dim=8, message_steps=1)
    summary = train(env, config, tmp_path)
    assert env.reset_count == 0
    assert summary["final_environment_time"] == 6.0
    assert summary["final_step_index"] == 6
    assert summary["parameter_l2_change"] > 0
    assert summary["actor_parameter_l2_change"] > 0
    policy = load_policy(tmp_path / "checkpoint.pt", allow_rejection=False)
    assert policy.environment_config == {"allow_rejection": False}
    assert set(policy.select(env.observe())) == {1, 2}
    assert len((tmp_path / "training.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(FileExistsError):
        train(env, config, tmp_path)


@pytest.mark.parametrize("field,value", [("updates", 0), ("rollout_steps", -1),
                                         ("gae_lambda", 1.1), ("learning_rate", float("nan"))])
def test_invalid_training_configuration(field, value):
    with pytest.raises(ValueError):
        TrainConfig(**{field: value})
