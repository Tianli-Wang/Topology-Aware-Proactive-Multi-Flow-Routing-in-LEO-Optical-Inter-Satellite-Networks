"""输入层的关键语义测试：几何边界、终端可行性与业务可复现性。"""

import math

import pytest

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.core.models import Edge, Flow
from leo_routing.scenario.traffic import PoissonTraffic, ScriptedTraffic


def test_periodic_windows_are_half_open_and_lifetime_wraps() -> None:
    """周期末与下周期初相接不能误记为失效，但窗口 end 必须失效。"""
    edge = Edge(0, 0, 1, 0)
    geometry = ContactPlan((0, 1), (Contact(edge, windows=((0, 2), (8, 10))),), period=10)
    assert geometry.available(edge, 8)
    assert not geometry.available(edge, 2)
    assert geometry.available(edge, 10)
    assert geometry.lifetime(edge, 9, horizon=8) == pytest.approx(3)
    assert geometry.lifetime(edge, 3, horizon=8) == 0
    assert geometry.next_event(10) == 12
    # 若整周期都可用，预测寿命应截到 horizon，而不是当前周期末。
    full = ContactPlan((0, 1), (Contact(edge, windows=((0, 10),)),), period=10)
    assert full.lifetime(edge, 9, horizon=25) == 25


def test_absolute_windows_and_no_future_event() -> None:
    """绝对计划不重复，静态计划也不会在每一步制造虚假事件。"""
    edge = Edge(0, 0, 1, 0)
    geometry = ContactPlan((0, 1), (Contact(edge, windows=((1, 3), (3, 5))),))
    assert geometry.lifetime(edge, 2, 10) == 3
    assert not geometry.available(edge, 5)
    assert math.isinf(geometry.next_event(5))
    assert geometry.next_event(0) == 1


def test_route_excludes_two_hops_reusing_one_terminal() -> None:
    """卫星可连通不等于物理路径可行，中间节点必须用两个不同终端。"""
    first = Edge(0, 0, 1, 0)
    conflicting = Edge(1, 0, 2, 0)
    legal = Edge(1, 1, 2, 1)
    geometry = ContactPlan((0, 1, 2), tuple(Contact(e) for e in (first, conflicting, legal)))
    env = RoutingEnv(EnvConfig(pat_duration=0.0), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 2, 0.0, 10.0, 10.0, 1.0))
    snapshot = env.observe()
    assert btrdr_candidate_snapshot(snapshot, max_paths=4).candidates[0] == [(first, legal)]
    assert btrdr_candidate_snapshot(snapshot, max_paths=4, max_hops=1).candidates[0] == []


def test_parallel_terminal_pairs_remain_distinct_candidates() -> None:
    """同一卫星对的不同终端实现应占据不同动作索引。"""
    edges = (Edge(0, 0, 1, 0), Edge(0, 1, 1, 1))
    geometry = ContactPlan((0, 1), tuple(Contact(e) for e in edges))
    env = RoutingEnv(EnvConfig(pat_duration=0.0), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0.0, 10.0, 10.0, 1.0))
    assert btrdr_candidate_snapshot(env.observe()).candidates[0] == [(edges[0],), (edges[1],)]


def test_poisson_sequence_is_seeded_and_independent_of_rollout_slicing() -> None:
    """连续 rollout 不重抽生命周期或业务；改变数据切片不能改变同一随机场景。"""
    rates = {(0, 1): 0.8, (1, 2): 0.6}
    whole = PoissonTraffic(rates, seed=23).arrivals(0, 30)
    sliced = PoissonTraffic(rates, seed=23)
    chunks = sliced.arrivals(0, 3) + sliced.arrivals(3, 12) + sliced.arrivals(12, 30)
    assert whole == chunks
    assert whole
    assert all(0 <= f.arrival_time < 30 for f in whole)
    assert all(f.remaining_data == f.total_data for f in whole)
    sliced.reset()
    assert sliced.arrivals(0, 30) == whole
    assert PoissonTraffic(rates, seed=24).arrivals(0, 30) != whole


def test_scripted_traffic_does_not_reveal_or_mutate_future_tasks() -> None:
    """未到达任务不能提前返回；对当前副本扣数据不污染未来 reset。"""
    task = Flow(0, 0, 1, 2, 10, 10, 1)
    traffic = ScriptedTraffic([task])
    assert traffic.arrivals(0, 2) == []
    delivered = traffic.arrivals(2, 3)
    assert len(delivered) == 1
    delivered[0].remaining_data = 0
    traffic.reset()
    assert traffic.arrivals(0, 3)[0].remaining_data == 10
    with pytest.raises(ValueError):
        traffic.arrivals(1, 4)


@pytest.mark.parametrize("kwargs", [
    {"delta_t": 0}, {"pat_duration": -1}, {"switch_protocol": "unknown"},
    {"max_paths": 2.5}, {"max_hops": True}, {"allow_rejection": "false"},
])
def test_invalid_environment_config_fails_early(kwargs) -> None:
    """参数错误应在运行前报告，避免产生难以解释的实验数据。"""
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)
    with pytest.raises(ValueError):
        CostWeights(waiting=-1)
