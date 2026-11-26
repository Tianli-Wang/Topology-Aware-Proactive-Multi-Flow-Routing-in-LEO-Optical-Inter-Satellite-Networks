"""用可手算的 v9 算例验证真实环境的时间与资源账本。"""

import pytest

from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, LinkStatus
from leo_routing.scenario.traffic import ScriptedTraffic
from test_environment import TestGeometry, task


class PerEdgePAT(TestGeometry):
    """为各条物理边提供固定建链耗时，其他几何条件沿用小网络测试。"""

    def __init__(self, durations):
        super().__init__(durations)
        self.durations = durations

    def pat_duration(self, edge, default):
        return self.durations[edge]


def make_v9(durations, *, flows=(), heartbeat=20, slots=4, sample_pat=None):
    """将心跳设得足够长，以观察真正由物理事件触发的决策边界。"""
    config = EnvConfig(event_driven=True, delta_t=heartbeat, channel_slots=slots,
                       weights=CostWeights(switch=0, pat_start=0, invalid=0, rejection=0),
                       allow_rejection=False, generate_candidates=False)
    return RoutingEnv(config, PerEdgePAT(durations), ScriptedTraffic(flows), sample_pat=sample_pat)


@pytest.mark.parametrize("reuse", [False, True])
def test_parallel_slow_hop_erases_reuse_gain(reuse):
    """共享跳的冷启动 8 秒、复用余时 2 秒，另一路径跳始终需 10 秒。"""
    shared = Edge(0, 0, 1, 0)
    slow = Edge(1, 1, 2, 0)
    env = make_v9({shared: 8, slow: 10}, flows=[task(1, destination=2, arrival=6, data=1)])
    if reuse:
        env.add_flow(task(0))
    arrival = env.step({0: Action.route((shared,))} if reuse else {})
    assert arrival.snapshot.time == 6
    assert arrival.decision_triggers == ("arrival",)
    result = env.step({1: Action.route((shared, slow))}, until=17)
    # 两个分支均在 t=16 开始服务，1 秒后完成。流 1 等待均为 10 秒。
    assert result.snapshot.time == 17
    assert result.events["completions"] == 1
    assert env.summary()["per_pair"][-1]["mean_completion_seconds"] == pytest.approx(11)
    assert result.events["pat_starts"] == (1 if reuse else 2)


@pytest.mark.parametrize("share, ready", [(True, 1), (False, 10)])
def test_shared_edge_vs_waiting_to_repoint(share, ready):
    """共享只等其余跳 1 秒，异向请求须等关键终端释放 6 秒再建链 4 秒。"""
    current = Edge(0, 0, 1, 0)
    shared_tail = Edge(1, 1, 3, 0)
    repointed = Edge(0, 0, 2, 0)
    repointed_tail = Edge(2, 1, 3, 0)
    env = make_v9({current: 0, shared_tail: 1, repointed: 4, repointed_tail: 1},
                  flows=[task(0, data=6), task(1, destination=3, data=1)])
    route = (current, shared_tail) if share else (repointed, repointed_tail)
    result = env.step({0: Action.route((current,)), 1: Action.route(route)})
    if not share:
        assert (result.snapshot.time, result.events["invalid"]) == (6, 1)
        result = env.step({1: Action.route(route)})
    assert result.snapshot.time == ready + 1
    assert env.summary()["per_pair"][-1]["mean_completion_seconds"] == pytest.approx(ready + 1)


def test_reserved_slots_block_third_flow_and_release_at_completion():
    """两条待接入流分别预留槽位，共用一次 PAT。流完成时剩余流可获批。"""
    edge = Edge(0, 0, 1, 0)
    env = make_v9({edge: 2}, heartbeat=1, slots=2, flows=[task(0, data=1), task(1), task(2)])
    phase = env.step({fid: Action.route((edge,)) for fid in range(3)})
    assert phase.events["pat_starts"] == 1
    assert phase.events["invalid"] == 1
    assert phase.snapshot.active_slots == {}
    assert phase.snapshot.occupied_slots == {edge: 2}
    active = env.step({})
    assert active.snapshot.active_slots == {edge: 2}
    assert active.decision_triggers == ("heartbeat",)
    released = env.step({})
    assert released.snapshot.occupied_slots == {edge: 1}
    assert released.decision_triggers == ("heartbeat", "resource_change")
    env.step({2: Action.route((edge,))}, until=3.5)
    assert env.observe().active_slots == {edge: 2}


def test_heartbeat_arrival_and_background_pat_use_one_snapshot():
    """t=2 的 PAT 成功只开始交付，直到 t=4 心跳与新到达才调用策略。"""
    edge = Edge(0, 0, 1, 0)
    env = make_v9({edge: 2}, heartbeat=4, flows=[task(0), task(1, arrival=4)])
    assert set(env.observe().flows) == {0}
    result = env.step({0: Action.route((edge,))})
    assert result.snapshot.time == 4
    assert result.duration_s == 4
    assert result.decision_triggers == ("heartbeat", "arrival")
    assert set(result.snapshot.flows) == {0, 1}
    assert result.snapshot.flows[0].remaining_data == 98
    assert result.components["waiting"] == pytest.approx(2)


def test_failed_pat_is_hidden_until_event_and_releases_every_reference():
    """注入共享边失败，动作时只提供名义时长，失败时统一撤销各目标。"""
    edge = Edge(0, 0, 1, 0)
    env = make_v9({edge: 9}, heartbeat=1, flows=[task(0), task(1)],
                  sample_pat=lambda edge, time, nominal, rng: (1.5, False))
    pending = env.step({0: Action.route((edge,)), 1: Action.route((edge,))})
    assert pending.snapshot.links[edge].remaining_pat == 8
    assert pending.snapshot.pat_elapsed_s == {edge: 1}
    assert pending.events["pat_starts"] == 1
    failed = env.step({})
    assert (failed.snapshot.time, failed.events["pat_failures"]) == (1.5, 1)
    assert failed.decision_triggers == ("resource_change",)
    assert failed.snapshot.links[edge].status == LinkStatus.OFF
    assert failed.snapshot.occupied_slots == {}
    assert all(flow.target_path is None for flow in failed.snapshot.flows.values())


def test_ordered_fallback_uses_other_terminal_after_conflict():
    """较早流获批后，另一流沿次选完整路径获批，首选冲突不拆旧路。"""
    first = Edge(0, 0, 1, 0)
    conflict = Edge(0, 0, 2, 0)
    backup = Edge(0, 1, 2, 1)
    env = make_v9({first: 2, conflict: 2, backup: 2}, flows=[task(0), task(1, destination=2)])
    result = env.step({0: Action.route((first,)),
                       1: (Action.route((conflict,)), Action.route((backup,)))}, until=1)
    assert result.events["invalid"] == 0
    assert result.snapshot.flows[1].target_path == (backup,)
    assert result.snapshot.links[conflict].status == LinkStatus.OFF


def test_mbb_common_edge_counts_one_slot_for_same_flow():
    """新旧路径共享第一跳时，单槽容量仍允许同一流先建后拆。"""
    shared = Edge(0, 0, 1, 0)
    old_tail = Edge(1, 1, 3, 0)
    new_first = Edge(1, 2, 2, 0)
    new_tail = Edge(2, 1, 3, 1)
    env = make_v9({shared: 0, old_tail: 0, new_first: 2, new_tail: 2}, slots=1, flows=[task(0, destination=3)])
    env.step({0: Action.route((shared, old_tail))}, until=1)
    result = env.step({0: Action.route((shared, new_first, new_tail))}, until=2)
    assert result.snapshot.active_slots == {shared: 1, old_tail: 1}
    assert result.snapshot.occupied_slots == {shared: 1, old_tail: 1, new_first: 1, new_tail: 1}
    promoted = env.step({})
    assert promoted.snapshot.time == 3
    assert promoted.decision_triggers == ("resource_change",)
    assert promoted.snapshot.links[old_tail].status == LinkStatus.OFF


def test_invalid_pat_sample_leaves_no_partial_route():
    """第二跳的采样无效时，首跳也不得启动，原有流仍保持待接入。"""
    first = Edge(0, 0, 1, 0)
    second = Edge(1, 1, 2, 0)

    def sample(edge, time, nominal, rng):
        return (nominal, True) if edge == first else (-1, False)

    env = make_v9({first: 2, second: 2}, flows=[task(0, destination=2)], sample_pat=sample)
    with pytest.raises(ValueError, match="PAT"):
        env.step({0: Action.route((first, second))})
    assert env.flows[0].target_path is None
    assert env.totals["pat_starts"] == 0
    env.assert_invariants()
