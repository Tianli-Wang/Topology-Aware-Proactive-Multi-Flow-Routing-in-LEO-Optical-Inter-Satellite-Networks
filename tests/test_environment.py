"""用可手算的小网络验证物理事件，而非复写环境内部算法。

这些测试专门固定 PAT、到达、完成和几何事件的真实时间；若环境把它们
粗略量化到决策边界，即使普通演示看起来正常，这里的积分断言仍会失败。
"""

from copy import deepcopy
import math

import pytest

from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow, LinkStatus


class TestGeometry:
    """测试专用几何：边始终可见，或在给定时刻永久失效。

    每条边距离固定为光速的 0.01 倍，对应 10 ms 传播时延；参考时延
    同样取 10 ms，故一跳的归一化传播成本率正好为 1，便于手算。
    """

    __test__ = False

    def __init__(self, edges, closes=None):
        self.edges = tuple(edges)
        self.nodes = tuple(sorted({v for e in self.edges for v in (e.i, e.j)}))
        self.closes = closes or {}

    def available(self, edge, time):
        return time < self.closes.get(edge, math.inf)

    def distance(self, edge, time):
        return 2_997_924.58

    def next_event(self, time):
        return min((t for t in self.closes.values() if t > time), default=math.inf)

    def lifetime(self, edge, time, horizon):
        return max(0.0, min(horizon, self.closes.get(edge, math.inf) - time))

    def phase(self, time):
        return 0.0


class TestTraffic:
    """确定性任务流；严格使用 [start,end) 避免边界任务丢失或重复。"""

    __test__ = False

    def __init__(self, flows=()):
        self.flows = tuple(flows)

    def reset(self, seed=None):
        # 该输入无内部游标，独立实验按时间重新查询即可精确重现。
        pass

    def arrivals(self, start, end):
        return [deepcopy(f) for f in self.flows if start <= f.arrival_time < end]


def task(fid=0, source=0, destination=1, data=100.0, arrival=0.0, rate=1.0):
    """只创建尚未接入任务，禁止测试绕过环境直接注入 ACTIVE 路径。"""
    return Flow(fid, source, destination, arrival, data, data, rate)


def make_env(edges, *, delta=1.0, pat=0.0, protocol="make_before_break", closes=None,
             traffic=(), allow_rejection=True):
    """成本权重全取 1，使成本分量能直接与物理积分比较。"""
    weights = CostWeights(waiting=1, interruption=1, latency=1, rejection=1,
                          switch=1, pat_start=1, invalid=1)
    config = EnvConfig(delta_t=delta, pat_duration=pat, switch_protocol=protocol,
                       allow_rejection=allow_rejection, weights=weights)
    return RoutingEnv(config, TestGeometry(edges, closes), TestTraffic(traffic))


def test_pat_and_completion_use_actual_times_inside_decision_interval():
    """PAT 在 t=2 完成，任务在 t=5 完成，而非等到 t=4/t=8 决策边界。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], delta=4, pat=2)
    env.add_flow(task(data=3))

    first = env.step({0: Action.route((edge,))})
    assert env.flows[0].remaining_data == pytest.approx(1)
    assert first.components["waiting"] == pytest.approx(2 / 4)
    assert first.components["latency"] == pytest.approx(2 / 4)
    assert first.events["pat_starts"] == 1
    assert env.links[edge].status == LinkStatus.ACTIVE

    second = env.step({0: Action.keep()})
    assert second.events["completions"] == 1
    assert second.components["latency"] == pytest.approx(1 / 4)
    assert env.summary()["mean_completion_seconds"] == pytest.approx(5)
    assert env.summary()["delivered_bits"] == pytest.approx(3)
    assert env.links[edge].status == LinkStatus.OFF
    assert not env.flows


def test_shared_link_starts_pat_once_and_survives_one_flow_completion():
    """两条流共用一条物理边；共享不分速率，完成一条也不能拆掉另一条的边。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], delta=4, pat=2)
    env.add_flow(task(0, data=1))
    env.add_flow(task(1, data=10))
    result = env.step({0: Action.route((edge,)), 1: Action.route((edge,))})

    assert result.events["pat_starts"] == 1
    assert result.events["completions"] == 1
    assert set(env.flows) == {1}
    assert env.flows[1].remaining_data == pytest.approx(8)
    assert env.links[edge].status == LinkStatus.ACTIVE
    assert result.components["waiting"] == pytest.approx(4 / 4)
    assert result.components["latency"] == pytest.approx(3 / 4)
    env.assert_invariants()


def test_conflicting_joint_request_is_atomic_and_uses_fixed_id_priority():
    """即使输入字典把编号大的流放前面，编号小的流仍先获批；失败请求无残留。"""
    winner = Edge(0, 0, 1, 0)
    conflict = Edge(0, 0, 2, 0)
    tail = Edge(2, 1, 3, 0)
    env = make_env([winner, conflict, tail], pat=10)
    env.add_flow(task(0))
    env.add_flow(task(1, destination=3))
    result = env.step({1: Action.route((conflict, tail)), 0: Action.route((winner,))})

    assert result.events["invalid"] == 1
    assert result.events["pat_starts"] == 1
    assert env.flows[0].target_path == (winner,)
    assert env.flows[1].target_path is None
    assert env.links[winner].status == LinkStatus.PAT
    assert env.links[conflict].status == LinkStatus.OFF
    assert env.links[tail].status == LinkStatus.OFF


def test_path_cannot_reuse_same_terminal_for_two_different_hops():
    """卫星路径连通并不代表终端可行；中继两跳需要不同终端。"""
    first = Edge(0, 0, 1, 0)
    second = Edge(1, 0, 2, 0)
    env = make_env([first, second])
    env.add_flow(task(destination=2))
    result = env.step({0: Action.route((first, second))})
    assert result.events["invalid"] == 1
    assert result.events["pat_starts"] == 0
    assert all(link.status == LinkStatus.OFF for link in env.links.values())


def test_geometry_loss_inside_interval_counts_interruption_not_initial_waiting():
    """t=3 失效：第二个 [2,4) 区间先服务 1 秒，再中断 1 秒。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], delta=2, closes={edge: 3})
    env.add_flow(task())
    env.step({0: Action.route((edge,))})
    result = env.step({0: Action.keep()})
    assert env.flows[0].remaining_data == pytest.approx(97)
    assert env.flows[0].ever_served
    assert env.flows[0].service_path is None
    assert result.components["latency"] == pytest.approx(0.5)
    assert result.components["interruption"] == pytest.approx(0.5)
    assert result.components["waiting"] == 0
    assert env.links[edge].status == LinkStatus.OFF


@pytest.mark.parametrize("protocol, delivered_during_switch, interruption", [
    ("make_before_break", 2, 0),
    ("break_before_make", 0, 1),
])
def test_switch_protocol_controls_old_service_during_target_pat(
        protocol, delivered_during_switch, interruption):
    """备用终端足够时，MBB 在新路 PAT 期间保留旧路，BBM 产生真实中断。"""
    old = Edge(0, 0, 1, 0)
    new = Edge(0, 1, 1, 1)
    env = make_env([old, new], delta=2, pat=2, protocol=protocol)
    env.add_flow(task())
    env.step({0: Action.route((old,))})
    before = env.flows[0].remaining_data
    result = env.step({0: Action.route((new,))})
    assert before - env.flows[0].remaining_data == pytest.approx(delivered_during_switch)
    assert result.components["interruption"] == pytest.approx(interruption)
    assert result.events["switches"] == 1
    assert env.flows[0].service_path == (new,)
    assert env.flows[0].target_path is None
    assert env.links[old].status == LinkStatus.OFF
    assert env.links[new].status == LinkStatus.ACTIVE


@pytest.mark.parametrize("protocol, accepted", [
    ("make_before_break", False),
    ("break_before_make", True),
])
def test_bbm_can_reuse_released_terminal_but_mbb_cannot(protocol, accepted):
    """新路径与旧路径争用源终端：只有先拆后建可以通过该事务。"""
    old = Edge(0, 0, 1, 0)
    first = Edge(0, 0, 2, 0)
    second = Edge(1, 1, 2, 1)
    env = make_env([old, first, second], delta=1, pat=1, protocol=protocol)
    env.add_flow(task())
    env.step({0: Action.route((old,))})
    result = env.step({0: Action.route((first, second))})
    assert result.events["invalid"] == (0 if accepted else 1)
    assert result.events["pat_starts"] == (2 if accepted else 0)
    assert env.flows[0].service_path == ((first, second) if accepted else (old,))


def test_rejection_is_failure_event_and_releases_unused_links():
    """拒绝不会被记成数据交付完成，拒绝同时取消尚未完成的 PAT。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], pat=10)
    env.add_flow(task())
    env.step({0: Action.route((edge,))})
    result = env.step({0: Action.reject()})
    assert result.events["rejections"] == 1
    assert result.events["completions"] == 0
    assert result.components["rejection"] == 1
    assert result.components["waiting"] == 0
    assert env.links[edge].status == LinkStatus.OFF
    assert env.summary()["rejection_rate"] == 1
    assert env.summary()["completion_rate"] == 0


def test_disabled_rejection_preserves_existing_request():
    """禁用拒绝后，非法拒绝只能计违规，不能导致任务从系统消失。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], pat=10, allow_rejection=False)
    env.add_flow(task())
    env.step({0: Action.route((edge,))})
    result = env.step({0: Action.reject()})
    assert result.events["invalid"] == 1
    assert result.events["rejections"] == 0
    assert env.flows[0].target_path == (edge,)
    assert env.links[edge].remaining_pat == pytest.approx(8)


def test_continuous_steps_preserve_pat_and_do_not_terminate():
    """多次调用 step 对应同一持续运行网络，不存在隐含 episode 或片段重置。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], pat=3)
    env.add_flow(task())
    for index in range(3):
        result = env.step({0: Action.route((edge,))} if index == 0 else {})
        assert not result.terminated and not result.truncated
        assert env.time == index + 1
        assert env.links[edge].remaining_pat == pytest.approx(2 - index)
    assert env.totals["pat_starts"] == 1
    assert env.links[edge].status == LinkStatus.ACTIVE
    assert env.flows[0].remaining_data == 100


def test_arrival_waiting_integral_starts_at_actual_arrival_time():
    """t=0.25 到达，只为本区间剩余 0.75 秒计等待；下一决策方可接入。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], traffic=[task(data=0.25, arrival=0.25)])
    first = env.step({})
    assert first.events["arrivals"] == 1
    assert first.components["waiting"] == pytest.approx(0.75)
    second = env.step({0: Action.route((edge,))})
    assert second.events["completions"] == 1
    assert second.components["latency"] == pytest.approx(0.25)
    assert env.summary()["mean_completion_seconds"] == pytest.approx(1)


def test_completion_at_geometry_loss_is_counted_before_link_cleanup():
    """t=3 恰好交付完毕并失去几何可见性，应算完成，不应算中断或拒绝。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], delta=4, closes={edge: 3})
    env.add_flow(task(data=3))
    result = env.step({0: Action.route((edge,))})
    assert result.events["completions"] == 1
    assert result.events["rejections"] == 0
    assert result.components["interruption"] == 0
    assert env.summary()["mean_completion_seconds"] == pytest.approx(3)


def test_pat_completion_at_geometry_loss_never_delivers_data():
    """t=2 的 PAT 完成与失效重合，没有正时长 ACTIVE 区间，不能交付数据。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge], delta=3, pat=2, closes={edge: 2})
    env.add_flow(task())
    result = env.step({0: Action.route((edge,))})
    assert env.flows[0].remaining_data == 100
    assert not env.flows[0].ever_served
    assert env.flows[0].target_path is None
    assert result.components["waiting"] == pytest.approx(1)
    assert result.components["latency"] == 0
    assert env.links[edge].status == LinkStatus.OFF


def test_snapshot_is_detached_from_environment_state():
    """策略读取独立快照，修改观测不能绕过执行层改写真实资源或数据量。"""
    edge = Edge(0, 0, 1, 0)
    env = make_env([edge])
    env.add_flow(task())
    snapshot = env.observe()
    snapshot.flows[0].remaining_data = 0
    snapshot.links[edge].status = LinkStatus.ACTIVE
    assert env.flows[0].remaining_data == 100
    assert env.links[edge].status == LinkStatus.OFF


def test_high_rate_completion_does_not_stall_on_floating_point_residual():
    """大数据量/速率下完成时刻舍入不能留下不可推进的微小剩余量。

    在 t=128.31 开始传输 4,123,456.789 bit、速率 1 Mbit/s 时，浮点
    时间差再乘速率可能比剩余量少约 1e-8 bit。若把这一残量继续当成
    未完成任务，其新完成时刻会舍入回当前时刻，形成零时长事件死循环。
    用隔离子进程及超时检查，确保该回归在失败时也不会挂住整个测试集。
    """
    import json
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    code = f"""
import json
import sys
sys.path[:0] = [{str(root / 'src')!r}, {str(root / 'tests')!r}]
from test_environment import make_env, task
from leo_routing.core.models import Action, Edge
edge = Edge(0, 0, 1, 0)
env = make_env([edge], delta=128.31)
env.step({{}})
env.add_flow(task(data=4_123_456.789, arrival=128.31, rate=1_000_000))
result = env.step({{0: Action.route((edge,))}})
assert result.events['completions'] == 1
assert not env.flows
print(json.dumps(env.summary()))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=10, check=True)
    summary = json.loads(result.stdout)
    assert summary["time_seconds"] == pytest.approx(256.62)
    assert summary["delivered_bits"] == pytest.approx(4_123_456.789)
    assert summary["mean_completion_seconds"] == pytest.approx(4.123456789)



def test_proactive_timely_ready_rate_tracks_ready_vs_missed_and_ignores_unneeded():
    """验证旧路失效前备路及时就绪率口径：及时切换计分子、断路未就绪计分母、非临期切换不干扰。"""
    e1 = Edge(0, 0, 1, 0)
    e2 = Edge(0, 1, 1, 1)
    # 情况 A：e1 在 t=10 失效，流在 t=5 (min_life=5<=15) 提前建备路 e2，t=7 就绪 -> timely_ready=1
    env_a = make_env([e1, e2], closes={e1: 10.0}, delta=1.0, pat=2.0)
    env_a.add_flow(task(fid=0, data=25.0, rate=1.0))
    env_a.step({0: Action.route((e1,))}, until=5.0)
    while env_a.time < 5.0 - 1e-9:
        env_a.step({}, until=5.0)
    env_a.step({0: Action.route((e2,))}, until=8.0)
    while env_a.time < 8.0 - 1e-9:
        env_a.step({}, until=8.0)
    sum_a = env_a.summary()
    assert sum_a["handover_timely_ready"] == 1
    assert sum_a["handover_missed_expiry"] == 0
    assert sum_a["proactive_timely_ready_rate"] == pytest.approx(1.0)

    # 情况 B：e1 在 t=10 失效，不提前建路导致 t=10 中断 -> missed_expiry=1
    env_b = make_env([e1, e2], closes={e1: 10.0}, delta=1.0, pat=2.0)
    env_b.add_flow(task(fid=0, data=25.0, rate=1.0))
    env_b.step({0: Action.route((e1,))}, until=11.0)
    while env_b.time < 11.0 - 1e-9:
        env_b.step({}, until=11.0)
    sum_b = env_b.summary()
    assert sum_b["handover_timely_ready"] == 0
    assert sum_b["handover_missed_expiry"] == 1
    assert sum_b["proactive_timely_ready_rate"] == pytest.approx(0.0)

    # 情况 C：e1 余寿 50s > 15s 且只需 25s（lookahead=60），提前切换到 e2 不属于切换需求事件
    env_c = make_env([e1, e2], closes={e1: 50.0}, delta=1.0, pat=2.0)
    env_c.config = EnvConfig(
        delta_t=1.0,
        pat_duration=2.0,
        lookahead=60.0,
        switch_protocol="make_before_break",
        allow_rejection=True,
        weights=env_c.config.weights,
    )
    env_c.add_flow(task(fid=0, data=25.0, rate=1.0))
    env_c.step({0: Action.route((e1,))}, until=4.0)
    while env_c.time < 4.0 - 1e-9:
        env_c.step({}, until=4.0)
    env_c.step({0: Action.route((e2,))}, until=7.0)
    while env_c.time < 7.0 - 1e-9:
        env_c.step({}, until=7.0)
    sum_c = env_c.summary()
    assert sum_c["handover_timely_ready"] == 0
    assert sum_c["handover_missed_expiry"] == 0
    assert sum_c["proactive_timely_ready_rate"] is None


def test_stage2_terminal_index_and_batch_preview_equivalence():
    """阶段2核验：物理终端增量反查表、批量掩码核验与同边/异边/MBB/BBM/CANCEL物理语义严格等价。"""
    from dataclasses import replace as dc_replace

    # e0=(0:0-1:0), e_conflict=(0:0-1:1) 与 e0 共享终端 (0, 0)；e_parallel=(0:1-1:2) 使用独立终端；e_hop2=(1:3-2:1)
    e0 = Edge(0, 0, 1, 0)
    e_conflict = Edge(0, 0, 1, 1)
    e_parallel = Edge(0, 1, 1, 2)
    e_bad_loop = Edge(0, 2, 2, 0)
    e_hop2 = Edge(1, 3, 2, 1)

    def make_slot_env(edges, *, pat=1.0, protocol="make_before_break"):
        return RoutingEnv(
            EnvConfig(
                delta_t=1.0,
                pat_duration=pat,
                switch_protocol=protocol,
                allow_rejection=True,
                channel_slots=4,
            ),
            TestGeometry(edges),
            TestTraffic(),
        )

    # 1) 同边并发槽位上限 (channel_slots=4) 与跨边终端互斥
    env = make_slot_env([e0, e_conflict, e_parallel, e_bad_loop, e_hop2], pat=1.0)
    for fid in range(5):
        env.add_flow(Flow(fid, 0, 1, 0.0, 100.0, 100.0, 1.0))

    snap = env.observe()
    assert snap.occupied_terminals == {}
    cand_actions = [
        Action.keep(),
        Action.cancel(),
        Action.reject(),
        Action.route((e0,)),
        Action.route((e_conflict,)),
        Action.route((e_parallel,)),
        Action.route((e_parallel, e_hop2)),
    ]

    # 依次将前 4 个流接入 e0（验证同边最多占 4 槽；snap0 严格不可变）
    orig_snap = snap
    cur = snap
    for fid in range(4):
        batch_flags = env.can_preview_actions(cur, fid, cand_actions)
        single_flags = [env.can_preview_action(cur, fid, act) for act in cand_actions]
        preview_flags = [env.preview_action(cur, fid, act) is not None for act in cand_actions]
        assert batch_flags == single_flags == preview_flags
        # Action.reject() 返回 False（因 ActionKind.ROUTE / CANCEL / KEEP 外均无效），e0 允许共享，e_conflict 仅第 0 个流可选
        if fid == 0:
            assert batch_flags == [True, False, False, True, True, True, False]
        else:
            assert batch_flags == [True, False, False, True, False, True, False]
        nxt = env.preview_action(cur, fid, Action.route((e0,)))
        assert nxt is not None
        assert nxt.occupied_slots[e0] == fid + 1
        assert nxt.occupied_terminals[(0, 0)] == e0
        assert nxt.occupied_terminals[(1, 0)] == e0
        cur = nxt

    # 原快照不可被污染
    assert orig_snap.occupied_slots == {}
    assert orig_snap.occupied_terminals == {}

    # 第 5 个流在 e0 已满 4 槽时不可再选 e0，也不能选 e_conflict，但可选独立终端 e_parallel
    batch_f4 = env.can_preview_actions(cur, 4, cand_actions)
    single_f4 = [env.can_preview_action(cur, 4, act) for act in cand_actions]
    preview_f4 = [env.preview_action(cur, 4, act) is not None for act in cand_actions]
    assert batch_f4 == single_f4 == preview_f4
    assert batch_f4 == [True, False, False, False, False, True, False]

    # 2) 回退路径等价性：当 Snapshot.occupied_terminals is None（旧/合成快照）时结果完全一致
    legacy_cur = dc_replace(cur, occupied_terminals=None)
    assert env.can_preview_actions(legacy_cur, 4, cand_actions) == batch_f4
    assert [env.can_preview_action(legacy_cur, 4, act) for act in cand_actions] == single_f4

    # 3) 验证 CANCEL 释放单占终端后，后续流可合法使用冲突边 e_conflict
    env_cancel = make_slot_env([e0, e_conflict, e_parallel], pat=2.0)
    env_cancel.add_flow(Flow(0, 0, 1, 0.0, 100.0, 100.0, 1.0))
    env_cancel.add_flow(Flow(1, 0, 1, 0.0, 100.0, 100.0, 1.0))
    # 首步流 0 建立 e0（PAT 2s），步长 1s 后仍处于 PAT 中
    s_cancel = env_cancel.step({0: Action.route((e0,)), 1: Action.keep()}, order=(0, 1)).snapshot
    assert s_cancel.occupied_terminals == {(0, 0): e0, (1, 0): e0}
    assert env_cancel.can_preview_action(s_cancel, 1, Action.route((e_conflict,))) is False
    s_after_cancel = env_cancel.preview_action(s_cancel, 0, Action.cancel())
    assert s_after_cancel is not None
    assert s_after_cancel.occupied_slots == {}
    assert s_after_cancel.occupied_terminals == {}
    assert env_cancel.can_preview_action(s_after_cancel, 1, Action.route((e_conflict,))) is True

    # 4) 验证 BBM 下孤占释放可重用同一终端 vs 多流共享(cnt=2)时禁止重用，以及 MBB 新旧路径并集仅占 1 槽
    for protocol in ("break_before_make", "make_before_break"):
        env_sw = make_slot_env([e0, e_conflict, e_parallel], pat=1.0, protocol=protocol)
        # 情况 4a：流 0 独占 e0 并完成 1s PAT 激活服务，切换至冲突边 e_conflict；BBM 允许（释放 e0），MBB 拒绝（新旧并集互斥）
        env_sw.add_flow(Flow(0, 0, 1, 0.0, 100.0, 100.0, 1.0))
        snap_solo = env_sw.step({0: Action.route((e0,))}, order=(0,)).snapshot
        assert snap_solo.flows[0].service_path == (e0,)
        expected_conflict = protocol == "break_before_make"
        assert env_sw.can_preview_action(snap_solo, 0, Action.route((e_conflict,))) is expected_conflict
        assert env_sw.can_preview_actions(
            snap_solo, 0, [Action.route((e0,)), Action.route((e_conflict,)), Action.route((e_parallel,))]
        ) == [True, expected_conflict, True]

        # 情况 4b：流 1 也接入 e0（cnt=2），此时即便 BBM 释放流 0 的槽位，e0 仍被流 1 占用，切换至 e_conflict 必须失败
        env_sw.add_flow(Flow(1, 0, 1, snap_solo.time, 100.0, 100.0, 1.0))
        snap_shared = env_sw.step({0: Action.keep(), 1: Action.route((e0,))}, order=(0, 1)).snapshot
        assert snap_shared.occupied_slots[e0] == 2
        assert env_sw.can_preview_action(snap_shared, 0, Action.route((e_conflict,))) is False
        assert (env_sw.preview_action(snap_shared, 0, Action.route((e_conflict,))) is not None) is False
        # 流 0 切换至自身 e0 或无冲突边 e_parallel 仍然合法，且 MBB 保留 e0、BBM 退回 1 槽
        nxt_sw = env_sw.preview_action(snap_shared, 0, Action.route((e_parallel,)))
        assert nxt_sw is not None
        assert nxt_sw.occupied_slots[e_parallel] == 1
        assert nxt_sw.occupied_slots[e0] == (2 if protocol == "make_before_break" else 1)
