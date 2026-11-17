"""可手算小图上的基线行为回归，区分距离、保持、PAT、预测与多流协调。

测试以 light_speed=1 将数值距离直接当作传播秒数，避免公式中的单位
掩盖选路差异。每个断言来自不同路径的可比后果，而不是复写搜索过程。
"""

from copy import deepcopy

import pytest

from leo_routing.baseline.baselines import make_policy
from leo_routing.core.config import EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.core.models import Action, ActionKind, Edge, Flow, LinkState, LinkStatus, Snapshot
from leo_routing.scenario.traffic import ScriptedTraffic


POLICIES = ("shortest", "persistent_shortest", "delay_bounded", "pat_aware",
            "geometry_aware", "centralized_greedy")


def snapshot_for(distances, *, source=0, destination=2, states=None, pat=2., life=100.):
    """构造完整物理图，但故意不给有限候选路径，验证策略不依赖截断候选。"""
    states = states or {}
    return Snapshot(
        time=0., step_index=0,
        links={e: LinkState(e, states.get(e, LinkStatus.OFF)) for e in distances},
        flows={0: Flow(0, source, destination, 0., 100., 100., 1.)}, candidates={0: []},
        available={e: True for e in distances}, future_lifetime={e: life for e in distances},
        horizon=100., phase=0., distance_m=distances.copy(),
        pat_duration_s={e: pat for e in distances}, light_speed=1., delta_t=1.,
    )


def two_routes(direct_distance=10., via_distance=2.):
    """直达边与两跳路径使用不同源宿终端，允许先建后拆时同时占用。"""
    direct = Edge(0, 0, 2, 0)
    first, second = Edge(0, 1, 1, 0), Edge(1, 1, 2, 1)
    snapshot = snapshot_for({direct: direct_distance, first: via_distance, second: via_distance})
    return snapshot, (direct,), (first, second)


def serve(snapshot, path):
    """只在策略快照中构造既有服务，真实状态执行另由 RoutingEnv 验证。"""
    snapshot.flows[0].service_path = path
    snapshot.flows[0].ever_served = True
    for edge in path:
        snapshot.links[edge].status = LinkStatus.ACTIVE


def test_shortest_and_persistent_shortest_make_different_stability_choices():
    snapshot, old, via = two_routes()
    serve(snapshot, old)
    assert make_policy("shortest").select(snapshot)[0].path == via
    assert make_policy("persistent_shortest").select(snapshot)[0].kind == ActionKind.KEEP
    # 不再有服务路径时，持续策略也必须选完整图中的传播最短路。
    snapshot.flows[0].service_path = None
    assert make_policy("persistent_shortest").select(snapshot)[0].path == via


@pytest.mark.parametrize("stretch,expected_keep", [(2., False), (2.5, True), (3., True)])
def test_delay_bound_includes_exact_threshold(stretch, expected_keep):
    """旧路径10秒、最短路4秒；等于2.5倍门槛时应保留，而非反复切换。"""
    snapshot, old, via = two_routes()
    serve(snapshot, old)
    action = make_policy("delay_bounded", {"delay_stretch": stretch}).select(snapshot)[0]
    assert (action.kind == ActionKind.KEEP) is expected_keep
    if not expected_keep:
        assert action.path == via


def test_parallel_pat_bottleneck_is_maximum_not_sum():
    """两跳传播合计1、并行PAT各3，其总分4；直达传播2加PAT3为5。"""
    snapshot, direct, via = two_routes(direct_distance=2., via_distance=.5)
    snapshot.pat_duration_s = dict.fromkeys(snapshot.links, 3.)
    action = make_policy("pat_aware", {"new_link_penalty_s": 0.}).select(snapshot)[0]
    assert action.path == via


def test_pat_remaining_time_and_shared_active_edges_change_initial_choice():
    """当前几何最短边需新建5秒，稍长路径只剩0.1秒PAT，故应复用后者。"""
    snapshot, direct, via = two_routes(direct_distance=1., via_distance=1.)
    snapshot.pat_duration_s = dict.fromkeys(snapshot.links, 5.)
    snapshot.links[via[0]].status = LinkStatus.PAT
    snapshot.links[via[0]].remaining_pat = .1
    snapshot.links[via[1]].status = LinkStatus.ACTIVE
    snapshot.flows[1] = Flow(1, 0, 2, 0., 100., 100., 1., target_path=via)
    assert make_policy("shortest").select(snapshot)[0].path == direct
    assert make_policy("pat_aware").select(snapshot)[0].path == via
    # 另一条流已使用该物理路径时，新流能共享，无需重复计算启动PAT。
    snapshot.links[via[0]].status = LinkStatus.ACTIVE
    snapshot.flows[1] = Flow(1, 0, 2, 0., 100., 100., 1., service_path=via, ever_served=True)
    assert make_policy("pat_aware").select(snapshot)[0].path == via


def test_pat_aware_does_not_read_future_geometry_for_current_cost():
    snapshot, direct, via = two_routes(direct_distance=1., via_distance=1.)
    policy = make_policy("pat_aware")
    before = policy.select(snapshot)
    snapshot.future_lifetime = {direct[0]: .01, via[0]: 100., via[1]: 100.}
    assert policy.select(snapshot) == before


def test_geometry_aware_excludes_route_that_expires_before_pat_finishes():
    snapshot, direct, via = two_routes(direct_distance=1., via_distance=1.)
    snapshot.future_lifetime[direct[0]] = 1.
    assert make_policy("pat_aware").select(snapshot)[0].path == direct
    assert make_policy("geometry_aware").select(snapshot)[0].path == via


def test_geometry_aware_waits_when_all_paths_cannot_be_built_in_time():
    snapshot, _, _ = two_routes()
    snapshot.future_lifetime = dict.fromkeys(snapshot.links, .5)
    action = make_policy("geometry_aware").select(snapshot)[0]
    assert action.kind == ActionKind.KEEP  # 等待不是主动拒绝退出。


def test_proactive_switch_respects_remaining_data_and_natural_completion():
    """旧路3秒后失效；大任务提前迁移，小任务能在旧路自然完成则保持。"""
    snapshot, old, via = two_routes(direct_distance=1., via_distance=1.)
    serve(snapshot, old)
    snapshot.future_lifetime[old[0]] = 3.
    assert make_policy("geometry_aware").select(snapshot)[0].path == via
    snapshot.flows[0].remaining_data = 1.
    assert make_policy("geometry_aware").select(snapshot)[0].kind == ActionKind.KEEP


@pytest.mark.parametrize("name", POLICIES)
def test_pending_target_is_preserved_without_pat_restart(name):
    snapshot, old, via = two_routes()
    serve(snapshot, old)
    snapshot.flows[0].target_path = via
    snapshot.links[via[0]].status = LinkStatus.PAT
    snapshot.links[via[0]].remaining_pat = .3
    snapshot.links[via[1]].status = LinkStatus.ACTIVE
    assert make_policy(name).select(snapshot)[0].kind == ActionKind.KEEP


def conflict_environment():
    """两条最短路争同一源终端，第二条流另有可行的稍长绕行路径。"""
    winner = Edge(0, 0, 1, 0)
    conflict = Edge(0, 0, 2, 0)
    alternative = (Edge(0, 1, 3, 0), Edge(2, 1, 3, 1))
    distances = {winner: 1., conflict: 1., alternative[0]: 1., alternative[1]: 1.}
    geometry = ContactPlan((0, 1, 2, 3), tuple(Contact(e, d) for e, d in distances.items()))
    env = RoutingEnv(EnvConfig(delta_t=1, pat_duration=2, light_speed=1), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.add_flow(Flow(1, 0, 2, 0., 100., 100., 1.))
    return env, winner, alternative


def test_centralized_greedy_reserves_terminals_and_does_not_mutate_snapshot():
    env, winner, alternative = conflict_environment()
    snapshot = env.observe()
    original = deepcopy(snapshot)
    independent = make_policy("shortest").select(snapshot)
    assert env.step(independent).events["invalid"] == 1
    coordinated_env, _, _ = conflict_environment()
    actions = make_policy("centralized_greedy").select(snapshot)
    assert snapshot == original
    assert actions[0].path == (winner,)
    assert actions[1].path == alternative
    assert coordinated_env.step(actions).events["invalid"] == 0


@pytest.mark.parametrize('policy_name', ['centralized_greedy', 'hybrid_pool'])
def test_centralized_greedy_shares_one_pat_instead_of_reserving_edge_twice(policy_name):
    edge = Edge(0, 0, 1, 0)
    geometry = ContactPlan((0, 1), (Contact(edge),))
    env = RoutingEnv(EnvConfig(delta_t=1, pat_duration=2), geometry, ScriptedTraffic())
    for fid in (0, 1):
        env.add_flow(Flow(fid, 0, 1, 0., 100., 100., 1.))
    actions = make_policy(policy_name).select(env.observe())
    assert actions[0].path == (edge,) and actions[1].path == (edge,)
    result = env.step(actions)
    assert result.events["pat_starts"] == 1
    assert result.events["invalid"] == 0


@pytest.mark.parametrize("protocol,expected_switch", [("make_before_break", False), ("break_before_make", True)])
@pytest.mark.parametrize('policy_name', ['centralized_greedy', 'hybrid_pool'])
def test_coordinated_access_switch_honors_current_protocol(protocol, expected_switch, policy_name):
    """只有一个地面端口时，MBB不能释放旧接入；BBM可在获批后释放。"""
    old = (Edge(0, 4, 2, 0), Edge(0, 0, 1, 0), Edge(1, 4, 3, 0))
    new = (Edge(1, 4, 2, 0), old[1], Edge(0, 4, 3, 0))
    distances = {e: 50. for e in old}
    distances.update({new[0]: 1., new[2]: 1.})
    geometry = ContactPlan((0, 1, 2, 3), tuple(Contact(e, d) for e, d in distances.items()))
    geometry.ground_nodes = frozenset((2, 3))
    geometry.pat_duration = lambda e, default: 1. if e.j in (2, 3) else default
    env = RoutingEnv(EnvConfig(delta_t=2, pat_duration=1, light_speed=1, switch_protocol=protocol), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 2, 3, 0., 1000., 1000., 1.))
    env.step({0: Action.route(old)})
    action = make_policy(policy_name).select(env.observe())[0]
    if expected_switch:
        assert action.path == new
    else:
        assert action.kind == ActionKind.KEEP
    assert env.step({0: action}).events["invalid"] == 0


@pytest.mark.parametrize("name", POLICIES)
def test_disconnected_policy_waits_without_rejecting(name):
    snapshot, _, _ = two_routes()
    snapshot.available = dict.fromkeys(snapshot.links, False)
    assert make_policy(name).select(snapshot)[0].kind == ActionKind.KEEP


def test_off_link_requires_real_pat_metadata_for_pat_cost():
    snapshot, _, _ = two_routes()
    snapshot.pat_duration_s = {}
    with pytest.raises(ValueError):
        make_policy("pat_aware").select(snapshot)
    assert make_policy("shortest").select(snapshot)[0].kind == ActionKind.ROUTE


@pytest.mark.parametrize("name,parameters", [
    ("not-a-policy", {}),
    ("delay_bounded", {"delay_stretch": .5}),
    ("pat_aware", {"setup_weight": -1}),
    ("pat_aware", {"new_link_penalty_s": -1}),
    ("geometry_aware", {"safety_margin_s": -1}),
    ("pat_aware", {"typo_parameter": 1}),
])
def test_bad_policy_configuration_fails_early(name, parameters):
    with pytest.raises((ValueError, TypeError)):
        make_policy(name, parameters)


def test_geometry_safety_uses_whole_path_bottleneck_not_per_edge_only():
    """慢PAT边寿命长、另一已激活边寿命短，逐边合法仍可能整路来不及就绪。"""
    snapshot, direct, via = two_routes(direct_distance=10., via_distance=1.)
    snapshot.pat_duration_s[direct[0]] = 2.
    snapshot.pat_duration_s[via[0]] = 5.
    snapshot.links[via[1]].status = LinkStatus.ACTIVE
    snapshot.future_lifetime = {direct[0]: 20., via[0]: 100., via[1]: 3.}
    # 每条边自身都满足 L_e > eta_e + 1，但 min(L)=3 小于 max(eta)=5。
    assert make_policy("pat_aware").select(snapshot)[0].path == via
    assert make_policy("geometry_aware").select(snapshot)[0].path == direct


def test_pat_aware_cannot_use_non_endpoint_ground_station_as_relay():
    snapshot, direct, _ = two_routes(direct_distance=10., via_distance=1.)
    snapshot.ground_nodes = frozenset((1,))
    assert make_policy("pat_aware").select(snapshot)[0].path == direct
