"""用可手算小图验证候选语义与真实执行，避免仅验证生成器自身实现。"""

from copy import deepcopy
from dataclasses import replace

import pytest

from leo_routing.baseline.baselines import make_policy
from leo_routing.baseline.candidate_pool import Candidate, HybridCandidatePool, node_sequence, stable_route
from leo_routing.core.models import ActionKind, Edge, LinkStatus
from test_baselines import conflict_environment, serve, snapshot_for, two_routes


def test_three_families_merge_tags_without_losing_distinct_routes():
    """几何快路需PAT，稍长已激活路线可复用，最长寿命路线与两者不同。"""
    snapshot, direct, via = two_routes(direct_distance=2., via_distance=1.2)
    long = (Edge(0, 2, 3, 0), Edge(2, 2, 3, 1))
    # 重新构造完整图，确保新增边也拥有PAT、寿命、状态元数据。
    snapshot = snapshot_for({**snapshot.distance_m, long[0]: 1.4, long[1]: 1.4})
    snapshot.future_lifetime = {direct[0]: 4., via[0]: 10., via[1]: 10., long[0]: 100., long[1]: 100.}
    for e in via:
        snapshot.links[e].status = LinkStatus.ACTIVE
    before = deepcopy(snapshot)
    entries = HybridCandidatePool().generate(snapshot, snapshot.flows[0])
    tagged = {tag: x.path for x in entries for tag in x.tags}
    assert tagged['delay'] == direct
    assert tagged['pat'] == via
    assert tagged['lifetime'] == long
    assert len(entries) <= 7  # 第八个名额留给依赖联合占用的按需补路。
    assert len({x.path for x in entries}) == len(entries)
    assert snapshot == before


def test_stable_route_uses_effective_lifetime_and_inclusive_horizon():
    """原始寿命100但需PAT20的路线，输给寿命90且已经激活的路线。"""
    snapshot, direct, via = two_routes(direct_distance=2., via_distance=1.2)
    snapshot.pat_duration_s[direct[0]] = 20.
    snapshot.future_lifetime = {direct[0]: 100., via[0]: 90., via[1]: 90.}
    for e in via:
        snapshot.links[e].status = LinkStatus.ACTIVE
    assert stable_route(snapshot, snapshot.flows[0]) == via
    snapshot.future_lifetime = dict.fromkeys(snapshot.links, snapshot.horizon)
    assert stable_route(snapshot, snapshot.flows[0]) is not None


def test_stable_route_respects_delay_bound_and_whole_path_safety():
    """绕行上限与整路就绪时间分别约束，不能逐边安全却整路不安全。"""
    snapshot, direct, via = two_routes(direct_distance=2., via_distance=2.)
    snapshot.future_lifetime[direct[0]] = 5.
    assert stable_route(snapshot, snapshot.flows[0], stretch=1.5) == direct
    assert stable_route(snapshot, snapshot.flows[0], stretch=2.) == via
    snapshot.pat_duration_s[via[0]] = 10.
    snapshot.links[via[1]].status = LinkStatus.ACTIVE
    snapshot.future_lifetime[via[1]] = 3.
    assert stable_route(snapshot, snapshot.flows[0], stretch=2.) == direct
    snapshot.future_lifetime = dict.fromkeys(snapshot.links, 1.)
    assert stable_route(snapshot, snapshot.flows[0]) is None


def test_parallel_ports_do_not_consume_pool_as_identical_routes():
    """十六种直达端口组合不能挤掉不同节点路线，也不能占满全部预算。"""
    distances = {Edge(0, k, 2, m): 1. for k in range(4) for m in range(4)}
    via = (Edge(0, 0, 1, 0), Edge(1, 1, 2, 0))
    distances.update(dict.fromkeys(via, .7))
    snapshot = snapshot_for(distances)
    entries = HybridCandidatePool().generate(snapshot, snapshot.flows[0])
    assert any(node_sequence(x.path, 0) == (0, 1, 2) for x in entries)
    assert sum(node_sequence(x.path, 0) == (0, 2) for x in entries) <= 2
    assert len(entries) <= 7


def test_pending_target_keeps_pat_and_preserves_service_anchor():
    snapshot, old, via = two_routes()
    serve(snapshot, old)
    snapshot.flows[0].target_path = via
    snapshot.links[via[0]].status = LinkStatus.PAT
    snapshot.links[via[0]].remaining_pat = .3
    snapshot.links[via[1]].status = LinkStatus.ACTIVE
    before = deepcopy(snapshot)
    policy = make_policy('hybrid_pool')
    assert policy.select(snapshot)[0].kind == ActionKind.KEEP
    assert snapshot == before
    tags = {tag for x in policy.last_diagnostics[0]['candidates'] for tag in x['tags']}
    assert {'service', 'target'} <= tags


@pytest.mark.parametrize('protocol', ['make_before_break', 'break_before_make'])
def test_joint_resource_fallback_is_real_graph_search(monkeypatch, protocol):
    """故意模拟预算截断漏掉绕行；第二条流应在真实预留后补出可执行路径。"""
    env, winner, alternative = conflict_environment()
    env.config = replace(env.config, switch_protocol=protocol)
    snapshot = env.observe()
    snapshot.switch_protocol = protocol
    conflict = Edge(0, 0, 2, 0)
    monkeypatch.setattr(HybridCandidatePool, 'generate',
                        lambda self, s, f: [Candidate((winner if f.id == 0 else conflict,), {'delay'})])
    policy = make_policy('hybrid_pool')
    before = deepcopy(snapshot)
    actions = policy.select(snapshot)
    assert actions[0].path == (winner,)
    assert actions[1].path == alternative
    assert policy.last_diagnostics[1]['fallback_used']
    assert snapshot == before
    assert env.step(actions).events['invalid'] == 0


@pytest.mark.parametrize('parameters', [{'max_candidates': 5}, {'max_per_route': 0},
                                       {'delay_stretch': .5}, {'safety_margin_s': -1}])
def test_invalid_pool_configuration_fails_early(parameters):
    with pytest.raises(ValueError):
        make_policy('hybrid_pool', parameters)
