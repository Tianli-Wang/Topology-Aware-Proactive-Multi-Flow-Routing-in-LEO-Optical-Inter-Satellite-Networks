"""端到端地面接入测试：城市身份、接入可见性、PAT 和中继限制。"""

import math

import pytest

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.scenario.constellation import ConstellationConfig, GroundStation
from leo_routing.core.models import Action, Edge, Flow, LinkStatus
from leo_routing.scenario.mega_constellation import WalkerMegaGeometry
from leo_routing.scenario.scenario import make_small_constellation
from leo_routing.scenario.traffic import ScriptedTraffic


def ground_fixture(close=None):
    """两个城市经两颗卫星通信，星间 PAT=2秒、接入 PAT=1秒。"""
    isl = Edge(0, 0, 1, 0)
    uplink, downlink = Edge(0, 4, 2, 0), Edge(1, 4, 3, 0)
    geometry = ContactPlan((0, 1, 2, 3), (
        Contact(isl), Contact(uplink, windows=((0, close or math.inf),)), Contact(downlink)))
    geometry.ground_nodes = frozenset((2, 3))
    geometry.node_names = {0: 'SAT0', 1: 'SAT1', 2: 'CityA', 3: 'CityB'}
    geometry.pat_duration = lambda e, default: 1. if e.j in geometry.ground_nodes else default
    weights = CostWeights(waiting=1, interruption=1, latency=1, rejection=1, switch=1, pat_start=1, invalid=1)
    env = RoutingEnv(EnvConfig(delta_t=4, pat_duration=2, weights=weights), geometry, ScriptedTraffic())
    return env, (uplink, isl, downlink)


def test_end_to_end_completion_waits_for_gsl_and_isl_pat():
    env, path = ground_fixture()
    env.add_flow(Flow(0, 2, 3, 0, 1, 1, 1))
    result = env.step({0: Action.route(path)})
    assert result.events['completions'] == 1
    assert result.events['gsl_starts'] == 2 and result.events['isl_starts'] == 1
    assert result.events['pat_starts'] == 3
    assert result.components['waiting'] == pytest.approx(.5)
    assert env.summary()['mean_completion_seconds'] == pytest.approx(3)
    assert env.summary()['per_pair'][0]['source'] == 'CityA'
    assert all(link.status == LinkStatus.OFF for link in env.links.values())


def test_gsl_loss_interrupts_city_flow_and_releases_unreferenced_resources():
    env, path = ground_fixture(close=2.5)
    env.add_flow(Flow(0, 2, 3, 0, 10, 10, 1))
    result = env.step({0: Action.route(path)})
    assert env.flows[0].source == 2 and env.flows[0].destination == 3
    assert env.flows[0].remaining_data == pytest.approx(9.5)
    assert result.components['interruption'] == pytest.approx(1.5 / 4)
    assert env.flows[0].service_path is None
    env.assert_invariants()


@pytest.mark.parametrize('protocol,approved', [('make_before_break', False), ('break_before_make', True)])
def test_single_ground_terminal_constrains_access_handover(protocol, approved):
    """城市只有一个端口时，先建后拆不能同时连两颗接入卫星。"""
    old = (Edge(0, 4, 2, 0), Edge(0, 0, 1, 0), Edge(1, 4, 3, 0))
    new = (Edge(1, 4, 2, 0), old[1], Edge(0, 4, 3, 0))
    geometry = ContactPlan((0, 1, 2, 3), tuple(Contact(e) for e in set(old + new)))
    geometry.ground_nodes = frozenset((2, 3))
    geometry.pat_duration = lambda e, default: 1. if e.j in geometry.ground_nodes else default
    env = RoutingEnv(EnvConfig(delta_t=4, pat_duration=2, switch_protocol=protocol), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 2, 3, 0, 100, 100, 1))
    env.step({0: Action.route(old)})
    result = env.step({0: Action.route(new)})
    assert result.events['invalid'] == (0 if approved else 1)
    assert env.flows[0].service_path == (new if approved else old)
    assert result.events['gsl_starts'] == (2 if approved else 0)
    env.assert_invariants()


def test_other_city_cannot_be_used_as_transit_node_even_when_shorter():
    env, path = ground_fixture()
    # 经城市4的路线更短，但它不是该任务端点，不能成为免费地面中继。
    extra = (Edge(0, 4, 4, 0), Edge(1, 4, 4, 1))
    edges = tuple(env.links) + extra
    geometry = ContactPlan((0, 1, 2, 3, 4), tuple(Contact(e) for e in edges))
    geometry.ground_nodes = frozenset((2, 3, 4))
    altered = RoutingEnv(env.config, geometry, ScriptedTraffic())
    altered.add_flow(Flow(0, 2, 3, 0, 10, 10, 1))
    snapshot = altered.observe()
    snapshot.distance_m[path[1]] = 1e8
    assert btrdr_candidate_snapshot(snapshot).candidates[0] == [path]
    invalid = (path[0], extra[0], extra[1], path[2])
    assert altered.step({0: Action.route(invalid)}).events['invalid'] == 1


def test_real_geometry_elevation_rotation_and_discrete_event_boundary():
    c = ConstellationConfig(planes=2, satellites_per_plane=4)
    geometry = WalkerMegaGeometry(
        c,
        [GroundStation(8, 'Equator', 0, 0)],
        geometry_step_seconds=1.0,
        precompute_horizon_s=30.0,
        min_elevation_deg=0.0,
        max_gsl_distance_km=4500.0,
    )
    assert geometry.elevation_deg(0, 8, 0) == pytest.approx(90)
    assert geometry.available(Edge(0, 4, 8, 0), 0)
    assert not geometry.available(Edge(2, 4, 8, 2), 0)
    assert not geometry.available(Edge(2, 4, 8, 0), 0)
    assert geometry.next_event(.75) == 1
    assert geometry.next_event(1) == 2
    assert geometry.phases(100)[1] > 0
    for edge in geometry.visible_edges(0):
        assert geometry.available(edge, .9) == geometry.available(edge, 0)
    assert all(e.k == 4 for e in geometry.edges if e.j == 8)
    assert all(e.k < 4 and e.m < 4 for e in geometry.edges if e.j < 8)
    assert {e.k for e in geometry.isl_edges} | {e.m for e in geometry.isl_edges} <= {0, 1, 2, 3}


def test_ten_city_pairs_and_resolved_scenario_are_reproducible():
    _, geometry, traffic, resolved = make_small_constellation(seed=23)
    assert len(geometry.nodes) == 92
    assert len(geometry.ground_nodes) == 20
    assert len(geometry.traffic_pairs) == 10
    assert all(f.source in geometry.ground_nodes and f.destination in geometry.ground_nodes
               for f in traffic.arrivals(0, 30))
    _, other_geometry, other_traffic, other = make_small_constellation(seed=23, parameters=resolved)
    traffic.reset(23)
    assert other == resolved
    assert other_traffic.arrivals(0, 30) == traffic.arrivals(0, 30)
    assert geometry.node_names == other_geometry.node_names


def test_default_scene_can_deliver_city_flow_and_snapshot_is_compact():
    config, geometry, _, _ = make_small_constellation(seed=7)
    env = RoutingEnv(config, geometry, ScriptedTraffic())
    source, destination = 72, 73
    env.add_flow(Flow(0, source, destination, 0, 1e6, 1e6, 1e6))
    snapshot = env.observe()
    assert len(snapshot.links) < len(env.links)
    order, actions = BTRDRRandPolicy().decide(env, snapshot)
    path = actions[0].path
    assert path and path[0].j == source and path[-1].j == destination
    assert all(n not in snapshot.ground_nodes for e in path[1:-1] for n in (e.i, e.j))
    result = env.step(actions, order=order)
    assert result.events['completions'] == 1
    assert env.summary()['delivered_bits'] == 1e6
    assert result.snapshot.ground_nodes == geometry.ground_nodes
