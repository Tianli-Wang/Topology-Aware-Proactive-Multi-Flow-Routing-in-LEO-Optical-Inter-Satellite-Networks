"""用可手算图验证传播最短路，防止与最少跳/截断候选集混淆。"""

from leo_routing.baseline.baselines import ShortestPathPolicy
from leo_routing.core.models import ActionKind, Edge, Flow, LinkState, Snapshot
from leo_routing.core.shortest_path import shortest_distance_path


def example():
    """一跳长边为 10，两跳短边各为 2，另有一条更短但终端冲突的边。"""
    direct = Edge(0, 0, 2, 0)
    first = Edge(0, 1, 1, 0)
    legal = Edge(1, 1, 2, 1)
    conflict = Edge(1, 0, 2, 2)
    distances = {direct: 10., first: 2., legal: 2., conflict: 1.}
    snapshot = Snapshot(0, 0, {e: LinkState(e) for e in distances},
                        {0: Flow(0, 0, 2, 0, 10, 10, 1)},
                        {0: [(direct,)]}, {e: True for e in distances},
                        {e: 10. for e in distances}, 10., 0., distances)
    return snapshot, direct, first, legal


def test_shortest_uses_full_graph_distance_and_respects_internal_terminals():
    snapshot, _, first, legal = example()
    assert shortest_distance_path(snapshot, 0, 2) == (first, legal)
    assert ShortestPathPolicy().select(snapshot)[0].path == (first, legal)


def test_shortest_replans_service_but_preserves_pending_pat():
    snapshot, direct, first, legal = example()
    snapshot.flows[0].service_path = (direct,)
    snapshot.flows[0].ever_served = True
    assert ShortestPathPolicy().select(snapshot)[0].path == (first, legal)
    snapshot.flows[0].target_path = (first, legal)
    assert ShortestPathPolicy().select(snapshot)[0].kind == ActionKind.KEEP


def test_shortest_waits_when_disconnected():
    snapshot, _, _, _ = example()
    snapshot.available = dict.fromkeys(snapshot.links, False)
    assert shortest_distance_path(snapshot, 0, 2) is None
    assert ShortestPathPolicy().select(snapshot)[0].kind == ActionKind.KEEP
