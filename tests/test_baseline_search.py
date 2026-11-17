"""小图穷举校验完整图求路，防止消除等价终端标签时改变最优值。"""

from itertools import combinations

import pytest

from leo_routing.baseline.baseline_search import weighted_route
from leo_routing.core.models import Edge, LinkState, LinkStatus, Snapshot
from leo_routing.core.shortest_path import distance_paths


def small_graph():
    """四个卫星、每端两个端口，包含平行终端实现与异质PAT/寿命。"""
    edges = [Edge(i, k, j, m) for i, j in combinations(range(4), 2) for k in range(2) for m in range(2)]
    snapshot = Snapshot(0., 0, {e: LinkState(e) for e in edges}, {}, {},
                        dict.fromkeys(edges, True),
                        {e: 3. + e.i + e.j + e.k for e in edges}, 20., 0.,
                        distance_m={e: float((e.j - e.i) ** 2 + e.k + e.m) for e in edges},
                        pat_duration_s={e: float(1 + e.k + e.m) for e in edges}, light_speed=1.)
    snapshot.links[edges[0]].status = LinkStatus.ACTIVE
    snapshot.links[edges[1]].status = LinkStatus.PAT
    snapshot.links[edges[1]].remaining_pat = .2
    return snapshot


def enumerate_routes(snapshot):
    """仅用于四节点验证：直接枚举所有无环、内部终端不冲突的完整路径。"""
    result = []

    def visit(node, path, visited, terminals):
        if node == 3:
            result.append(path)
            return
        for edge in snapshot.links:
            if node not in (edge.i, edge.j):
                continue
            other = edge.j if node == edge.i else edge.i
            if other in visited or any(t in terminals for t in edge.endpoints):
                continue
            visit(other, path + (edge,), visited | {other}, terminals | set(edge.endpoints))

    visit(0, (), {0}, set())
    return result


def test_k_distance_paths_match_exhaustive_physical_route_costs():
    snapshot = small_graph()
    expected = sorted(sum(snapshot.distance_m[e] for e in p) for p in enumerate_routes(snapshot))[:12]
    actual = distance_paths(snapshot, 0, 3, limit=12)
    assert len(actual) == len(set(actual)) == 12
    assert [sum(snapshot.distance_m[e] for e in p) for p in actual] == pytest.approx(expected)


@pytest.mark.parametrize('stability,safety', [(0., None), (.3, .5)])
def test_mixed_max_sum_optimum_matches_exhaustive_routes(stability, safety):
    snapshot = small_graph()

    def objective(path):
        delays = [(0. if snapshot.links[e].status == LinkStatus.ACTIVE else
                   snapshot.links[e].remaining_pat if snapshot.links[e].status == LinkStatus.PAT else
                   snapshot.pat_duration_s[e]) for e in path]
        if safety is not None and min(snapshot.future_lifetime[e] for e in path) <= max(delays) + safety:
            return float('inf')
        return (sum(snapshot.distance_m[e] for e in path) + max(delays)
                + .01 * sum(snapshot.links[e].status == LinkStatus.OFF for e in path)
                + stability * sum(1. / max(snapshot.future_lifetime[e], 1.) for e in path))

    optimum = min(objective(p) for p in enumerate_routes(snapshot))
    actual = weighted_route(snapshot, 0, 3, stability_weight_s=stability, safety_margin_s=safety)
    assert objective(actual) == pytest.approx(optimum)
