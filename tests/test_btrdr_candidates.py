"""验证 BTRDR 候选预算、物理绑定和 max–sum 排序。"""

from leo_routing.baseline.btrdr_candidates import btrdr_candidate_snapshot
from leo_routing.core.models import Edge, Flow, LinkState, Snapshot


def test_btrdr_top_eight_follow_mixed_score_and_skip_current_target():
    """同一源宿的多种端口绑定按分数排序，在建目标由 KEEP 表达。"""
    edges = [Edge(0, index, 1, index) for index in range(10)]
    flow = Flow(0, 0, 1, 0, 10, 10, 1, target_path=(edges[0],))
    snapshot = Snapshot(0, 0, {e: LinkState(e) for e in edges}, {0: flow}, {},
                        dict.fromkeys(edges, True), dict.fromkeys(edges, 10.0), 10.0, 0.0,
                        distance_m=dict.fromkeys(edges, 300_000.0),
                        pat_duration_s={e: float(i) for i, e in enumerate(edges)})
    probabilities = dict.fromkeys(edges, 1.0)
    probabilities[edges[1]] = 0.000001
    ranked = btrdr_candidate_snapshot(snapshot, capture_probabilities=probabilities)
    assert ranked.candidates[0] == [(e,) for e in edges[2:]]
    assert snapshot.candidates == {}


def test_parallel_pat_stability_is_inside_bottleneck_maximum():
    """两个瓶颈分量分别位于不同跳时，应先逐边合并，再取最大值。"""
    head, tail = Edge(0, 0, 2, 0), Edge(1, 0, 2, 1)
    direct = Edge(0, 1, 1, 1)
    edges = [head, tail, direct]
    flow = Flow(0, 0, 1, 0, 10, 10, 1)
    snapshot = Snapshot(0, 0, {e: LinkState(e) for e in edges}, {0: flow}, {},
                        dict.fromkeys(edges, True), {head: 10, tail: 0.5, direct: 10}, 10, 0,
                        distance_m=dict.fromkeys(edges, 300_000.0),
                        pat_duration_s={head: 4.0, tail: 1.0, direct: 4.5})
    assert btrdr_candidate_snapshot(snapshot).candidates[0] == [(head, tail), (direct,)]
