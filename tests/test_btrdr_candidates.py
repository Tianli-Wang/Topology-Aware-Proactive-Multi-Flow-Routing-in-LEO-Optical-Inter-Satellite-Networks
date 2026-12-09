"""验证 BTRDR 候选预算、物理绑定和 max–sum 排序。"""

from itertools import combinations

import pytest

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.models import Edge, Flow, LinkState, LinkStatus, Snapshot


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


def test_btrdr_disable_lookahead_ignores_future_lifetime_in_top_eight():
    """E5b 关闭前瞻时，9 条等距等 PAT 并行边交换短寿命与零寿命边不得改变前八候选。"""
    edges = [Edge(0, index, 1, index) for index in range(9)]
    flow = Flow(0, 0, 1, 0, 10, 10, 1)

    def _make_snap(short_idx: int, short_life: float) -> Snapshot:
        lifetimes = {e: 10.0 for e in edges}
        lifetimes[edges[short_idx]] = short_life
        return Snapshot(
            0,
            0,
            {e: LinkState(e) for e in edges},
            {0: flow},
            {},
            dict.fromkeys(edges, True),
            lifetimes,
            10.0,
            0.0,
            distance_m=dict.fromkeys(edges, 300_000.0),
            pat_duration_s=dict.fromkeys(edges, 2.0),
        )

    snap_short0 = _make_snap(0, 1.0)
    snap_short8 = _make_snap(8, 1.0)
    snap_zero0 = _make_snap(0, 0.0)

    # 开启前瞻时，唯一短寿命边被 1/lifetime 项排到第 9 位而被截断出局
    on_0 = btrdr_candidate_snapshot(snap_short0, use_lookahead=True).candidates[0]
    on_8 = btrdr_candidate_snapshot(snap_short8, use_lookahead=True).candidates[0]
    assert on_0 == [(edges[i],) for i in range(1, 9)]
    assert on_8 == [(edges[i],) for i in range(8)]

    # 关闭前瞻时，未来寿命完全不参与排序或过滤，两组 Top-8 逐项完全相同
    off_0 = btrdr_candidate_snapshot(snap_short0, use_lookahead=False).candidates[0]
    off_8 = btrdr_candidate_snapshot(snap_short8, use_lookahead=False).candidates[0]
    off_zero0 = btrdr_candidate_snapshot(snap_zero0, use_lookahead=False).candidates[0]
    assert off_0 == off_8 == off_zero0 == [(edges[i],) for i in range(8)]


def test_btrdr_top_eight_matches_exhaustive_multiport_mixed_scores():
    """在 4 节点双端口穷举图上核验 BTRDR 混合 max–sum 评分与穷举排序严格一致。"""
    edges = [Edge(i, k, j, m) for i, j in combinations(range(4), 2) for k in range(2) for m in range(2)]
    flow = Flow(0, 0, 3, 0.0, 10.0, 10.0, 1.0)
    snapshot = Snapshot(
        0.0,
        0,
        {e: LinkState(e) for e in edges},
        {0: flow},
        {},
        dict.fromkeys(edges, True),
        {e: 3.0 + e.i + e.j + e.k for e in edges},
        20.0,
        0.0,
        distance_m={e: float((e.j - e.i) ** 2 + e.k + e.m + 1) for e in edges},
        pat_duration_s={e: float(1 + e.k + e.m) for e in edges},
        light_speed=1.0,
    )
    snapshot.links[edges[0]].status = LinkStatus.ACTIVE
    snapshot.links[edges[1]].status = LinkStatus.PAT
    snapshot.links[edges[1]].remaining_pat = 0.2

    enumerated = []

    def visit(node: int, path: tuple[Edge, ...], visited: set[int], terminals: set[tuple[int, int]]):
        if node == 3:
            enumerated.append(path)
            return
        for edge in edges:
            if node not in (edge.i, edge.j):
                continue
            other = edge.j if node == edge.i else edge.i
            if other in visited or any(t in terminals for t in edge.endpoints):
                continue
            visit(other, path + (edge,), visited | {other}, terminals | set(edge.endpoints))

    visit(0, (), {0}, set())

    def objective(path: tuple[Edge, ...]) -> float:
        delays = [
            (
                0.0
                if snapshot.links[e].status == LinkStatus.ACTIVE
                else (
                    snapshot.links[e].remaining_pat
                    if snapshot.links[e].status == LinkStatus.PAT
                    else snapshot.pat_duration_s[e]
                )
            )
            + 1.0 / snapshot.future_lifetime[e]
            for e in path
        ]
        return sum(snapshot.distance_m[e] / snapshot.light_speed for e in path) + max(delays)

    expected = sorted(objective(p) for p in enumerated)[:8]
    actual = btrdr_candidate_snapshot(snapshot, max_paths=8).candidates[0]
    assert len(actual) == len(set(actual)) == 8
    assert [objective(p) for p in actual] == pytest.approx(expected)

def test_success_distribution_and_first_failure_release():
    """单扫描模型可解析计算成功均值及实际预约退出时刻，覆盖几何截尾。"""
    from leo_routing.core.candidates import expected_reservation_s, path_readiness_features
    from leo_routing.core.pat import PATDescriptor

    a, b = Edge(0, 0, 1, 0), Edge(1, 1, 2, 0)
    snap = Snapshot(0, 0, {e: LinkState(e) for e in (a, b)}, {}, {},
                    {a: True, b: True}, {a: 30., b: 30.}, 30., 0.,
                    pat_duration_s={a: 10., b: 12.})
    snap.pat_descriptors[a] = PATDescriptor(0.5, 10., 1, 1, 0.)
    stats = path_readiness_features(snap, (a,))
    assert (stats["ready_prob"], stats["expected_ready_s"], stats["p90_ready_s"]) == pytest.approx((.5, 5., 9.))
    # 两跳并行，第二跳确定性 12 s。第一跳失败则 10 s 释放；成功则 12+2 s 释放。
    assert expected_reservation_s(snap, (a, b), 2., 30.) == pytest.approx(12.)
    snap.future_lifetime[a] = 4.
    stats = path_readiness_features(snap, (a,))
    assert (stats["ready_prob"], stats["expected_ready_s"], stats["p90_ready_s"]) == pytest.approx((.2, 2., 3.6))
    assert path_readiness_features(snap, (a, b))["ready_prob"] == 0.
    assert expected_reservation_s(snap, (a, b), 2., 30.) == pytest.approx(4.)
