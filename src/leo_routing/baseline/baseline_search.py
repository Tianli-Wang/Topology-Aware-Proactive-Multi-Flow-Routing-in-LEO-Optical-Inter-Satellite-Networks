"""非学习基线的完整图混合 max–sum 求路与物理路径指标。

并行建链时间取最慢一跳，不能把每跳 PAT 简单相加。本模块用当前
链路状态与确定性几何预测，不读取业务生成器，也不修改环境或快照。
所有路径都绑定明确终端，其他城市只允许作为当前任务的源或宿。
"""

from heapq import heappop, heappush
from itertools import count
import math

from leo_routing.core.models import Edge, LinkStatus, Path, Snapshot


def setup_seconds(snapshot: Snapshot, edge: Edge) -> float:
    """读取真实剩余/初始 PAT；OFF 边缺参数必须报错，不猜测固定2秒。"""
    state = snapshot.links[edge]
    if state.status == LinkStatus.ACTIVE:
        return 0.0
    value = state.remaining_pat if state.status == LinkStatus.PAT else snapshot.pat_duration_s.get(edge)
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError('PAT感知策略需要每条OFF边的非负有限 pat_duration_s')
    return value


def path_metrics(snapshot: Snapshot, path: Path) -> dict[str, float]:
    """得到传播秒数、并行建立瓶颈、物理新启动数及截断的几何剩余寿命。"""
    return {
        'latency_s': sum(snapshot.distance_m[e] for e in path) / snapshot.light_speed,
        'setup_s': max((setup_seconds(snapshot, e) for e in path), default=0.0),
        'new_links': sum(snapshot.links[e].status == LinkStatus.OFF for e in path),
        'lifetime_s': min((snapshot.future_lifetime.get(e, 0.0) for e in path), default=0.0),
        # 这是秒量纲的启发式稳定性项系数所乘的无量纲和，不是论文成本。
        'instability': sum(snapshot.delta_t / max(snapshot.future_lifetime.get(e, 0.0), snapshot.delta_t)
                           for e in path),
    }


def route_score(snapshot: Snapshot, path: Path, setup_weight: float = 1.,
                new_link_penalty_s: float = .01, stability_weight_s: float = 0.) -> float:
    """秒量纲的路径代理分数，与全网式(16)的实际成本严格区分。"""
    # 无稳定性项时完全不读取预测寿命，使“只看当前状态”的对照边界可验证。
    score = (sum(snapshot.distance_m[e] for e in path) / snapshot.light_speed
             + setup_weight * max((setup_seconds(snapshot, e) for e in path), default=0.)
             + new_link_penalty_s * sum(snapshot.links[e].status == LinkStatus.OFF for e in path))
    if stability_weight_s:
        score += stability_weight_s * sum(snapshot.delta_t / max(snapshot.future_lifetime.get(e, 0.), snapshot.delta_t) for e in path)
    return score


def weighted_route(snapshot: Snapshot, source: int, destination: int,
                   setup_weight: float = 1., new_link_penalty_s: float = .01,
                   stability_weight_s: float = 0., safety_margin_s: float | None = None,
                   allowed_edges: set[Edge] | None = None,
                   minimum_lifetime_s: float | None = None) -> Path | None:
    """保留原基线的单路径求解接口与代价。"""
    paths = _ranked_routes(snapshot, source, destination, setup_weight, new_link_penalty_s,
                           stability_weight_s, safety_margin_s, allowed_edges, minimum_lifetime_s)
    return paths[0] if paths else None


def _build_btrdr_adjacency(
    snapshot: Snapshot,
    edge_costs: dict[Edge, tuple[float, float]],
) -> dict[int, list[tuple[int, Edge, float, float, float]]]:
    """为整张快照一次性构建无向邻接表，避免对多条流重复扫描全网边表。"""
    adjacency: dict[int, list[tuple[int, Edge, float, float, float]]] = {}
    for edge, (additive, setup) in edge_costs.items():
        if not snapshot.available.get(edge, False):
            continue
        distance = snapshot.distance_m.get(edge)
        if distance is None or not math.isfinite(distance) or distance <= 0:
            raise ValueError('可见链路必须提供正有限距离')
        lifetime = snapshot.future_lifetime.get(edge, 0.0)
        adjacency.setdefault(edge.i, []).append((edge.j, edge, additive, setup, lifetime))
        adjacency.setdefault(edge.j, []).append((edge.i, edge, additive, setup, lifetime))
    return adjacency


def _ranked_routes(snapshot: Snapshot, source: int, destination: int,
                   setup_weight: float = 1., new_link_penalty_s: float = .01,
                   stability_weight_s: float = 0., safety_margin_s: float | None = None,
                   allowed_edges: set[Edge] | None = None,
                   minimum_lifetime_s: float | None = None, *, limit: int = 1,
                   edge_costs: dict[Edge, tuple[float, float]] | None = None,
                   max_hops: int | None = None,
                   precomputed_adjacency: dict[int, list[tuple[int, Edge, float, float, float]]] | None = None,
                   fast_dominance: bool = False,
                   max_expansions: int | None = None) -> list[Path]:
    """在完整可见图按并行瓶颈与逐跳加和的混合代价返回前 limit 条物理路径。

    普通反向 Dijkstra 的 additive 距离是可采纳下界。A* 标签还保留
    PAT最大值、路径最小寿命、已访问节点和终端，因此可正确处理 max
    瓶颈与终端约束。当千星图启用 fast_dominance 时，支配表按
    (neighbor, arrival_port) 规约并施加 max_hops/max_expansions 上限。
    """
    for name, value in (('setup_weight', setup_weight), ('new_link_penalty_s', new_link_penalty_s),
                        ('stability_weight_s', stability_weight_s)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} 必须为非负有限数')
    for value in (safety_margin_s, minimum_lifetime_s):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError('寿命门限必须为非负有限数')
    if snapshot.light_speed <= 0 or snapshot.delta_t <= 0:
        raise ValueError('光速和决策间隔必须为正')
    if source == destination:
        return [()]

    if precomputed_adjacency is not None:
        adjacency = precomputed_adjacency
    else:
        adjacency = {}
        needs_geometry = stability_weight_s > 0 or safety_margin_s is not None or minimum_lifetime_s is not None
        for edge, state in sorted(snapshot.links.items()):
            if not snapshot.available.get(edge, False) or (allowed_edges is not None and edge not in allowed_edges):
                continue
            if any(n in snapshot.ground_nodes and n not in (source, destination) for n in (edge.i, edge.j)):
                continue
            distance = snapshot.distance_m.get(edge)
            if distance is None or not math.isfinite(distance) or distance <= 0:
                raise ValueError('可见链路必须提供正有限距离')
            if edge_costs is not None and edge not in edge_costs:
                continue
            setup = setup_seconds(snapshot, edge) if edge_costs is None else edge_costs[edge][1]
            lifetime = snapshot.future_lifetime.get(edge, 0.) if needs_geometry else math.inf
            if needs_geometry and (not math.isfinite(lifetime) or lifetime < 0):
                raise ValueError('几何寿命必须为非负有限数')
            if minimum_lifetime_s is not None and lifetime <= minimum_lifetime_s:
                continue
            if safety_margin_s is not None and lifetime <= setup + safety_margin_s:
                continue
            additive = (distance / snapshot.light_speed
                        + new_link_penalty_s * int(state.status == LinkStatus.OFF)
                        + stability_weight_s * snapshot.delta_t / max(lifetime, snapshot.delta_t))
            if edge_costs is not None:
                additive = edge_costs[edge][0]
            adjacency.setdefault(edge.i, []).append((edge.j, edge, additive, setup, lifetime))
            adjacency.setdefault(edge.j, []).append((edge.i, edge, additive, setup, lifetime))

    ground_nodes = snapshot.ground_nodes
    lower = {destination: 0.}
    heap = [(0., destination)]
    while heap:
        value, node = heappop(heap)
        if value != lower[node]:
            continue
        # 地面站不允许作为中继点向外继续反向传播
        if node in ground_nodes and node != destination:
            continue
        for neighbor, _, additive, _, _ in adjacency.get(node, ()):
            if neighbor in ground_nodes and neighbor != source:
                continue
            trial = value + additive
            if trial < lower.get(neighbor, math.inf):
                lower[neighbor] = trial
                heappush(heap, (trial, neighbor))
    if source not in lower:
        return []
    occupied = {t: e for e, state in snapshot.links.items() if state.status != LinkStatus.OFF for t in e.endpoints}
    serial = count()
    # tuple中的blocked仅用于目标相等时的确定性平局，不能替代联合资源验证。
    queue = [(lower[source], 0, 0., next(serial), 0., 0., math.inf,
              source, (), frozenset((source,)), frozenset())]
    init_key = (source, None) if fast_dominance else (source, None, frozenset((source,)), 0., math.inf)
    label_cap = max(limit, 8) if fast_dominance else limit
    ranks = {init_key: [(0., 0, 0)]}
    result = []
    expansions = 0
    while queue:
        _, blocked, _, ticket, additive, bottleneck, lifetime, node, path, visited, terminals = heappop(queue)
        incoming = (path[-1].k if node == path[-1].i else path[-1].m) if path else None
        cur_key = (node, incoming) if fast_dominance else (node, incoming, visited, bottleneck, lifetime)
        rank_metric = (additive + setup_weight * bottleneck) if fast_dominance else additive
        if (rank_metric, blocked, ticket) not in ranks[cur_key]:
            continue
        if node == destination:
            result.append(path)
            if len(result) == limit:
                break
            continue
        if max_hops is not None and len(path) >= max_hops:
            continue
        expansions += 1
        if max_expansions is not None and expansions > max_expansions:
            break
        for neighbor, edge, weight, eta, life in adjacency.get(node, ()):
            if neighbor in ground_nodes and neighbor != destination:
                continue
            if neighbor in visited or neighbor not in lower or any(t in terminals for t in edge.endpoints):
                continue
            new_b = max(bottleneck, eta)
            new_l = min(lifetime, life)
            if safety_margin_s is not None and new_l <= new_b + safety_margin_s:
                continue
            new_add = additive + weight
            conflicts = blocked + sum(t in occupied and occupied[t] != edge for t in edge.endpoints)
            new_visited = visited | {neighbor}
            arrival_port = edge.k if neighbor == edge.i else edge.m
            key = (neighbor, arrival_port) if fast_dominance else (neighbor, arrival_port, new_visited, new_b, new_l)
            best = ranks.setdefault(key, [])
            cand_metric = (new_add + setup_weight * new_b) if fast_dominance else new_add
            if len(best) == label_cap and (cand_metric, conflicts) >= best[-1][:2]:
                continue
            ticket = next(serial)
            best.append((cand_metric, conflicts, ticket))
            best.sort()
            del best[label_cap:]
            heappush(queue, (new_add + lower[neighbor] + setup_weight * new_b,
                             conflicts, -new_add, ticket, new_add, new_b, new_l,
                             neighbor, path + (edge,), new_visited, terminals | set(edge.endpoints)))
    return result
