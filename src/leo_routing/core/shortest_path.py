"""在完整当前几何图上求距离最短的、内部终端可行的简单物理路径。

本模块不依赖 Actor 的有限候选集，否则所谓 Shortest Path 可能只是
前 J 条最少跳候选中的最短者。先用普通反向 Dijkstra 得到可采纳下界，
再以 A* 枚举受终端约束的简单路径，直到弹出第一个目标。跨流占用由
环境统一仲裁，求解器不替其他流拆链，也不预测随机业务。
"""

from heapq import heappop, heappush
from itertools import count
import math

from leo_routing.core.models import Edge, LinkStatus, Path, Snapshot


def shortest_distance_path(snapshot: Snapshot, source: int, destination: int) -> Path | None:
    """返回完整几何图的最小距离路径；光速一致时等价于最小传播时延。

    下界计算暂时忽略路径内部终端冲突，因此不会高估剩余距离。
    A* 标签保留访问过的卫星和实际终端，不能简单按卫星合并标签，
    否则可能错误丢弃可行路径。小星座适用，正式大规模性能需另行评估。
    """
    paths = distance_paths(snapshot, source, destination, limit=1)
    return paths[0] if paths else None


def distance_paths(snapshot: Snapshot, source: int, destination: int,
                   limit: int = 1, max_hops: int | None = None) -> list[Path]:
    """按距离生成少量物理候选，并禁止把其他城市当作中继。

    同距离标签优先减少终端冲突并深入路径，同深度时倾向少启动新边，
    避免 16 种等长终端实现造成指数式平层展开。这些仅是平局规则，
    不会将较长路径说成几何最短路；跨流最终可行性仍由环境裁决。
    """
    if source == destination:
        return [()]
    adjacency: dict[int, list[tuple[int, Edge, float]]] = {}
    for edge in sorted(snapshot.links):
        if any(n in snapshot.ground_nodes and n not in (source, destination) for n in (edge.i, edge.j)):
            continue
        if not snapshot.available.get(edge, False):
            continue
        distance = snapshot.distance_m.get(edge)
        if distance is None or not math.isfinite(distance) or distance <= 0:
            raise ValueError("Shortest Path 需要所有可见链路的正有限距离")
        adjacency.setdefault(edge.i, []).append((edge.j, edge, distance))
        adjacency.setdefault(edge.j, []).append((edge.i, edge, distance))
    # 普通最短距离是带终端约束问题的下界；对无向边从目的端反向搜索。
    lower = {destination: 0.0}
    queue = [(0.0, destination)]
    while queue:
        cost, node = heappop(queue)
        if cost != lower[node]:
            continue
        for neighbor, _, length in adjacency.get(node, ()):
            alternative = cost + length
            if alternative < lower.get(neighbor, math.inf):
                lower[neighbor] = alternative
                heappush(queue, (alternative, neighbor))
    if source not in lower:
        return []
    occupied = {t: e for e, state in snapshot.links.items()
                if state.status != LinkStatus.OFF for t in e.endpoints}
    serial = count()
    labels = [(lower[source], 0, 0., 0, next(serial), 0.0, source, (), frozenset((source,)), frozenset())]
    result = []
    # 简单路径不会再访问旧卫星。后续约束只需知道访问过的节点集合及
    # 当前节点的入端口，旧节点上16种等价终端实现不应指数式重复展开。
    # 保留每状态前limit个标签，仍能返回limit条不同的物理路径。
    ranks = {(source, None, frozenset((source,))): [(0., 0, 0)]}
    while labels:
        _, blocked, _, starts, _, cost, node, path, visited, terminals = heappop(labels)
        incoming = (path[-1].k if node == path[-1].i else path[-1].m) if path else None
        if (cost, blocked, starts) not in ranks.get((node, incoming, visited), ()):
            continue
        if node == destination:
            result.append(path)
            if len(result) == limit:
                return result
            continue
        if max_hops is not None and len(path) >= max_hops:
            continue
        for neighbor, edge, length in adjacency.get(node, ()):
            if neighbor in visited or neighbor not in lower or any(t in terminals for t in edge.endpoints):
                continue
            new_cost = cost + length
            conflicts = sum(t in occupied and occupied[t] != edge for t in edge.endpoints)
            new_starts = starts + int(snapshot.links[edge].status == LinkStatus.OFF)
            new_visited = visited | {neighbor}
            arrival_port = edge.k if neighbor == edge.i else edge.m
            key = neighbor, arrival_port, new_visited
            rank = new_cost, blocked + conflicts, new_starts
            best = ranks.setdefault(key, [])
            if len(best) >= limit and rank >= best[-1]:
                continue
            best.append(rank)
            best.sort()
            del best[limit:]
            heappush(labels, (new_cost + lower[neighbor], blocked + conflicts, -new_cost,
                             new_starts, next(serial), new_cost,
                             neighbor, path + (edge,), new_visited,
                             terminals | set(edge.endpoints)))
    return result
