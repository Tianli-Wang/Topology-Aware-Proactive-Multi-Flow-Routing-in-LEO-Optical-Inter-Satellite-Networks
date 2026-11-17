"""生成显式绑定终端的少量候选简单路径。

第一版按跳数枚举，目的是为执行与学习提供稳定接口；没有声称实现论文
最终的候选筛选算法。终端占用的跨流冲突保留给联合动作执行层裁决。
"""

from collections import deque

from leo_routing.scenario.geometry import Geometry
from leo_routing.core.models import Edge, Path


def candidate_paths(
    source: int,
    destination: int,
    geometry: Geometry,
    time: float,
    max_paths: int = 4,
    max_hops: int = 5,
) -> list[Path]:
    """广度优先返回最多 max_paths 条当前几何合法、内部终端不冲突的路径。

    邻接边按规范编号排序，所以重复实验中的候选动作索引稳定。
    不过滤其他任务已占用的终端：保持这种候选仍有助于表达共享、切换
    与冲突，但策略选择后必须经过环境仲裁，不能直接当作可执行动作。
    """
    if source not in geometry.nodes or destination not in geometry.nodes:
        raise ValueError("候选路径的源宿必须存在于几何节点中")
    if max_paths < 1 or max_hops < 1:
        raise ValueError("候选数与最大跳数必须为正")
    if source == destination:
        return []
    adjacency: dict[int, list[tuple[int, Edge]]] = {node: [] for node in geometry.nodes}
    for edge in sorted(geometry.edges):
        if any(n in getattr(geometry, 'ground_nodes', ()) and n not in (source, destination)
               for n in (edge.i, edge.j)):
            continue
        if geometry.available(edge, time):
            adjacency[edge.i].append((edge.j, edge))
            adjacency[edge.j].append((edge.i, edge))
    # 队列中保留经过卫星与实际终端集合，分别排除卫星环路和内部资源冲突。
    queue = deque([(source, (), frozenset((source,)), frozenset())])
    result: list[Path] = []
    while queue and len(result) < max_paths:
        node, path, visited, used_terminals = queue.popleft()
        if len(path) >= max_hops:
            continue
        for neighbor, edge in adjacency[node]:
            if neighbor in visited or any(endpoint in used_terminals for endpoint in edge.endpoints):
                continue
            new_path = path + (edge,)
            if neighbor == destination:
                result.append(new_path)
                if len(result) >= max_paths:
                    break
            else:
                queue.append((neighbor, new_path, visited | {neighbor}, used_terminals | set(edge.endpoints)))
    return result
