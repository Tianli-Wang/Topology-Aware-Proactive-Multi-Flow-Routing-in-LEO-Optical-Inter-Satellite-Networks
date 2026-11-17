"""三类动态候选与有预算的物理实现去重，不读取未来实际业务。

候选仅保证几何和路径内部终端可行；多流占用由选择器的虚拟账本检查。
寿命为预测窗截断值，不能把等于horizon的边误判为此时必然断链。
"""

from copy import copy
from dataclasses import dataclass, field
import math

from leo_routing.baseline.baseline_search import path_metrics, setup_seconds, weighted_route
from leo_routing.core.shortest_path import shortest_distance_path


def node_sequence(path, source):
    """从无向终端边恢复有方向的节点序列，用于第一层路线去重。"""
    nodes = [source]
    for edge in path:
        nodes.append(edge.j if nodes[-1] == edge.i else edge.i)
    return tuple(nodes)


@dataclass
class Candidate:
    """相同物理路径合并来源标签，不重复占据动作预算。"""

    path: tuple
    tags: set[str] = field(default_factory=set)


def stable_route(snapshot, flow, stretch=1.5, safety=1.):
    """在传播绕行上限内最大化截断有效寿命 min(L)-max(PAT)。

    枚举实际PAT瓶颈水平，对寿命阈值二分搜索。每个子图求传播最短路，
    因而可检验绕行约束；几何截断以后的寿命不作任何推断。
    """
    shortest = shortest_distance_path(snapshot, flow.source, flow.destination)
    if not shortest:
        return None
    cap = sum(snapshot.distance_m[e] for e in shortest) * stretch
    edges = [e for e in snapshot.links if snapshot.available.get(e, False)]
    levels = sorted({snapshot.future_lifetime.get(e, 0.) for e in edges})
    builds = sorted({setup_seconds(snapshot, e) for e in edges})
    best, best_key = None, None
    for build in builds:
        low, high, found = 0, len(levels) - 1, None
        while low <= high:
            mid = (low + high) // 2
            threshold = levels[mid]
            if threshold <= build + safety:
                low = mid + 1
                continue
            view = copy(snapshot)
            view.available = {e: snapshot.available.get(e, False)
                              and setup_seconds(snapshot, e) <= build
                              and snapshot.future_lifetime.get(e, 0.) >= threshold for e in edges}
            path = shortest_distance_path(view, flow.source, flow.destination)
            if path and sum(snapshot.distance_m[e] for e in path) <= cap + 1e-6:
                found = path
                low = mid + 1
            else:
                high = mid - 1
        if found:
            metrics = path_metrics(snapshot, found)
            key = (-(metrics['lifetime_s'] - metrics['setup_s']), metrics['latency_s'], metrics['new_links'])
            if best_key is None or key < best_key:
                best, best_key = found, key
    return best


@dataclass
class HybridCandidatePool:
    """最多8条物理路径，其中最后一个名额为选择时的资源可行补路保留。"""

    max_candidates: int = 8
    max_per_route: int = 2
    delay_stretch: float = 1.5
    safety_margin_s: float = 1.
    setup_weight: float = 1.
    new_link_penalty_s: float = .01

    def __post_init__(self):
        if isinstance(self.max_candidates, bool) or not isinstance(self.max_candidates, int) or self.max_candidates < 6:
            raise ValueError('max_candidates 必须为至少6的整数，容纳三类、延续状态和补路')
        if isinstance(self.max_per_route, bool) or not isinstance(self.max_per_route, int) or self.max_per_route < 1:
            raise ValueError('max_per_route 必须为正整数')
        for name in ('delay_stretch', 'safety_margin_s', 'setup_weight', 'new_link_penalty_s'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < (1 if name == 'delay_stretch' else 0):
                raise ValueError(f'{name} 参数范围不合法')

    def generate(self, snapshot, flow):
        """三类生成器提供种子；两级去重后补路线与端口实现，不强凑数量。

        相同节点路线的物理实现服从max_per_route；既有服务/目标作为延续
        状态例外保留。三类结果可能相同，也可能被端口预算合并或截断。
        """
        entries = []
        shortest = shortest_distance_path(snapshot, flow.source, flow.destination)
        pat = weighted_route(snapshot, flow.source, flow.destination, self.setup_weight, self.new_link_penalty_s)
        stable = stable_route(snapshot, flow, self.delay_stretch, self.safety_margin_s)

        def add(path, tag, mandatory=False):
            if not path or not all(snapshot.available.get(e, False) for e in path):
                return
            for item in entries:
                if item.path == path:
                    item.tags.add(tag)
                    return
            if len(entries) >= self.max_candidates - 1:
                return
            sequence = node_sequence(path, flow.source)
            count = sum(node_sequence(item.path, flow.source) == sequence for item in entries)
            if mandatory or count < self.max_per_route:
                entries.append(Candidate(path, {tag}))

        add(flow.service_path, 'service', True)
        add(flow.target_path, 'target', True)
        for path, tag in ((shortest, 'delay'), (pat, 'pat'), (stable, 'lifetime')):
            add(path, tag)
        # 禁用整对节点连接而非仅禁一个端口，避免补出来的仍是相同路线别名。
        for seed in list(entries):
            for edge in seed.path:
                if len(entries) >= self.max_candidates - 1:
                    break
                view = copy(snapshot)
                view.available = {e: v and (e.i, e.j) != (edge.i, edge.j) for e, v in snapshot.available.items()}
                alternative = shortest_distance_path(view, flow.source, flow.destination)
                if alternative and not any(node_sequence(x.path, flow.source) == node_sequence(alternative, flow.source) for x in entries):
                    add(alternative, 'route_diversity')
        # 端口实现仅在固定节点序列内搜索，保留已建立共享边/空闲端口的选择。
        for seed in list(entries):
            if len(entries) >= self.max_candidates - 1:
                break
            pairs = {(e.i, e.j) for e in seed.path}
            for edge in seed.path:
                view = copy(snapshot)
                view.available = {e: v and (e.i, e.j) in pairs and e != edge for e, v in snapshot.available.items()}
                add(shortest_distance_path(view, flow.source, flow.destination), 'terminal_diversity')
        return entries
