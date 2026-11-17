"""固定混合候选池上的集中联合选择，保持现有物理执行协议。"""

from copy import deepcopy
from dataclasses import dataclass

from leo_routing.baseline.baselines import CentralizedGreedyPolicy
from leo_routing.baseline.candidate_pool import Candidate, HybridCandidatePool, node_sequence
from leo_routing.baseline.baseline_search import path_metrics, weighted_route
from leo_routing.core.models import Action, LinkStatus


@dataclass
class HybridPoolPolicy(CentralizedGreedyPolicy):
    """先三类候选，后按虚拟账本过滤；池内全部冲突时才从完整图补路。

    评分固定使用现有PAT代理，便于先隔离候选构造收益；不冒充短窗MPC
    或平均成本最优控制。未来可在同一池上单独比较更强选择器。
    """

    max_candidates: int = 8
    max_per_route: int = 2
    delay_stretch: float = 1.5
    safety_margin_s: float = 1.

    def __post_init__(self):
        super().__post_init__()
        self._pool()  # 在构造时校验候选参数。

    def _pool(self):
        return HybridCandidatePool(self.max_candidates, self.max_per_route, self.delay_stretch,
                                   self.safety_margin_s, self.setup_weight, self.new_link_penalty_s)

    def select(self, snapshot):
        pools = {fid: self._pool().generate(snapshot, f) for fid, f in sorted(snapshot.flows.items())}
        virtual, actions = deepcopy(snapshot), {}
        diagnostics = []
        for fid, flow in sorted(virtual.flows.items()):
            entries = pools[fid]
            fallback_used = False
            allowed = self._allowed(virtual, fid)
            search = deepcopy(virtual) if virtual.switch_protocol == 'break_before_make' else virtual
            if search is not virtual:
                required = self._required(virtual, fid, False)
                for e, state in search.links.items():
                    if e not in required:
                        state.status, state.remaining_pat = LinkStatus.OFF, 0.
            feasible = [item for item in entries if all(e in allowed for e in item.path)]
            if flow.target_path:
                action = Action.keep()  # 延续PAT，不因候选刷新被迫重启。
            else:
                if not feasible:
                    path = weighted_route(search, flow.source, flow.destination, self.setup_weight,
                                          self.new_link_penalty_s, allowed_edges=allowed)
                    if path:
                        item = Candidate(path, {'resource_fallback'})
                        entries.append(item)
                        feasible.append(item)
                        fallback_used = True
                best = min(feasible, key=lambda item: (self._score(search, item.path), item.path), default=None)
                if best and best.path != flow.service_path and (not flow.service_path or
                        self._score(search, best.path) + self.switch_margin_s < self._score(virtual, flow.service_path)):
                    action = Action.route(best.path)
                    self._reserve(virtual, fid, best.path)
                else:
                    action = Action.keep()
            actions[fid] = action
            # 指标统一基于决策前原始快照，便于比较生成器；选择阶段的共享收益
            # 则按virtual/search计算，两者不同，日志中显式声明指标时点。
            diagnostics.append({'flow_id': fid, 'snapshot_time_s': snapshot.time,
                                'metrics_state': 'original_snapshot',
                                'candidate_count': len(entries), 'feasible_count': len(feasible),
                                'node_route_count': len({node_sequence(x.path, flow.source) for x in entries}),
                                'fallback_used': fallback_used, 'selected': action.kind.value,
                                'selected_path': [[e.i,e.k,e.j,e.m] for e in (action.path or ())],
                                'candidates': [{'tags': sorted(x.tags), 'path': [[e.i,e.k,e.j,e.m] for e in x.path],
                                                **path_metrics(snapshot, x.path)} for x in entries]})
        self.last_diagnostics = diagnostics
        return actions
