"""持续运行的多流路由环境：决策离散，物理事件在区间内连续发生。

实现论文式 (3)—(17) 的最小闭环。执行器按任务编号升序进行确定性仲裁，
每个请求采用原子事务：请求被拒绝时不释放旧路径，也不启动任何新链路。
先拆后建意味着“通过可行性检查后提交拆旧建新”，不是失败也拆除旧连接。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math

from leo_routing.core.config import EnvConfig
from leo_routing.core.models import Action, ActionKind, Edge, Flow, LinkState, LinkStatus, Path, Snapshot

EPS = 1e-9


@dataclass
class StepResult:
    """一次决策区间的结果；截取 rollout 不产生任何终止标记。"""

    snapshot: Snapshot
    reward: float
    cost: float
    components: dict[str, float]
    events: dict[str, int]
    terminated: bool = False
    truncated: bool = False


class RoutingEnv:
    """终端对链路、剩余数据和目标/服务路径的统一执行环境。

    geometry 提供可预知几何事件，traffic 只提供外生到达。两者均可替换。
    单位统一为秒、米、bit、bit/s；终端和卫星编号在代码内从零开始。
    """

    def __init__(self, config: EnvConfig, geometry, traffic):
        self.config = config
        self.geometry = geometry
        self.traffic = traffic
        self.reset()

    def reset(self, seed: int | None = None) -> Snapshot:
        """仅用于开始独立实验；训练的 rollout 边界绝不能调用本方法。"""
        self.time = 0.0
        self.step_index = 0
        self.links = {edge: LinkState(edge=edge) for edge in self.geometry.edges}
        # 只在真实占用边上推进物理状态；数万条候选 OFF 边不需要逐事件扫描。
        self._occupied: set[Edge] = set()
        self.flows: dict[int, Flow] = {}
        self._seen_ids: set[int] = set()
        self.traffic.reset(seed)
        self.totals = {key: 0 for key in (
            "arrivals", "completions", "rejections", "switches", "pat_starts", "invalid", "isl_starts", "gsl_starts"
        )}
        self._pair_totals = {(p['source_node'], p['destination_node']):
                             {'arrivals': 0, 'completions': 0, 'rejections': 0, 'completion_time_sum': 0.0}
                             for p in getattr(self.geometry, 'traffic_pairs', [])}
        self.total_cost = 0.0
        self.completion_time_sum = 0.0
        self.delivered_data = 0.0
        self.service_seconds = 0.0
        self.latency_seconds_integral = 0.0
        self.waiting_seconds = 0.0
        self.interruption_seconds = 0.0
        self._events = dict.fromkeys(self.totals, 0)
        return self.observe()

    def add_flow(self, flow: Flow) -> None:
        """在当前时刻注入测试/初始任务；未来业务必须由 traffic 产生。

        注入任务同样进入完成率的分母。保存副本，防止调用方随后修改对象
        绕过环境约束；已使用过的编号不允许复用，便于追踪完整任务生命周期。
        """
        if flow.id in self._seen_ids:
            raise ValueError(f"任务编号重复：{flow.id}")
        if flow.source == flow.destination or flow.source not in self.geometry.nodes or flow.destination not in self.geometry.nodes:
            raise ValueError("任务源宿必须为不同且存在的网络节点")
        if not all(math.isfinite(x) and x > 0 for x in (flow.total_data, flow.remaining_data, flow.rate)):
            raise ValueError("数据量、剩余数据量与有效速率必须为有限正数")
        if flow.remaining_data > flow.total_data or not math.isfinite(flow.arrival_time) or flow.arrival_time > self.time + EPS:
            raise ValueError("剩余数据不得超过总量，到达时刻不得晚于当前时刻")
        if flow.service_path is not None or flow.target_path is not None or flow.ever_served:
            raise ValueError("注入任务必须尚未接入，物理链路只能通过动作建立")
        self._seen_ids.add(flow.id)
        self.flows[flow.id] = deepcopy(flow)
        self.totals["arrivals"] += 1
        self._events["arrivals"] += 1
        self._pair_record(flow)['arrivals'] += 1

    def _pair_record(self, flow):
        """按固定城市源宿累计事件，接入卫星改变不改变业务身份。"""
        return self._pair_totals.setdefault((flow.source, flow.destination),
                                            {'arrivals': 0, 'completions': 0, 'rejections': 0,
                                             'completion_time_sum': 0.0})

    def observe(self) -> Snapshot:
        """返回独立快照；策略无法通过修改观测对象改变真实网络状态。"""
        from leo_routing.core.routing import candidate_paths

        visible_provider = getattr(self.geometry, 'visible_edges', None)
        edges = visible_provider(self.time) if visible_provider else self.links.keys()
        # 几何提供器可压缩不可见 OFF 边；所有正在占用的边仍必须保留。
        edges = set(edges) | self._occupied
        snapshot = Snapshot(
            time=self.time, step_index=self.step_index,
            links={e: deepcopy(self.links[e]) for e in sorted(edges)}, flows=deepcopy(self.flows), candidates={},
            available={e: self.geometry.available(e, self.time) for e in edges},
            future_lifetime={e: self.geometry.lifetime(e, self.time, self.config.lookahead) for e in edges},
            horizon=self.config.lookahead, phase=self.geometry.phase(self.time),
            distance_m={e: self.geometry.distance(e, self.time) for e in edges},
            ground_nodes=getattr(self.geometry, 'ground_nodes', frozenset()),
            node_names=getattr(self.geometry, 'node_names', {}).copy(),
            exogenous_phases=getattr(self.geometry, 'phases', lambda t: ())(self.time),
            pat_duration_s={e: getattr(self.geometry, 'pat_duration', lambda e, d: d)(e, self.config.pat_duration) for e in edges},
            light_speed=self.config.light_speed, delta_t=self.config.delta_t,
            switch_protocol=self.config.switch_protocol, cost_weights=vars(self.config.weights).copy(),
        )
        cache = {}
        if not self.config.generate_candidates:
            return snapshot
        for fid, flow in sorted(self.flows.items()):
            key = flow.source, flow.destination
            if key not in cache:
                if getattr(self.geometry, 'candidate_metric', '') == 'distance':
                    from leo_routing.core.shortest_path import distance_paths
                    cache[key] = distance_paths(snapshot, *key, self.config.max_paths, self.config.max_hops)
                else:
                    cache[key] = candidate_paths(*key, self.geometry, self.time,
                                                 self.config.max_paths, self.config.max_hops)
            snapshot.candidates[fid] = list(cache[key])
        return snapshot

    def _count(self, name: str) -> None:
        self._events[name] += 1
        self.totals[name] += 1

    def _required(self, replace_id=None, service=None, target=None) -> set[Edge]:
        """按物理边并集求资源需求，共享链路只占用一对终端。"""
        edges: set[Edge] = set()
        for fid, flow in self.flows.items():
            srv, tar = (service, target) if fid == replace_id else (flow.service_path, flow.target_path)
            edges.update(srv or ())
            edges.update(tar or ())
        return edges

    def _cleanup(self) -> None:
        """仅关闭已没有任何服务/目标路径引用的链路，包括无人使用的 PAT。"""
        required = self._required()
        for e in self._occupied - required:
            self.links[e].status = LinkStatus.OFF
            self.links[e].remaining_pat = 0.0
        self._occupied.intersection_update(required)

    def _valid_path(self, flow: Flow, path: Path | None) -> bool:
        """验证显式终端路径的连通性、无环性及当前几何，不替策略改路。"""
        if not path:
            return False
        node = flow.source
        seen = {node}
        for edge in path:
            if edge not in self.links or not self.geometry.available(edge, self.time):
                return False
            if node == edge.i:
                node = edge.j
            elif node == edge.j:
                node = edge.i
            else:
                return False
            if node in seen:
                return False
            if node in getattr(self.geometry, 'ground_nodes', ()) and node != flow.destination:
                return False
            seen.add(node)
        return node == flow.destination

    @staticmethod
    def _fits(edges: set[Edge]) -> bool:
        """验证每个终端最多属于一条物理边，而非最多属于一条业务流。"""
        used = set()
        for edge in edges:
            for terminal in edge.endpoints:
                if terminal in used:
                    return False
                used.add(terminal)
        return True

    def _execute(self, actions: dict[int, Action]) -> None:
        # 升序任务编号是公开的仲裁规则。所有请求已由同一个快照产生，
        # 这里的顺序仅影响资源批准结果，并不允许后一个 Actor 重算动作。
        for fid, action in sorted(actions.items()):
            flow = self.flows.get(fid)
            if flow is None or not isinstance(action, Action):
                self._count("invalid")
                continue
            if action.kind == ActionKind.KEEP:
                continue
            if action.kind == ActionKind.REJECT:
                if not self.config.allow_rejection:
                    self._count("invalid")
                    continue
                del self.flows[fid]
                self._pair_record(flow)['rejections'] += 1
                self._count("rejections")
                self._cleanup()
                continue
            if action.kind != ActionKind.ROUTE or not self._valid_path(flow, action.path):
                self._count("invalid")
                continue
            path = tuple(action.path)
            if path == flow.target_path or (path == flow.service_path and flow.target_path is None):
                continue
            # MBB 保留旧服务路径；BBM 在请求通过后释放该流的旧服务引用。
            # 旧边若仍被其他任务使用，则两种协议下都不能释放其物理终端。
            service = flow.service_path if self.config.switch_protocol == "make_before_break" else None
            required = self._required(fid, service, path)
            if not self._fits(required):
                self._count("invalid")
                continue
            # 式(16)只计仍有旧服务时接受的新路径请求；失效后的恢复接入
            # 不属于主动切换，不能因ever_served为真而重复收费。
            if flow.service_path is not None and path != flow.service_path:
                self._count("switches")
            flow.service_path = service
            flow.target_path = path
            self._cleanup()
            for edge in path:
                link = self.links[edge]
                if link.status == LinkStatus.OFF:
                    self._count("pat_starts")
                    self._count('gsl_starts' if any(n in getattr(self.geometry, 'ground_nodes', ())
                                                   for n in (edge.i, edge.j)) else 'isl_starts')
                    duration = getattr(self.geometry, 'pat_duration', lambda e, d: d)(edge, self.config.pat_duration)
                    link.remaining_pat = duration
                    link.status = LinkStatus.PAT if link.remaining_pat > EPS else LinkStatus.ACTIVE
                    self._occupied.add(edge)
            # 目标路径可能全由已建立共享边构成，此时无需等待下个事件。
            self._settle()

    def _settle(self) -> None:
        """处理当前时刻的零时长事件，然后恢复所有物理不变量。

        先记录刚完成的交付，再处理同时刻的几何失效：在失效前的半开区间
        已交付的数据不能被撤销。失效目标整体取消，不暗中改路或自动重建。
        """
        for fid, flow in list(self.flows.items()):
            if flow.remaining_data <= EPS:
                self._count("completions")
                self.completion_time_sum += self.time - flow.arrival_time
                pair = self._pair_record(flow)
                pair['completions'] += 1
                pair['completion_time_sum'] += self.time - flow.arrival_time
                del self.flows[fid]
        for edge in self._occupied:
            link = self.links[edge]
            if not self.geometry.available(edge, self.time):
                link.status = LinkStatus.OFF
                link.remaining_pat = 0.0
            elif link.status == LinkStatus.PAT and link.remaining_pat <= EPS:
                link.status = LinkStatus.ACTIVE
                link.remaining_pat = 0.0
        for flow in self.flows.values():
            if flow.service_path and any(self.links[e].status != LinkStatus.ACTIVE for e in flow.service_path):
                flow.service_path = None
            if flow.target_path and any(not self.geometry.available(e, self.time) for e in flow.target_path):
                flow.target_path = None
            if flow.target_path and all(self.links[e].status == LinkStatus.ACTIVE for e in flow.target_path):
                flow.service_path = flow.target_path
                flow.target_path = None
                flow.ever_served = True
        self._cleanup()

    def _integrate(self, duration: float, integrals: dict[str, float]) -> None:
        """在没有离散事件的开区间内推进数据/PAT，并积分服务成本。

        内置 ContactPlan 距离分段常数，传播时延积分精确。自定义连续变化的
        distance 接口时采用区间中点求积，若要求更高精度需增加几何积分事件。
        """
        midpoint = self.time + duration / 2
        for flow in self.flows.values():
            if flow.service_path:
                latency = sum(self.geometry.distance(e, midpoint) for e in flow.service_path) / self.config.light_speed
                integrals["latency"] += duration * latency / self.config.latency_reference
                self.service_seconds += duration
                self.latency_seconds_integral += duration * latency
                # 用事件时长判断恰好完成，避免大 bit 数与浮点时间相乘后
                # 留下极小残量，导致下一完成事件舍入回当前时刻而陷入死循环。
                # 这里仅容许 1e-10 秒的数值误差，不是把任务提前一整步结束。
                completes = math.isclose(flow.remaining_data / flow.rate, duration,
                                         rel_tol=1e-12, abs_tol=1e-10)
                delivered = flow.remaining_data if completes else min(flow.remaining_data, flow.rate * duration)
                flow.remaining_data = max(0.0, flow.remaining_data - delivered)
                self.delivered_data += delivered
            elif flow.ever_served:
                integrals["interruption"] += duration
                self.interruption_seconds += duration
            else:
                integrals["waiting"] += duration
                self.waiting_seconds += duration
        for edge in self._occupied:
            link = self.links[edge]
            if link.status == LinkStatus.PAT:
                link.remaining_pat = max(0.0, link.remaining_pat - duration)

    def step(self, actions: dict[int, Action]) -> StepResult:
        """执行联合请求并推进一个固定决策区间；不会自动结束或重置。"""
        self._events = dict.fromkeys(self.totals, 0)
        self._settle()
        self._execute(actions)
        end = self.time + self.config.delta_t
        arrivals = sorted(self.traffic.arrivals(self.time, end), key=lambda f: (f.arrival_time, f.id))
        if any(not self.time <= f.arrival_time < end for f in arrivals):
            raise ValueError("业务生成器必须返回 [start,end) 内的到达")
        index = 0
        integrals = dict.fromkeys(("waiting", "interruption", "latency"), 0.0)
        while self.time < end:
            while index < len(arrivals) and arrivals[index].arrival_time <= self.time:
                self.add_flow(arrivals[index])
                index += 1
            self._settle()
            next_geometry = self.geometry.next_event(self.time)
            if next_geometry <= self.time:
                raise ValueError("geometry.next_event 必须严格晚于当前时刻")
            times = [end, next_geometry]
            if index < len(arrivals):
                times.append(arrivals[index].arrival_time)
            times.extend(self.time + self.links[e].remaining_pat for e in self._occupied if self.links[e].status == LinkStatus.PAT)
            times.extend(self.time + f.remaining_data / f.rate for f in self.flows.values() if f.service_path)
            next_time = min(times)
            self._integrate(next_time - self.time, integrals)
            self.time = next_time
            self._settle()
        self.step_index += 1
        weights = self.config.weights
        components = {name: value / self.config.delta_t * getattr(weights, name) for name, value in integrals.items()}
        for name, event in (("rejection", "rejections"), ("switch", "switches"), ("pat_start", "pat_starts"), ("invalid", "invalid")):
            components[name] = getattr(weights, name) * self._events[event]
        cost = sum(components.values())
        self.total_cost += cost
        self.assert_invariants()
        return StepResult(self.observe(), -cost, cost, components, self._events.copy())

    def assert_invariants(self) -> None:
        """可在测试/调试中调用：终端独占、几何合法、引用及剩余数据一致。"""
        occupied = {e for e, link in self.links.items() if link.status != LinkStatus.OFF}
        assert occupied == self._occupied, "占用索引与物理状态不一致"
        assert self._fits(occupied), "一个终端被不同物理边同时占用"
        assert occupied == self._required(), "物理占用与路径引用不一致"
        for e in occupied:
            assert self.geometry.available(e, self.time), "不可见链路仍占用终端"
        for flow in self.flows.values():
            assert 0 < flow.remaining_data <= flow.total_data
            if flow.service_path:
                assert all(self.links[e].status == LinkStatus.ACTIVE for e in flow.service_path)

    def summary(self) -> dict:
        """有限观测窗统计，不将未完成任务当成失败，也不声称稳态收敛。

        平均完成时间仅针对已完成任务，存在有限窗删失偏差；传播时延按
        正在服务的流秒加权。输出未完成数以便读者评估完成率的观测窗效应。
        """
        arrivals = self.totals["arrivals"]
        completions = self.totals["completions"]
        names = getattr(self.geometry, 'node_names', {})
        per_pair = []
        for (source, destination), record in sorted(self._pair_totals.items()):
            count = record['completions']
            per_pair.append({'source_node': source, 'destination_node': destination,
                             'source': names.get(source, str(source)), 'destination': names.get(destination, str(destination)),
                             **{k: v for k, v in record.items() if k != 'completion_time_sum'},
                             'unfinished': sum(f.source == source and f.destination == destination for f in self.flows.values()),
                             'mean_completion_seconds': record['completion_time_sum'] / count if count else None})
        return {
            "time_seconds": self.time, "steps": self.step_index,
            **self.totals, "unfinished": len(self.flows),
            "mean_cost": self.total_cost / self.step_index if self.step_index else 0.0,
            "completion_rate": completions / arrivals if arrivals else 0.0,
            "rejection_rate": self.totals["rejections"] / arrivals if arrivals else 0.0,
            "mean_completion_seconds": self.completion_time_sum / completions if completions else None,
            "mean_propagation_seconds": self.latency_seconds_integral / self.service_seconds if self.service_seconds else None,
            "delivered_bits": self.delivered_data,
            "waiting_flow_seconds": self.waiting_seconds,
            "interruption_flow_seconds": self.interruption_seconds,
            'per_pair': per_pair,
        }
