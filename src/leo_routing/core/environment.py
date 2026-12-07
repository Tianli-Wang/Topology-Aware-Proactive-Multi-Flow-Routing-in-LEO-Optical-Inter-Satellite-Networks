"""连续时间执行物理事件，可按固定间隔或 v9 的事件集合调用策略。"""

from __future__ import annotations

from copy import deepcopy
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
import math
import random

from leo_routing.core.config import EnvConfig
from leo_routing.core.models import Action, ActionKind, Edge, Flow, LinkState, LinkStatus, Path, Snapshot
from leo_routing.core.pat import FOUPATConfig, FOUPATModel, PATDescriptor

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
    duration_s: float = 0.0
    decision_triggers: tuple[str, ...] = ()
    discounted_reward: float | None = None


class RoutingEnv:
    """终端对链路、剩余数据和目标/服务路径的统一执行环境。

    geometry 提供可预知几何事件，traffic 只提供外生到达。两者均可替换。
    单位统一为秒、米、bit、bit/s；终端和卫星编号在代码内从零开始。
    """

    def __init__(self, config: EnvConfig, geometry, traffic, *, sample_pat=None, pat_seed: int | None = None):
        """可选采样器返回本次 PAT 的停止时长与成败，结果仅供环境结算。"""
        self.config = config
        self.geometry = geometry
        self.traffic = traffic
        self.sample_pat = sample_pat
        self._fou_model = (
            FOUPATModel(FOUPATConfig(**(config.fou_pat or {})))
            if (sample_pat is None and config.pat_mode == "fou")
            else None
        )
        # 显式支持独立 PAT 种子；未传时默认 0 以兼容单场景历史测试
        self._seed = 0 if pat_seed is None else int(pat_seed)
        self.pat_seed = self._seed
        self.channel_slots = config.channel_slots
        if self.channel_slots is None and config.event_driven:
            self.channel_slots = 4
        # 帧级可见边排序缓存：同一几何帧内 frame_data["edges"] 身份不变时避免每步重排上万条链路
        self._cached_frame_edges_ref: object | None = None
        self._cached_frame_edges_set: set[Edge] = set()
        self._cached_frame_edges_sorted: tuple[Edge, ...] = ()
        self._cached_frame_off_links: dict[Edge, LinkState] = {}
        self.reset()

    def reset(self, seed: int | None = None) -> Snapshot:
        """仅用于开始独立实验；训练的 rollout 边界绝不能调用本方法。"""
        self.time = 0.0
        self.step_index = 0
        self.links = {edge: LinkState(edge=edge) for edge in self.geometry.edges}
        self._cached_frame_edges_ref = None
        self._cached_frame_edges_set = set()
        self._cached_frame_edges_sorted = ()
        self._cached_frame_off_links = {}
        # 只在真实占用边上推进物理状态；数万条候选 OFF 边不需要逐事件扫描。
        self._occupied: set[Edge] = set()
        self.flows: dict[int, Flow] = {}
        self._seen_ids: set[int] = set()
        self.traffic.reset(seed)
        if seed is not None:
            self._seed = int(seed)
            self.pat_seed = self._seed
        self._pat_attempts: Counter[Edge] = Counter()
        # 逐物理边统计 PAT 启动次数（含确定性与随机 PAT），不改变全网 totals["pat_starts"] 口径。
        self.edge_pat_starts: Counter[Edge] = Counter()
        self._pat_started: dict[Edge, float] = {}
        self._pat_success: dict[Edge, bool] = {}
        self._pat_descriptors: dict[Edge, PATDescriptor] = {}
        self._heartbeat = 1
        self._arrivals: deque[Flow] = deque()
        self.totals = {key: 0 for key in (
            "arrivals", "completions", "rejections", "switches", "pat_starts", "invalid",
            "isl_starts", "gsl_starts", "pat_failures"
        )}
        self._pair_totals = {(p['source_node'], p['destination_node']):
                             {'arrivals': 0, 'completions': 0, 'rejections': 0, 'completion_time_sum': 0.0}
                             for p in getattr(self.geometry, 'traffic_pairs', [])}
        self.total_cost = 0.0
        self.completion_time_sum = 0.0
        self.delivered_data = 0.0
        self.service_seconds = 0.0
        self.latency_seconds_integral = 0.0
        self.propagation_seconds_integral = 0.0
        self.waiting_seconds = 0.0
        # 逐流累计初次等待物理流秒，确保 Proto-Order 顺位等待归因与环境总等待完全守恒。
        self.flow_waiting_seconds: dict[int, float] = defaultdict(float)
        self.interruption_seconds = 0.0
        self.integration_observer = None
        self.active_slot_seconds = 0.0
        self.used_slot_seconds = 0.0
        self.capacity_slot_seconds = 0.0
        self._events = dict.fromkeys(self.totals, 0)
        self._unnecessary_switches = 0
        # 统计“确有切换需求时，在旧路失效前备路及时就绪 vs 旧路断时未就绪”次数（支撑机制三对比）
        self.handover_timely_ready = 0
        self.handover_missed_expiry = 0
        if self.config.event_driven:
            self._read_arrivals(0.0, self.config.delta_t)
            self._register_arrivals()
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

    def _ensure_link(self, edge: Edge) -> LinkState:
        """按需延迟注册动态星地边，避免跨预计算窗口延长后出现缺键。"""
        state = self.links.get(edge)
        if state is None:
            has_edge = getattr(self.geometry, "has_edge", None)
            if has_edge is not None and has_edge(edge):
                state = LinkState(edge=edge)
                self.links[edge] = state
            else:
                raise KeyError(f"物理边 {edge} 不属于当前拓扑")
        return state

    def observe(self) -> Snapshot:
        """返回独立快照；策略无法通过修改观测对象改变真实网络状态。"""
        ground_nodes = getattr(self.geometry, 'ground_nodes', frozenset())
        frame_provider = getattr(self.geometry, 'frame_static_data', None)
        elapsed = {e: self.time - start for e, start in self._pat_started.items()}

        if frame_provider is not None:
            # 快路径：复用几何提供器缓存的帧级静态表，避免每步遍历上万条 OFF 物理边
            frame_data = frame_provider(
                self.time, self.config.lookahead, self.config.pat_duration, self._fou_model
            )
            frame_edges = frame_data["edges"]
            available = frame_data["available"]
            distances = frame_data["distance_m"]
            angular_rates = frame_data["angular_rate_rad_s"]
            future_lifetime = frame_data["future_lifetime"]
            nominal = frame_data["pat_duration_s"]
            pat_descriptors = frame_data["pat_descriptors"]
            btrdr_frame = frame_data.get("btrdr_frame")
            if frame_edges is not self._cached_frame_edges_ref:
                # 仅在几何帧切换时重建帧边集合、排序结果与 OFF 基准 LinkState 映射，并对新帧边按需注册
                frame_set = set(frame_edges)
                off_links: dict[Edge, LinkState] = {}
                for e in frame_edges:
                    self._ensure_link(e)
                    off_links[e] = LinkState(e, LinkStatus.OFF, 0.0)
                self._cached_frame_edges_ref = frame_edges
                self._cached_frame_edges_set = frame_set
                self._cached_frame_edges_sorted = tuple(sorted(frame_set))
                self._cached_frame_off_links = off_links

            frame_set = self._cached_frame_edges_set
            extra_occupied = [e for e in self._occupied if e not in frame_set]
            if extra_occupied:
                for e in extra_occupied:
                    self._ensure_link(e)
                ordered_edges = sorted(frame_set | self._occupied)
            else:
                ordered_edges = self._cached_frame_edges_sorted

            for e in self._occupied:
                if e not in available:
                    available[e] = self.geometry.available(e, self.time)
                if e not in distances:
                    distances[e] = self.geometry.distance(e, self.time)
                if e not in angular_rates:
                    angular_rates[e] = getattr(
                        self.geometry, 'angular_rate_rad_s', lambda edge, t: 0.0
                    )(e, self.time)
                if e not in future_lifetime:
                    future_lifetime[e] = self.geometry.lifetime(
                        e, self.time, self.config.lookahead
                    )
                is_gsl = e.i in ground_nodes or e.j in ground_nodes
                nom_pat = self._nominal_pat(e)
                if self._fou_model is not None:
                    if e in self._pat_descriptors:
                        desc = self._pat_descriptors[e]
                        pat_descriptors[e] = desc
                        nominal[e] = desc.nominal_mean_s()
                    elif is_gsl and nom_pat == 0.0:
                        pat_descriptors.pop(e, None)
                        nominal[e] = 0.0
                    else:
                        desc = self._fou_model.descriptor(
                            distances[e], angular_rates[e], is_gsl=is_gsl
                        )
                        pat_descriptors[e] = desc
                        nominal[e] = desc.nominal_mean_s()
                elif e not in nominal:
                    nominal[e] = nom_pat

            # 浅拷贝帧级 OFF 基准字典，再仅覆盖当前活跃占用边（约数十条），避免每步实例化上万 LinkState
            links = self._cached_frame_off_links.copy()
            for e in self._occupied:
                orig = self.links[e]
                links[e] = LinkState(e, orig.status, orig.remaining_pat)
        else:
            visible_provider = getattr(self.geometry, 'visible_edges', None)
            edges = visible_provider(self.time) if visible_provider else self.links.keys()
            # 几何提供器可压缩不可见 OFF 边；所有正在占用的边仍必须保留。
            edges = set(edges) | self._occupied
            for e in edges:
                self._ensure_link(e)
            available = {e: self.geometry.available(e, self.time) for e in edges}
            future_lifetime = {
                e: self.geometry.lifetime(e, self.time, self.config.lookahead) for e in edges
            }
            distances = {e: self.geometry.distance(e, self.time) for e in edges}
            angular_rates = {
                e: getattr(self.geometry, 'angular_rate_rad_s', lambda edge, t: 0.0)(e, self.time)
                for e in edges
            }
            pat_descriptors = {}
            # 策略使用建链名义耗时和已用时间。随机采样得到的实际倒计时与成败
            # 不放入快照；确定性 PAT 的剩余量可由当前时间和启动时刻精确计算。
            nominal = {e: self._nominal_pat(e) for e in edges}
            if self._fou_model is not None:
                for e in edges:
                    if e in self._pat_descriptors:
                        desc = self._pat_descriptors[e]
                        pat_descriptors[e] = desc
                        nominal[e] = desc.nominal_mean_s()
                    else:
                        is_gsl = e.i in ground_nodes or e.j in ground_nodes
                        # 当简化 GSL 名义 PAT 为 0 s 时旁路 FOU 模型，实现“可见即可零耗时连接”
                        if is_gsl and nominal[e] == 0.0:
                            continue
                        desc = self._fou_model.descriptor(distances[e], angular_rates[e], is_gsl=is_gsl)
                        pat_descriptors[e] = desc
                        nominal[e] = desc.nominal_mean_s()
            links = {e: LinkState(e, self.links[e].status, self.links[e].remaining_pat) for e in sorted(edges)}
            btrdr_frame = None

        slots = self._slot_counts()
        if self._fou_model is not None:
            for edge, age in elapsed.items():
                if edge in links and links[edge].status == LinkStatus.PAT:
                    # 因果边界：仅凭启动冻结描述符与已用时长估计条件剩余期望，不泄露内部倒计时。
                    desc = pat_descriptors.get(edge)
                    if desc is not None:
                        links[edge].remaining_pat = desc.conditional_stats(
                            age, self.config.lookahead
                        )[1]
        elif self.sample_pat is not None:
            for edge, age in elapsed.items():
                if edge in links:
                    links[edge].remaining_pat = max(0.0, nominal[edge] - age)
        active = Counter(e for flow in self.flows.values() for e in (flow.service_path or ()))
        snapshot = Snapshot(
            time=self.time, step_index=self.step_index,
            links=links, flows=deepcopy(self.flows), candidates={},
            available=available,
            future_lifetime=future_lifetime,
            horizon=self.config.lookahead, phase=self.geometry.phase(self.time),
            distance_m=distances,
            ground_nodes=ground_nodes,
            node_names=getattr(self.geometry, 'node_names', {}).copy(),
            exogenous_phases=getattr(self.geometry, 'phases', lambda t: ())(self.time),
            pat_duration_s=nominal,
            light_speed=self.config.light_speed, delta_t=self.config.delta_t,
            switch_protocol=self.config.switch_protocol, cost_weights=vars(self.config.weights).copy(),
            active_slots=dict(active), occupied_slots=dict(slots), channel_slots=self.channel_slots,
            pat_elapsed_s=elapsed,
            angular_rate_rad_s=angular_rates,
            pat_descriptors=pat_descriptors,
            relay_processing_s=self.config.relay_processing_s,
            btrdr_frame=btrdr_frame,
        )
        if not self.config.generate_candidates or not snapshot.flows:
            return snapshot
        from leo_routing.core.candidates import btrdr_candidate_snapshot

        return btrdr_candidate_snapshot(
            snapshot,
            processing_s=self.config.relay_processing_s,
            max_paths=self.config.max_paths,
            max_hops=self.config.max_hops,
        )

    def _count(self, name: str) -> None:
        self._events[name] += 1
        self.totals[name] += 1

    def _nominal_pat(self, edge: Edge) -> float:
        return getattr(self.geometry, 'pat_duration', lambda e, d: d)(edge, self.config.pat_duration)

    def _slot_counts(self, replace_id=None, service=None, target=None) -> Counter[Edge]:
        """同一流在同一边上的服务与目标引用取并集，不同流分别计槽。"""
        counts: Counter[Edge] = Counter()
        for fid, flow in self.flows.items():
            srv, tar = (service, target) if fid == replace_id else (flow.service_path, flow.target_path)
            counts.update(set(srv or ()).union(tar or ()))
        return counts

    def _required(self) -> set[Edge]:
        return set(self._slot_counts())

    def _cleanup(self) -> None:
        """仅关闭已没有任何服务/目标路径引用的链路，包括无人使用的 PAT。"""
        required = self._required()
        for e in self._occupied - required:
            self.links[e].status = LinkStatus.OFF
            self.links[e].remaining_pat = 0.0
            self._pat_started.pop(e, None)
            self._pat_success.pop(e, None)
            self._pat_descriptors.pop(e, None)
        self._occupied.intersection_update(required)

    def _valid_path(self, flow: Flow, path: Path | None) -> bool:
        """验证显式终端路径的连通性、无环性及当前几何，不替策略改路。"""
        if not path:
            return False
        node = flow.source
        seen = {node}
        has_edge = getattr(self.geometry, "has_edge", None)
        for edge in path:
            if edge not in self.links:
                if has_edge is not None and has_edge(edge):
                    self.links[edge] = LinkState(edge=edge)
                else:
                    return False
            if not self.geometry.available(edge, self.time):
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

    def _sample_attempt(self, edge: Edge) -> tuple[float, bool]:
        """以物理边及边内尝试序号配对随机数，避免其他边的调用顺序改变样本。"""
        duration = self._nominal_pat(edge)
        success = True
        ground_nodes = getattr(self.geometry, 'ground_nodes', ())
        is_gsl = any(n in ground_nodes for n in (edge.i, edge.j))
        # 当简化 GSL 名义 PAT 为 0 s 时直接零耗时成功建链，仅对星间光链路执行 FOU 随机扫描
        if is_gsl and duration == 0.0:
            return 0.0, True
        if self.sample_pat is not None:
            attempt = self._pat_attempts[edge]
            rng = random.Random(f"{self._seed}:{edge.i}:{edge.k}:{edge.j}:{edge.m}:{attempt}")
            duration, success = self.sample_pat(edge, self.time, duration, rng)
        elif self._fou_model is not None:
            attempt = self._pat_attempts[edge]
            rng = random.Random(f"{self._seed}:{edge.i}:{edge.k}:{edge.j}:{edge.m}:{attempt}")
            distance_m = self.geometry.distance(edge, self.time)
            angular_rate = getattr(self.geometry, 'angular_rate_rad_s', lambda e, t: 0.0)(edge, self.time)
            duration, success, _ = self._fou_model.sample_edge(distance_m, angular_rate, rng, is_gsl=is_gsl)
        if not math.isfinite(duration) or duration < 0 or not isinstance(success, bool):
            raise ValueError("PAT 采样器须返回非负有限耗时及布尔成败")
        return duration, success

    def _start_pat(self, edge: Edge, duration: float, success: bool) -> None:
        """提交已验证的建链结果。同一物理边的并发流共用一次建链。"""
        ground_nodes = getattr(self.geometry, 'ground_nodes', ())
        is_gsl = any(n in ground_nodes for n in (edge.i, edge.j))
        nominal_d = self._nominal_pat(edge)
        bypass_fou_gsl = is_gsl and nominal_d == 0.0
        if not bypass_fou_gsl and (self.sample_pat is not None or self._fou_model is not None):
            self._pat_attempts[edge] += 1
        if not bypass_fou_gsl and self._fou_model is not None:
            distance_m = self.geometry.distance(edge, self.time)
            angular_rate = getattr(self.geometry, 'angular_rate_rad_s', lambda e, t: 0.0)(edge, self.time)
            self._pat_descriptors[edge] = self._fou_model.descriptor(distance_m, angular_rate, is_gsl=is_gsl)
        self.edge_pat_starts[edge] += 1
        self._count("pat_starts")
        self._count('gsl_starts' if is_gsl else 'isl_starts')
        link = self._ensure_link(edge)
        link.remaining_pat = duration
        link.status = LinkStatus.PAT
        self._pat_started[edge] = self.time
        self._pat_success[edge] = success
        self._occupied.add(edge)

    def _is_necessary_proactive_switch(self, flow: Flow) -> bool:
        """判定当前在服流是否因服务路径濒临几何失效且余量不足而必须主动预切。"""
        thresh = self.config.switch_shaping_exempt_proactive_s
        if thresh is None or flow.service_path is None:
            return False
        min_life = min(
            (self.geometry.lifetime(e, self.time, self.config.lookahead) for e in flow.service_path),
            default=0.0,
        )
        rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
        return (min_life <= thresh) and (rem_tx > min_life)

    def _try_action(self, flow: Flow, action: Action) -> bool:
        """仅提交通过检查的选项。端口或容量冲突不会改变该流原有路径。"""
        fid = flow.id
        if action.kind == ActionKind.KEEP:
            return True
        if action.kind == ActionKind.CANCEL:
            flow.target_path = None
            self._cleanup()
            return True
        if action.kind == ActionKind.REJECT:
            if not self.config.allow_rejection:
                return False
            del self.flows[fid]
            self._pair_record(flow)['rejections'] += 1
            self._count("rejections")
            self._cleanup()
            return True
        if action.kind != ActionKind.ROUTE or not self._valid_path(flow, action.path):
            return False
        path = tuple(action.path)
        if path == flow.target_path or (path == flow.service_path and flow.target_path is None):
            return True

        # 先建后拆期间，同一流的新旧路径共边时只占一个槽。先拆后建
        # 在可行性检查通过后才更新服务引用，审批失败时原服务继续。
        service = flow.service_path if self.config.switch_protocol == "make_before_break" else None
        slots = self._slot_counts(fid, service, path)
        if not self._fits(slots) or (
            self.channel_slots is not None and any(used > self.channel_slots for used in slots.values())
        ):
            return False
        # 同一方案需要的所有新尝试都先验证。提供器异常时，不留下半条
        # 目标路、未分配完成的槽位或已递增的随机尝试编号。
        attempts = {edge: self._sample_attempt(edge) for edge in path
                    if self.links[edge].status == LinkStatus.OFF}
        if flow.service_path is not None and path != flow.service_path:
            if not self._is_necessary_proactive_switch(flow):
                self._unnecessary_switches += 1
            self._count("switches")
        flow.service_path = service
        flow.target_path = path
        self._cleanup()
        for edge, (duration, success) in attempts.items():
            self._start_pat(edge, duration, success)
        return True

    def _execute(self, actions: dict[int, Action | tuple[Action, ...]]) -> None:
        """固定模式沿用流编号。事件模式执行 v9 的显式取消与顺位贪心。"""
        proposals = {}
        for fid, proposal in actions.items():
            options = (proposal,) if isinstance(proposal, Action) else proposal
            if fid not in self.flows or not isinstance(options, (tuple, list)) or not options or not all(
                isinstance(action, Action) for action in options
            ):
                self._count("invalid")
            else:
                proposals[fid] = options

        order = sorted(proposals)
        if self.config.event_driven:
            # 首项为显式取消时，先统一释放待建目标。其余流根据动作前的
            # 可观测状态排序，防止本轮物理批准改变本轮流的优先级。
            order.sort(key=lambda fid: (
                2 if self.flows[fid].service_path else 0 if self.flows[fid].ever_served else 1,
                self.flows[fid].arrival_time,
                fid,
            ))
            for fid in order:
                if proposals[fid][0].kind == ActionKind.CANCEL:
                    self._try_action(self.flows[fid], proposals.pop(fid)[0])

        for fid in order:
            if fid not in proposals:
                continue
            if not any(self._try_action(self.flows[fid], action) for action in proposals[fid]):
                self._count("invalid")
            if not self.config.event_driven:
                self._settle()
        # 事件模式在联合提案批准后再统一结算零时长 PAT，避免后续流使用
        # 同一决策尚未结束时旧路径本应保有的终端与槽位。
        if self.config.event_driven:
            self._settle()

    def _settle(self) -> bool:
        """处理当前时刻的零时长事件，然后恢复所有物理不变量。

        先记录刚完成的交付，再处理同时刻的几何失效：在失效前的半开区间
        已交付的数据不能被撤销。失效目标整体取消，不暗中改路或自动重建。
        """
        # 只有中断、释放和失败能唤醒策略。PAT 成功但未释放资源时，
        # 仍须在这个物理时刻更新路径并开始交付。
        slots_before = sum(self._slot_counts().values()) if self.config.event_driven else 0
        should_decide = False
        for fid, flow in list(self.flows.items()):
            if flow.remaining_data <= EPS:
                should_decide = True
                self._count("completions")
                self.completion_time_sum += self.time - flow.arrival_time
                pair = self._pair_record(flow)
                pair['completions'] += 1
                pair['completion_time_sum'] += self.time - flow.arrival_time
                del self.flows[fid]
        failed: set[Edge] = set()
        for edge in self._occupied:
            link = self.links[edge]
            if not self.geometry.available(edge, self.time):
                link.status = LinkStatus.OFF
                link.remaining_pat = 0.0
                self._pat_descriptors.pop(edge, None)
            elif link.status == LinkStatus.PAT and link.remaining_pat <= EPS:
                success = self._pat_success.pop(edge)
                self._pat_started.pop(edge)
                self._pat_descriptors.pop(edge, None)
                link.status = LinkStatus.ACTIVE if success else LinkStatus.OFF
                link.remaining_pat = 0.0
                if not success:
                    failed.add(edge)
                    self._count("pat_failures")
        for flow in self.flows.values():
            had_service = flow.service_path is not None
            old_broke = had_service and any(self.links[e].status != LinkStatus.ACTIVE for e in flow.service_path)
            old_min_life = 0.0
            old_rem_tx = 0.0
            if had_service and not old_broke:
                old_min_life = min(
                    (self.geometry.lifetime(e, self.time, self.config.lookahead) for e in flow.service_path),
                    default=0.0,
                )
                old_rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
            if old_broke:
                flow.service_path = None
                should_decide = True
            if flow.target_path and any(
                e in failed or not self.geometry.available(e, self.time) for e in flow.target_path
            ):
                flow.target_path = None
            if flow.target_path and all(self.links[e].status == LinkStatus.ACTIVE for e in flow.target_path):
                # 仅在旧路正失效或剩余寿命<=15s且确实不足以传完余量时计入及时备路就绪
                if old_broke or (had_service and old_min_life < old_rem_tx - EPS and old_min_life <= 15.0 + EPS):
                    self.handover_timely_ready += 1
                flow.service_path = flow.target_path
                flow.target_path = None
                flow.ever_served = True
            elif old_broke:
                # 旧在服路径失效时备路尚未就绪（无target或仍在PAT），计入错失切换事件
                self.handover_missed_expiry += 1
        self._cleanup()
        released = self.config.event_driven and sum(self._slot_counts().values()) < slots_before
        return should_decide or bool(failed) or released

    def _integrate(self, duration: float, integrals: dict[str, float]) -> None:
        """在没有离散事件的开区间内推进数据/PAT，并积分服务成本。

        内置 ContactPlan 距离分段常数，传播时延积分精确。自定义连续变化的
        distance 接口时采用区间中点求积，若要求更高精度需增加几何积分事件。
        """
        if self.integration_observer is not None and duration > 0:
            # 诊断只读取结算前的真实服务状态，与中断成本使用同一积分区间。
            self.integration_observer(self, duration)
        if duration > 0:
            active_slots = sum(len(flow.service_path) for flow in self.flows.values() if flow.service_path)
            used_slots = sum(self._slot_counts().values())
            self.active_slot_seconds += duration * active_slots
            self.used_slot_seconds += duration * used_slots
            if self.channel_slots is not None:
                self.capacity_slot_seconds += duration * len(self._occupied) * self.channel_slots
        midpoint = self.time + duration / 2
        for flow in self.flows.values():
            if flow.service_path:
                latency = sum(self.geometry.distance(e, midpoint) for e in flow.service_path) / self.config.light_speed
                self.propagation_seconds_integral += duration * latency
                latency += len(flow.service_path) * self.config.relay_processing_s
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
                self.flow_waiting_seconds[flow.id] += duration
        for edge in self._occupied:
            link = self.links[edge]
            if link.status == LinkStatus.PAT:
                link.remaining_pat = max(0.0, link.remaining_pat - duration)

    def _read_arrivals(self, start: float, end: float) -> None:
        """将外生业务缓存到下一心跳，尚未到达的项不会加入策略快照。"""
        arrivals = sorted(self.traffic.arrivals(start, end), key=lambda f: (f.arrival_time, f.id))
        if any(not start <= flow.arrival_time < end for flow in arrivals):
            raise ValueError("业务生成器必须返回 [start,end) 内的到达")
        self._arrivals.extend(arrivals)

    def _register_arrivals(self) -> bool:
        arrived = False
        while self._arrivals and self._arrivals[0].arrival_time <= self.time:
            self.add_flow(self._arrivals.popleft())
            arrived = True
        return arrived

    def _validate_preview_action(
        self,
        flow: Flow,
        occupied_slots: dict[Edge, int] | Counter[Edge],
        switch_protocol: str,
        channel_slots: int | None,
        action: Action,
        *,
        need_slots: bool = True,
    ) -> tuple[bool, bool, Path | None, Path | None, Counter[Edge] | None]:
        """纯物理合法性核验：返回 (是否合法, 是否状态不变, 新service_path, 新target_path, 新槽位计数)。"""
        if action.kind == ActionKind.KEEP:
            return True, True, flow.service_path, flow.target_path, None
        if action.kind == ActionKind.CANCEL and flow.target_path is not None:
            service, target = flow.service_path, None
        elif action.kind == ActionKind.ROUTE and self._valid_path(flow, action.path):
            if action.path == flow.target_path or (
                action.path == flow.service_path and flow.target_path is None
            ):
                return True, True, flow.service_path, flow.target_path, None
            service = flow.service_path if switch_protocol == "make_before_break" else None
            target = action.path
        else:
            return False, False, None, None, None

        # 按当前流引用的差集校验或更新槽位；新旧路径重合时依旧只占一槽。
        old_edges = set((flow.service_path or ()) + (flow.target_path or ()))
        new_edges = set((service or ()) + (target or ()))
        removed = old_edges - new_edges
        added = new_edges - old_edges

        if not need_slots:
            if added:
                if channel_slots is not None:
                    for edge in added:
                        if occupied_slots.get(edge, 0) >= channel_slots:
                            return False, False, None, None, None
                # 仅检查新增边内部与保留占边之间的终端互斥，免去克隆整网 Counter 与 +slots
                added_terms: set[tuple[int, int]] = set()
                for edge in added:
                    t0 = (edge.i, edge.k)
                    t1 = (edge.j, edge.m)
                    if t0 in added_terms or t1 in added_terms:
                        return False, False, None, None, None
                    added_terms.add(t0)
                    added_terms.add(t1)
                for edge2, cnt in occupied_slots.items():
                    if edge2 in added:
                        continue
                    if cnt > (1 if edge2 in removed else 0):
                        if (edge2.i, edge2.k) in added_terms or (edge2.j, edge2.m) in added_terms:
                            return False, False, None, None, None
            return True, False, service, target, None

        slots = Counter(occupied_slots)
        slots.subtract(removed)
        slots.update(added)
        slots = +slots
        if not self._fits(slots) or (
            channel_slots is not None and any(count > channel_slots for count in slots.values())
        ):
            return False, False, None, None, None
        return True, False, service, target, slots

    def can_preview_action(self, snapshot: Snapshot, fid: int, action: Action) -> bool:
        """轻量物理可行性核验：增量校验几何、终端互斥与槽位上限，不拷贝链路与槽位表。"""
        valid, _, _, _, _ = self._validate_preview_action(
            snapshot.flows[fid],
            snapshot.occupied_slots,
            snapshot.switch_protocol,
            snapshot.channel_slots,
            action,
            need_slots=False,
        )
        return valid

    def preview_action(self, snapshot: Snapshot, fid: int, action: Action) -> Snapshot | None:
        """在独立轮内快照核验单流动作；保留旧服务引用且不抽样 PAT。"""
        flow = snapshot.flows[fid]
        valid, unchanged, service, target, slots = self._validate_preview_action(
            flow,
            snapshot.occupied_slots,
            snapshot.switch_protocol,
            snapshot.channel_slots,
            action,
        )
        if not valid:
            return None
        if unchanged:
            return snapshot
        assert slots is not None
        flows = dict(snapshot.flows)
        flows[fid] = replace(flow, service_path=service, target_path=target)
        # 尚未提交的建链只显示名义 PAT 时间。仅当占用边集合发生变化时才拷贝 links 字典。
        released = snapshot.occupied_slots.keys() - slots.keys()
        added = slots.keys() - snapshot.occupied_slots.keys()
        if released or added:
            links = dict(snapshot.links)
            for edge in released:
                links[edge] = LinkState(edge)
            for edge in added:
                original = self.links[edge]
                if original.status == LinkStatus.OFF:
                    links[edge] = LinkState(edge, LinkStatus.PAT, snapshot.pat_duration_s[edge])
                else:
                    age = snapshot.pat_elapsed_s.get(edge, 0.0)
                    if (
                        self._fou_model is not None
                        and edge in snapshot.pat_descriptors
                        and original.status == LinkStatus.PAT
                    ):
                        remaining = snapshot.pat_descriptors[edge].conditional_stats(
                            age, snapshot.horizon
                        )[1]
                    else:
                        remaining = (
                            max(0.0, snapshot.pat_duration_s[edge] - age)
                            if (self.sample_pat is not None or self._fou_model is not None)
                            else original.remaining_pat
                        )
                    links[edge] = LinkState(edge, original.status, remaining)
        else:
            links = snapshot.links
        active = Counter(snapshot.active_slots)
        if service != flow.service_path:
            active.subtract(flow.service_path or ())
            active.update(service or ())
            active = +active
        return replace(
            snapshot, flows=flows, links=links, occupied_slots=dict(slots), active_slots=dict(active)
        )

    def _execute_ordered(self, actions, order) -> None:
        """按采样顺序核验全批；直接基于当前状态增量校验，避免重复构造万级观测快照。"""
        if len(order) != len(self.flows) or set(order) != self.flows.keys() or actions.keys() != set(order):
            raise ValueError("轮内顺序与动作须完整覆盖当轮所有流")
        slots = self._slot_counts()
        planned_paths: dict[int, tuple[Path | None, Path | None]] = {}
        for fid in order:
            flow = self.flows[fid]
            valid, _, service, target, new_slots = self._validate_preview_action(
                flow,
                slots,
                self.config.switch_protocol,
                self.channel_slots,
                actions[fid],
            )
            if not valid:
                raise ValueError(f"流 {fid} 的逐流动作违反物理掩码")
            planned_paths[fid] = (service, target)
            if new_slots is not None:
                slots = new_slots
        attempts = {
            edge: self._sample_attempt(edge)
            for edge in sorted(slots)
            if self.links[edge].status == LinkStatus.OFF
        }
        for fid, old in self.flows.items():
            service, target = planned_paths[fid]
            if (
                actions[fid].kind == ActionKind.ROUTE
                and old.service_path is not None
                and target != old.target_path
                and target != old.service_path
            ):
                if not self._is_necessary_proactive_switch(old):
                    self._unnecessary_switches += 1
                self._count("switches")
            old.service_path, old.target_path = service, target
        self._cleanup()
        for edge, (duration, success) in attempts.items():
            self._start_pat(edge, duration, success)
        self._settle()

    def step(self, actions: dict[int, Action | tuple[Action, ...]], *, until: float | None = None,
             order: tuple[int, ...] | None = None, discount_rate: float | None = None) -> StepResult:
        """处理联合提案后，推进到下一决策边界或指定的物理观测终点。"""
        if until is not None and (not math.isfinite(until) or until <= self.time):
            raise ValueError("until 必须为晚于当前时刻的有限物理时间")
        if discount_rate is not None and (not self.config.event_driven
                                          or not math.isfinite(discount_rate) or discount_rate <= 0):
            raise ValueError("物理时间折扣需要事件模式和有限正折扣率")
        start = self.time
        self._events = dict.fromkeys(self.totals, 0)
        self._unnecessary_switches = 0
        self._settle()
        if order is None:
            self._execute(actions)
        else:
            self._execute_ordered(actions, order)

        event_mode = self.config.event_driven
        # 事件返回可能落在两个心跳之间，心跳仍锚定在全局时间轴。
        heartbeat = self._heartbeat * self.config.delta_t if event_mode else start + self.config.delta_t
        if not event_mode:
            self._read_arrivals(start, min(heartbeat, until) if until is not None else heartbeat)
            self._register_arrivals()
        integrals = dict.fromkeys(("waiting", "interruption", "latency"), 0.0)
        discounted_cost = 0.0
        triggers: tuple[str, ...] = ()
        while not triggers:
            next_geometry = self.geometry.next_event(self.time)
            if next_geometry <= self.time:
                raise ValueError("geometry.next_event 必须严格晚于当前时刻")
            times = [heartbeat, next_geometry]
            if until is not None:
                times.append(until)
            if self._arrivals:
                times.append(self._arrivals[0].arrival_time)
            times.extend(self.time + self.links[e].remaining_pat for e in self._occupied
                         if self.links[e].status == LinkStatus.PAT)
            times.extend(self.time + f.remaining_data / f.rate for f in self.flows.values() if f.service_path)
            next_time = min(times)
            duration = next_time - self.time
            before = integrals.copy() if discount_rate is not None else None
            self._integrate(duration, integrals)
            if before is not None and duration > 0:
                # 在事件区间使用与服务积分同一中点成本率；分段常数时所得折扣积分精确。
                x = discount_rate * duration
                factor = math.exp(-discount_rate * (self.time - start)) * (-math.expm1(-x) / x if x else 1.0)
                discounted_cost += factor * sum(
                    (integrals[name] - before[name]) * getattr(self.config.weights, name)
                    for name in integrals
                )
            self.time = next_time

            # 到边界时先结算半开区间中已经传完的流和同刻几何变化。随后
            # 纳入恰好在心跳到达的请求，再基于同一个快照调用一次策略。
            released_or_failed = self._settle()
            at_heartbeat = self.time == heartbeat
            if event_mode and at_heartbeat:
                self._heartbeat += 1
                self._read_arrivals(heartbeat, self._heartbeat * self.config.delta_t)
            arrived = self._register_arrivals()
            reasons = (
                ("heartbeat" if event_mode else "fixed_step", at_heartbeat),
                ("arrival", event_mode and arrived),
                ("resource_change", event_mode and released_or_failed),
                ("observation_end", self.time == until),
            )
            triggers = tuple(reason for reason, applies in reasons if applies)
        self.step_index += 1
        weights = self.config.weights
        # v9 按真实物理秒累计成本。固定模式的等长区间沿用原有奖励尺度。
        scale = 1.0 if event_mode else self.config.delta_t
        components = {name: value / scale * getattr(weights, name) for name, value in integrals.items()}
        for name, event in (("rejection", "rejections"), ("switch", "switches"), ("pat_start", "pat_starts"), ("invalid", "invalid")):
            count = (
                self._unnecessary_switches
                if (name == "switch" and self.config.switch_shaping_exempt_proactive_s is not None)
                else self._events[event]
            )
            components[name] = getattr(weights, name) * count
            discounted_cost += components[name]
        cost = sum(components.values())
        self.total_cost += cost
        self.assert_invariants()
        return StepResult(self.observe(), -cost, cost, components, self._events.copy(),
                          duration_s=self.time - start, decision_triggers=triggers,
                          discounted_reward=-discounted_cost if discount_rate is not None else None)

    def advance_for_compute_delay(
        self,
        delay_s: float,
        *,
        until: float | None = None,
    ) -> tuple[float, dict[str, float], dict[str, int]]:
        """在计入策略解码计算延迟期间继续推进连续物理事件与成本积分，但不提交新路由决策。"""
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("delay_s 必须为非负有限数")
        if delay_s <= EPS or (until is not None and self.time >= until - EPS):
            return 0.0, {}, {}
        target_t = min(self.time + delay_s, until) if until is not None else (self.time + delay_s)
        if target_t <= self.time + EPS:
            return 0.0, {}, {}

        event_mode = self.config.event_driven
        self._events = dict.fromkeys(self.totals, 0)
        self._unnecessary_switches = 0
        integrals = dict.fromkeys(("waiting", "interruption", "latency"), 0.0)
        if not event_mode:
            self._read_arrivals(self.time, target_t)
            self._register_arrivals()

        while self.time < target_t - EPS:
            heartbeat = self._heartbeat * self.config.delta_t if event_mode else target_t
            next_geometry = self.geometry.next_event(self.time)
            if next_geometry <= self.time:
                raise ValueError("geometry.next_event 必须严格晚于当前时刻")
            times = [target_t, heartbeat, next_geometry]
            if self._arrivals:
                times.append(self._arrivals[0].arrival_time)
            times.extend(
                self.time + self.links[e].remaining_pat
                for e in self._occupied
                if self.links[e].status == LinkStatus.PAT
            )
            times.extend(
                self.time + f.remaining_data / f.rate
                for f in self.flows.values()
                if f.service_path
            )
            next_time = min(times)
            duration = max(0.0, next_time - self.time)
            self._integrate(duration, integrals)
            self.time = next_time

            self._settle()
            if event_mode and self.time == heartbeat:
                self._heartbeat += 1
                self._read_arrivals(heartbeat, self._heartbeat * self.config.delta_t)
            self._register_arrivals()

        weights = self.config.weights
        scale = 1.0 if event_mode else self.config.delta_t
        components = {
            name: value / scale * getattr(weights, name)
            for name, value in integrals.items()
        }
        cost = sum(components.values())
        self.total_cost += cost
        self.assert_invariants()
        return cost, components, self._events.copy()

    def validate_deferred_actions(
        self,
        actions: dict[int, Action],
        order: tuple[int, ...] | None,
    ) -> tuple[bool, dict[int, Action], tuple[int, ...] | None]:
        """核验因计算延迟推迟提交的联合动作在当前物理状态下是否仍完全可行。

        在计算窗口内新到达的流默认补 KEEP，已完成离开的流自动剔除；
        若采用顺位执行且任一预设非 KEEP 动作违反最新物理掩码或几何可见性，则返回 False 触发重规划。
        """
        active_ids = set(self.flows)
        filtered = {fid: act for fid, act in actions.items() if fid in active_ids}
        new_fids = tuple(sorted(active_ids - set(filtered)))
        for fid in new_fids:
            filtered[fid] = Action.keep()
        if order is None:
            return True, filtered, None

        filtered_order = tuple(fid for fid in order if fid in active_ids) + new_fids
        snap = self.observe()
        for fid in filtered_order:
            act = filtered[fid]
            if act.kind == ActionKind.KEEP:
                continue
            nxt = self.preview_action(snap, fid, act)
            if nxt is None:
                return False, filtered, filtered_order
            snap = nxt
        return True, filtered, filtered_order

    def assert_invariants(self) -> None:
        """可在测试/调试中调用：终端独占、几何合法、引用及剩余数据一致。"""
        occupied = {e for e, link in self.links.items() if link.status != LinkStatus.OFF}
        assert occupied == self._occupied, "占用索引与物理状态不一致"
        assert self._fits(occupied), "一个终端被不同物理边同时占用"
        slots = self._slot_counts()
        assert occupied == set(slots), "物理占用与路径引用不一致"
        if self.channel_slots is not None:
            assert all(count <= self.channel_slots for count in slots.values()), "链路并发槽位超限"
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
            "mean_propagation_seconds": self.propagation_seconds_integral / self.service_seconds if self.service_seconds else None,
            "mean_end_to_end_seconds": self.latency_seconds_integral / self.service_seconds if self.service_seconds else None,
            "cost_per_physical_second": self.total_cost / self.time if self.config.event_driven and self.time else None,
            "delivered_bits": self.delivered_data,
            "waiting_flow_seconds": self.waiting_seconds,
            "interruption_flow_seconds": self.interruption_seconds,
            "tx_utilization": self.active_slot_seconds / self.capacity_slot_seconds if self.capacity_slot_seconds > 0 else None,
            "used_utilization": self.used_slot_seconds / self.capacity_slot_seconds if self.capacity_slot_seconds > 0 else None,
            "handover_timely_ready": int(self.handover_timely_ready),
            "handover_missed_expiry": int(self.handover_missed_expiry),
            "proactive_timely_ready_rate": (
                self.handover_timely_ready / (self.handover_timely_ready + self.handover_missed_expiry)
                if (self.handover_timely_ready + self.handover_missed_expiry) > 0
                else None
            ),
            'per_pair': per_pair,
        }
