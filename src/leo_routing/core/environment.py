"""连续时间执行物理事件，可按固定间隔或 v9 的事件集合调用策略。"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from typing import Sequence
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
    # 逐流物理成本与连续时间折扣奖励（仅在 step() 局部变量内记账，不改变环境持久状态）
    flow_costs: dict[int, float] | None = None
    flow_discounted_rewards: dict[int, float] | None = None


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
        # 缓存只读几何辅助属性，避免热循环逐跳重复 getattr 查询
        self._ground_nodes = getattr(self.geometry, "ground_nodes", frozenset())
        self._has_edge = getattr(self.geometry, "has_edge", None)
        # 解析异构链路瓶颈带宽配置：未配置时保持 None 以走零开销均质 fast-path
        self._bw_profile = (
            dict(config.link_bandwidth_profile)
            if config.link_bandwidth_profile is not None
            else None
        )
        self._edge_bw_overrides: dict = (
            dict(self._bw_profile.get("edge_overrides") or {})
            if self._bw_profile is not None
            else {}
        )
        constellation = getattr(self.geometry, "constellation", None) or getattr(
            self.geometry, "config", None
        )
        self._planes = int(getattr(constellation, "planes", 0) or 0)
        self._sats_per_plane = int(getattr(constellation, "satellites_per_plane", 0) or 0)
        self._edge_bw_cache: dict[Edge, float] = {}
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
        # 异构瓶颈带宽与业务分级（大象流 vs 老鼠流）遥测累计器
        self.effective_rate_seconds_integral = 0.0
        self.active_tx_flow_seconds = 0.0
        self.elephant_completion_times: list[float] = []
        self.mice_completion_times: list[float] = []
        self.integration_observer = None
        self.active_slot_seconds = 0.0
        self.used_slot_seconds = 0.0
        self.capacity_slot_seconds = 0.0
        self._events = dict.fromkeys(self.totals, 0)
        self._unnecessary_switches = 0
        self._non_exempt_pat_starts = 0
        self._step_flow_switches: Counter[int] = Counter()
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
        self.flows[flow.id] = replace(flow)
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
            links=links, flows={fid: replace(f) for fid, f in self.flows.items()}, candidates={},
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
            occupied_terminals=self._build_terminal_index(slots),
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

    def _valid_path(
        self,
        flow: Flow,
        path: Path | None,
        *,
        available_map: dict[Edge, bool] | None = None,
    ) -> bool:
        """验证显式终端路径的连通性、无环性及当前几何，不替策略改路。"""
        if not path:
            return False
        node = flow.source
        seen = {node}
        has_edge = self._has_edge
        ground_nodes = self._ground_nodes
        links = self.links
        for edge in path:
            if edge not in links:
                if has_edge is not None and has_edge(edge):
                    links[edge] = LinkState(edge=edge)
                else:
                    return False
            avail = available_map.get(edge) if available_map is not None else None
            if avail is None:
                avail = self.geometry.available(edge, self.time)
            if not avail:
                return False
            if node == edge.i:
                node = edge.j
            elif node == edge.j:
                node = edge.i
            else:
                return False
            if node in seen:
                return False
            if node in ground_nodes and node != flow.destination:
                return False
            seen.add(node)
        return node == flow.destination

    @staticmethod
    def _build_terminal_index(
        occupied_slots: dict[Edge, int] | Counter[Edge],
    ) -> dict[tuple[int, int], Edge]:
        """构造物理终端到当前唯一占用边的 O(1) 反查表 {(node, port): Edge}。"""
        term_index: dict[tuple[int, int], Edge] = {}
        for edge, cnt in occupied_slots.items():
            if cnt > 0:
                term_index[(edge.i, edge.k)] = edge
                term_index[(edge.j, edge.m)] = edge
        return term_index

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

    def edge_bandwidth(self, edge: Edge) -> float | None:
        """返回物理边 `edge` 的信道额定带宽上限（bit/s）；未启用异构带宽时返回 None。

        链路分类规则严格对齐 WalkerMegaGeometry 四端口拓扑约定：
        - 含地面节点的边归为星地链路（gsl_bps）；
        - 两端使用端口 {0, 1} 的边归为同轨道面高稳定高速光 ISL（intra_plane_bps）；
        - 跨轨道面 ISL 依最小轨道面跨距 dp 区分邻轨（dp <= 1 -> inter_plane_bps）与远跨距跨轨（dp >= 2 -> inter_plane_wide_bps）。
        """
        if self._bw_profile is None:
            return None
        cached = self._edge_bw_cache.get(edge)
        if cached is not None:
            return cached

        bw: float | None = None
        if self._edge_bw_overrides:
            # 依次兼容 Edge 对象、四元组 (i, k, j, m)、两端点元组与字符串键（JSON 配置友好的 "i:k-j:m"）
            for key in (
                edge,
                (edge.i, edge.k, edge.j, edge.m),
                edge.endpoints,
                f"{edge.i}:{edge.k}-{edge.j}:{edge.m}",
            ):
                if key in self._edge_bw_overrides:
                    bw = float(self._edge_bw_overrides[key])
                    break

        if bw is None:
            default_bw = float(self._bw_profile.get("default_bps", 1_000_000.0))
            if edge.i in self._ground_nodes or edge.j in self._ground_nodes:
                bw = float(self._bw_profile.get("gsl_bps", default_bw))
            elif edge.k in (0, 1) and edge.m in (0, 1):
                bw = float(self._bw_profile.get("intra_plane_bps", default_bw))
            elif self._planes > 0 and self._sats_per_plane > 0 and "inter_plane_wide_bps" in self._bw_profile:
                n_sat = self._planes * self._sats_per_plane
                if edge.i < n_sat and edge.j < n_sat:
                    p_i = edge.i // self._sats_per_plane
                    p_j = edge.j // self._sats_per_plane
                    dp = min((p_j - p_i) % self._planes, (p_i - p_j) % self._planes)
                    if dp >= 2:
                        bw = float(self._bw_profile["inter_plane_wide_bps"])
                    else:
                        bw = float(self._bw_profile.get("inter_plane_bps", default_bw))
                else:
                    bw = float(self._bw_profile.get("inter_plane_bps", default_bw))
            else:
                bw = float(self._bw_profile.get("inter_plane_bps", default_bw))

        self._edge_bw_cache[edge] = bw
        return bw

    def path_bottleneck_bandwidth(self, path: tuple[Edge, ...] | None) -> float | None:
        """计算路径上的最小链路物理带宽（即瓶颈带宽）；未启用异构带宽或空路径返回 None。"""
        if self._bw_profile is None or not path:
            return None
        return min(self.edge_bandwidth(e) for e in path)

    def path_effective_rate(self, flow: Flow, path: tuple[Edge, ...] | None) -> float:
        """计算业务流在给定路径上的真实有效交付速率 r_eff = min(flow.rate, min_e b_e)。

        均质带宽模式下直接 O(1) 返回 float(flow.rate)，保证与历史场景逐位一致。
        """
        if self._bw_profile is None or not path:
            return float(flow.rate)
        bn = self.path_bottleneck_bandwidth(path)
        if bn is None:
            return float(flow.rate)
        return min(float(flow.rate), float(bn))

    def _is_necessary_proactive_switch(self, flow: Flow) -> bool:
        """判定当前在服流是否因服务路径濒临几何失效且余量不足而必须主动预切。"""
        thresh = self.config.switch_shaping_exempt_proactive_s
        if thresh is None or flow.service_path is None:
            return False
        min_life = min(
            (self.geometry.lifetime(e, self.time, self.config.lookahead) for e in flow.service_path),
            default=0.0,
        )
        eff_rate = self.path_effective_rate(flow, flow.service_path)
        rem_tx = flow.remaining_data / max(eff_rate, 1e-6)
        return (min_life <= thresh) and (rem_tx > min_life)

    def _is_target_viable_on_time(self, flow: Flow, deadline_s: float) -> bool:
        """严格因果地判断流当前在建目标是否仍健康且预计能在旧路失效前就绪。

        对于随机视场不确定度（FOU）链路，仅使用已耗时 `age` 与冻结描述符计算条件
        剩余就绪分布，绝不读取 `self._pat_success` 或真实剩余倒计时。
        """
        target = flow.target_path
        if not target:
            return False
        # 先计算目标路径自身最小几何剩余寿命，作为窗口截止上限
        min_life_target = math.inf
        for edge in target:
            link = self.links.get(edge)
            if link is None or link.status == LinkStatus.OFF:
                return False
            life_e = float(self.geometry.lifetime(edge, self.time, self.config.lookahead))
            if life_e <= 0.0:
                return False
            if life_e < min_life_target:
                min_life_target = life_e
        if not math.isfinite(min_life_target):
            return False

        from leo_routing.core.pat import ConditionalRemCDF, joint_max_mean_and_quantile

        hop_cdfs: list[ConditionalRemCDF] = []
        for edge in target:
            link = self.links[edge]
            if link.status == LinkStatus.ACTIVE:
                continue
            age = max(0.0, float(self.time - self._pat_started.get(edge, self.time)))
            desc = self._pat_descriptors.get(edge)
            if desc is not None:
                prob_e, hop_cdf = desc.conditional_rem_cdf(age).success_before(min_life_target)
            else:
                # 确定性或名义 PAT 模式使用可观测的名义剩余建链时间
                rem_e = max(0.0, float(self.config.pat_duration) - age)
                hop_cdf = ConditionalRemCDF.deterministic(rem_e)
                prob_e = 1.0 if hop_cdf.point_rem < min_life_target else 0.0
            if prob_e <= 0.0:
                return False
            hop_cdfs.append(hop_cdf)
        if not hop_cdfs:
            return True
        expected_ready_s, _ = joint_max_mean_and_quantile(hop_cdfs, 0.9)
        return bool(expected_ready_s <= float(deadline_s) and expected_ready_s < min_life_target)

    def _is_exempt_proactive_route(self, flow: Flow, target: Path | None, attempts: dict) -> bool:
        """统一判定在服流的新路径切换是否豁免训练塑形罚项（供 _try_action 与 _execute_ordered 共用）。"""
        if not self._is_necessary_proactive_switch(flow):
            return False
        if (
            self.config.retarget_charge_viable_target
            and flow.target_path is not None
            and target is not None
            and any(e in attempts for e in target)
        ):
            service_min_life = min(
                (self.geometry.lifetime(e, self.time, self.config.lookahead) for e in flow.service_path),
                default=0.0,
            )
            if self._is_target_viable_on_time(flow, service_min_life):
                return False
        return True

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
        is_necessary = self._is_exempt_proactive_route(flow, path, attempts)
        if flow.service_path is not None and path != flow.service_path:
            if not is_necessary:
                self._unnecessary_switches += 1
                if hasattr(self, "_step_flow_switches"):
                    self._step_flow_switches[fid] += 1
            self._count("switches")
        exempt_pat = bool(self.config.pat_shaping_exempt_proactive and is_necessary)
        flow.service_path = service
        flow.target_path = path
        self._cleanup()
        for edge, (duration, success) in attempts.items():
            if not exempt_pat:
                self._non_exempt_pat_starts += 1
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
                comp_dur = self.time - flow.arrival_time
                self.completion_time_sum += comp_dur
                # 按业务额定速率区分大象流 (>=1.5 Mbps) 与老鼠流 (<1.5 Mbps) 完成耗时
                if flow.rate >= 1_500_000.0:
                    self.elephant_completion_times.append(comp_dur)
                else:
                    self.mice_completion_times.append(comp_dur)
                pair = self._pair_record(flow)
                pair['completions'] += 1
                pair['completion_time_sum'] += comp_dur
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
                eff_rate = self.path_effective_rate(flow, flow.service_path)
                old_rem_tx = flow.remaining_data / max(eff_rate, 1e-6)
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

    def _integrate(
        self,
        duration: float,
        integrals: dict[str, float],
        flow_costs: dict[int, float] | None = None,
    ) -> None:
        """在没有离散事件的开区间内推进数据/PAT，并积分服务成本。

        内置 ContactPlan 距离分段常数，传播时延积分精确。自定义连续变化的
        distance 接口时采用区间中点求积，若要求更高精度需增加几何积分事件。
        当传入 flow_costs 时，同步按全局成本权重累加每条流在本子区间的加权物理成本。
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
        weights = self.config.weights
        for flow in self.flows.values():
            if flow.service_path:
                latency = sum(self.geometry.distance(e, midpoint) for e in flow.service_path) / self.config.light_speed
                self.propagation_seconds_integral += duration * latency
                latency += len(flow.service_path) * self.config.relay_processing_s
                lat_unit = duration * latency / self.config.latency_reference
                integrals["latency"] += lat_unit
                if flow_costs is not None and duration > 0:
                    flow_costs[flow.id] = flow_costs.get(flow.id, 0.0) + lat_unit * weights.latency
                self.service_seconds += duration
                self.latency_seconds_integral += duration * latency
                eff_rate = self.path_effective_rate(flow, flow.service_path)
                # 用事件时长判断恰好完成，避免大 bit 数与浮点时间相乘后
                # 留下极小残量，导致下一完成事件舍入回当前时刻而陷入死循环。
                # 这里仅容许 1e-10 秒的数值误差，不是把任务提前一整步结束。
                completes = math.isclose(flow.remaining_data / eff_rate, duration,
                                         rel_tol=1e-12, abs_tol=1e-10)
                delivered = flow.remaining_data if completes else min(flow.remaining_data, eff_rate * duration)
                flow.remaining_data = max(0.0, flow.remaining_data - delivered)
                self.delivered_data += delivered
                if duration > 0.0:
                    self.effective_rate_seconds_integral += eff_rate * duration
                    self.active_tx_flow_seconds += duration
            elif flow.ever_served:
                integrals["interruption"] += duration
                self.interruption_seconds += duration
                if flow_costs is not None and duration > 0:
                    flow_costs[flow.id] = flow_costs.get(flow.id, 0.0) + duration * weights.interruption
            else:
                integrals["waiting"] += duration
                self.waiting_seconds += duration
                self.flow_waiting_seconds[flow.id] += duration
                if flow_costs is not None and duration > 0:
                    flow_costs[flow.id] = flow_costs.get(flow.id, 0.0) + duration * weights.waiting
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
        occupied_terminals: dict[tuple[int, int], Edge] | None = None,
        available_map: dict[Edge, bool] | None = None,
        mutate_in_place: bool = False,
        old_edges: set[Edge] | None = None,
    ) -> tuple[
        bool,
        bool,
        Path | None,
        Path | None,
        dict[Edge, int] | None,
        dict[tuple[int, int], Edge] | None,
    ]:
        """增量物理合法性核验：O(|added|) 终端反查，彻底消除全网 occupied_slots 线性扫描。"""
        if action.kind == ActionKind.KEEP:
            return True, True, flow.service_path, flow.target_path, None, None
        if action.kind == ActionKind.CANCEL and flow.target_path is not None:
            service, target = flow.service_path, None
        elif action.kind == ActionKind.ROUTE and self._valid_path(
            flow, action.path, available_map=available_map
        ):
            if action.path == flow.target_path or (
                action.path == flow.service_path and flow.target_path is None
            ):
                return True, True, flow.service_path, flow.target_path, None, None
            service = flow.service_path if switch_protocol == "make_before_break" else None
            target = action.path
        else:
            return False, False, None, None, None, None

        # 按当前流引用的差集校验并增量维护槽位与终端映射；新旧路径重合时依旧只占一槽。
        if old_edges is None:
            old_edges = set((flow.service_path or ()) + (flow.target_path or ()))
        new_edges = set(service).union(target) if (service and target) else set(service or target or ())
        added = [edge for edge in new_edges if edge not in old_edges]
        term_index = (
            occupied_terminals
            if occupied_terminals is not None
            else self._build_terminal_index(occupied_slots)
        )

        if added:
            if channel_slots is not None:
                for edge in added:
                    if occupied_slots.get(edge, 0) >= channel_slots:
                        return False, False, None, None, None, None
            # 若新增多条边，需检查新增边之间是否互争同一物理终端（Edge 保证自身两端 i<j 必不重合）
            added_terms: set[tuple[int, int]] | None = set() if len(added) > 1 else None
            for edge in added:
                t0 = (edge.i, edge.k)
                t1 = (edge.j, edge.m)
                if added_terms is not None:
                    if t0 in added_terms or t1 in added_terms:
                        return False, False, None, None, None, None
                    added_terms.add(t0)
                    added_terms.add(t1)
                # O(1) 查询物理终端当前唯一占用边：允许同边复用；若为异边，仅当该流是其唯一占有者且会释放时合法
                owner0 = term_index.get(t0)
                if owner0 is not None and owner0 != edge:
                    if owner0 not in old_edges or owner0 in new_edges or occupied_slots.get(owner0, 0) > 1:
                        return False, False, None, None, None, None
                owner1 = term_index.get(t1)
                if owner1 is not None and owner1 != edge:
                    if owner1 not in old_edges or owner1 in new_edges or occupied_slots.get(owner1, 0) > 1:
                        return False, False, None, None, None, None

        if not need_slots:
            return True, False, service, target, None, None

        removed = old_edges - new_edges
        if mutate_in_place:
            slots = occupied_slots  # type: ignore[assignment]
            terms = term_index
        else:
            slots = dict(occupied_slots)
            terms = dict(term_index)
        # 必须先释放 removed 再写入 added，保证单流 BBM 释放原边后立即被新边接管同一终端时不误删索引
        for edge in removed:
            cnt = slots.get(edge, 0) - 1
            if cnt <= 0:
                slots.pop(edge, None)
                t0 = (edge.i, edge.k)
                t1 = (edge.j, edge.m)
                if terms.get(t0) == edge:
                    del terms[t0]
                if terms.get(t1) == edge:
                    del terms[t1]
            else:
                slots[edge] = cnt
        for edge in added:
            prev = slots.get(edge, 0)
            slots[edge] = prev + 1
            if prev == 0:
                terms[(edge.i, edge.k)] = edge
                terms[(edge.j, edge.m)] = edge
        return True, False, service, target, slots, terms

    def can_preview_action(self, snapshot: Snapshot, fid: int, action: Action) -> bool:
        """轻量物理可行性核验：增量校验几何、O(1) 终端反查与槽位上限，不拷贝链路与槽位表。"""
        avail_map = snapshot.available if snapshot.time == self.time else None
        valid, _, _, _, _, _ = self._validate_preview_action(
            snapshot.flows[fid],
            snapshot.occupied_slots,
            snapshot.switch_protocol,
            snapshot.channel_slots,
            action,
            need_slots=False,
            occupied_terminals=snapshot.occupied_terminals,
            available_map=avail_map,
        )
        return valid

    def can_preview_actions(
        self, snapshot: Snapshot, fid: int, actions: Sequence[Action]
    ) -> list[bool]:
        """单流全候选动作批量掩码核验：扁平内联循环，免去逐候选函数调用与集合构造开销。"""
        if not actions:
            return []
        flow = snapshot.flows[fid]
        occupied_slots = snapshot.occupied_slots
        term_index = (
            snapshot.occupied_terminals
            if snapshot.occupied_terminals is not None
            else self._build_terminal_index(occupied_slots)
        )
        mbb = snapshot.switch_protocol == "make_before_break"
        channel_slots = snapshot.channel_slots
        avail_map = snapshot.available if snapshot.time == self.time else None
        service_path = flow.service_path
        target_path = flow.target_path
        old_edges = set((service_path or ()) + (target_path or ()))
        service_set = set(service_path) if (mbb and service_path) else ()
        has_removable = (not mbb and bool(old_edges)) or (target_path is not None)
        valid_path = self._valid_path

        results: list[bool] = []
        append = results.append
        for action in actions:
            kind = action.kind
            if kind == ActionKind.KEEP:
                append(True)
                continue
            if kind == ActionKind.CANCEL:
                append(target_path is not None)
                continue
            if kind != ActionKind.ROUTE:
                append(False)
                continue
            path = action.path
            if not valid_path(flow, path, available_map=avail_map):
                append(False)
                continue
            if path == target_path or (path == service_path and target_path is None):
                append(True)
                continue
            assert path is not None
            # 新旧边重合不增占槽位；由于 service 必为 old_edges 子集，所有新增边均来自 path
            added_terms: set[tuple[int, int]] = set()
            ok = True
            for edge in path:
                if edge in old_edges:
                    continue
                if channel_slots is not None and occupied_slots.get(edge, 0) >= channel_slots:
                    ok = False
                    break
                t0 = (edge.i, edge.k)
                t1 = (edge.j, edge.m)
                if t0 in added_terms or t1 in added_terms:
                    ok = False
                    break
                added_terms.add(t0)
                added_terms.add(t1)
                owner0 = term_index.get(t0)
                if owner0 is not None and owner0 != edge:
                    if (
                        not has_removable
                        or owner0 not in old_edges
                        or owner0 in service_set
                        or owner0 in path
                        or occupied_slots.get(owner0, 0) > 1
                    ):
                        ok = False
                        break
                owner1 = term_index.get(t1)
                if owner1 is not None and owner1 != edge:
                    if (
                        not has_removable
                        or owner1 not in old_edges
                        or owner1 in service_set
                        or owner1 in path
                        or occupied_slots.get(owner1, 0) > 1
                    ):
                        ok = False
                        break
            append(ok)
        return results

    def preview_action(self, snapshot: Snapshot, fid: int, action: Action) -> Snapshot | None:
        """在独立轮内快照核验单流动作；保留旧服务引用且不抽样 PAT。"""
        flow = snapshot.flows[fid]
        avail_map = snapshot.available if snapshot.time == self.time else None
        valid, unchanged, service, target, slots, terms = self._validate_preview_action(
            flow,
            snapshot.occupied_slots,
            snapshot.switch_protocol,
            snapshot.channel_slots,
            action,
            occupied_terminals=snapshot.occupied_terminals,
            available_map=avail_map,
            mutate_in_place=False,
        )
        if not valid:
            return None
        if unchanged:
            return snapshot
        assert slots is not None and terms is not None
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
            snapshot,
            flows=flows,
            links=links,
            occupied_slots=slots,
            occupied_terminals=terms,
            active_slots=dict(active),
        )

    def _execute_ordered(self, actions, order) -> None:
        """按采样顺序核验全批；基于单一可变槽位与终端反查表原地增量演进，零字典拷贝。"""
        if len(order) != len(self.flows) or set(order) != self.flows.keys() or actions.keys() != set(order):
            raise ValueError("轮内顺序与动作须完整覆盖当轮所有流")
        slots: dict[Edge, int] = dict(self._slot_counts())
        terms = self._build_terminal_index(slots)
        planned_paths: dict[int, tuple[Path | None, Path | None]] = {}
        for fid in order:
            flow = self.flows[fid]
            valid, _, service, target, _, _ = self._validate_preview_action(
                flow,
                slots,
                self.config.switch_protocol,
                self.channel_slots,
                actions[fid],
                need_slots=True,
                occupied_terminals=terms,
                mutate_in_place=True,
            )
            if not valid:
                raise ValueError(f"流 {fid} 的逐流动作违反物理掩码")
            planned_paths[fid] = (service, target)
        attempts = {
            edge: self._sample_attempt(edge)
            for edge in sorted(slots)
            if self.links[edge].status == LinkStatus.OFF
        }
        proactive_exempt_edges: set[Edge] = set()
        for fid, old in self.flows.items():
            service, target = planned_paths[fid]
            is_proactive_route = False
            if (
                actions[fid].kind == ActionKind.ROUTE
                and old.service_path is not None
                and target != old.target_path
                and target != old.service_path
            ):
                if not self._is_exempt_proactive_route(old, target, attempts):
                    self._unnecessary_switches += 1
                    if hasattr(self, "_step_flow_switches"):
                        self._step_flow_switches[fid] += 1
                else:
                    is_proactive_route = True
                self._count("switches")
            if self.config.pat_shaping_exempt_proactive and is_proactive_route and target is not None:
                # 若临期必要预切换使用了冷建链边，则对该边本次 PAT 启动豁免训练期塑形罚项
                for e in target:
                    if e in attempts:
                        proactive_exempt_edges.add(e)
            old.service_path, old.target_path = service, target
        self._cleanup()
        for edge, (duration, success) in attempts.items():
            if not (self.config.pat_shaping_exempt_proactive and edge in proactive_exempt_edges):
                self._non_exempt_pat_starts += 1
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
        self._non_exempt_pat_starts = 0
        self._step_flow_switches = Counter()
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
        scale = 1.0 if event_mode else self.config.delta_t
        inv_scale = 1.0 / scale
        step_flow_costs: dict[int, float] = defaultdict(float)
        step_flow_disc_costs: dict[int, float] = defaultdict(float)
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
            times.extend(
                self.time + f.remaining_data / max(self.path_effective_rate(f, f.service_path), 1e-6)
                for f in self.flows.values()
                if f.service_path
            )
            next_time = min(times)
            duration = next_time - self.time
            before = integrals.copy() if discount_rate is not None else None
            sub_flow_costs: dict[int, float] = {}
            self._integrate(duration, integrals, sub_flow_costs)
            if duration > 0 and sub_flow_costs:
                for fid, c in sub_flow_costs.items():
                    step_flow_costs[fid] += c * inv_scale
            if before is not None and duration > 0:
                # 在事件区间使用与服务积分同一中点成本率；分段常数时所得折扣积分精确。
                x = discount_rate * duration
                factor = math.exp(-discount_rate * (self.time - start)) * (-math.expm1(-x) / x if x else 1.0)
                discounted_cost += factor * sum(
                    (integrals[name] - before[name]) * getattr(self.config.weights, name)
                    for name in integrals
                )
                for fid, c in sub_flow_costs.items():
                    step_flow_disc_costs[fid] += factor * c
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
        components = {name: value / scale * getattr(weights, name) for name, value in integrals.items()}
        for name, event in (("rejection", "rejections"), ("switch", "switches"), ("pat_start", "pat_starts"), ("invalid", "invalid")):
            if name == "switch" and self.config.switch_shaping_exempt_proactive_s is not None:
                count = self._unnecessary_switches
            elif (
                name == "pat_start"
                and self.config.pat_shaping_exempt_proactive
                and self.config.switch_shaping_exempt_proactive_s is not None
            ):
                count = self._non_exempt_pat_starts
            else:
                count = self._events[event]
            components[name] = getattr(weights, name) * count
            discounted_cost += components[name]
        if weights.switch != 0.0 and self._step_flow_switches:
            for fid, cnt in self._step_flow_switches.items():
                sw_cost = weights.switch * cnt
                step_flow_costs[fid] += sw_cost
                if discount_rate is not None:
                    step_flow_disc_costs[fid] += sw_cost
        cost = sum(components.values())
        self.total_cost += cost
        self.assert_invariants()
        return StepResult(self.observe(), -cost, cost, components, self._events.copy(),
                          duration_s=self.time - start, decision_triggers=triggers,
                          discounted_reward=-discounted_cost if discount_rate is not None else None,
                          flow_costs=dict(step_flow_costs),
                          flow_discounted_rewards=({fid: -c for fid, c in step_flow_disc_costs.items()}
                                                   if discount_rate is not None else None))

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
                self.time + f.remaining_data / max(self.path_effective_rate(f, f.service_path), 1e-6)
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
            "mean_effective_rate_bps": (
                self.effective_rate_seconds_integral / self.active_tx_flow_seconds
                if self.active_tx_flow_seconds > 0.0
                else None
            ),
            "elephant_completions": len(self.elephant_completion_times),
            "mice_completions": len(self.mice_completion_times),
            "elephant_mean_completion_seconds": (
                sum(self.elephant_completion_times) / len(self.elephant_completion_times)
                if self.elephant_completion_times
                else None
            ),
            "mice_mean_completion_seconds": (
                sum(self.mice_completion_times) / len(self.mice_completion_times)
                if self.mice_completion_times
                else None
            ),
            'per_pair': per_pair,
        }
