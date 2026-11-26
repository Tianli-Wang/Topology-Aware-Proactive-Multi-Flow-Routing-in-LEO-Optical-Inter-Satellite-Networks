"""用于检验闭环与未来实验对照的轻量启发式策略。

所有流均基于传入的同一个 Snapshot 生成请求，策略不在环境内部偷看
未来业务到达，也不修改执行状态；跨流资源竞争由环境统一仲裁。
"""

from copy import deepcopy
from dataclasses import dataclass
import math

from leo_routing.core.models import Action, LinkStatus, Path, Snapshot
from leo_routing.core.shortest_path import shortest_distance_path
from leo_routing.baseline.baseline_search import path_metrics, route_score, setup_seconds, weighted_route


class ShortestPathPolicy:
    """按当前全图传播距离重算最短路，不使用未来几何预测。

    正在 PAT 的目标持续保持，避免每步重选导致永远建不完；已服务流
    在下一决策时刻重新比较路径。等长时保留当前服务路，减少任意平局
    导致的切换。PAT 和终端竞争仍进入同一环境的成本与执行约束。
    """

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        import math

        actions = {}
        cache = {}
        for fid, flow in sorted(snapshot.flows.items()):
            if flow.target_path:
                actions[fid] = Action.keep()
                continue
            
            pair = flow.source, flow.destination

            if pair not in cache:
                cache[pair] = shortest_distance_path(snapshot, *pair)
            path = cache[pair]

            if path is None or path == flow.service_path:
                actions[fid] = Action.keep()
                continue

            if flow.service_path:
                old_distance = sum(snapshot.distance_m[e] for e in flow.service_path)
                new_distance = sum(snapshot.distance_m[e] for e in path)
                if math.isclose(old_distance, new_distance, rel_tol=1e-12, abs_tol=1e-6):
                    actions[fid] = Action.keep()
                    continue
            actions[fid] = Action.route(path)
        return actions


class KeepShortestPolicy:
    """有服务或待建目标便保持，否则请求最少跳候选（不是最小传播时延）。"""

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        """候选集合按跳数生成；无可用候选时 KEEP 表示继续等待。"""
        result: dict[int, Action] = {}
        for fid, flow in sorted(snapshot.flows.items()):
            paths = snapshot.candidates.get(fid, [])
            if flow.service_path or flow.target_path or not paths:
                result[fid] = Action.keep()
            else:
                result[fid] = Action.route(min(paths, key=lambda path: (len(path), path)))
        return result


class PersistentShortestPolicy:
    """ILPR式适配：有效服务路一直保持，失效后才按传播最短重新接入。"""

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        cache, result = {}, {}
        for fid, flow in sorted(snapshot.flows.items()):
            if flow.service_path or flow.target_path:
                result[fid] = Action.keep()
                continue
            pair = flow.source, flow.destination
            if pair not in cache:
                cache[pair] = shortest_distance_path(snapshot, *pair)
            result[fid] = Action.route(cache[pair]) if cache[pair] else Action.keep()
        return result


@dataclass
class DelayBoundedPolicy:
    """DBR-style适配：当前传播时延不超过 stretch×当前最短路便保留。

    相对最短路门限是本项目明确选择的适配规则，不冒充原DBR全文公式。
    PAT目标持续保留，不把短轨迹截取或数据完成当成路由重置事件。
    """

    delay_stretch: float = 1.2

    def __post_init__(self):
        if not math.isfinite(self.delay_stretch) or self.delay_stretch < 1:
            raise ValueError('delay_stretch 必须为不小于1的有限数')

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        cache, result = {}, {}
        for fid, flow in sorted(snapshot.flows.items()):
            if flow.target_path:
                result[fid] = Action.keep()
                continue
            pair = flow.source, flow.destination
            if pair not in cache:
                cache[pair] = shortest_distance_path(snapshot, *pair)
            path = cache[pair]
            if path is None or path == flow.service_path:
                result[fid] = Action.keep()
                continue
            shortest = sum(snapshot.distance_m[e] for e in path)
            current = sum(snapshot.distance_m[e] for e in flow.service_path or ())
            keep = bool(flow.service_path) and current <= self.delay_stretch * shortest + 1e-6
            result[fid] = Action.keep() if keep else Action.route(path)
        return result


@dataclass
class PATAwarePolicy:
    """仅用当前状态的自定义贪心：传播时延＋并行PAT瓶颈＋真实新边数。

    这是透明的工程对照，不是全网平均成本最优解，也不是严格ISASR复现。
    只有代理分数改善超过 switch_margin_s 才换路；新业务无路便等待。
    """

    setup_weight: float = 1.0
    new_link_penalty_s: float = .01
    switch_margin_s: float = .001

    def __post_init__(self):
        for name in ('setup_weight', 'new_link_penalty_s', 'switch_margin_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} 必须为非负有限数')

    def _find(self, snapshot, flow, allowed_edges=None):
        return weighted_route(snapshot, flow.source, flow.destination, self.setup_weight,
                              self.new_link_penalty_s, allowed_edges=allowed_edges)

    def _score(self, snapshot, path):
        return route_score(snapshot, path, self.setup_weight, self.new_link_penalty_s)

    def _should_switch(self, snapshot, flow, path):
        return self._score(snapshot, path) + self.switch_margin_s < self._score(snapshot, flow.service_path)

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        cache, result = {}, {}
        for fid, flow in sorted(snapshot.flows.items()):
            if flow.target_path:
                result[fid] = Action.keep()
                continue
            # 几何预测子类会针对本任务剩余数据/旧路径加门限，不能跨流缓存。
            key = (flow.source, flow.destination) if type(self) is PATAwarePolicy else fid
            if key not in cache:
                cache[key] = self._find(snapshot, flow)
            path = cache[key]
            if not path or path == flow.service_path:
                result[fid] = Action.keep()
            elif not flow.service_path or self._should_switch(snapshot, flow, path):
                result[fid] = Action.route(path)
            else:
                result[fid] = Action.keep()
        return result


@dataclass
class GeometryAwarePolicy(PATAwarePolicy):
    """预测启发式：PAT感知代价＋几何稳定性项，并排除来不及建成的路。

    当前路即将失效时，允许主动迁移到寿命更长的路径；若剩余数据可在
    当前路失效前交完，则不单因寿命触发迁移。它不求解差分价值，不能
    被称为Markdown式(20)的解析实现或旧STARM的新名字。
    """

    stability_weight_s: float = .01
    safety_margin_s: float = 1.0
    trigger_s: float = 5.0
    lifetime_gain_s: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        for name in ('stability_weight_s', 'safety_margin_s', 'trigger_s', 'lifetime_gain_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} 必须为非负有限数')

    def _expiring(self, snapshot, flow):
        if not flow.service_path:
            return False
        lifetime = min(snapshot.future_lifetime[e] for e in flow.service_path)
        return lifetime <= self.trigger_s and flow.remaining_data / flow.rate > lifetime

    def _find(self, snapshot, flow, allowed_edges=None):
        options = dict(setup_weight=self.setup_weight, new_link_penalty_s=self.new_link_penalty_s,
                       stability_weight_s=self.stability_weight_s, safety_margin_s=self.safety_margin_s,
                       allowed_edges=allowed_edges)
        if self._expiring(snapshot, flow):
            lifetime = min(snapshot.future_lifetime[e] for e in flow.service_path)
            proactive = weighted_route(snapshot, flow.source, flow.destination,
                                       minimum_lifetime_s=lifetime + self.lifetime_gain_s, **options)
            if proactive:
                return proactive
        return weighted_route(snapshot, flow.source, flow.destination, **options)

    def _score(self, snapshot, path):
        return route_score(snapshot, path, self.setup_weight, self.new_link_penalty_s, self.stability_weight_s)

    def _should_switch(self, snapshot, flow, path):
        old_l = min(snapshot.future_lifetime[e] for e in flow.service_path)
        new_l = min(snapshot.future_lifetime[e] for e in path)
        proactive = self._expiring(snapshot, flow) and new_l > old_l + self.lifetime_gain_s
        return proactive or super()._should_switch(snapshot, flow, path)


@dataclass
class CentralizedGreedyPolicy(PATAwarePolicy):
    """按ID优先的集中联合贪心，显式预留资源以区别于独立逐流请求。

    在快照副本上规划整个动作向量，不让执行环境偷偷修路。先前规划
    的PAT边可被后续流共享；只有被批准的新物理边才需启动一次PAT。
    本控制器是自定义协调对照，不读取未来几何寿命或实际业务到达。
    """

    @staticmethod
    def _required(snapshot, omit=None, keep_service=False):
        edges = set()
        for fid, flow in snapshot.flows.items():
            if fid == omit:
                if keep_service:
                    edges.update(flow.service_path or ())
            else:
                edges.update(flow.service_path or ())
                edges.update(flow.target_path or ())
        return edges

    def _allowed(self, snapshot, fid):
        required = self._required(snapshot, fid, snapshot.switch_protocol == 'make_before_break')
        owners = {t: e for e in required for t in e.endpoints}
        return {e for e in snapshot.links if snapshot.available.get(e, False)
                and all(t not in owners or owners[t] == e for t in e.endpoints)}

    def _reserve(self, snapshot, fid, path):
        """仅更新虚拟物理状态；不推进时间、不消耗业务随机数、不改真实环境。"""
        flow = snapshot.flows[fid]
        if snapshot.switch_protocol == 'break_before_make':
            flow.service_path = None
        flow.target_path = path
        for edge in path:
            state = snapshot.links[edge]
            if state.status == LinkStatus.OFF:
                state.remaining_pat = setup_seconds(snapshot, edge)
                state.status = LinkStatus.PAT if state.remaining_pat else LinkStatus.ACTIVE
        if all(snapshot.links[e].status == LinkStatus.ACTIVE for e in path):
            flow.service_path, flow.target_path = path, None
        required = self._required(snapshot)
        for e, state in snapshot.links.items():
            if e not in required:
                state.status, state.remaining_pat = LinkStatus.OFF, 0.

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        virtual, result = deepcopy(snapshot), {}
        for fid, flow in sorted(virtual.flows.items()):
            if flow.target_path:
                result[fid] = Action.keep()
                continue
            allowed = self._allowed(virtual, fid)
            # BBM 可释放自己的旧引用，但不能释放其他流仍在使用的边。
            search = deepcopy(virtual) if virtual.switch_protocol == 'break_before_make' else virtual
            if search is not virtual:
                required = self._required(virtual, fid, False)
                for e, state in search.links.items():
                    if e not in required:
                        state.status, state.remaining_pat = LinkStatus.OFF, 0.
            path = self._find(search, flow, allowed)
            # BBM候选按释放后的资源计费，“保持”的基线仍应取释放前状态；
            # 否则会把原本ACTIVE的旧路错算成需要重新PAT，从而虚增换路收益。
            improves = (path is not None and (not flow.service_path
                        or self._score(search, path) + self.switch_margin_s < self._score(virtual, flow.service_path)))
            if path and path != flow.service_path and improves:
                result[fid] = Action.route(path)
                self._reserve(virtual, fid, path)
            else:
                result[fid] = Action.keep()
        return result


@dataclass
class ProactivePolicy:
    """考虑几何剩余寿命和建链复用的演示启发式，并非已完成的论文算法。

    当前路径即将失效且存在几何更持久的候选时尝试切换；没有建链可行性
    保证。阈值、候选评分与滞回均可供后续基线设计替换。
    """

    switch_threshold: float = 4.0
    switch_margin: float = 1.0

    @staticmethod
    def _lifetime(snapshot: Snapshot, path: Path) -> float:
        """整条路径的连续可用寿命由最早失效的一跳决定。"""
        return min((snapshot.future_lifetime[edge] for edge in path), default=0.0)

    def _score(self, snapshot: Snapshot, path: Path) -> tuple[float, int, int, Path]:
        """先偏好寿命，再偏好复用 ACTIVE/PAT 的边，最后偏好少跳。"""
        new_edges = sum(snapshot.links[e].status == LinkStatus.OFF for e in path)
        return (-self._lifetime(snapshot, path), new_edges, len(path), path)

    def select(self, snapshot: Snapshot) -> dict[int, Action]:
        """待建目标持续保留，避免每一步都取消 PAT 而永久无法完成建链。"""
        result: dict[int, Action] = {}
        for fid, flow in sorted(snapshot.flows.items()):
            paths = snapshot.candidates.get(fid, [])
            if flow.target_path or not paths:
                result[fid] = Action.keep()
                continue
            best = min(paths, key=lambda path: self._score(snapshot, path))
            if not flow.service_path:
                result[fid] = Action.route(best)
                continue
            current_life = self._lifetime(snapshot, flow.service_path)
            best_life = self._lifetime(snapshot, best)
            should_switch = (
                best != flow.service_path
                and current_life < self.switch_threshold
                and best_life > current_life + self.switch_margin
            )
            result[fid] = Action.route(best) if should_switch else Action.keep()
        return result


# 核心比较组包含六种信息/协调层次。旧演示策略保留别名，避免改写历史结果。
BASELINE_NAMES = ('shortest', 'persistent_shortest', 'delay_bounded', 'pat_aware',
                  'geometry_aware', 'centralized_greedy')
POLICY_REGISTRY = dict(zip(BASELINE_NAMES, (ShortestPathPolicy, PersistentShortestPolicy,
                                          DelayBoundedPolicy, PATAwarePolicy,
                                          GeometryAwarePolicy, CentralizedGreedyPolicy)))
POLICY_REGISTRY.update(keep_shortest_hops=KeepShortestPolicy, proactive=ProactivePolicy)
POLICY_REGISTRY['hybrid_pool'] = None  # 延迟导入，避免联合选择器继承带来的循环。


def make_policy(name: str, parameters: dict | None = None):
    """统一构造入口；未知名称/参数早报错，避免悄悄运行另一种基线。"""
    if name not in POLICY_REGISTRY:
        raise ValueError(f'未知基线策略：{name}')
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError('基线参数必须为字典')
    try:
        if name == 'hybrid_pool':
            from leo_routing.baseline.hybrid_policy import HybridPoolPolicy
            return HybridPoolPolicy(**(parameters or {}))
        return POLICY_REGISTRY[name](**(parameters or {}))
    except TypeError as error:
        raise ValueError(f'{name} 参数错误：{error}') from error
