"""用 BTRDR 的 max–sum 分数生成固定预算的绑定物理路径。"""

from dataclasses import replace
import math

from .baseline_search import _ranked_routes, setup_seconds
from leo_routing.core.models import LinkStatus, Snapshot


def btrdr_candidate_snapshot(snapshot: Snapshot, *, processing_s: float = 0.0,
                             capture_probabilities=None) -> Snapshot:
    """从轮首状态生成每流前八条新路径，保留潜在跨流竞争路径。

    分数以秒计，建链、风险、寿命系数分别取 1、1 秒和 1 平方秒。
    可选捕获概率是策略可观测的一轮统计值，不可由真实 PAT 样本推断。
    当前事件原型仅提供名义 PAT 时，使用零风险项，寿命与建链项照常计入。
    """
    if not snapshot.flows:
        return replace(snapshot, candidates={})
    costs = {}
    for edge, state in snapshot.links.items():
        if not snapshot.available.get(edge, False):
            continue
        lifetime = snapshot.future_lifetime.get(edge, 0.0)
        if lifetime <= 0:
            continue
        probability = (1.0 if state.status == LinkStatus.ACTIVE or capture_probabilities is None
                       else capture_probabilities[edge])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("BTRDR 捕获概率须位于 [0, 1]")
        if probability == 0:
            continue
        distance = snapshot.distance_m[edge]
        costs[edge] = (distance / snapshot.light_speed + processing_s - math.log(probability),
                       setup_seconds(snapshot, edge) + 1.0 / lifetime)
    candidates = {}
    cache = {}
    for fid, flow in snapshot.flows.items():
        # KEEP 已表达在服与在建安排，多枚举至多两条可补足过滤造成的缺口。
        existing = frozenset(path for path in (flow.service_path, flow.target_path) if path)
        key = flow.source, flow.destination, existing
        if key not in cache:
            paths = _ranked_routes(snapshot, flow.source, flow.destination,
                                   limit=8 + len(existing), edge_costs=costs)
            cache[key] = [path for path in paths if path not in existing][:8]
        candidates[fid] = list(cache[key])
    return replace(snapshot, candidates=candidates)
