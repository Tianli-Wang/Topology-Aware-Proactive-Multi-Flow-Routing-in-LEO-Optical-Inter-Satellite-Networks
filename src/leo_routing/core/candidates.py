"""核心层 BTRDR 混合 max–sum 候选路径生成与路径级就绪特征计算。

本模块属于 core 层，为基线策略与异构图学习策略共同提供统一的候选路径池（Top-8）
与窗口就绪概率计算（式(13)–(14)），从而消除 learning 反向依赖 baseline 的耦合。
"""

from __future__ import annotations

from dataclasses import replace
import math

from leo_routing.baseline.baseline_search import _ranked_routes, setup_seconds
from leo_routing.core.models import LinkStatus, Path, Snapshot


def btrdr_candidate_snapshot(
    snapshot: Snapshot,
    *,
    processing_s: float | None = None,
    capture_probabilities=None,
    max_paths: int = 8,
) -> Snapshot:
    """从轮首状态生成每流前 max_paths 条新路径，保留潜在跨流竞争路径。

    优先读取 snapshot.relay_processing_s（当 processing_s 为 None 时）以及
    snapshot.pat_descriptors 中的可观测一轮捕获概率与条件期望建链时长；
    当尚未提供 FOU 描述符时，自动退化为名义 PAT 与零捕获风险惩罚。
    """
    if not snapshot.flows:
        return replace(snapshot, candidates={})
    proc_s = snapshot.relay_processing_s if processing_s is None else processing_s
    costs = {}
    for edge, state in snapshot.links.items():
        if not snapshot.available.get(edge, False):
            continue
        lifetime = snapshot.future_lifetime.get(edge, 0.0)
        if lifetime <= 0:
            continue
        desc = snapshot.pat_descriptors.get(edge)
        if state.status == LinkStatus.ACTIVE:
            probability = 1.0
            setup_s = 0.0
        elif capture_probabilities is not None:
            probability = capture_probabilities[edge]
            setup_s = setup_seconds(snapshot, edge)
        elif desc is not None:
            probability = desc.scan_success_prob
            if state.status == LinkStatus.PAT:
                age = snapshot.pat_elapsed_s.get(edge, 0.0)
                _, setup_s, _ = desc.conditional_stats(age, lifetime)
            else:
                setup_s = desc.nominal_mean_s()
        else:
            probability = 1.0
            setup_s = setup_seconds(snapshot, edge)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("BTRDR 捕获概率须位于 [0, 1]")
        if probability == 0:
            continue
        distance = snapshot.distance_m[edge]
        costs[edge] = (
            distance / snapshot.light_speed + proc_s - math.log(probability),
            setup_s + 1.0 / lifetime,
        )
    candidates = {}
    cache = {}
    for fid, flow in snapshot.flows.items():
        # KEEP 已表达在服与在建安排，多枚举出若干条以补足过滤造成的缺口。
        existing = frozenset(path for path in (flow.service_path, flow.target_path) if path)
        key = flow.source, flow.destination, existing
        if key not in cache:
            paths = _ranked_routes(
                snapshot,
                flow.source,
                flow.destination,
                limit=max_paths + len(existing),
                edge_costs=costs,
            )
            cache[key] = [path for path in paths if path not in existing][:max_paths]
        candidates[fid] = list(cache[key])
    return replace(snapshot, candidates=candidates)


def path_readiness_features(
    snapshot: Snapshot,
    path: Path,
    *,
    use_lookahead: bool = True,
) -> dict[str, float]:
    """按式(13)–(14)计算候选路径的可见寿命、窗口联合就绪概率与条件就绪时长分布特征。

    当 use_lookahead=False（用于 E5b 星历前瞻消融）时，屏蔽未来窗口前瞻信息，
    仅保留当前可见性与可观测 PAT 进度。
    """
    if not path:
        return {
            "min_lifetime_s": 0.0,
            "ready_prob": 1.0,
            "expected_ready_s": 0.0,
            "p90_ready_s": 0.0,
        }
    min_lifetime = min(snapshot.future_lifetime.get(e, 0.0) for e in path)
    window_s = min_lifetime if use_lookahead else 0.0
    ready_prob = 1.0
    expected_ready = 0.0
    p90_ready = 0.0
    for edge in path:
        state = snapshot.links[edge]
        if state.status == LinkStatus.ACTIVE:
            continue
        desc = snapshot.pat_descriptors.get(edge)
        age = snapshot.pat_elapsed_s.get(edge, 0.0) if state.status == LinkStatus.PAT else 0.0
        if desc is not None:
            prob_e, mean_e, p90_e = desc.conditional_stats(age, window_s)
        else:
            # 确定性或名义 PAT 模式下的等价就绪判断。
            rem_e = (
                state.remaining_pat
                if state.status == LinkStatus.PAT
                else snapshot.pat_duration_s.get(edge, 0.0)
            )
            mean_e = max(0.0, rem_e)
            p90_e = mean_e
            prob_e = 1.0 if (not use_lookahead or mean_e < window_s) else 0.0
        ready_prob *= prob_e if use_lookahead else 1.0
        # 多跳并行建链：整条路径的期望/P90 就绪时长由瓶颈跳支配。
        expected_ready = max(expected_ready, mean_e)
        p90_ready = max(p90_ready, p90_e)
    return {
        "min_lifetime_s": min_lifetime if use_lookahead else 0.0,
        "ready_prob": ready_prob if use_lookahead else 0.0,
        "expected_ready_s": expected_ready,
        "p90_ready_s": p90_ready,
    }
