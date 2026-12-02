"""核心层 BTRDR 混合 max–sum 候选路径生成与路径级就绪特征计算。

本模块属于 core 层，为基线策略与异构图学习策略共同提供统一的候选路径池（Top-8）
与窗口就绪概率计算（式(13)–(14)），从而消除 learning 反向依赖 baseline 的耦合。
"""

from __future__ import annotations

from dataclasses import replace
import math

from leo_routing.baseline.baseline_search import _build_btrdr_adjacency, _ranked_routes, setup_seconds
from leo_routing.core.models import LinkStatus, Path, Snapshot
from leo_routing.core.pat import ConditionalRemCDF, joint_max_mean_and_quantile


def btrdr_candidate_snapshot(
    snapshot: Snapshot,
    *,
    processing_s: float | None = None,
    capture_probabilities=None,
    max_paths: int = 8,
    use_lookahead: bool = True,
    max_hops: int | None = None,
    fast_mode: bool | None = None,
) -> Snapshot:
    """从轮首状态生成每流前 max_paths 条新路径，保留潜在跨流竞争路径。

    优先读取 snapshot.relay_processing_s（当 processing_s 为 None 时）以及
    snapshot.pat_descriptors 中的可观测一轮捕获概率与条件期望建链时长；
    当尚未提供 FOU 描述符时，自动退化为名义 PAT 与零捕获风险惩罚。
    当 use_lookahead=False（用于 E5b 星历前瞻消融）时，完全屏蔽 future_lifetime，
    仅依据当前可用性与当前建链进度排序生成候选池；千星巨型图（links > 500）
    自动复用预构邻接表并启用快速支配裁剪，显著压缩搜索耗时。
    """
    if not snapshot.flows:
        return replace(snapshot, candidates={})
    proc_s = snapshot.relay_processing_s if processing_s is None else processing_s
    use_fast = (len(snapshot.links) > 500) if fast_mode is None else fast_mode
    eff_max_hops = max_hops if max_hops is not None else (24 if use_fast else None)
    costs = {}
    for edge, state in snapshot.links.items():
        if not snapshot.available.get(edge, False):
            continue
        lifetime = snapshot.future_lifetime.get(edge, 0.0) if use_lookahead else None
        if lifetime is not None and lifetime <= 0:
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
                setup_s = desc.conditional_rem_cdf(age).mean()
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
        stability_penalty = (1.0 / lifetime) if lifetime is not None else 0.0
        costs[edge] = (
            distance / snapshot.light_speed + proc_s - math.log(probability),
            setup_s + stability_penalty,
        )
    shared_adj = _build_btrdr_adjacency(snapshot, costs)
    candidates = {}
    cache = {}
    for fid, flow in snapshot.flows.items():
        # KEEP 已表达在服与在建安排，多枚举出若干条以补足过滤造成的缺口。
        existing = frozenset(path for path in (flow.service_path, flow.target_path) if path)
        if use_fast:
            sd_key = (flow.source, flow.destination)
            if sd_key not in cache:
                cache[sd_key] = _ranked_routes(
                    snapshot,
                    flow.source,
                    flow.destination,
                    limit=max_paths + 2,
                    edge_costs=costs,
                    max_hops=eff_max_hops,
                    precomputed_adjacency=shared_adj,
                    fast_dominance=True,
                    max_expansions=6000,
                )
            candidates[fid] = [path for path in cache[sd_key] if path not in existing][:max_paths]
        else:
            key = flow.source, flow.destination, existing
            if key not in cache:
                paths = _ranked_routes(
                    snapshot,
                    flow.source,
                    flow.destination,
                    limit=max_paths + len(existing),
                    edge_costs=costs,
                    max_hops=eff_max_hops,
                    precomputed_adjacency=shared_adj,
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
    hop_cdfs: list[ConditionalRemCDF] = []
    for edge in path:
        state = snapshot.links[edge]
        if state.status == LinkStatus.ACTIVE:
            continue
        desc = snapshot.pat_descriptors.get(edge)
        age = snapshot.pat_elapsed_s.get(edge, 0.0) if state.status == LinkStatus.PAT else 0.0
        if desc is not None:
            hop_cdf = desc.conditional_rem_cdf(age)
            prob_e = hop_cdf.window_ready_prob(window_s)
        else:
            # 确定性或名义 PAT 模式下的等价就绪判断。
            rem_e = (
                state.remaining_pat
                if state.status == LinkStatus.PAT
                else snapshot.pat_duration_s.get(edge, 0.0)
            )
            hop_cdf = ConditionalRemCDF.deterministic(rem_e)
            prob_e = 1.0 if (not use_lookahead or hop_cdf.point_rem < window_s) else 0.0
        ready_prob *= prob_e if use_lookahead else 1.0
        hop_cdfs.append(hop_cdf)
    # 多跳并行建链：必须依据各非激活跳的条件联合 CDF 乘积 F_P(t) = prod_e F_e(t)
    # 精确求路径最大就绪时长 T_P^ready = max_e T_e^rem 的条件期望与 P90 分位数，
    # 而非对逐跳期望或逐跳 P90 直接取最大值。
    expected_ready, p90_ready = joint_max_mean_and_quantile(hop_cdfs, 0.9)
    return {
        "min_lifetime_s": min_lifetime if use_lookahead else 0.0,
        "ready_prob": ready_prob if use_lookahead else 0.0,
        "expected_ready_s": expected_ready,
        "p90_ready_s": p90_ready,
    }


def path_node_sequence(source: int, path: Path) -> tuple[int, ...]:
    """沿有序无向物理边序列还原从源节点到宿节点的卫星/地面站节点序列。"""
    nodes = [source]
    cur = source
    for edge in path:
        if cur == edge.i:
            cur = edge.j
        elif cur == edge.j:
            cur = edge.i
        else:
            raise ValueError(f"路径边 {edge} 与当前节点 {cur} 不相连")
        nodes.append(cur)
    return tuple(nodes)


def candidate_pool_diagnostics(snapshot: Snapshot) -> dict:
    """统计当前快照下每条活跃流的候选条数与不同卫星节点序列多样性指标。"""
    per_flow: dict[int, dict[str, int]] = {}
    cand_counts: list[int] = []
    seq_counts: list[int] = []
    for fid, flow in sorted(snapshot.flows.items()):
        paths = snapshot.candidates.get(fid, ())
        seqs = {path_node_sequence(flow.source, path) for path in paths if path}
        n_cand = len(paths)
        n_seq = len(seqs)
        per_flow[fid] = {
            "candidate_count": n_cand,
            "distinct_node_sequences": n_seq,
        }
        cand_counts.append(n_cand)
        seq_counts.append(n_seq)
    total_cand = sum(cand_counts)
    total_seq = sum(seq_counts)
    n_flows = len(per_flow)
    return {
        "flow_count": n_flows,
        "mean_candidates_per_flow": (total_cand / n_flows) if n_flows > 0 else 0.0,
        "mean_distinct_node_sequences": (total_seq / n_flows) if n_flows > 0 else 0.0,
        "min_distinct_node_sequences": min(seq_counts) if seq_counts else 0,
        "diversity_ratio": (total_seq / total_cand) if total_cand > 0 else 0.0,
        "per_flow": per_flow,
    }
