"""核心层 BTRDR 混合 max–sum 候选路径生成与路径级就绪特征计算。

本模块属于 core 层，为基线策略与异构图学习策略共同提供统一的候选路径池（Top-8）
与窗口就绪概率计算（式(13)–(14)），从而消除 learning 反向依赖 baseline 的耦合。
"""

from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import replace
from heapq import heappop, heappush
from itertools import count
import math
import os

from leo_routing.core.models import Edge, LinkStatus, Path, Snapshot
from leo_routing.core.pat import (
    ConditionalRemCDF,
    _pat_fast,
    has_cpp_pat,
    joint_max_mean_and_quantile,
)

try:
    import numpy as _np
    from leo_routing.core import btrdr_search as _btrdr_search_ext
except ImportError:  # pragma: no cover - 未编译 C++ 扩展时自动回退至纯 Python A*
    _np = None
    _btrdr_search_ext = None


def has_cpp_btrdr() -> bool:
    """返回当前运行时是否已成功加载 C++17 BTRDR 加速扩展。"""
    return _btrdr_search_ext is not None and _np is not None


def setup_seconds(snapshot: Snapshot, edge: Edge) -> float:
    """读取真实剩余/初始 PAT 时长；OFF 边缺失参数时立即报错。"""
    state = snapshot.links[edge]
    if state.status == LinkStatus.ACTIVE:
        return 0.0
    value = state.remaining_pat if state.status == LinkStatus.PAT else snapshot.pat_duration_s.get(edge)
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError("PAT 感知候选搜索需要每条 OFF 边的非负有限 pat_duration_s")
    return value


def _build_btrdr_adjacency(
    snapshot: Snapshot,
    edge_costs: dict[Edge, tuple[float, float]],
    *,
    use_lookahead: bool = True,
) -> dict[int, list[tuple[int, Edge, float, float, float]]]:
    """为整张快照一次性构建无向邻接表，避免对多条流重复扫描全网边表。

    当 use_lookahead=False（E5b 星历前瞻消融）时，严格不访问 snapshot.future_lifetime，
    直接以 math.inf 占位。
    """
    adjacency: dict[int, list[tuple[int, Edge, float, float, float]]] = {}
    for edge, (additive, setup) in edge_costs.items():
        if not snapshot.available.get(edge, False):
            continue
        distance = snapshot.distance_m.get(edge)
        if distance is None or not math.isfinite(distance) or distance <= 0:
            raise ValueError("可见链路必须提供正有限距离")
        lifetime = snapshot.future_lifetime.get(edge, 0.0) if use_lookahead else math.inf
        adjacency.setdefault(edge.i, []).append((edge.j, edge, additive, setup, lifetime))
        adjacency.setdefault(edge.j, []).append((edge.i, edge, additive, setup, lifetime))
    return adjacency


def _ranked_routes(
    snapshot: Snapshot,
    source: int,
    destination: int,
    setup_weight: float = 1.0,
    new_link_penalty_s: float = 0.01,
    stability_weight_s: float = 0.0,
    safety_margin_s: float | None = None,
    allowed_edges: set[Edge] | None = None,
    minimum_lifetime_s: float | None = None,
    *,
    limit: int = 1,
    edge_costs: dict[Edge, tuple[float, float]] | None = None,
    max_hops: int | None = None,
    precomputed_adjacency: dict[int, list[tuple[int, Edge, float, float, float]]] | None = None,
    fast_dominance: bool = False,
    max_expansions: int | None = None,
) -> list[Path]:
    """在完整可见图按并行瓶颈与逐跳加和的混合代价返回前 limit 条物理路径。

    普通反向 Dijkstra 的 additive 距离是可采纳下界。A* 标签同时保留
    PAT 最大值、路径最小寿命、已访问节点和终端集合，因此可正确处理 max
    瓶颈与终端互斥约束。当千星图启用 fast_dominance 时，支配表按
    (neighbor, arrival_port) 规约并施加 max_hops/max_expansions 上限。
    """
    for name, value in (
        ("setup_weight", setup_weight),
        ("new_link_penalty_s", new_link_penalty_s),
        ("stability_weight_s", stability_weight_s),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须为非负有限数")
    for value in (safety_margin_s, minimum_lifetime_s):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("寿命门限必须为非负有限数")
    if snapshot.light_speed <= 0 or snapshot.delta_t <= 0:
        raise ValueError("光速和决策间隔必须为正")
    if source == destination:
        return [()]

    if precomputed_adjacency is not None:
        adjacency = precomputed_adjacency
    else:
        adjacency = {}
        needs_geometry = stability_weight_s > 0 or safety_margin_s is not None or minimum_lifetime_s is not None
        for edge, state in sorted(snapshot.links.items()):
            if not snapshot.available.get(edge, False) or (allowed_edges is not None and edge not in allowed_edges):
                continue
            if any(n in snapshot.ground_nodes and n not in (source, destination) for n in (edge.i, edge.j)):
                continue
            distance = snapshot.distance_m.get(edge)
            if distance is None or not math.isfinite(distance) or distance <= 0:
                raise ValueError("可见链路必须提供正有限距离")
            if edge_costs is not None and edge not in edge_costs:
                continue
            setup = setup_seconds(snapshot, edge) if edge_costs is None else edge_costs[edge][1]
            lifetime = snapshot.future_lifetime.get(edge, 0.0) if needs_geometry else math.inf
            if needs_geometry and (not math.isfinite(lifetime) or lifetime < 0):
                raise ValueError("几何寿命必须为非负有限数")
            if minimum_lifetime_s is not None and lifetime <= minimum_lifetime_s:
                continue
            if safety_margin_s is not None and lifetime <= setup + safety_margin_s:
                continue
            additive = (
                distance / snapshot.light_speed
                + new_link_penalty_s * int(state.status == LinkStatus.OFF)
                + stability_weight_s * snapshot.delta_t / max(lifetime, snapshot.delta_t)
            )
            if edge_costs is not None:
                additive = edge_costs[edge][0]
            adjacency.setdefault(edge.i, []).append((edge.j, edge, additive, setup, lifetime))
            adjacency.setdefault(edge.j, []).append((edge.i, edge, additive, setup, lifetime))

    ground_nodes = snapshot.ground_nodes
    lower = {destination: 0.0}
    heap = [(0.0, destination)]
    while heap:
        value, node = heappop(heap)
        if value != lower[node]:
            continue
        # 地面站不允许作为中继点向外继续反向传播
        if node in ground_nodes and node != destination:
            continue
        for neighbor, _, additive, _, _ in adjacency.get(node, ()):
            if neighbor in ground_nodes and neighbor != source:
                continue
            trial = value + additive
            if trial < lower.get(neighbor, math.inf):
                lower[neighbor] = trial
                heappush(heap, (trial, neighbor))
    if source not in lower:
        return []
    occupied = {t: e for e, state in snapshot.links.items() if state.status != LinkStatus.OFF for t in e.endpoints}
    serial = count()
    # 元组中的 blocked 仅用于目标相等时的确定性平局，不能替代联合资源验证。
    queue = [(lower[source], 0, 0.0, next(serial), 0.0, 0.0, math.inf, source, (), frozenset((source,)), frozenset())]
    init_key = (source, None) if fast_dominance else (source, None, frozenset((source,)), 0.0, math.inf)
    label_cap = max(limit, 8) if fast_dominance else limit
    ranks = {init_key: [(0.0, 0, 0)]}
    result: list[Path] = []
    expansions = 0
    while queue:
        _, blocked, _, ticket, additive, bottleneck, lifetime, node, path, visited, terminals = heappop(queue)
        incoming = (path[-1].k if node == path[-1].i else path[-1].m) if path else None
        cur_key = (node, incoming) if fast_dominance else (node, incoming, visited, bottleneck, lifetime)
        rank_metric = (additive + setup_weight * bottleneck) if fast_dominance else additive
        if (rank_metric, blocked, ticket) not in ranks[cur_key]:
            continue
        if node == destination:
            result.append(path)
            if len(result) == limit:
                break
            continue
        if max_hops is not None and len(path) >= max_hops:
            continue
        expansions += 1
        if max_expansions is not None and expansions > max_expansions:
            break
        for neighbor, edge, weight, eta, life in adjacency.get(node, ()):
            if neighbor in ground_nodes and neighbor != destination:
                continue
            if neighbor in visited or neighbor not in lower or any(t in terminals for t in edge.endpoints):
                continue
            new_b = max(bottleneck, eta)
            new_l = min(lifetime, life)
            if safety_margin_s is not None and new_l <= new_b + safety_margin_s:
                continue
            new_add = additive + weight
            conflicts = blocked + sum(t in occupied and occupied[t] != edge for t in edge.endpoints)
            new_visited = visited | {neighbor}
            arrival_port = edge.k if neighbor == edge.i else edge.m
            key = (neighbor, arrival_port) if fast_dominance else (neighbor, arrival_port, new_visited, new_b, new_l)
            best = ranks.setdefault(key, [])
            cand_metric = (new_add + setup_weight * new_b) if fast_dominance else new_add
            if len(best) == label_cap and (cand_metric, conflicts) >= best[-1][:2]:
                continue
            ticket = next(serial)
            best.append((cand_metric, conflicts, ticket))
            best.sort()
            del best[label_cap:]
            heappush(
                queue,
                (
                    new_add + lower[neighbor] + setup_weight * new_b,
                    conflicts,
                    -new_add,
                    ticket,
                    new_add,
                    new_b,
                    new_l,
                    neighbor,
                    path + (edge,),
                    new_visited,
                    terminals | set(edge.endpoints),
                ),
            )
    return result


def _solve_btrdr_fast_cpp(
    snapshot: Snapshot,
    costs: dict[Edge, tuple[float, float]],
    sd_pairs: list[tuple[int, int]],
    *,
    limit: int,
    max_hops: int | None,
    max_expansions: int | None,
) -> dict[tuple[int, int], list[Path]]:
    """使用 C++17 无向边直传 CSR 批量 A* 扩展求解 fast_dominance Top-K 物理路径。"""
    if snapshot.light_speed <= 0 or snapshot.delta_t <= 0:
        raise ValueError("光速和决策间隔必须为正")
    results: dict[tuple[int, int], list[Path]] = {}
    search_pairs: list[tuple[int, int]] = []
    for src, dst in sd_pairs:
        if src == dst:
            results[(src, dst)] = [()]
        else:
            search_pairs.append((src, dst))
    if not search_pairs:
        return results

    avail_map = snapshot.available
    dist_map = snapshot.distance_m
    valid_edges: list[Edge] = []
    u_arr = array("i")
    v_arr = array("i")
    k_arr = array("i")
    m_arr = array("i")
    add_arr = array("d")
    set_arr = array("d")
    max_edge_node = 0
    for edge, (additive, setup) in costs.items():
        if not avail_map.get(edge, False):
            continue
        distance = dist_map.get(edge)
        if distance is None or not math.isfinite(distance) or distance <= 0:
            raise ValueError("可见链路必须提供正有限距离")
        valid_edges.append(edge)
        u_arr.append(edge.i)
        v_arr.append(edge.j)
        k_arr.append(edge.k)
        m_arr.append(edge.m)
        add_arr.append(additive)
        set_arr.append(setup)
        if edge.j > max_edge_node:
            max_edge_node = edge.j

    if not valid_edges:
        for pair in search_pairs:
            results[pair] = []
        return results

    occupied = {
        t: e for e, state in snapshot.links.items() if state.status != LinkStatus.OFF for t in e.endpoints
    }
    conf_arr = array("i", [0]) * len(valid_edges)
    if occupied:
        occ_nodes = {t[0] for t in occupied}
        for eid, edge in enumerate(valid_edges):
            if edge.i in occ_nodes or edge.j in occ_nodes:
                conf = 0
                t0 = (edge.i, edge.k)
                t1 = (edge.j, edge.m)
                if t0 in occupied and occupied[t0] != edge:
                    conf += 1
                if t1 in occupied and occupied[t1] != edge:
                    conf += 1
                conf_arr[eid] = conf

    max_node = max(
        max_edge_node,
        *(snapshot.ground_nodes or (0,)),
        *(s for s, _ in search_pairs),
        *(d for _, d in search_pairs),
    )
    num_nodes = max_node + 1
    is_ground = bytearray(num_nodes)
    for gn in snapshot.ground_nodes:
        if 0 <= gn < num_nodes:
            is_ground[gn] = 1

    eff_mh = -1 if max_hops is None else int(max_hops)
    eff_me = -1 if max_expansions is None else int(max_expansions)
    queries = [(int(s), int(d), int(limit), eff_mh, eff_me) for s, d in search_pairs]
    raw_batch = _btrdr_search_ext.ranked_routes_fast_edges(
        num_nodes,
        u_arr,
        v_arr,
        k_arr,
        m_arr,
        add_arr,
        set_arr,
        conf_arr,
        is_ground,
        queries,
        1.0,
    )
    for pair, raw_paths in zip(search_pairs, raw_batch):
        results[pair] = [tuple(valid_edges[eid] for eid in eid_tup) for eid_tup in raw_paths]
    return results


def _solve_btrdr_fast_frame_cpp(
    snapshot: Snapshot,
    proc_s: float,
    sd_pairs: list[tuple[int, int]],
    *,
    limit: int,
    max_hops: int | None,
    max_expansions: int | None,
    use_lookahead: bool,
) -> dict[tuple[int, int], list[Path]]:
    """复用几何帧静态数组并在几十条占用边上增量覆写，直接由 C++17 完成 A* 搜索。"""
    if snapshot.light_speed <= 0 or snapshot.delta_t <= 0:
        raise ValueError("光速和决策间隔必须为正")
    results: dict[tuple[int, int], list[Path]] = {}
    search_pairs: list[tuple[int, int]] = []
    for src, dst in sd_pairs:
        if src == dst:
            results[(src, dst)] = [()]
        else:
            search_pairs.append((src, dst))
    if not search_pairs:
        return results

    frame = snapshot.btrdr_frame
    assert frame is not None
    edges = frame["edges"]
    if not edges:
        for pair in search_pairs:
            results[pair] = []
        return results

    scale_key = (float(snapshot.light_speed), float(proc_s))
    scaled = frame["scaled_cache"].get(scale_key)
    if scaled is None:
        prop_proc = frame["dist_m"] / float(snapshot.light_speed) + float(proc_s)
        base_add = prop_proc + frame["neg_log_prob"]
        scaled = (prop_proc, base_add)
        frame["scaled_cache"][scale_key] = scaled
    else:
        prop_proc, base_add = scaled

    edge_to_idx = frame["edge_to_idx"]
    links = snapshot.links
    descs = snapshot.pat_descriptors
    elapsed_map = snapshot.pat_elapsed_s
    overrides: list[tuple[int, float, float]] = []
    occupied_map: dict[tuple[int, int], int] = {}

    for edge in snapshot.occupied_slots:
        state = links.get(edge)
        if state is None:
            continue
        idx = edge_to_idx.get(edge)
        if state.status != LinkStatus.OFF:
            occ_eid = -1 if idx is None else int(idx)
            occupied_map[(edge.i, edge.k)] = occ_eid
            occupied_map[(edge.j, edge.m)] = occ_eid
        if idx is None:
            continue
        if state.status == LinkStatus.ACTIVE:
            overrides.append((int(idx), float(prop_proc[idx]), 0.0))
        elif state.status == LinkStatus.PAT:
            desc = descs.get(edge)
            if desc is not None:
                age = elapsed_map.get(edge, 0.0)
                prob, success = desc.conditional_rem_cdf(age).success_before(math.inf)
                if not math.isfinite(prob) or not 0 <= prob <= 1:
                    raise ValueError("BTRDR 捕获概率须位于 [0, 1]")
                new_add = math.inf if prob == 0.0 else float(prop_proc[idx]) - math.log(prob)
                new_setup = success.mean() if success is not None else 0.0
            else:
                new_add = float(prop_proc[idx])
                new_setup = float(setup_seconds(snapshot, edge))
            overrides.append((int(idx), new_add, new_setup))

    occ_terms = [(node, port, occ_eid) for (node, port), occ_eid in occupied_map.items()]

    num_nodes = int(frame["num_nodes"])
    is_ground = frame["is_ground"]
    max_flow_node = max(max(s, d) for s, d in search_pairs)
    if max_flow_node >= num_nodes:
        ext_nodes = max_flow_node + 1
        ext_ground = bytearray(ext_nodes)
        ext_ground[:num_nodes] = is_ground.tobytes()
        for gn in snapshot.ground_nodes:
            if 0 <= gn < ext_nodes:
                ext_ground[gn] = 1
        num_nodes = ext_nodes
        is_ground = ext_ground

    eff_mh = -1 if max_hops is None else int(max_hops)
    eff_me = -1 if max_expansions is None else int(max_expansions)
    queries = [(int(s), int(d), int(limit), eff_mh, eff_me) for s, d in search_pairs]
    raw_batch = _btrdr_search_ext.ranked_routes_fast_frame(
        num_nodes,
        frame["u"],
        frame["v"],
        frame["k"],
        frame["m"],
        base_add,
        frame["base_setup"],
        frame["boundary_end"],
        is_ground,
        overrides,
        occ_terms,
        float(snapshot.time),
        float(snapshot.horizon),
        1 if use_lookahead else 0,
        queries,
        1.0,
    )
    for pair, raw_paths in zip(search_pairs, raw_batch):
        results[pair] = [tuple(edges[eid] for eid in eid_tup) for eid_tup in raw_paths]
    return results


def btrdr_candidate_snapshot(
    snapshot: Snapshot,
    *,
    processing_s: float | None = None,
    capture_probabilities=None,
    max_paths: int = 8,
    use_lookahead: bool = True,
    max_hops: int | None = None,
    fast_mode: bool | None = None,
    use_cpp: bool = True,
) -> Snapshot:
    """从轮首状态生成每流前 max_paths 条新路径，保留潜在跨流竞争路径。

    优先读取 snapshot.relay_processing_s（当 processing_s 为 None 时）以及
    snapshot.pat_descriptors 中的可观测重试预算内的捕获概率与成功条件期望建链时长；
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
    if (
        use_fast
        and use_cpp
        and has_cpp_btrdr()
        and capture_probabilities is None
        and snapshot.btrdr_frame is not None
        and hasattr(_btrdr_search_ext, "ranked_routes_fast_frame")
    ):
        sd_pairs = list(dict.fromkeys((flow.source, flow.destination) for flow in snapshot.flows.values()))
        cache = _solve_btrdr_fast_frame_cpp(
            snapshot,
            proc_s,
            sd_pairs,
            limit=max_paths + 2,
            max_hops=eff_max_hops,
            max_expansions=6000,
            use_lookahead=use_lookahead,
        )
        candidates = {}
        for fid, flow in snapshot.flows.items():
            existing = frozenset(path for path in (flow.service_path, flow.target_path) if path)
            candidates[fid] = [path for path in cache[(flow.source, flow.destination)] if path not in existing][
                :max_paths
            ]
        return replace(snapshot, candidates=candidates)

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
            probability = desc.success_probability()
            if state.status == LinkStatus.PAT:
                age = snapshot.pat_elapsed_s.get(edge, 0.0)
                probability, success = desc.conditional_rem_cdf(age).success_before(math.inf)
                setup_s = success.mean() if success is not None else 0.0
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
    candidates = {}
    cache = {}
    if use_fast and use_cpp and has_cpp_btrdr():
        sd_pairs = list(dict.fromkeys((flow.source, flow.destination) for flow in snapshot.flows.values()))
        cache = _solve_btrdr_fast_cpp(
            snapshot,
            costs,
            sd_pairs,
            limit=max_paths + 2,
            max_hops=eff_max_hops,
            max_expansions=6000,
        )
        for fid, flow in snapshot.flows.items():
            existing = frozenset(path for path in (flow.service_path, flow.target_path) if path)
            candidates[fid] = [path for path in cache[(flow.source, flow.destination)] if path not in existing][
                :max_paths
            ]
        return replace(snapshot, candidates=candidates)

    shared_adj = _build_btrdr_adjacency(snapshot, costs, use_lookahead=use_lookahead)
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
    cdf_evaluators: dict[ConditionalRemCDF, Callable[[float], float]] | None = None,
    edge_cdf_cache: dict | None = None,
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
    window_s = min_lifetime if use_lookahead else math.inf

    def _get_raw_cdf(desc, age: float) -> ConditionalRemCDF:
        """在同一轮次内按冻结 PAT 描述符与已耗时复用单跳原始条件分布。"""
        if edge_cdf_cache is None:
            return desc.conditional_rem_cdf(age)
        key = (desc.scan_success_prob, desc.scan_fail_s, desc.max_scans, age)
        cdf = edge_cdf_cache.get(key)
        if cdf is None:
            cdf = desc.conditional_rem_cdf(age)
            edge_cdf_cache[key] = cdf
        return cdf

    if _pat_fast is not None and os.environ.get("LEO_DISABLE_CPP_PAT") != "1":
        hops_specs: list[tuple[tuple, float, bool]] = []
        for edge in path:
            state = snapshot.links[edge]
            if state.status == LinkStatus.ACTIVE:
                continue
            desc = snapshot.pat_descriptors.get(edge)
            if desc is not None:
                age = snapshot.pat_elapsed_s.get(edge, 0.0) if state.status == LinkStatus.PAT else 0.0
                raw_cdf = _get_raw_cdf(desc, age)
                hops_specs.append((raw_cdf.segments, 0.0, True))
            else:
                rem_e = (
                    state.remaining_pat
                    if state.status == LinkStatus.PAT
                    else snapshot.pat_duration_s.get(edge, 0.0)
                )
                hops_specs.append(((), float(rem_e), False))
        if not hops_specs:
            return {
                "min_lifetime_s": min_lifetime if use_lookahead else 0.0,
                "ready_prob": 1.0 if use_lookahead else 0.0,
                "expected_ready_s": 0.0,
                "p90_ready_s": 0.0,
            }
        ready_prob, expected_ready, p90_ready = _pat_fast.path_readiness_from_hops_cpp(
            hops_specs, float(window_s), bool(use_lookahead), 0.9
        )
        return {
            "min_lifetime_s": min_lifetime if use_lookahead else 0.0,
            "ready_prob": ready_prob,
            "expected_ready_s": expected_ready,
            "p90_ready_s": p90_ready,
        }

    ready_prob = 1.0
    hop_cdfs: list[ConditionalRemCDF] = []
    for edge in path:
        state = snapshot.links[edge]
        if state.status == LinkStatus.ACTIVE:
            continue
        desc = snapshot.pat_descriptors.get(edge)
        age = snapshot.pat_elapsed_s.get(edge, 0.0) if state.status == LinkStatus.PAT else 0.0
        if desc is not None:
            hop_cdf = _get_raw_cdf(desc, age)
            prob_e, hop_cdf = hop_cdf.success_before(window_s)
        else:
            # 确定性或名义 PAT 模式下的等价就绪判断。
            rem_e = (
                state.remaining_pat
                if state.status == LinkStatus.PAT
                else snapshot.pat_duration_s.get(edge, 0.0)
            )
            hop_cdf = ConditionalRemCDF.deterministic(rem_e)
            prob_e = 1.0 if (not use_lookahead or hop_cdf.point_rem < window_s) else 0.0
        if prob_e == 0.0:
            # 成功条件分布未定义，用窗口截止时间作有限编码；成功概率 0 标明不可就绪。
            fallback = window_s if math.isfinite(window_s) else 0.0
            return dict(min_lifetime_s=min_lifetime if use_lookahead else 0.0, ready_prob=0.0,
                        expected_ready_s=fallback, p90_ready_s=fallback)
        ready_prob *= prob_e
        hop_cdfs.append(hop_cdf)
    # 条件于各跳在窗口内成功，独立跳的归一化 CDF 之积给出整路就绪分布。
    # 精确求路径最大就绪时长 T_P^ready = max_e T_e^rem 的条件期望与 P90 分位数，
    # 而非对逐跳期望或逐跳 P90 直接取最大值。
    expected_ready, p90_ready = joint_max_mean_and_quantile(
        hop_cdfs, 0.9, cdf_evaluators=cdf_evaluators
    )
    return {
        "min_lifetime_s": min_lifetime if use_lookahead else 0.0,
        "ready_prob": ready_prob if use_lookahead else 0.0,
        "expected_ready_s": expected_ready,
        "p90_ready_s": p90_ready,
    }


def expected_reservation_s(
    snapshot: Snapshot,
    path: Path,
    tx_s: float,
    horizon: float,
    *,
    use_lookahead: bool = True,
    edge_cdf_cache: dict | None = None,
) -> float:
    """估算本流在固定路上持有预约的时长，截止于首次 PAT 失败、传输完成或观测窗口。

    各跳同时启动且条件独立。失败只在对应跳重试耗尽时发生；共享资源上其他流的
    引用不随本流退出而释放。此函数不估计未来改路、重试或其他业务的释放时间。
    当 use_lookahead=False（E5b 星历前瞻消融）时，严格不访问 snapshot.future_lifetime，
    仅以当前 horizon 作为窗口上限估计持有时长。
    """
    if not path:
        return 0.0
    if use_lookahead:
        end = max(0.0, min(horizon, *(snapshot.future_lifetime[e] for e in path)))
    else:
        end = max(0.0, float(horizon))
    # 对「还没有任何跳宣告失败」的生存函数做分段积分。
    failures = []
    success_cdfs = []
    success_prob = 1.0
    deadline = end - max(0.0, tx_s)
    for edge in path:
        link = snapshot.links[edge]
        if link.status == LinkStatus.ACTIVE:
            continue
        descriptor = snapshot.pat_descriptors.get(edge)
        if descriptor is None:
            rem = setup_seconds(snapshot, edge)
            if rem >= deadline:
                success_prob = 0.0
            success_cdfs.append(ConditionalRemCDF.deterministic(rem))
            continue
        age = snapshot.pat_elapsed_s.get(edge, 0.0) if link.status == LinkStatus.PAT else 0.0
        if edge_cdf_cache is not None:
            cdf_key = (descriptor, age)
            raw = edge_cdf_cache.get(cdf_key)
            if raw is None:
                raw = descriptor.conditional_rem_cdf(age)
                edge_cdf_cache[cdf_key] = raw
        else:
            raw = descriptor.conditional_rem_cdf(age)
        if raw.point_prob and raw.point_rem < end:
            failures.append((raw.point_rem, raw.point_prob))
        prob, conditional = raw.success_before(deadline)
        success_prob *= prob
        if conditional is not None:
            success_cdfs.append(conditional)
    last = area = 0.0
    survival = 1.0
    for time, prob in sorted(failures):
        area += (time - last) * survival
        survival *= 1.0 - prob
        last = time
    area += (end - last) * survival
    # 成功且能提前传完的分支不会失败；减去其从完成到窗口末尾的多计面积。
    if deadline > 0.0 and success_prob:
        mean_ready, _ = joint_max_mean_and_quantile(success_cdfs)
        area -= success_prob * (deadline - mean_ready)
    return min(end, max(0.0, area))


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
