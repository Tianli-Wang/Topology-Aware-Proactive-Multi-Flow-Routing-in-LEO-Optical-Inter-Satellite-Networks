"""heavy 场景配对反事实回放诊断脚本（Stage 4 重构：每 seed 单次扫描 + 任务队列动态负载均衡 + 基线结果复用）。

关键实验设计保证：
1. 严格共同随机数（CRN）：Environment 自带基于 `(seed, edge, attempt)` 的独立 PAT 哈希以及外生到达生成；
   续航策略将 BTRDR-Rand 的有状态 `_order_rng` 替换为无状态哈希顺位 `(order_seed, round_ms, fid)`，
   避免某分支多触发 1 个事件步后导致后续 80+ 条流顺位全部错位。
2. 零共享状态污染：Phase 1 每 seed 仅扫描 1 次生成紧凑状态包（仅含可变状态与只读几何引用）；
   Phase 2 独立回放 worker 共享只读 `SharedWalkerGeometryTable`，各分支深拷贝可变链路、流状态、
   占用槽位、PAT 尝试计数与 `traffic` 随机堆，绝不互相污染。
3. 同一状态、同一未来下基线分支 `btrdr_action` 仅计算 1 次，复用于同组所有备选动作的净收益对比；
   支持可选 `--num-futures` 对同状态生成严格保留历史前缀的多独立随机未来分支。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import concurrent.futures
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import torch

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, ActionKind, Edge, LinkState, Snapshot
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph, compute_endpoint_avail_ratios
from leo_routing.learning.parallel import (
    _configure_worker_threads,
    _raise_nofile_limit,
    build_env_from_raw,
    load_any_policy,
)
from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable
from leo_routing.scenario.traffic import PoissonTraffic

BUCKET_ORDER = (
    "proactive_0_5",
    "proactive_5_10",
    "proactive_10_15",
    "proactive_15_25",
    "stable_gt_25",
    "recover",
    "contention_init",
)

# Phase 2 持久化 worker 上下文（每个子进程仅挂载 1 次共享星历与基础模板环境）
_REPLAY_CTX: dict = {}


def stateless_order(flow_ids: list[int], time_s: float, order_seed: int) -> tuple[int, ...]:
    """按 `(order_seed, t_ms, fid)` 的 blake2b 哈希做无状态确定性排列，防止分支间顺位错位。"""
    t_ms = int(round(time_s * 1000.0))

    def _key(fid: int) -> bytes:
        msg = f"{order_seed}:{t_ms}:{fid}".encode("ascii")
        return hashlib.blake2b(msg, digest_size=8).digest()

    return tuple(sorted(flow_ids, key=_key))


def btrdr_action_for_flow(
    env: RoutingEnv,
    snapshot: Snapshot,
    fid: int,
    valid_cands: list[tuple[Edge, ...]],
    *,
    proactive_trigger_s: float = 5.0,
) -> Action:
    """复刻 BTRDR-Rand 对单条流的精确决策规则（含 5 s 前瞻主动触发与尾包豁免）。"""
    flow = snapshot.flows[fid]
    if flow.target_path is not None:
        return Action.keep()
    if flow.service_path is not None:
        min_life = min(
            (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
            default=0.0,
        )
        rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
        if min_life > proactive_trigger_s or rem_tx <= min_life:
            return Action.keep()
    if valid_cands:
        return Action.route(valid_cands[0])
    return Action.keep()


def _fast_btrdr_flow_step(
    env: RoutingEnv,
    work: Snapshot,
    fid: int,
    *,
    proactive_trigger_s: float = 5.0,
) -> tuple[Action, Snapshot]:
    """无损加速单流 BTRDR 决策与轮内演进：满足 KEEP 条件零预检直接跳过，否则遇首个合法候选即短路返回。"""
    flow = work.flows[fid]
    if flow.target_path is not None:
        return Action.keep(), work
    if flow.service_path is not None:
        min_life = min(
            (work.future_lifetime.get(e, 0.0) for e in flow.service_path),
            default=0.0,
        )
        rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
        if min_life > proactive_trigger_s or rem_tx <= min_life:
            return Action.keep(), work
    for path in work.candidates.get(fid, ()):
        act = Action.route(path)
        nxt = env.preview_action(work, fid, act)
        if nxt is not None:
            new_work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})
            return act, new_work
    return Action.keep(), work


def clone_env_for_counterfactual(env: RoutingEnv) -> RoutingEnv:
    """快速且严格隔离地克隆仿真环境：只读星历共享，全部可变状态独立拷贝。"""
    clone = object.__new__(RoutingEnv)
    clone.config = env.config
    clone.geometry = env.geometry
    clone.sample_pat = env.sample_pat
    clone._fou_model = env._fou_model
    clone._seed = env._seed
    clone.pat_seed = env.pat_seed
    # 场景 B 的带宽配置和缓存也参与后续传输结算；不能遗漏或让分支写回原轨迹。
    clone._bw_profile = copy.deepcopy(env._bw_profile)
    clone._edge_bw_overrides = dict(env._edge_bw_overrides)
    clone._planes, clone._sats_per_plane = env._planes, env._sats_per_plane
    clone._edge_bw_cache = dict(env._edge_bw_cache)
    clone.channel_slots = env.channel_slots
    clone._ground_nodes = getattr(env, "_ground_nodes", getattr(env.geometry, "ground_nodes", frozenset()))
    clone._has_edge = getattr(env, "_has_edge", getattr(env.geometry, "has_edge", None))
    clone._cached_frame_edges_ref = env._cached_frame_edges_ref
    clone._cached_frame_edges_set = env._cached_frame_edges_set
    clone._cached_frame_edges_sorted = env._cached_frame_edges_sorted
    clone._cached_frame_off_links = env._cached_frame_off_links

    clone.time = env.time
    clone.step_index = env.step_index
    clone.links = {
        e: LinkState(ls.edge, ls.status, ls.remaining_pat) for e, ls in env.links.items()
    }
    clone._occupied = set(env._occupied)
    clone.flows = {fid: copy.copy(flow) for fid, flow in env.flows.items()}
    clone._seen_ids = set(env._seen_ids)
    clone.traffic = copy.deepcopy(env.traffic)
    clone._pat_attempts = Counter(env._pat_attempts)
    clone.edge_pat_starts = Counter(env.edge_pat_starts)
    clone._pat_started = dict(env._pat_started)
    clone._pat_success = dict(env._pat_success)
    clone._pat_descriptors = dict(env._pat_descriptors)
    clone._heartbeat = env._heartbeat
    clone._arrivals = deque(copy.copy(f) for f in env._arrivals)
    clone.totals = dict(env.totals)
    clone._pair_totals = {k: dict(v) for k, v in env._pair_totals.items()}
    clone.total_cost = env.total_cost
    clone.completion_time_sum = env.completion_time_sum
    clone.delivered_data = env.delivered_data
    clone.service_seconds = env.service_seconds
    clone.latency_seconds_integral = env.latency_seconds_integral
    clone.propagation_seconds_integral = env.propagation_seconds_integral
    clone.waiting_seconds = env.waiting_seconds
    clone.flow_waiting_seconds = defaultdict(float, env.flow_waiting_seconds)
    clone.interruption_seconds = env.interruption_seconds
    clone.effective_rate_seconds_integral = env.effective_rate_seconds_integral
    clone.active_tx_flow_seconds = env.active_tx_flow_seconds
    clone.elephant_completion_times = list(env.elephant_completion_times)
    clone.mice_completion_times = list(env.mice_completion_times)
    clone._non_exempt_pat_starts = env._non_exempt_pat_starts
    clone._step_flow_switches = Counter(env._step_flow_switches)
    clone.integration_observer = None
    clone.active_slot_seconds = env.active_slot_seconds
    clone.used_slot_seconds = env.used_slot_seconds
    clone.capacity_slot_seconds = env.capacity_slot_seconds
    clone._events = dict(env._events)
    clone._unnecessary_switches = env._unnecessary_switches
    clone.handover_timely_ready = env.handover_timely_ready
    clone.handover_missed_expiry = env.handover_missed_expiry
    return clone


def clone_snapshot_for_branch(snap: Snapshot) -> Snapshot:
    """拷贝轮内中间快照用于动作替换分支，共享只读星历字典并保留增量终端索引。"""
    return replace(
        snap,
        flows={fid: copy.copy(f) for fid, f in snap.flows.items()},
        links=dict(snap.links),
        occupied_slots=dict(snap.occupied_slots),
        occupied_terminals=(dict(snap.occupied_terminals) if snap.occupied_terminals is not None else None),
        active_slots=dict(snap.active_slots),
        candidates=dict(snap.candidates),
    )


def resample_future_env(env: RoutingEnv, future_seed: int) -> tuple[RoutingEnv, str]:
    """保留已到达业务与在建 PAT 隐状态，仅按新种子独立重抽决策时刻之后的外生随机未来。"""
    fork = clone_env_for_counterfactual(env)
    old = env.traffic
    if not isinstance(old, PoissonTraffic) or any(f.arrival_time <= env.time for f in env._arrivals):
        raise ValueError("仅支持对 PoissonTraffic 执行严格保留观测前缀的未来重采样")
    traffic = PoissonTraffic(old.rates, old.data_range, old.rate, int(future_seed))
    traffic._queue = [(t + env.time, a, b) for t, a, b in traffic._queue]
    traffic._next_id = old._next_id - len(env._arrivals)
    if env._seen_ids and traffic._next_id <= max(env._seen_ids):
        raise ValueError("未来重采样起始流编号必须严格大于历史最大编号")
    fork.traffic = traffic
    fork._arrivals.clear()
    fork._read_arrivals(env.time, max(env.time, old._last_end))
    # 使用独立 PAT 尝试种子（保留已启动在途 PAT 倒计时与既定成败结果）
    fork._seed = fork.pat_seed = int(future_seed) + 1000000007
    probe = copy.deepcopy(fork.traffic).arrivals(max(env.time, old._last_end), env.time + 60.0)
    arrivals = [
        (f.id, f.arrival_time, f.source, f.destination, f.remaining_data)
        for f in [*fork._arrivals, *probe]
    ]
    digest = hashlib.sha256(repr(arrivals).encode()).hexdigest()
    return fork, digest


def pack_counterfactual_state(
    env: RoutingEnv,
    base_edge_set: set[Edge],
    round_start_candidates: dict[int, list[tuple[Edge, ...]]],
    order: tuple[int, ...],
    idx: int,
    prefix_actions: dict[int, Action],
    fid: int,
) -> dict:
    """将单状态的可变仿真上下文紧凑打包，剔除上万条 OFF 静态链路以最小化跨进程 IPC。"""
    occupied_links = [
        (e, env.links[e].status, float(env.links[e].remaining_pat))
        for e in env._occupied
    ]
    extra_links = [e for e in env.links if e not in base_edge_set]
    return {
        "seed": int(env._seed),
        "pat_seed": int(env.pat_seed),
        "time": float(env.time),
        "step_index": int(env.step_index),
        "occupied": set(env._occupied),
        "occupied_links": occupied_links,
        "extra_links": extra_links,
        "flows": {k: copy.copy(v) for k, v in env.flows.items()},
        "seen_ids": set(env._seen_ids),
        "traffic": copy.deepcopy(env.traffic),
        "pat_attempts": Counter(env._pat_attempts),
        "edge_pat_starts": Counter(env.edge_pat_starts),
        "pat_started": dict(env._pat_started),
        "pat_success": dict(env._pat_success),
        "pat_descriptors": dict(env._pat_descriptors),
        "heartbeat": int(env._heartbeat),
        "arrivals": deque(copy.copy(f) for f in env._arrivals),
        "totals": dict(env.totals),
        "pair_totals": {k: dict(v) for k, v in env._pair_totals.items()},
        "total_cost": float(env.total_cost),
        "completion_time_sum": float(env.completion_time_sum),
        "delivered_data": float(env.delivered_data),
        "service_seconds": float(env.service_seconds),
        "latency_seconds_integral": float(env.latency_seconds_integral),
        "propagation_seconds_integral": float(env.propagation_seconds_integral),
        "waiting_seconds": float(env.waiting_seconds),
        "flow_waiting_seconds": dict(env.flow_waiting_seconds),
        "interruption_seconds": float(env.interruption_seconds),
        "active_slot_seconds": float(env.active_slot_seconds),
        "used_slot_seconds": float(env.used_slot_seconds),
        "capacity_slot_seconds": float(env.capacity_slot_seconds),
        "events": dict(env._events),
        "unnecessary_switches": int(env._unnecessary_switches),
        "handover_timely_ready": int(env.handover_timely_ready),
        "handover_missed_expiry": int(env.handover_missed_expiry),
        "round_start_candidates": dict(round_start_candidates),
        "order": order,
        "idx": int(idx),
        "prefix_actions": dict(prefix_actions),
        "fid": int(fid),
    }


def restore_counterfactual_state(
    template_env: RoutingEnv, packet: dict
) -> tuple[RoutingEnv, Snapshot]:
    """基于 worker 本地星历模板重建完全隔离的 `RoutingEnv` 与轮内中间快照 `work`。"""
    clone = object.__new__(RoutingEnv)
    clone.config = template_env.config
    clone.geometry = template_env.geometry
    clone.sample_pat = template_env.sample_pat
    clone._fou_model = template_env._fou_model
    clone._seed = int(packet["seed"])
    clone.pat_seed = int(packet["pat_seed"])
    clone.channel_slots = template_env.channel_slots
    clone._ground_nodes = getattr(
        template_env, "_ground_nodes", getattr(template_env.geometry, "ground_nodes", frozenset())
    )
    clone._has_edge = getattr(
        template_env, "_has_edge", getattr(template_env.geometry, "has_edge", None)
    )
    clone._cached_frame_edges_ref = None
    clone._cached_frame_edges_set = set()
    clone._cached_frame_edges_sorted = ()
    clone._cached_frame_off_links = {}

    clone.time = float(packet["time"])
    clone.step_index = int(packet["step_index"])
    links = {e: LinkState(e) for e in template_env.geometry.edges}
    for e in packet["extra_links"]:
        if e not in links:
            links[e] = LinkState(e)
    for e, st, rem in packet["occupied_links"]:
        links[e] = LinkState(e, st, rem)
    clone.links = links
    clone._occupied = set(packet["occupied"])
    clone.flows = {k: copy.copy(v) for k, v in packet["flows"].items()}
    clone._seen_ids = set(packet["seen_ids"])
    clone.traffic = copy.deepcopy(packet["traffic"])
    clone._pat_attempts = Counter(packet["pat_attempts"])
    clone.edge_pat_starts = Counter(packet["edge_pat_starts"])
    clone._pat_started = dict(packet["pat_started"])
    clone._pat_success = dict(packet["pat_success"])
    clone._pat_descriptors = dict(packet["pat_descriptors"])
    clone._heartbeat = int(packet["heartbeat"])
    clone._arrivals = deque(copy.copy(f) for f in packet["arrivals"])
    clone.totals = dict(packet["totals"])
    clone._pair_totals = {k: dict(v) for k, v in packet["pair_totals"].items()}
    clone.total_cost = float(packet["total_cost"])
    clone.completion_time_sum = float(packet["completion_time_sum"])
    clone.delivered_data = float(packet["delivered_data"])
    clone.service_seconds = float(packet["service_seconds"])
    clone.latency_seconds_integral = float(packet["latency_seconds_integral"])
    clone.propagation_seconds_integral = float(packet["propagation_seconds_integral"])
    clone.waiting_seconds = float(packet["waiting_seconds"])
    clone.flow_waiting_seconds = defaultdict(float, packet["flow_waiting_seconds"])
    clone.interruption_seconds = float(packet["interruption_seconds"])
    clone.integration_observer = None
    clone.active_slot_seconds = float(packet["active_slot_seconds"])
    clone.used_slot_seconds = float(packet["used_slot_seconds"])
    clone.capacity_slot_seconds = float(packet["capacity_slot_seconds"])
    clone._events = dict(packet["events"])
    clone._unnecessary_switches = int(packet["unnecessary_switches"])
    clone.handover_timely_ready = int(packet["handover_timely_ready"])
    clone.handover_missed_expiry = int(packet["handover_missed_expiry"])

    work = replace(clone.observe(), candidates=dict(packet["round_start_candidates"]))
    order = packet["order"]
    prefix_actions = packet["prefix_actions"]
    for prev_fid in order[: packet["idx"]]:
        act = prefix_actions[prev_fid]
        if act.kind != ActionKind.KEEP:
            nxt = clone.preview_action(work, prev_fid, act)
            if nxt is not None:
                work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != prev_fid})
    return clone, work


def prepare_snapshot_with_candidates(env: RoutingEnv, snap: Snapshot | None = None) -> Snapshot:
    """补齐 BTRDR 候选池，保持与评估严格一致。"""
    cur = env.observe() if snap is None else snap
    if not cur.candidates and cur.flows:
        cur = btrdr_candidate_snapshot(
            cur,
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=True,
            max_hops=env.config.max_hops,
        )
    return cur


def _later_flow_competition_sets(
    snap: Snapshot, later_fids: tuple[int, ...]
) -> tuple[set[Edge], set[tuple[int, int]]]:
    """收集本轮后序急需选路流的首条/备选边及端点激光终端集合，识别真实多流竞争。"""
    comp_edges: set[Edge] = set()
    comp_terms: set[tuple[int, int]] = set()
    for fid2 in later_fids:
        f2 = snap.flows.get(fid2)
        if f2 is None or f2.target_path is not None:
            continue
        urgent = f2.service_path is None
        if not urgent and f2.service_path is not None:
            min_l2 = min((snap.future_lifetime.get(e, 0.0) for e in f2.service_path), default=0.0)
            urgent = min_l2 <= 10.0
        if not urgent:
            continue
        for p2 in snap.candidates.get(fid2, ())[:3]:
            for e in p2:
                comp_edges.add(e)
                comp_terms.add((e.i, e.k))
                comp_terms.add((e.j, e.m))
    return comp_edges, comp_terms


def classify_decision_state(
    snap: Snapshot,
    fid: int,
    idx: int,
    order: tuple[int, ...],
    valid_cands: list[tuple[Edge, ...]],
) -> tuple[str, float, float]:
    """将轮内单流决策状态划分为人口口径与反事实采样桶，返回 `(category, min_life, rem_tx)`。"""
    flow = snap.flows[fid]
    if flow.target_path is not None or not valid_cands:
        return "trivial_or_only_keep", 0.0, 0.0
    if flow.service_path is not None:
        min_life = min((snap.future_lifetime.get(e, 0.0) for e in flow.service_path), default=0.0)
        rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
        if rem_tx <= min_life or min_life > 25.0:
            return "stable_gt_25", min_life, rem_tx
        if min_life <= 5.0:
            return "proactive_0_5", min_life, rem_tx
        if min_life <= 10.0:
            return "proactive_5_10", min_life, rem_tx
        if min_life <= 15.0:
            return "proactive_10_15", min_life, rem_tx
        return "proactive_15_25", min_life, rem_tx
    if flow.ever_served:
        return "recover", 0.0, flow.remaining_data / max(flow.rate, 1e-6)
    rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
    if len(valid_cands) >= 2:
        p0 = valid_cands[0]
        cap = snap.channel_slots if snap.channel_slots is not None else 4
        bottleneck = any(cap - snap.occupied_slots.get(e, 0) <= 1 for e in p0)
        if bottleneck:
            return "contention_init", 0.0, rem_tx
        comp_edges, comp_terms = _later_flow_competition_sets(snap, order[idx + 1 :])
        shares_later = any(
            (e in comp_edges) or ((e.i, e.k) in comp_terms) or ((e.j, e.m) in comp_terms)
            for e in p0
        )
        if shares_later:
            return "contention_init", 0.0, rem_tx
    return "uncontended_init", 0.0, rem_tx


def v3_action_for_state(
    env: RoutingEnv,
    snap: Snapshot,
    fid: int,
    v3_policy,
) -> Action | None:
    """用已加载的 v3 检查点在相同前置快照与掩码下计算其确定性动作。"""
    if v3_policy is None:
        return None
    use_compact = len(snap.links) > 500
    graph = build_hetero_graph(
        snap,
        allow_cancel=True,
        use_lookahead=True,
        compact_edges=use_compact,
    )
    flow_idx = graph.flow_ids.index(fid)
    options = graph.actions[flow_idx]
    can_batch = getattr(env, "can_preview_actions", None)
    valid_flags = (
        can_batch(snap, fid, options)
        if can_batch is not None
        else [env.can_preview_action(snap, fid, opt) for opt in options]
    )
    mask = torch.tensor(valid_flags, dtype=torch.bool)
    with torch.no_grad():
        dist = v3_policy.model.masked_distribution(graph, flow_idx, mask)
        choice = int(dist.probs.argmax())
    return options[choice]


def action_label(act: Action, valid_cands: list[tuple[Edge, ...]]) -> str:
    """生成稳定可读的动作标签。"""
    if act.kind == ActionKind.KEEP:
        return "KEEP"
    if act.kind == ActionKind.CANCEL:
        return "CANCEL"
    for r, p in enumerate(valid_cands):
        if p == act.path:
            return f"CAND_{r}"
    return "ROUTE_OTHER"


def finish_round_with_btrdr(
    env: RoutingEnv,
    snap: Snapshot,
    order: tuple[int, ...],
    start_idx: int,
    prefix_actions: dict[int, Action],
    chosen_fid: int,
    chosen_action: Action,
) -> dict[int, Action]:
    """固定前缀动作，将当前流替换为 chosen_action 后按无状态 BTRDR-Rand 完成本轮剩余顺位。"""
    actions = dict(prefix_actions)
    actions[chosen_fid] = chosen_action
    work = snap
    if chosen_action.kind != ActionKind.KEEP:
        nxt = env.preview_action(work, chosen_fid, chosen_action)
        if nxt is None:
            raise RuntimeError(f"反事实动作非法: fid={chosen_fid}, action={chosen_action}")
        work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != chosen_fid})

    for j in range(start_idx + 1, len(order)):
        fid2 = order[j]
        act2, work = _fast_btrdr_flow_step(env, work, fid2)
        actions[fid2] = act2
    return actions


def run_counterfactual_branch(
    env: RoutingEnv,
    snap_before_fid: Snapshot,
    order: tuple[int, ...],
    idx: int,
    prefix_actions: dict[int, Action],
    fid: int,
    action: Action,
    *,
    order_seed: int,
    h1_s: float = 30.0,
    h2_s: float = 60.0,
    observer=None,
    h3_s: float | None = None,
    initial_actions=None,
    first_refresh=None,
    stale_first_fids=(),
) -> dict:
    """执行单个动作在 `[t0, t0+h1]` 与 `[t0, t0+h2]` 的物理秒对齐反事实回放。"""
    b_env = clone_env_for_counterfactual(env)
    # 可选观察器只读取积分区间，不参与物理事件或策略决策。
    b_env.integration_observer = observer
    b_snap = clone_snapshot_for_branch(snap_before_fid)
    t0 = b_env.time
    base_cost = b_env.total_cost
    base_wait = b_env.waiting_seconds
    base_int = b_env.interruption_seconds
    base_sw = b_env.totals["switches"]

    # 单流分支沿用原仲裁；联合动作实验允许传入经过相同可行性检查的完整动作表。
    round_actions = initial_actions if initial_actions is not None else finish_round_with_btrdr(
        b_env, b_snap, order, idx, prefix_actions, fid, action
    )
    t_mid = t0 + h1_s
    t_end = t0 + h2_s
    res = b_env.step(round_actions, order=order, until=t_mid)
    if first_refresh is not None:
        # 在首个后续事件记录候选重建结果。记录器只读取快照，不参与动作。
        first_refresh(b_env, res.snapshot)
    stale = tuple(stale_first_fids)

    def _run_until(target_t: float, cur_snap: Snapshot) -> Snapshot:
        nonlocal stale
        s = cur_snap
        while b_env.time < target_t - 1e-9:
            s = prepare_snapshot_with_candidates(b_env, s)
            if stale:
                # 消融只固定首个后续决策中指定流的候选。物理合法性仍按新快照检查。
                s = replace(s, candidates={
                    **s.candidates, **{f: b_snap.candidates.get(f, ()) for f in stale if f in s.flows}
                })
                stale = ()
            fids = sorted(s.flows)
            ord_cur = stateless_order(fids, b_env.time, order_seed)
            work = s
            acts: dict[int, Action] = {}
            for cur_fid in ord_cur:
                act, work = _fast_btrdr_flow_step(b_env, work, cur_fid)
                acts[cur_fid] = act
            r = b_env.step(acts, order=ord_cur, until=target_t)
            s = r.snapshot
        return s

    snap_mid = _run_until(t_mid, res.snapshot)
    c_30 = b_env.total_cost - base_cost
    w_30 = b_env.waiting_seconds - base_wait
    i_30 = b_env.interruption_seconds - base_int
    sw_30 = b_env.totals["switches"] - base_sw

    snap_end = _run_until(t_end, snap_mid)
    c_60 = b_env.total_cost - base_cost
    w_60 = b_env.waiting_seconds - base_wait
    i_60 = b_env.interruption_seconds - base_int
    sw_60 = b_env.totals["switches"] - base_sw

    result = {
        "c_30": float(c_30),
        "wait_30": float(w_30),
        "int_30": float(i_30),
        "sw_30": int(sw_30),
        "c_60": float(c_60),
        "wait_60": float(w_60),
        "int_60": float(i_60),
        "sw_60": int(sw_60),
    }
    if h3_s is not None:
        _run_until(t0 + h3_s, snap_end)
        result["c_120"] = b_env.total_cost - base_cost
    return result


def _eval_weights() -> dict[str, float]:
    """纯评估物理成本权重，彻底剥离训练 shaping 权重干扰。"""
    return {
        "waiting": 1.0,
        "interruption": 2.0,
        "latency": 0.1,
        "rejection": 0.0,
        "switch": 0.0,
        "pat_start": 0.0,
        "invalid": 0.0,
    }


def _scan_seed_reference(args: tuple) -> dict:
    """Phase 1：每个 seed 仅完整扫描 1 次参考 BTRDR 轨迹，生成全部关键状态队列包与统计口径。"""
    (
        raw_config,
        shared_table_spec,
        seed,
        order_seed,
        t_start,
        t_end,
        max_per_bucket,
        min_spacing_s,
        v3_ckpt_path,
        selected_buckets,
        max_eval_cands,
        save_dataset,
    ) = args
    active_buckets = set(selected_buckets)
    _configure_worker_threads()

    raw = copy.deepcopy(raw_config)
    raw["environment"]["weights"] = _eval_weights()
    env = build_env_from_raw(seed, raw, shared_table_spec=shared_table_spec)
    base_edge_set = set(env.geometry.edges)
    v3_policy = (
        load_any_policy(v3_ckpt_path, deterministic=True, order_seed=order_seed, device="cpu")
        if v3_ckpt_path
        else None
    )

    bucket_counts: Counter[str] = Counter()
    sampled_counts: Counter[str] = Counter()
    last_sampled_t: dict[str, float] = {}
    key_states: list[dict] = []
    local_readiness_cache: dict = {}
    state_global_idx = 0
    total_decisions = 0
    can_batch = getattr(env, "can_preview_actions", None)

    try:
        snap = env.observe()
        while env.time < t_end - 1e-9:
            snap = prepare_snapshot_with_candidates(env, snap)
            fids = sorted(snap.flows)
            order = stateless_order(fids, env.time, order_seed)
            work = snap
            prefix_actions: dict[int, Action] = {}
            in_window = env.time >= t_start - 1e-9
            use_compact = len(snap.links) > 500
            ep_ratios = (
                compute_endpoint_avail_ratios(snap)
                if (save_dataset and in_window and use_compact)
                else None
            )
            round_start_snap = snap
            round_start_candidates = dict(round_start_snap.candidates)
            round_history: list[tuple[Snapshot, Snapshot, int]] = []
            round_cache: RoundGraphCache | None = None

            for idx, fid in enumerate(order):
                if not in_window:
                    act, work = _fast_btrdr_flow_step(env, work, fid)
                    prefix_actions[fid] = act
                    continue

                flow = work.flows[fid]
                cands = work.candidates.get(fid, ())
                if flow.target_path is not None:
                    # 已有在建目标流在 classify_decision_state 与 BTRDR 中均恒走 trivial_or_only_keep + KEEP
                    valid_cands: list[tuple[Edge, ...]] = []
                elif can_batch is not None and cands:
                    route_acts = [Action.route(p) for p in cands]
                    flags = can_batch(work, fid, route_acts)
                    valid_cands = [p for p, ok in zip(cands, flags) if ok]
                else:
                    valid_cands = [
                        p for p in cands if env.can_preview_action(work, fid, Action.route(p))
                    ]

                total_decisions += 1
                cat, min_life, rem_tx = classify_decision_state(work, fid, idx, order, valid_cands)
                bucket_counts[cat] += 1
                if (
                    cat in active_buckets
                    and sampled_counts[cat] < max_per_bucket
                    and env.time - last_sampled_t.get(cat, -1e9) >= min_spacing_s
                ):
                    sampled_counts[cat] += 1
                    last_sampled_t[cat] = env.time
                    cur_state_idx = state_global_idx
                    state_global_idx += 1

                    b_act = btrdr_action_for_flow(env, work, fid, valid_cands)
                    v3_act = v3_action_for_state(env, work, fid, v3_policy)

                    cand_actions: list[tuple[str, Action]] = []
                    seen_actions: set[tuple[str, tuple[Edge, ...] | None]] = set()

                    def _add_act(act_obj: Action) -> None:
                        key = (act_obj.kind.value, act_obj.path)
                        if key not in seen_actions:
                            seen_actions.add(key)
                            cand_actions.append((action_label(act_obj, valid_cands), act_obj))

                    # 基线动作 b_act 置首；相同状态/未来仅运行 1 次基线分支并复用其结果
                    _add_act(b_act)
                    _add_act(Action.keep())
                    for p in valid_cands[:max_eval_cands]:
                        _add_act(Action.route(p))
                    if v3_act is not None and env.can_preview_action(work, fid, v3_act):
                        _add_act(v3_act)

                    b_label = action_label(b_act, valid_cands)
                    v3_label = (
                        action_label(v3_act, valid_cands)
                        if (v3_act is not None and env.can_preview_action(work, fid, v3_act))
                        else None
                    )
                    state_pkt = pack_counterfactual_state(
                        env,
                        base_edge_set,
                        round_start_candidates,
                        order,
                        idx,
                        prefix_actions,
                        fid,
                    )

                    dataset_meta = None
                    if save_dataset and len(cand_actions) > 1:
                        if round_cache is None:
                            round_cache = RoundGraphCache(round_start_snap)
                            round_cache.base = build_hetero_graph(
                                round_start_snap,
                                allow_cancel=True,
                                use_lookahead=True,
                                compact_edges=use_compact,
                                endpoint_avail_ratios=ep_ratios,
                                readiness_cache=local_readiness_cache,
                                round_cache=round_cache,
                            )
                            for p_snap, n_snap, a_fid in round_history:
                                round_cache.advance(p_snap, n_snap, a_fid)
                        base_flow_idx = round_cache.base.flow_ids.index(fid)
                        local_graph, score_index = round_cache.build_local_substep_graph(
                            work,
                            base_flow_idx,
                            allow_cancel=True,
                            use_lookahead=True,
                            compact_edges=use_compact,
                            endpoint_avail_ratios=ep_ratios,
                            readiness_cache=local_readiness_cache,
                        )
                        options = local_graph.actions[score_index]
                        valid_flags = (
                            can_batch(work, fid, options)
                            if can_batch is not None
                            else [env.can_preview_action(work, fid, opt) for opt in options]
                        )
                        opt_slot_map = {(opt.kind.value, opt.path): s_idx for s_idx, opt in enumerate(options)}
                        btrdr_ref_slot = opt_slot_map.get((b_act.kind.value, b_act.path), 0)
                        dataset_meta = {
                            "graph": local_graph,
                            "flow_index": int(score_index),
                            "mask": torch.tensor(valid_flags, dtype=torch.bool),
                            "btrdr_ref_slot": int(btrdr_ref_slot),
                            "opt_slot_map": opt_slot_map,
                            "category": cat,
                            "seed": int(seed),
                            "time": float(env.time),
                        }

                    key_states.append(
                        {
                            "seed": int(seed),
                            "order_seed": int(order_seed),
                            "state_idx": int(cur_state_idx),
                            "time": float(env.time),
                            "step_index": int(env.step_index),
                            "k_flows": len(order),
                            "flow_id": int(fid),
                            "category": cat,
                            "min_life": float(min_life),
                            "rem_tx": float(rem_tx),
                            "num_valid_cands": len(valid_cands),
                            "btrdr_action": b_label,
                            "v3_action": v3_label,
                            "cand_actions": cand_actions,
                            "state_packet": state_pkt,
                            "dataset_meta": dataset_meta,
                        }
                    )

                act = btrdr_action_for_flow(env, work, fid, valid_cands)
                prefix_actions[fid] = act
                if act.kind != ActionKind.KEEP:
                    nxt = env.preview_action(work, fid, act)
                    if nxt is not None:
                        if save_dataset and in_window:
                            if round_cache is not None:
                                round_cache.advance(work, nxt, fid)
                            else:
                                round_history.append((work, nxt, fid))
                        work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid})

            res = env.step(prefix_actions, order=order, until=t_end)
            snap = res.snapshot
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()

    return {
        "seed": int(seed),
        "total_decisions": int(total_decisions),
        "bucket_counts": dict(bucket_counts),
        "key_states": key_states,
    }


def _init_replay_worker(
    raw_config: dict,
    shared_table_spec: dict | None,
    state_packets: dict[tuple[int, int], dict],
) -> None:
    """初始化 Phase 2 回放 worker：绑定只读星历并缓存按 seed 构建的模板环境。"""
    _configure_worker_threads()
    raw = copy.deepcopy(raw_config)
    raw["environment"]["weights"] = _eval_weights()
    _REPLAY_CTX.clear()
    _REPLAY_CTX["raw"] = raw
    _REPLAY_CTX["spec"] = shared_table_spec
    _REPLAY_CTX["packets"] = state_packets
    _REPLAY_CTX["template_envs"] = {}


def _execute_replay_task(task: tuple) -> tuple[int, int, int, str, dict]:
    """执行单条 `(seed, state_idx, future_idx, lbl)` 反事实回放任务并返回物理成本。"""
    seed, state_idx, future_idx, future_salt, lbl, act_obj, order_seed, h1_s, h2_s = task
    pkt = _REPLAY_CTX["packets"][(seed, state_idx)]
    tmpl_envs = _REPLAY_CTX["template_envs"]
    tmpl = tmpl_envs.get(seed)
    if tmpl is None:
        tmpl = build_env_from_raw(seed, _REPLAY_CTX["raw"], shared_table_spec=_REPLAY_CTX["spec"])
        tmpl_envs[seed] = tmpl

    base_env, work = restore_counterfactual_state(tmpl, pkt)
    if future_salt is not None:
        base_env, _ = resample_future_env(base_env, int(future_salt))

    out = run_counterfactual_branch(
        base_env,
        work,
        pkt["order"],
        pkt["idx"],
        pkt["prefix_actions"],
        pkt["fid"],
        act_obj,
        order_seed=order_seed,
        h1_s=h1_s,
        h2_s=h2_s,
    )
    return seed, state_idx, future_idx, lbl, out


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_records(
    records: list[dict],
    total_decisions: int,
    bucket_counts: dict[str, int],
    threshold: float = 0.1,
) -> tuple[dict, str]:
    """汇总各状态类别的频率、净节省空间、符号反转率以及 v3 策略命中率。"""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_cat[rec["category"]].append(rec)

    rows = []
    for cat in (*BUCKET_ORDER,):
        items = by_cat.get(cat, [])
        pop_cnt = bucket_counts.get(cat, 0)
        freq_pct = (100.0 * pop_cnt / total_decisions) if total_decisions > 0 else 0.0
        n = len(items)
        if n == 0:
            rows.append({"category": cat, "freq_pct": freq_pct, "pop_count": pop_cnt, "n": 0})
            continue

        best30_list = []
        best60_list = []
        persist_pos = 0
        pos30 = 0
        rev_cnt = 0
        v3_dev_cnt = 0
        v3_win_cnt = 0
        v3_lose_cnt = 0
        v3_delta60 = []

        for rec in items:
            acts = rec["actions"]
            best_lbl30 = max(acts, key=lambda k: acts[k]["delta_c30"])
            best_d30 = acts[best_lbl30]["delta_c30"]
            best_d60 = max(acts[k]["delta_c60"] for k in acts)
            best30_list.append(best_d30)
            best60_list.append(best_d60)
            if best_d30 > threshold:
                pos30 += 1
                if acts[best_lbl30]["delta_c60"] > threshold:
                    persist_pos += 1
                elif acts[best_lbl30]["delta_c60"] < -threshold:
                    rev_cnt += 1

            v3_lbl = rec.get("v3_action")
            if v3_lbl and v3_lbl in acts:
                d60_v3 = acts[v3_lbl]["delta_c60"]
                v3_delta60.append(d60_v3)
                if v3_lbl != rec["btrdr_action"]:
                    v3_dev_cnt += 1
                    if d60_v3 > threshold:
                        v3_win_cnt += 1
                    elif d60_v3 < -threshold:
                        v3_lose_cnt += 1

        rows.append(
            {
                "category": cat,
                "pop_count": pop_cnt,
                "freq_pct": freq_pct,
                "n": n,
                "pct_best30_gt_thr": 100.0 * pos30 / n,
                "pct_persistent": 100.0 * persist_pos / n,
                "pct_reversal_among_pos30": (100.0 * rev_cnt / pos30) if pos30 else 0.0,
                "mean_best_d30": statistics.mean(best30_list),
                "mean_best_d60": statistics.mean(best60_list),
                "p50_best_d60": _quantile(best60_list, 0.5),
                "p90_best_d60": _quantile(best60_list, 0.9),
                "max_best_d60": max(best60_list),
                "v3_dev_pct": 100.0 * v3_dev_cnt / n,
                "v3_dev_win_pct": (100.0 * v3_win_cnt / v3_dev_cnt) if v3_dev_cnt else 0.0,
                "v3_dev_lose_pct": (100.0 * v3_lose_cnt / v3_dev_cnt) if v3_dev_cnt else 0.0,
                "v3_mean_d60": statistics.mean(v3_delta60) if v3_delta60 else 0.0,
            }
        )

    md_lines = [
        f"# heavy 配对反事实回放诊断总表（总决策样本量={total_decisions}, 回放状态数={len(records)}）",
        "",
        "| 状态类别 | 总体频率 | 回放 N | 30s>0.1 | 60s持续>0.1 | 反转率 | Mean ΔC60 | P50 ΔC60 | P90 ΔC60 | v3偏离率 | v3偏离胜/败率 | v3均ΔC60 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["n"] == 0:
            md_lines.append(f"| {r['category']} | {r['freq_pct']:.2f}% | 0 | — | — | — | — | — | — | — | — | — |")
        else:
            md_lines.append(
                f"| {r['category']} | {r['freq_pct']:.2f}% | {r['n']} | "
                f"{r['pct_best30_gt_thr']:.1f}% | {r['pct_persistent']:.1f}% | "
                f"{r['pct_reversal_among_pos30']:.1f}% | {r['mean_best_d60']:+.2f} | "
                f"{r['p50_best_d60']:+.2f} | {r['p90_best_d60']:+.2f} | "
                f"{r['v3_dev_pct']:.1f}% | {r['v3_dev_win_pct']:.1f}% / {r['v3_dev_lose_pct']:.1f}% | "
                f"{r['v3_mean_d60']:+.2f} |"
            )

    md_lines.append("")
    md_lines.append("## 其他决策状态占比（未纳入反事实桶）")
    for k in sorted(bucket_counts):
        if k not in BUCKET_ORDER:
            md_lines.append(f"- `{k}`: {bucket_counts[k]} ({100.0 * bucket_counts[k] / max(total_decisions, 1):.2f}%)")

    summary = {
        "total_decisions": total_decisions,
        "num_replayed_states": len(records),
        "bucket_counts": bucket_counts,
        "rows": rows,
    }
    return summary, "\n".join(md_lines) + "\n"


def _run_pipeline(args: argparse.Namespace) -> dict:
    """运行 Stage 4 两阶段反事实回放主流水线（支持单元测试与命令行直接调用）。"""
    _ensure_cpp_backend(True)
    _raise_nofile_limit(262144)
    raw_config = _load_raw_config(args.config)
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    num_replay_workers = (
        int(args.workers)
        if args.workers is not None
        else max(1, len(args.seeds) * int(args.workers_per_seed))
    )
    use_mp = num_replay_workers > 1 or len(args.seeds) > 1
    num_futures = max(0, int(args.num_futures))

    # 1) Phase 1：每个 seed 仅扫描 1 次参考轨迹，生成全部关键状态紧凑上下文包
    t_scan0 = time.perf_counter()
    scan_results: list[dict] = []
    if not use_mp:
        for seed in args.seeds:
            scan_results.append(
                _scan_seed_reference(
                    (
                        raw_config,
                        None,
                        seed,
                        args.order_seed,
                        args.t_start,
                        args.t_end,
                        args.max_per_bucket_per_seed,
                        args.min_spacing_s,
                        str(args.v3_checkpoint) if args.v3_checkpoint else None,
                        tuple(args.buckets),
                        int(args.max_eval_cands),
                        bool(args.save_dataset is not None),
                    )
                )
            )
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        shared_table = SharedWalkerGeometryTable(raw_config, enabled=True)
        shared_table.__enter__()
    try:
        if use_mp:
            scan_tasks = [
                (
                    raw_config,
                    shared_table.spec,
                    seed,
                    args.order_seed,
                    args.t_start,
                    args.t_end,
                    args.max_per_bucket_per_seed,
                    args.min_spacing_s,
                    str(args.v3_checkpoint) if args.v3_checkpoint else None,
                    tuple(args.buckets),
                    int(args.max_eval_cands),
                    bool(args.save_dataset is not None),
                )
                for seed in args.seeds
            ]
            scan_workers = min(len(scan_tasks), num_replay_workers)
            with concurrent.futures.ProcessPoolExecutor(max_workers=scan_workers, mp_context=ctx) as pool:
                futs = [pool.submit(_scan_seed_reference, t) for t in scan_tasks]
                for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    sr = fut.result()
                    scan_results.append(sr)
                    print(
                        f"[counterfactual] phase1 scan {idx_done}/{len(futs)} done "
                        f"(seed={sr['seed']}, states={len(sr['key_states'])}, decisions={sr['total_decisions']})",
                        flush=True,
                    )
        scan_s = time.perf_counter() - t_scan0

        total_decisions = sum(int(sr["total_decisions"]) for sr in scan_results)
        agg_bucket_counts: Counter[str] = Counter()
        for sr in scan_results:
            for k, v in sr["bucket_counts"].items():
                agg_bucket_counts[k] += int(v)

        key_states: list[dict] = []
        for sr in scan_results:
            key_states.extend(sr["key_states"])
        key_states.sort(key=lambda st: (st["seed"], st["state_idx"]))

        # 2) Phase 2：构建扁平反事实分支队列，动态均衡派发至持久化 worker 池
        t_replay0 = time.perf_counter()
        state_packets = {
            (st["seed"], st["state_idx"]): st["state_packet"]
            for st in key_states
        }
        replay_tasks: list[tuple] = []
        for st in key_states:
            seed = st["seed"]
            s_idx = st["state_idx"]
            # future_idx=0 固定为名义 CRN 参考未来（future_salt=None）；num_futures>0 时附加独立随机未来
            future_specs: list[tuple[int, int | None]] = [(0, None)]
            for rep in range(1, num_futures + 1):
                salt = 10000000000 + seed * 1000000 + s_idx * 100 + (rep - 1)
                future_specs.append((rep, salt))
            for f_idx, f_salt in future_specs:
                for lbl, act_obj in st["cand_actions"]:
                    replay_tasks.append(
                        (seed, s_idx, f_idx, f_salt, lbl, act_obj, args.order_seed, args.h1_s, args.h2_s)
                    )

        outcomes_by_key: dict[tuple[int, int, int], dict[str, dict]] = defaultdict(dict)
        if not replay_tasks:
            pass
        elif not use_mp:
            _init_replay_worker(raw_config, None, state_packets)
            for t in replay_tasks:
                sd, si, fi, lbl, out = _execute_replay_task(t)
                outcomes_by_key[(sd, si, fi)][lbl] = out
        else:
            pool_workers = min(num_replay_workers, len(replay_tasks))
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=pool_workers,
                mp_context=ctx,
                initializer=_init_replay_worker,
                initargs=(raw_config, shared_table.spec, state_packets),
            ) as pool:
                futs = [pool.submit(_execute_replay_task, t) for t in replay_tasks]
                total_branches = len(futs)
                step_log = max(1, total_branches // 10)
                for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    sd, si, fi, lbl, out = fut.result()
                    outcomes_by_key[(sd, si, fi)][lbl] = out
                    if idx_done % step_log == 0 or idx_done == total_branches:
                        print(
                            f"[counterfactual] phase2 branch {idx_done}/{total_branches} done",
                            flush=True,
                        )
        replay_s = time.perf_counter() - t_replay0
    finally:
        if use_mp:
            shared_table.__exit__(None, None, None)

    # 3) 按 `(seed, state_idx, future_idx)` 复用单次基线结果并组装回放记录与训练集
    all_records: list[dict] = []
    all_dataset_samples: list[dict] = []
    max_self_err = 0.0
    for st in key_states:
        seed = st["seed"]
        s_idx = st["state_idx"]
        b_label = st["btrdr_action"]
        nominal_raw = outcomes_by_key[(seed, s_idx, 0)]
        action_outcomes: dict[str, dict] = {}
        base_out = nominal_raw[b_label]
        for lbl, _ in st["cand_actions"]:
            out = dict(nominal_raw[lbl])
            # 同一状态与同一未来下直接复用唯一基线动作的结果计算净收益
            out["delta_c30"] = 0.0 if lbl == b_label else (base_out["c_30"] - out["c_30"])
            out["delta_c60"] = 0.0 if lbl == b_label else (base_out["c_60"] - out["c_60"])
            action_outcomes[lbl] = out
        max_self_err = max(
            max_self_err,
            abs(action_outcomes[b_label]["delta_c30"]),
            abs(action_outcomes[b_label]["delta_c60"]),
        )

        rec: dict = {
            "seed": seed,
            "order_seed": st["order_seed"],
            "state_idx": s_idx,
            "time": st["time"],
            "step_index": st["step_index"],
            "k_flows": st["k_flows"],
            "flow_id": st["flow_id"],
            "category": st["category"],
            "min_life": st["min_life"],
            "rem_tx": st["rem_tx"],
            "num_valid_cands": st["num_valid_cands"],
            "btrdr_action": b_label,
            "v3_action": st["v3_action"],
            "actions": action_outcomes,
        }
        if num_futures > 0:
            futures_list = []
            for rep in range(1, num_futures + 1):
                f_raw = outcomes_by_key[(seed, s_idx, rep)]
                f_base = f_raw[b_label]
                f_acts = {}
                for lbl, _ in st["cand_actions"]:
                    fout = dict(f_raw[lbl])
                    fout["delta_c30"] = 0.0 if lbl == b_label else (f_base["c_30"] - fout["c_30"])
                    fout["delta_c60"] = 0.0 if lbl == b_label else (f_base["c_60"] - fout["c_60"])
                    f_acts[lbl] = fout
                futures_list.append({"future_idx": rep - 1, "actions": f_acts})
            rec["futures"] = futures_list
        all_records.append(rec)

        dmeta = st["dataset_meta"]
        if dmeta is not None:
            opt_slot_map = dmeta["opt_slot_map"]
            eval_actions = []
            for lbl, act_obj in st["cand_actions"]:
                slot = opt_slot_map.get((act_obj.kind.value, act_obj.path))
                if slot is None:
                    continue
                out = action_outcomes[lbl]
                eval_actions.append(
                    {
                        "slot": int(slot),
                        "label": lbl,
                        "delta_c30": float(out["delta_c30"]),
                        "delta_c60": float(out["delta_c60"]),
                        "delta_wait60": float(base_out["wait_60"] - out["wait_60"]),
                        "delta_int60": float(base_out["int_60"] - out["int_60"]),
                    }
                )
            all_dataset_samples.append(
                {
                    "graph": dmeta["graph"],
                    "flow_index": dmeta["flow_index"],
                    "mask": dmeta["mask"],
                    "btrdr_ref_slot": dmeta["btrdr_ref_slot"],
                    "category": dmeta["category"],
                    "seed": dmeta["seed"],
                    "time": dmeta["time"],
                    "eval_actions": eval_actions,
                }
            )

    with (out_dir / "replay_records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary, md_text = summarize_records(all_records, total_decisions, dict(agg_bucket_counts))
    summary["wall_seconds"] = time.perf_counter() - t0
    summary["scan_seconds"] = scan_s
    summary["replay_seconds"] = replay_s
    summary["num_branches"] = len(replay_tasks)
    summary["max_self_crn_err"] = max_self_err
    (out_dir / "summary_table.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary_table.md").write_text(md_text, encoding="utf-8")

    if args.save_dataset is not None:
        args.save_dataset.parent.mkdir(parents=True, exist_ok=True)
        torch.save(all_dataset_samples, args.save_dataset)
        pos_cnt = 0
        for item in all_dataset_samples:
            ref_s = int(item["btrdr_ref_slot"])
            best_g = 0.0
            for ea in item["eval_actions"]:
                if int(ea["slot"]) == ref_s:
                    continue
                g = min(ea["delta_c30"], ea["delta_c60"])
                if g > best_g:
                    best_g = g
            if best_g > 2.0:
                pos_cnt += 1
        print(
            f"[counterfactual] saved dataset={args.save_dataset} n_samples={len(all_dataset_samples)} "
            f"pos_gain_gt2={pos_cnt} no_strong_double_window_gain={len(all_dataset_samples) - pos_cnt}",
            flush=True,
        )
    print(
        f"\n[counterfactual] wall={summary['wall_seconds']:.1f}s (scan={scan_s:.1f}s, replay={replay_s:.1f}s, "
        f"branches={len(replay_tasks)}) max_self_crn_err={max_self_err:.3e}",
        flush=True,
    )
    print(md_text, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v3-checkpoint", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106, 107, 108])
    parser.add_argument("--order-seed", type=int, default=17)
    parser.add_argument("--workers-per-seed", type=int, default=8)
    parser.add_argument("--workers", type=int, default=None, help="Phase 2 总并发 worker 数（默认 seeds*workers_per_seed）")
    parser.add_argument("--t-start", type=float, default=60.0)
    parser.add_argument("--t-end", type=float, default=400.0)
    parser.add_argument("--max-per-bucket-per-seed", type=int, default=8)
    parser.add_argument("--min-spacing-s", type=float, default=15.0)
    parser.add_argument("--h1-s", type=float, default=30.0)
    parser.add_argument("--h2-s", type=float, default=60.0)
    parser.add_argument("--num-futures", type=int, default=0, help="附加多随机未来数（0 表示仅名义 CRN 未来）")
    parser.add_argument("--buckets", type=str, nargs="+", default=list(BUCKET_ORDER))
    parser.add_argument("--max-eval-cands", type=int, default=3)
    parser.add_argument("--save-dataset", type=Path, default=None)
    args = parser.parse_args()
    _run_pipeline(args)


if __name__ == "__main__":
    main()
