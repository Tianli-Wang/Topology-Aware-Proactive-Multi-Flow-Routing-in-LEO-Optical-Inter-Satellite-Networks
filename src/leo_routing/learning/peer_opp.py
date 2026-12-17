"""决策前因果同伴机会成本特征提取模块。

在轮内顺序逐流决策中，针对当前待决策流 `fid` 的每个动作槽位，严格仅基于当前快照
中尚未决策且直接共享物理终端或并发边槽位的同伴流，构造 8 维因果特征向量
`[log1p(own_delta_s), log1p(peer_delay_s), peer_lost_frac, peer_stranded, hits_last_slot, is_expiring, own_expiring_urgency, peer_unblock_relief]`：

1. `log1p(own_delta_s)`：本动作相对当前流自身最快可用候选路径的期望就绪时延增量；
2. `log1p(peer_delay_s)`：若本流抢占路径上的新增边/终端，直接竞争同伴流因被迫绕行
   或排队等待释放所增加的总期望就绪延迟对数；
3. `peer_lost_frac`：各竞争同伴失去的当前合法候选比例之和（封顶 4.0）；
4. `peer_stranded`：被彻底堵死当前全部合法候选（只能等待释放）的竞争同伴计数（封顶 4.0）；
5. `hits_last_slot`：本动作是否触及至少一条会阻断竞争同伴候选的满槽边或互斥终端（0.0/1.0）；
6. `is_expiring`：当前流是否处于临期主动预切换状态（已有在服路径、无在建目标、
   剩余寿命 <= `expiring_trigger_s` 且剩余传输时间 > 剩余寿命，0.0/1.0）；
7. `own_expiring_urgency`：当前流的临期断链紧迫度 `[0, 1]`（临期越近越趋近 1.0，否则 0.0）；
8. `peer_unblock_relief`：若本在服流切换至本候选路径并释放原有冲突边/终端，能够立即解开
   多少条当前存在受阻可用候选（或全候选受困）的竞争同伴流（取 `log1p(min(count, 8.0))`）。

所有特征严格遵守因果边界：仅消费当前快照几何可用性、名义/条件 FOU-PAT 就绪特征、
当前流剩余业务量、当前占用槽位与未决流候选池，绝不窥探未来新流到达或随机 PAT 倒计时；
对于 `KEEP`、`CANCEL`、唯一合法动作（强迫样本）及非法动作，严格返回全零向量。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from leo_routing.core.models import Action, ActionKind, Snapshot
from .graph import _cached_path_readiness

LEGACY_PEER_OPP_DIM: int = 5
PEER_OPP_DIM: int = 8
HETBW_PEER_OPP_DIM: int = 12
COOP_HETBW_PEER_OPP_DIM: int = 13
CRITIC_BW_FLOW_DIM: int = 4


def _effective_rate(env, flow, path) -> float:
    """读取流在指定路径上的瓶颈受限有效速率；均质环境或无方法时回落到 flow.rate。"""
    fn = getattr(env, "path_effective_rate", None)
    if fn is not None:
        return float(fn(flow, path))
    return float(flow.rate)


def _bottleneck_bw(env, flow, path) -> float:
    """读取路径最小物理链路带宽；均质环境或无方法时回落到 flow.rate。"""
    fn = getattr(env, "path_bottleneck_bandwidth", None)
    if fn is not None:
        bn = fn(path)
        if bn is not None:
            return float(bn)
    return float(flow.rate)


def _edge_endpoints(edge) -> tuple[tuple[int, int], tuple[int, int]]:
    """提取物理边两端激光终端标识 `(node, terminal_slot)`。"""
    return (edge.i, edge.k), (edge.j, edge.m)


def _needs_proactive_routing(
    snapshot: Snapshot,
    flow,
    *,
    use_lookahead: bool,
    proactive_trigger_s: float,
    env=None,
) -> bool:
    """判断尚未决策的同伴流在当前轮是否确有选路/主动重路由需求。"""
    if flow.target_path is not None:
        return False
    if flow.service_path is None:
        return True
    if not use_lookahead:
        return False
    min_life = min(
        (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
        default=0.0,
    )
    eff_rate = _effective_rate(env, flow, flow.service_path)
    rem_tx = flow.remaining_data / max(eff_rate, 1e-6)
    return min_life <= proactive_trigger_s and rem_tx > min_life


def _can_preview_batch(env, snapshot: Snapshot, fid: int, actions: Sequence[Action]) -> list[bool]:
    """统一物理可行性预检入口，优先走 `RoutingEnv.can_preview_actions` 批量核验。"""
    batch_fn = getattr(env, "can_preview_actions", None)
    if batch_fn is not None:
        return list(batch_fn(snapshot, fid, actions))
    single_fn = getattr(env, "can_preview_action", None)
    if single_fn is not None:
        return [bool(single_fn(snapshot, fid, act)) for act in actions]
    return [env.preview_action(snapshot, fid, act) is not None for act in actions]


def compute_peer_opp_features(
    env,
    snapshot: Snapshot,
    fid: int,
    options: Sequence[Action],
    valid_flags: Sequence[bool],
    *,
    readiness_cache: dict | None = None,
    use_lookahead: bool = True,
    proactive_trigger_s: float = 5.0,
    expiring_trigger_s: float = 10.0,
    out_dim: int = PEER_OPP_DIM,
) -> torch.Tensor:
    """提取流 `fid` 各动作槽位的因果同伴机会成本与自身紧迫度特征，返回 `(len(options), out_dim)` FP32 张量。

    当 `out_dim >= 13`（`COOP_HETBW_PEER_OPP_DIM`）时，额外追加第 13 维 `[12] bw_upgrade_gain`：
    仅当当前流已有在服路径、无在建目标、且切换到严格提升有效速率（`> 1.01 * eff_srv`）的新路径时激活，
    取值 `min(1.0, (eff_rate_p - eff_srv_a) / flow.rate)`；其余槽位恒为 `0.0`。
    """
    feat_dim = int(out_dim)
    if feat_dim <= 0 or feat_dim > COOP_HETBW_PEER_OPP_DIM:
        raise ValueError(f"out_dim 必须位于 [1, {COOP_HETBW_PEER_OPP_DIM}]，当前为 {feat_dim}")
    alloc_dim = max(PEER_OPP_DIM, feat_dim)
    num_opts = len(options)
    full = torch.zeros((num_opts, alloc_dim), dtype=torch.float32)
    if num_opts == 0 or sum(1 for ok in valid_flags if ok) <= 1:
        return full[:, :feat_dim]

    valid_routes: list[tuple[int, tuple]] = [
        (idx, opt.path)
        for idx, (opt, ok) in enumerate(zip(options, valid_flags))
        if ok and opt.kind == ActionKind.ROUTE and opt.path
    ]
    if not valid_routes:
        return full[:, :feat_dim]

    flow_a = snapshot.flows[fid]
    eff_srv_a = _effective_rate(env, flow_a, flow_a.service_path) if flow_a.service_path else float(flow_a.rate)
    rem_tx_a = flow_a.remaining_data / max(eff_srv_a, 1e-6)
    srv_edges_a = set(flow_a.service_path or ())
    old_edges_a = set((flow_a.service_path or ()) + (flow_a.target_path or ()))

    # 预先计算当前流自身临期状态 [5] 与紧迫度 [6]（严格仅在在服且未建目标时激活）
    is_expiring_a = 0.0
    own_urgency_a = 0.0
    if flow_a.service_path is not None and flow_a.target_path is None and use_lookahead:
        min_life_a = min(
            (snapshot.future_lifetime.get(e, 0.0) for e in flow_a.service_path),
            default=0.0,
        )
        trig_s = max(float(expiring_trigger_s), 1e-6)
        if min_life_a <= float(expiring_trigger_s) and rem_tx_a > min_life_a:
            is_expiring_a = 1.0
            own_urgency_a = max(0.0, min(1.0, 1.0 - min_life_a / trig_s))

    occupied_slots = snapshot.occupied_slots
    channel_slots = snapshot.channel_slots
    horizon = max(0.0, float(snapshot.horizon))

    # 构造当前已被激活边占用的终端映射表，用于判断同伴受阻候选是否因本流独享终端所致
    active_term_owner: dict[tuple[int, int], object] = {}
    if srv_edges_a:
        for edge, cnt in occupied_slots.items():
            if cnt > 0:
                t0, t1 = _edge_endpoints(edge)
                active_term_owner[t0] = edge
                active_term_owner[t1] = edge

    # 1) 复用轮内 FOU-PAT 就绪缓存，计算自身各合法候选路径期望就绪时间与最邻近基准
    own_ready_map: dict[int, float] = {}
    own_eff_rate_map: dict[int, float] = {}
    own_bn_bw_map: dict[int, float] = {}
    own_tx_time_map: dict[int, float] = {}
    own_terms: set[tuple[int, int]] = set()
    min_own_ready = math.inf
    min_own_tx_time = math.inf
    max_own_bn_bw = float(flow_a.rate)
    need_bw_dims = feat_dim > PEER_OPP_DIM
    for idx, path in valid_routes:
        ready_s = float(
            _cached_path_readiness(
                snapshot,
                path,
                use_lookahead=use_lookahead,
                readiness_cache=readiness_cache,
            )["expected_ready_s"]
        )
        own_ready_map[idx] = ready_s
        if ready_s < min_own_ready:
            min_own_ready = ready_s
        if need_bw_dims:
            eff_r = _effective_rate(env, flow_a, path)
            bn_bw = _bottleneck_bw(env, flow_a, path)
            tx_t = flow_a.remaining_data / max(eff_r, 1e-6)
            own_eff_rate_map[idx] = eff_r
            own_bn_bw_map[idx] = bn_bw
            own_tx_time_map[idx] = tx_t
            if tx_t < min_own_tx_time:
                min_own_tx_time = tx_t
            if bn_bw > max_own_bn_bw:
                max_own_bn_bw = bn_bw
        for edge in path:
            t0, t1 = _edge_endpoints(edge)
            own_terms.add(t0)
            own_terms.add(t1)
    if not math.isfinite(min_own_ready):
        min_own_ready = 0.0
    if not math.isfinite(min_own_tx_time):
        min_own_tx_time = 0.0

    srv_terms_a: set[tuple[int, int]] = set()
    for edge in srv_edges_a:
        t0, t1 = _edge_endpoints(edge)
        srv_terms_a.add(t0)
        srv_terms_a.add(t1)
    filter_terms = own_terms | srv_terms_a

    # 2) 筛选尚未决策、确实需要路由且至少共用一个物理终端的直接竞争同伴
    # 说明：sample_round 每步决策后都会从 snapshot.candidates 删除已决流，
    # 因此当前 snapshot.candidates 中除 fid 外的条目均属于本轮后续未决流。
    peer_infos: list[tuple[float, float, list[tuple[tuple, set, float, float]]]] = []
    # 记录“仅因占用了 flow_a 在服路径边/独享终端而暂时受阻、释放后即可恢复可用”的同伴候选
    # 元素为 list[list[tuple[new_edges_b, req_rel_edges, req_free_terms]]]
    releasable_peers: list[list[tuple[set, set, set[tuple[int, int]]]]] = []
    for peer_fid, peer_paths in snapshot.candidates.items():
        if peer_fid == fid or not peer_paths:
            continue
        flow_b = snapshot.flows.get(peer_fid)
        if flow_b is None or not _needs_proactive_routing(
            snapshot,
            flow_b,
            use_lookahead=use_lookahead,
            proactive_trigger_s=proactive_trigger_s,
            env=env,
        ):
            continue
        # 粗筛：同伴候选至少经过本流候选或本流在服路径涉及的一个物理终端
        touches_scope = False
        for q in peer_paths:
            for edge in q:
                if (edge.i, edge.k) in filter_terms or (edge.j, edge.m) in filter_terms:
                    touches_scope = True
                    break
            if touches_scope:
                break
        if not touches_scope:
            continue

        peer_opts = [Action.route(q) for q in peer_paths]
        peer_valid = _can_preview_batch(env, snapshot, peer_fid, peer_opts)
        old_edges_b = set((flow_b.service_path or ()) + (flow_b.target_path or ()))
        valid_q_entries: list[tuple[tuple, set, float, float]] = []
        blocked_q_entries: list[tuple[set, set, set[tuple[int, int]]]] = []
        before_ready_b = math.inf
        before_tx_b = math.inf
        for q, q_ok in zip(peer_paths, peer_valid):
            if not q:
                continue
            new_edges_b = {e for e in q if e not in old_edges_b}
            if q_ok:
                q_ready = float(
                    _cached_path_readiness(
                        snapshot,
                        q,
                        use_lookahead=use_lookahead,
                        readiness_cache=readiness_cache,
                    )["expected_ready_s"]
                )
                if q_ready < before_ready_b:
                    before_ready_b = q_ready
                q_tx_time = (
                    flow_b.remaining_data / max(_effective_rate(env, flow_b, q), 1e-6)
                    if need_bw_dims
                    else 0.0
                )
                if q_tx_time < before_tx_b:
                    before_tx_b = q_tx_time
                # 仅关注会新占用的边；同伴自身原持有边不会因本流新占而丢失
                valid_q_entries.append((q, new_edges_b, q_ready, q_tx_time))
            elif srv_edges_a and new_edges_b:
                # 仅当本流存在可释放的在服路径时，分析受阻候选是否仅被本流资源卡住
                if not all(snapshot.available.get(e, False) for e in q):
                    continue
                req_rel_edges: set = set()
                req_free_terms: set[tuple[int, int]] = set()
                unreleasable = False
                for eq in new_edges_b:
                    if channel_slots is not None and occupied_slots.get(eq, 0) >= channel_slots:
                        if eq in srv_edges_a and occupied_slots.get(eq, 0) == channel_slots:
                            req_rel_edges.add(eq)
                        else:
                            unreleasable = True
                            break
                    for t_ep in _edge_endpoints(eq):
                        holder = active_term_owner.get(t_ep)
                        if holder is not None and holder != eq:
                            if holder in srv_edges_a and occupied_slots.get(holder, 0) <= 1:
                                req_rel_edges.add(holder)
                                req_free_terms.add(t_ep)
                            else:
                                unreleasable = True
                                break
                    if unreleasable:
                        break
                if not unreleasable and (req_rel_edges or req_free_terms):
                    blocked_q_entries.append((new_edges_b, req_rel_edges, req_free_terms))

        if valid_q_entries and math.isfinite(before_ready_b):
            peer_infos.append((before_ready_b, before_tx_b if math.isfinite(before_tx_b) else 0.0, valid_q_entries))
        if blocked_q_entries:
            releasable_peers.append(blocked_q_entries)

    # 3) 逐合法候选槽位评估“自身边际等待 + 同伴受阻惩罚 + 自身临期紧迫度 + 主动让路解堵收益”
    for idx, path in valid_routes:
        own_ready_p = own_ready_map[idx]
        own_delta_s = max(0.0, own_ready_p - min_own_ready)
        full[idx, 0] = math.log1p(own_delta_s)
        full[idx, 5] = is_expiring_a
        full[idx, 6] = own_urgency_a
        if need_bw_dims:
            eff_rate_p = own_eff_rate_map[idx]
            bn_bw_p = own_bn_bw_map[idx]
            tx_time_p = own_tx_time_map[idx]
            req_rate_a = max(float(flow_a.rate), 1e-6)
            # [8] 自身带宽满足比 r_eff / r_flow ∈ (0, 1]
            full[idx, 8] = min(1.0, eff_rate_p / req_rate_a)
            # [9] 自身相对最快可用路由的传输耗时惩罚 log1p(Δτ_tx)
            full[idx, 9] = math.log1p(max(0.0, tx_time_p - min_own_tx_time))
            # [10] 过配高带宽浪费率（例如小老鼠流抢占远超其需求的 2Mbps 高速同轨链路）
            full[idx, 10] = max(0.0, (bn_bw_p - float(flow_a.rate)) / max(max_own_bn_bw, req_rate_a))

        unchanged = path == flow_a.target_path or (
            path == flow_a.service_path and flow_a.target_path is None
        )
        if (
            feat_dim >= COOP_HETBW_PEER_OPP_DIM
            and flow_a.service_path is not None
            and flow_a.target_path is None
            and not unchanged
            and eff_rate_p > 1.01 * eff_srv_a
        ):
            # [12] bw_upgrade_gain：降速在服流切至更高有效交付速率路径时的严格因果带宽收益占比
            full[idx, 12] = min(1.0, (eff_rate_p - eff_srv_a) / req_rate_a)
        if unchanged:
            added_edges_a: set = set()
            added_term_owner: dict[tuple[int, int], object] = {}
        else:
            added_edges_a = {e for e in path if e not in old_edges_a}
            added_term_owner = {}
            for edge in added_edges_a:
                t0, t1 = _edge_endpoints(edge)
                added_term_owner[t0] = edge
                added_term_owner[t1] = edge

        # [7] peer_unblock_relief：统计切到此路后能释放原拥堵资源、立即解锁多少竞争同伴
        if releas_exists := bool(releasable_peers and srv_edges_a and not unchanged):
            del releas_exists
            rel_edges = srv_edges_a - set(path)
            if rel_edges:
                path_terms = {t for e in path for t in _edge_endpoints(e)}
                unblocked_cnt = 0
                for b_entries in releasable_peers:
                    peer_unlocked = False
                    for new_edges_b, req_rel_edges, req_free_terms in b_entries:
                        if not (req_rel_edges <= rel_edges) or not req_free_terms.isdisjoint(path_terms):
                            continue
                        # 同时确认释放后，本候选路径自身新占用的边/终端不会重新挡住该路
                        reblocked = False
                        for eq in new_edges_b:
                            if (
                                eq in added_edges_a
                                and channel_slots is not None
                                and occupied_slots.get(eq, 0) + 1 >= channel_slots
                            ):
                                reblocked = True
                                break
                            for t_ep in _edge_endpoints(eq):
                                owner_new = added_term_owner.get(t_ep)
                                if owner_new is not None and owner_new != eq:
                                    reblocked = True
                                    break
                            if reblocked:
                                break
                        if not reblocked:
                            peer_unlocked = True
                            break
                    if peer_unlocked:
                        unblocked_cnt += 1
                if unblocked_cnt > 0:
                    full[idx, 7] = math.log1p(min(float(unblocked_cnt), 8.0))

        if not peer_infos or not added_edges_a:
            continue

        # 因果持有释放代理时长：不超过窗口、自身就绪加传输余量与路径物理寿命下界
        rem_tx_p = own_tx_time_map[idx] if need_bw_dims else (flow_a.remaining_data / max(_effective_rate(env, flow_a, path), 1e-6))
        if use_lookahead:
            min_life_p = min(
                (snapshot.future_lifetime.get(e, 0.0) for e in path),
                default=horizon,
            )
            release_proxy_a = max(0.0, min(horizon, min_life_p, own_ready_p + rem_tx_p))
        else:
            release_proxy_a = max(0.0, min(horizon, own_ready_p + rem_tx_p))

        peer_delay_s = 0.0
        peer_lost_frac = 0.0
        peer_stranded = 0.0
        hits_last_slot = 0.0
        peer_bw_starve_s = 0.0

        for before_ready_b, before_tx_b, valid_q_entries in peer_infos:
            n_before = len(valid_q_entries)
            n_left = 0
            best_surviving_ready = math.inf
            best_surviving_tx = math.inf
            for _q, new_edges_b, q_ready, q_tx_time in valid_q_entries:
                blocked = False
                for eq in new_edges_b:
                    # 条件 1：同边并发槽位被本流占满（占据该边最后可用槽位）
                    if (
                        eq in added_edges_a
                        and channel_slots is not None
                        and occupied_slots.get(eq, 0) + 1 >= channel_slots
                    ):
                        blocked = True
                        break
                    # 条件 2：异向物理边抢占同一激光终端
                    owner0 = added_term_owner.get((eq.i, eq.k))
                    if owner0 is not None and owner0 != eq:
                        blocked = True
                        break
                    owner1 = added_term_owner.get((eq.j, eq.m))
                    if owner1 is not None and owner1 != eq:
                        blocked = True
                        break
                if blocked:
                    hits_last_slot = 1.0
                else:
                    n_left += 1
                    if q_ready < best_surviving_ready:
                        best_surviving_ready = q_ready
                    if need_bw_dims and q_tx_time < best_surviving_tx:
                        best_surviving_tx = q_tx_time

            if n_left < n_before:
                # 若同伴有绕行路仍可就绪，对比绕行耗时与等待本流释放后再重连原最优路；
                # 若同伴全部候选被堵死，则只能等待 release_proxy_a 后恢复就绪。
                wait_release_ready = release_proxy_a + before_ready_b
                best_after = (
                    min(wait_release_ready, best_surviving_ready)
                    if n_left > 0
                    else wait_release_ready
                )
                peer_delay_s += max(0.0, best_after - before_ready_b)
                peer_lost_frac += (n_before - n_left) / float(n_before)
                if n_left == 0:
                    peer_stranded += 1.0
                elif need_bw_dims and math.isfinite(best_surviving_tx):
                    # [11] 堵掉同伴最快路使其被迫降级至窄瓶颈绕行所增加的传输时延
                    peer_bw_starve_s += max(0.0, best_surviving_tx - before_tx_b)

        full[idx, 1] = math.log1p(peer_delay_s)
        full[idx, 2] = min(peer_lost_frac, 4.0)
        full[idx, 3] = min(peer_stranded, 4.0)
        full[idx, 4] = hits_last_slot
        if need_bw_dims:
            full[idx, 11] = math.log1p(peer_bw_starve_s)

    return full[:, :feat_dim]


def compute_critic_bw_flow_features(
    env,
    snapshot: Snapshot,
    flow_ids: Sequence[int],
) -> torch.Tensor:
    """为集中式 Critic 提取每条流的 4 维真实瓶颈带宽与有效剩余传输时长特征，返回 `(N_flow, 4)`。

    不改动 C++17 图编码器固定 20/18/18 维特征，单独补充在纯 PyTorch 侧运行的广延流级状态向量：
    - `[0] eff_ratio_srv`: 在服路径受瓶颈受限的有效速率占比 `min(1, r_eff(srv) / r_flow)`（无在服路时为 `0.0`）；
    - `[1] log1p(rem_tx_eff)`: 按真实有效速率计算的实际剩余传输时长对数 `log1p(rem / r_eff)`（等待流取标称耗时）；
    - `[2] log1p(rem_tx_excess)`: 因当前在服路径处于低带宽瓶颈（如 `0.4 Mbps`）相对理想速率额外拖延的传输时长对数；
    - `[3] best_cand_ratio`: 当前候选池中物理可行/可选路径的最大带宽满足比，反映后续可迁往高速主干的潜力。
    """
    n_flows = len(flow_ids)
    out = torch.zeros((n_flows, CRITIC_BW_FLOW_DIM), dtype=torch.float32)
    if n_flows == 0:
        return out
    for row_idx, fid in enumerate(flow_ids):
        flow = snapshot.flows.get(fid)
        if flow is None:
            continue
        req_rate = max(float(flow.rate), 1e-6)
        rem_tx_nom = float(flow.remaining_data) / req_rate
        if flow.service_path:
            eff_srv = _effective_rate(env, flow, flow.service_path)
            eff_ratio_srv = min(1.0, eff_srv / req_rate)
            rem_tx_eff = float(flow.remaining_data) / max(eff_srv, 1e-6)
            rem_tx_excess = max(0.0, rem_tx_eff - rem_tx_nom)
        else:
            eff_ratio_srv = 0.0
            rem_tx_eff = rem_tx_nom
            rem_tx_excess = 0.0

        cands = snapshot.candidates.get(fid, ())
        best_cand_ratio = eff_ratio_srv
        if cands:
            max_cand = 0.0
            has_cand = False
            for path in cands:
                if not path:
                    continue
                has_cand = True
                ratio = min(1.0, _effective_rate(env, flow, path) / req_rate)
                if ratio > max_cand:
                    max_cand = ratio
            if has_cand:
                best_cand_ratio = max(best_cand_ratio, max_cand)

        out[row_idx, 0] = eff_ratio_srv
        out[row_idx, 1] = math.log1p(max(0.0, rem_tx_eff))
        out[row_idx, 2] = math.log1p(rem_tx_excess)
        out[row_idx, 3] = best_cand_ratio
    return out
