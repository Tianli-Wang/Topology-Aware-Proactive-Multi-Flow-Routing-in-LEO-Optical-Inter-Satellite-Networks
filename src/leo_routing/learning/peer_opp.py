"""决策前因果同伴机会成本特征提取模块。

在轮内顺序逐流决策中，针对当前待决策流 `fid` 的每个动作槽位，严格仅基于当前快照
中尚未决策且直接共享物理终端（从而可能形成端口或并发槽位竞争）的同伴流，构造 5 维
因果特征向量 `[log1p(own_delta_s), log1p(peer_delay_s), peer_lost_frac, peer_stranded, hits_last_slot]`：

1. `log1p(own_delta_s)`：本动作相对当前流自身最快可用候选路径的期望就绪时延增量；
2. `log1p(peer_delay_s)`：若本流抢占路径上的新增边/终端，直接竞争同伴流因被迫绕行
   或排队等待释放所增加的总期望就绪延迟对数；
3. `peer_lost_frac`：各竞争同伴失去的当前合法候选比例之和（封顶 4.0）；
4. `peer_stranded`：被彻底堵死当前全部合法候选（只能等待释放）的竞争同伴计数（封顶 4.0）；
5. `hits_last_slot`：本动作是否触及至少一条会阻断竞争同伴候选的满槽边或互斥终端（0.0/1.0）。

所有特征严格遵守因果边界：仅消费当前快照几何可用性、名义/条件 FOU-PAT 就绪特征、
当前流剩余业务量及未决流候选池，绝不窥探未来新流到达或随机 PAT 倒计时；对于 `KEEP`、
`CANCEL`、唯一合法动作（强迫样本）及非法动作，严格返回全零向量。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from leo_routing.core.models import Action, ActionKind, Snapshot
from .graph import _cached_path_readiness

PEER_OPP_DIM: int = 5


def _edge_endpoints(edge) -> tuple[tuple[int, int], tuple[int, int]]:
    """提取物理边两端激光终端标识 `(node, terminal_slot)`。"""
    return (edge.i, edge.k), (edge.j, edge.m)


def _needs_proactive_routing(
    snapshot: Snapshot,
    flow,
    *,
    use_lookahead: bool,
    proactive_trigger_s: float,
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
    rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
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
) -> torch.Tensor:
    """提取流 `fid` 各动作槽位的 5 维因果同伴机会成本特征，返回 `(len(options), 5)` FP32 张量。"""
    num_opts = len(options)
    out = torch.zeros((num_opts, PEER_OPP_DIM), dtype=torch.float32)
    if num_opts == 0 or sum(1 for ok in valid_flags if ok) <= 1:
        return out

    valid_routes: list[tuple[int, tuple]] = [
        (idx, opt.path)
        for idx, (opt, ok) in enumerate(zip(options, valid_flags))
        if ok and opt.kind == ActionKind.ROUTE and opt.path
    ]
    if not valid_routes:
        return out

    flow_a = snapshot.flows[fid]
    rem_tx_a = flow_a.remaining_data / max(flow_a.rate, 1e-6)
    old_edges_a = set((flow_a.service_path or ()) + (flow_a.target_path or ()))

    # 1) 复用轮内 FOU-PAT 就绪缓存，计算自身各合法候选路径期望就绪时间与最邻近基准
    own_ready_map: dict[int, float] = {}
    own_terms: set[tuple[int, int]] = set()
    min_own_ready = math.inf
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
        for edge in path:
            t0, t1 = _edge_endpoints(edge)
            own_terms.add(t0)
            own_terms.add(t1)
    if not math.isfinite(min_own_ready):
        min_own_ready = 0.0

    # 2) 筛选尚未决策、确实需要路由且至少共用一个物理终端的直接竞争同伴
    # 说明：sample_round 每步决策后都会从 snapshot.candidates 删除已决流，
    # 因此当前 snapshot.candidates 中除 fid 外的条目均属于本轮后续未决流。
    peer_infos: list[tuple[float, list[tuple[tuple, set, float]]]] = []
    for peer_fid, peer_paths in snapshot.candidates.items():
        if peer_fid == fid or not peer_paths:
            continue
        flow_b = snapshot.flows.get(peer_fid)
        if flow_b is None or not _needs_proactive_routing(
            snapshot,
            flow_b,
            use_lookahead=use_lookahead,
            proactive_trigger_s=proactive_trigger_s,
        ):
            continue
        # 粗筛：同伴候选至少经过本流候选涉及的一个物理终端，否则不可能产生首跳/中继/末跳竞争
        touches_own = False
        for q in peer_paths:
            for edge in q:
                if (edge.i, edge.k) in own_terms or (edge.j, edge.m) in own_terms:
                    touches_own = True
                    break
            if touches_own:
                break
        if not touches_own:
            continue

        peer_opts = [Action.route(q) for q in peer_paths]
        peer_valid = _can_preview_batch(env, snapshot, peer_fid, peer_opts)
        old_edges_b = set((flow_b.service_path or ()) + (flow_b.target_path or ()))
        valid_q_entries: list[tuple[tuple, set, float]] = []
        before_ready_b = math.inf
        for q, q_ok in zip(peer_paths, peer_valid):
            if not q_ok or not q:
                continue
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
            # 仅关注会新占用的边；同伴自身原持有边不会因本流新占而丢失
            new_edges_b = {e for e in q if e not in old_edges_b}
            valid_q_entries.append((q, new_edges_b, q_ready))

        if valid_q_entries and math.isfinite(before_ready_b):
            peer_infos.append((before_ready_b, valid_q_entries))

    occupied_slots = snapshot.occupied_slots
    channel_slots = snapshot.channel_slots
    horizon = max(0.0, float(snapshot.horizon))

    # 3) 逐合法候选槽位评估“自身边际等待 + 直接竞争同伴被阻断导致的延迟/丢路/受困”
    for idx, path in valid_routes:
        own_ready_p = own_ready_map[idx]
        own_delta_s = max(0.0, own_ready_p - min_own_ready)
        if not peer_infos:
            out[idx, 0] = math.log1p(own_delta_s)
            continue

        unchanged = path == flow_a.target_path or (
            path == flow_a.service_path and flow_a.target_path is None
        )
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

        if not added_edges_a:
            out[idx, 0] = math.log1p(own_delta_s)
            continue

        # 因果持有释放代理时长：不超过窗口、自身就绪加传输余量与路径物理寿命下界
        if use_lookahead:
            min_life_p = min(
                (snapshot.future_lifetime.get(e, 0.0) for e in path),
                default=horizon,
            )
            release_proxy_a = max(0.0, min(horizon, min_life_p, own_ready_p + rem_tx_a))
        else:
            release_proxy_a = max(0.0, min(horizon, own_ready_p + rem_tx_a))

        peer_delay_s = 0.0
        peer_lost_frac = 0.0
        peer_stranded = 0.0
        hits_last_slot = 0.0

        for before_ready_b, valid_q_entries in peer_infos:
            n_before = len(valid_q_entries)
            n_left = 0
            best_surviving_ready = math.inf
            for _q, new_edges_b, q_ready in valid_q_entries:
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

        out[idx, 0] = math.log1p(own_delta_s)
        out[idx, 1] = math.log1p(peer_delay_s)
        out[idx, 2] = min(peer_lost_frac, 4.0)
        out[idx, 3] = min(peer_stranded, 4.0)
        out[idx, 4] = hits_last_slot

    return out
