"""异构图分块不连通超图合并与 GPU/CPU 批量前向计算引擎。

从 experiment/gate2.py 抽离为 learning 层公共组件，同时支持 Gate 2 与 Phase 3 大规模并发：
1. 无损合并多张独立快照异构图为分块不连通超图（_merge_disjoint_graphs）；
2. 自适应双维度分块：同时约束单块图数上限 chunk_size 与需求边数上限 max_demands_per_chunk，
   防止 r2_attention 的 O(U^2) 掩码矩阵或高并发千星批训练在单卡（如 12 GB 4070 Ti）上显存溢出；
3. 预迁移块缓存（_prepare_critic_chunks / _prepare_actor_chunks），避免多个 PPO epoch 重复 H2D 传输。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .graph import HETERO_DEMAND_DIM, HeteroGraphInput
from .hetero_model import (
    HeteroFlowActorCritic,
    _distinct_port_competitor_counts,
    _scatter_mean,
    apply_peer_and_hierarchical_logits,
)
from .peer_opp import PEER_OPP_DIM

_BATCHED_ARCHES: tuple[str, ...] = ("r3_hetero", "r2_attention")


def _split_graph_indices(
    graphs: list[HeteroGraphInput],
    chunk_size: int = 32,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[int, int]]:
    """按最大图数与最大需求边数切分分块区间，始终保证每块至少包含 1 张图。"""
    n = len(graphs)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = start
        d_acc = 0
        while end < n and (end - start) < chunk_size:
            d_cnt = int(graphs[end].demand_flow_idx.shape[0])
            if (
                max_demands_per_chunk is not None
                and end > start
                and d_acc + d_cnt > max_demands_per_chunk
            ):
                break
            d_acc += d_cnt
            end += 1
        spans.append((start, end))
        start = end
    return spans


def _merge_disjoint_graphs(
    graphs: list[HeteroGraphInput],
) -> tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, list[int], list[tuple[int, int]]]:
    """将多个互不相交的异构图无损拼接为一个分块不连通超图，保持 R3/R2 消息传递数值严格等价。"""
    f_off = p_off = e_off = t_off = d_off = 0
    ffs, pfs, efs, tfs = [], [], [], []
    pof, pep, pee, ped, pef = [], [], [], [], []
    df, de, dfeats, et, hc = [], [], [], [], []
    f_gid, e_gid = [], []
    f_starts: list[int] = []
    p_slices: list[tuple[int, int]] = []
    has_any_df = any(getattr(g, "demand_features", None) is not None for g in graphs)
    has_any_bw = any(getattr(g, "critic_bw_flow_features", None) is not None for g in graphs)
    legacy_obs = any(bool(getattr(g, "legacy_observability", False)) for g in graphs)
    bw_feats: list[torch.Tensor] = []

    for gi, g in enumerate(graphs):
        nf = g.flow_features.shape[0]
        np_ = g.path_features.shape[0]
        ne = g.edge_features.shape[0]
        nt = g.terminal_features.shape[0]
        nd = g.demand_flow_idx.shape[0]

        ffs.append(g.flow_features)
        pfs.append(g.path_features)
        efs.append(g.edge_features)
        tfs.append(g.terminal_features)
        pof.append(g.path_owner_flow + f_off)
        pep.append(g.pe_path_idx + p_off)
        pee.append(g.pe_edge_idx + e_off)
        ped.append(g.pe_demand_idx + d_off)
        pef.append(g.pe_features)
        df.append(g.demand_flow_idx + f_off)
        de.append(g.demand_edge_idx + e_off)
        if has_any_df:
            g_df = getattr(g, "demand_features", None)
            dfeats.append(
                g_df
                if g_df is not None
                else g.flow_features.new_zeros((nd, HETERO_DEMAND_DIM))
            )
        if has_any_bw:
            g_bw = getattr(g, "critic_bw_flow_features", None)
            bw_feats.append(
                g_bw
                if g_bw is not None
                else g.flow_features.new_zeros((nf, 4))
            )
        et.append(g.edge_terminal_idx + t_off)
        hc.extend(g.has_cancel)

        f_gid.append(torch.full((nf,), gi, dtype=torch.long))
        e_gid.append(torch.full((ne,), gi, dtype=torch.long))
        f_starts.append(f_off)
        p_slices.append((p_off, p_off + np_))

        f_off += nf
        p_off += np_
        e_off += ne
        t_off += nt
        d_off += nd

    merged = HeteroGraphInput(
        flow_features=torch.cat(ffs, dim=0),
        path_features=torch.cat(pfs, dim=0),
        edge_features=torch.cat(efs, dim=0),
        terminal_features=torch.cat(tfs, dim=0),
        global_features=torch.stack([g.global_features for g in graphs], dim=0),
        flow_ids=(),
        actions=(),
        path_owner_flow=torch.cat(pof, dim=0),
        path_action_slot=torch.empty(0, dtype=torch.long),
        pe_path_idx=torch.cat(pep, dim=0),
        pe_edge_idx=torch.cat(pee, dim=0),
        pe_demand_idx=torch.cat(ped, dim=0),
        pe_features=torch.cat(pef, dim=0),
        demand_flow_idx=torch.cat(df, dim=0),
        demand_edge_idx=torch.cat(de, dim=0),
        edge_terminal_idx=torch.cat(et, dim=0),
        flow_counts=(0, 0, 0),
        has_cancel=tuple(hc),
        demand_features=torch.cat(dfeats, dim=0) if has_any_df else None,
        legacy_observability=legacy_obs,
        critic_bw_flow_features=torch.cat(bw_feats, dim=0) if has_any_bw else None,
    )
    return (
        merged,
        torch.cat(f_gid, dim=0),
        torch.cat(e_gid, dim=0),
        f_starts,
        p_slices,
    )


def _to_device_graph(graph: HeteroGraphInput, device: torch.device) -> HeteroGraphInput:
    """将合并后的异构图全部张量一次性迁移到目标计算设备，避免每个 PPO epoch 重复跨 PCIe 拷贝。"""
    if graph.flow_features.device == device:
        return graph
    nb = device.type == "cuda"
    port_counts = getattr(graph, "port_competitor_counts", None)
    ft_inv_idx = getattr(graph, "ft_inv_idx", None)
    num_ft_groups = getattr(graph, "num_ft_groups", None)
    demand_features = getattr(graph, "demand_features", None)
    critic_bw = getattr(graph, "critic_bw_flow_features", None)
    return HeteroGraphInput(
        flow_features=graph.flow_features.to(device, non_blocking=nb),
        path_features=graph.path_features.to(device, non_blocking=nb),
        edge_features=graph.edge_features.to(device, non_blocking=nb),
        terminal_features=graph.terminal_features.to(device, non_blocking=nb),
        global_features=graph.global_features.to(device, non_blocking=nb),
        flow_ids=graph.flow_ids,
        actions=graph.actions,
        path_owner_flow=graph.path_owner_flow.to(device, non_blocking=nb),
        path_action_slot=graph.path_action_slot.to(device, non_blocking=nb),
        pe_path_idx=graph.pe_path_idx.to(device, non_blocking=nb),
        pe_edge_idx=graph.pe_edge_idx.to(device, non_blocking=nb),
        pe_demand_idx=graph.pe_demand_idx.to(device, non_blocking=nb),
        pe_features=graph.pe_features.to(device, non_blocking=nb),
        demand_flow_idx=graph.demand_flow_idx.to(device, non_blocking=nb),
        demand_edge_idx=graph.demand_edge_idx.to(device, non_blocking=nb),
        edge_terminal_idx=graph.edge_terminal_idx.to(device, non_blocking=nb),
        flow_counts=graph.flow_counts,
        has_cancel=graph.has_cancel,
        port_competitor_counts=(
            port_counts.to(device, non_blocking=nb) if port_counts is not None else None
        ),
        ft_inv_idx=ft_inv_idx.to(device, non_blocking=nb) if ft_inv_idx is not None else None,
        num_ft_groups=num_ft_groups,
        is_local_actor_graph=bool(getattr(graph, "is_local_actor_graph", False)),
        demand_features=(
            demand_features.to(device, non_blocking=nb)
            if demand_features is not None
            else None
        ),
        legacy_observability=bool(getattr(graph, "legacy_observability", False)),
        critic_bw_flow_features=(
            critic_bw.to(device, non_blocking=nb)
            if critic_bw is not None
            else None
        ),
    )


def precompute_r3_port_cache(graph: HeteroGraphInput) -> HeteroGraphInput:
    """预计算 R3 异向端口通路的静态稀疏分组与竞争流计数缓存，供多轮 PPO epoch 直接复用。"""
    has_n_port = getattr(graph, "port_competitor_counts", None) is not None
    has_ft = (
        getattr(graph, "ft_inv_idx", None) is not None
        and getattr(graph, "num_ft_groups", None) is not None
    )
    if has_n_port and has_ft:
        return graph

    d_flow = graph.demand_flow_idx
    d_edge = graph.demand_edge_idx
    edge_terms = graph.edge_terminal_idx
    num_flows = int(graph.flow_features.shape[0])
    num_demands = int(d_flow.shape[0])
    num_terms = int(graph.terminal_features.shape[0])
    dev = graph.flow_features.device

    if num_demands == 0:
        return HeteroGraphInput(
            flow_features=graph.flow_features,
            path_features=graph.path_features,
            edge_features=graph.edge_features,
            terminal_features=graph.terminal_features,
            global_features=graph.global_features,
            flow_ids=graph.flow_ids,
            actions=graph.actions,
            path_owner_flow=graph.path_owner_flow,
            path_action_slot=graph.path_action_slot,
            pe_path_idx=graph.pe_path_idx,
            pe_edge_idx=graph.pe_edge_idx,
            pe_demand_idx=graph.pe_demand_idx,
            pe_features=graph.pe_features,
            demand_flow_idx=graph.demand_flow_idx,
            demand_edge_idx=graph.demand_edge_idx,
            edge_terminal_idx=graph.edge_terminal_idx,
            flow_counts=graph.flow_counts,
            has_cancel=graph.has_cancel,
            port_competitor_counts=(
                graph.port_competitor_counts
                if has_n_port
                else graph.flow_features.new_zeros((0, 1))
            ),
            ft_inv_idx=graph.ft_inv_idx if has_ft else d_flow.to(dev).new_zeros((0, 2)),
            num_ft_groups=graph.num_ft_groups if has_ft else 0,
            demand_features=getattr(graph, "demand_features", None),
            legacy_observability=bool(getattr(graph, "legacy_observability", False)),
            critic_bw_flow_features=getattr(graph, "critic_bw_flow_features", None),
        )

    if num_terms == 0:
        return graph

    d_flow = d_flow.to(dev)
    d_edge = d_edge.to(dev)
    edge_terms = edge_terms.to(dev)

    ft_inv_pair = getattr(graph, "ft_inv_idx", None)
    num_ft_groups = getattr(graph, "num_ft_groups", None)
    if ft_inv_pair is None or num_ft_groups is None:
        t0 = edge_terms[d_edge, 0]
        t1 = edge_terms[d_edge, 1]
        t_both = torch.cat([t0, t1], dim=0)
        f_both = torch.cat([d_flow, d_flow], dim=0)
        ft_idx = f_both * num_terms + t_both
        uniq_ft, inv_ft = torch.unique(ft_idx, return_inverse=True)
        # 按 (N_demand, 2) 对齐存储两端逆索引，便于跨块超图合并时直接偏移拼接
        ft_inv_pair = torch.stack([inv_ft[:num_demands], inv_ft[num_demands:]], dim=1)
        num_ft_groups = int(uniq_ft.shape[0])

    n_port = getattr(graph, "port_competitor_counts", None)
    if n_port is None:
        n_port = _distinct_port_competitor_counts(
            d_flow,
            d_edge,
            edge_terms,
            num_flows,
            num_terms,
            dtype=graph.flow_features.dtype,
        )

    return HeteroGraphInput(
        flow_features=graph.flow_features,
        path_features=graph.path_features,
        edge_features=graph.edge_features,
        terminal_features=graph.terminal_features,
        global_features=graph.global_features,
        flow_ids=graph.flow_ids,
        actions=graph.actions,
        path_owner_flow=graph.path_owner_flow,
        path_action_slot=graph.path_action_slot,
        pe_path_idx=graph.pe_path_idx,
        pe_edge_idx=graph.pe_edge_idx,
        pe_demand_idx=graph.pe_demand_idx,
        pe_features=graph.pe_features,
        demand_flow_idx=graph.demand_flow_idx,
        demand_edge_idx=graph.demand_edge_idx,
        edge_terminal_idx=graph.edge_terminal_idx,
        flow_counts=graph.flow_counts,
        has_cancel=graph.has_cancel,
        port_competitor_counts=n_port,
        ft_inv_idx=ft_inv_pair,
        num_ft_groups=num_ft_groups,
        demand_features=getattr(graph, "demand_features", None),
        legacy_observability=bool(getattr(graph, "legacy_observability", False)),
        critic_bw_flow_features=getattr(graph, "critic_bw_flow_features", None),
    )


def _attach_r3_port_cache_to_critic_chunks(
    chunks: list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]],
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """为已上卡的 Critic 分块一次性附加 R3 静态端口缓存。"""
    return [
        (precompute_r3_port_cache(bg), fgid, egid, n_sub)
        for bg, fgid, egid, n_sub in chunks
    ]


def _attach_r3_port_cache_to_actor_chunks(chunks: list[tuple]) -> list[tuple]:
    """为已上卡的 Actor 分块一次性附加 R3 静态端口缓存。"""
    return [(precompute_r3_port_cache(chunk[0]), *chunk[1:]) for chunk in chunks]


def _merge_batched_graphs(
    graphs: list[HeteroGraphInput],
) -> tuple[HeteroGraphInput, list[int], list[int]]:
    """将多个已合批的超图进一步拼接为更大超图，保留 2D global_features 并无损继承端口缓存。"""
    if len(graphs) == 1:
        return graphs[0], [0], [0]

    f_off = p_off = e_off = t_off = d_off = 0
    ffs, pfs, efs, tfs, gfs = [], [], [], [], []
    pof, pep, pee, ped, pef = [], [], [], [], []
    df, de, dfeats, et, hc = [], [], [], [], []
    f_offs: list[int] = []
    p_offs: list[int] = []
    has_any_df = any(getattr(g, "demand_features", None) is not None for g in graphs)
    has_any_bw = any(getattr(g, "critic_bw_flow_features", None) is not None for g in graphs)
    legacy_obs = any(bool(getattr(g, "legacy_observability", False)) for g in graphs)
    bw_feats: list[torch.Tensor] = []

    all_port = all(getattr(g, "port_competitor_counts", None) is not None for g in graphs)
    all_ft = all(
        getattr(g, "ft_inv_idx", None) is not None
        and getattr(g, "num_ft_groups", None) is not None
        for g in graphs
    )
    port_parts: list[torch.Tensor] = []
    ft_parts: list[torch.Tensor] = []
    ft_off = 0

    for g in graphs:
        nf = int(g.flow_features.shape[0])
        np_ = int(g.path_features.shape[0])
        ne = int(g.edge_features.shape[0])
        nt = int(g.terminal_features.shape[0])
        nd = int(g.demand_flow_idx.shape[0])

        ffs.append(g.flow_features)
        pfs.append(g.path_features)
        efs.append(g.edge_features)
        tfs.append(g.terminal_features)
        gfs.append(
            g.global_features.unsqueeze(0) if g.global_features.ndim == 1 else g.global_features
        )
        pof.append(g.path_owner_flow + f_off)
        pep.append(g.pe_path_idx + p_off)
        pee.append(g.pe_edge_idx + e_off)
        ped.append(g.pe_demand_idx + d_off)
        pef.append(g.pe_features)
        df.append(g.demand_flow_idx + f_off)
        de.append(g.demand_edge_idx + e_off)
        if has_any_df:
            g_df = getattr(g, "demand_features", None)
            dfeats.append(
                g_df
                if g_df is not None
                else g.flow_features.new_zeros((nd, HETERO_DEMAND_DIM))
            )
        if has_any_bw:
            g_bw = getattr(g, "critic_bw_flow_features", None)
            bw_feats.append(
                g_bw
                if g_bw is not None
                else g.flow_features.new_zeros((nf, 4))
            )
        et.append(g.edge_terminal_idx + t_off)
        hc.extend(g.has_cancel)

        if all_port:
            port_parts.append(g.port_competitor_counts)
        if all_ft:
            ft_pair = g.ft_inv_idx
            ft_parts.append(ft_pair + ft_off if ft_pair.shape[0] > 0 else ft_pair)
            ft_off += int(g.num_ft_groups)

        f_offs.append(f_off)
        p_offs.append(p_off)
        f_off += nf
        p_off += np_
        e_off += ne
        t_off += nt
        d_off += nd

    merged = HeteroGraphInput(
        flow_features=torch.cat(ffs, dim=0),
        path_features=torch.cat(pfs, dim=0),
        edge_features=torch.cat(efs, dim=0),
        terminal_features=torch.cat(tfs, dim=0),
        global_features=torch.cat(gfs, dim=0),
        flow_ids=(),
        actions=(),
        path_owner_flow=torch.cat(pof, dim=0),
        path_action_slot=torch.empty(0, dtype=torch.long, device=ffs[0].device),
        pe_path_idx=torch.cat(pep, dim=0),
        pe_edge_idx=torch.cat(pee, dim=0),
        pe_demand_idx=torch.cat(ped, dim=0),
        pe_features=torch.cat(pef, dim=0),
        demand_flow_idx=torch.cat(df, dim=0),
        demand_edge_idx=torch.cat(de, dim=0),
        edge_terminal_idx=torch.cat(et, dim=0),
        flow_counts=(0, 0, 0),
        has_cancel=tuple(hc),
        port_competitor_counts=torch.cat(port_parts, dim=0) if all_port else None,
        ft_inv_idx=torch.cat(ft_parts, dim=0) if all_ft else None,
        num_ft_groups=ft_off if all_ft else None,
        demand_features=torch.cat(dfeats, dim=0) if has_any_df else None,
        legacy_observability=legacy_obs,
        critic_bw_flow_features=torch.cat(bw_feats, dim=0) if has_any_bw else None,
    )
    return merged, f_offs, p_offs


def _pack_chunk_indices_ffd(
    indices: list[int],
    graph_counts: list[int],
    demand_counts: list[int],
    max_graphs: int,
    max_demands: int | None,
) -> list[list[int]]:
    """在同一 minibatch 内用 FFD 装箱将零碎小块与半满尾块合并至给定上限。"""
    if len(indices) <= 1:
        return [list(indices)] if indices else []
    sorted_idxs = sorted(
        indices,
        key=lambda i: (demand_counts[i], graph_counts[i]),
        reverse=True,
    )
    bins: list[list[int]] = []
    bin_g: list[int] = []
    bin_d: list[int] = []
    for idx in sorted_idxs:
        gc = graph_counts[idx]
        dc = demand_counts[idx]
        placed = False
        for b_i in range(len(bins)):
            if bin_g[b_i] + gc <= max_graphs and (
                max_demands is None or bin_d[b_i] + dc <= max_demands
            ):
                bins[b_i].append(idx)
                bin_g[b_i] += gc
                bin_d[b_i] += dc
                placed = True
                break
        if not placed:
            bins.append([idx])
            bin_g.append(gc)
            bin_d.append(dc)
    return bins


def _merge_critic_chunks(
    chunks: list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]],
    target_slices: list[torch.Tensor],
) -> tuple[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int], torch.Tensor]:
    """将多个同批 Critic 分块及其 targets 切片合并为单一超图分块。"""
    if len(chunks) == 1:
        return chunks[0], target_slices[0]
    merged_bg, _, _ = _merge_batched_graphs([c[0] for c in chunks])
    fgid_parts: list[torch.Tensor] = []
    egid_parts: list[torch.Tensor] = []
    g_off = 0
    for _, fgid, egid, n_sub in chunks:
        fgid_parts.append(fgid + g_off)
        egid_parts.append(egid + g_off)
        g_off += int(n_sub)
    return (
        merged_bg,
        torch.cat(fgid_parts, dim=0),
        torch.cat(egid_parts, dim=0),
        g_off,
    ), torch.cat(target_slices, dim=0)


def _merge_actor_chunks(
    chunks: list[tuple],
    metas: list[dict],
    clip_mode: str,
) -> tuple[tuple, dict]:
    """将多个同批 Actor 分块及其元信息合并为单一超图分块（兼容动态最大动作数右对齐）。"""
    if len(chunks) == 1:
        return chunks[0], metas[0]

    merged_bg, f_offs, p_offs = _merge_batched_graphs([c[0] for c in chunks])
    merged_max_actions = max(int(c[2]) for c in chunks)
    gf_parts: list[torch.Tensor] = []
    hc_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    act_parts: list[torch.Tensor] = []
    dst_s_parts: list[torch.Tensor] = []
    dst_slot_parts: list[torch.Tensor] = []
    src_idx_parts: list[torch.Tensor] = []
    ref_slot_parts: list[torch.Tensor] = []
    peer_opp_raw: list[tuple[int, int, torch.Tensor | None]] = []
    s_off = 0

    for i, c in enumerate(chunks):
        peer_opp_t = c[11] if len(c) >= 12 else None
        if len(c) >= 11:
            _, n_sub, m_act, gf_idx, hc_t, masks_pad, acts_t, dst_s, dst_slot, src_idx, ref_slots_t = c[:11]
        else:
            _, n_sub, m_act, gf_idx, hc_t, masks_pad, acts_t, dst_s, dst_slot, src_idx = c
            ref_slots_t = acts_t.new_full((int(n_sub),), -1)
        gf_parts.append(gf_idx + f_offs[i])
        hc_parts.append(hc_t)
        if int(m_act) < merged_max_actions:
            masks_pad = torch.nn.functional.pad(
                masks_pad, (0, merged_max_actions - int(m_act)), value=False
            )
        mask_parts.append(masks_pad)
        act_parts.append(acts_t)
        ref_slot_parts.append(ref_slots_t)
        peer_opp_raw.append((int(n_sub), int(m_act), peer_opp_t))
        if src_idx.numel() > 0:
            dst_s_parts.append(dst_s + s_off)
            dst_slot_parts.append(dst_slot)
            src_idx_parts.append(src_idx + p_offs[i])
        s_off += int(n_sub)

    first_non_null_peer = next((p for _, _, p in peer_opp_raw if p is not None), None)
    if first_non_null_peer is not None:
        peer_dim = int(first_non_null_peer.shape[-1])
        peer_opp_parts: list[torch.Tensor] = []
        for n_sub_i, m_act_i, p_t in peer_opp_raw:
            if p_t is None:
                peer_opp_parts.append(
                    first_non_null_peer.new_zeros((n_sub_i, merged_max_actions, peer_dim))
                )
            elif m_act_i < merged_max_actions:
                # 对 (n_sub, m_act, D) 在动作槽维右补零：F.pad 从最后一维向前配对
                peer_opp_parts.append(
                    torch.nn.functional.pad(
                        p_t, (0, 0, 0, merged_max_actions - m_act_i), value=0.0
                    )
                )
            else:
                peer_opp_parts.append(p_t)
        merged_peer_opp: torch.Tensor | None = torch.cat(peer_opp_parts, dim=0)
    else:
        merged_peer_opp = None

    empty_long = chunks[0][7].new_zeros((0,))
    merged_chunk = (
        merged_bg,
        s_off,
        merged_max_actions,
        torch.cat(gf_parts, dim=0),
        torch.cat(hc_parts, dim=0),
        torch.cat(mask_parts, dim=0),
        torch.cat(act_parts, dim=0),
        torch.cat(dst_s_parts, dim=0) if dst_s_parts else empty_long,
        torch.cat(dst_slot_parts, dim=0) if dst_slot_parts else empty_long,
        torch.cat(src_idx_parts, dim=0) if src_idx_parts else empty_long,
        torch.cat(ref_slot_parts, dim=0),
        merged_peer_opp,
    )

    merged_meta: dict = {
        "ev_idx": torch.cat([m["ev_idx"] for m in metas], dim=0),
        "old_lp": torch.cat([m["old_lp"] for m in metas], dim=0),
        "n_flows": sum(int(m["n_flows"]) for m in metas),
        "clip_k_labels": [k for m in metas for k in m["clip_k_labels"]],
    }
    if clip_mode == "joint":
        # joint 模式下每个原分块均按完整事件边界切分，各分块所含事件编号严格互不相交
        local_ev_parts: list[torch.Tensor] = []
        ev_off = 0
        for m in metas:
            local_ev_parts.append(m["local_ev_idx"] + ev_off)
            ev_off += int(m["n_ev"])
        merged_meta["local_ev_idx"] = torch.cat(local_ev_parts, dim=0)
        merged_meta["n_ev"] = ev_off
        merged_meta["ev_adv"] = torch.cat([m["ev_adv"] for m in metas], dim=0)
    else:
        merged_meta["adv"] = torch.cat([m["adv"] for m in metas], dim=0)
    return merged_chunk, merged_meta


def _prepare_critic_chunks_cpu(
    graphs: list[HeteroGraphInput],
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """在 CPU 侧预先合并 Critic 分块超图，供 worker 打包回传或直接驻留。"""
    chunks = []
    for start, end in _split_graph_indices(graphs, chunk_size, max_demands_per_chunk):
        sub = graphs[start:end]
        bg, fgid, egid, _, _ = _merge_disjoint_graphs(sub)
        chunks.append((bg, fgid, egid, len(sub)))
    return chunks


def _move_critic_chunks(
    chunks_cpu: list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]],
    device: torch.device,
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """将 CPU 预合并 Critic 分块迁移至目标计算设备（CPU 设备零拷贝直通）。"""
    if device.type == "cpu":
        return chunks_cpu
    nb = device.type == "cuda"
    return [
        (_to_device_graph(bg, device), fgid.to(device, non_blocking=nb), egid.to(device, non_blocking=nb), n_sub)
        for bg, fgid, egid, n_sub in chunks_cpu
    ]


def _prepare_critic_chunks(
    graphs: list[HeteroGraphInput],
    device: torch.device,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """预先合并并驻留 Critic 分块超图，供多轮 PPO epoch 直接复用。"""
    return _move_critic_chunks(
        _prepare_critic_chunks_cpu(
            graphs, chunk_size=chunk_size, max_demands_per_chunk=max_demands_per_chunk
        ),
        device,
    )


def _split_event_sample_spans(
    sample_graphs: list[HeteroGraphInput],
    event_sample_ranges: list[tuple[int, int]],
    chunk_size: int = 32,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[int, int]]:
    """按完整事件边界切分分块区间（专供 joint 裁剪模式使用），绝不将同一事件的流拆入不同分块。"""
    non_empty = [(s, e) for s, e in event_sample_ranges if e > s]
    if not non_empty:
        return []
    spans: list[tuple[int, int]] = []
    idx = 0
    n_ev = len(non_empty)
    while idx < n_ev:
        chunk_start = non_empty[idx][0]
        chunk_end = chunk_start
        d_acc = 0
        while idx < n_ev:
            ev_s, ev_e = non_empty[idx]
            ev_len = ev_e - ev_s
            ev_d = sum(int(sample_graphs[k].demand_flow_idx.shape[0]) for k in range(ev_s, ev_e))
            if chunk_end > chunk_start:
                if (chunk_end - chunk_start) + ev_len > chunk_size:
                    break
                if max_demands_per_chunk is not None and d_acc + ev_d > max_demands_per_chunk:
                    break
            chunk_end = ev_e
            d_acc += ev_d
            idx += 1
        spans.append((chunk_start, chunk_end))
    return spans


def _prepare_actor_chunks_cpu(
    flat_samples: list,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
    spans: list[tuple[int, int]] | None = None,
) -> list[tuple]:
    """在 CPU 侧合并 Actor 分块超图并打包向量化索引/掩码/动作张量，便于跨进程批量传输。"""
    chunks = []
    sample_graphs = [s.graph for s in flat_samples]
    use_spans = (
        spans
        if spans is not None
        else _split_graph_indices(sample_graphs, chunk_size, max_demands_per_chunk)
    )
    for start, end in use_spans:
        sub = flat_samples[start:end]
        n_sub = len(sub)
        bg, _, _, f_starts, p_slices = _merge_disjoint_graphs(sample_graphs[start:end])
        owner_cpu = bg.path_owner_flow
        gf_indices_list: list[int] = []
        has_cancel_list: list[bool] = []
        acts_list: list[int] = []
        ref_slots_list: list[int] = []
        max_actions = max(int(s.mask.shape[0]) for s in sub)
        masks_pad = torch.zeros((n_sub, max_actions), dtype=torch.bool)
        has_peer_opp = any(getattr(s, "peer_opp_features", None) is not None for s in sub)
        peer_opp_dim = max(
            (
                int(s.peer_opp_features.shape[1])
                for s in sub
                if getattr(s, "peer_opp_features", None) is not None
            ),
            default=PEER_OPP_DIM,
        )
        peer_opp_pad = (
            torch.zeros((n_sub, max_actions, peer_opp_dim), dtype=torch.float32)
            if has_peer_opp
            else None
        )
        path_dst_sample: list[int] = []
        path_dst_slot: list[int] = []
        path_src_idx: list[int] = []

        for i, s in enumerate(sub):
            gf_idx = f_starts[i] + s.flow_index
            has_c = bool(s.graph.has_cancel[s.flow_index])
            gf_indices_list.append(gf_idx)
            has_cancel_list.append(has_c)
            acts_list.append(int(s.action_index))
            ref_slots_list.append(int(getattr(s, "btrdr_ref_slot", -1)))
            m_len = int(s.mask.shape[0])
            masks_pad[i, :m_len] = s.mask
            if peer_opp_pad is not None:
                p_feat = getattr(s, "peer_opp_features", None)
                if p_feat is not None:
                    f_len = min(m_len, int(p_feat.shape[0]))
                    d_len = min(peer_opp_dim, int(p_feat.shape[1]))
                    peer_opp_pad[i, :f_len, :d_len] = p_feat[:f_len, :d_len]

            pa, pb = p_slices[i]
            if pb > pa:
                matched = (owner_cpu[pa:pb] == gf_idx).nonzero(as_tuple=False).squeeze(-1)
                slot_offset = 2 if has_c else 1
                n_matched = int(matched.numel())
                if n_matched > 0:
                    path_dst_sample.extend([i] * n_matched)
                    path_dst_slot.extend(range(slot_offset, slot_offset + n_matched))
                    path_src_idx.extend((matched + pa).tolist())

        chunks.append((
            bg,
            n_sub,
            max_actions,
            torch.tensor(gf_indices_list, dtype=torch.long),
            torch.tensor(has_cancel_list, dtype=torch.bool),
            masks_pad,
            torch.tensor(acts_list, dtype=torch.long),
            torch.tensor(path_dst_sample, dtype=torch.long),
            torch.tensor(path_dst_slot, dtype=torch.long),
            torch.tensor(path_src_idx, dtype=torch.long),
            torch.tensor(ref_slots_list, dtype=torch.long),
            peer_opp_pad,
        ))
    return chunks


def _move_actor_chunks(chunks_cpu: list[tuple], device: torch.device) -> list[tuple]:
    """将 CPU 预合并 Actor 分块迁移至目标计算设备（CPU 设备零拷贝直通）。"""
    if device.type == "cpu":
        return chunks_cpu
    nb = device.type == "cuda"
    moved = []
    for c in chunks_cpu:
        if len(c) >= 12:
            bg, n_sub, max_actions, gf_indices, has_cancel_t, masks_pad, acts_t, dst_s, dst_slot, src_idx, ref_slots_t, peer_opp_pad = c
            moved.append((
                _to_device_graph(bg, device),
                n_sub,
                max_actions,
                gf_indices.to(device, non_blocking=nb),
                has_cancel_t.to(device, non_blocking=nb),
                masks_pad.to(device, non_blocking=nb),
                acts_t.to(device, non_blocking=nb),
                dst_s.to(device, non_blocking=nb),
                dst_slot.to(device, non_blocking=nb),
                src_idx.to(device, non_blocking=nb),
                ref_slots_t.to(device, non_blocking=nb),
                peer_opp_pad.to(device, non_blocking=nb) if peer_opp_pad is not None else None,
            ))
        elif len(c) == 11:
            bg, n_sub, max_actions, gf_indices, has_cancel_t, masks_pad, acts_t, dst_s, dst_slot, src_idx, ref_slots_t = c
            moved.append((
                _to_device_graph(bg, device),
                n_sub,
                max_actions,
                gf_indices.to(device, non_blocking=nb),
                has_cancel_t.to(device, non_blocking=nb),
                masks_pad.to(device, non_blocking=nb),
                acts_t.to(device, non_blocking=nb),
                dst_s.to(device, non_blocking=nb),
                dst_slot.to(device, non_blocking=nb),
                src_idx.to(device, non_blocking=nb),
                ref_slots_t.to(device, non_blocking=nb),
            ))
        else:
            bg, n_sub, max_actions, gf_indices, has_cancel_t, masks_pad, acts_t, dst_s, dst_slot, src_idx = c
            moved.append((
                _to_device_graph(bg, device),
                n_sub,
                max_actions,
                gf_indices.to(device, non_blocking=nb),
                has_cancel_t.to(device, non_blocking=nb),
                masks_pad.to(device, non_blocking=nb),
                acts_t.to(device, non_blocking=nb),
                dst_s.to(device, non_blocking=nb),
                dst_slot.to(device, non_blocking=nb),
                src_idx.to(device, non_blocking=nb),
            ))
    return moved


def _prepare_actor_chunks(
    flat_samples: list,
    device: torch.device,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
    spans: list[tuple[int, int]] | None = None,
) -> list[tuple]:
    """预先合并并驻留 Actor 分块超图及向量化索引/掩码/动作张量，消除逐样本 H2D 传输与分支循环。"""
    return _move_actor_chunks(
        _prepare_actor_chunks_cpu(
            flat_samples,
            chunk_size=chunk_size,
            max_demands_per_chunk=max_demands_per_chunk,
            spans=spans,
        ),
        device,
    )


def is_trainable_actor_sample(sample) -> bool:
    """仅当样本携带有效子步图且合法动作数 >= 2 时才存在非零 Actor 梯度。"""
    return sample.graph is not None and int(sample.mask.sum()) > 1


@dataclass
class PackedRollout:
    """Worker 侧预分块合并并剥离无用字段后的轻量化跨进程回传结构。"""

    rewards: list[float]
    values: list[float]
    durations: list[float]
    bootstrap_value: float
    critic_chunks_cpu: list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]
    actor_chunks_cpu: list[tuple]
    actor_spans: list[tuple[int, int]]
    event_sample_ranges: list[tuple[int, int]]
    sample_old_lps: list[float]
    total_flows: int
    arch: str
    clip_mode: str
    total_candidates: int
    masked_candidates: int
    only_keep_count: int
    only_keep_or_cancel_count: int
    distinct_node_sequences: int
    candidate_gen_ms: list[float]
    round_decode_ms: list[float]
    # 可训练（多于 1 个合法动作）Actor 样本数与逐事件原始流数 K_e，供跳过零梯度样本后严格还原统计口径
    active_flows: int = 0
    event_total_k: list[int] = field(default_factory=list)
    # 方案 1 逐流局域子团队信用统计量（与 active_samples 一一对应，默认空列表兼容旧包）
    sample_local_returns: list[float] = field(default_factory=list)
    sample_local_features: list[tuple[float, ...]] = field(default_factory=list)
    sample_local_horizons: list[float] = field(default_factory=list)


def resolve_chunk_limits(
    arch: str,
    device: torch.device,
    *,
    local_actor_graph: bool = False,
) -> tuple[int, int]:
    """按模型架构、是否启用局部子图与目标设备显存自适应选择 (chunk_size, max_demands_per_chunk)。"""
    total_gib = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024.0**3)

    # r2_attention 包含 O(U^2) 稠密掩码，小显存保持小块防 OOM；大显存实测放宽可提速 2-3x 且显存仍 < 1 GiB
    if arch == "r2_attention":
        if total_gib >= 64.0:
            return 64, 4096
        if total_gib >= 38.0:
            return 48, 3072
        return 32, 1536

    if total_gib > 0.0:
        # 局部子图体积仅全图约 10%，大显存下将分块进一步合并为超大分块（每 minibatch 约 1 块）以压低 kernel 调度耗时
        if local_actor_graph:
            if total_gib >= 64.0:
                return 8192, 1048576
            if total_gib >= 38.0:
                return 4096, 524288
            if total_gib >= 24.0:
                return 2048, 262144
            return 512, 65536
        # 全图模式保持保守分块上限防大显存抖动
        if total_gib >= 64.0:
            return 2048, 262144
        if total_gib >= 38.0:
            return 1024, 131072
        if total_gib >= 24.0:
            return 512, 65536
        return 64, 8192
    return 32, 4096


def pack_rollout_for_ipc(
    rollout,
    *,
    arch: str,
    clip_mode: str,
    chunk_size: int = 32,
    max_demands_per_chunk: int | None = None,
    skip_forced: bool = True,
    include_actor_chunks: bool = True,
    local_credit_decay_rate: float = 0.05,
) -> PackedRollout:
    """在采样进程内完成 Critic/Actor 分块超图合并并剥离无用/零梯度样本，大幅降低 Pipe 反序列化与 GPU 算力开销。"""
    max_demands = (
        int(max_demands_per_chunk)
        if max_demands_per_chunk is not None
        else (1536 if arch == "r2_attention" else 4096)
    )
    critic_chunks_cpu = _prepare_critic_chunks_cpu(
        rollout.graphs,
        chunk_size=chunk_size,
        max_demands_per_chunk=max_demands,
    )
    active_samples: list = []
    active_flow_ids_per_step: list[list[int]] = []
    event_sample_ranges: list[tuple[int, int]] = []
    event_total_k: list[int] = []
    total_flows = 0
    total_cand = 0
    masked_cand = 0
    only_keep_cnt = 0
    only_kc_cnt = 0
    seq_sum = 0
    for samples in rollout.flow_samples:
        event_total_k.append(len(samples))
        total_flows += len(samples)
        s_start = len(active_samples)
        step_active_fids: list[int] = []
        for s in samples:
            total_cand += s.total_candidates
            masked_cand += s.masked_candidates
            if s.only_keep:
                only_keep_cnt += 1
            if s.only_keep_or_cancel:
                only_kc_cnt += 1
            seq_sum += s.distinct_node_sequences
            if not skip_forced or is_trainable_actor_sample(s):
                active_samples.append(s)
                step_active_fids.append(int(s.flow_id))
        active_flow_ids_per_step.append(step_active_fids)
        event_sample_ranges.append((s_start, len(active_samples)))

    sample_local_returns: list[float] = []
    sample_local_features: list[tuple[float, ...]] = []
    sample_local_horizons: list[float] = []
    if getattr(rollout, "step_flow_rewards", None):
        from .local_credit import compute_rollout_local_stats

        sample_local_returns, sample_local_features, sample_local_horizons = (
            compute_rollout_local_stats(
                rollout.step_flow_rewards,
                rollout.durations,
                rollout.step_local_neighbors,
                rollout.step_flow_states,
                active_flow_ids_per_step,
                decay_rate=float(local_credit_decay_rate),
            )
        )
        assert len(sample_local_returns) == len(active_samples)

    if active_samples and include_actor_chunks:
        sample_graphs = [s.graph for s in active_samples]
        actor_spans = (
            _split_event_sample_spans(
                sample_graphs,
                event_sample_ranges,
                chunk_size=chunk_size,
                max_demands_per_chunk=max_demands,
            )
            if clip_mode == "joint"
            else _split_graph_indices(
                sample_graphs,
                chunk_size=chunk_size,
                max_demands_per_chunk=max_demands,
            )
        )
        actor_chunks_cpu = _prepare_actor_chunks_cpu(
            active_samples,
            chunk_size=chunk_size,
            max_demands_per_chunk=max_demands,
            spans=actor_spans,
        )
    else:
        # Critic 独立预热期或无有效样本时跳过 Actor 分块打包，诊断字段与 old_lp 仍完整保留
        actor_spans = []
        actor_chunks_cpu = []

    return PackedRollout(
        rewards=list(rollout.rewards),
        values=list(rollout.values),
        durations=list(rollout.durations),
        bootstrap_value=float(rollout.bootstrap_value),
        critic_chunks_cpu=critic_chunks_cpu,
        actor_chunks_cpu=actor_chunks_cpu,
        actor_spans=actor_spans,
        event_sample_ranges=event_sample_ranges,
        sample_old_lps=[float(s.old_log_prob) for s in active_samples],
        total_flows=total_flows,
        arch=arch,
        clip_mode=clip_mode,
        total_candidates=total_cand,
        masked_candidates=masked_cand,
        only_keep_count=only_keep_cnt,
        only_keep_or_cancel_count=only_kc_cnt,
        distinct_node_sequences=seq_sum,
        candidate_gen_ms=list(rollout.candidate_gen_ms),
        round_decode_ms=list(rollout.round_decode_ms),
        active_flows=len(active_samples),
        event_total_k=event_total_k,
        sample_local_returns=sample_local_returns,
        sample_local_features=sample_local_features,
        sample_local_horizons=sample_local_horizons,
    )


def _forward_critic_chunk(
    model: HeteroFlowActorCritic,
    chunk: tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int],
) -> torch.Tensor:
    """对单个预迁移 Critic 分块超图执行前向估值，返回形状为 (n_sub,) 的状态价值张量。"""
    bg, fgid, egid, n_sub = chunk
    return model.values_for_batched_graph(bg, fgid, egid, n_sub)


def _forward_actor_chunk_masked_logits(
    model: HeteroFlowActorCritic,
    chunk: tuple,
    *,
    prior_bonus: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对单个预迁移 Actor 分块超图向量化前向计算 (masked_logits, acts_t, masks_pad)。"""
    peer_opp_pad: torch.Tensor | None = chunk[11] if len(chunk) >= 12 else None
    if len(chunk) >= 11:
        (
            bg,
            n_sub,
            max_actions,
            gf_indices,
            has_cancel_t,
            masks_pad,
            acts_t,
            path_dst_sample,
            path_dst_slot,
            path_src_idx,
            ref_slots_t,
        ) = chunk[:11]
    else:
        (
            bg,
            n_sub,
            max_actions,
            gf_indices,
            has_cancel_t,
            masks_pad,
            acts_t,
            path_dst_sample,
            path_dst_slot,
            path_src_idx,
        ) = chunk
        ref_slots_t = None
    keep_all, cancel_all, path_scores_all, _ = model.score_all_actions(bg)

    # 向量化组装 (n_sub, max_actions) logits，彻底消除分块内逐样本 Python 循环与 GPU->CPU 隐式同步
    logits = keep_all.new_full((n_sub, max_actions), -torch.inf)
    logits[:, 0] = keep_all[gf_indices]
    if max_actions > 1:
        logits[:, 1] = torch.where(has_cancel_t, cancel_all[gf_indices], logits[:, 1])
    if path_src_idx.numel() > 0:
        logits[path_dst_sample, path_dst_slot] = path_scores_all[path_src_idx]
    if prior_bonus != 0.0 and ref_slots_t is not None:
        valid_ref = (ref_slots_t >= 0) & (ref_slots_t < max_actions)
        if bool(valid_ref.any()):
            rows = valid_ref.nonzero(as_tuple=False).squeeze(-1)
            logits[rows, ref_slots_t[rows]] = logits[rows, ref_slots_t[rows]] + float(prior_bonus)
    logits = apply_peer_and_hierarchical_logits(
        model,
        logits,
        masks_pad,
        has_cancel_t,
        bg.flow_features[gf_indices.to(bg.flow_features.device)],
        peer_opp_pad,
    )

    masked_logits = logits.masked_fill(~masks_pad, -torch.inf)
    return masked_logits, acts_t, masks_pad


def _forward_actor_chunk(
    model: HeteroFlowActorCritic,
    chunk: tuple,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对单个预迁移 Actor 分块超图向量化前向计算全部样本的 log_prob 与条件熵。"""
    masked_logits, acts_t, masks_pad = _forward_actor_chunk_masked_logits(model, chunk)
    log_probs_all = masked_logits - masked_logits.logsumexp(dim=-1, keepdim=True)
    lps = log_probs_all.gather(1, acts_t.unsqueeze(1)).squeeze(1)
    probs_all = log_probs_all.exp()
    safe_log_probs = log_probs_all.masked_fill(~masks_pad, 0.0)
    ents = -(probs_all * safe_log_probs).sum(dim=-1)
    return lps, ents


def _batched_critic_values(
    model: HeteroFlowActorCritic,
    graphs: list[HeteroGraphInput],
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
    prepared_chunks: list | None = None,
) -> torch.Tensor:
    """按分块大小与需求上限合批计算 Critic 状态价值，与逐图调用严格等价。"""
    if not graphs:
        device = model.critic_head[0].weight.device
        return torch.zeros((0,), dtype=torch.float32, device=device)
    if model.arch not in _BATCHED_ARCHES:
        return torch.stack([model.value(g) for g in graphs])
    device = model.critic_head[0].weight.device
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else _prepare_critic_chunks(
            graphs, device, chunk_size, max_demands_per_chunk=max_demands_per_chunk
        )
    )
    return torch.cat([_forward_critic_chunk(model, chunk) for chunk in chunks], dim=0)


def _batched_actor_logprobs_and_entropy(
    model: HeteroFlowActorCritic,
    flat_samples: list,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
    prepared_chunks: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按分块大小合批计算全部 FlowSample 的新策略 log_prob 与条件熵，与逐样本调用严格等价。"""
    device = next(model.parameters()).device
    if not flat_samples:
        empty = torch.zeros((0,), dtype=torch.float32, device=device)
        return empty, empty
    if model.arch not in _BATCHED_ARCHES:
        lps, ents = [], []
        for s in flat_samples:
            peer_opp = getattr(s, "peer_opp_features", None)
            dist = (
                model.masked_distribution(
                    s.graph, s.flow_index, s.mask, peer_opp_features=peer_opp
                )
                if peer_opp is not None
                else model.masked_distribution(s.graph, s.flow_index, s.mask)
            )
            lps.append(dist.log_prob(torch.tensor(s.action_index, device=device)))
            ents.append(dist.entropy())
        return torch.stack(lps), torch.stack(ents)

    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else _prepare_actor_chunks(
            flat_samples, device, chunk_size, max_demands_per_chunk=max_demands_per_chunk
        )
    )
    lp_parts: list[torch.Tensor] = []
    ent_parts: list[torch.Tensor] = []
    for chunk in chunks:
        lps, ents = _forward_actor_chunk(model, chunk)
        lp_parts.append(lps)
        ent_parts.append(ents)
    return torch.cat(lp_parts, dim=0), torch.cat(ent_parts, dim=0)
