"""异构图分块不连通超图合并与 GPU/CPU 批量前向计算引擎。

从 experiment/gate2.py 抽离为 learning 层公共组件，同时支持 Gate 2 与 Phase 3 大规模并发：
1. 无损合并多张独立快照异构图为分块不连通超图（_merge_disjoint_graphs）；
2. 自适应双维度分块：同时约束单块图数上限 chunk_size 与需求边数上限 max_demands_per_chunk，
   防止 r2_attention 的 O(U^2) 掩码矩阵或高并发千星批训练在单卡（如 12 GB 4070 Ti）上显存溢出；
3. 预迁移块缓存（_prepare_critic_chunks / _prepare_actor_chunks），避免多个 PPO epoch 重复 H2D 传输。
"""

from __future__ import annotations

import torch

from .graph import HeteroGraphInput
from .hetero_model import HeteroFlowActorCritic, _scatter_mean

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
    df, de, et, hc = [], [], [], []
    f_gid, e_gid = [], []
    f_starts: list[int] = []
    p_slices: list[tuple[int, int]] = []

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
    return HeteroGraphInput(
        flow_features=graph.flow_features.to(device),
        path_features=graph.path_features.to(device),
        edge_features=graph.edge_features.to(device),
        terminal_features=graph.terminal_features.to(device),
        global_features=graph.global_features.to(device),
        flow_ids=graph.flow_ids,
        actions=graph.actions,
        path_owner_flow=graph.path_owner_flow.to(device),
        path_action_slot=graph.path_action_slot.to(device),
        pe_path_idx=graph.pe_path_idx.to(device),
        pe_edge_idx=graph.pe_edge_idx.to(device),
        pe_demand_idx=graph.pe_demand_idx.to(device),
        pe_features=graph.pe_features.to(device),
        demand_flow_idx=graph.demand_flow_idx.to(device),
        demand_edge_idx=graph.demand_edge_idx.to(device),
        edge_terminal_idx=graph.edge_terminal_idx.to(device),
        flow_counts=graph.flow_counts,
        has_cancel=graph.has_cancel,
    )


def _prepare_critic_chunks(
    graphs: list[HeteroGraphInput],
    device: torch.device,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """预先合并并驻留 Critic 分块超图，供多轮 PPO epoch 直接复用。"""
    chunks = []
    for start, end in _split_graph_indices(graphs, chunk_size, max_demands_per_chunk):
        sub = graphs[start:end]
        bg, fgid, egid, _, _ = _merge_disjoint_graphs(sub)
        chunks.append((_to_device_graph(bg, device), fgid.to(device), egid.to(device), len(sub)))
    return chunks


def _prepare_actor_chunks(
    flat_samples: list,
    device: torch.device,
    chunk_size: int = 32,
    *,
    max_demands_per_chunk: int | None = None,
) -> list[tuple[HeteroGraphInput, list, list[int], list[tuple[int, int]], list[torch.Tensor], list[torch.Tensor]]]:
    """预先合并并驻留 Actor 分块超图及掩码/动作张量，消除每个 epoch 的重复构图与设备传输。"""
    chunks = []
    sample_graphs = [s.graph for s in flat_samples]
    for start, end in _split_graph_indices(sample_graphs, chunk_size, max_demands_per_chunk):
        sub = flat_samples[start:end]
        bg, _, _, f_starts, p_slices = _merge_disjoint_graphs(sample_graphs[start:end])
        masks_dev = [s.mask.to(device) for s in sub]
        acts_dev = [torch.tensor(s.action_index, device=device) for s in sub]
        chunks.append((_to_device_graph(bg, device), sub, f_starts, p_slices, masks_dev, acts_dev))
    return chunks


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
    outputs: list[torch.Tensor] = []
    for bg, fgid, egid, n_sub in chunks:
        c_flow, _, c_edge = model.critic_encoder.encode(bg)
        flow_pool = _scatter_mean(c_flow, fgid, n_sub)
        edge_pool = _scatter_mean(c_edge, egid, n_sub)
        v_in = torch.cat([flow_pool, edge_pool, bg.global_features], dim=-1)
        outputs.append(model.critic_head(v_in).squeeze(-1))
    return torch.cat(outputs, dim=0)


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
            dist = model.masked_distribution(s.graph, s.flow_index, s.mask)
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
    all_lps: list[torch.Tensor] = []
    all_ents: list[torch.Tensor] = []
    for bg, sub, f_starts, p_slices, masks_dev, acts_dev in chunks:
        h_flow, h_path, _ = model.actor_encoder.encode(bg)
        owner = bg.path_owner_flow
        h_flow_norm = model.actor_flow_norm(h_flow)
        keep_all = model.actor_keep_head(h_flow_norm).squeeze(-1)
        cancel_all = model.actor_cancel_head(h_flow_norm).squeeze(-1)
        if h_path.shape[0] > 0:
            path_scores_all, _ = model.score_paths(h_flow[owner], h_path)
        else:
            path_scores_all = h_flow.new_zeros((0,))

        for i, s in enumerate(sub):
            gf_idx = f_starts[i] + s.flow_index
            logit_parts = [keep_all[gf_idx : gf_idx + 1]]
            if s.graph.has_cancel[s.flow_index]:
                logit_parts.append(cancel_all[gf_idx : gf_idx + 1])
            pa, pb = p_slices[i]
            if pb > pa:
                sub_owner = owner[pa:pb]
                pm = sub_owner == gf_idx
                if pm.any():
                    logit_parts.append(path_scores_all[pa:pb][pm])
            logits = torch.cat(logit_parts, dim=0)
            dist = torch.distributions.Categorical(
                logits=logits.masked_fill(~masks_dev[i], -torch.inf)
            )
            all_lps.append(dist.log_prob(acts_dev[i]))
            all_ents.append(dist.entropy())

    return torch.stack(all_lps), torch.stack(all_ents)
