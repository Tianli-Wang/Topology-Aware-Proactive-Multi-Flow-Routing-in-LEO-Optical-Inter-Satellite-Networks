"""异构图分块不连通超图合并与 GPU/CPU 批量前向计算引擎。

从 experiment/gate2.py 抽离为 learning 层公共组件，同时支持 Gate 2 与 Phase 3 大规模并发：
1. 无损合并多张独立快照异构图为分块不连通超图（_merge_disjoint_graphs）；
2. 自适应双维度分块：同时约束单块图数上限 chunk_size 与需求边数上限 max_demands_per_chunk，
   防止 r2_attention 的 O(U^2) 掩码矩阵或高并发千星批训练在单卡（如 12 GB 4070 Ti）上显存溢出；
3. 预迁移块缓存（_prepare_critic_chunks / _prepare_actor_chunks），避免多个 PPO epoch 重复 H2D 传输。
"""

from __future__ import annotations

from dataclasses import dataclass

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
    return [
        (_to_device_graph(bg, device), fgid.to(device), egid.to(device), n_sub)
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
        max_actions = max(int(s.mask.shape[0]) for s in sub)
        masks_pad = torch.zeros((n_sub, max_actions), dtype=torch.bool)
        path_dst_sample: list[int] = []
        path_dst_slot: list[int] = []
        path_src_idx: list[int] = []

        for i, s in enumerate(sub):
            gf_idx = f_starts[i] + s.flow_index
            has_c = bool(s.graph.has_cancel[s.flow_index])
            gf_indices_list.append(gf_idx)
            has_cancel_list.append(has_c)
            acts_list.append(int(s.action_index))
            m_len = int(s.mask.shape[0])
            masks_pad[i, :m_len] = s.mask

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
        ))
    return chunks


def _move_actor_chunks(chunks_cpu: list[tuple], device: torch.device) -> list[tuple]:
    """将 CPU 预合并 Actor 分块迁移至目标计算设备（CPU 设备零拷贝直通）。"""
    if device.type == "cpu":
        return chunks_cpu
    return [
        (
            _to_device_graph(bg, device),
            n_sub,
            max_actions,
            gf_indices.to(device),
            has_cancel_t.to(device),
            masks_pad.to(device),
            acts_t.to(device),
            path_dst_sample.to(device),
            path_dst_slot.to(device),
            path_src_idx.to(device),
        )
        for (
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
        ) in chunks_cpu
    ]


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


def resolve_chunk_limits(arch: str, device: torch.device) -> tuple[int, int]:
    """按模型架构与目标设备显存自适应选择 (chunk_size, max_demands_per_chunk)。"""
    # r2_attention 包含 O(U^2) 稠密掩码，保持小块以防大张量显存溢出
    if arch == "r2_attention":
        return 32, 1536
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024.0**3)
        # 24 GiB 以上大显存显卡（如 A100 80 GB）使用大块，显著减少零碎 kernel 调度开销
        if total_gib >= 24.0:
            return 256, 32768
        return 64, 8192
    return 32, 4096


def pack_rollout_for_ipc(
    rollout,
    *,
    arch: str,
    clip_mode: str,
    chunk_size: int = 32,
    max_demands_per_chunk: int | None = None,
) -> PackedRollout:
    """在采样进程内完成 Critic/Actor 分块超图合并并剥离 actions/flow_ids，大幅降低 Pipe 反序列化开销。"""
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
    flat_samples: list = []
    event_sample_ranges: list[tuple[int, int]] = []
    for samples in rollout.flow_samples:
        s_start = len(flat_samples)
        flat_samples.extend(samples)
        event_sample_ranges.append((s_start, len(flat_samples)))

    if flat_samples:
        sample_graphs = [s.graph for s in flat_samples]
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
            flat_samples,
            chunk_size=chunk_size,
            max_demands_per_chunk=max_demands,
            spans=actor_spans,
        )
    else:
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
        sample_old_lps=[float(s.old_log_prob) for s in flat_samples],
        total_flows=len(flat_samples),
        arch=arch,
        clip_mode=clip_mode,
        total_candidates=sum(s.total_candidates for s in flat_samples),
        masked_candidates=sum(s.masked_candidates for s in flat_samples),
        only_keep_count=sum(1 for s in flat_samples if s.only_keep),
        only_keep_or_cancel_count=sum(1 for s in flat_samples if s.only_keep_or_cancel),
        distinct_node_sequences=sum(s.distinct_node_sequences for s in flat_samples),
        candidate_gen_ms=list(rollout.candidate_gen_ms),
        round_decode_ms=list(rollout.round_decode_ms),
    )


def _forward_critic_chunk(
    model: HeteroFlowActorCritic,
    chunk: tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int],
) -> torch.Tensor:
    """对单个预迁移 Critic 分块超图执行前向估值，返回形状为 (n_sub,) 的状态价值张量。"""
    bg, fgid, egid, n_sub = chunk
    c_flow, _, c_edge = model.critic_encoder.encode(bg)
    flow_pool = _scatter_mean(c_flow, fgid, n_sub)
    edge_pool = _scatter_mean(c_edge, egid, n_sub)
    v_in = torch.cat([flow_pool, edge_pool, bg.global_features], dim=-1)
    return model.critic_head(v_in).squeeze(-1)


def _forward_actor_chunk_masked_logits(
    model: HeteroFlowActorCritic,
    chunk: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对单个预迁移 Actor 分块超图向量化前向计算 (masked_logits, acts_t, masks_pad)。"""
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
    h_flow, h_path, _ = model.actor_encoder.encode(bg)
    h_flow_norm = model.actor_flow_norm(h_flow)
    keep_all = model.actor_keep_head(h_flow_norm).squeeze(-1)
    cancel_all = model.actor_cancel_head(h_flow_norm).squeeze(-1)
    if h_path.shape[0] > 0:
        path_scores_all, _ = model.score_paths(h_flow[bg.path_owner_flow], h_path)
    else:
        path_scores_all = h_flow.new_zeros((0,))

    # 向量化组装 (n_sub, max_actions) logits，彻底消除分块内逐样本 Python 循环
    logits = keep_all.new_full((n_sub, max_actions), -torch.inf)
    logits[:, 0] = keep_all[gf_indices]
    if has_cancel_t.any():
        logits[has_cancel_t, 1] = cancel_all[gf_indices[has_cancel_t]]
    if path_src_idx.numel() > 0:
        logits[path_dst_sample, path_dst_slot] = path_scores_all[path_src_idx]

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
    lp_parts: list[torch.Tensor] = []
    ent_parts: list[torch.Tensor] = []
    for chunk in chunks:
        lps, ents = _forward_actor_chunk(model, chunk)
        lp_parts.append(lps)
        ent_parts.append(ents)
    return torch.cat(lp_parts, dim=0), torch.cat(ent_parts, dim=0)
