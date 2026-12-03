"""论文 v12 Phase 3 RL 基线 3：链路状态图 DQN 路由（GRouting，光链路适配版 [18]）。

对照 Wang 等 [18]（HotICN 2021 算法 2）并统一对齐本场景硬件接口：
1. LinkStateGNNEncoder：仅基于当前物理链路状态特征与终端邻接关系做同构图消息传递
   （不包含异构双通路解耦 m^share/m^port、竞争者备路需求 z_{g,e} 与去重对数计数）；
2. GRoutingQNetwork：面向每条流的 K 条 BTRDR 候选完整路径（及 KEEP/CANCEL 控制动作）
   估计动作价值 Q(s, a)，在物理可行掩码内以 ε-greedy 训练、以 argmax 贪心选路；
3. 连续物理时间 Double-DQN 训练：采用与主方法一致的连续物理折扣因子 exp(-β Δt_n)、
   并行 CPU 经验采集与 GPU 合批目标网络更新。
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_node_sequence
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from .batching import _merge_disjoint_graphs, _to_device_graph
from .graph import (
    HETERO_EDGE_DIM,
    HETERO_FLOW_DIM,
    HETERO_PATH_DIM,
    HETERO_TERMINAL_DIM,
    HeteroGraphInput,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from .hetero_model import _mlp, _scatter_mean
from .parallel import ParallelRolloutPool, build_env_from_raw
from .trainer import _resolve_device


@dataclass(frozen=True)
class GRoutingTrainConfig:
    """光链路适配版 GRouting（Graph-DQN）训练超参数配置。"""

    rollout_steps: int = 24
    updates: int = 20
    hidden_dim: int = 64
    num_gnn_layers: int = 2
    learning_rate: float = 3e-4
    discount_rate: float = 0.01
    batch_size: int = 128
    replay_capacity: int = 4000
    updates_per_collect: int = 4
    target_sync_interval: int = 5
    epsilon_start: float = 0.30
    epsilon_end: float = 0.05
    max_grad_norm: float = 1.0
    seed: int = 7
    order_seed: int = 17
    order_mode: str = "random"
    use_lookahead: bool = True
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.order_mode not in ("random", "arrival", "reverse"):
            raise ValueError("order_mode 须为 random、arrival 或 reverse")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        for name in (
            "rollout_steps",
            "updates",
            "hidden_dim",
            "num_gnn_layers",
            "batch_size",
            "replay_capacity",
            "updates_per_collect",
            "target_sync_interval",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if not math.isfinite(self.discount_rate) or self.discount_rate <= 0.0:
            raise ValueError("discount_rate 必须是正有限数")


class LinkStateGNNEncoder(nn.Module):
    """基于物理链路与共用终端邻接的同构链路状态图编码器。"""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.edge_init = _mlp(HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        self.term_init = _mlp(HETERO_TERMINAL_DIM, hidden_dim, hidden_dim)
        self.edge_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.msg_mlps = nn.ModuleList(
            [_mlp(3 * hidden_dim, hidden_dim, hidden_dim) for _ in range(num_layers)]
        )

    def encode_edges(self, graph: HeteroGraphInput, device: torch.device) -> torch.Tensor:
        """经共用终端汇聚邻边链路状态，输出每条物理边的潜空间嵌入 (N_edge, H)。"""
        x_edge = graph.edge_features.to(device)
        x_term = graph.terminal_features.to(device)
        n_edge = x_edge.shape[0]
        n_term = x_term.shape[0]
        if n_edge == 0:
            return x_edge.new_zeros((0, self.hidden_dim))

        h_e = self.edge_norms[0](self.edge_init(x_edge))
        if n_term == 0:
            return h_e

        edge_terms = graph.edge_terminal_idx.to(device)
        t0 = edge_terms[:, 0]
        t1 = edge_terms[:, 1]
        t_both = torch.cat([t0, t1], dim=0)
        h_t = self.term_init(x_term)

        for layer_idx in range(self.num_layers):
            h_both = torch.cat([h_e, h_e], dim=0)
            term_ctx = _scatter_mean(h_both, t_both, n_term) + h_t
            nbr_ctx = torch.cat([term_ctx[t0], term_ctx[t1]], dim=-1)
            delta = self.msg_mlps[layer_idx](torch.cat([h_e, nbr_ctx], dim=-1))
            norm = self.edge_norms[min(layer_idx, len(self.edge_norms) - 1)]
            h_e = norm(h_e + delta)
        return h_e


class GRoutingQNetwork(nn.Module):
    """面向 K 条候选完整路径与控制动作的 Graph-DQN 动作价值网络 Q(o_{n,k}, a)。"""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = LinkStateGNNEncoder(hidden_dim=hidden_dim, num_layers=num_layers)
        self.flow_proj = _mlp(HETERO_FLOW_DIM, hidden_dim, hidden_dim)
        self.path_proj = _mlp(HETERO_PATH_DIM + hidden_dim, hidden_dim, hidden_dim)
        self.q_route_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.q_keep_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.q_cancel_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def _global_edge_context(
        self, h_edge: torch.Tensor, graph: HeteroGraphInput, device: torch.device
    ) -> torch.Tensor:
        if h_edge.shape[0] == 0:
            return h_edge.new_zeros((self.hidden_dim,))
        return h_edge.mean(dim=0)

    def q_values_single(
        self, graph: HeteroGraphInput, flow_index: int
    ) -> torch.Tensor:
        """为单张图内指定流计算 [KEEP, (可选 CANCEL), ROUTE...] 动作的 Q 值向量。"""
        device = next(self.parameters()).device
        h_edge = self.encoder.encode_edges(graph, device)
        edge_ctx = self._global_edge_context(h_edge, graph, device)

        x_flow = graph.flow_features.to(device)
        h_f = self.flow_proj(x_flow[flow_index])
        base_ctx = torch.cat([h_f, edge_ctx], dim=-1)
        q_parts = [self.q_keep_head(base_ctx)]
        if graph.has_cancel[flow_index]:
            q_parts.append(self.q_cancel_head(base_ctx))

        owner = graph.path_owner_flow.to(device)
        p_mask = owner == flow_index
        if bool(p_mask.any()):
            x_path = graph.path_features.to(device)
            pe_path = graph.pe_path_idx.to(device)
            pe_edge = graph.pe_edge_idx.to(device)
            pooled_e = _scatter_mean(h_edge[pe_edge], pe_path, x_path.shape[0])
            p_emb = self.path_proj(torch.cat([x_path[p_mask], pooled_e[p_mask]], dim=-1))
            hf_rep = h_f.unsqueeze(0).expand(p_emb.shape[0], -1)
            q_routes = self.q_route_head(torch.cat([hf_rep, p_emb], dim=-1)).squeeze(-1)
            q_parts.append(q_routes)
        return torch.cat(q_parts, dim=0)

    def q_values_batch(
        self,
        bg: HeteroGraphInput,
        edge_gid: torch.Tensor,
        f_starts: list[int],
        p_slices: list[tuple[int, int]],
        flow_indices: list[int],
        masks_dev: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """在合并后的分块超图上并行前向计算全批样本的 Q 值向量，加速 GPU 批量梯度更新。"""
        device = next(self.parameters()).device
        n_sub = len(flow_indices)
        h_edge = self.encoder.encode_edges(bg, device)
        edge_ctx_all = _scatter_mean(h_edge, edge_gid, n_sub)
        h_flow_all = self.flow_proj(bg.flow_features)

        if bg.path_features.shape[0] > 0:
            pooled_e = _scatter_mean(h_edge[bg.pe_edge_idx], bg.pe_path_idx, bg.path_features.shape[0])
            p_emb_all = self.path_proj(torch.cat([bg.path_features, pooled_e], dim=-1))
            q_route_all = self.q_route_head(
                torch.cat([h_flow_all[bg.path_owner_flow], p_emb_all], dim=-1)
            ).squeeze(-1)
        else:
            q_route_all = h_flow_all.new_zeros((0,))

        q_lists: list[torch.Tensor] = []
        max_qs: list[torch.Tensor] = []
        for i, f_local in enumerate(flow_indices):
            gf = f_starts[i] + f_local
            base = torch.cat([h_flow_all[gf], edge_ctx_all[i]], dim=-1)
            parts = [self.q_keep_head(base)]
            if bg.has_cancel[gf]:
                parts.append(self.q_cancel_head(base))
            pa, pb = p_slices[i]
            if pb > pa:
                pm = bg.path_owner_flow[pa:pb] == gf
                if bool(pm.any()):
                    parts.append(q_route_all[pa:pb][pm])
            q_vec = torch.cat(parts, dim=0)
            q_lists.append(q_vec)
            masked_q = q_vec.masked_fill(~masks_dev[i], -1e9)
            max_qs.append(masked_q.max())
        return q_lists, torch.stack(max_qs)


@dataclass
class DQNTransition:
    """连续物理时间 Graph-DQN 单流转移样本。"""

    graph: HeteroGraphInput
    flow_index: int
    mask: torch.Tensor
    action_index: int
    reward: float
    duration_s: float
    next_graph: HeteroGraphInput | None
    next_flow_index: int
    next_mask: torch.Tensor | None


def _flow_order(snapshot: Snapshot, order_rng: random.Random, order_mode: str) -> tuple[int, ...]:
    """按指定模式（random / arrival / reverse）确定本轮流级决策顺序。"""
    flow_ids = sorted(snapshot.flows)
    if order_mode == "random":
        return tuple(order_rng.sample(flow_ids, len(flow_ids)))
    return tuple(
        sorted(
            flow_ids,
            key=lambda fid: (snapshot.flows[fid].arrival_time, fid),
            reverse=(order_mode == "reverse"),
        )
    )


def _collect_dqn_transitions(
    env,
    q_net: GRoutingQNetwork,
    rollout_steps: int,
    epsilon: float,
    order_rng: random.Random,
    exp_rng: random.Random,
    *,
    order_mode: str = "random",
    use_lookahead: bool = True,
    discount_rate: float = 0.01,
) -> tuple[list[DQNTransition], dict]:
    """在 CPU 环境上按物理掩码执行 ε-greedy 逐流采样并构造连续折扣转移。

    为确保后手流的 Double-DQN bootstrap 状态与掩码严格包含下一轮全部前序流的实际占用，
    上轮转移先暂存于 pending，待该流在下轮实际顺序解码时再闭合写入 transitions；
    对已在中间退出网络的流闭合为终态，rollout 末步则基于当前物理快照做无副作用的
    顺序贪心预览闭合。
    """
    transitions: list[DQNTransition] = []
    compact = len(env.geometry.edges) > 500
    reward_sum = 0.0
    total_cand = 0
    masked_cand = 0
    flow_steps = 0
    pending: dict[int, tuple[HeteroGraphInput, int, torch.Tensor, int, float, float]] = {}
    last_result_snapshot: Snapshot | None = None

    def _close_exited_flows(active_fids: set[int] | frozenset[int]) -> None:
        for fid_done in [k for k in pending if k not in active_fids]:
            g_cur, f_idx_cur, m_cur, a_idx_cur, rew_cur, dur_cur = pending.pop(fid_done)
            transitions.append(
                DQNTransition(
                    graph=g_cur,
                    flow_index=f_idx_cur,
                    mask=m_cur,
                    action_index=a_idx_cur,
                    reward=rew_cur,
                    duration_s=dur_cur,
                    next_graph=None,
                    next_flow_index=-1,
                    next_mask=None,
                )
            )

    with torch.no_grad():
        for _ in range(rollout_steps):
            snapshot = env.observe()
            snapshot = btrdr_candidate_snapshot(
                snapshot,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=use_lookahead,
                max_hops=env.config.max_hops,
            )
            _close_exited_flows(snapshot.flows.keys())
            order = _flow_order(snapshot, order_rng, order_mode)

            round_records: dict[int, tuple[HeteroGraphInput, int, torch.Tensor, int]] = {}
            actions = {}
            work_snap = snapshot
            use_compact = compact or len(work_snap.links) > 500
            ep_ratios = compute_endpoint_avail_ratios(work_snap) if use_compact else None
            for fid in order:
                graph = build_hetero_graph(
                    work_snap,
                    allow_cancel=True,
                    use_lookahead=use_lookahead,
                    compact_edges=use_compact,
                    endpoint_avail_ratios=ep_ratios,
                )
                f_idx = graph.flow_ids.index(fid)
                options = graph.actions[f_idx]
                can_preview = getattr(env, "can_preview_action", None)
                if can_preview is not None:
                    previews = None
                    valid_flags = [can_preview(work_snap, fid, opt) for opt in options]
                else:
                    previews = [env.preview_action(work_snap, fid, opt) for opt in options]
                    valid_flags = [pv is not None for pv in previews]
                mask = torch.tensor(valid_flags, dtype=torch.bool)
                if fid in pending:
                    # 用本轮包含前序流实际占用后的图和掩码闭合上一轮样本
                    g_prev, f_idx_prev, m_prev, a_prev, rew_prev, dur_prev = pending.pop(fid)
                    transitions.append(
                        DQNTransition(
                            graph=g_prev,
                            flow_index=f_idx_prev,
                            mask=m_prev,
                            action_index=a_prev,
                            reward=rew_prev,
                            duration_s=dur_prev,
                            next_graph=graph,
                            next_flow_index=f_idx,
                            next_mask=mask,
                        )
                    )

                total_cand += sum(1 for o in options if o.kind == ActionKind.ROUTE)
                masked_cand += sum(
                    1 for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE and not ok
                )
                valid_indices = [i for i, ok in enumerate(valid_flags) if ok]
                if exp_rng.random() < epsilon:
                    act_idx = exp_rng.choice(valid_indices)
                else:
                    q_vec = q_net.q_values_single(graph, f_idx)
                    act_idx = int(q_vec.masked_fill(~mask, -1e9).argmax())

                round_records[fid] = (graph, f_idx, mask, act_idx)
                actions[fid] = options[act_idx]
                work_snap = (
                    env.preview_action(work_snap, fid, options[act_idx])
                    if previews is None
                    else previews[act_idx]
                )
                work_snap = replace(
                    work_snap,
                    candidates={k: v for k, v in work_snap.candidates.items() if k != fid},
                )
                flow_steps += 1

            result = env.step(actions, order=order, discount_rate=discount_rate)
            rew = float(result.discounted_reward)
            dur = float(result.duration_s)
            reward_sum += rew
            last_result_snapshot = result.snapshot
            for fid_cur, rec in round_records.items():
                pending[fid_cur] = (*rec, rew, dur)

        if pending and last_result_snapshot is not None:
            _close_exited_flows(last_result_snapshot.flows.keys())
            if pending:
                term_snap = btrdr_candidate_snapshot(
                    last_result_snapshot,
                    processing_s=env.config.relay_processing_s,
                    max_paths=env.config.max_paths,
                    use_lookahead=use_lookahead,
                    max_hops=env.config.max_hops,
                )
                # 末步预览仅推演局部 work_snap，不改变环境步数也不消费采样期 order_rng 状态
                preview_rng = random.Random()
                preview_rng.setstate(order_rng.getstate())
                preview_order = _flow_order(term_snap, preview_rng, order_mode)
                work_snap = term_snap
                use_compact = compact or len(work_snap.links) > 500
                ep_ratios = compute_endpoint_avail_ratios(work_snap) if use_compact else None
                for fid in preview_order:
                    graph = build_hetero_graph(
                        work_snap,
                        allow_cancel=True,
                        use_lookahead=use_lookahead,
                        compact_edges=use_compact,
                        endpoint_avail_ratios=ep_ratios,
                    )
                    f_idx = graph.flow_ids.index(fid)
                    options = graph.actions[f_idx]
                    can_preview = getattr(env, "can_preview_action", None)
                    if can_preview is not None:
                        previews = None
                        valid_flags = [can_preview(work_snap, fid, opt) for opt in options]
                    else:
                        previews = [env.preview_action(work_snap, fid, opt) for opt in options]
                        valid_flags = [pv is not None for pv in previews]
                    mask = torch.tensor(valid_flags, dtype=torch.bool)
                    if fid in pending:
                        g_prev, f_idx_prev, m_prev, a_prev, rew_prev, dur_prev = pending.pop(fid)
                        transitions.append(
                            DQNTransition(
                                graph=g_prev,
                                flow_index=f_idx_prev,
                                mask=m_prev,
                                action_index=a_prev,
                                reward=rew_prev,
                                duration_s=dur_prev,
                                next_graph=graph,
                                next_flow_index=f_idx,
                                next_mask=mask,
                            )
                        )
                    if not pending:
                        break
                    q_vec = q_net.q_values_single(graph, f_idx)
                    act_idx = int(q_vec.masked_fill(~mask, -1e9).argmax())
                    work_snap = (
                        env.preview_action(work_snap, fid, options[act_idx])
                        if previews is None
                        else previews[act_idx]
                    )
                    work_snap = replace(
                        work_snap,
                        candidates={k: v for k, v in work_snap.candidates.items() if k != fid},
                    )

    stats = {
        "mean_reward": reward_sum / max(rollout_steps, 1),
        "flow_steps": flow_steps,
        "masked_candidate_ratio": (masked_cand / total_cand) if total_cand > 0 else 0.0,
        "env_time": float(env.time),
        "invalid": int(env.totals["invalid"]),
    }
    return transitions, stats


def _dqn_worker_collect(args: tuple) -> tuple[list[DQNTransition], dict]:
    (
        state_cpu,
        raw_config,
        seed,
        order_seed,
        exp_seed,
        rollout_steps,
        epsilon,
        cfg_dict,
    ) = args
    from .parallel import _configure_worker_threads

    _configure_worker_threads()
    cfg = GRoutingTrainConfig(**cfg_dict)
    random.seed(seed)
    torch.manual_seed(seed)
    env = build_env_from_raw(seed, raw_config)
    net = GRoutingQNetwork(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_gnn_layers).to("cpu")
    net.load_state_dict(state_cpu)
    net.eval()
    return _collect_dqn_transitions(
        env,
        net,
        rollout_steps,
        epsilon,
        random.Random(order_seed),
        random.Random(exp_seed),
        order_mode=cfg.order_mode,
        use_lookahead=cfg.use_lookahead,
        discount_rate=cfg.discount_rate,
    )


def _dqn_persistent_worker(
    conn,
    raw_config: dict,
    worker_id: int,
    cfg_dict: dict,
    phase_stride_s: float,
    shared_table_spec: dict | None = None,
) -> None:
    """持久化 GRouting 采样进程，维持连续时间环境不重置。"""
    env = None
    try:
        from .parallel import _configure_worker_threads

        _configure_worker_threads()
        cfg = GRoutingTrainConfig(**cfg_dict)
        seed = cfg.seed + worker_id * 1009
        random.seed(seed)
        torch.manual_seed(seed)
        env = build_env_from_raw(
            seed,
            raw_config,
            start_time_offset_s=worker_id * phase_stride_s,
            shared_table_spec=shared_table_spec,
        )
        net = GRoutingQNetwork(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_gnn_layers).to("cpu")
        net.eval()
        order_rng = random.Random(cfg.order_seed + worker_id * 1009)
        exp_rng = random.Random(cfg.seed + 7919 + worker_id * 1009)
        conn.send(("ready", worker_id))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            state_cpu, rollout_steps, epsilon = msg
            net.load_state_dict(state_cpu)
            trans, stats = _collect_dqn_transitions(
                env,
                net,
                rollout_steps,
                epsilon,
                order_rng,
                exp_rng,
                order_mode=cfg.order_mode,
                use_lookahead=cfg.use_lookahead,
                discount_rate=cfg.discount_rate,
            )
            conn.send(("ok", trans, stats))
    except BaseException as exc:  # pragma: no cover
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None and hasattr(env.geometry, "close"):
            env.geometry.close()
        conn.close()


def _update_double_dqn(
    q_net: GRoutingQNetwork,
    target_net: GRoutingQNetwork,
    optimizer: torch.optim.Optimizer,
    batch: list[DQNTransition],
    discount_rate: float,
    max_grad_norm: float,
    device: torch.device,
) -> tuple[float, float]:
    """基于连续时间折扣 γ_n = exp(-β Δt_n) 执行批量 Double-DQN 损失更新。"""
    bg_raw, _, egid_raw, f_starts, p_slices = _merge_disjoint_graphs([t.graph for t in batch])
    bg = _to_device_graph(bg_raw, device)
    egid = egid_raw.to(device)
    masks_dev = [t.mask.to(device) for t in batch]
    q_lists, _ = q_net.q_values_batch(
        bg, egid, f_starts, p_slices, [t.flow_index for t in batch], masks_dev
    )
    q_taken = torch.stack([q_lists[i][t.action_index] for i, t in enumerate(batch)])

    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
    durations = torch.tensor([t.duration_s for t in batch], dtype=torch.float32, device=device)
    gammas = torch.exp(-discount_rate * durations.clamp_min(0.0))

    targets = rewards.clone()
    non_term_indices = [i for i, t in enumerate(batch) if t.next_graph is not None and t.next_flow_index >= 0]
    if non_term_indices:
        with torch.no_grad():
            n_sub = [batch[i] for i in non_term_indices]
            nbg_raw, _, negid_raw, nf_starts, np_slices = _merge_disjoint_graphs(
                [t.next_graph for t in n_sub]
            )
            nbg = _to_device_graph(nbg_raw, device)
            negid = negid_raw.to(device)
            n_masks = [t.next_mask.to(device) for t in n_sub]
            n_fidxs = [t.next_flow_index for t in n_sub]
            # Double-DQN：在线网选最优合法动作，目标网估值
            nq_online, _ = q_net.q_values_batch(nbg, negid, nf_starts, np_slices, n_fidxs, n_masks)
            nq_target, _ = target_net.q_values_batch(nbg, negid, nf_starts, np_slices, n_fidxs, n_masks)
            next_vals = []
            for k in range(len(n_sub)):
                best_a = int(nq_online[k].masked_fill(~n_masks[k], -1e9).argmax())
                next_vals.append(nq_target[k][best_a])
            next_val_t = torch.stack(next_vals)
            idx_t = torch.tensor(non_term_indices, dtype=torch.long, device=device)
            targets[idx_t] = rewards[idx_t] + gammas[idx_t] * next_val_t

    loss = F.smooth_l1_loss(q_taken, targets.detach())
    if not torch.isfinite(loss):
        raise FloatingPointError("GRouting DQN 损失出现非有限值")
    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            q_net.parameters(), max_grad_norm, error_if_nonfinite=True
        )
    )
    optimizer.step()
    return float(loss.detach()), grad_norm


def train_grouting(
    raw_config: dict,
    config: GRoutingTrainConfig,
    output_dir: Path | str,
    *,
    num_workers: int = 1,
    phase_stride_s: float = 0.0,
    show_progress: bool = False,
) -> dict:
    """训练光链路适配版 GRouting（Graph-DQN）并保存兼容统一评估器的检查点。"""
    import multiprocessing

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(p.exists() for p in artifacts):
        raise FileExistsError(f"实验输出已存在：{output_dir}")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = _resolve_device(config.device)

    q_net = GRoutingQNetwork(hidden_dim=config.hidden_dim, num_layers=config.num_gnn_layers).to(device)
    target_net = GRoutingQNetwork(
        hidden_dim=config.hidden_dim, num_layers=config.num_gnn_layers
    ).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.learning_rate)

    replay: deque[DQNTransition] = deque(maxlen=config.replay_capacity)
    rng = random.Random(config.seed + 313)
    cfg_dict = asdict(config)

    # 创建单进程或持久并行环境池
    processes: list = []
    conns: list = []
    single_env = None
    single_cpu_net = None
    single_order_rng = None
    single_exp_rng = None

    if num_workers <= 1:
        single_env = build_env_from_raw(config.seed, raw_config)
        single_cpu_net = GRoutingQNetwork(
            hidden_dim=config.hidden_dim, num_layers=config.num_gnn_layers
        ).to("cpu")
        single_cpu_net.eval()
        single_order_rng = random.Random(config.order_seed)
        single_exp_rng = random.Random(config.seed + 7919)
        env_cfg_dict = asdict(single_env.config)
        sc_cfg_dict = getattr(single_env, "scenario_config", None)
    shared_table = None
    history: list[dict] = []
    t_start = perf_counter()
    try:
        if num_workers > 1:
            from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

            # 多进程下由主进程统一构建只读星座共享内存表，子进程按起始偏移切片零拷贝挂载
            shared_table = SharedWalkerGeometryTable(
                raw_config,
                max_start_offset_s=max(0, num_workers - 1) * max(0.0, phase_stride_s),
                enabled=True,
            )
            probe_env = build_env_from_raw(
                config.seed,
                raw_config,
                shared_table_spec=shared_table.spec,
            )
            env_cfg_dict = asdict(probe_env.config)
            sc_cfg_dict = getattr(probe_env, "scenario_config", None)
            if hasattr(probe_env.geometry, "close"):
                probe_env.geometry.close()
            ctx = multiprocessing.get_context("spawn")
            for wid in range(num_workers):
                p_conn, c_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_dqn_persistent_worker,
                    args=(c_conn, raw_config, wid, cfg_dict, phase_stride_s, shared_table.spec),
                    daemon=True,
                )
                proc.start()
                c_conn.close()
                processes.append(proc)
                conns.append(p_conn)
            for wid, conn in enumerate(conns):
                msg = conn.recv()
                if not isinstance(msg, tuple) or msg[0] != "ready":
                    raise RuntimeError(f"GRouting 工作进程 {wid} 启动失败：{msg}")

        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train(grouting,w={num_workers})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            for upd in range(config.updates):
                frac = upd / max(1, config.updates - 1)
                epsilon = config.epsilon_start + frac * (config.epsilon_end - config.epsilon_start)
                state_cpu = {k: v.detach().cpu() for k, v in q_net.state_dict().items()}
                t0 = perf_counter()
                worker_stats: list[dict] = []
                if num_workers <= 1:
                    single_cpu_net.load_state_dict(state_cpu)
                    trans, st = _collect_dqn_transitions(
                        single_env,
                        single_cpu_net,
                        config.rollout_steps,
                        epsilon,
                        single_order_rng,
                        single_exp_rng,
                        order_mode=config.order_mode,
                        use_lookahead=config.use_lookahead,
                        discount_rate=config.discount_rate,
                    )
                    replay.extend(trans)
                    worker_stats.append(st)
                else:
                    for conn in conns:
                        conn.send((state_cpu, config.rollout_steps, epsilon))
                    for wid, conn in enumerate(conns):
                        reply = conn.recv()
                        if not isinstance(reply, tuple) or reply[0] != "ok":
                            raise RuntimeError(f"GRouting 工作进程 {wid} 失败：{reply}")
                        replay.extend(reply[1])
                        worker_stats.append(reply[2])
                t_collect = perf_counter() - t0

                t1 = perf_counter()
                q_net.train()
                losses: list[float] = []
                gnorms: list[float] = []
                if len(replay) >= 1:
                    buf_list = list(replay)
                    bs = min(config.batch_size, len(buf_list))
                    for _ in range(config.updates_per_collect):
                        batch = rng.sample(buf_list, bs)
                        l_val, g_val = _update_double_dqn(
                            q_net,
                            target_net,
                            optimizer,
                            batch,
                            config.discount_rate,
                            config.max_grad_norm,
                            device,
                        )
                        losses.append(l_val)
                        gnorms.append(g_val)
                q_net.eval()
                if (upd + 1) % config.target_sync_interval == 0:
                    target_net.load_state_dict(q_net.state_dict())
                t_upd = perf_counter() - t1

                row = {
                    "update": upd + 1,
                    "epsilon": epsilon,
                    "replay_size": len(replay),
                    "td_loss": (sum(losses) / len(losses)) if losses else 0.0,
                    "gradient_norm": (sum(gnorms) / len(gnorms)) if gnorms else 0.0,
                    "mean_reward": sum(s["mean_reward"] for s in worker_stats) / len(worker_stats),
                    "masked_candidate_ratio": sum(s["masked_candidate_ratio"] for s in worker_stats)
                    / len(worker_stats),
                    "environment_time": worker_stats[0]["env_time"],
                    "total_invalid": sum(s["invalid"] for s in worker_stats),
                    "rollout_collect_s": t_collect,
                    "dqn_update_s": t_upd,
                    "steps": (upd + 1) * config.rollout_steps * max(1, num_workers),
                }
                history.append(row)
                log_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
                pbar.set_postfix(
                    loss=f"{row['td_loss']:.2f}",
                    r=f"{row['mean_reward']:.1f}",
                    eps=f"{epsilon:.2f}",
                    refresh=False,
                )
                pbar.update(1)
    finally:
        for conn in conns:
            try:
                conn.send(None)
                conn.close()
            except OSError:
                pass
        for proc in processes:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        if shared_table is not None:
            shared_table.close()
        if single_env is not None and hasattr(single_env.geometry, "close"):
            single_env.geometry.close()

    summary = {
        "algorithm": "grouting_dqn",
        "config": cfg_dict,
        "num_workers": int(num_workers),
        "resolved_device": str(device),
        "total_wall_seconds": perf_counter() - t_start,
        "total_steps": config.rollout_steps * config.updates * max(1, num_workers),
        "last_update": history[-1],
        "environment_config": env_cfg_dict,
        "scenario_config": sc_cfg_dict,
    }
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "scenario": sc_cfg_dict,
                "environment": env_cfg_dict,
                "training": cfg_dict,
                "num_workers": int(num_workers),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in q_net.state_dict().items()},
            "config": cfg_dict,
            "environment_config": env_cfg_dict,
            "scenario_config": sc_cfg_dict,
            "allow_rejection": bool(env_cfg_dict.get("allow_rejection", False)),
            "summary": summary,
        },
        artifacts[0],
    )
    artifacts[2].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


class LoadedGRoutingPolicy:
    """提供与主方法一致的 step(env, snapshot, until=...) 评估接口。"""

    def __init__(
        self,
        q_net: GRoutingQNetwork,
        *,
        allow_rejection: bool = False,
        deterministic: bool = True,
        order_mode: str = "random",
        order_seed: int = 17,
        use_lookahead: bool = True,
    ) -> None:
        self.q_net = q_net.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.order_mode = order_mode
        self.order_rng = random.Random(order_seed)
        self.use_lookahead = use_lookahead
        self.last_round_stats: dict = {}

    def decide(self, env, snapshot):
        """生成当前轮的 (order, actions) 决策并更新轮内诊断，便于计入计算时延后校验提交。"""
        snapshot = btrdr_candidate_snapshot(
            snapshot,
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=self.use_lookahead,
            max_hops=env.config.max_hops,
        )
        flow_ids = sorted(snapshot.flows)
        if self.order_mode == "random":
            order = tuple(self.order_rng.sample(flow_ids, len(flow_ids)))
        else:
            order = tuple(
                sorted(
                    flow_ids,
                    key=lambda fid: (snapshot.flows[fid].arrival_time, fid),
                    reverse=(self.order_mode == "reverse"),
                )
            )
        actions = {}
        work_snap = snapshot
        compact = len(work_snap.links) > 500
        ep_ratios = compute_endpoint_avail_ratios(work_snap) if compact else None
        total_cand = masked_cand = only_keep_cnt = only_kc_cnt = seq_sum = 0

        with torch.no_grad():
            for fid in order:
                graph = build_hetero_graph(
                    work_snap,
                    allow_cancel=True,
                    use_lookahead=self.use_lookahead,
                    compact_edges=compact,
                    endpoint_avail_ratios=ep_ratios,
                )
                f_idx = graph.flow_ids.index(fid)
                options = graph.actions[f_idx]
                can_preview = getattr(env, "can_preview_action", None)
                if can_preview is not None:
                    previews = None
                    valid_flags = [can_preview(work_snap, fid, o) for o in options]
                else:
                    previews = [env.preview_action(work_snap, fid, o) for o in options]
                    valid_flags = [pv is not None for pv in previews]
                mask = torch.tensor(valid_flags, dtype=torch.bool)
                q_vec = self.q_net.q_values_single(graph, f_idx)
                masked_q = q_vec.masked_fill(~mask, -torch.inf)
                act_idx = int(masked_q.argmax())

                total_cand += sum(1 for o in options if o.kind == ActionKind.ROUTE)
                masked_cand += sum(
                    1 for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE and not ok
                )
                seq_sum += len(
                    {
                        path_node_sequence(work_snap.flows[fid].source, o.path)
                        for o in options
                        if o.kind == ActionKind.ROUTE and o.path
                    }
                )
                if not any(ok for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE):
                    only_kc_cnt += 1
                    if len(options) >= 1 and options[0].kind == ActionKind.KEEP and valid_flags[0] and sum(valid_flags) == 1:
                        only_keep_cnt += 1

                actions[fid] = options[act_idx]
                work_snap = (
                    env.preview_action(work_snap, fid, options[act_idx])
                    if previews is None
                    else previews[act_idx]
                )
                work_snap = replace(
                    work_snap,
                    candidates={k: v for k, v in work_snap.candidates.items() if k != fid},
                )

        self.last_round_stats = {
            "k_flows": len(order),
            "total_candidates": total_cand,
            "masked_candidates": masked_cand,
            "only_keep": only_keep_cnt,
            "only_keep_or_cancel": only_kc_cnt,
            "distinct_node_sequences": seq_sum,
        }
        return order, actions

    def step(self, env, snapshot, *, until: float | None = None):
        order, actions = self.decide(env, snapshot)
        if until is not None:
            return env.step(actions, order=order, until=until)
        return env.step(actions, order=order)


def load_grouting_policy(
    checkpoint: Path | str,
    *,
    deterministic: bool = True,
    order_seed: int | None = None,
    device: str = "cpu",
) -> LoadedGRoutingPolicy:
    """加载 GRouting（Graph-DQN）检查点。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = GRoutingTrainConfig(**saved["config"])
    target_dev = _resolve_device(device)
    net = GRoutingQNetwork(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_gnn_layers).to(target_dev)
    net.load_state_dict(saved["model_state"])
    return LoadedGRoutingPolicy(
        net,
        allow_rejection=bool(saved.get("allow_rejection", False)),
        deterministic=deterministic,
        order_mode=cfg.order_mode,
        order_seed=cfg.order_seed if order_seed is None else order_seed,
        use_lookahead=cfg.use_lookahead,
    )
