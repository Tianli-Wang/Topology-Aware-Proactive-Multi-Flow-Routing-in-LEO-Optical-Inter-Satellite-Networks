"""论文 v12 Phase 3 RL 基线 2：深层图注意力增量演化路由（DGA-IES，光链路适配版 [17]）。

对照 Rao 等 [17]（IEEE Xplore doc. 11153769）并统一接入本场景物理接口：
1. DeepGraphAttentionPolicy（DGA）：在共用终端邻接的物理链路图上执行多层多头缩放图注意力
   （Multi-Head GAT）编码，提取全局/沿途链路嵌入并与候选路径特征融合打分；与 Hetero-MAPPO
   一样共享同一 BTRDR 候选池、随机顺位与物理可行掩码，但不包含双通路解耦与竞争者备路需求传播；
2. 增量演化强化学习（IES）：基于对偶高斯参数扰动（θ ± σ ε_i）、共随机数配对评估（CRN）
   与居中秩归一化适应度在连续物理时间折扣团队回报 G_β 上进行并行演化梯度更新。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
import math
import multiprocessing
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_node_sequence
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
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
from .parallel import _configure_worker_threads, build_env_from_raw
from .trainer import _resolve_device


@dataclass(frozen=True)
class DGAIESTrainConfig:
    """光链路适配版 DGA-IES 增量演化训练超参数配置。"""

    rollout_steps: int = 24
    updates: int = 20
    population_size: int = 12
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    sigma_init: float = 0.05
    sigma_decay: float = 0.995
    sigma_min: float = 0.005
    learning_rate: float = 0.02
    discount_rate: float = 0.01
    deterministic_rollout: bool = False
    seed: int = 7
    order_seed: int = 17
    order_mode: str = "random"
    use_lookahead: bool = True
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.order_mode not in ("random", "arrival", "reverse"):
            raise ValueError("order_mode 须为 random、arrival 或 reverse")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        for name in (
            "rollout_steps",
            "updates",
            "population_size",
            "hidden_dim",
            "num_heads",
            "num_layers",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.population_size % 2 != 0:
            raise ValueError("DGA-IES 对偶扰动要求 population_size 为正偶数")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim 必须能被 num_heads 整除")


class _MultiHeadLinkGATLayer(nn.Module):
    """基于物理边共用终端/自环邻接的稀疏多头缩放图注意力层。"""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h_e: torch.Tensor, edge_terms: torch.Tensor, num_terms: int) -> torch.Tensor:
        n_edge = h_e.shape[0]
        if n_edge == 0:
            return h_e
        if n_edge <= 512:
            # 中小规模紧凑图直接使用精准稀疏多头边–边注意力（共用至少一个终端的邻边 + 自环）
            t0 = edge_terms[:, 0]
            t1 = edge_terms[:, 1]
            same_t = (
                (t0[:, None] == t0[None, :])
                | (t0[:, None] == t1[None, :])
                | (t1[:, None] == t0[None, :])
                | (t1[:, None] == t1[None, :])
            )
            q = self.q_proj(h_e).view(n_edge, self.num_heads, self.head_dim).permute(1, 0, 2)
            k = self.k_proj(h_e).view(n_edge, self.num_heads, self.head_dim).permute(1, 0, 2)
            v = self.v_proj(h_e).view(n_edge, self.num_heads, self.head_dim).permute(1, 0, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~same_t.unsqueeze(0), -1e9)
            attn = torch.softmax(scores, dim=-1)
            agg = torch.matmul(attn, v).permute(1, 0, 2).contiguous().view(n_edge, self.hidden_dim)
            return self.norm(h_e + self.out_proj(agg))

        # 超大图回退为终端中介分块汇聚，避免 O(N_edge^2) 显存膨胀
        t_both = torch.cat([edge_terms[:, 0], edge_terms[:, 1]], dim=0)
        h_both = torch.cat([h_e, h_e], dim=0)
        t_ctx = _scatter_mean(h_both, t_both, num_terms)
        agg = 0.5 * (t_ctx[edge_terms[:, 0]] + t_ctx[edge_terms[:, 1]])
        return self.norm(h_e + self.out_proj(agg))


class DeepGraphAttentionPolicy(nn.Module):
    """DGA-IES 深层多头图注意力路由策略网络（共享候选池与掩码采样口径）。"""

    def __init__(
        self, hidden_dim: int = 64, num_heads: int = 4, num_layers: int = 2
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.edge_init = _mlp(HETERO_EDGE_DIM + 2 * HETERO_TERMINAL_DIM, hidden_dim, hidden_dim)
        self.edge_init_norm = nn.LayerNorm(hidden_dim)
        self.gat_layers = nn.ModuleList(
            [_MultiHeadLinkGATLayer(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.flow_proj = _mlp(HETERO_FLOW_DIM, hidden_dim, hidden_dim)
        self.path_proj = _mlp(HETERO_PATH_DIM + hidden_dim, hidden_dim, hidden_dim)
        self.score_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.keep_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.cancel_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def encode_edges(self, graph: HeteroGraphInput, device: torch.device) -> torch.Tensor:
        x_edge = graph.edge_features.to(device)
        x_term = graph.terminal_features.to(device)
        n_edge = x_edge.shape[0]
        if n_edge == 0:
            return x_edge.new_zeros((0, self.hidden_dim))
        edge_terms = graph.edge_terminal_idx.to(device)
        edge_in = torch.cat(
            [x_edge, x_term[edge_terms[:, 0]], x_term[edge_terms[:, 1]]], dim=-1
        )
        h_e = self.edge_init_norm(self.edge_init(edge_in))
        n_term = x_term.shape[0]
        for layer in self.gat_layers:
            h_e = layer(h_e, edge_terms, n_term)
        return h_e

    def masked_distribution(
        self, graph: HeteroGraphInput, flow_index: int, mask: torch.Tensor
    ) -> Categorical:
        device = next(self.parameters()).device
        h_e = self.encode_edges(graph, device)
        edge_ctx = h_e.mean(dim=0) if h_e.shape[0] > 0 else h_e.new_zeros((self.hidden_dim,))
        h_f = self.flow_proj(graph.flow_features.to(device)[flow_index])
        base = torch.cat([h_f, edge_ctx], dim=-1)
        logit_parts = [self.keep_head(base)]
        if graph.has_cancel[flow_index]:
            logit_parts.append(self.cancel_head(base))

        owner = graph.path_owner_flow.to(device)
        p_mask = owner == flow_index
        if bool(p_mask.any()):
            x_path = graph.path_features.to(device)
            pe_path = graph.pe_path_idx.to(device)
            pe_edge = graph.pe_edge_idx.to(device)
            pooled_e = _scatter_mean(h_e[pe_edge], pe_path, x_path.shape[0])
            p_emb = self.path_proj(torch.cat([x_path[p_mask], pooled_e[p_mask]], dim=-1))
            hf_rep = h_f.unsqueeze(0).expand(p_emb.shape[0], -1)
            scores = self.score_head(torch.cat([hf_rep, p_emb], dim=-1)).squeeze(-1)
            logit_parts.append(scores)
        logits = torch.cat(logit_parts, dim=0)
        return Categorical(logits=logits.masked_fill(~mask.to(device), -torch.inf))


def _evaluate_dga_candidate_worker(args: tuple) -> dict:
    """在单线程 CPU 环境上评估 DGA-IES 候选参数向量的连续时间折扣总回报。"""
    (
        theta_vec,
        raw_config,
        env_seed,
        order_seed,
        rollout_steps,
        start_time_offset_s,
        cfg_dict,
        shared_table_spec,
    ) = args
    _configure_worker_threads()
    cfg = DGAIESTrainConfig(**cfg_dict)
    random.seed(env_seed)
    torch.manual_seed(env_seed)
    env = build_env_from_raw(
        env_seed,
        raw_config,
        start_time_offset_s=start_time_offset_s,
        shared_table_spec=shared_table_spec,
    )
    try:
        policy = DeepGraphAttentionPolicy(
            hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, num_layers=cfg.num_layers
        ).to("cpu")
        vector_to_parameters(theta_vec.to("cpu"), policy.parameters())
        policy.eval()

        order_rng = random.Random(order_seed)
        compact = len(env.geometry.edges) > 500
        total_discounted_return = 0.0
        elapsed_t = 0.0
        masked_cand = total_cand = 0

        with torch.no_grad():
            for _ in range(rollout_steps):
                snap = env.observe()
                snap = btrdr_candidate_snapshot(
                    snap,
                    processing_s=env.config.relay_processing_s,
                    max_paths=env.config.max_paths,
                    use_lookahead=cfg.use_lookahead,
                    max_hops=env.config.max_hops,
                )
                flow_ids = sorted(snap.flows)
                if cfg.order_mode == "random":
                    order = tuple(order_rng.sample(flow_ids, len(flow_ids)))
                else:
                    order = tuple(
                        sorted(
                            flow_ids,
                            key=lambda fid: (snap.flows[fid].arrival_time, fid),
                            reverse=(cfg.order_mode == "reverse"),
                        )
                    )
                actions = {}
                work_snap = snap
                ep_ratios = (
                    compute_endpoint_avail_ratios(work_snap)
                    if (compact or len(work_snap.links) > 500)
                    else None
                )
                for fid in order:
                    graph = build_hetero_graph(
                        work_snap,
                        allow_cancel=True,
                        use_lookahead=cfg.use_lookahead,
                        compact_edges=compact or len(work_snap.links) > 500,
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
                    total_cand += sum(1 for o in options if o.kind == ActionKind.ROUTE)
                    masked_cand += sum(
                        1 for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE and not ok
                    )
                    dist = policy.masked_distribution(graph, f_idx, mask)
                    choice = dist.probs.argmax() if cfg.deterministic_rollout else dist.sample()
                    act_idx = int(choice)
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
                result = env.step(actions, order=order, discount_rate=cfg.discount_rate)
                total_discounted_return += math.exp(-cfg.discount_rate * elapsed_t) * float(
                    result.discounted_reward
                )
                elapsed_t += float(result.duration_s)

        return {
            "fitness": float(total_discounted_return),
            "invalid": int(env.totals["invalid"]),
            "masked_candidate_ratio": (masked_cand / total_cand) if total_cand > 0 else 0.0,
        }
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def _centered_ranks(values: list[float]) -> torch.Tensor:
    """对适应度分数执行 [-0.5, +0.5] 并列平均居中秩归一化，抑制离群值并消除同分伪梯度。"""
    n = len(values)
    out = torch.zeros((n,), dtype=torch.float32)
    if n <= 1:
        return out
    order = sorted(range(n), key=lambda i: values[i])
    pos = 0
    while pos < n:
        end = pos + 1
        val = values[order[pos]]
        while end < n and values[order[end]] == val:
            end += 1
        avg_rank = 0.5 * (pos + end - 1)
        centered = (avg_rank / (n - 1)) - 0.5
        for k in range(pos, end):
            out[order[k]] = centered
        pos = end
    return out


def train_dga_ies(
    raw_config: dict,
    config: DGAIESTrainConfig,
    output_dir: Path | str,
    *,
    num_workers: int = 1,
    phase_stride_s: float = 0.0,
    show_progress: bool = False,
) -> dict:
    """运行 DGA-IES 对偶增量演化训练并保存统一检查点。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(p.exists() for p in artifacts):
        raise FileExistsError(f"实验输出已存在：{output_dir}")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    probe_env = build_env_from_raw(config.seed, raw_config)
    env_cfg_dict = asdict(probe_env.config)
    sc_cfg_dict = getattr(probe_env, "scenario_config", None)
    if hasattr(probe_env.geometry, "close"):
        probe_env.geometry.close()

    policy = DeepGraphAttentionPolicy(
        hidden_dim=config.hidden_dim, num_heads=config.num_heads, num_layers=config.num_layers
    ).to("cpu")
    theta = parameters_to_vector(policy.parameters()).detach().clone()
    param_dim = int(theta.numel())

    # 对展开参数向量 θ 应用 Adam 动量上升以加快演化步长收敛
    theta_param = nn.Parameter(theta.clone())
    optimizer = torch.optim.Adam([theta_param], lr=config.learning_rate)

    es_rng = torch.Generator(device="cpu")
    es_rng.manual_seed(config.seed + 997)
    cfg_dict = asdict(config)
    half_pop = config.population_size // 2
    sigma = float(config.sigma_init)
    best_fitness = -math.inf
    best_theta = theta_param.detach().clone()
    history: list[dict] = []
    t_start = perf_counter()

    ctx = multiprocessing.get_context("spawn")
    from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

    shared_table = SharedWalkerGeometryTable(
        raw_config,
        max_start_offset_s=max(0, config.updates - 1) * max(0.0, phase_stride_s),
        enabled=(num_workers > 1),
    )
    executor = (
        ProcessPoolExecutor(max_workers=min(num_workers, config.population_size), mp_context=ctx)
        if num_workers > 1
        else None
    )
    try:
        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train(dga_ies,w={num_workers})",
            unit="gen",
            enabled=show_progress,
        ) as pbar:
            for gen in range(config.updates):
                t0 = perf_counter()
                eps = torch.randn((half_pop, param_dim), generator=es_rng, dtype=torch.float32)
                # 必须深拷贝本代起点中心，防止随后的 optimizer.step() 原地改写 theta_param 时污染 elite_state
                base_vec = theta_param.detach().clone()
                # 每代使用共随机数（CRN）配对种子评估正反全部扰动个体，显著压缩 ES 梯度方差
                gen_env_seed = config.seed + gen * 101
                gen_order_seed = config.order_seed + gen * 101
                phase_off = (gen * phase_stride_s) if phase_stride_s > 0.0 else 0.0

                tasks = []
                for k in range(half_pop):
                    tasks.append(
                        (
                            base_vec + sigma * eps[k],
                            raw_config,
                            gen_env_seed,
                            gen_order_seed,
                            config.rollout_steps,
                            phase_off,
                            cfg_dict,
                            shared_table.spec,
                        )
                    )
                    tasks.append(
                        (
                            base_vec - sigma * eps[k],
                            raw_config,
                            gen_env_seed,
                            gen_order_seed,
                            config.rollout_steps,
                            phase_off,
                            cfg_dict,
                            shared_table.spec,
                        )
                    )

                results = (
                    list(executor.map(_evaluate_dga_candidate_worker, tasks))
                    if executor is not None
                    else [_evaluate_dga_candidate_worker(t) for t in tasks]
                )
                fitness_list = [r["fitness"] for r in results]
                ranks = _centered_ranks(fitness_list)
                # 仅使用成对居中秩差构造增量演化上升方向
                grad_est = torch.zeros_like(base_vec)
                for k in range(half_pop):
                    diff_rank = float(ranks[2 * k] - ranks[2 * k + 1])
                    grad_est.add_(eps[k], alpha=diff_rank)
                grad_est.div_(config.population_size * max(sigma, 1e-6))

                optimizer.zero_grad()
                theta_param.grad = -grad_est
                optimizer.step()

                gen_best_idx = max(range(len(fitness_list)), key=lambda i: fitness_list[i])
                if fitness_list[gen_best_idx] > best_fitness:
                    best_fitness = fitness_list[gen_best_idx]
                    k_best, sign_idx = divmod(gen_best_idx, 2)
                    delta_vec = eps[k_best] * (sigma if sign_idx == 0 else -sigma)
                    best_theta = (base_vec + delta_vec).clone()

                sigma = max(config.sigma_min, sigma * config.sigma_decay)
                row = {
                    "update": gen + 1,
                    "sigma": sigma,
                    "mean_fitness": sum(fitness_list) / len(fitness_list),
                    "max_fitness": max(fitness_list),
                    "min_fitness": min(fitness_list),
                    "best_so_far_fitness": best_fitness,
                    "masked_candidate_ratio": sum(r["masked_candidate_ratio"] for r in results)
                    / len(results),
                    "total_invalid": sum(r["invalid"] for r in results),
                    "generation_wall_s": perf_counter() - t0,
                    "steps": (gen + 1) * config.rollout_steps * config.population_size,
                }
                history.append(row)
                log_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
                pbar.set_postfix(
                    fit=f"{row['mean_fitness']:.1f}",
                    best=f"{row['max_fitness']:.1f}",
                    sig=f"{sigma:.3f}",
                    refresh=False,
                )
                pbar.update(1)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        shared_table.close()

    # 保存演化最终中心参数与历史最佳精英参数中的较优者（默认导出最新中心参数供稳定泛化）
    vector_to_parameters(theta_param.detach(), policy.parameters())
    summary = {
        "algorithm": "dga_ies",
        "config": cfg_dict,
        "num_workers": int(num_workers),
        "resolved_device": "cpu",
        "total_wall_seconds": perf_counter() - t_start,
        "total_steps": config.rollout_steps * config.updates * config.population_size,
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
            "model_state": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            "elite_state": {
                k: v.detach().cpu()
                for k, v in (
                    lambda p: (vector_to_parameters(best_theta, p.parameters()), p.state_dict())[1]
                )(
                    DeepGraphAttentionPolicy(
                        hidden_dim=config.hidden_dim,
                        num_heads=config.num_heads,
                        num_layers=config.num_layers,
                    )
                ).items()
            },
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


class LoadedDGAIESPolicy:
    """提供与主方法一致的 step(env, snapshot, until=...) 评估接口。"""

    def __init__(
        self,
        policy: DeepGraphAttentionPolicy,
        *,
        allow_rejection: bool = False,
        deterministic: bool = True,
        order_mode: str = "random",
        order_seed: int = 17,
        use_lookahead: bool = True,
    ) -> None:
        self.policy = policy.eval()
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
                dist = self.policy.masked_distribution(graph, f_idx, mask)
                choice = dist.probs.argmax() if self.deterministic else dist.sample()
                act_idx = int(choice)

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


def load_dga_ies_policy(
    checkpoint: Path | str,
    *,
    deterministic: bool = True,
    order_seed: int | None = None,
    device: str = "cpu",
) -> LoadedDGAIESPolicy:
    """加载 DGA-IES 检查点。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = DGAIESTrainConfig(**saved["config"])
    target_dev = _resolve_device(device)
    policy = DeepGraphAttentionPolicy(
        hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, num_layers=cfg.num_layers
    ).to(target_dev)
    policy.load_state_dict(saved["model_state"])
    return LoadedDGAIESPolicy(
        policy,
        allow_rejection=bool(saved.get("allow_rejection", False)),
        deterministic=deterministic,
        order_mode=cfg.order_mode,
        order_seed=cfg.order_seed if order_seed is None else order_seed,
        use_lookahead=cfg.use_lookahead,
    )
