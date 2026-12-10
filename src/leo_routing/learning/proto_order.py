"""论文 v12 Phase 3 执行协议对照模块（Proto-Order）：Parallel-Arb 与 Cent-Joint。

对齐论文第 VI-D 节表 II 中 Proto-Order 对照设计（与主方法 Hetero-MAPPO 统一
BTRDR Top-8 候选池、双通路异构编码器、连续时间 GAE、独立 Adam 优化器与物理轨迹）：
1. Parallel-Arb（同快照并行提案与贪心仲裁）：全部活跃流基于同一轮首异构图 H_{n,0}
   同时独立提案（不做轮内顺位更新），统一提交 env.step(actions, order=None) 由环境按
   v9 贪心优先级仲裁，冲突驳回计入 invalid；
2. Cent-Joint（集中式联合选路与顺位学习）：在共享双通路编码器基础上增加集中式流优先级头，
   每轮自回归联合采样“下一决策流 f_k 与其路径动作 a_k”，再提交 env.step(..., order=chosen_order)
   严格确保零物理违例，用于对比分布式随机顺位协议的架构收益与整轮解码开销。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
import math
import multiprocessing
from pathlib import Path
import random
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_node_sequence
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from .batching import _merge_disjoint_graphs, _prepare_critic_chunks, _to_device_graph, _batched_critic_values
from .graph import HeteroGraphInput, build_hetero_graph, compute_endpoint_avail_ratios
from .hetero_model import HeteroFlowActorCritic, _eval_critic_values, build_actor_critic
from .parallel import (
    _configure_worker_threads,
    _raise_nofile_limit,
    build_env_from_raw,
    calibrate_critic_steady_state_bias,
    update_mappo_from_rollouts,
)
from .rollout import Rollout, continuous_time_gae
from .trainer import FlowSample, TrainConfig, _resolve_device, split_actor_critic_params


# ==============================================================================
# 1. Parallel-Arb：同快照并行提案 + 贪心仲裁
# ==============================================================================


@dataclass(frozen=True)
class ParallelArbTrainConfig:
    """同快照并行提案与贪心仲裁（Parallel-Arb）训练超参数配置。"""

    rollout_steps: int = 32
    updates: int = 20
    epochs: int = 2
    learning_rate: float = 3e-4
    critic_learning_rate: float | None = None
    hidden_dim: int = 64
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 7
    discount_rate: float = 0.01
    use_lookahead: bool = True
    normalize_advantage: bool = True
    device: str = "auto"
    critic_steady_state_init: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        for name in ("rollout_steps", "updates", "epochs", "hidden_dim"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if not math.isfinite(self.discount_rate) or self.discount_rate <= 0.0:
            raise ValueError("discount_rate 必须是正有限数")
        if not isinstance(self.critic_steady_state_init, bool):
            raise ValueError("critic_steady_state_init 必须是布尔值")


def _sample_parallel_arb_round(
    env,
    model: HeteroFlowActorCritic,
    snapshot,
    *,
    deterministic: bool = False,
    use_lookahead: bool = True,
) -> tuple[dict, list[FlowSample], dict]:
    """基于单一轮首图 H_{n,0} 为全部活跃流同步独立生成动作提案（无轮内临时更新）。"""
    flow_ids = sorted(snapshot.flows)
    if not flow_ids:
        return {}, [], {
            "k_flows": 0,
            "total_candidates": 0,
            "masked_candidates": 0,
            "only_keep": 0,
            "only_keep_or_cancel": 0,
            "distinct_node_sequences": 0,
        }
    compact = len(snapshot.links) > 500
    ep_ratios = compute_endpoint_avail_ratios(snapshot) if compact else None
    graph = build_hetero_graph(
        snapshot,
        allow_cancel=True,
        use_lookahead=use_lookahead,
        compact_edges=compact,
        endpoint_avail_ratios=ep_ratios,
    )
    keep_all, cancel_all, path_scores_all, _ = model.score_all_actions(graph)
    owner = graph.path_owner_flow

    can_preview = getattr(env, "can_preview_action", None)
    actions = {}
    samples: list[FlowSample] = []
    total_cand = masked_cand = only_keep_cnt = only_kc_cnt = seq_sum = 0
    for f_idx, fid in enumerate(graph.flow_ids):
        options = graph.actions[f_idx]
        # 每条流仅针对当前轮首静态快照做单流物理检查（并发互不感知，交由环境仲裁）
        valid_flags = (
            [can_preview(snapshot, fid, opt) for opt in options]
            if can_preview is not None
            else [env.preview_action(snapshot, fid, opt) is not None for opt in options]
        )
        mask = torch.tensor(valid_flags, dtype=torch.bool)
        logit_parts = [keep_all[f_idx : f_idx + 1]]
        if graph.has_cancel[f_idx]:
            logit_parts.append(cancel_all[f_idx : f_idx + 1])
        pm = owner == f_idx
        if bool(pm.any()):
            logit_parts.append(path_scores_all[pm])
        logits = torch.cat(logit_parts, dim=0)
        dist = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
        choice = dist.probs.argmax() if deterministic else dist.sample()
        act_idx = int(choice)

        t_c = sum(1 for o in options if o.kind == ActionKind.ROUTE)
        m_c = sum(1 for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE and not ok)
        d_s = len({path_node_sequence(snapshot.flows[fid].source, o.path) for o in options if o.kind == ActionKind.ROUTE and o.path})
        ok_flag = sum(1 for ok in valid_flags if ok) == 1 and bool(options) and options[0].kind == ActionKind.KEEP and valid_flags[0]
        okc_flag = not any(ok for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE)
        total_cand += t_c
        masked_cand += m_c
        seq_sum += d_s
        only_keep_cnt += int(ok_flag)
        only_kc_cnt += int(okc_flag)

        samples.append(
            FlowSample(
                flow_id=fid,
                graph=graph,
                flow_index=f_idx,
                mask=mask,
                action_index=act_idx,
                old_log_prob=float(dist.log_prob(choice)),
                only_keep=ok_flag,
                only_keep_or_cancel=okc_flag,
                masked_candidates=m_c,
                total_candidates=t_c,
                distinct_node_sequences=d_s,
            )
        )
        actions[fid] = options[act_idx]

    stats = {
        "k_flows": len(flow_ids),
        "total_candidates": total_cand,
        "masked_candidates": masked_cand,
        "only_keep": only_keep_cnt,
        "only_keep_or_cancel": only_kc_cnt,
        "distinct_node_sequences": seq_sum,
    }
    return actions, samples, stats


def _collect_parallel_arb_rollout(
    env, model: HeteroFlowActorCritic, length: int, cfg: ParallelArbTrainConfig
) -> Rollout:
    rollout = Rollout()
    compact = len(env.geometry.edges) > 500
    with torch.no_grad():
        for _ in range(length):
            snap = env.observe()
            t_c = perf_counter()
            snap = btrdr_candidate_snapshot(
                snap,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=cfg.use_lookahead,
                max_hops=env.config.max_hops,
            )
            rollout.candidate_gen_ms.append((perf_counter() - t_c) * 1000.0)
            ep_ratios = compute_endpoint_avail_ratios(snap) if (compact or len(snap.links) > 500) else None
            g0 = build_hetero_graph(
                snap,
                allow_cancel=True,
                use_lookahead=cfg.use_lookahead,
                compact_edges=compact or len(snap.links) > 500,
                endpoint_avail_ratios=ep_ratios,
            )
            rollout.values.append(float(model.value(g0)))
            t_d = perf_counter()
            actions, samples, _ = _sample_parallel_arb_round(
                env, model, snap, deterministic=False, use_lookahead=cfg.use_lookahead
            )
            rollout.round_decode_ms.append((perf_counter() - t_d) * 1000.0)
            res = env.step(actions, order=None, discount_rate=cfg.discount_rate)
            rollout.graphs.append(g0)
            rollout.flow_samples.append(samples)
            rollout.rewards.append(float(res.discounted_reward))
            rollout.durations.append(float(res.duration_s))

        last_snap = btrdr_candidate_snapshot(
            env.observe(),
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=cfg.use_lookahead,
            max_hops=env.config.max_hops,
        )
        ep_last = compute_endpoint_avail_ratios(last_snap) if (compact or len(last_snap.links) > 500) else None
        g_last = build_hetero_graph(
            last_snap,
            allow_cancel=True,
            use_lookahead=cfg.use_lookahead,
            compact_edges=compact or len(last_snap.links) > 500,
            endpoint_avail_ratios=ep_last,
        )
        rollout.bootstrap_value = float(model.value(g_last))
    return rollout


def _parallel_arb_worker_loop(
    conn,
    raw_config: dict,
    worker_id: int,
    cfg_dict: dict,
    phase_stride_s: float,
    shared_table_spec: dict | None = None,
) -> None:
    env = None
    try:
        _configure_worker_threads()
        cfg = ParallelArbTrainConfig(**cfg_dict)
        seed = cfg.seed + worker_id * 1009
        random.seed(seed)
        torch.manual_seed(seed)
        env = build_env_from_raw(
            seed,
            raw_config,
            start_time_offset_s=worker_id * phase_stride_s,
            shared_table_spec=shared_table_spec,
        )
        model = build_actor_critic(arch="r3_hetero", hidden_dim=cfg.hidden_dim).to("cpu")
        model.eval()
        conn.send(("ready", worker_id))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            state_cpu, rollout_steps = msg
            model.load_state_dict(state_cpu)
            rollout = _collect_parallel_arb_rollout(env, model, rollout_steps, cfg)
            conn.send(
                (
                    "ok",
                    rollout,
                    {
                        "env_time": float(env.time),
                        "arrivals": int(env.totals["arrivals"]),
                        "completions": int(env.totals["completions"]),
                        "invalid": int(env.totals["invalid"]),
                    },
                )
            )
    except BaseException as exc:  # pragma: no cover
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None and hasattr(env.geometry, "close"):
            env.geometry.close()
        conn.close()


def train_parallel_arb(
    raw_config: dict,
    config: ParallelArbTrainConfig,
    output_dir: Path | str,
    *,
    num_workers: int = 1,
    phase_stride_s: float = 0.0,
    show_progress: bool = False,
) -> dict:
    """训练同快照并行提案 + 贪心仲裁对照方法（Parallel-Arb）。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(p.exists() for p in artifacts):
        raise FileExistsError(f"实验输出已存在：{output_dir}")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if num_workers > 1:
        _raise_nofile_limit()
    device = _resolve_device(config.device)
    model = build_actor_critic(arch="r3_hetero", hidden_dim=config.hidden_dim).to(device)
    actor_params, critic_params = split_actor_critic_params(model)
    critic_lr = config.critic_learning_rate or config.learning_rate
    actor_opt = torch.optim.Adam(actor_params, lr=config.learning_rate)
    critic_opt = torch.optim.Adam(critic_params, lr=critic_lr)
    cfg_dict = asdict(config)

    # 构造伪 TrainConfig 复用同一连续时间合批 MAPPO 更新算子
    compat_cfg = TrainConfig(
        rollout_steps=config.rollout_steps,
        updates=config.updates,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        critic_learning_rate=config.critic_learning_rate,
        hidden_dim=config.hidden_dim,
        gae_lambda=config.gae_lambda,
        clip_epsilon=config.clip_epsilon,
        entropy_coefficient=config.entropy_coefficient,
        value_coefficient=config.value_coefficient,
        max_grad_norm=config.max_grad_norm,
        seed=config.seed,
        discount_rate=config.discount_rate,
        arch="r3_hetero",
        use_lookahead=config.use_lookahead,
        normalize_advantage=config.normalize_advantage,
        clip_mode="per_flow",
        device=config.device,
    )

    processes, conns = [], []
    shared_table = None
    single_env = None
    single_cpu_model = None
    if num_workers <= 1:
        single_env = build_env_from_raw(config.seed, raw_config)
        env_cfg_dict = asdict(single_env.config)
        sc_cfg_dict = getattr(single_env, "scenario_config", None)
        if device.type != "cpu":
            single_cpu_model = build_actor_critic(arch="r3_hetero", hidden_dim=config.hidden_dim).to("cpu")
            single_cpu_model.eval()
    else:
        from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

        shared_table = SharedWalkerGeometryTable(
            raw_config,
            max_start_offset_s=max(0, num_workers - 1) * max(0.0, phase_stride_s),
            enabled=True,
        )
        probe = build_env_from_raw(config.seed, raw_config, shared_table_spec=shared_table.spec)
        env_cfg_dict = asdict(probe.config)
        sc_cfg_dict = getattr(probe, "scenario_config", None)
        if hasattr(probe.geometry, "close"):
            probe.geometry.close()
        ctx = multiprocessing.get_context("spawn")
        for wid in range(num_workers):
            p_c, c_c = ctx.Pipe()
            proc = ctx.Process(
                target=_parallel_arb_worker_loop,
                args=(c_c, raw_config, wid, cfg_dict, phase_stride_s, shared_table.spec),
                daemon=True,
            )
            proc.start()
            c_c.close()
            processes.append(proc)
            conns.append(p_c)
        for wid, conn in enumerate(conns):
            msg = conn.recv()
            if not isinstance(msg, tuple) or msg[0] != "ready":
                raise RuntimeError(f"Parallel-Arb 工作进程 {wid} 启动失败：{msg}")

    history: list[dict] = []
    critic_init_stats: dict | None = None
    t_start = perf_counter()
    try:
        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train(parallel_arb,w={num_workers})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            for upd in range(config.updates):
                t0 = perf_counter()
                state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                if num_workers <= 1:
                    s_model = model if device.type == "cpu" else single_cpu_model
                    if s_model is single_cpu_model:
                        s_model.load_state_dict(state_cpu)
                    rollouts = [_collect_parallel_arb_rollout(single_env, s_model, config.rollout_steps, config)]
                    w_stats = [{"env_time": float(single_env.time), "invalid": int(single_env.totals["invalid"])}]
                else:
                    for conn in conns:
                        conn.send((state_cpu, config.rollout_steps))
                    rollouts, w_stats = [], []
                    for wid, conn in enumerate(conns):
                        rep = conn.recv()
                        if not isinstance(rep, tuple) or rep[0] != "ok":
                            raise RuntimeError(f"Parallel-Arb 工作进程 {wid} 失败：{rep}")
                        rollouts.append(rep[1])
                        w_stats.append(rep[2])
                t_collect = perf_counter() - t0
                if upd == 0 and config.critic_steady_state_init:
                    critic_init_stats = calibrate_critic_steady_state_bias(
                        model, rollouts, config.discount_rate
                    )
                t1 = perf_counter()
                metrics = update_mappo_from_rollouts(
                    model,
                    actor_opt,
                    critic_opt,
                    actor_params,
                    critic_params,
                    rollouts,
                    compat_cfg,
                )
                metrics.update(
                    update=upd + 1,
                    environment_time=w_stats[0]["env_time"],
                    steps=(upd + 1) * config.rollout_steps * max(1, num_workers),
                    rollout_collect_s=t_collect,
                    ppo_update_s=perf_counter() - t1,
                    total_invalid=sum(ws["invalid"] for ws in w_stats),
                )
                history.append(metrics)
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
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
        "algorithm": "parallel_arb_mappo",
        "config": cfg_dict,
        "num_workers": int(num_workers),
        "resolved_device": str(device),
        "total_wall_seconds": perf_counter() - t_start,
        "total_steps": config.rollout_steps * config.updates * max(1, num_workers),
        "last_update": history[-1],
        "environment_config": env_cfg_dict,
        "scenario_config": sc_cfg_dict,
    }
    if critic_init_stats is not None:
        summary["critic_init"] = critic_init_stats
    (output_dir / "config.json").write_text(
        json.dumps({"scenario": sc_cfg_dict, "environment": env_cfg_dict, "training": cfg_dict}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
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


class LoadedParallelArbPolicy:
    """Parallel-Arb 统一评估适配器（decide 返回 order=None 触发环境贪心仲裁）。"""

    def __init__(self, model: HeteroFlowActorCritic, *, allow_rejection: bool = False, deterministic: bool = True, use_lookahead: bool = True) -> None:
        self.model = model.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.use_lookahead = use_lookahead
        self.last_round_stats: dict = {}

    def decide(self, env, snapshot):
        snapshot = btrdr_candidate_snapshot(
            snapshot,
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=self.use_lookahead,
            max_hops=env.config.max_hops,
        )
        with torch.no_grad():
            actions, _, stats = _sample_parallel_arb_round(
                env, self.model, snapshot, deterministic=self.deterministic, use_lookahead=self.use_lookahead
            )
        self.last_round_stats = stats
        return None, actions

    def step(self, env, snapshot, *, until: float | None = None):
        _, actions = self.decide(env, snapshot)
        if until is not None:
            return env.step(actions, order=None, until=until)
        return env.step(actions, order=None)


def load_parallel_arb_policy(
    checkpoint: Path | str, *, deterministic: bool = True, order_seed: int | None = None, device: str = "cpu"
) -> LoadedParallelArbPolicy:
    del order_seed
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ParallelArbTrainConfig(**saved["config"])
    model = build_actor_critic(arch="r3_hetero", hidden_dim=cfg.hidden_dim).to(_resolve_device(device))
    model.load_state_dict(saved["model_state"])
    return LoadedParallelArbPolicy(
        model,
        allow_rejection=bool(saved.get("allow_rejection", False)),
        deterministic=deterministic,
        use_lookahead=cfg.use_lookahead,
    )


# ==============================================================================
# 2. Cent-Joint：集中式联合选路与动态顺位决策
# ==============================================================================


class CentJointActorCritic(nn.Module):
    """在 R3 双通路异构图 Actor–Critic 基础上增加集中式流优先级头的联合决策网络。

    所有策略参数统一以 actor_ 为前缀，价值参数以 critic_ 为前缀，
    从而直接兼容 split_actor_critic_params 的独立优化与梯度裁剪体系。
    """

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        base = HeteroFlowActorCritic(hidden_dim=hidden_dim, arch="r3_hetero")
        self.arch = "r3_hetero"
        self.hidden_dim = hidden_dim
        self.actor_encoder = base.actor_encoder
        self.critic_encoder = base.critic_encoder
        self.actor_flow_norm = base.actor_flow_norm
        self.actor_path_norm = base.actor_path_norm
        self.actor_u_norm = base.actor_u_norm
        self.actor_w_flow = base.actor_w_flow
        self.actor_w_path = base.actor_w_path
        self.actor_score = base.actor_score
        self.actor_keep_head = base.actor_keep_head
        self.actor_cancel_head = base.actor_cancel_head
        self.critic_head = base.critic_head
        self.enable_critic_comp_readout = base.enable_critic_comp_readout
        self.critic_flow_self_head = base.critic_flow_self_head
        self.critic_path_norm = base.critic_path_norm
        self.critic_dem_norm = base.critic_dem_norm
        self.critic_flow_comp_head = base.critic_flow_comp_head
        # 新增集中式流优先权头：joint_logit(f, a) = prio(h_f) + action_logit(f, a)
        self.actor_cent_priority = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def values_for_batched_graph(
        self,
        bg: HeteroGraphInput,
        fgid: torch.Tensor,
        egid: torch.Tensor,
        n_sub: int,
    ) -> torch.Tensor:
        """对合批超图中的所有子图一次性计算集中式 Critic 状态价值（复用 P0-3 竞争感知读出）。"""
        return _eval_critic_values(self, bg, fgid, egid, n_sub)

    def value(self, graph: HeteroGraphInput) -> torch.Tensor:
        device = self.critic_head[0].weight.device
        fgid = torch.zeros((int(graph.flow_features.shape[0]),), dtype=torch.long, device=device)
        egid = torch.zeros((int(graph.edge_features.shape[0]),), dtype=torch.long, device=device)
        return self.values_for_batched_graph(graph, fgid, egid, 1).squeeze(0)

    def score_paths(self, h_flow_for_paths: torch.Tensor, h_path: torch.Tensor):
        if h_path.shape[0] == 0:
            return h_path.new_zeros((0,)), h_path.new_zeros((0, self.hidden_dim))
        u = self.actor_u_norm(
            self.actor_w_flow(self.actor_flow_norm(h_flow_for_paths))
            + self.actor_w_path(self.actor_path_norm(h_path))
        )
        return self.actor_score(torch.tanh(u)).squeeze(-1), u

    def joint_distribution(
        self,
        graph: HeteroGraphInput,
        rem_flow_indices: tuple[int, ...],
        flat_mask: torch.Tensor,
    ) -> Categorical:
        """在未赋值流的全部候选 (f, a) 联合空间上构造带物理掩码的条件概率分布。"""
        h_flow, h_path, _ = self.actor_encoder.encode(graph)
        device = h_flow.device
        h_flow_norm = self.actor_flow_norm(h_flow)
        prios = self.actor_cent_priority(h_flow_norm).squeeze(-1)
        keep_all = self.actor_keep_head(h_flow_norm).squeeze(-1)
        cancel_all = self.actor_cancel_head(h_flow_norm).squeeze(-1)
        owner = graph.path_owner_flow.to(device)
        path_scores_all = (
            self.score_paths(h_flow[owner], h_path)[0]
            if h_path.shape[0] > 0
            else h_flow.new_zeros((0,))
        )

        parts: list[torch.Tensor] = []
        for f_idx in rem_flow_indices:
            p_f = prios[f_idx]
            f_parts = [keep_all[f_idx : f_idx + 1]]
            if graph.has_cancel[f_idx]:
                f_parts.append(cancel_all[f_idx : f_idx + 1])
            pm = owner == f_idx
            if bool(pm.any()):
                f_parts.append(path_scores_all[pm])
            parts.append(torch.cat(f_parts, dim=0) + p_f)
        joint_logits = torch.cat(parts, dim=0)
        return Categorical(logits=joint_logits.masked_fill(~flat_mask.to(device), -torch.inf))


@dataclass
class CentJointSample:
    """Cent-Joint 轮内自回归联合步的最小回放单元。"""

    graph: HeteroGraphInput
    rem_flow_indices: tuple[int, ...]
    flat_mask: torch.Tensor
    flat_action_index: int
    old_log_prob: float


@dataclass(frozen=True)
class CentJointTrainConfig:
    """集中式联合选路与顺位学习（Cent-Joint）训练超参数配置。"""

    rollout_steps: int = 24
    updates: int = 20
    epochs: int = 2
    learning_rate: float = 3e-4
    critic_learning_rate: float | None = None
    hidden_dim: int = 64
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 7
    discount_rate: float = 0.01
    use_lookahead: bool = True
    normalize_advantage: bool = True
    device: str = "auto"
    critic_steady_state_init: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        for name in ("rollout_steps", "updates", "epochs", "hidden_dim"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if not isinstance(self.critic_steady_state_init, bool):
            raise ValueError("critic_steady_state_init 必须是布尔值")


def _sample_cent_joint_round(
    env,
    model: CentJointActorCritic,
    snapshot,
    *,
    deterministic: bool = False,
    use_lookahead: bool = True,
) -> tuple[tuple[int, ...], dict, list[CentJointSample], dict]:
    """自回归联合选择 (flow_k, action_k) 直到为当轮全流分配动作。"""
    rem_fids = list(sorted(snapshot.flows))
    if not rem_fids:
        return (), {}, [], {
            "k_flows": 0,
            "total_candidates": 0,
            "masked_candidates": 0,
            "only_keep": 0,
            "only_keep_or_cancel": 0,
            "distinct_node_sequences": 0,
        }
    compact = len(snapshot.links) > 500
    ep_ratios = compute_endpoint_avail_ratios(snapshot) if compact else None
    work_snap = snapshot
    chosen_order: list[int] = []
    actions = {}
    samples: list[CentJointSample] = []
    total_cand = masked_cand = only_keep_cnt = only_kc_cnt = seq_sum = 0

    while rem_fids:
        graph = build_hetero_graph(
            work_snap,
            allow_cancel=True,
            use_lookahead=use_lookahead,
            compact_edges=compact or len(work_snap.links) > 500,
            endpoint_avail_ratios=ep_ratios,
        )
        rem_indices = tuple(graph.flow_ids.index(fid) for fid in rem_fids)
        can_preview = getattr(env, "can_preview_action", None)
        flat_meta: list[tuple[int, int, object, object | None]] = []
        flat_flags: list[bool] = []
        for fid, f_idx in zip(rem_fids, rem_indices):
            options = graph.actions[f_idx]
            for opt_idx, opt in enumerate(options):
                if can_preview is not None:
                    flag = can_preview(work_snap, fid, opt)
                    flat_meta.append((fid, opt_idx, opt, None))
                    flat_flags.append(flag)
                else:
                    pv = env.preview_action(work_snap, fid, opt)
                    flat_meta.append((fid, opt_idx, opt, pv))
                    flat_flags.append(pv is not None)

        flat_mask = torch.tensor(flat_flags, dtype=torch.bool)
        dist = model.joint_distribution(graph, rem_indices, flat_mask)
        choice = dist.probs.argmax() if deterministic else dist.sample()
        flat_idx = int(choice)
        sel_fid, _, sel_opt, sel_pv = flat_meta[flat_idx]
        if sel_pv is None:
            sel_pv = env.preview_action(work_snap, sel_fid, sel_opt)

        # 仅对当前被选中流统计本轮候选与掩码指标，保证与分布式方法严格可比
        sel_f_idx = graph.flow_ids.index(sel_fid)
        sel_options = graph.actions[sel_f_idx]
        sel_valid = [flag for (fid_m, _, _, _), flag in zip(flat_meta, flat_flags) if fid_m == sel_fid]
        total_cand += sum(1 for o in sel_options if o.kind == ActionKind.ROUTE)
        masked_cand += sum(1 for o, ok in zip(sel_options, sel_valid) if o.kind == ActionKind.ROUTE and not ok)
        seq_sum += len({path_node_sequence(work_snap.flows[sel_fid].source, o.path) for o in sel_options if o.kind == ActionKind.ROUTE and o.path})
        if not any(ok for o, ok in zip(sel_options, sel_valid) if o.kind == ActionKind.ROUTE):
            only_kc_cnt += 1
            if len(sel_options) >= 1 and sel_options[0].kind == ActionKind.KEEP and sel_valid[0] and sum(sel_valid) == 1:
                only_keep_cnt += 1

        samples.append(
            CentJointSample(
                graph=graph,
                rem_flow_indices=rem_indices,
                flat_mask=flat_mask,
                flat_action_index=flat_idx,
                old_log_prob=float(dist.log_prob(choice)),
            )
        )
        chosen_order.append(sel_fid)
        actions[sel_fid] = sel_opt
        rem_fids.remove(sel_fid)
        work_snap = replace(
            sel_pv,
            candidates={k: v for k, v in sel_pv.candidates.items() if k != sel_fid},
        )

    stats = {
        "k_flows": len(chosen_order),
        "total_candidates": total_cand,
        "masked_candidates": masked_cand,
        "only_keep": only_keep_cnt,
        "only_keep_or_cancel": only_kc_cnt,
        "distinct_node_sequences": seq_sum,
    }
    return tuple(chosen_order), actions, samples, stats


def _collect_cent_joint_rollout(
    env, model: CentJointActorCritic, length: int, cfg: CentJointTrainConfig
) -> Rollout:
    rollout = Rollout()
    compact = len(env.geometry.edges) > 500
    with torch.no_grad():
        for _ in range(length):
            snap = env.observe()
            t_c = perf_counter()
            snap = btrdr_candidate_snapshot(
                snap,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=cfg.use_lookahead,
                max_hops=env.config.max_hops,
            )
            rollout.candidate_gen_ms.append((perf_counter() - t_c) * 1000.0)
            ep_ratios = compute_endpoint_avail_ratios(snap) if (compact or len(snap.links) > 500) else None
            g0 = build_hetero_graph(
                snap,
                allow_cancel=True,
                use_lookahead=cfg.use_lookahead,
                compact_edges=compact or len(snap.links) > 500,
                endpoint_avail_ratios=ep_ratios,
            )
            rollout.values.append(float(model.value(g0)))
            t_d = perf_counter()
            order, actions, samples, _ = _sample_cent_joint_round(
                env, model, snap, deterministic=False, use_lookahead=cfg.use_lookahead
            )
            rollout.round_decode_ms.append((perf_counter() - t_d) * 1000.0)
            res = env.step(actions, order=order, discount_rate=cfg.discount_rate)
            rollout.graphs.append(g0)
            rollout.flow_samples.append(samples)
            rollout.rewards.append(float(res.discounted_reward))
            rollout.durations.append(float(res.duration_s))

        last_snap = btrdr_candidate_snapshot(
            env.observe(),
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=cfg.use_lookahead,
            max_hops=env.config.max_hops,
        )
        ep_last = compute_endpoint_avail_ratios(last_snap) if (compact or len(last_snap.links) > 500) else None
        g_last = build_hetero_graph(
            last_snap,
            allow_cancel=True,
            use_lookahead=cfg.use_lookahead,
            compact_edges=compact or len(last_snap.links) > 500,
            endpoint_avail_ratios=ep_last,
        )
        rollout.bootstrap_value = float(model.value(g_last))
    return rollout


def _cent_joint_worker_loop(
    conn,
    raw_config: dict,
    worker_id: int,
    cfg_dict: dict,
    phase_stride_s: float,
    shared_table_spec: dict | None = None,
) -> None:
    env = None
    try:
        _configure_worker_threads()
        if hasattr(torch.multiprocessing, "set_sharing_strategy"):
            torch.multiprocessing.set_sharing_strategy("file_system")
        cfg = CentJointTrainConfig(**cfg_dict)
        seed = cfg.seed + worker_id * 1009
        random.seed(seed)
        torch.manual_seed(seed)
        env = build_env_from_raw(
            seed,
            raw_config,
            start_time_offset_s=worker_id * phase_stride_s,
            shared_table_spec=shared_table_spec,
        )
        model = CentJointActorCritic(hidden_dim=cfg.hidden_dim).to("cpu")
        model.eval()
        conn.send(("ready", worker_id))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            state_cpu, rollout_steps = msg
            model.load_state_dict(state_cpu)
            rollout = _collect_cent_joint_rollout(env, model, rollout_steps, cfg)
            conn.send(
                (
                    "ok",
                    rollout,
                    {
                        "env_time": float(env.time),
                        "arrivals": int(env.totals["arrivals"]),
                        "completions": int(env.totals["completions"]),
                        "invalid": int(env.totals["invalid"]),
                    },
                )
            )
    except BaseException as exc:  # pragma: no cover
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None and hasattr(env.geometry, "close"):
            env.geometry.close()
        conn.close()


def _update_cent_joint_from_rollouts(
    model: CentJointActorCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    actor_params: list[torch.nn.Parameter],
    critic_params: list[torch.nn.Parameter],
    rollouts: list[Rollout],
    config: CentJointTrainConfig,
) -> dict:
    """在 GPU/CPU 上对 Cent-Joint 联合分布轨迹执行分块合批连续时间 PPO 更新。"""
    device = next(model.parameters()).device
    env_advantages, env_targets = [], []
    env_graphs, env_samples = [], []
    all_rewards, all_old_values = [], []

    for r in rollouts:
        rewards = torch.tensor(r.rewards, dtype=torch.float32, device=device)
        old_vals = torch.tensor(r.values, dtype=torch.float32, device=device)
        durs = torch.tensor(r.durations, dtype=torch.float32, device=device)
        raw_adv, targets = continuous_time_gae(
            rewards, old_vals, durs, r.bootstrap_value, config.discount_rate, config.gae_lambda
        )
        env_advantages.append(raw_adv.detach())
        env_targets.append(targets.detach())
        env_graphs.extend(r.graphs)
        env_samples.extend(r.flow_samples)
        all_rewards.extend(r.rewards)
        all_old_values.extend(r.values)

    raw_advantages = torch.cat(env_advantages, dim=0)
    targets = torch.cat(env_targets, dim=0)
    old_values_all = torch.tensor(all_old_values, dtype=torch.float32, device=device)
    rewards_all = torch.tensor(all_rewards, dtype=torch.float32, device=device)

    if config.normalize_advantage:
        norm_chunks = []
        for ch in env_advantages:
            if ch.numel() > 1 and float(ch.std(unbiased=False)) > 1e-8:
                norm_chunks.append((ch - ch.mean()) / (ch.std(unbiased=False) + 1e-8))
            else:
                norm_chunks.append(ch)
        actor_advantages = torch.cat(norm_chunks, dim=0)
    else:
        actor_advantages = raw_advantages

    target_var = float(targets.var(unbiased=False)) if targets.numel() > 1 else 0.0
    explained_var = (
        1.0 - float((targets - old_values_all).var(unbiased=False)) / target_var
        if target_var > 1e-12
        else 0.0
    )

    flat_samples: list[CentJointSample] = []
    event_ranges: list[tuple[int, int]] = []
    for ev_s in env_samples:
        st = len(flat_samples)
        flat_samples.extend(ev_s)
        event_ranges.append((st, len(flat_samples)))

    from leo_routing.learning.batching import (
        _forward_critic_chunk,
        _prepare_critic_chunks_cpu,
        _split_graph_indices,
    )

    critic_chunks_cpu = _prepare_critic_chunks_cpu(
        env_graphs, chunk_size=32, max_demands_per_chunk=4096
    )
    critic_slices: list[tuple[int, int]] = []
    c_off = 0
    for _, _, _, n_sub in critic_chunks_cpu:
        critic_slices.append((c_off, c_off + n_sub))
        c_off += n_sub

    # 预先将每个扁平样本映射回所属事件的优势值，便于后续逐块梯度累积反向传播
    sample_advs: list[torch.Tensor] = [actor_advantages[0].new_zeros(())] * len(flat_samples)
    for (st, ed), adv in zip(event_ranges, actor_advantages):
        for idx in range(st, ed):
            sample_advs[idx] = adv

    # 在 CPU 侧按样本数与需求边上限切分并预合并超图，避免多千个激活图同时驻留显存引发 OOM
    cj_spans = _split_graph_indices(
        [s.graph for s in flat_samples], chunk_size=12, max_demands_per_chunk=8192
    )
    cj_chunks_cpu = []
    for st, ed in cj_spans:
        sub = flat_samples[st:ed]
        bg, _, _, f_starts, p_slices = _merge_disjoint_graphs([s.graph for s in sub])
        cj_chunks_cpu.append(
            (
                bg,
                sub,
                f_starts,
                p_slices,
                [s.flat_mask for s in sub],
                [torch.tensor(s.flat_action_index) for s in sub],
                sample_advs[st:ed],
            )
        )

    n_events = max(len(rewards_all), 1)
    model.train()
    last_diag: dict = {}
    for _ in range(config.epochs):
        actor_opt.zero_grad()
        critic_opt.zero_grad()

        # 1) Critic 逐块前向 + 立即反向累积梯度并释放该块计算图
        v_sq_sum = 0.0
        for (bg_c, fgid_c, egid_c, _), (cs, ce) in zip(critic_chunks_cpu, critic_slices):
            chunk_dev = (
                (_to_device_graph(bg_c, device), fgid_c.to(device), egid_c.to(device), ce - cs)
                if device.type != "cpu"
                else (bg_c, fgid_c, egid_c, ce - cs)
            )
            v_chunk = _forward_critic_chunk(model, chunk_dev)
            v_sq = (v_chunk - targets[cs:ce]).square().sum()
            chunk_v_loss = config.value_coefficient * v_sq / n_events
            if not torch.isfinite(chunk_v_loss):
                actor_opt.zero_grad()
                critic_opt.zero_grad()
                raise FloatingPointError("Cent-Joint Critic 损失出现非有限值")
            chunk_v_loss.backward()
            v_sq_sum += float(v_sq.detach())

        # 2) Actor 逐块按需迁入设备前向计算 + 立即反向累积梯度，确保显存峰值仅与单块规模成正比
        actor_sum_val = 0.0
        entropy_sum_val = 0.0
        clipped_steps = 0
        for bg_cpu, sub, f_starts, p_slices, masks_cpu, acts_cpu, advs_sub in cj_chunks_cpu:
            bg = _to_device_graph(bg_cpu, device) if device.type != "cpu" else bg_cpu
            h_flow, h_path, _ = model.actor_encoder.encode(bg)
            owner = bg.path_owner_flow
            h_fn = model.actor_flow_norm(h_flow)
            prios_all = model.actor_cent_priority(h_fn).squeeze(-1)
            keep_all = model.actor_keep_head(h_fn).squeeze(-1)
            cancel_all = model.actor_cancel_head(h_fn).squeeze(-1)
            path_scores_all = (
                model.score_paths(h_flow[owner], h_path)[0]
                if h_path.shape[0] > 0
                else h_flow.new_zeros((0,))
            )
            chunk_actor_sum = h_flow.new_zeros(())
            chunk_entropy_sum = h_flow.new_zeros(())
            for i, s in enumerate(sub):
                pa, pb = p_slices[i]
                sub_owner = owner[pa:pb] if pb > pa else None
                parts = []
                for f_loc in s.rem_flow_indices:
                    gf = f_starts[i] + f_loc
                    fp = [keep_all[gf : gf + 1]]
                    if bg.has_cancel[gf]:
                        fp.append(cancel_all[gf : gf + 1])
                    if sub_owner is not None:
                        pm = sub_owner == gf
                        if bool(pm.any()):
                            fp.append(path_scores_all[pa:pb][pm])
                    parts.append(torch.cat(fp, dim=0) + prios_all[gf])
                logits = torch.cat(parts, dim=0)
                mask_d = masks_cpu[i].to(device) if device.type != "cpu" else masks_cpu[i]
                act_d = acts_cpu[i].to(device) if device.type != "cpu" else acts_cpu[i]
                dist = Categorical(logits=logits.masked_fill(~mask_d, -torch.inf))
                new_lp = dist.log_prob(act_d)
                ent = dist.entropy()
                ratio = (new_lp - s.old_log_prob).exp()
                clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon)
                adv = advs_sub[i]
                chunk_actor_sum = chunk_actor_sum + torch.minimum(ratio * adv, clipped * adv)
                chunk_entropy_sum = chunk_entropy_sum + ent
                clipped_steps += int(abs(float(ratio.detach()) - 1.0) > config.clip_epsilon)

            chunk_actor_loss = (-chunk_actor_sum - config.entropy_coefficient * chunk_entropy_sum) / n_events
            if not torch.isfinite(chunk_actor_loss):
                actor_opt.zero_grad()
                critic_opt.zero_grad()
                raise FloatingPointError("Cent-Joint Actor 损失出现非有限值")
            chunk_actor_loss.backward()
            actor_sum_val += float(chunk_actor_sum.detach())
            entropy_sum_val += float(chunk_entropy_sum.detach())

        actor_loss_val = -actor_sum_val / n_events
        entropy_val = entropy_sum_val / n_events
        value_loss_val = v_sq_sum / n_events
        loss_val = actor_loss_val + config.value_coefficient * value_loss_val - config.entropy_coefficient * entropy_val
        if not math.isfinite(loss_val):
            raise FloatingPointError("Cent-Joint 损失出现非有限值")
        actor_norm = torch.nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm, error_if_nonfinite=True)
        critic_norm = torch.nn.utils.clip_grad_norm_(critic_params, config.max_grad_norm, error_if_nonfinite=True)
        actor_opt.step()
        critic_opt.step()

        last_diag = {
            "loss": loss_val,
            "actor_loss": actor_loss_val,
            "value_loss": value_loss_val,
            "entropy": entropy_val,
            "actor_gradient_norm": float(actor_norm),
            "critic_gradient_norm": float(critic_norm),
            "mean_reward": float(rewards_all.mean()),
            "explained_variance": explained_var,
            "clip_fraction": clipped_steps / max(len(flat_samples), 1),
        }
    return last_diag


def train_cent_joint(
    raw_config: dict,
    config: CentJointTrainConfig,
    output_dir: Path | str,
    *,
    num_workers: int = 1,
    phase_stride_s: float = 0.0,
    show_progress: bool = False,
) -> dict:
    """训练集中式联合选路与顺位对照（Cent-Joint）。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(p.exists() for p in artifacts):
        raise FileExistsError(f"实验输出已存在：{output_dir}")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if num_workers > 1:
        _raise_nofile_limit()
        if hasattr(torch.multiprocessing, "set_sharing_strategy"):
            torch.multiprocessing.set_sharing_strategy("file_system")
    device = _resolve_device(config.device)
    model = CentJointActorCritic(hidden_dim=config.hidden_dim).to(device)
    actor_params, critic_params = split_actor_critic_params(model)
    critic_lr = config.critic_learning_rate or config.learning_rate
    actor_opt = torch.optim.Adam(actor_params, lr=config.learning_rate)
    critic_opt = torch.optim.Adam(critic_params, lr=critic_lr)
    cfg_dict = asdict(config)

    processes, conns = [], []
    shared_table = None
    single_env = None
    single_cpu_model = None
    if num_workers <= 1:
        single_env = build_env_from_raw(config.seed, raw_config)
        env_cfg_dict = asdict(single_env.config)
        sc_cfg_dict = getattr(single_env, "scenario_config", None)
        if device.type != "cpu":
            single_cpu_model = CentJointActorCritic(hidden_dim=config.hidden_dim).to("cpu")
            single_cpu_model.eval()
    else:
        from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

        shared_table = SharedWalkerGeometryTable(
            raw_config,
            max_start_offset_s=max(0, num_workers - 1) * max(0.0, phase_stride_s),
            enabled=True,
        )
        probe = build_env_from_raw(config.seed, raw_config, shared_table_spec=shared_table.spec)
        env_cfg_dict = asdict(probe.config)
        sc_cfg_dict = getattr(probe, "scenario_config", None)
        if hasattr(probe.geometry, "close"):
            probe.geometry.close()
        ctx = multiprocessing.get_context("spawn")
        for wid in range(num_workers):
            p_c, c_c = ctx.Pipe()
            proc = ctx.Process(
                target=_cent_joint_worker_loop,
                args=(c_c, raw_config, wid, cfg_dict, phase_stride_s, shared_table.spec),
                daemon=True,
            )
            proc.start()
            c_c.close()
            processes.append(proc)
            conns.append(p_c)
        for wid, conn in enumerate(conns):
            msg = conn.recv()
            if not isinstance(msg, tuple) or msg[0] != "ready":
                raise RuntimeError(f"Cent-Joint 工作进程 {wid} 启动失败：{msg}")

    history: list[dict] = []
    critic_init_stats: dict | None = None
    t_start = perf_counter()
    try:
        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train(cent_joint,w={num_workers})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            for upd in range(config.updates):
                t0 = perf_counter()
                state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                if num_workers <= 1:
                    s_model = model if device.type == "cpu" else single_cpu_model
                    if s_model is single_cpu_model:
                        s_model.load_state_dict(state_cpu)
                    rollouts = [_collect_cent_joint_rollout(single_env, s_model, config.rollout_steps, config)]
                    w_stats = [{"env_time": float(single_env.time), "invalid": int(single_env.totals["invalid"])}]
                else:
                    for conn in conns:
                        conn.send((state_cpu, config.rollout_steps))
                    rollouts, w_stats = [], []
                    for wid, conn in enumerate(conns):
                        rep = conn.recv()
                        if not isinstance(rep, tuple) or rep[0] != "ok":
                            raise RuntimeError(f"Cent-Joint 工作进程 {wid} 失败：{rep}")
                        rollouts.append(rep[1])
                        w_stats.append(rep[2])
                t_collect = perf_counter() - t0
                if upd == 0 and config.critic_steady_state_init:
                    critic_init_stats = calibrate_critic_steady_state_bias(
                        model, rollouts, config.discount_rate
                    )
                t1 = perf_counter()
                metrics = _update_cent_joint_from_rollouts(
                    model, actor_opt, critic_opt, actor_params, critic_params, rollouts, config
                )
                metrics.update(
                    update=upd + 1,
                    environment_time=w_stats[0]["env_time"],
                    steps=(upd + 1) * config.rollout_steps * max(1, num_workers),
                    rollout_collect_s=t_collect,
                    ppo_update_s=perf_counter() - t1,
                    total_invalid=sum(ws["invalid"] for ws in w_stats),
                )
                history.append(metrics)
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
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
        "algorithm": "cent_joint_mappo",
        "config": cfg_dict,
        "num_workers": int(num_workers),
        "resolved_device": str(device),
        "total_wall_seconds": perf_counter() - t_start,
        "total_steps": config.rollout_steps * config.updates * max(1, num_workers),
        "last_update": history[-1],
        "environment_config": env_cfg_dict,
        "scenario_config": sc_cfg_dict,
    }
    if critic_init_stats is not None:
        summary["critic_init"] = critic_init_stats
    (output_dir / "config.json").write_text(
        json.dumps({"scenario": sc_cfg_dict, "environment": env_cfg_dict, "training": cfg_dict}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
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


class LoadedCentJointPolicy:
    """Cent-Joint 统一评估适配器（返回联合学习得到的顺位 order 与 actions）。"""

    def __init__(self, model: CentJointActorCritic, *, allow_rejection: bool = False, deterministic: bool = True, use_lookahead: bool = True) -> None:
        self.model = model.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.use_lookahead = use_lookahead
        self.last_round_stats: dict = {}

    def decide(self, env, snapshot):
        snapshot = btrdr_candidate_snapshot(
            snapshot,
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=self.use_lookahead,
            max_hops=env.config.max_hops,
        )
        with torch.no_grad():
            order, actions, _, stats = _sample_cent_joint_round(
                env, self.model, snapshot, deterministic=self.deterministic, use_lookahead=self.use_lookahead
            )
        self.last_round_stats = stats
        return order, actions

    def step(self, env, snapshot, *, until: float | None = None):
        order, actions = self.decide(env, snapshot)
        if until is not None:
            return env.step(actions, order=order, until=until)
        return env.step(actions, order=order)


def load_cent_joint_policy(
    checkpoint: Path | str, *, deterministic: bool = True, order_seed: int | None = None, device: str = "cpu"
) -> LoadedCentJointPolicy:
    del order_seed
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = CentJointTrainConfig(**saved["config"])
    model = CentJointActorCritic(hidden_dim=cfg.hidden_dim).to(_resolve_device(device))
    model.load_state_dict(saved["model_state"])
    return LoadedCentJointPolicy(
        model,
        allow_rejection=bool(saved.get("allow_rejection", False)),
        deterministic=deterministic,
        use_lookahead=cfg.use_lookahead,
    )
