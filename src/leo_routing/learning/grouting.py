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
from contextlib import nullcontext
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
from leo_routing.core.models import Action, ActionKind, LinkStatus, Snapshot
from leo_routing.core.progress import make_progress
from .batching import _merge_disjoint_graphs, _to_device_graph
from .graph import (
    HETERO_EDGE_DIM,
    HETERO_FLOW_DIM,
    HETERO_PATH_DIM,
    HETERO_TERMINAL_DIM,
    HeteroGraphInput,
    RoundGraphCache,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from .hetero_model import _mlp, _scatter_mean
from .parallel import (
    ParallelRolloutPool,
    _raise_nofile_limit,
    _restore_unshaped_weights,
    _warmup_env_with_btrdr,
    apply_training_shaping_weights,
    build_env_from_raw,
)
from .trainer import _resolve_device

# 光链路适配版 GRouting 仅面向自身流提取异构带宽特征（严格不包含任何同伴竞争特征）
GROUTING_PATH_BW_DIM: int = 6
GROUTING_FLOW_BW_DIM: int = 4


def _own_flow_regime(
    has_srv: bool,
    has_tar: bool,
    is_expiring: bool,
    has_bw_upgrade: bool,
) -> int:
    """严格基于自身流状态的 5 类动作偏置分区（零同伴信息）。

    - `0`: 稳态在服（无在建、未临期、无带宽升级机会）→ 偏置 `-3.5`，抑制无关换路
    - `1`: 临期在服（剩余寿命 <= 10s 且传不完）→ 偏置 `+3.0`，积极发起主动预切换
    - `2`: 待接入 / 中断恢复（无在服、无在建）→ 偏置 `+2.0`，积极接入
    - `3`: 在建目标（`target_path` 正在 PAT 建链中）→ 偏置 `-2.5`，避免半途频繁取消
    - `4`: 可提速降速在服（存在严格更快的合法升级路径）→ 偏置 `+0.5`，温和探索升级
    """
    if has_tar:
        return 3
    if not has_srv:
        return 2
    if is_expiring:
        return 1
    if has_bw_upgrade:
        return 4
    return 0


def _own_effective_rate(env, flow, path) -> float:
    """读取流在指定路径上的瓶颈受限有效速率；均质环境或缺少接口时回落到 flow.rate。"""
    fn = getattr(env, "path_effective_rate", None)
    if fn is not None:
        return float(fn(flow, path))
    return float(flow.rate)


def _own_bottleneck_bw(env, flow, path) -> float:
    """读取路径最小物理链路带宽；均质环境或缺少接口时回落到 flow.rate。"""
    fn = getattr(env, "path_bottleneck_bandwidth", None)
    if fn is not None:
        bn = fn(path)
        if bn is not None:
            return float(bn)
    return float(flow.rate)


def compute_grouting_own_bw_features(
    env,
    snapshot: Snapshot,
    fid: int,
    options: tuple[Action, ...] | list[Action],
    valid_flags: tuple[bool, ...] | list[bool],
    *,
    use_lookahead: bool = True,
    expiring_trigger_s: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """为 GRouting 提取严格“仅自身流”异构带宽感知特征（绝不访问他流状态或候选）。

    返回 `(path_bw_feats, flow_bw_ctx)`：
    - `flow_bw_ctx` 形状 `(4,)`：
      - `[0]` 是否存在在服路径 `has_srv`（0/1）
      - `[1]` 当前在服有效速率满足比 `min(1, eff_srv / req_rate)`（无在服时为 0）
      - `[2]` 当前在服剩余传输时长对数 `log1p(rem_tx_srv)`（无在服时为 0）
      - `[3]` 自身临期标志 `is_expiring`（0/1，仅读取自身在服路径剩余寿命与自身剩余传输时长）
    - `path_bw_feats` 形状 `(num_routes, 6)`，按 `options` 中 `ROUTE` 动作出现顺序一一对齐：
      - `[0]` 候选路径有效速率满足比 `min(1, eff_rate_p / req_rate)`
      - `[1]` 相对自身最快合法候选的传输耗时惩罚 `log1p(max(0, tx_time_p - min_own_tx_time))`（非法候选置 0）
      - `[2]` 过配带宽比例 `max(0, (bn_bw_p - flow.rate) / max(max_own_bn_bw, req_rate))`
      - `[3]` 主动带宽升级收益 `min(1, (eff_rate_p - eff_srv) / req_rate)`（仅在服无目标且合法路径严格更快 >1% 时激活）
      - `[4]` 当前在服有效速率满足比 `min(1, eff_srv / req_rate)`（无在服时为 0）
      - `[5]` 候选路径剩余传输时长对数 `log1p(tx_time_p)`
    """
    flow = snapshot.flows[fid]
    req_rate = max(float(flow.rate), 1e-6)
    has_srv = flow.service_path is not None
    eff_srv = _own_effective_rate(env, flow, flow.service_path) if has_srv else float(flow.rate)
    srv_sat = min(1.0, eff_srv / req_rate) if has_srv else 0.0
    rem_tx_srv = (flow.remaining_data / max(eff_srv, 1e-6)) if has_srv else 0.0
    is_expiring = 0.0
    if has_srv and flow.target_path is None and use_lookahead:
        min_life = min(
            (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
            default=0.0,
        )
        if min_life <= float(expiring_trigger_s) and rem_tx_srv > min_life:
            is_expiring = 1.0
    flow_bw_ctx = torch.tensor(
        [
            1.0 if has_srv else 0.0,
            srv_sat,
            math.log1p(max(0.0, rem_tx_srv)) if has_srv else 0.0,
            is_expiring,
        ],
        dtype=torch.float32,
    )

    route_entries: list[tuple[tuple, bool]] = [
        (opt.path, bool(ok))
        for opt, ok in zip(options, valid_flags)
        if opt.kind == ActionKind.ROUTE and opt.path
    ]
    if not route_entries:
        return torch.zeros((0, GROUTING_PATH_BW_DIM), dtype=torch.float32), flow_bw_ctx

    eff_rates: list[float] = []
    bn_bws: list[float] = []
    tx_times: list[float] = []
    min_own_tx_time = math.inf
    max_own_bn_bw = float(flow.rate)
    for path, is_ok in route_entries:
        eff_r = _own_effective_rate(env, flow, path)
        bn_bw = _own_bottleneck_bw(env, flow, path)
        tx_t = flow.remaining_data / max(eff_r, 1e-6)
        eff_rates.append(eff_r)
        bn_bws.append(bn_bw)
        tx_times.append(tx_t)
        if is_ok:
            if tx_t < min_own_tx_time:
                min_own_tx_time = tx_t
            if bn_bw > max_own_bn_bw:
                max_own_bn_bw = bn_bw

    bn_denom = max(max_own_bn_bw, req_rate)
    rows: list[list[float]] = []
    for (path, is_ok), eff_r, bn_bw, tx_t in zip(route_entries, eff_rates, bn_bws, tx_times):
        sat = min(1.0, eff_r / req_rate)
        tx_delta = math.log1p(max(0.0, tx_t - min_own_tx_time)) if (is_ok and math.isfinite(min_own_tx_time)) else 0.0
        over_prov = max(0.0, (bn_bw - float(flow.rate)) / bn_denom)
        unchanged = path == flow.target_path or (path == flow.service_path and flow.target_path is None)
        if has_srv and flow.target_path is None and is_ok and not unchanged and eff_r > 1.01 * eff_srv:
            up_gain = min(1.0, (eff_r - eff_srv) / req_rate)
        else:
            up_gain = 0.0
        rows.append([sat, tx_delta, over_prov, up_gain, srv_sat, math.log1p(max(0.0, tx_t))])

    return torch.tensor(rows, dtype=torch.float32), flow_bw_ctx


def _amp_bf16_ctx(device: torch.device, enabled: bool):
    """在支持 BF16 的 CUDA 设备上启用混合精度前向，数值归约与损失保持 FP32。"""
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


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
    # 以下为 Group 2 公平对齐增强项（默认保持关闭以完全兼容历史检查点与单元测试）
    rollout_physical_seconds: float | None = None
    rollout_event_cap: int = 512
    warmup_seconds: float = 0.0
    reset_env_every_updates: int = 0
    train_switch_weight: float | None = None
    train_pat_start_weight: float | None = None
    train_pat_start_weight_final: float | None = None
    train_pat_start_anneal_start_ratio: float = 0.5
    train_switch_exempt_proactive_s: float | None = None
    train_pat_exempt_proactive: bool = False
    enable_path_bw_features: bool = False
    use_local_graph: bool = False
    skip_forced_transitions: bool = False
    max_transitions_per_worker: int | None = None
    q_steady_state_init: bool = False
    lr_schedule: str = "fixed"
    lr_min_ratio: float = 0.1
    use_amp_bf16: bool = False
    checkpoint_updates: tuple[int, ...] = ()
    # 自身流 5 态可学习动作偏置与状态感知探索（严格零同伴信息，避免随机初始化扁平动作头引发切换风暴）
    enable_action_type_bias: bool = False
    route_type_bias_init: tuple[float, ...] = (-3.5, 3.0, 2.0, -2.5, 0.5)
    cancel_bias_init: float = -2.5
    stable_epsilon_scale: float = 1.0
    # 独立 RL 奖励口径与 Dueling 价值-优势解耦（消除全局团队回报终止悬崖与大基线回归干扰）
    reward_mode: str = "team"
    enable_dueling: bool = False
    # 连续时间多步 N-step 回报窗口与逐流 CANCEL/PAT 塑形对齐（严格零同伴信息）
    n_step_physical_s: float = 0.0
    per_flow_cancel_penalty: float | None = None
    per_flow_pat_shaping: bool = False

    def __post_init__(self) -> None:
        if self.reward_mode not in ("team", "per_flow"):
            raise ValueError("reward_mode 须为 team 或 per_flow")
        if not math.isfinite(self.n_step_physical_s) or self.n_step_physical_s < 0.0:
            raise ValueError("n_step_physical_s 必须是非负有限数")
        if self.per_flow_cancel_penalty is not None and (
            not math.isfinite(self.per_flow_cancel_penalty) or self.per_flow_cancel_penalty < 0.0
        ):
            raise ValueError("per_flow_cancel_penalty 必须是非负有限数或 None")
        if not isinstance(self.checkpoint_updates, tuple):
            object.__setattr__(
                self, "checkpoint_updates", tuple(int(x) for x in self.checkpoint_updates)
            )
        if not isinstance(self.route_type_bias_init, tuple):
            object.__setattr__(
                self, "route_type_bias_init", tuple(float(x) for x in self.route_type_bias_init)
            )
        if len(self.route_type_bias_init) != 5:
            raise ValueError("route_type_bias_init 必须包含 5 个自身流状态偏置")
        if not (0.0 <= self.stable_epsilon_scale <= 1.0):
            raise ValueError("stable_epsilon_scale 必须在 [0, 1] 内")
        if self.order_mode not in ("random", "arrival", "reverse"):
            raise ValueError("order_mode 须为 random、arrival 或 reverse")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        if self.lr_schedule not in ("fixed", "cosine"):
            raise ValueError("lr_schedule 须为 fixed 或 cosine")
        for name in (
            "rollout_steps",
            "updates",
            "hidden_dim",
            "num_gnn_layers",
            "batch_size",
            "replay_capacity",
            "updates_per_collect",
            "target_sync_interval",
            "rollout_event_cap",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.rollout_physical_seconds is not None and (
            not math.isfinite(self.rollout_physical_seconds) or self.rollout_physical_seconds <= 0.0
        ):
            raise ValueError("rollout_physical_seconds 必须是正有限数或 None")
        if not math.isfinite(self.warmup_seconds) or self.warmup_seconds < 0.0:
            raise ValueError("warmup_seconds 必须是非负有限数")
        if isinstance(self.reset_env_every_updates, bool) or self.reset_env_every_updates < 0:
            raise ValueError("reset_env_every_updates 必须是非负整数")
        if self.max_transitions_per_worker is not None and (
            isinstance(self.max_transitions_per_worker, bool) or self.max_transitions_per_worker <= 0
        ):
            raise ValueError("max_transitions_per_worker 必须是正整数或 None")
        if not (0.0 <= self.train_pat_start_anneal_start_ratio <= 1.0):
            raise ValueError("train_pat_start_anneal_start_ratio 必须在 [0, 1] 内")
        if not (0.0 < self.lr_min_ratio <= 1.0):
            raise ValueError("lr_min_ratio 必须在 (0, 1] 内")
        if not math.isfinite(self.discount_rate) or self.discount_rate <= 0.0:
            raise ValueError("discount_rate 必须是正有限数")


def _scheduled_pat_start_weight(cfg: GRoutingTrainConfig, upd_idx: int) -> float | None:
    """按更新轮次（0-indexed）线性退火冷建链 PAT 塑形权重，对齐 Hetero-MAPPO 口径。"""
    if cfg.train_pat_start_weight is None:
        return None
    w0 = float(cfg.train_pat_start_weight)
    if cfg.train_pat_start_weight_final is None:
        return w0
    w1 = float(cfg.train_pat_start_weight_final)
    total = max(1, int(cfg.updates) - 1)
    idx = max(0, int(upd_idx))
    if idx >= total:
        return w1
    start_idx = float(cfg.train_pat_start_anneal_start_ratio) * float(total)
    if float(idx) <= start_idx or start_idx >= float(total):
        return w0
    frac = min(1.0, max(0.0, (float(idx) - start_idx) / max(1e-12, float(total) - start_idx)))
    return w0 + frac * (w1 - w0)


def _scheduled_lr(cfg: GRoutingTrainConfig, upd_idx: int) -> float:
    """计算当前更新轮次（0-indexed）的学习率，支持 fixed 与 cosine 退火。"""
    if cfg.lr_schedule != "cosine":
        return float(cfg.learning_rate)
    total = max(1, int(cfg.updates) - 1)
    progress = min(1.0, max(0.0, float(upd_idx) / float(total)))
    min_lr = float(cfg.learning_rate) * float(cfg.lr_min_ratio)
    return min_lr + 0.5 * (float(cfg.learning_rate) - min_lr) * (1.0 + math.cos(math.pi * progress))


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

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        *,
        enable_path_bw_features: bool = False,
        enable_action_type_bias: bool = False,
        route_type_bias_init: tuple[float, ...] = (-3.5, 3.0, 2.0, -2.5, 0.5),
        cancel_bias_init: float = -2.5,
        enable_dueling: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enable_path_bw_features = bool(enable_path_bw_features)
        self.enable_action_type_bias = bool(enable_action_type_bias)
        self.enable_dueling = bool(enable_dueling)
        self.encoder = LinkStateGNNEncoder(hidden_dim=hidden_dim, num_layers=num_layers)
        self.flow_proj = _mlp(HETERO_FLOW_DIM, hidden_dim, hidden_dim)
        path_in_dim = HETERO_PATH_DIM + hidden_dim + (
            GROUTING_PATH_BW_DIM if self.enable_path_bw_features else 0
        )
        ctrl_in_dim = 2 * hidden_dim + (
            GROUTING_FLOW_BW_DIM if self.enable_path_bw_features else 0
        )
        self.path_proj = _mlp(path_in_dim, hidden_dim, hidden_dim)
        self.q_route_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.q_keep_head = nn.Sequential(
            nn.Linear(ctrl_in_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.q_cancel_head = nn.Sequential(
            nn.Linear(ctrl_in_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.v_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(ctrl_in_dim, hidden_dim),
                nn.LeakyReLU(0.1),
                nn.Linear(hidden_dim, 1),
            )
            if self.enable_dueling
            else None
        )
        self.q_route_type_bias: nn.Parameter | None = (
            nn.Parameter(torch.tensor(tuple(float(x) for x in route_type_bias_init), dtype=torch.float32))
            if self.enable_action_type_bias
            else None
        )
        if self.enable_action_type_bias:
            with torch.no_grad():
                # 仅置位动作类型初始偏置相对间距，确保稳态 Q 平移后依然保持相对优劣
                self.q_keep_head[-1].bias.zero_()
                self.q_route_head[-1].bias.zero_()
                self.q_cancel_head[-1].bias.fill_(float(cancel_bias_init))

    def _apply_dueling(
        self,
        v_val: torch.Tensor,
        a_vec: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Dueling 合成 Q(s,a)=V(s)+(A(s,a)-mean_{a'∈V} A(s,a'))，使用零同步 masked mean。"""
        if valid_mask is not None and valid_mask.numel() == a_vec.numel():
            vm = valid_mask.to(device=a_vec.device, dtype=torch.bool)
            wf = vm.to(dtype=a_vec.dtype)
            cnt = wf.sum().clamp_min(1.0)
            a_safe = torch.where(vm, a_vec, torch.zeros_like(a_vec))
            a_mean = a_safe.sum() / cnt
        else:
            a_mean = a_vec.mean()
        return v_val.reshape(()) + (a_vec - a_mean)

    def _global_edge_context(
        self, h_edge: torch.Tensor, graph: HeteroGraphInput, device: torch.device
    ) -> torch.Tensor:
        if h_edge.shape[0] == 0:
            return h_edge.new_zeros((self.hidden_dim,))
        return h_edge.mean(dim=0)

    def _align_route_q_vec(
        self,
        q_keep: torch.Tensor,
        q_cancel: torch.Tensor | None,
        q_routes: torch.Tensor | None,
        route_slots: torch.Tensor | None,
        n_actions: int,
    ) -> torch.Tensor:
        """按 path_action_slot 严格对齐 [KEEP, (可选 CANCEL), ROUTE...] 输出向量。"""
        base_len = 2 if q_cancel is not None else 1
        qk = q_keep.reshape(1)
        qc = None if q_cancel is None else q_cancel.reshape(1)
        if q_routes is None or q_routes.numel() == 0:
            return qk if qc is None else torch.cat([qk, qc], dim=0)
        if route_slots is not None and n_actions >= base_len + q_routes.numel():
            out = qk.new_full((n_actions,), -1e9)
            out[0] = qk[0]
            if qc is not None:
                out[1] = qc[0]
            out[route_slots] = q_routes
            return out
        parts = [qk] if qc is None else [qk, qc]
        parts.append(q_routes)
        return torch.cat(parts, dim=0)

    def q_values_single(
        self,
        graph: HeteroGraphInput,
        flow_index: int,
        *,
        path_bw_feats: torch.Tensor | None = None,
        flow_bw_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """为单张图内指定流计算 [KEEP, (可选 CANCEL), ROUTE...] 动作的 Q 值向量。"""
        device = next(self.parameters()).device
        h_edge = self.encoder.encode_edges(graph, device)
        edge_ctx = self._global_edge_context(h_edge, graph, device)

        x_flow = graph.flow_features.to(device)
        xf_row = x_flow[flow_index]
        h_f = self.flow_proj(xf_row)
        f_bw_local: torch.Tensor | None = None
        if self.enable_path_bw_features:
            if flow_bw_ctx is None:
                f_bw_local = h_f.new_zeros((GROUTING_FLOW_BW_DIM,))
            else:
                f_bw_local = flow_bw_ctx.to(device=device, dtype=h_f.dtype)
            base_ctx = torch.cat([h_f, edge_ctx, f_bw_local], dim=-1)
        else:
            base_ctx = torch.cat([h_f, edge_ctx], dim=-1)
        q_keep = self.q_keep_head(base_ctx)
        has_cancel = bool(graph.has_cancel[flow_index])
        q_cancel = self.q_cancel_head(base_ctx) if has_cancel else None

        owner = graph.path_owner_flow.to(device)
        p_mask = owner == flow_index
        n_actions = len(graph.actions[flow_index])
        if bool(p_mask.any()):
            x_path = graph.path_features.to(device)
            pe_path = graph.pe_path_idx.to(device)
            pe_edge = graph.pe_edge_idx.to(device)
            pooled_e = _scatter_mean(h_edge[pe_edge], pe_path, x_path.shape[0])
            p_slots = graph.path_action_slot.to(device)[p_mask]
            if self.enable_path_bw_features:
                route_start = 2 if has_cancel else 1
                if path_bw_feats is not None and path_bw_feats.shape[0] > 0:
                    bw_src = path_bw_feats.to(device=device, dtype=x_path.dtype)
                    rel_idx = (p_slots - route_start).clamp(0, bw_src.shape[0] - 1)
                    p_bw = bw_src[rel_idx]
                else:
                    p_bw = x_path.new_zeros((int(p_mask.sum()), GROUTING_PATH_BW_DIM))
                p_in = torch.cat([x_path[p_mask], p_bw, pooled_e[p_mask]], dim=-1)
            else:
                p_in = torch.cat([x_path[p_mask], pooled_e[p_mask]], dim=-1)
            p_emb = self.path_proj(p_in)
            hf_rep = h_f.unsqueeze(0).expand(p_emb.shape[0], -1)
            q_routes = self.q_route_head(torch.cat([hf_rep, p_emb], dim=-1)).squeeze(-1)
            if self.enable_action_type_bias and self.q_route_type_bias is not None:
                has_srv = bool(xf_row[5].item() > 0.5)
                has_tar = bool(xf_row[7].item() > 0.5)
                is_exp = bool(f_bw_local is not None and f_bw_local[3].item() > 0.5)
                has_up = bool(
                    path_bw_feats is not None
                    and path_bw_feats.shape[0] > 0
                    and (path_bw_feats[:, 3] > 1e-4).any().item()
                )
                regime = _own_flow_regime(has_srv, has_tar, is_exp, has_up)
                q_routes = q_routes + self.q_route_type_bias[regime].to(dtype=q_routes.dtype)
            q_vec = self._align_route_q_vec(q_keep, q_cancel, q_routes, p_slots, n_actions)
        else:
            q_vec = self._align_route_q_vec(q_keep, q_cancel, None, None, n_actions)
        if self.enable_dueling and self.v_head is not None:
            v_val = self.v_head(base_ctx).squeeze(-1)
            return self._apply_dueling(v_val, q_vec, valid_mask)
        return q_vec

    def q_values_batch(
        self,
        bg: HeteroGraphInput,
        edge_gid: torch.Tensor,
        f_starts: list[int],
        p_slices: list[tuple[int, int]],
        flow_indices: list[int],
        masks_dev: list[torch.Tensor],
        *,
        path_bw_list: list[torch.Tensor | None] | None = None,
        flow_bw_batch: torch.Tensor | None = None,
        path_action_slots_list: list[torch.Tensor | None] | None = None,
        p_owner_cpu: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """在合并后的分块超图上向量化前向计算全批样本的 Q 值向量，消除循环内 CUDA 同步与小内核开销。"""
        device = next(self.parameters()).device
        n_sub = len(flow_indices)
        h_edge = self.encoder.encode_edges(bg, device)
        edge_ctx_all = _scatter_mean(h_edge, edge_gid, n_sub)
        h_flow_all = self.flow_proj(bg.flow_features)

        gf_list = [f_starts[i] + flow_indices[i] for i in range(n_sub)]
        gf_tensor = torch.tensor(gf_list, device=device, dtype=torch.long)

        if self.enable_path_bw_features:
            if flow_bw_batch is None:
                f_bw_all = h_flow_all.new_zeros((n_sub, GROUTING_FLOW_BW_DIM))
            else:
                f_bw_all = flow_bw_batch.to(device=device, dtype=h_flow_all.dtype)
            base_all = torch.cat([h_flow_all[gf_tensor], edge_ctx_all, f_bw_all], dim=-1)
        else:
            f_bw_all = None
            base_all = torch.cat([h_flow_all[gf_tensor], edge_ctx_all], dim=-1)

        # 单次合批计算全部样本的 KEEP / CANCEL（及 Dueling 状态价值 V）
        q_keep_all = self.q_keep_head(base_all).squeeze(-1)
        q_cancel_all = self.q_cancel_head(base_all).squeeze(-1)
        v_all = (
            self.v_head(base_all).squeeze(-1)
            if (self.enable_dueling and self.v_head is not None)
            else None
        )

        # 在 CPU 上一次性解析每条样本目标流的路径索引与动作槽位，彻底消除循环内 CUDA host-sync
        owner_ref = p_owner_cpu if p_owner_cpu is not None else bg.path_owner_flow.detach().cpu()
        sample_p_info: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        has_upgrade_cpu: list[bool] = []
        scat_p_idx_parts: list[torch.Tensor] = []
        scat_bw_parts: list[torch.Tensor] = []
        for i in range(n_sub):
            gf = gf_list[i]
            pa, pb = p_slices[i]
            bw_i = path_bw_list[i] if (path_bw_list is not None and i < len(path_bw_list)) else None
            has_upgrade_cpu.append(
                bool(bw_i is not None and bw_i.shape[0] > 0 and bool((bw_i[:, 3] > 1e-4).any()))
            )
            if pb <= pa:
                sample_p_info.append((None, None))
                continue
            pm_cpu = owner_ref[pa:pb] == gf
            if not bool(pm_cpu.any()):
                sample_p_info.append((None, None))
                continue
            local_pos = torch.nonzero(pm_cpu, as_tuple=False).squeeze(-1)
            global_p_idx = local_pos + pa
            slots_src = (
                path_action_slots_list[i]
                if (path_action_slots_list is not None and path_action_slots_list[i] is not None)
                else None
            )
            if slots_src is not None and slots_src.numel() == (pb - pa):
                slots_sel = slots_src[local_pos]
            else:
                slots_sel = None
            sample_p_info.append((global_p_idx, slots_sel))
            if self.enable_path_bw_features and bw_i is not None and bw_i.shape[0] > 0 and slots_sel is not None:
                route_start = 2 if bg.has_cancel[gf] else 1
                rel_idx = (slots_sel - route_start).clamp(0, bw_i.shape[0] - 1)
                scat_p_idx_parts.append(global_p_idx)
                scat_bw_parts.append(bw_i[rel_idx].to(dtype=torch.float32))

        if bg.path_features.shape[0] > 0:
            pooled_e = _scatter_mean(h_edge[bg.pe_edge_idx], bg.pe_path_idx, bg.path_features.shape[0])
            if self.enable_path_bw_features:
                all_p_bw = bg.path_features.new_zeros((bg.path_features.shape[0], GROUTING_PATH_BW_DIM))
                if scat_p_idx_parts:
                    scat_idx_dev = torch.cat(scat_p_idx_parts, dim=0).to(device=device, dtype=torch.long)
                    scat_bw_dev = torch.cat(scat_bw_parts, dim=0).to(device=device, dtype=all_p_bw.dtype)
                    all_p_bw[scat_idx_dev] = scat_bw_dev
                p_in = torch.cat([bg.path_features, all_p_bw, pooled_e], dim=-1)
            else:
                p_in = torch.cat([bg.path_features, pooled_e], dim=-1)
            p_emb_all = self.path_proj(p_in)
            q_route_all = self.q_route_head(
                torch.cat([h_flow_all[bg.path_owner_flow], p_emb_all], dim=-1)
            ).squeeze(-1)
        else:
            q_route_all = h_flow_all.new_zeros((0,))

        # 向量化计算全批样本的 5 态自身流动作偏置
        if self.enable_action_type_bias and self.q_route_type_bias is not None:
            xf_sel = bg.flow_features[gf_tensor]
            has_srv_t = xf_sel[:, 5] > 0.5
            has_tar_t = xf_sel[:, 7] > 0.5
            is_exp_t = (
                (f_bw_all[:, 3] > 0.5)
                if f_bw_all is not None
                else torch.zeros((n_sub,), dtype=torch.bool, device=device)
            )
            has_up_t = torch.tensor(has_upgrade_cpu, dtype=torch.bool, device=device)
            reg_t = torch.zeros((n_sub,), dtype=torch.long, device=device)
            reg_t = torch.where(has_up_t & has_srv_t, torch.full_like(reg_t, 4), reg_t)
            reg_t = torch.where(is_exp_t & has_srv_t, torch.full_like(reg_t, 1), reg_t)
            reg_t = torch.where(~has_srv_t, torch.full_like(reg_t, 2), reg_t)
            reg_t = torch.where(has_tar_t, torch.full_like(reg_t, 3), reg_t)
            route_bias_all = self.q_route_type_bias[reg_t].to(dtype=q_keep_all.dtype)
        else:
            route_bias_all = None

        q_lists: list[torch.Tensor] = []
        max_qs: list[torch.Tensor] = []
        for i in range(n_sub):
            gf = gf_list[i]
            q_keep = q_keep_all[i]
            q_cancel = q_cancel_all[i] if bg.has_cancel[gf] else None
            global_p_idx, slots_sel = sample_p_info[i]
            n_actions = int(masks_dev[i].shape[0])
            if global_p_idx is not None:
                p_idx_dev = global_p_idx.to(device=device, dtype=torch.long)
                q_r = q_route_all[p_idx_dev]
                if route_bias_all is not None:
                    q_r = q_r + route_bias_all[i]
                slots_dev = None if slots_sel is None else slots_sel.to(device=device, dtype=torch.long)
                q_vec = self._align_route_q_vec(q_keep, q_cancel, q_r, slots_dev, n_actions)
            else:
                q_vec = self._align_route_q_vec(q_keep, q_cancel, None, None, n_actions)
            if v_all is not None:
                q_vec = self._apply_dueling(v_all[i], q_vec, masks_dev[i])
            q_lists.append(q_vec)
            max_qs.append(q_vec.masked_fill(~masks_dev[i], -1e9).max())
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
    path_bw_feats: torch.Tensor | None = None
    flow_bw_ctx: torch.Tensor | None = None
    next_path_bw_feats: torch.Tensor | None = None
    next_flow_bw_ctx: torch.Tensor | None = None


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


def _build_round_graph_state(
    snapshot: Snapshot,
    *,
    use_lookahead: bool,
    use_compact: bool,
    ep_ratios: dict[int, float] | None,
    readiness_cache: dict,
    use_local_graph: bool,
) -> tuple[RoundGraphCache | None, dict[int, int] | None, HeteroGraphInput | None]:
    """按需初始化本轮增量图缓存，供逐流局部子图加速提取。"""
    if not use_local_graph or not snapshot.flows:
        return None, None, None
    round_cache = RoundGraphCache(snapshot)
    base_graph = build_hetero_graph(
        snapshot,
        allow_cancel=True,
        use_lookahead=use_lookahead,
        compact_edges=use_compact,
        endpoint_avail_ratios=ep_ratios,
        readiness_cache=readiness_cache,
        round_cache=round_cache,
    )
    if round_cache.base is None or round_cache.topology_overflow:
        return round_cache, None, base_graph
    base_f_idx_map = {fid_v: idx_v for idx_v, fid_v in enumerate(base_graph.flow_ids)}
    return round_cache, base_f_idx_map, base_graph


def _valid_flags_for_options(env, work_snap: Snapshot, fid: int, options) -> tuple[list[bool], list | None]:
    """批量或逐动作校验物理可行掩码。"""
    can_preview_batch = getattr(env, "can_preview_actions", None)
    if can_preview_batch is not None:
        return list(can_preview_batch(work_snap, fid, options)), None
    can_preview = getattr(env, "can_preview_action", None)
    if can_preview is not None:
        return [bool(can_preview(work_snap, fid, opt)) for opt in options], None
    previews = [env.preview_action(work_snap, fid, opt) for opt in options]
    return [pv is not None for pv in previews], previews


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
    rollout_physical_seconds: float | None = None,
    rollout_event_cap: int = 512,
    enable_path_bw_features: bool = False,
    use_local_graph: bool = False,
    skip_forced_transitions: bool = False,
    max_transitions_per_worker: int | None = None,
    stable_epsilon_scale: float = 1.0,
    reward_mode: str = "team",
    n_step_physical_s: float = 0.0,
    per_flow_cancel_penalty: float | None = None,
    per_flow_pat_shaping: bool = False,
) -> tuple[list[DQNTransition], dict]:
    """在 CPU 环境上按物理掩码执行 ε-greedy 逐流采样并构造连续折扣转移。

    为确保后手流的 Double-DQN bootstrap 状态与掩码严格包含下一轮全部前序流的实际占用，
    上轮转移先暂存于 pending，待该流在下轮实际顺序解码时再闭合写入 transitions；
    对已在中间退出网络的流闭合为终态，rollout 末步则基于当前物理快照做无副作用的
    顺序贪心预览闭合。

    当 skip_forced_transitions=True 时，仅在当前步存在多个合法动作时写入 pending，
    但下一轮若该流已在 pending 中，即使下一轮是强迫单动作状态仍会用其闭合上一轮转移，
    以保证 Bellman 目标状态严格一致。
    """
    transitions: list[DQNTransition] = []
    compact = len(env.geometry.edges) > 500
    reward_sum = 0.0
    flow_reward_sum = 0.0
    flow_reward_count = 0
    total_cand = 0
    masked_cand = 0
    flow_steps = 0
    events_done = 0
    waiting_cost_sum = 0.0
    interruption_cost_sum = 0.0
    latency_cost_sum = 0.0
    raw_cost_sum = 0.0
    non_exempt_switch_penalty_sum = 0.0
    t0_env = float(env.time)
    pending: dict[int, deque[list]] = {}
    last_result_snapshot: Snapshot | None = None
    n_step_target_s = max(0.0, float(n_step_physical_s))
    max_events = (
        rollout_steps
        if rollout_physical_seconds is None
        else max(1, int(rollout_event_cap))
    )

    def _emit_entry(
        ent: list,
        next_graph: HeteroGraphInput | None,
        next_flow_index: int,
        next_mask: torch.Tensor | None,
        next_path_bw: torch.Tensor | None,
        next_flow_bw: torch.Tensor | None,
    ) -> None:
        g_cur, f_idx_cur, m_cur, a_idx_cur, rew_cur, dur_cur, pbw_cur, fbw_cur = ent
        transitions.append(
            DQNTransition(
                graph=g_cur,
                flow_index=f_idx_cur,
                mask=m_cur,
                action_index=a_idx_cur,
                reward=float(rew_cur),
                duration_s=float(dur_cur),
                next_graph=next_graph,
                next_flow_index=next_flow_index,
                next_mask=next_mask,
                path_bw_feats=pbw_cur,
                flow_bw_ctx=fbw_cur,
                next_path_bw_feats=next_path_bw,
                next_flow_bw_ctx=next_flow_bw,
            )
        )

    def _close_exited_flows(active_fids: set[int] | frozenset[int]) -> None:
        for fid_done in [k for k in pending if k not in active_fids]:
            for ent in pending.pop(fid_done):
                _emit_entry(ent, None, -1, None, None, None)

    with torch.no_grad():
        for _ in range(max_events):
            if (
                rollout_physical_seconds is not None
                and events_done > 0
                and (float(env.time) - t0_env) >= float(rollout_physical_seconds) - 1e-9
            ):
                break
            snapshot = env.observe() if last_result_snapshot is None else last_result_snapshot
            snapshot = btrdr_candidate_snapshot(
                snapshot,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=use_lookahead,
                max_hops=env.config.max_hops,
            )
            _close_exited_flows(snapshot.flows.keys())
            order = _flow_order(snapshot, order_rng, order_mode)

            round_records: dict[
                int,
                tuple[
                    HeteroGraphInput,
                    int,
                    torch.Tensor,
                    int,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ],
            ] = {}
            step_extra_shaping: dict[int, float] = {}
            actions = {}
            work_snap = snapshot
            use_compact = compact or len(work_snap.links) > 500
            ep_ratios = compute_endpoint_avail_ratios(work_snap) if use_compact else None
            readiness_cache: dict = {}
            round_cache, base_f_idx_map, _ = _build_round_graph_state(
                work_snap,
                use_lookahead=use_lookahead,
                use_compact=use_compact,
                ep_ratios=ep_ratios,
                readiness_cache=readiness_cache,
                use_local_graph=use_local_graph,
            )
            for fid in order:
                if (
                    round_cache is not None
                    and base_f_idx_map is not None
                    and not round_cache.topology_overflow
                    and fid in base_f_idx_map
                ):
                    graph, f_idx = round_cache.build_local_substep_graph(
                        work_snap,
                        base_f_idx_map[fid],
                        allow_cancel=True,
                        use_lookahead=use_lookahead,
                        compact_edges=use_compact,
                        endpoint_avail_ratios=ep_ratios,
                        readiness_cache=readiness_cache,
                    )
                else:
                    graph = build_hetero_graph(
                        work_snap,
                        allow_cancel=True,
                        use_lookahead=use_lookahead,
                        compact_edges=use_compact,
                        endpoint_avail_ratios=ep_ratios,
                        readiness_cache=readiness_cache,
                    )
                    f_idx = graph.flow_ids.index(fid)

                options = graph.actions[f_idx]
                valid_flags, previews = _valid_flags_for_options(env, work_snap, fid, options)
                mask = torch.tensor(valid_flags, dtype=torch.bool)
                if enable_path_bw_features:
                    path_bw, flow_bw = compute_grouting_own_bw_features(
                        env, work_snap, fid, options, valid_flags, use_lookahead=use_lookahead
                    )
                else:
                    path_bw, flow_bw = None, None

                if fid in pending:
                    # 连续物理时间 N-step 闭合：将累计物理时长达到窗口阈值的开放转移全部以当前状态闭合
                    q_open = pending[fid]
                    while q_open and q_open[0][5] >= n_step_target_s - 1e-9:
                        _emit_entry(q_open.popleft(), graph, f_idx, mask, path_bw, flow_bw)
                    if not q_open:
                        del pending[fid]

                total_cand += sum(1 for o in options if o.kind == ActionKind.ROUTE)
                masked_cand += sum(
                    1 for o, ok in zip(options, valid_flags) if o.kind == ActionKind.ROUTE and not ok
                )
                valid_indices = [i for i, ok in enumerate(valid_flags) if ok]
                is_forced = len(valid_indices) <= 1
                if is_forced:
                    act_idx = valid_indices[0]
                else:
                    if stable_epsilon_scale < 1.0:
                        flow_cur = work_snap.flows[fid]
                        has_srv_cur = flow_cur.service_path is not None
                        has_tar_cur = flow_cur.target_path is not None
                        is_exp_cur = bool(flow_bw is not None and float(flow_bw[3]) > 0.5)
                        has_up_cur = bool(
                            path_bw is not None
                            and path_bw.shape[0] > 0
                            and bool((path_bw[:, 3] > 1e-4).any())
                        )
                        reg_cur = _own_flow_regime(has_srv_cur, has_tar_cur, is_exp_cur, has_up_cur)
                        eff_eps = epsilon * float(stable_epsilon_scale) if reg_cur in (0, 3) else epsilon
                    else:
                        eff_eps = epsilon
                    if exp_rng.random() < eff_eps:
                        act_idx = exp_rng.choice(valid_indices)
                    else:
                        if enable_path_bw_features or getattr(q_net, "enable_dueling", False):
                            q_vec = q_net.q_values_single(
                                graph,
                                f_idx,
                                path_bw_feats=path_bw,
                                flow_bw_ctx=flow_bw,
                                valid_mask=mask if getattr(q_net, "enable_dueling", False) else None,
                            )
                        else:
                            q_vec = q_net.q_values_single(graph, f_idx)
                        act_idx = int(q_vec.masked_fill(~mask, -1e9).argmax())

                chosen_act = options[act_idx]
                if reward_mode == "per_flow":
                    flow_sh = work_snap.flows[fid]
                    extra_cost = 0.0
                    if (
                        per_flow_cancel_penalty is not None
                        and chosen_act.kind == ActionKind.CANCEL
                        and flow_sh.target_path is not None
                    ):
                        extra_cost += float(per_flow_cancel_penalty)
                    if (
                        per_flow_pat_shaping
                        and chosen_act.kind == ActionKind.ROUTE
                        and chosen_act.path
                        and float(env.config.weights.pat_start) > 0.0
                    ):
                        # 严格对齐 Hetero-MAPPO 训练期建链惩罚与 10 秒临期豁免口径
                        exempt_s = getattr(env.config, "switch_shaping_exempt_proactive_s", None)
                        pat_exempt = bool(getattr(env.config, "pat_shaping_exempt_proactive", False))
                        is_exempt = False
                        if (
                            pat_exempt
                            and exempt_s is not None
                            and flow_sh.service_path is not None
                            and flow_sh.target_path is None
                            and use_lookahead
                        ):
                            min_life_sh = min(
                                (work_snap.future_lifetime.get(e, 0.0) for e in flow_sh.service_path),
                                default=0.0,
                            )
                            eff_srv_sh = _own_effective_rate(env, flow_sh, flow_sh.service_path)
                            rem_tx_sh = flow_sh.remaining_data / max(eff_srv_sh, 1e-6)
                            if min_life_sh <= float(exempt_s) and rem_tx_sh > min_life_sh:
                                is_exempt = True
                        if not is_exempt:
                            old_edges_sh = set(flow_sh.service_path or ()) | set(flow_sh.target_path or ())
                            new_off_cnt = sum(
                                1
                                for e in chosen_act.path
                                if e not in old_edges_sh
                                and e in work_snap.links
                                and work_snap.links[e].status == LinkStatus.OFF
                            )
                            if new_off_cnt > 0:
                                extra_cost += float(env.config.weights.pat_start) * float(new_off_cnt)
                    if extra_cost > 0.0:
                        step_extra_shaping[fid] = extra_cost

                if not (skip_forced_transitions and is_forced):
                    round_records[fid] = (graph, f_idx, mask, act_idx, path_bw, flow_bw)
                actions[fid] = chosen_act
                next_snap = (
                    env.preview_action(work_snap, fid, chosen_act)
                    if previews is None
                    else previews[act_idx]
                )
                if round_cache is not None and next_snap is not None:
                    round_cache.advance(work_snap, next_snap, fid)
                work_snap = replace(
                    next_snap,
                    candidates={k: v for k, v in work_snap.candidates.items() if k != fid},
                )
                flow_steps += 1

            result = env.step(actions, order=order, discount_rate=discount_rate)
            events_done += 1
            rew = float(result.discounted_reward)
            dur = float(result.duration_s)
            reward_sum += rew
            comps = getattr(result, "components", {}) or {}
            w_c = float(comps.get("waiting", 0.0))
            i_c = float(comps.get("interruption", 0.0))
            l_c = float(comps.get("latency", 0.0))
            sw_c = float(comps.get("switch", 0.0))
            waiting_cost_sum += w_c
            interruption_cost_sum += i_c
            latency_cost_sum += l_c
            raw_cost_sum += w_c + i_c + l_c
            non_exempt_switch_penalty_sum += sw_c
            last_result_snapshot = result.snapshot
            flow_rews = None
            if reward_mode == "per_flow":
                flow_rews = getattr(result, "flow_discounted_rewards", None)
                if flow_rews is None:
                    f_costs = getattr(result, "flow_costs", None)
                    flow_rews = {k: -float(v) for k, v in f_costs.items()} if f_costs else None
            # 1) 先向所有尚未闭合的 N-step 开放转移累加本区间连续折扣回报（含本步取消/建链塑形代价）
            if n_step_target_s > 0.0 and pending:
                for fid_open, q_open in pending.items():
                    if reward_mode == "per_flow" and flow_rews is not None:
                        rew_open = float(flow_rews.get(fid_open, 0.0)) - step_extra_shaping.get(fid_open, 0.0)
                    else:
                        rew_open = rew
                    for ent in q_open:
                        ent[4] += math.exp(-discount_rate * ent[5]) * rew_open
                        ent[5] += dur
            # 2) 再将本轮新采样（非强迫）动作压入开放队列
            for fid_cur, rec in round_records.items():
                g_r, fi_r, m_r, ai_r, pbw_r, fbw_r = rec
                if reward_mode == "per_flow" and flow_rews is not None:
                    rew_use = float(flow_rews.get(fid_cur, 0.0)) - step_extra_shaping.get(fid_cur, 0.0)
                else:
                    rew_use = rew
                flow_reward_sum += rew_use
                flow_reward_count += 1
                pending.setdefault(fid_cur, deque()).append(
                    [g_r, fi_r, m_r, ai_r, rew_use, dur, pbw_r, fbw_r]
                )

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
                readiness_cache = {}
                round_cache, base_f_idx_map, _ = _build_round_graph_state(
                    work_snap,
                    use_lookahead=use_lookahead,
                    use_compact=use_compact,
                    ep_ratios=ep_ratios,
                    readiness_cache=readiness_cache,
                    use_local_graph=use_local_graph,
                )
                for fid in preview_order:
                    if (
                        round_cache is not None
                        and base_f_idx_map is not None
                        and not round_cache.topology_overflow
                        and fid in base_f_idx_map
                    ):
                        graph, f_idx = round_cache.build_local_substep_graph(
                            work_snap,
                            base_f_idx_map[fid],
                            allow_cancel=True,
                            use_lookahead=use_lookahead,
                            compact_edges=use_compact,
                            endpoint_avail_ratios=ep_ratios,
                            readiness_cache=readiness_cache,
                        )
                    else:
                        graph = build_hetero_graph(
                            work_snap,
                            allow_cancel=True,
                            use_lookahead=use_lookahead,
                            compact_edges=use_compact,
                            endpoint_avail_ratios=ep_ratios,
                            readiness_cache=readiness_cache,
                        )
                        f_idx = graph.flow_ids.index(fid)

                    options = graph.actions[f_idx]
                    valid_flags, previews = _valid_flags_for_options(env, work_snap, fid, options)
                    mask = torch.tensor(valid_flags, dtype=torch.bool)
                    if enable_path_bw_features:
                        path_bw, flow_bw = compute_grouting_own_bw_features(
                            env, work_snap, fid, options, valid_flags
                        )
                    else:
                        path_bw, flow_bw = None, None
                    if fid in pending:
                        for ent in pending.pop(fid):
                            _emit_entry(ent, graph, f_idx, mask, path_bw, flow_bw)
                    if not pending:
                        break
                    if enable_path_bw_features or getattr(q_net, "enable_dueling", False):
                        q_vec = q_net.q_values_single(
                            graph,
                            f_idx,
                            path_bw_feats=path_bw,
                            flow_bw_ctx=flow_bw,
                            valid_mask=mask if getattr(q_net, "enable_dueling", False) else None,
                        )
                    else:
                        q_vec = q_net.q_values_single(graph, f_idx)
                    act_idx = int(q_vec.masked_fill(~mask, -1e9).argmax())
                    next_snap = (
                        env.preview_action(work_snap, fid, options[act_idx])
                        if previews is None
                        else previews[act_idx]
                    )
                    if round_cache is not None and next_snap is not None:
                        round_cache.advance(work_snap, next_snap, fid)
                    work_snap = replace(
                        next_snap,
                        candidates={k: v for k, v in work_snap.candidates.items() if k != fid},
                    )

    total_transitions_before_cap = len(transitions)
    if (
        max_transitions_per_worker is not None
        and len(transitions) > int(max_transitions_per_worker)
    ):
        transitions = exp_rng.sample(transitions, int(max_transitions_per_worker))

    stats = {
        "mean_reward": reward_sum / max(events_done, 1),
        "reward_sum": reward_sum,
        "mean_flow_reward": (flow_reward_sum / max(flow_reward_count, 1)) if flow_reward_count > 0 else 0.0,
        "flow_reward_sum": flow_reward_sum,
        "events": events_done,
        "physical_s": float(env.time) - t0_env,
        "flow_steps": flow_steps,
        "waiting_cost_sum": waiting_cost_sum,
        "interruption_cost_sum": interruption_cost_sum,
        "latency_cost_sum": latency_cost_sum,
        "raw_cost_sum": raw_cost_sum,
        "non_exempt_switch_penalty_sum": non_exempt_switch_penalty_sum,
        "masked_candidate_ratio": (masked_cand / total_cand) if total_cand > 0 else 0.0,
        "env_time": float(env.time),
        "invalid": int(env.totals["invalid"]),
        "total_transitions_before_cap": total_transitions_before_cap,
    }
    return transitions, stats


def _build_shaped_train_raw(raw_config: dict, cfg: GRoutingTrainConfig, pat_start_weight: float | None) -> dict:
    """生成仅用于训练环境采样的塑形配置副本，绝不修改原始配置字典。"""
    return apply_training_shaping_weights(
        raw_config,
        switch_weight=cfg.train_switch_weight,
        pat_start_weight=pat_start_weight,
        exempt_proactive_s=cfg.train_switch_exempt_proactive_s,
        pat_exempt_proactive=cfg.train_pat_exempt_proactive,
    )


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
    net = GRoutingQNetwork(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_gnn_layers,
        enable_path_bw_features=cfg.enable_path_bw_features,
        enable_action_type_bias=cfg.enable_action_type_bias,
        route_type_bias_init=cfg.route_type_bias_init,
        cancel_bias_init=cfg.cancel_bias_init,
        enable_dueling=cfg.enable_dueling,
    ).to("cpu")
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
        rollout_physical_seconds=cfg.rollout_physical_seconds,
        rollout_event_cap=cfg.rollout_event_cap,
        enable_path_bw_features=cfg.enable_path_bw_features,
        use_local_graph=cfg.use_local_graph,
        skip_forced_transitions=cfg.skip_forced_transitions,
        max_transitions_per_worker=cfg.max_transitions_per_worker,
        stable_epsilon_scale=cfg.stable_epsilon_scale,
        reward_mode=cfg.reward_mode,
        n_step_physical_s=cfg.n_step_physical_s,
        per_flow_cancel_penalty=cfg.per_flow_cancel_penalty,
        per_flow_pat_shaping=cfg.per_flow_pat_shaping,
    )


def _graph_tensors_to_numpy(graph: HeteroGraphInput | None) -> HeteroGraphInput | None:
    """将 HeteroGraphInput 中的全部张量字段转为纯 NumPy 数组，消除跨进程 /dev/shm 与 DupFd 开销。"""
    if graph is None:
        return None
    updates = {}
    for k, v in graph.__dict__.items():
        if isinstance(v, torch.Tensor):
            updates[k] = v.detach().cpu().numpy()
    return replace(graph, **updates) if updates else graph


def _graph_numpy_to_tensors(graph: HeteroGraphInput | None) -> HeteroGraphInput | None:
    """将 _graph_tensors_to_numpy 输出的图对象零拷贝还原为 CPU PyTorch 张量。"""
    if graph is None:
        return None
    import numpy as np

    updates = {}
    for k, v in graph.__dict__.items():
        if isinstance(v, np.ndarray):
            updates[k] = torch.from_numpy(v)
    return replace(graph, **updates) if updates else graph


def _transitions_to_ipc(trans: list[DQNTransition]) -> list[DQNTransition]:
    """将一批 DQNTransition 的全部张量字段转为纯 NumPy，供 64 进程 Pipe 无句柄回传。"""
    out: list[DQNTransition] = []
    for t in trans:
        out.append(
            DQNTransition(
                graph=_graph_tensors_to_numpy(t.graph),  # type: ignore[arg-type]
                flow_index=t.flow_index,
                mask=t.mask.detach().cpu().numpy(),  # type: ignore[arg-type]
                action_index=t.action_index,
                reward=t.reward,
                duration_s=t.duration_s,
                next_graph=_graph_tensors_to_numpy(t.next_graph),
                next_flow_index=t.next_flow_index,
                next_mask=None if t.next_mask is None else t.next_mask.detach().cpu().numpy(),  # type: ignore[arg-type]
                path_bw_feats=None if t.path_bw_feats is None else t.path_bw_feats.detach().cpu().numpy(),  # type: ignore[arg-type]
                flow_bw_ctx=None if t.flow_bw_ctx is None else t.flow_bw_ctx.detach().cpu().numpy(),  # type: ignore[arg-type]
                next_path_bw_feats=None if t.next_path_bw_feats is None else t.next_path_bw_feats.detach().cpu().numpy(),  # type: ignore[arg-type]
                next_flow_bw_ctx=None if t.next_flow_bw_ctx is None else t.next_flow_bw_ctx.detach().cpu().numpy(),  # type: ignore[arg-type]
            )
        )
    return out


def _transitions_from_ipc(trans: list[DQNTransition]) -> list[DQNTransition]:
    """在主进程侧将 Pipe 接收的 NumPy 转移样本零拷贝还原为 CPU PyTorch 张量。"""
    out: list[DQNTransition] = []
    for t in trans:
        out.append(
            DQNTransition(
                graph=_graph_numpy_to_tensors(t.graph),  # type: ignore[arg-type]
                flow_index=t.flow_index,
                mask=torch.from_numpy(t.mask) if not isinstance(t.mask, torch.Tensor) else t.mask,
                action_index=t.action_index,
                reward=t.reward,
                duration_s=t.duration_s,
                next_graph=_graph_numpy_to_tensors(t.next_graph),
                next_flow_index=t.next_flow_index,
                next_mask=(
                    None
                    if t.next_mask is None
                    else (torch.from_numpy(t.next_mask) if not isinstance(t.next_mask, torch.Tensor) else t.next_mask)
                ),
                path_bw_feats=(
                    None
                    if t.path_bw_feats is None
                    else (torch.from_numpy(t.path_bw_feats) if not isinstance(t.path_bw_feats, torch.Tensor) else t.path_bw_feats)
                ),
                flow_bw_ctx=(
                    None
                    if t.flow_bw_ctx is None
                    else (torch.from_numpy(t.flow_bw_ctx) if not isinstance(t.flow_bw_ctx, torch.Tensor) else t.flow_bw_ctx)
                ),
                next_path_bw_feats=(
                    None
                    if t.next_path_bw_feats is None
                    else (
                        torch.from_numpy(t.next_path_bw_feats)
                        if not isinstance(t.next_path_bw_feats, torch.Tensor)
                        else t.next_path_bw_feats
                    )
                ),
                next_flow_bw_ctx=(
                    None
                    if t.next_flow_bw_ctx is None
                    else (
                        torch.from_numpy(t.next_flow_bw_ctx)
                        if not isinstance(t.next_flow_bw_ctx, torch.Tensor)
                        else t.next_flow_bw_ctx
                    )
                ),
            )
        )
    return out


def _dqn_persistent_worker(
    conn,
    raw_config: dict,
    worker_id: int,
    cfg_dict: dict,
    phase_stride_s: float,
    shared_table_spec: dict | None = None,
) -> None:
    """持久化 GRouting 采样进程，支持塑形权重、稳态预热、周期重置与 PAT 惩罚退火。"""
    env = None
    try:
        from .parallel import _configure_worker_threads

        _configure_worker_threads()
        cfg = GRoutingTrainConfig(**cfg_dict)
        reset_epoch = 0
        cur_pat_w = _scheduled_pat_start_weight(cfg, 0)
        train_raw = _build_shaped_train_raw(raw_config, cfg, cur_pat_w)

        base_seed = cfg.seed + worker_id * 1009
        base_order_seed = cfg.order_seed + worker_id * 1009
        random.seed(base_seed)
        torch.manual_seed(base_seed)
        env = build_env_from_raw(
            base_seed,
            train_raw,
            start_time_offset_s=worker_id * phase_stride_s,
            shared_table_spec=shared_table_spec,
        )
        if cfg.warmup_seconds > 0.0:
            _warmup_env_with_btrdr(env, cfg.warmup_seconds, base_order_seed, cfg.use_lookahead)
        net = GRoutingQNetwork(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_gnn_layers,
            enable_path_bw_features=cfg.enable_path_bw_features,
            enable_action_type_bias=cfg.enable_action_type_bias,
            route_type_bias_init=cfg.route_type_bias_init,
            cancel_bias_init=cfg.cancel_bias_init,
            enable_dueling=cfg.enable_dueling,
        ).to("cpu")
        net.eval()
        order_rng = random.Random(base_order_seed)
        exp_rng = random.Random(cfg.seed + 7919 + worker_id * 1009)
        conn.send(("ready", worker_id))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            if len(msg) == 5:
                state_cpu, rollout_steps, epsilon, pat_w_msg, do_reset = msg
            else:
                state_cpu, rollout_steps, epsilon = msg
                pat_w_msg = None
                do_reset = False

            if do_reset:
                reset_epoch += 1
                if env is not None and hasattr(env.geometry, "close"):
                    env.geometry.close()
                cur_seed = base_seed + reset_epoch * 100_003
                cur_order_seed = base_order_seed + reset_epoch * 100_003
                eff_pat_w = pat_w_msg if pat_w_msg is not None else cur_pat_w
                cur_pat_w = eff_pat_w
                reset_raw = _build_shaped_train_raw(raw_config, cfg, eff_pat_w)
                env = build_env_from_raw(
                    cur_seed,
                    reset_raw,
                    start_time_offset_s=worker_id * phase_stride_s,
                    shared_table_spec=shared_table_spec,
                )
                if cfg.warmup_seconds > 0.0:
                    _warmup_env_with_btrdr(env, cfg.warmup_seconds, cur_order_seed, cfg.use_lookahead)
                order_rng = random.Random(cur_order_seed)
            elif pat_w_msg is not None and env.config.weights.pat_start != pat_w_msg:
                cur_pat_w = float(pat_w_msg)
                env.config = replace(
                    env.config,
                    weights=replace(env.config.weights, pat_start=cur_pat_w),
                )

            # 兼容 NumPy 零 fd 权重字典与原生 PyTorch state_dict
            if state_cpu and not isinstance(next(iter(state_cpu.values())), torch.Tensor):
                state_cpu = {k: torch.from_numpy(v) for k, v in state_cpu.items()}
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
                rollout_physical_seconds=cfg.rollout_physical_seconds,
                rollout_event_cap=cfg.rollout_event_cap,
                enable_path_bw_features=cfg.enable_path_bw_features,
                use_local_graph=cfg.use_local_graph,
                skip_forced_transitions=cfg.skip_forced_transitions,
                max_transitions_per_worker=cfg.max_transitions_per_worker,
                stable_epsilon_scale=cfg.stable_epsilon_scale,
                reward_mode=cfg.reward_mode,
                n_step_physical_s=cfg.n_step_physical_s,
                per_flow_cancel_penalty=cfg.per_flow_cancel_penalty,
                per_flow_pat_shaping=cfg.per_flow_pat_shaping,
            )
            conn.send(("ok", _transitions_to_ipc(trans), stats))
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
    *,
    use_amp_bf16: bool = False,
) -> tuple[float, float, float]:
    """基于连续时间折扣 γ_n = exp(-β Δt_n) 执行批量 Double-DQN 损失更新。"""
    bg_raw, _, egid_raw, f_starts, p_slices = _merge_disjoint_graphs([t.graph for t in batch])
    bg = _to_device_graph(bg_raw, device)
    egid = egid_raw.to(device)
    masks_dev = [t.mask.to(device) for t in batch]
    slots_list = [t.graph.path_action_slot for t in batch]
    if q_net.enable_path_bw_features:
        pbw_list = [t.path_bw_feats for t in batch]
        fbw_batch = torch.stack(
            [
                t.flow_bw_ctx if t.flow_bw_ctx is not None else torch.zeros((GROUTING_FLOW_BW_DIM,))
                for t in batch
            ],
            dim=0,
        )
    else:
        pbw_list = None
        fbw_batch = None

    with _amp_bf16_ctx(device, use_amp_bf16):
        q_lists, _ = q_net.q_values_batch(
            bg,
            egid,
            f_starts,
            p_slices,
            [t.flow_index for t in batch],
            masks_dev,
            path_bw_list=pbw_list,
            flow_bw_batch=fbw_batch,
            path_action_slots_list=slots_list,
            p_owner_cpu=bg_raw.path_owner_flow,
        )
    q_taken = torch.stack([q_lists[i][t.action_index] for i, t in enumerate(batch)]).float()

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
            n_slots_list = [t.next_graph.path_action_slot for t in n_sub]
            if q_net.enable_path_bw_features:
                npbw_list = [t.next_path_bw_feats for t in n_sub]
                nfbw_batch = torch.stack(
                    [
                        t.next_flow_bw_ctx
                        if t.next_flow_bw_ctx is not None
                        else torch.zeros((GROUTING_FLOW_BW_DIM,))
                        for t in n_sub
                    ],
                    dim=0,
                )
            else:
                npbw_list = None
                nfbw_batch = None
            # Double-DQN：在线网选最优合法动作，目标网估值
            with _amp_bf16_ctx(device, use_amp_bf16):
                nq_online, _ = q_net.q_values_batch(
                    nbg,
                    negid,
                    nf_starts,
                    np_slices,
                    n_fidxs,
                    n_masks,
                    path_bw_list=npbw_list,
                    flow_bw_batch=nfbw_batch,
                    path_action_slots_list=n_slots_list,
                    p_owner_cpu=nbg_raw.path_owner_flow,
                )
                nq_target, _ = target_net.q_values_batch(
                    nbg,
                    negid,
                    nf_starts,
                    np_slices,
                    n_fidxs,
                    n_masks,
                    path_bw_list=npbw_list,
                    flow_bw_batch=nfbw_batch,
                    path_action_slots_list=n_slots_list,
                    p_owner_cpu=nbg_raw.path_owner_flow,
                )
            # 保持 argmax 为 0 维 CUDA 张量，彻底消除 256×32 次 GPU→CPU 同步阻塞
            next_vals = [
                nq_target[k][nq_online[k].float().masked_fill(~n_masks[k], -1e9).argmax()].float()
                for k in range(len(n_sub))
            ]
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
    return float(loss.detach()), grad_norm, float(q_taken.detach().mean())


def _calibrate_q_steady_state_bias(
    q_net: GRoutingQNetwork,
    target_net: GRoutingQNetwork,
    total_reward_sum: float,
    total_physical_s: float,
    discount_rate: float,
) -> dict | None:
    """按首轮经验稳态奖励率初始化三个动作头末层偏置，消除连续时间 Q 网络初期乐观漂移。"""
    if total_physical_s <= 1e-9 or not math.isfinite(discount_rate) or discount_rate <= 0.0:
        return None
    reward_rate = float(total_reward_sum) / float(total_physical_s)
    target_q = reward_rate / float(discount_rate)
    if q_net.enable_dueling and q_net.v_head is not None:
        # Dueling 架构仅平移状态价值头 v_head，严格保持优势头的相对零均值结构
        last_v = q_net.v_head[-1]
        if getattr(last_v, "bias", None) is None:
            return None
        cur_mean = float(last_v.bias.detach().mean().item())
        shift = target_q - cur_mean
        with torch.no_grad():
            last_v.bias.add_(shift)
        target_net.load_state_dict(q_net.state_dict())
        return {
            "reward_rate": reward_rate,
            "target_q0": target_q,
            "cur_q0": cur_mean,
            "shift": shift,
        }
    heads = (q_net.q_keep_head[-1], q_net.q_cancel_head[-1], q_net.q_route_head[-1])
    if getattr(q_net.q_keep_head[-1], "bias", None) is None:
        return None
    # 以 q_keep_head 偏置为锚点整体平移三头，完整保留 q_cancel_head 的相对安全裕度
    cur_mean = float(q_net.q_keep_head[-1].bias.detach().mean().item())
    shift = target_q - cur_mean
    with torch.no_grad():
        for h in heads:
            if getattr(h, "bias", None) is not None:
                h.bias.add_(shift)
    target_net.load_state_dict(q_net.state_dict())
    return {
        "reward_rate": reward_rate,
        "target_q0": target_q,
        "cur_q0": cur_mean,
        "shift": shift,
    }


def _save_grouting_checkpoint(
    path: Path,
    q_net: GRoutingQNetwork,
    cfg_dict: dict,
    env_cfg_dict: dict,
    sc_cfg_dict: dict | None,
    summary_dict: dict,
) -> None:
    """统一格式落盘 GRouting 检查点，确保 load_any_policy 与中间快照均可直接加载。"""
    torch.save(
        {
            "algorithm": "grouting_dqn",
            "model_state": {k: v.detach().cpu() for k, v in q_net.state_dict().items()},
            "config": cfg_dict,
            "environment_config": env_cfg_dict,
            "scenario_config": sc_cfg_dict,
            "allow_rejection": bool(env_cfg_dict.get("allow_rejection", False)),
            "summary": summary_dict,
        },
        path,
    )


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

    q_net = GRoutingQNetwork(
        hidden_dim=config.hidden_dim,
        num_layers=config.num_gnn_layers,
        enable_path_bw_features=config.enable_path_bw_features,
        enable_action_type_bias=config.enable_action_type_bias,
        route_type_bias_init=config.route_type_bias_init,
        cancel_bias_init=config.cancel_bias_init,
        enable_dueling=config.enable_dueling,
    ).to(device)
    target_net = GRoutingQNetwork(
        hidden_dim=config.hidden_dim,
        num_layers=config.num_gnn_layers,
        enable_path_bw_features=config.enable_path_bw_features,
        enable_action_type_bias=config.enable_action_type_bias,
        route_type_bias_init=config.route_type_bias_init,
        cancel_bias_init=config.cancel_bias_init,
        enable_dueling=config.enable_dueling,
    ).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.learning_rate)

    replay: deque[DQNTransition] = deque(maxlen=config.replay_capacity)
    rng = random.Random(config.seed + 313)
    cfg_dict = asdict(config)
    ckpt_update_set = set(int(u) for u in config.checkpoint_updates)

    # 创建单进程或持久并行环境池
    processes: list = []
    conns: list = []
    single_env = None
    single_cpu_net = None
    single_order_rng = None
    single_exp_rng = None
    single_reset_epoch = 0

    init_pat_w = _scheduled_pat_start_weight(config, 0)
    if num_workers <= 1:
        train_raw = _build_shaped_train_raw(raw_config, config, init_pat_w)
        single_env = build_env_from_raw(config.seed, train_raw)
        if config.warmup_seconds > 0.0:
            _warmup_env_with_btrdr(single_env, config.warmup_seconds, config.order_seed, config.use_lookahead)
        single_cpu_net = GRoutingQNetwork(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_gnn_layers,
            enable_path_bw_features=config.enable_path_bw_features,
            enable_action_type_bias=config.enable_action_type_bias,
            route_type_bias_init=config.route_type_bias_init,
            cancel_bias_init=config.cancel_bias_init,
            enable_dueling=config.enable_dueling,
        ).to("cpu")
        single_cpu_net.eval()
        single_order_rng = random.Random(config.order_seed)
        single_exp_rng = random.Random(config.seed + 7919)
        env_cfg_dict = asdict(single_env.config)
        sc_cfg_dict = getattr(single_env, "scenario_config", None)
        _restore_unshaped_weights(raw_config, env_cfg_dict)
    shared_table = None
    history: list[dict] = []
    cumulative_physical_s = 0.0
    total_events_accum = 0
    q_init_info: dict | None = None
    t_start = perf_counter()
    try:
        if num_workers > 1:
            # 提前抬高父进程 fd 上限（Pipe 与共享表），图与权重均走纯 NumPy 零句柄序列化
            _raise_nofile_limit()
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
            _restore_unshaped_weights(raw_config, env_cfg_dict)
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

        # 提前写入 config.json，便于 Studio WebUI 在训练进行中读取完整实验元数据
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

        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train(grouting,w={num_workers})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            for upd in range(config.updates):
                frac = upd / max(1, config.updates - 1)
                epsilon = config.epsilon_start + frac * (config.epsilon_end - config.epsilon_start)
                cur_lr = _scheduled_lr(config, upd)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                cur_pat_w = _scheduled_pat_start_weight(config, upd)
                do_reset = (
                    config.reset_env_every_updates > 0
                    and upd > 0
                    and upd % int(config.reset_env_every_updates) == 0
                )
                state_cpu = {k: v.detach().cpu() for k, v in q_net.state_dict().items()}
                t0 = perf_counter()
                worker_stats: list[dict] = []
                if num_workers <= 1:
                    if do_reset:
                        single_reset_epoch += 1
                        if hasattr(single_env.geometry, "close"):
                            single_env.geometry.close()
                        cur_seed = config.seed + single_reset_epoch * 100_003
                        cur_order_seed = config.order_seed + single_reset_epoch * 100_003
                        reset_raw = _build_shaped_train_raw(raw_config, config, cur_pat_w)
                        single_env = build_env_from_raw(cur_seed, reset_raw)
                        if config.warmup_seconds > 0.0:
                            _warmup_env_with_btrdr(
                                single_env, config.warmup_seconds, cur_order_seed, config.use_lookahead
                            )
                        single_order_rng = random.Random(cur_order_seed)
                    elif cur_pat_w is not None and single_env.config.weights.pat_start != cur_pat_w:
                        single_env.config = replace(
                            single_env.config,
                            weights=replace(single_env.config.weights, pat_start=cur_pat_w),
                        )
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
                        rollout_physical_seconds=config.rollout_physical_seconds,
                        rollout_event_cap=config.rollout_event_cap,
                        enable_path_bw_features=config.enable_path_bw_features,
                        use_local_graph=config.use_local_graph,
                        skip_forced_transitions=config.skip_forced_transitions,
                        max_transitions_per_worker=config.max_transitions_per_worker,
                        stable_epsilon_scale=config.stable_epsilon_scale,
                        reward_mode=config.reward_mode,
                        n_step_physical_s=config.n_step_physical_s,
                        per_flow_cancel_penalty=config.per_flow_cancel_penalty,
                        per_flow_pat_shaping=config.per_flow_pat_shaping,
                    )
                    replay.extend(trans)
                    worker_stats.append(st)
                else:
                    # 权重转为纯 NumPy 数组下发，避免为 64 个进程重复创建 PyTorch 共享内存句柄
                    state_np = {k: v.numpy() for k, v in state_cpu.items()}
                    for conn in conns:
                        conn.send((state_np, config.rollout_steps, epsilon, cur_pat_w, do_reset))
                    for wid, conn in enumerate(conns):
                        reply = conn.recv()
                        if not isinstance(reply, tuple) or reply[0] != "ok":
                            raise RuntimeError(f"GRouting 工作进程 {wid} 失败：{reply}")
                        replay.extend(_transitions_from_ipc(reply[1]))
                        worker_stats.append(reply[2])
                t_collect = perf_counter() - t0

                batch_total_physical_s = sum(float(s.get("physical_s", 0.0)) for s in worker_stats)
                batch_events = sum(int(s.get("events", 0)) for s in worker_stats)
                batch_reward_sum = sum(float(s.get("reward_sum", 0.0)) for s in worker_stats)
                cumulative_physical_s += batch_total_physical_s
                total_events_accum += batch_events
                denom_s = max(batch_total_physical_s, 1e-9)

                # 首轮采样后按经验稳态奖励率平移 Q 输出头偏置，消除连续时间初期乐观漂移
                if upd == 0 and config.q_steady_state_init:
                    q_init_info = _calibrate_q_steady_state_bias(
                        q_net,
                        target_net,
                        batch_reward_sum,
                        batch_total_physical_s,
                        config.discount_rate,
                    )

                t1 = perf_counter()
                q_net.train()
                losses: list[float] = []
                gnorms: list[float] = []
                q_means: list[float] = []
                if len(replay) >= 1:
                    buf_list = list(replay)
                    bs = min(config.batch_size, len(buf_list))
                    for _ in range(config.updates_per_collect):
                        batch = rng.sample(buf_list, bs)
                        l_val, g_val, qm_val = _update_double_dqn(
                            q_net,
                            target_net,
                            optimizer,
                            batch,
                            config.discount_rate,
                            config.max_grad_norm,
                            device,
                            use_amp_bf16=config.use_amp_bf16,
                        )
                        losses.append(l_val)
                        gnorms.append(g_val)
                        q_means.append(qm_val)
                q_net.eval()
                if (upd + 1) % config.target_sync_interval == 0:
                    target_net.load_state_dict(q_net.state_dict())
                t_upd = perf_counter() - t1

                row = {
                    "update": upd + 1,
                    "epsilon": epsilon,
                    "lr": cur_lr,
                    "pat_start_weight": cur_pat_w,
                    "replay_size": len(replay),
                    "td_loss": (sum(losses) / len(losses)) if losses else 0.0,
                    "q_mean": (sum(q_means) / len(q_means)) if q_means else 0.0,
                    "gradient_norm": (sum(gnorms) / len(gnorms)) if gnorms else 0.0,
                    "grad_updates": len(losses),
                    "mean_reward": sum(s["mean_reward"] for s in worker_stats) / len(worker_stats),
                    "mean_flow_reward": sum(float(s.get("mean_flow_reward", 0.0)) for s in worker_stats)
                    / len(worker_stats),
                    "reward_per_physical_s": batch_reward_sum / denom_s,
                    "batch_total_physical_s": batch_total_physical_s,
                    "cumulative_physical_s": cumulative_physical_s,
                    "batch_events": batch_events,
                    "raw_cost_per_physical_s": sum(float(s.get("raw_cost_sum", 0.0)) for s in worker_stats)
                    / denom_s,
                    "waiting_per_physical_s": sum(float(s.get("waiting_cost_sum", 0.0)) for s in worker_stats)
                    / denom_s,
                    "interruption_per_physical_s": sum(
                        float(s.get("interruption_cost_sum", 0.0)) for s in worker_stats
                    )
                    / denom_s,
                    "latency_per_physical_s": sum(float(s.get("latency_cost_sum", 0.0)) for s in worker_stats)
                    / denom_s,
                    "non_exempt_switch_penalty_per_physical_s": sum(
                        float(s.get("non_exempt_switch_penalty_sum", 0.0)) for s in worker_stats
                    )
                    / denom_s,
                    "masked_candidate_ratio": sum(s["masked_candidate_ratio"] for s in worker_stats)
                    / len(worker_stats),
                    "transitions_collected": sum(
                        int(s.get("total_transitions_before_cap", 0)) for s in worker_stats
                    ),
                    "environment_time": worker_stats[0]["env_time"],
                    "total_invalid": sum(s["invalid"] for s in worker_stats),
                    "rollout_collect_s": t_collect,
                    "dqn_update_s": t_upd,
                    "steps": total_events_accum,
                }
                if upd == 0 and q_init_info is not None:
                    row["q_init_shift"] = q_init_info["shift"]
                    row["q_init_target_q0"] = q_init_info["target_q0"]
                history.append(row)
                log_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
                if (upd + 1) in ckpt_update_set:
                    mid_summary = {
                        "algorithm": "grouting_dqn",
                        "config": cfg_dict,
                        "num_workers": int(num_workers),
                        "resolved_device": str(device),
                        "update": upd + 1,
                        "cumulative_physical_s": cumulative_physical_s,
                        "last_update": row,
                        "environment_config": env_cfg_dict,
                        "scenario_config": sc_cfg_dict,
                    }
                    _save_grouting_checkpoint(
                        output_dir / f"update-{upd + 1:04d}.pt",
                        q_net,
                        cfg_dict,
                        env_cfg_dict,
                        sc_cfg_dict,
                        mid_summary,
                    )
                if show_progress:
                    print(
                        f"Update {upd + 1}/{config.updates} | "
                        f"phys={cumulative_physical_s:.0f}s | "
                        f"raw={row['raw_cost_per_physical_s']:.2f} "
                        f"(w={row['waiting_per_physical_s']:.2f}, i={row['interruption_per_physical_s']:.2f}, "
                        f"sw={row['non_exempt_switch_penalty_per_physical_s']:.2f}) | "
                        f"loss={row['td_loss']:.2f} q={row['q_mean']:.1f} eps={epsilon:.3f} | "
                        f"inv={row['total_invalid']} | "
                        f"col={t_collect:.1f}s upd={t_upd:.1f}s",
                        flush=True,
                    )
                pbar.set_postfix(
                    loss=f"{row['td_loss']:.2f}",
                    raw=f"{row['raw_cost_per_physical_s']:.1f}",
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
        "total_steps": total_events_accum,
        "cumulative_physical_s": cumulative_physical_s,
        "q_init_info": q_init_info,
        "last_update": history[-1],
        "environment_config": env_cfg_dict,
        "scenario_config": sc_cfg_dict,
    }
    _save_grouting_checkpoint(
        artifacts[0],
        q_net,
        cfg_dict,
        env_cfg_dict,
        sc_cfg_dict,
        summary,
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
        enable_path_bw_features: bool = False,
        use_local_graph: bool = False,
    ) -> None:
        self.q_net = q_net.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.order_mode = order_mode
        self.order_rng = random.Random(order_seed)
        self.use_lookahead = use_lookahead
        self.enable_path_bw_features = bool(enable_path_bw_features)
        self.use_local_graph = bool(use_local_graph)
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
        readiness_cache: dict = {}
        round_cache, base_f_idx_map, _ = _build_round_graph_state(
            work_snap,
            use_lookahead=self.use_lookahead,
            use_compact=compact,
            ep_ratios=ep_ratios,
            readiness_cache=readiness_cache,
            use_local_graph=self.use_local_graph,
        )
        total_cand = masked_cand = only_keep_cnt = only_kc_cnt = seq_sum = 0

        with torch.no_grad():
            for fid in order:
                if (
                    round_cache is not None
                    and base_f_idx_map is not None
                    and not round_cache.topology_overflow
                    and fid in base_f_idx_map
                ):
                    graph, f_idx = round_cache.build_local_substep_graph(
                        work_snap,
                        base_f_idx_map[fid],
                        allow_cancel=True,
                        use_lookahead=self.use_lookahead,
                        compact_edges=compact,
                        endpoint_avail_ratios=ep_ratios,
                        readiness_cache=readiness_cache,
                    )
                else:
                    graph = build_hetero_graph(
                        work_snap,
                        allow_cancel=True,
                        use_lookahead=self.use_lookahead,
                        compact_edges=compact,
                        endpoint_avail_ratios=ep_ratios,
                        readiness_cache=readiness_cache,
                    )
                    f_idx = graph.flow_ids.index(fid)

                options = graph.actions[f_idx]
                valid_flags, previews = _valid_flags_for_options(env, work_snap, fid, options)
                mask = torch.tensor(valid_flags, dtype=torch.bool)
                if self.enable_path_bw_features:
                    path_bw, flow_bw = compute_grouting_own_bw_features(
                        env, work_snap, fid, options, valid_flags
                    )
                else:
                    path_bw, flow_bw = None, None
                q_vec = self.q_net.q_values_single(
                    graph,
                    f_idx,
                    path_bw_feats=path_bw,
                    flow_bw_ctx=flow_bw,
                    valid_mask=mask if getattr(self.q_net, "enable_dueling", False) else None,
                )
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
                next_snap = (
                    env.preview_action(work_snap, fid, options[act_idx])
                    if previews is None
                    else previews[act_idx]
                )
                if round_cache is not None and next_snap is not None:
                    round_cache.advance(work_snap, next_snap, fid)
                work_snap = replace(
                    next_snap,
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
    net = GRoutingQNetwork(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_gnn_layers,
        enable_path_bw_features=cfg.enable_path_bw_features,
        enable_action_type_bias=cfg.enable_action_type_bias,
        route_type_bias_init=cfg.route_type_bias_init,
        cancel_bias_init=cfg.cancel_bias_init,
        enable_dueling=cfg.enable_dueling,
    ).to(target_dev)
    net.load_state_dict(saved["model_state"])
    return LoadedGRoutingPolicy(
        net,
        allow_rejection=bool(saved.get("allow_rejection", False)),
        deterministic=deterministic,
        order_mode=cfg.order_mode,
        order_seed=cfg.order_seed if order_seed is None else order_seed,
        use_lookahead=cfg.use_lookahead,
        enable_path_bw_features=cfg.enable_path_bw_features,
        use_local_graph=cfg.use_local_graph,
    )
