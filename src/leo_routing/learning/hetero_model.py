"""论文 v12 解耦双通路异构图 GNN（R3）、注意力对照（R2）与流级 Actor–Critic。

本模块严格对齐大纲第 IV-D 至 IV-F 节（式(29)–(32)）：
1. HeteroDualPathEncoder（R3）：显式解耦正向“同边共享”消息 m^share 与负向
   “端口异向争用”消息 m^port，支持 E5a 消息消融开关 ablate_share / ablate_port；
2. AttentionHeteroEncoder（R2）：使用不区分关系类型的统一缩放点积注意力汇聚；
3. HeteroFlowActorCritic：使用独立参数的 Critic 编码器对轮首全网图估值，
   使用共享参数 Actor 的加性注意力打分器（式(31)）与物理掩码 Softmax（式(32)）选路。
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
import torch
from torch import nn
from torch.distributions import Categorical

try:
    from . import r3_actor_infer as _r3_actor_infer
except ImportError:  # pragma: no cover - 未编译 C++ 扩展时自动回退 PyTorch 前向
    _r3_actor_infer = None


def has_cpp_r3_actor() -> bool:
    """返回当前环境是否已成功加载 C++17 R3 Actor 推理加速扩展。"""
    return _r3_actor_infer is not None

from .graph import (
    HETERO_DEMAND_DIM,
    HETERO_EDGE_DIM,
    HETERO_FLOW_DIM,
    HETERO_GLOBAL_DIM,
    HETERO_PATH_DIM,
    HETERO_PATH_EDGE_DIM,
    HETERO_TERMINAL_DIM,
    HeteroGraphInput,
)
from .peer_opp import CRITIC_BW_FLOW_DIM, PEER_OPP_DIM


PEER_OPP_PEER_COLS: tuple[int, ...] = (1, 2, 3, 4, 7, 11)


class PeerOppResidualHead(nn.Module):
    """零初始化的因果同伴机会成本残差打分头（linear + 无偏置 2 层 MLP）。

    设计约束：
    1. 全部层禁用偏置（bias=False），确保 KEEP/CANCEL 与填充槽位全零输入在任意训练阶段输出恒为 0.0；
    2. mlp[0] 保持 Kaiming 非零初始化，仅将输出层 linear.weight 与 mlp[2].weight 置零，
       从而加载旧 BC 检查点时第 0 步与基线 logits 严格逐位等价，同时首步反传即可破除零梯度对称性。
    """

    def __init__(self, in_dim: int = PEER_OPP_DIM, hidden_dim: int = 16, bw_prior_scale: float = 0.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.bw_prior_scale = float(bw_prior_scale)
        self.linear = nn.Linear(self.in_dim, 1, bias=False)
        hidden = nn.Linear(self.in_dim, hidden_dim, bias=False)
        nn.init.kaiming_normal_(hidden.weight, a=0.1, nonlinearity="leaky_relu")
        out = nn.Linear(hidden_dim, 1, bias=False)
        self.mlp = nn.Sequential(hidden, nn.LeakyReLU(0.1), out)
        self.reset_output_zero()

    def reset_output_zero(self) -> None:
        """将残差末层输出权重置零（可选在异构带宽模式下为带宽线性维度注入物理先验初值）。"""
        with torch.no_grad():
            self.linear.weight.zero_()
            self.mlp[2].weight.zero_()
            if self.bw_prior_scale != 0.0 and self.in_dim >= 10:
                # 所有线性权重保持完全可训练；仅为就绪增量 [0]、带宽满足比 [8] 与传输耗时惩罚 [9] 提供温和起点；
                # 当启用 13 维协同带宽升级特征 [12] 时同步赋予温和正向带宽升级先验
                s = float(self.bw_prior_scale)
                self.linear.weight[0, 0] = -0.3 * s
                self.linear.weight[0, 8] = 0.5 * s
                self.linear.weight[0, 9] = -1.0 * s
                if self.in_dim >= 13:
                    self.linear.weight[0, 12] = 0.8 * s

    def forward(self, peer_opp_features: torch.Tensor) -> torch.Tensor:
        return (self.linear(peer_opp_features) + self.mlp(peer_opp_features)).squeeze(-1)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """构造带 Kaiming 初始化的两层 LeakyReLU 投影网络，保持深层异构消息传递的梯度与信号幅值。

    索引 0 保持为首层 Linear，确保与旧版 10 维流特征检查点权重迁移逻辑兼容。
    """
    layer1 = nn.Linear(in_dim, hidden_dim)
    layer2 = nn.Linear(hidden_dim, out_dim)
    nn.init.kaiming_normal_(layer1.weight, a=0.1, nonlinearity="leaky_relu")
    nn.init.zeros_(layer1.bias)
    nn.init.kaiming_normal_(layer2.weight, a=0.1, nonlinearity="leaky_relu")
    nn.init.zeros_(layer2.bias)
    return nn.Sequential(
        layer1,
        nn.LeakyReLU(0.1),
        layer2,
    )


def _scatter_mean(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """按 index 对 values 做置换不变均值池化；空组返回全零向量。"""
    out = values.new_zeros((size, values.shape[-1]))
    if values.numel() == 0 or size == 0:
        return out
    counts = values.new_zeros((size, 1))
    out.index_add_(0, index, values)
    counts.index_add_(0, index, values.new_ones((index.shape[0], 1)))
    return out / counts.clamp_min(1.0)


def _scatter_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """按 index 对 values 做置换不变求和聚合；空组返回全零向量。"""
    out = values.new_zeros((size, values.shape[-1]))
    if values.numel() == 0 or size == 0:
        return out
    out.index_add_(0, index, values)
    return out


def _scatter_max(
    values: torch.Tensor, index: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 index 对 values 做置换不变逐通道极大值归约；空组严格归零，兼容 FP32 与 BF16。"""
    is_1d = values.ndim == 1
    vals = values.unsqueeze(-1) if is_1d else values
    feat_dim = vals.shape[-1]
    counts = vals.new_zeros((size, 1))
    if vals.numel() == 0 or size == 0:
        empty = vals.new_zeros((size, feat_dim))
        return (empty.squeeze(-1) if is_1d else empty), counts
    counts.index_add_(0, index, vals.new_ones((index.shape[0], 1)))
    # 全部最大值比较与 Softmax 归一化在 FP32 中执行，避免 BF16 下界或梯度截断失真
    v32 = vals.float()
    fill_val = v32.detach().amin() - v32.detach().abs().amax() - 1.0
    out = v32.new_full((size, feat_dim), fill_val)
    out.scatter_reduce_(
        0,
        index.unsqueeze(-1).expand(-1, feat_dim),
        v32,
        reduce="amax",
        include_self=True,
    )
    out = torch.where(counts > 0.5, out, v32.new_zeros(())).to(vals.dtype)
    return (out.squeeze(-1) if is_1d else out), counts


def _scatter_softmax_pool(
    values: torch.Tensor, logits: torch.Tensor, index: torch.Tensor, size: int
) -> torch.Tensor:
    """按 index 对特征执行分组局部 Softmax 加权池化，空组严格返回全零。"""
    out = values.new_zeros((size, values.shape[-1]))
    if values.numel() == 0 or size == 0:
        return out
    v32 = values.float()
    s32 = logits.float()
    max_s, _ = _scatter_max(s32, index, size)
    weights = torch.exp((s32 - max_s[index]).clamp(min=-60.0, max=0.0)).unsqueeze(-1)
    num = v32.new_zeros((size, v32.shape[-1]))
    denom = v32.new_zeros((size, 1))
    num.index_add_(0, index, v32 * weights)
    denom.index_add_(0, index, weights)
    return (num / denom.clamp_min(1e-12)).to(values.dtype)


class _ExtremumAttnResidualPool(nn.Module):
    """均值 + 逐通道极值残差 + 可学习注意力残差池化（P0-2）。

    在严格保持置换不变与局部/全图代数等价性的前提下：
    1. 单元素组自动退化为精确均值，兼容历史单跳解析特性与旧检查点零残差迁移；
    2. 多元素组同时保留“最优通道极值（如最短备路/瓶颈跳）”与“可学习重点成员注意力权重”，
       防止大量平庸元素在简单均值池化下稀释关键结构信号。
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attn_score = nn.Linear(hidden_dim, 1, bias=False)
        l1 = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        l2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.kaiming_normal_(self.attn_score.weight, a=0.1, nonlinearity="leaky_relu")
        nn.init.kaiming_normal_(l1.weight, a=0.1, nonlinearity="leaky_relu")
        nn.init.kaiming_normal_(l2.weight, a=0.1, nonlinearity="leaky_relu")
        with torch.no_grad():
            l2.weight.mul_(0.2)
        self.res_proj = nn.Sequential(l1, nn.LeakyReLU(0.1), l2)

    def forward(
        self, values: torch.Tensor, index: torch.Tensor, size: int
    ) -> torch.Tensor:
        if values.numel() == 0 or size == 0:
            return values.new_zeros((size, self.hidden_dim))
        mean_out = _scatter_mean(values, index, size)
        max_out, counts = _scatter_max(values, index, size)
        if not bool((counts > 1.5).any()):
            return mean_out
        multi_mask = (counts > 1.5).to(values.dtype)
        attn_out = _scatter_softmax_pool(
            values, self.attn_score(values).squeeze(-1), index, size
        )
        delta = torch.cat(
            [(max_out - mean_out) * multi_mask, (attn_out - mean_out) * multi_mask],
            dim=-1,
        )
        return mean_out + self.res_proj(delta) * multi_mask


def _distinct_port_competitor_counts(
    d_flow: torch.Tensor,
    d_edge: torch.Tensor,
    edge_terms: torch.Tensor,
    num_flows: int,
    num_terms: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """按不同业务流且跨物理边两端点严格去重，计算每个 (flow, edge) 需求面临的独立异向竞争流数量。

    注意：此计数刻画当前快照下的潜在候选竞争流基数 n^port_{f,e}，
    与 m^port 均值聚合的分母（有效 φ_c 消息条目数，同一流多异向边或跨两端点会重复出现）严格区分。
    """
    num_demands = d_flow.shape[0]
    out = d_flow.new_zeros((num_demands, 1), dtype=dtype)
    if num_demands == 0 or num_flows <= 1 or num_terms == 0:
        return out

    dev = d_flow.device
    u_base = torch.arange(num_demands, device=dev, dtype=torch.long)
    u_both = torch.cat([u_base, u_base], dim=0)
    f_both = torch.cat([d_flow, d_flow], dim=0)
    e_both = torch.cat([d_edge, d_edge], dim=0)
    t_both = torch.cat([edge_terms[d_edge, 0], edge_terms[d_edge, 1]], dim=0)

    order = torch.argsort(t_both)
    t_sorted = t_both[order]
    u_sorted = u_both[order]
    f_sorted = f_both[order]
    e_sorted = e_both[order]

    _, group_counts = torch.unique_consecutive(t_sorted, return_counts=True)
    ends = group_counts.cumsum(0)
    starts = ends - group_counts
    multi_mask = group_counts >= 2
    if not bool(multi_mask.any()):
        return out

    m_starts = starts[multi_mask]
    m_counts = group_counts[multi_mask]
    pair_sizes = m_counts * m_counts
    total_pairs = int(pair_sizes.sum().item())
    if total_pairs == 0:
        return out

    # 向量化枚举各终端组内有序对，仅构造规模 sum_t d_t^2 的组内稀疏配对，不生成全图稠密矩阵
    g_rep = torch.repeat_interleave(
        torch.arange(m_counts.shape[0], device=dev, dtype=torch.long), pair_sizes
    )
    pair_offsets = pair_sizes.cumsum(0) - pair_sizes
    local_linear = torch.arange(total_pairs, device=dev, dtype=torch.long) - pair_offsets[g_rep]
    cnt_rep = m_counts[g_rep]
    start_rep = m_starts[g_rep]
    idx_dst = start_rep + torch.div(local_linear, cnt_rep, rounding_mode="floor")
    idx_src = start_rep + (local_linear % cnt_rep)

    valid = (e_sorted[idx_dst] != e_sorted[idx_src]) & (f_sorted[idx_dst] != f_sorted[idx_src])
    if not bool(valid.any()):
        return out

    u_dst = u_sorted[idx_dst[valid]].to(torch.int64)
    f_src = f_sorted[idx_src[valid]].to(torch.int64)
    # 64 位复合键 (demand_idx, competitor_flow_idx) 一次性完成同端多异向边与跨 t0/t1 两端点的去重
    keys = u_dst * int(num_flows) + f_src
    uniq = torch.unique(keys)
    u_uniq = torch.div(uniq, int(num_flows), rounding_mode="floor")
    out.index_add_(0, u_uniq, torch.ones((u_uniq.shape[0], 1), device=dev, dtype=dtype))
    return out


class HeteroDualPathEncoder(nn.Module):
    """R3 解耦双通路异构图消息传递编码器（对应大纲式(29)–(30)及 P0-2 池化升级）。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        ablate_share: bool = False,
        ablate_port: bool = False,
        enable_alt_pool: bool = True,
        enable_bottleneck_pool: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablate_share = ablate_share
        self.ablate_port = ablate_port
        self.enable_alt_pool = enable_alt_pool
        self.enable_bottleneck_pool = enable_bottleneck_pool

        self.path_init = _mlp(HETERO_PATH_DIM, hidden_dim, hidden_dim)
        self.edge_init = _mlp(HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        # 式(30) 第 1 行：phi_f([x_f; Pool h^(0)_{fP}])
        self.phi_f = _mlp(HETERO_FLOW_DIM + hidden_dim, hidden_dim, hidden_dim)
        # 式(30) 第 2 行：候选路径关联需求编码 phi_z 与流—边持有/绕行关系编码 phi_d
        self.phi_z = _mlp(
            2 * hidden_dim + HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM,
            hidden_dim,
            hidden_dim,
        )
        self.phi_d = _mlp(
            hidden_dim + HETERO_EDGE_DIM + HETERO_DEMAND_DIM,
            hidden_dim,
            hidden_dim,
        )
        # 式(29) 双通路消息编码器：phi_s（同边共享）与 phi_c（异向端口争用）
        self.phi_s = _mlp(hidden_dim + HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        self.phi_c = _mlp(
            hidden_dim + HETERO_EDGE_DIM + HETERO_TERMINAL_DIM,
            hidden_dim,
            hidden_dim,
        )
        # 式(30) 第 3 行：phi_r([x_e; m^share; m^port; log1p(n^share); log1p(n^port)])
        # 尾部 2 维对数计数与对应消息绑定消融，便于兼顾均值语义与竞争规模并兼容历史检查点补零迁移
        self.phi_r = _mlp(HETERO_EDGE_DIM + 2 * hidden_dim + 2, hidden_dim, hidden_dim)
        self.phi_p = _mlp(3 * hidden_dim, hidden_dim, hidden_dim)

        # P0-2 极值 + 注意力残差池化模块（分管候选替代池与路径瓶颈跳聚合）
        self.flow_pool_ext = _ExtremumAttnResidualPool(hidden_dim)
        self.demand_pool_ext = _ExtremumAttnResidualPool(hidden_dim)
        self.hop_pool_ext = _ExtremumAttnResidualPool(hidden_dim)

        # 各级特征层归一化（LayerNorm），防止深层异构聚合导致激活尺度膨胀与打分头饱和
        self.norm_path_init = nn.LayerNorm(hidden_dim)
        self.norm_edge_init = nn.LayerNorm(hidden_dim)
        self.norm_flow = nn.LayerNorm(hidden_dim)
        self.norm_demand = nn.LayerNorm(hidden_dim)
        self.norm_edge_ctx = nn.LayerNorm(hidden_dim)
        self.norm_path = nn.LayerNorm(hidden_dim)

    def encode_with_demand_ctx(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行式(30)→式(29)→式(30)前向传递，返回 (h_flow, h_path, h_edge, demand_edge_ctx, x_demand)。"""
        device = self.path_init[0].weight.device
        x_flow = graph.flow_features.to(device)
        x_path = graph.path_features.to(device)
        x_edge = graph.edge_features.to(device)
        x_term = graph.terminal_features.to(device)
        num_flows = x_flow.shape[0]
        num_paths = x_path.shape[0]
        num_edges = x_edge.shape[0]
        num_terms = x_term.shape[0]

        h_edge = (
            self.norm_edge_init(self.edge_init(x_edge))
            if num_edges > 0
            else x_edge.new_zeros((0, self.hidden_dim))
        )
        if num_flows == 0:
            return (
                x_flow.new_zeros((0, self.hidden_dim)),
                x_path.new_zeros((0, self.hidden_dim)),
                h_edge,
                x_flow.new_zeros((0, self.hidden_dim)),
                x_flow.new_zeros((0, HETERO_DEMAND_DIM)),
            )

        h0_path = (
            self.norm_path_init(self.path_init(x_path))
            if num_paths > 0
            else x_path.new_zeros((0, self.hidden_dim))
        )
        owner_flow = graph.path_owner_flow.to(device)

        # 1) 式(30)第 1 行：流汇聚自身可行候选池，生成备路上下文向量 h_f（过滤非法死路并启用极值/注意力聚合）
        legacy_obs = bool(getattr(graph, "legacy_observability", False))
        flow_pool_fn = self.flow_pool_ext if self.enable_alt_pool else _scatter_mean
        if num_paths > 0 and not legacy_obs and x_path.shape[1] >= HETERO_PATH_DIM:
            feas_mask = x_path[:, 14] > 0.5
            if bool(feas_mask.any()):
                pooled_init_paths = flow_pool_fn(
                    h0_path[feas_mask], owner_flow[feas_mask], num_flows
                )
            else:
                pooled_init_paths = x_flow.new_zeros((num_flows, self.hidden_dim))
        else:
            pooled_init_paths = flow_pool_fn(h0_path, owner_flow, num_flows)
        h_flow = self.norm_flow(self.phi_f(torch.cat([x_flow, pooled_init_paths], dim=-1)))

        d_flow = graph.demand_flow_idx.to(device)
        d_edge = graph.demand_edge_idx.to(device)
        num_demands = d_flow.shape[0]
        if num_demands == 0:
            empty_ctx = x_flow.new_zeros((0, self.hidden_dim))
            empty_dem = x_flow.new_zeros((0, HETERO_DEMAND_DIM))
            if num_paths == 0:
                return (
                    h_flow,
                    x_path.new_zeros((0, self.hidden_dim)),
                    h_edge,
                    empty_ctx,
                    empty_dem,
                )
            pooled_path_ctx = x_path.new_zeros((num_paths, self.hidden_dim))
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
            return h_flow, h_path, h_edge, empty_ctx, empty_dem

        edge_terms = graph.edge_terminal_idx.to(device)
        has_pe = num_paths > 0 and graph.pe_path_idx.numel() > 0

        # 2) 式(30)第 2 行：只要存在 (flow, edge) 需求，即使 num_paths == 0（纯 KEEP/CANCEL）也完整执行双通路消息传递
        if has_pe:
            pe_path = graph.pe_path_idx.to(device)
            pe_edge = graph.pe_edge_idx.to(device)
            pe_demand = graph.pe_demand_idx.to(device)
            pe_feat = graph.pe_features.to(device)
            pe_flow = owner_flow[pe_path]
            z_inputs = torch.cat(
                [h0_path[pe_path], h_flow[pe_flow], x_edge[pe_edge], pe_feat],
                dim=-1,
            )
            demand_pool_fn = self.demand_pool_ext if self.enable_alt_pool else _scatter_mean
            z_cand = demand_pool_fn(self.phi_z(z_inputs), pe_demand, num_demands)
        else:
            pe_path = None
            pe_demand = None
            z_cand = x_flow.new_zeros((num_demands, self.hidden_dim))

        raw_demand_feat = getattr(graph, "demand_features", None)
        x_demand = (
            raw_demand_feat.to(device)
            if raw_demand_feat is not None
            else x_flow.new_zeros((num_demands, HETERO_DEMAND_DIM))
        )
        z_rel = self.phi_d(torch.cat([h_flow[d_flow], x_edge[d_edge], x_demand], dim=-1))
        z_demand = self.norm_demand(z_cand + z_rel)

        # 3a) 式(29)第 1 行：同边共享通路 m^share_{f,e}（排除自身 g != f，并按共享邻居数归一化）
        # graph.py 中 demand 已按 (flow_idx, edge_idx) 去重，故 edge_counts[d_edge] - 1 即独立共享流数 n^share
        if self.ablate_share:
            m_share = z_demand.new_zeros((num_demands, self.hidden_dim))
            log_n_share = z_demand.new_zeros((num_demands, 1))
        else:
            s_msg = self.phi_s(torch.cat([z_demand, x_edge[d_edge]], dim=-1))
            edge_share_sum = _scatter_sum(s_msg, d_edge, num_edges)
            edge_counts = z_demand.new_zeros((num_edges, 1))
            edge_counts.index_add_(0, d_edge, z_demand.new_ones((num_demands, 1)))
            other_share_cnt = edge_counts[d_edge] - 1.0
            has_share = (edge_counts[d_edge] > 1.5).to(z_demand.dtype)
            m_share = (edge_share_sum[d_edge] - s_msg) / other_share_cnt.clamp_min(1.0)
            # 仅单流经过该边时严格置零，避免浮点减法残留微小误差。
            m_share = m_share * has_share
            n_share = (other_share_cnt * has_share).clamp_min(0.0)
            log_n_share = torch.log1p(n_share)

        # 3b) 式(29)第 2 行：异向端口争用通路 m^port_{f,e}
        # 物理边按 0 <= i < j 规范存储，edge_terms[:, 0] 与 edge_terms[:, 1] 仅是下标顺序。
        # 为保证对卫星编号重排严格不变，必须将每条需求的两端展开为长度 2U 的统一终端关联表，
        # 跨两端点统一按终端聚合，再按 (edge, side) 与 (flow, terminal) 做容斥扣除自身与同流。
        # 消息均值分母保留 total_port_cnt（有效 φ_c 消息条目数），独立竞争流计数 n^port 另行跨边、跨端按流去重。
        if self.ablate_port or num_terms == 0:
            m_port = z_demand.new_zeros((num_demands, self.hidden_dim))
            log_n_port = z_demand.new_zeros((num_demands, 1))
        else:
            t0 = edge_terms[d_edge, 0]
            t1 = edge_terms[d_edge, 1]
            t_both = torch.cat([t0, t1], dim=0)
            f_both = torch.cat([d_flow, d_flow], dim=0)
            e_both = torch.cat([d_edge, d_edge], dim=0)
            # 同一条边的两端对应不同终端特征 x_term[t]，必须按 (edge, side) 区分扣除，
            # 避免将边 e 在另一端点的 phi_c 消息误计入本端的同边扣除项。
            es_idx = torch.cat([d_edge * 2, d_edge * 2 + 1], dim=0)
            z_both = torch.cat([z_demand, z_demand], dim=0)

            c_both = self.phi_c(
                torch.cat([z_both, x_edge[e_both], x_term[t_both]], dim=-1)
            )
            ones_both = c_both.new_ones((2 * num_demands, 1))

            term_sum = _scatter_sum(c_both, t_both, num_terms)
            term_cnt = _scatter_sum(ones_both, t_both, num_terms)

            es_sum = _scatter_sum(c_both, es_idx, 2 * num_edges)
            es_cnt = _scatter_sum(ones_both, es_idx, 2 * num_edges)

            # 仅对实际出现的 (flow, terminal) 稀疏键做聚合，避免构造 num_flows * num_terms 稠密张量引发千星合批显存暴涨；
            # 若上游已预计算跨 epoch 不变的 (ft_inv_idx, num_ft_groups)，直接复用并按两端展开，跳过重复 torch.unique。
            cached_ft_inv = getattr(graph, "ft_inv_idx", None)
            cached_num_ft = getattr(graph, "num_ft_groups", None)
            if cached_ft_inv is not None and cached_num_ft is not None:
                ft_inv_pair = cached_ft_inv.to(device)
                inv_ft = torch.cat([ft_inv_pair[:, 0], ft_inv_pair[:, 1]], dim=0)
                num_ft_groups = int(cached_num_ft)
            else:
                ft_idx = f_both * num_terms + t_both
                uniq_ft, inv_ft = torch.unique(ft_idx, return_inverse=True)
                num_ft_groups = int(uniq_ft.shape[0])
            ft_sum_sparse = _scatter_sum(c_both, inv_ft, num_ft_groups)
            ft_cnt_sparse = _scatter_sum(ones_both, inv_ft, num_ft_groups)

            # 容斥原理：sum_{e'!=e, g!=f} = sum_term - sum_{edge,side}(e,s) - sum_{flow,term}(f,t) + self(f,e,s)
            # 因 Edge 强制 i < j，单条边两端终端严格不同，故 (f, e) 在同一终端至多出现一次。
            inc_msg = term_sum[t_both] - es_sum[es_idx] - ft_sum_sparse[inv_ft] + c_both
            inc_cnt = term_cnt[t_both] - es_cnt[es_idx] - ft_cnt_sparse[inv_ft] + 1.0
            inc_msg = inc_msg * (inc_cnt > 0.5).to(inc_msg.dtype)
            total_port_msg = inc_msg[:num_demands] + inc_msg[num_demands:]
            total_port_cnt = inc_cnt[:num_demands] + inc_cnt[num_demands:]
            m_port = (total_port_msg / total_port_cnt.clamp_min(1.0)) * (
                total_port_cnt > 0.5
            ).to(inc_msg.dtype)
            cached_n_port = getattr(graph, "port_competitor_counts", None)
            if cached_n_port is not None:
                n_port = cached_n_port.to(device=device, dtype=z_demand.dtype)
            else:
                n_port = _distinct_port_competitor_counts(
                    d_flow, d_edge, edge_terms, num_flows, num_terms, dtype=z_demand.dtype
                )
            log_n_port = torch.log1p(n_port)

        # 4) 在需求表上一次性计算带竞争消息的边上下文（同时供路径回融与在服/在建持有动作上下文复用）
        demand_edge_ctx = self.norm_edge_ctx(
            self.phi_r(
                torch.cat(
                    [
                        x_edge[d_edge],
                        m_share,
                        m_port,
                        log_n_share,
                        log_n_port,
                    ],
                    dim=-1,
                )
            )
        )
        if num_paths == 0:
            h_path = x_path.new_zeros((0, self.hidden_dim))
        elif not has_pe:
            pooled_path_ctx = x_path.new_zeros((num_paths, self.hidden_dim))
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
        else:
            assert pe_path is not None and pe_demand is not None
            edge_ctx = demand_edge_ctx[pe_demand]
            hop_pool_fn = self.hop_pool_ext if self.enable_bottleneck_pool else _scatter_mean
            pooled_path_ctx = hop_pool_fn(edge_ctx, pe_path, num_paths)
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
        return h_flow, h_path, h_edge, demand_edge_ctx, x_demand

    def encode(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行式(30)→式(29)→式(30)前向传递，返回 (h_flow, h_path, h_edge)。"""
        h_flow, h_path, h_edge, _, _ = self.encode_with_demand_ctx(graph)
        return h_flow, h_path, h_edge


class AttentionHeteroEncoder(nn.Module):
    """R2 无关系类型注意力图对照编码器：将共享与争用消息混入单一注意力聚合池。"""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.path_init = _mlp(HETERO_PATH_DIM, hidden_dim, hidden_dim)
        self.edge_init = _mlp(HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        self.phi_f = _mlp(HETERO_FLOW_DIM + hidden_dim, hidden_dim, hidden_dim)
        self.phi_z = _mlp(
            2 * hidden_dim + HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM,
            hidden_dim,
            hidden_dim,
        )
        self.phi_d = _mlp(
            hidden_dim + HETERO_EDGE_DIM + HETERO_DEMAND_DIM,
            hidden_dim,
            hidden_dim,
        )
        self.q_proj = nn.Linear(hidden_dim + HETERO_EDGE_DIM, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim + HETERO_EDGE_DIM, hidden_dim)
        self.v_proj = _mlp(hidden_dim + HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        self.phi_r = _mlp(HETERO_EDGE_DIM + hidden_dim, hidden_dim, hidden_dim)
        self.phi_p = _mlp(3 * hidden_dim, hidden_dim, hidden_dim)
        self.norm_path_init = nn.LayerNorm(hidden_dim)
        self.norm_edge_init = nn.LayerNorm(hidden_dim)
        self.norm_flow = nn.LayerNorm(hidden_dim)
        self.norm_demand = nn.LayerNorm(hidden_dim)
        self.norm_edge_ctx = nn.LayerNorm(hidden_dim)
        self.norm_path = nn.LayerNorm(hidden_dim)

    def encode_with_demand_ctx(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行 R2 注意力消息传递，同时返回需求表边上下文与需求关系特征供统一动作头复用。"""
        device = self.path_init[0].weight.device
        x_flow = graph.flow_features.to(device)
        x_path = graph.path_features.to(device)
        x_edge = graph.edge_features.to(device)
        num_flows = x_flow.shape[0]
        num_paths = x_path.shape[0]
        num_edges = x_edge.shape[0]

        h_edge = (
            self.norm_edge_init(self.edge_init(x_edge))
            if num_edges > 0
            else x_edge.new_zeros((0, self.hidden_dim))
        )
        if num_flows == 0:
            return (
                x_flow.new_zeros((0, self.hidden_dim)),
                x_path.new_zeros((0, self.hidden_dim)),
                h_edge,
                x_flow.new_zeros((0, self.hidden_dim)),
                x_flow.new_zeros((0, HETERO_DEMAND_DIM)),
            )

        h0_path = (
            self.norm_path_init(self.path_init(x_path))
            if num_paths > 0
            else x_path.new_zeros((0, self.hidden_dim))
        )
        owner_flow = graph.path_owner_flow.to(device)
        legacy_obs = bool(getattr(graph, "legacy_observability", False))
        if num_paths > 0 and not legacy_obs and x_path.shape[1] >= HETERO_PATH_DIM:
            feas_mask = x_path[:, 14] > 0.5
            if bool(feas_mask.any()):
                pooled_init = _scatter_mean(
                    h0_path[feas_mask], owner_flow[feas_mask], num_flows
                )
            else:
                pooled_init = x_flow.new_zeros((num_flows, self.hidden_dim))
        else:
            pooled_init = _scatter_mean(h0_path, owner_flow, num_flows)
        h_flow = self.norm_flow(self.phi_f(torch.cat([x_flow, pooled_init], dim=-1)))

        d_flow = graph.demand_flow_idx.to(device)
        d_edge = graph.demand_edge_idx.to(device)
        num_demands = d_flow.shape[0]
        if num_demands == 0:
            empty_ctx = x_flow.new_zeros((0, self.hidden_dim))
            empty_dem = x_flow.new_zeros((0, HETERO_DEMAND_DIM))
            if num_paths == 0:
                return (
                    h_flow,
                    x_path.new_zeros((0, self.hidden_dim)),
                    h_edge,
                    empty_ctx,
                    empty_dem,
                )
            pooled_path_ctx = x_path.new_zeros((num_paths, self.hidden_dim))
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
            return h_flow, h_path, h_edge, empty_ctx, empty_dem

        edge_terms = graph.edge_terminal_idx.to(device)
        has_pe = num_paths > 0 and graph.pe_path_idx.numel() > 0
        if has_pe:
            pe_path = graph.pe_path_idx.to(device)
            pe_edge = graph.pe_edge_idx.to(device)
            pe_demand = graph.pe_demand_idx.to(device)
            pe_feat = graph.pe_features.to(device)
            z_inputs = torch.cat(
                [h0_path[pe_path], h_flow[owner_flow[pe_path]], x_edge[pe_edge], pe_feat],
                dim=-1,
            )
            z_cand = _scatter_mean(self.phi_z(z_inputs), pe_demand, num_demands)
        else:
            pe_path = None
            pe_demand = None
            z_cand = x_flow.new_zeros((num_demands, self.hidden_dim))

        raw_demand_feat = getattr(graph, "demand_features", None)
        x_demand = (
            raw_demand_feat.to(device)
            if raw_demand_feat is not None
            else x_flow.new_zeros((num_demands, HETERO_DEMAND_DIM))
        )
        z_rel = self.phi_d(torch.cat([h_flow[d_flow], x_edge[d_edge], x_demand], dim=-1))
        z_demand = self.norm_demand(z_cand + z_rel)

        # 不区分同边共享或异向争用：同一边或共用任一终端的所有其他流均视为无类型注意力邻居。
        kv_in = torch.cat([z_demand, x_edge[d_edge]], dim=-1)
        queries = self.q_proj(kv_in)
        keys = self.k_proj(kv_in)
        values = self.v_proj(kv_in)

        edge_t_recv = edge_terms[d_edge]  # (U, 2)
        same_edge = d_edge[:, None] == d_edge[None, :]
        share_t = (
            (edge_t_recv[:, 0:1] == edge_t_recv[None, :, 0])
            | (edge_t_recv[:, 0:1] == edge_t_recv[None, :, 1])
            | (edge_t_recv[:, 1:2] == edge_t_recv[None, :, 0])
            | (edge_t_recv[:, 1:2] == edge_t_recv[None, :, 1])
        )
        diff_flow = d_flow[:, None] != d_flow[None, :]
        adj_mask = (same_edge | share_t) & diff_flow

        scores = (queries @ keys.T) / math.sqrt(self.hidden_dim)
        has_nbr = adj_mask.any(dim=1, keepdim=True)
        masked_scores = scores.masked_fill(~adj_mask, -1e9)
        attn = torch.softmax(masked_scores, dim=-1) * has_nbr.to(scores.dtype)
        m_attn = attn @ values

        demand_edge_ctx = self.norm_edge_ctx(
            self.phi_r(torch.cat([x_edge[d_edge], m_attn], dim=-1))
        )
        if num_paths == 0:
            h_path = x_path.new_zeros((0, self.hidden_dim))
        elif not has_pe:
            pooled_path_ctx = x_path.new_zeros((num_paths, self.hidden_dim))
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
        else:
            assert pe_path is not None and pe_demand is not None
            edge_ctx = demand_edge_ctx[pe_demand]
            pooled_path_ctx = _scatter_mean(edge_ctx, pe_path, num_paths)
            h_path = self.norm_path(
                h0_path
                + self.phi_p(
                    torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
                )
            )
        return h_flow, h_path, h_edge, demand_edge_ctx, x_demand

    def encode(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_flow, h_path, h_edge, _, _ = self.encode_with_demand_ctx(graph)
        return h_flow, h_path, h_edge


def _pool_held_demand_ctx(
    demand_edge_ctx: torch.Tensor,
    d_flow: torch.Tensor,
    mask: torch.Tensor,
    num_flows: int,
    hidden_dim: int,
) -> torch.Tensor:
    """汇总各流正在持有物理边（service_path 或 target_path）上的跨流竞争上下文，空组严格返回全零。"""
    if demand_edge_ctx.numel() == 0 or not bool(mask.any()) or num_flows == 0:
        return demand_edge_ctx.new_zeros((num_flows, hidden_dim))
    sel_ctx = demand_edge_ctx[mask]
    sel_flow = d_flow[mask]
    mean_ctx = _scatter_mean(sel_ctx, sel_flow, num_flows)
    max_ctx, counts = _scatter_max(sel_ctx, sel_flow, num_flows)
    has_any = (counts > 0.5).to(demand_edge_ctx.dtype)
    return 0.5 * (mean_ctx + max_ctx) * has_any


def _value_readout(head, features, fp32):
    """保留隐藏层的混合精度，在加入稳态大偏置之前切回单精度，避免小幅价值变化被舍入。"""
    if not fp32:
        return head(features)
    for index in range(len(head) - 1):
        features = head[index](features)
    # AMP 下参数仍是单精度。三条分支都输出 FP32，后面的逐流相加和分图求和沿用该类型。
    with torch.autocast(device_type=features.device.type, enabled=False):
        return head[-1](features.float())


def _eval_critic_values(
    model: nn.Module,
    bg: HeteroGraphInput,
    fgid: torch.Tensor,
    egid: torch.Tensor,
    n_sub: int,
) -> torch.Tensor:
    """统一计算单图或合批超图的集中式 Critic 价值，可选叠加流级加性竞争感知读出（P0-3）。"""
    c_flow, c_path, c_edge, demand_edge_ctx, _ = (
        model.critic_encoder.encode_with_demand_ctx(bg)
    )
    device = model.critic_head[0].weight.device
    fgid_dev = fgid.to(device)
    egid_dev = egid.to(device)
    flow_pool = _scatter_mean(c_flow, fgid_dev, n_sub)
    edge_pool = _scatter_mean(c_edge, egid_dev, n_sub)
    global_feat = bg.global_features.to(device)
    if global_feat.ndim == 1:
        global_feat = global_feat.unsqueeze(0)
    fp32 = getattr(model, "critic_readout_fp32", False)
    v_base = _value_readout(
        model.critic_head, torch.cat([flow_pool, edge_pool, global_feat], dim=-1), fp32
    ).squeeze(-1)
    if not getattr(model, "enable_critic_comp_readout", False):
        return v_base

    num_flows = c_flow.shape[0]
    if num_flows == 0:
        return v_base

    # 1) 单流自身状态估值：体现多流并发规模的广延可加性，避免全图均值池化抹平流数尺度
    v_flow = _value_readout(model.critic_flow_self_head, c_flow, fp32)
    # 1b) 可选：叠加流级真实瓶颈带宽与实际剩余传输耗时读出，消除 Critic 在异构链路上的盲视
    bw_head = getattr(model, "critic_bw_flow_head", None)
    bw_feats = getattr(bg, "critic_bw_flow_features", None)
    if bw_head is not None and bw_feats is not None:
        v_flow = v_flow + _value_readout(bw_head, bw_feats.to(device), fp32)

    # 2) 流内可行候选路径竞争表征：仅保留存在物理可行备路的流，其余置零防止背景流稀释
    if c_path.shape[0] > 0:
        owner = bg.path_owner_flow.to(device)
        x_path = bg.path_features.to(device)
        legacy_obs = bool(getattr(bg, "legacy_observability", False))
        if not legacy_obs and x_path.shape[1] >= HETERO_PATH_DIM:
            feas_mask = x_path[:, 14] > 0.5
            c_path_sel = c_path[feas_mask]
            owner_sel = owner[feas_mask]
        else:
            c_path_sel = c_path
            owner_sel = owner
        if owner_sel.numel() > 0:
            has_path = c_flow.new_zeros((num_flows, 1))
            has_path.index_fill_(0, owner_sel, 1.0)
            c_flow_path = (
                model.critic_path_norm(_scatter_mean(c_path_sel, owner_sel, num_flows))
                * has_path
            )
        else:
            c_flow_path = c_flow.new_zeros((num_flows, model.hidden_dim))
    else:
        c_flow_path = c_flow.new_zeros((num_flows, model.hidden_dim))

    # 3) 流内边需求共享与端口争用表征：覆盖在服/在建资源占用与终端竞争强度
    if demand_edge_ctx.shape[0] > 0:
        d_flow = bg.demand_flow_idx.to(device)
        has_dem = c_flow.new_zeros((num_flows, 1))
        has_dem.index_fill_(0, d_flow, 1.0)
        c_flow_dem = (
            model.critic_dem_norm(_scatter_mean(demand_edge_ctx, d_flow, num_flows))
            * has_dem
        )
    else:
        c_flow_dem = c_flow.new_zeros((num_flows, model.hidden_dim))

    # 4) 叠加流级竞争残差并按所属子图求和，构成广延可加的集中式价值估计
    v_flow = v_flow + _value_readout(
        model.critic_flow_comp_head, torch.cat([c_flow_path, c_flow_dem], dim=-1), fp32
    )
    v_sum = _scatter_sum(v_flow, fgid_dev, n_sub).squeeze(-1)
    return v_base + v_sum


class HeteroFlowActorCritic(nn.Module):
    """基于异构图编码器的流级参数共享 Actor 与独立集中式 Critic。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        arch: str = "r3_hetero",
        ablate_share: bool = False,
        ablate_port: bool = False,
        enable_alt_pool: bool = True,
        enable_bottleneck_pool: bool = True,
        enable_unified_head: bool = True,
        enable_critic_comp_readout: bool = True,
        enable_peer_opp_head: bool = False,
        peer_opp_dim: int = PEER_OPP_DIM,
        center_expiring_peer_opp: bool = False,
        enable_hierarchical_head: bool = False,
        hier_route_bias_init: Sequence[float] = (-3.5, 1.5, 2.0, -2.5),
        enable_critic_bw_head: bool = False,
        peer_opp_bw_prior_scale: float = 0.0,
        ablate_peer_opp_peer_cols: bool = False,
        ablate_peer_wait: bool = False,
    ):
        super().__init__()
        if arch not in ("r3_hetero", "r2_attention"):
            raise ValueError(f"未知异构图编码器架构：{arch}")
        if hidden_dim < 1:
            raise ValueError("hidden_dim 必须为正整数")
        self.arch = arch
        self.hidden_dim = hidden_dim
        self.ablate_share = ablate_share
        self.ablate_port = ablate_port
        self.enable_alt_pool = enable_alt_pool
        self.enable_bottleneck_pool = enable_bottleneck_pool
        self.enable_unified_head = enable_unified_head
        self.enable_critic_comp_readout = enable_critic_comp_readout
        self.enable_peer_opp_head = bool(enable_peer_opp_head)
        self.peer_opp_dim = int(peer_opp_dim)
        self.center_expiring_peer_opp = bool(center_expiring_peer_opp)
        self.enable_hierarchical_head = bool(enable_hierarchical_head)
        self.enable_critic_bw_head = bool(enable_critic_bw_head)
        self.peer_opp_bw_prior_scale = float(peer_opp_bw_prior_scale)
        self.ablate_peer_opp_peer_cols = bool(ablate_peer_opp_peer_cols)
        self.ablate_peer_wait = bool(ablate_peer_wait)

        if arch == "r3_hetero":
            self.actor_encoder = HeteroDualPathEncoder(
                hidden_dim,
                ablate_share=ablate_share,
                ablate_port=ablate_port,
                enable_alt_pool=enable_alt_pool,
                enable_bottleneck_pool=enable_bottleneck_pool,
            )
            self.critic_encoder = HeteroDualPathEncoder(
                hidden_dim,
                ablate_share=ablate_share,
                ablate_port=ablate_port,
                enable_alt_pool=enable_alt_pool,
                enable_bottleneck_pool=enable_bottleneck_pool,
            )
        else:
            self.actor_encoder = AttentionHeteroEncoder(hidden_dim)
            self.critic_encoder = AttentionHeteroEncoder(hidden_dim)

        # 式(31) 候选路径加性注意力打分头（先归一化 h_flow / h_path 与 tanh 前输入，防止打分饱和）
        self.actor_flow_norm = nn.LayerNorm(hidden_dim)
        self.actor_path_norm = nn.LayerNorm(hidden_dim)
        self.actor_u_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.actor_w_flow = nn.Linear(hidden_dim, hidden_dim)
        self.actor_w_path = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.actor_score = nn.Linear(hidden_dim, 1, bias=False)
        # 保持现状 (KEEP) 与取消在建目标 (CANCEL) 的基础头，以及 P0-2 竞争感知统一协同分支
        self.actor_keep_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.1), nn.Linear(hidden_dim, 1)
        )
        self.actor_cancel_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.1), nn.Linear(hidden_dim, 1)
        )
        self.actor_post_cand_pool = _ExtremumAttnResidualPool(hidden_dim)
        self.actor_keep_act_proj = _mlp(4 * hidden_dim, hidden_dim, hidden_dim)
        self.actor_keep_act_norm = nn.LayerNorm(hidden_dim)
        self.actor_keep_ctx_head = _mlp(3 * hidden_dim, hidden_dim, 1)
        self.actor_keep_uni_scale = nn.Parameter(torch.ones(()))
        self.actor_cancel_act_proj = _mlp(4 * hidden_dim, hidden_dim, hidden_dim)
        self.actor_cancel_act_norm = nn.LayerNorm(hidden_dim)
        self.actor_cancel_ctx_head = _mlp(3 * hidden_dim, hidden_dim, 1)
        self.actor_cancel_uni_scale = nn.Parameter(torch.ones(()))

        # 第 IV-F 节集中式 Critic：流均值池化 + 物理边均值池化 + 全局相位与对数负载统计量，
        # 以及 P0-3 流级加性竞争感知读出分支（兼顾流数广延性与局部竞争代价估计）
        self.critic_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + HETERO_GLOBAL_DIM, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )
        flow_hidden = max(16, hidden_dim // 2)
        self.critic_flow_self_head = nn.Sequential(
            nn.Linear(hidden_dim, flow_hidden),
            nn.LeakyReLU(0.1),
            nn.Linear(flow_hidden, 1),
        )
        self.critic_path_norm = nn.LayerNorm(hidden_dim)
        self.critic_dem_norm = nn.LayerNorm(hidden_dim)
        self.critic_flow_comp_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, flow_hidden),
            nn.LeakyReLU(0.1),
            nn.Linear(flow_hidden, 1),
        )
        # 采用温和残差末层幅值，避免流级加性分支在训练早期方差过大或过度拟合单条轨迹噪声
        with torch.no_grad():
            self.critic_flow_self_head[-1].weight.mul_(0.2)
            self.critic_flow_self_head[-1].bias.zero_()
            self.critic_flow_comp_head[-1].weight.mul_(0.05)
            self.critic_flow_comp_head[-1].bias.zero_()

        self.critic_bw_flow_head: nn.Sequential | None = None
        if self.enable_critic_bw_head:
            # 零初始化流级瓶颈带宽读出支路，归入 critic_ 参数组以补偿 10s 短视野下大象流的长期价值差异
            bw_net = nn.Sequential(
                nn.Linear(CRITIC_BW_FLOW_DIM, 16),
                nn.LeakyReLU(0.1),
                nn.Linear(16, 1),
            )
            with torch.no_grad():
                bw_net[-1].weight.zero_()
                bw_net[-1].bias.zero_()
            self.critic_bw_flow_head = bw_net

        # 因果同伴机会成本零初始化残差头（actor_ 前缀自动归入 Actor 参数组并获全速学习率）
        self.actor_peer_head: PeerOppResidualHead | None = (
            PeerOppResidualHead(
                self.peer_opp_dim,
                hidden_dim=16,
                bw_prior_scale=self.peer_opp_bw_prior_scale,
            )
            if self.enable_peer_opp_head
            else None
        )
        # 分层动作概率分解头：支持 4 态（稳态/临期/待入网/在建）与 6 态（追加带宽升级机会与同伴解堵协同态），
        # 通过分状态可学习路由偏置 b_regime 配合 -log(|V_R|) 偏移使 P(ROUTE | s_i) 与候选路径数完全解耦
        self.actor_hier_route_bias: nn.Parameter | None = (
            nn.Parameter(torch.tensor(tuple(hier_route_bias_init), dtype=torch.float32))
            if self.enable_hierarchical_head
            else None
        )

        # C++17 单流焦点推理权重句柄与版本缓存（权重任何变动自动重建，不影响 PyTorch 训练语义）
        self._cpp_actor_capsule = None
        self._cpp_actor_ver: tuple[int, ...] | None = None
        self._cpp_actor_params: tuple[torch.Tensor, ...] | None = None
        self._cpp_actor_empty_dem = None

    def _invalidate_cpp_actor_cache(self) -> None:
        """清除已缓存的 C++17 R3 Actor 权重句柄，强制下次推理前重建。"""
        self._cpp_actor_capsule = None
        self._cpp_actor_ver = None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """加载权重后立即失效 C++17 Actor 权重缓存，保证热更新与多轮采样绝对一致。"""
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._invalidate_cpp_actor_cache()
        return res

    def train(self, mode: bool = True):
        """切换训练/评估模式时清理或按需重同步 C++17 推理权重缓存。"""
        if mode:
            self._invalidate_cpp_actor_cache()
        return super().train(mode)

    def _cpp_actor_param_entries(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """枚举 C++17 R3 Actor 依赖的全部权重键与底层张量引用。"""
        assert isinstance(self.actor_encoder, HeteroDualPathEncoder)
        enc = self.actor_encoder
        entries: list[tuple[str, torch.Tensor]] = []

        def _add_mlp(prefix: str, seq: nn.Sequential) -> None:
            entries.append((f"{prefix}.0.weight", seq[0].weight))
            if seq[0].bias is not None:
                entries.append((f"{prefix}.0.bias", seq[0].bias))
            entries.append((f"{prefix}.2.weight", seq[2].weight))
            if seq[2].bias is not None:
                entries.append((f"{prefix}.2.bias", seq[2].bias))

        def _add_ln(prefix: str, ln: nn.LayerNorm) -> None:
            entries.append((f"{prefix}.weight", ln.weight))
            entries.append((f"{prefix}.bias", ln.bias))

        def _add_pool(prefix: str, pool: _ExtremumAttnResidualPool) -> None:
            entries.append((f"{prefix}.attn_score.weight", pool.attn_score.weight))
            _add_mlp(f"{prefix}.res_proj", pool.res_proj)

        _add_mlp("actor_encoder.path_init", enc.path_init)
        _add_ln("actor_encoder.norm_path_init", enc.norm_path_init)
        _add_pool("actor_encoder.flow_pool_ext", enc.flow_pool_ext)
        _add_mlp("actor_encoder.phi_f", enc.phi_f)
        _add_ln("actor_encoder.norm_flow", enc.norm_flow)
        _add_mlp("actor_encoder.phi_z", enc.phi_z)
        _add_pool("actor_encoder.demand_pool_ext", enc.demand_pool_ext)
        _add_mlp("actor_encoder.phi_d", enc.phi_d)
        _add_ln("actor_encoder.norm_demand", enc.norm_demand)
        _add_mlp("actor_encoder.phi_s", enc.phi_s)
        _add_mlp("actor_encoder.phi_c", enc.phi_c)
        _add_mlp("actor_encoder.phi_r", enc.phi_r)
        _add_ln("actor_encoder.norm_edge_ctx", enc.norm_edge_ctx)
        _add_pool("actor_encoder.hop_pool_ext", enc.hop_pool_ext)
        _add_mlp("actor_encoder.phi_p", enc.phi_p)
        _add_ln("actor_encoder.norm_path", enc.norm_path)

        _add_ln("actor_flow_norm", self.actor_flow_norm)
        _add_ln("actor_path_norm", self.actor_path_norm)
        entries.append(("actor_w_flow.weight", self.actor_w_flow.weight))
        entries.append(("actor_w_flow.bias", self.actor_w_flow.bias))
        entries.append(("actor_w_path.weight", self.actor_w_path.weight))
        entries.append(("actor_score.weight", self.actor_score.weight))
        _add_mlp("actor_keep_head", self.actor_keep_head)
        _add_mlp("actor_cancel_head", self.actor_cancel_head)

        if self.enable_unified_head:
            _add_pool("actor_post_cand_pool", self.actor_post_cand_pool)
            _add_mlp("actor_keep_act_proj", self.actor_keep_act_proj)
            _add_ln("actor_keep_act_norm", self.actor_keep_act_norm)
            _add_mlp("actor_keep_ctx_head", self.actor_keep_ctx_head)
            entries.append(("actor_keep_uni_scale", self.actor_keep_uni_scale))
            _add_mlp("actor_cancel_act_proj", self.actor_cancel_act_proj)
            _add_ln("actor_cancel_act_norm", self.actor_cancel_act_norm)
            _add_mlp("actor_cancel_ctx_head", self.actor_cancel_ctx_head)
            entries.append(("actor_cancel_uni_scale", self.actor_cancel_uni_scale))

        return tuple(entries)

    def _get_cpp_actor_params(self) -> tuple[torch.Tensor, ...]:
        """缓存并返回 C++17 R3 Actor 关联参数的只读张量元组，供低开销版本比对。"""
        if self._cpp_actor_params is None:
            self._cpp_actor_params = tuple(param for _, param in self._cpp_actor_param_entries())
        return self._cpp_actor_params

    def _collect_cpp_actor_spec(self) -> tuple[dict[str, object], tuple[int, ...]]:
        """提取 C++17 R3 Actor 所需的连续 FP32 权重视图字典与全部底层张量版本号。"""
        weights: dict[str, object] = {}
        versions: list[int] = []
        for key, tensor in self._cpp_actor_param_entries():
            versions.append(int(tensor._version))
            if tensor.ndim == 0:
                weights[key] = float(tensor.detach().item())
            else:
                weights[key] = tensor.detach().contiguous().numpy()
        return weights, tuple(versions)

    def _try_cpp_actor_logits(
        self, graph: HeteroGraphInput, flow_index: int
    ) -> torch.Tensor | None:
        """在满足无梯度 CPU FP32 R3 条件时调用 C++17 单流焦点前向，否则平滑回退 PyTorch。"""
        direct_buffers = graph.__dict__.pop("_direct_actor_buffers", None)
        if (
            _r3_actor_infer is None
            or os.environ.get("LEO_DISABLE_CPP_ACTOR") == "1"
            or torch.is_grad_enabled()
            or self.training
            or self.arch != "r3_hetero"
            or getattr(graph, "legacy_observability", False)
        ):
            return None
        w_ref = self.actor_score.weight
        if (
            w_ref.device.type != "cpu"
            or w_ref.dtype != torch.float32
            or graph.flow_features.device.type != "cpu"
            or graph.flow_features.dtype != torch.float32
            or graph.flow_features.shape[1] != HETERO_FLOW_DIM
            or (graph.path_features.shape[0] > 0 and graph.path_features.shape[1] != HETERO_PATH_DIM)
            or (graph.edge_features.shape[0] > 0 and graph.edge_features.shape[1] != HETERO_EDGE_DIM)
            or (graph.terminal_features.shape[0] > 0 and graph.terminal_features.shape[1] != HETERO_TERMINAL_DIM)
        ):
            return None

        # 仅在缓存未建立或任一参数张量版本号变化时重建 C++ 权重句柄，命中时零字典分配
        cur_ver = tuple(int(p._version) for p in self._get_cpp_actor_params())
        if self._cpp_actor_capsule is None or self._cpp_actor_ver != cur_ver:
            weights_dict, cur_ver = self._collect_cpp_actor_spec()
            self._cpp_actor_capsule = _r3_actor_infer.create_actor_weights(
                weights_dict,
                self.hidden_dim,
                self.ablate_share,
                self.ablate_port,
                self.enable_alt_pool,
                self.enable_bottleneck_pool,
                self.enable_unified_head,
            )
            self._cpp_actor_ver = cur_ver

        x_demand = getattr(graph, "demand_features", None)
        if x_demand is None:
            if self._cpp_actor_empty_dem is None:
                self._cpp_actor_empty_dem = torch.zeros((0, HETERO_DEMAND_DIM), dtype=torch.float32)
            x_demand = self._cpp_actor_empty_dem
        elif x_demand.device.type != "cpu" or x_demand.dtype != torch.float32:
            return None

        # 切片缓冲区和张量共享内存。试验组直接创建有类型的缓冲视图，基准组保留原张量转换。
        actor_buffers = tuple(memoryview(buf).cast(fmt) for buf, fmt in direct_buffers) if direct_buffers else (
            graph.flow_features.contiguous().numpy(),
            graph.path_features.contiguous().numpy(),
            graph.edge_features.contiguous().numpy(),
            graph.terminal_features.contiguous().numpy(),
            graph.path_owner_flow.contiguous().numpy(),
            graph.pe_path_idx.contiguous().numpy(),
            graph.pe_edge_idx.contiguous().numpy(),
            graph.pe_demand_idx.contiguous().numpy(),
            graph.pe_features.contiguous().numpy(),
            graph.demand_flow_idx.contiguous().numpy(),
            graph.demand_edge_idx.contiguous().numpy(),
            graph.edge_terminal_idx.contiguous().numpy(),
            x_demand.contiguous().numpy(),
        )
        logits_list = _r3_actor_infer.infer_flow_logits(
            self._cpp_actor_capsule, int(flow_index), bool(graph.has_cancel[flow_index]), *actor_buffers
        )
        return torch.tensor(logits_list, dtype=torch.float32)

    def actor_output_layers(self) -> tuple[nn.Linear, ...]:
        """返回需要配合残差先验做初始幅值缩放的所有 Actor 末层线性投影。"""
        return (
            self.actor_score,
            self.actor_keep_head[-1],
            self.actor_cancel_head[-1],
            self.actor_keep_ctx_head[-1],
            self.actor_cancel_ctx_head[-1],
        )

    def score_paths(
        self, h_flow_for_paths: torch.Tensor, h_path: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算候选路径打分 logits 及其 tanh 前归一化激活 u（用于训练与饱和度监测）。"""
        if h_path.shape[0] == 0:
            empty_scores = h_path.new_zeros((0,))
            empty_u = h_path.new_zeros((0, self.hidden_dim))
            return empty_scores, empty_u
        u = self.actor_u_norm(
            self.actor_w_flow(self.actor_flow_norm(h_flow_for_paths))
            + self.actor_w_path(self.actor_path_norm(h_path))
        )
        scores = self.actor_score(torch.tanh(u)).squeeze(-1)
        return scores, u

    def score_all_actions(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """统一计算全图所有流的 KEEP、CANCEL 与候选 ROUTE logits，供单图推理与合批超图前向共享。"""
        h_flow, h_path, _, demand_edge_ctx, x_demand = (
            self.actor_encoder.encode_with_demand_ctx(graph)
        )
        num_flows = h_flow.shape[0]
        device = h_flow.device
        if num_flows == 0:
            empty = h_flow.new_zeros((0,))
            empty_u = h_flow.new_zeros((0, self.hidden_dim))
            return empty, empty, empty, empty_u

        h_flow_norm = self.actor_flow_norm(h_flow)
        keep_base = self.actor_keep_head(h_flow_norm).squeeze(-1)
        cancel_base = self.actor_cancel_head(h_flow_norm).squeeze(-1)
        owner = graph.path_owner_flow.to(device)
        if h_path.shape[0] > 0:
            path_scores_all, path_u = self.score_paths(h_flow[owner], h_path)
        else:
            path_scores_all = h_flow.new_zeros((0,))
            path_u = h_flow.new_zeros((0, self.hidden_dim))

        if not self.enable_unified_head:
            return keep_base, cancel_base, path_scores_all, path_u

        d_flow = graph.demand_flow_idx.to(device)
        if demand_edge_ctx.shape[0] > 0 and x_demand.shape[0] == demand_edge_ctx.shape[0]:
            srv_ctx = _pool_held_demand_ctx(
                demand_edge_ctx, d_flow, x_demand[:, 0] > 0.5, num_flows, self.hidden_dim
            )
            tar_ctx = _pool_held_demand_ctx(
                demand_edge_ctx, d_flow, x_demand[:, 1] > 0.5, num_flows, self.hidden_dim
            )
        else:
            srv_ctx = h_flow.new_zeros((num_flows, self.hidden_dim))
            tar_ctx = h_flow.new_zeros((num_flows, self.hidden_dim))

        if h_path.shape[0] > 0:
            x_path = graph.path_features.to(device)
            legacy_obs = bool(getattr(graph, "legacy_observability", False))
            if not legacy_obs and x_path.shape[1] >= HETERO_PATH_DIM:
                feas_mask = x_path[:, 14] > 0.5
                if bool(feas_mask.any()):
                    cand_ctx = self.actor_post_cand_pool(
                        h_path[feas_mask], owner[feas_mask], num_flows
                    )
                else:
                    cand_ctx = h_flow.new_zeros((num_flows, self.hidden_dim))
            else:
                cand_ctx = self.actor_post_cand_pool(h_path, owner, num_flows)
        else:
            cand_ctx = h_flow.new_zeros((num_flows, self.hidden_dim))

        comp_tri = torch.cat([srv_ctx, tar_ctx, cand_ctx], dim=-1)
        act_in = torch.cat([h_flow, comp_tri], dim=-1)
        h_keep = self.actor_keep_act_norm(self.actor_keep_act_proj(act_in))
        h_cancel = self.actor_cancel_act_norm(self.actor_cancel_act_proj(act_in))
        keep_uni, _ = self.score_paths(h_flow, h_keep)
        cancel_uni, _ = self.score_paths(h_flow, h_cancel)
        keep_all = (
            keep_base
            + self.actor_keep_uni_scale * keep_uni
            + self.actor_keep_ctx_head(comp_tri).squeeze(-1)
        )
        cancel_all = (
            cancel_base
            + self.actor_cancel_uni_scale * cancel_uni
            + self.actor_cancel_ctx_head(comp_tri).squeeze(-1)
        )
        return keep_all, cancel_all, path_scores_all, path_u

    def values_for_batched_graph(
        self,
        bg: HeteroGraphInput,
        fgid: torch.Tensor,
        egid: torch.Tensor,
        n_sub: int,
    ) -> torch.Tensor:
        """对合批超图中的所有子图一次性计算集中式 Critic 状态价值（单图与合批共用的唯一前向入口）。"""
        return _eval_critic_values(self, bg, fgid, egid, n_sub)

    def value(self, graph: HeteroGraphInput) -> torch.Tensor:
        """在随机排列抽取前评价轮首全网状态价值 V_varphi^beta(S_n)。"""
        device = self.critic_head[0].weight.device
        num_flows = int(graph.flow_features.shape[0])
        num_edges = int(graph.edge_features.shape[0])
        fgid = torch.zeros((num_flows,), dtype=torch.long, device=device)
        egid = torch.zeros((num_edges,), dtype=torch.long, device=device)
        return self.values_for_batched_graph(graph, fgid, egid, 1).squeeze(0)

    def masked_distribution(
        self,
        graph: HeteroGraphInput,
        flow_index: int,
        mask: torch.Tensor,
        *,
        _is_local: bool = False,
        prior_slot: int = -1,
        prior_bonus: float = 0.0,
        peer_opp_features: torch.Tensor | None = None,
    ) -> Categorical:
        """按式(31)–(32)为指定流计算带物理可行性掩码的条件动作概率分布。"""
        if (
            not _is_local
            and not getattr(graph, "is_local_actor_graph", False)
            and not torch.is_grad_enabled()
            and self.arch == "r3_hetero"
            and graph.flow_features.shape[0] > 4
        ):
            graph, flow_index = extract_local_actor_subgraph(graph, flow_index)
        logits = self._try_cpp_actor_logits(graph, flow_index)
        if logits is None:
            keep_all, cancel_all, path_scores_all, _ = self.score_all_actions(graph)
            device = keep_all.device
            logit_parts = [keep_all[flow_index : flow_index + 1]]
            if graph.has_cancel[flow_index]:
                logit_parts.append(cancel_all[flow_index : flow_index + 1])

            owner = graph.path_owner_flow.to(device)
            path_mask = owner == flow_index
            if path_mask.any():
                logit_parts.append(path_scores_all[path_mask])

            logits = torch.cat(logit_parts, dim=0)
        device = logits.device
        if prior_bonus != 0.0 and 0 <= prior_slot < logits.shape[0]:
            # 在基线参考动作槽注入先验偏置 β0，实现基线引导的残差策略分布
            logits = logits.clone()
            logits[prior_slot] = logits[prior_slot] + float(prior_bonus)
        logits = apply_peer_and_hierarchical_logits(
            self,
            logits,
            mask,
            bool(graph.has_cancel[flow_index]),
            graph.flow_features[flow_index],
            peer_opp_features,
        )
        return Categorical(logits=logits.masked_fill(~mask.to(device), -torch.inf))


def apply_peer_and_hierarchical_logits(
    model: HeteroFlowActorCritic,
    logits: torch.Tensor,
    mask: torch.Tensor,
    has_cancel: bool | torch.Tensor,
    flow_feat: torch.Tensor | None,
    peer_opp_features: torch.Tensor | None,
) -> torch.Tensor:
    """在单流推理与合批前向间共享的残差修正入口：同伴机会成本临期去均值与分层动作偏置。"""
    if model.actor_peer_head is None and not model.enable_hierarchical_head:
        return logits
    squeeze_out = logits.ndim == 1
    logits_b = logits.unsqueeze(0) if squeeze_out else logits
    dev = logits_b.device
    dt = logits_b.dtype
    batch_sz, num_acts = logits_b.shape

    mask_b = (mask.unsqueeze(0) if mask.ndim == 1 else mask).to(dev)
    if isinstance(has_cancel, bool):
        has_cancel_b = torch.full((batch_sz,), has_cancel, dtype=torch.bool, device=dev)
    else:
        hc_t = has_cancel.to(dev, dtype=torch.bool)
        has_cancel_b = hc_t.unsqueeze(0) if hc_t.ndim == 0 else hc_t

    slot_idx = torch.arange(num_acts, device=dev).unsqueeze(0)
    route_start = torch.where(has_cancel_b, 2, 1).unsqueeze(1)
    valid_route_mask = mask_b & (slot_idx >= route_start)

    peer_t: torch.Tensor | None = None
    if peer_opp_features is not None:
        peer_t = (
            peer_opp_features.unsqueeze(0) if peer_opp_features.ndim == 2 else peer_opp_features
        ).to(device=dev, dtype=dt)

    if model.actor_peer_head is not None and peer_t is not None:
        feat_in = peer_t[..., : model.actor_peer_head.in_dim]
        if getattr(model, "ablate_peer_opp_peer_cols", False):
            # 公平消融：仅将同伴竞争与同伴带宽降级维度清零，严保对自身带宽与临期紧迫度的公平感知
            feat_in = feat_in.clone()
            for col in PEER_OPP_PEER_COLS:
                if col < feat_in.shape[-1]:
                    feat_in[..., col] = 0.0
        elif getattr(model, "ablate_peer_wait", False):
            # C++ 与 PyTorch 仅分别计算基础分数，之后均经过此函数，批量更新亦同。
            # 只改传入候选修正头的副本，绝不污染采样缓存、门控输入或其他列的梯度。
            feat_in = feat_in.clone()
            feat_in[..., 1] = 0.0
        peer_res = model.actor_peer_head(feat_in)
        # 严格清零无效或填充槽位的残差，避免污染去均值统计或反向传播
        peer_res = torch.where(mask_b, peer_res, peer_res.new_zeros(()))
        if model.center_expiring_peer_opp and peer_t.shape[-1] >= 6:
            # 仅对临期流的合法 ROUTE 候选减去均值：保留候选路径间的相对优劣，
            # 同时恒保证均值归零，绝不整体压低预切换概率把临期流劝退回 KEEP。
            exp_route_mask = (peer_t[..., 5] > 0.5) & valid_route_mask
            exp_cnt = exp_route_mask.sum(dim=-1, keepdim=True)
            exp_mean = (peer_res * exp_route_mask).sum(dim=-1, keepdim=True) / exp_cnt.clamp(min=1)
            peer_res = torch.where(exp_route_mask, peer_res - exp_mean, peer_res)
        logits_b = logits_b + peer_res

    if model.enable_hierarchical_head and model.actor_hier_route_bias is not None:
        if flow_feat is None:
            raise ValueError("启用分层动作头时需要提供 flow_feat")
        x_f = (flow_feat.unsqueeze(0) if flow_feat.ndim == 1 else flow_feat).to(device=dev)
        has_srv = x_f[:, 5] > 0.5
        has_tar = x_f[:, 7] > 0.5
        if peer_t is not None and peer_t.shape[-1] >= 6:
            is_expiring = ((peer_t[..., 5] > 0.5) & valid_route_mask).any(dim=-1)
        else:
            is_expiring = (x_f[:, 10] <= (10.0 / 300.0)) & (
                torch.expm1(x_f[:, 2].clamp(min=0.0)) > x_f[:, 10] * 300.0
            )
        # 稳态非临期子分支：4 态时全归为 0；6 态时拆为纯稳态(0)、带宽升级机会态(4)与同伴解堵让路态(5)
        steady_regime = torch.zeros((batch_sz,), dtype=torch.long, device=dev)
        if model.actor_hier_route_bias.numel() >= 6:
            has_bw_upgrade = (
                ((peer_t[..., 12] > 1e-4) & valid_route_mask).any(dim=-1)
                if (peer_t is not None and peer_t.shape[-1] >= 13)
                else torch.zeros((batch_sz,), dtype=torch.bool, device=dev)
            )
            # 当开启同伴维度公平消融时严格禁止触发 regime 5，严防同伴竞争信号泄漏到门控分支
            has_peer_unblock = (
                ((peer_t[..., 7] > 1e-4) & valid_route_mask).any(dim=-1)
                if (
                    not getattr(model, "ablate_peer_opp_peer_cols", False)
                    and peer_t is not None
                    and peer_t.shape[-1] >= 8
                )
                else torch.zeros((batch_sz,), dtype=torch.bool, device=dev)
            )
            steady_regime = torch.where(
                has_bw_upgrade,
                torch.full((batch_sz,), 4, dtype=torch.long, device=dev),
                torch.where(
                    has_peer_unblock,
                    torch.full((batch_sz,), 5, dtype=torch.long, device=dev),
                    steady_regime,
                ),
            )
        # 按当前业务流物理态划分为 4/6 类（0=纯稳态留守，1=临期预切，2=待接入/中断，3=已有目标在建，4=带宽升级，5=同伴解堵让路）
        regime = torch.where(
            has_tar,
            torch.full((batch_sz,), 3, dtype=torch.long, device=dev),
            torch.where(
                ~has_srv,
                torch.full((batch_sz,), 2, dtype=torch.long, device=dev),
                torch.where(
                    is_expiring,
                    torch.ones((batch_sz,), dtype=torch.long, device=dev),
                    steady_regime,
                ),
            ),
        )
        n_valid_routes = valid_route_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        hier_bias = model.actor_hier_route_bias[regime].to(device=dev, dtype=dt).unsqueeze(1)
        hier_shift = hier_bias - torch.log(n_valid_routes.to(dt))
        logits_b = torch.where(valid_route_mask, logits_b + hier_shift, logits_b)

    return logits_b.squeeze(0) if squeeze_out else logits_b


def extract_local_actor_subgraph(
    graph: HeteroGraphInput, flow_index: int
) -> tuple[HeteroGraphInput, int]:
    """提取指定流 Actor 推理所需的数学精确依赖局部子图，并返回其局部流下标。

    对 R3 双通路消息传递而言，流 f 的候选打分仅依赖自身候选沿途边、共享同边的
    竞争需求、共用终端的异向竞争需求，以及这些竞争流自身用于构造 h_g 的候选池；
    与本流不共享边或终端的远端并发流不参与本流消息聚合，因此子图与全图输出严格等价。
    """
    d_flow = graph.demand_flow_idx
    d_edge = graph.demand_edge_idx
    edge_terms = graph.edge_terminal_idx
    dev = d_flow.device
    num_flows = graph.flow_features.shape[0]
    num_edges = graph.edge_features.shape[0]
    num_terms = graph.terminal_features.shape[0]

    own_d_mask = d_flow == flow_index
    if not bool(own_d_mask.any()) and not bool((graph.path_owner_flow == flow_index).any()):
        local_graph = HeteroGraphInput(
            # 独立拷贝单行特征，避免持久化或跨进程传输时意外锚定整图底层 storage
            flow_features=graph.flow_features[flow_index : flow_index + 1].clone(),
            path_features=graph.path_features.new_zeros((0, graph.path_features.shape[1])),
            edge_features=graph.edge_features.new_zeros((0, graph.edge_features.shape[1])),
            terminal_features=graph.terminal_features.new_zeros((0, graph.terminal_features.shape[1])),
            global_features=graph.global_features,
            flow_ids=(graph.flow_ids[flow_index],),
            actions=(graph.actions[flow_index],),
            path_owner_flow=graph.path_owner_flow.new_zeros((0,)),
            path_action_slot=graph.path_action_slot.new_zeros((0,)),
            pe_path_idx=graph.pe_path_idx.new_zeros((0,)),
            pe_edge_idx=graph.pe_edge_idx.new_zeros((0,)),
            pe_demand_idx=graph.pe_demand_idx.new_zeros((0,)),
            pe_features=graph.pe_features.new_zeros((0, graph.pe_features.shape[1])),
            demand_flow_idx=d_flow.new_zeros((0,)),
            demand_edge_idx=d_edge.new_zeros((0,)),
            edge_terminal_idx=edge_terms.new_zeros((0, 2)),
            flow_counts=graph.flow_counts,
            has_cancel=(graph.has_cancel[flow_index],),
            is_local_actor_graph=True,
            demand_features=(
                graph.demand_features.new_zeros((0, HETERO_DEMAND_DIM))
                if getattr(graph, "demand_features", None) is not None
                else None
            ),
            legacy_observability=bool(getattr(graph, "legacy_observability", False)),
        )
        return local_graph, 0

    own_edge_mask = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
    own_edge_mask[d_edge[own_d_mask]] = True
    if num_terms > 0:
        own_term_mask = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
        own_term_mask[edge_terms[own_edge_mask].reshape(-1)] = True
        keep_d_mask = (
            own_d_mask
            | own_edge_mask[d_edge]
            | own_term_mask[edge_terms[d_edge, 0]]
            | own_term_mask[edge_terms[d_edge, 1]]
        )
    else:
        keep_d_mask = own_d_mask | own_edge_mask[d_edge]

    keep_f_mask = torch.zeros((num_flows,), dtype=torch.bool, device=dev)
    keep_f_mask[flow_index] = True
    keep_f_mask[d_flow[keep_d_mask]] = True

    keep_p_mask = keep_f_mask[graph.path_owner_flow]
    keep_pe_mask = keep_d_mask[graph.pe_demand_idx]
    keep_e_mask = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
    keep_e_mask[d_edge[keep_d_mask]] = True
    keep_t_mask = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
    if num_terms > 0:
        keep_t_mask[edge_terms[keep_e_mask].reshape(-1)] = True

    f_map = keep_f_mask.long().cumsum(0) - 1
    p_map = keep_p_mask.long().cumsum(0) - 1
    e_map = keep_e_mask.long().cumsum(0) - 1
    d_map = keep_d_mask.long().cumsum(0) - 1
    t_map = keep_t_mask.long().cumsum(0) - 1

    kept_f_indices = torch.nonzero(keep_f_mask, as_tuple=False).squeeze(-1).tolist()
    local_graph = HeteroGraphInput(
        flow_features=graph.flow_features[keep_f_mask],
        path_features=graph.path_features[keep_p_mask],
        edge_features=graph.edge_features[keep_e_mask],
        terminal_features=graph.terminal_features[keep_t_mask],
        global_features=graph.global_features,
        flow_ids=tuple(graph.flow_ids[i] for i in kept_f_indices),
        actions=tuple(graph.actions[i] for i in kept_f_indices),
        path_owner_flow=f_map[graph.path_owner_flow[keep_p_mask]],
        path_action_slot=graph.path_action_slot[keep_p_mask],
        pe_path_idx=p_map[graph.pe_path_idx[keep_pe_mask]],
        pe_edge_idx=e_map[graph.pe_edge_idx[keep_pe_mask]],
        pe_demand_idx=d_map[graph.pe_demand_idx[keep_pe_mask]],
        pe_features=graph.pe_features[keep_pe_mask],
        demand_flow_idx=f_map[d_flow[keep_d_mask]],
        demand_edge_idx=e_map[d_edge[keep_d_mask]],
        edge_terminal_idx=t_map[edge_terms[keep_e_mask]],
        flow_counts=graph.flow_counts,
        has_cancel=tuple(graph.has_cancel[i] for i in kept_f_indices),
        is_local_actor_graph=True,
        demand_features=(
            graph.demand_features[keep_d_mask]
            if getattr(graph, "demand_features", None) is not None
            else None
        ),
        legacy_observability=bool(getattr(graph, "legacy_observability", False)),
    )
    return local_graph, int(f_map[flow_index])


def build_actor_critic(
    arch: str = "r3_hetero",
    hidden_dim: int = 64,
    *,
    ablate_share: bool = False,
    ablate_port: bool = False,
    enable_alt_pool: bool = True,
    enable_bottleneck_pool: bool = True,
    enable_unified_head: bool = True,
    enable_critic_comp_readout: bool = True,
    enable_peer_opp_head: bool = False,
    peer_opp_dim: int = PEER_OPP_DIM,
    center_expiring_peer_opp: bool = False,
    enable_hierarchical_head: bool = False,
    hier_route_bias_init: Sequence[float] = (-3.5, 1.5, 2.0, -2.5),
    enable_critic_bw_head: bool = False,
    peer_opp_bw_prior_scale: float = 0.0,
    ablate_peer_opp_peer_cols: bool = False,
    ablate_peer_wait: bool = False,
) -> HeteroFlowActorCritic:
    """统一模型工厂：按架构名创建 R3 双通路异构图或 R2 无关系注意力图模型。"""
    if arch not in ("r3_hetero", "r2_attention"):
        raise ValueError(f"未知模型架构：{arch}")
    return HeteroFlowActorCritic(
        hidden_dim=hidden_dim,
        arch=arch,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
        enable_alt_pool=enable_alt_pool,
        enable_bottleneck_pool=enable_bottleneck_pool,
        enable_unified_head=enable_unified_head,
        enable_critic_comp_readout=enable_critic_comp_readout,
        enable_peer_opp_head=enable_peer_opp_head,
        peer_opp_dim=peer_opp_dim,
        center_expiring_peer_opp=center_expiring_peer_opp,
        enable_hierarchical_head=enable_hierarchical_head,
        hier_route_bias_init=hier_route_bias_init,
        enable_critic_bw_head=enable_critic_bw_head,
        peer_opp_bw_prior_scale=peer_opp_bw_prior_scale,
        ablate_peer_opp_peer_cols=ablate_peer_opp_peer_cols,
        ablate_peer_wait=ablate_peer_wait,
    )
