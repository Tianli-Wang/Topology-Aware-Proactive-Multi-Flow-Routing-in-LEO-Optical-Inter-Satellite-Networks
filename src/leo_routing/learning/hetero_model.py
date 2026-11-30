"""论文 v12 解耦双通路异构图 GNN（R3）、注意力对照（R2）与流级 Actor–Critic。

本模块严格对齐大纲第 IV-D 至 IV-F 节（式(29)–(32)）：
1. HeteroDualPathEncoder（R3）：显式解耦正向“同边共享”消息 m^share 与负向
   “端口异向争用”消息 m^port，支持 E5a 消息消融开关 ablate_share / ablate_port；
2. AttentionHeteroEncoder（R2）：使用不区分关系类型的统一缩放点积注意力汇聚；
3. HeteroFlowActorCritic：使用独立参数的 Critic 编码器对轮首全网图估值，
   使用共享参数 Actor 的加性注意力打分器（式(31)）与物理掩码 Softmax（式(32)）选路。
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.distributions import Categorical

from .graph import (
    HETERO_EDGE_DIM,
    HETERO_FLOW_DIM,
    HETERO_GLOBAL_DIM,
    HETERO_PATH_DIM,
    HETERO_PATH_EDGE_DIM,
    HETERO_TERMINAL_DIM,
    HeteroGraphInput,
)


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


class HeteroDualPathEncoder(nn.Module):
    """R3 解耦双通路异构图消息传递编码器（对应大纲式(29)–(30)）。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        ablate_share: bool = False,
        ablate_port: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablate_share = ablate_share
        self.ablate_port = ablate_port

        self.path_init = _mlp(HETERO_PATH_DIM, hidden_dim, hidden_dim)
        self.edge_init = _mlp(HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        # 式(30) 第 1 行：phi_f([x_f; Pool h^(0)_{fP}])
        self.phi_f = _mlp(HETERO_FLOW_DIM + hidden_dim, hidden_dim, hidden_dim)
        # 式(30) 第 2 行：phi_z([h^(0)_{gP}; h_g; x_e; x_{gP,e}])
        self.phi_z = _mlp(
            2 * hidden_dim + HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM,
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
        # 式(30) 第 3 行：phi_r([x_e; m^share; m^port]) 与 phi_p([h^(0)_{fP}; h_f; Pool phi_r])
        self.phi_r = _mlp(HETERO_EDGE_DIM + 2 * hidden_dim, hidden_dim, hidden_dim)
        self.phi_p = _mlp(3 * hidden_dim, hidden_dim, hidden_dim)

    def encode(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行式(30)→式(29)→式(30)前向传递，返回 (h_flow, h_path, h_edge)。"""
        device = self.path_init[0].weight.device
        x_flow = graph.flow_features.to(device)
        x_path = graph.path_features.to(device)
        x_edge = graph.edge_features.to(device)
        x_term = graph.terminal_features.to(device)
        num_flows = x_flow.shape[0]
        num_paths = x_path.shape[0]
        num_edges = x_edge.shape[0]
        num_terms = x_term.shape[0]

        h_edge = self.edge_init(x_edge) if num_edges > 0 else x_edge.new_zeros((0, self.hidden_dim))
        if num_flows == 0:
            return (
                x_flow.new_zeros((0, self.hidden_dim)),
                x_path.new_zeros((0, self.hidden_dim)),
                h_edge,
            )

        h0_path = self.path_init(x_path) if num_paths > 0 else x_path.new_zeros((0, self.hidden_dim))
        owner_flow = graph.path_owner_flow.to(device)

        # 1) 式(30)第 1 行：流汇聚自身全部候选池，生成备路上下文向量 h_f
        pooled_init_paths = _scatter_mean(h0_path, owner_flow, num_flows)
        h_flow = self.phi_f(torch.cat([x_flow, pooled_init_paths], dim=-1))

        if num_paths == 0 or graph.pe_path_idx.numel() == 0:
            h_path = x_path.new_zeros((num_paths, self.hidden_dim))
            return h_flow, h_path, h_edge

        pe_path = graph.pe_path_idx.to(device)
        pe_edge = graph.pe_edge_idx.to(device)
        pe_demand = graph.pe_demand_idx.to(device)
        pe_feat = graph.pe_features.to(device)
        d_flow = graph.demand_flow_idx.to(device)
        d_edge = graph.demand_edge_idx.to(device)
        edge_terms = graph.edge_terminal_idx.to(device)
        num_demands = d_flow.shape[0]

        # 2) 式(30)第 2 行：按 (flow, edge) 去重池化，生成需求向量 z_{g,e}
        pe_flow = owner_flow[pe_path]
        z_inputs = torch.cat(
            [h0_path[pe_path], h_flow[pe_flow], x_edge[pe_edge], pe_feat],
            dim=-1,
        )
        z_demand = _scatter_mean(self.phi_z(z_inputs), pe_demand, num_demands)

        # 3a) 式(29)第 1 行：同边共享通路 m^share_{f,e}（排除自身 g != f）
        if self.ablate_share:
            m_share = z_demand.new_zeros((num_demands, self.hidden_dim))
        else:
            s_msg = self.phi_s(torch.cat([z_demand, x_edge[d_edge]], dim=-1))
            edge_share_sum = _scatter_sum(s_msg, d_edge, num_edges)
            edge_counts = z_demand.new_zeros((num_edges, 1))
            edge_counts.index_add_(0, d_edge, z_demand.new_ones((num_demands, 1)))
            m_share = edge_share_sum[d_edge] - s_msg
            # 仅单流经过该边时严格置零，避免浮点减法残留微小误差。
            m_share = m_share * (edge_counts[d_edge] > 1.5).to(m_share.dtype)

        # 3b) 式(29)第 2 行：异向端口争用通路 m^port_{f,e}
        # 物理边按 0 <= i < j 规范存储，edge_terms[:, 0] 与 edge_terms[:, 1] 仅是下标顺序。
        # 为保证对卫星编号重排严格不变，必须将每条需求的两端展开为长度 2U 的统一终端关联表，
        # 跨两端点统一按终端聚合，再按 (edge, side) 与 (flow, terminal) 做容斥扣除自身与同流。
        if self.ablate_port or num_terms == 0:
            m_port = z_demand.new_zeros((num_demands, self.hidden_dim))
        else:
            t0 = edge_terms[d_edge, 0]
            t1 = edge_terms[d_edge, 1]
            t_both = torch.cat([t0, t1], dim=0)
            f_both = torch.cat([d_flow, d_flow], dim=0)
            e_both = torch.cat([d_edge, d_edge], dim=0)
            # 同一条边的两端对应不同终端特征 x_term[t]，必须按 (edge, side) 区分扣除，
            # 避免将边 e 在另一端点的 phi_c 消息误计入本端的同边扣除项。
            es_idx = torch.cat([d_edge * 2, d_edge * 2 + 1], dim=0)
            ft_idx = f_both * num_terms + t_both
            z_both = torch.cat([z_demand, z_demand], dim=0)

            c_both = self.phi_c(
                torch.cat([z_both, x_edge[e_both], x_term[t_both]], dim=-1)
            )
            ones_both = c_both.new_ones((2 * num_demands, 1))

            term_sum = _scatter_sum(c_both, t_both, num_terms)
            term_cnt = _scatter_sum(ones_both, t_both, num_terms)

            es_sum = _scatter_sum(c_both, es_idx, 2 * num_edges)
            es_cnt = _scatter_sum(ones_both, es_idx, 2 * num_edges)

            ft_size = num_flows * num_terms
            ft_sum = _scatter_sum(c_both, ft_idx, ft_size)
            ft_cnt = _scatter_sum(ones_both, ft_idx, ft_size)

            # 容斥原理：sum_{e'!=e, g!=f} = sum_term - sum_{edge,side}(e,s) - sum_{flow,term}(f,t) + self(f,e,s)
            # 因 Edge 强制 i < j，单条边两端终端严格不同，故 (f, e) 在同一终端至多出现一次。
            inc_msg = term_sum[t_both] - es_sum[es_idx] - ft_sum[ft_idx] + c_both
            inc_cnt = term_cnt[t_both] - es_cnt[es_idx] - ft_cnt[ft_idx] + 1.0
            inc_msg = inc_msg * (inc_cnt > 0.5).to(inc_msg.dtype)
            m_port = inc_msg[:num_demands] + inc_msg[num_demands:]

        # 4) 式(30)第 3 行：回融至每条候选路径表征 h_{fP}
        edge_ctx = self.phi_r(
            torch.cat([x_edge[pe_edge], m_share[pe_demand], m_port[pe_demand]], dim=-1)
        )
        pooled_path_ctx = _scatter_mean(edge_ctx, pe_path, num_paths)
        h_path = self.phi_p(
            torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
        )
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
        self.q_proj = nn.Linear(hidden_dim + HETERO_EDGE_DIM, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim + HETERO_EDGE_DIM, hidden_dim)
        self.v_proj = _mlp(hidden_dim + HETERO_EDGE_DIM, hidden_dim, hidden_dim)
        self.phi_r = _mlp(HETERO_EDGE_DIM + hidden_dim, hidden_dim, hidden_dim)
        self.phi_p = _mlp(3 * hidden_dim, hidden_dim, hidden_dim)

    def encode(
        self, graph: HeteroGraphInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.path_init[0].weight.device
        x_flow = graph.flow_features.to(device)
        x_path = graph.path_features.to(device)
        x_edge = graph.edge_features.to(device)
        num_flows = x_flow.shape[0]
        num_paths = x_path.shape[0]
        num_edges = x_edge.shape[0]

        h_edge = self.edge_init(x_edge) if num_edges > 0 else x_edge.new_zeros((0, self.hidden_dim))
        if num_flows == 0:
            return (
                x_flow.new_zeros((0, self.hidden_dim)),
                x_path.new_zeros((0, self.hidden_dim)),
                h_edge,
            )

        h0_path = self.path_init(x_path) if num_paths > 0 else x_path.new_zeros((0, self.hidden_dim))
        owner_flow = graph.path_owner_flow.to(device)
        h_flow = self.phi_f(torch.cat([x_flow, _scatter_mean(h0_path, owner_flow, num_flows)], dim=-1))

        if num_paths == 0 or graph.pe_path_idx.numel() == 0:
            return h_flow, x_path.new_zeros((num_paths, self.hidden_dim)), h_edge

        pe_path = graph.pe_path_idx.to(device)
        pe_edge = graph.pe_edge_idx.to(device)
        pe_demand = graph.pe_demand_idx.to(device)
        pe_feat = graph.pe_features.to(device)
        d_flow = graph.demand_flow_idx.to(device)
        d_edge = graph.demand_edge_idx.to(device)
        edge_terms = graph.edge_terminal_idx.to(device)
        num_demands = d_flow.shape[0]

        z_inputs = torch.cat(
            [h0_path[pe_path], h_flow[owner_flow[pe_path]], x_edge[pe_edge], pe_feat],
            dim=-1,
        )
        z_demand = _scatter_mean(self.phi_z(z_inputs), pe_demand, num_demands)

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

        edge_ctx = self.phi_r(torch.cat([x_edge[pe_edge], m_attn[pe_demand]], dim=-1))
        pooled_path_ctx = _scatter_mean(edge_ctx, pe_path, num_paths)
        h_path = self.phi_p(
            torch.cat([h0_path, h_flow[owner_flow], pooled_path_ctx], dim=-1)
        )
        return h_flow, h_path, h_edge


class HeteroFlowActorCritic(nn.Module):
    """基于异构图编码器的流级参数共享 Actor 与独立集中式 Critic。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        arch: str = "r3_hetero",
        ablate_share: bool = False,
        ablate_port: bool = False,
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

        if arch == "r3_hetero":
            self.actor_encoder = HeteroDualPathEncoder(
                hidden_dim, ablate_share=ablate_share, ablate_port=ablate_port
            )
            self.critic_encoder = HeteroDualPathEncoder(
                hidden_dim, ablate_share=ablate_share, ablate_port=ablate_port
            )
        else:
            self.actor_encoder = AttentionHeteroEncoder(hidden_dim)
            self.critic_encoder = AttentionHeteroEncoder(hidden_dim)

        # 式(31) 候选路径加性注意力打分头
        self.actor_w_flow = nn.Linear(hidden_dim, hidden_dim)
        self.actor_w_path = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.actor_score = nn.Linear(hidden_dim, 1, bias=False)
        # 保持现状 (KEEP) 与取消在建目标 (CANCEL) 的独立输出头
        self.actor_keep_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.1), nn.Linear(hidden_dim, 1)
        )
        self.actor_cancel_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.1), nn.Linear(hidden_dim, 1)
        )

        # 第 IV-F 节集中式 Critic：流均值池化 + 物理边均值池化 + 全局相位与对数负载统计量
        self.critic_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + HETERO_GLOBAL_DIM, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def value(self, graph: HeteroGraphInput) -> torch.Tensor:
        """在随机排列抽取前评价轮首全网状态价值 V_varphi^beta(S_n)。"""
        c_flow, _, c_edge = self.critic_encoder.encode(graph)
        device = self.critic_head[0].weight.device
        flow_pool = (
            c_flow.mean(dim=0)
            if c_flow.numel() > 0
            else c_flow.new_zeros((self.hidden_dim,))
        )
        edge_pool = (
            c_edge.mean(dim=0)
            if c_edge.numel() > 0
            else c_edge.new_zeros((self.hidden_dim,))
        )
        global_feat = graph.global_features.to(device)
        return self.critic_head(torch.cat([flow_pool, edge_pool, global_feat], dim=-1)).squeeze(-1)

    def masked_distribution(
        self, graph: HeteroGraphInput, flow_index: int, mask: torch.Tensor
    ) -> Categorical:
        """按式(31)–(32)为指定流计算带物理可行性掩码的条件动作概率分布。"""
        h_flow, h_path, _ = self.actor_encoder.encode(graph)
        device = h_flow.device
        hf = h_flow[flow_index]
        logit_parts = [self.actor_keep_head(hf)]
        if graph.has_cancel[flow_index]:
            logit_parts.append(self.actor_cancel_head(hf))

        owner = graph.path_owner_flow.to(device)
        path_mask = owner == flow_index
        if path_mask.any():
            h_path_f = h_path[path_mask]
            path_scores = self.actor_score(
                torch.tanh(self.actor_w_flow(hf).unsqueeze(0) + self.actor_w_path(h_path_f))
            ).squeeze(-1)
            logit_parts.append(path_scores)

        logits = torch.cat(logit_parts, dim=0)
        return Categorical(logits=logits.masked_fill(~mask.to(device), -torch.inf))


def build_actor_critic(
    arch: str = "r3_hetero",
    hidden_dim: int = 64,
    *,
    ablate_share: bool = False,
    ablate_port: bool = False,
) -> HeteroFlowActorCritic:
    """统一模型工厂：按架构名创建 R3 双通路异构图或 R2 无关系注意力图模型。"""
    if arch not in ("r3_hetero", "r2_attention"):
        raise ValueError(f"未知模型架构：{arch}")
    return HeteroFlowActorCritic(
        hidden_dim=hidden_dim,
        arch=arch,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
    )
