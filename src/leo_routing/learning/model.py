"""无 PyG 依赖的最小消息传递 Actor 与集中差分价值 Critic。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from leo_routing.core.models import Action
from .graph import FEATURE_DIM, GraphInput


@dataclass
class PolicyDecision:
    """保留原始采样索引，PPO 重算概率时不使用仲裁后的实际执行结果。"""

    actions: dict[int, Action]
    action_indices: tuple[int, ...]
    joint_log_prob: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor


class GraphActorCritic(nn.Module):
    """参数共享 Actor；各流独立采样，其 log 概率之和为联合 log 概率。

    图当前包含完整共享状态，适合作为后续 CTDE 观测设计的起点；此处
    不声称已实现只依赖各流局部信息的部署方式。Actor 和 Critic 各自有
    图编码器，避免 Critic 更新直接修改 Actor 的共享表示。
    """

    def __init__(self, hidden_dim: int = 32, message_steps: int = 2, *, typed_critic: bool = False):
        super().__init__()
        if hidden_dim < 1 or message_steps < 0:
            raise ValueError("hidden_dim 必须为正，message_steps 必须非负")
        self.hidden_dim = hidden_dim
        self.message_steps = message_steps
        self.typed_critic = typed_critic
        self.actor_encoder = GraphEncoder(hidden_dim, message_steps)
        self.critic_encoder = GraphEncoder(hidden_dim, message_steps)
        self.actor_head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim),
                                        nn.Tanh(), nn.Linear(hidden_dim, 1))
        critic_width = 3 * hidden_dim + 3 if typed_critic else 2 * hidden_dim
        self.critic_head = nn.Sequential(nn.Linear(critic_width, hidden_dim),
                                         nn.Tanh(), nn.Linear(hidden_dim, 1))

    def value(self, graph: GraphInput) -> torch.Tensor:
        """用独立编码器评价轮首全网状态，兼容旧版差分价值权重。"""
        encoded = self.critic_encoder(graph)
        if self.typed_critic:
            flows = encoded[list(graph.flow_nodes)]
            features = graph.features.to(encoded.device)
            links = encoded[features[:, 3].bool()]
            # 对空集合用零均值，同时保留全局节点提供的相位。
            counts = encoded.new_tensor(graph.flow_counts)
            pooled = torch.cat((encoded[0],
                                flows.sum(dim=0) / max(1, len(flows)),
                                links.sum(dim=0) / max(1, len(links)),
                                counts.log1p()))
        else:
            pooled = torch.cat([encoded[0], encoded.mean(dim=0)])
        return self.critic_head(pooled).squeeze(-1)

    def distributions(self, graph: GraphInput) -> list[Categorical]:
        encoded = self.actor_encoder(graph)
        distributions = []
        for flow_node, option_nodes in zip(graph.flow_nodes, graph.action_nodes):
            option_encoding = encoded[list(option_nodes)]
            flow_encoding = encoded[flow_node].expand(len(option_nodes), -1)
            logits = self.actor_head(torch.cat([flow_encoding, option_encoding], dim=1))
            distributions.append(Categorical(logits=logits.squeeze(-1)))
        return distributions

    def masked_distribution(self, graph: GraphInput, flow_index: int, mask: torch.Tensor) -> Categorical:
        """只对当前流的物理可行动作归一化；图仍保留其他流的候选上下文。"""
        encoded = self.actor_encoder(graph)
        options = encoded[list(graph.action_nodes[flow_index])]
        flow = encoded[graph.flow_nodes[flow_index]].expand(len(options), -1)
        logits = self.actor_head(torch.cat([flow, options], dim=1)).squeeze(-1)
        return Categorical(logits=logits.masked_fill(~mask.to(logits.device), -torch.inf))

    def act(self, graph: GraphInput, deterministic: bool = False) -> PolicyDecision:
        """在一个同步快照上完成所有流的原始动作采样。"""
        distributions = self.distributions(graph)
        indices = tuple(int(d.logits.argmax()) if deterministic else int(d.sample())
                        for d in distributions)
        log_prob, entropy = self._statistics(distributions, indices)
        actions = {fid: graph.actions[i][index]
                   for i, (fid, index) in enumerate(zip(graph.flow_ids, indices))}
        return PolicyDecision(actions, indices, log_prob, self.value(graph), entropy)

    def evaluate(self, graph: GraphInput, indices: tuple[int, ...]):
        """对存储的原始动作索引重新计算联合概率与价值，支持变长流集合。"""
        if len(indices) != len(graph.flow_ids):
            raise ValueError("动作索引数必须等于当时快照中的流数")
        log_prob, entropy = self._statistics(self.distributions(graph), indices)
        return log_prob, self.value(graph), entropy

    def _statistics(self, distributions, indices):
        # 无流时联合动作是空元组，概率为 1；因此 log 概率和熵均为 0。
        # 这个常数无需 Actor 梯度，Critic 仍可从空流状态获得学习信号。
        if not distributions:
            zero = next(self.parameters()).new_zeros(())
            return zero, zero
        log_prob = torch.stack([d.log_prob(torch.tensor(index, device=d.logits.device))
                                for d, index in zip(distributions, indices)]).sum()
        entropy = torch.stack([d.entropy() for d in distributions]).sum()
        return log_prob, entropy


class GraphEncoder(nn.Module):
    """按相邻节点均值聚合的残差消息传递，保持节点置换等变性。"""

    def __init__(self, hidden_dim: int, message_steps: int):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(FEATURE_DIM, hidden_dim), nn.Tanh())
        self.messages = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim)
                                      for _ in range(message_steps))
        self.updates = nn.ModuleList(nn.Linear(2 * hidden_dim, hidden_dim)
                                     for _ in range(message_steps))

    def forward(self, graph: GraphInput) -> torch.Tensor:
        device = self.project[0].weight.device
        hidden = self.project(graph.features.to(device))
        sources, targets = graph.edge_index.to(device)
        for message_layer, update_layer in zip(self.messages, self.updates):
            aggregate = torch.zeros_like(hidden)
            degrees = hidden.new_zeros((hidden.shape[0], 1))
            if sources.numel():
                aggregate.index_add_(0, targets, message_layer(hidden[sources]))
                degrees.index_add_(0, targets, hidden.new_ones((targets.numel(), 1)))
            aggregate = aggregate / degrees.clamp_min(1.0)
            hidden = hidden + torch.tanh(update_layer(torch.cat([hidden, aggregate], dim=1)))
        return hidden


def build_actor_critic(
    arch: str = "legacy_homo",
    hidden_dim: int = 32,
    message_steps: int = 2,
    *,
    typed_critic: bool = False,
    ablate_share: bool = False,
    ablate_port: bool = False,
) -> nn.Module:
    """统一模型工厂：按架构名创建 legacy 同构图、R3 双通路异构图或 R2 注意力图模型。"""
    if arch == "legacy_homo":
        return GraphActorCritic(hidden_dim, message_steps, typed_critic=typed_critic)
    if arch in ("r3_hetero", "r2_attention"):
        from .hetero_model import HeteroFlowActorCritic

        return HeteroFlowActorCritic(
            hidden_dim=hidden_dim,
            arch=arch,
            ablate_share=ablate_share,
            ablate_port=ablate_port,
        )
    raise ValueError(f"未知模型架构：{arch}")
