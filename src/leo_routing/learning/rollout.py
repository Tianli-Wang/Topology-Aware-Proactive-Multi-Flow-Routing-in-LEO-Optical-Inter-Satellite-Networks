"""连续运行轨迹的存储与平均奖励优势估计，不引入折扣系数。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .graph import GraphInput


@dataclass
class Rollout:
    """保存请求动作而非环境仲裁结果；最后状态的价值单独 bootstrap。"""

    graphs: list[GraphInput] = field(default_factory=list)
    action_indices: list[tuple[int, ...]] = field(default_factory=list)
    log_probabilities: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    bootstrap_value: float = 0.0


def average_reward_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: float | torch.Tensor,
    average_reward: float,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 δ=R-g+H(s')-H(s)，再反向累计 λ 迹。

    values 只含本片段 T 个状态，bootstrap_value 是第 T+1 个状态的
    差分价值。片段边界不是终止，因此最后一项必须保留。任务完成也
    不会使全网价值归零。返回优势以及 old_value + advantage 的目标。
    此函数没有 gamma 参数，避免把平均奖励误当成有限终点折扣问题。
    """
    if rewards.ndim != 1 or rewards.shape != values.shape or not rewards.numel():
        raise ValueError("rewards 与 values 必须是同形且非空的一维张量")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda 必须在 [0,1] 内")
    next_value = values.new_tensor(float(bootstrap_value))
    trace = values.new_zeros(())
    advantages = torch.empty_like(values)
    for index in reversed(range(len(rewards))):
        delta = rewards[index] - average_reward + next_value - values[index]
        trace = delta + gae_lambda * trace
        advantages[index] = trace
        next_value = values[index]
    return advantages, values + advantages


def joint_probability_ratio(new_log_prob: torch.Tensor,
                            old_log_prob: torch.Tensor) -> torch.Tensor:
    """联合概率比等于 exp(各流 log 概率之和的差)，不是逐流比率均值。"""
    return torch.exp(new_log_prob - old_log_prob)
