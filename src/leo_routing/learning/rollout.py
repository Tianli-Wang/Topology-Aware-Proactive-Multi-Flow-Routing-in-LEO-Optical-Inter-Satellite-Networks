"""连续物理时间轨迹存储与 GAE 优势估计（含连续折扣与平均奖励对比算子）。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .graph import HeteroGraphInput


@dataclass
class Rollout:
    """保存请求动作与连续物理时间采样轨迹；最后状态的价值单独 bootstrap。"""

    graphs: list[HeteroGraphInput] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    bootstrap_value: float = 0.0
    durations: list[float] = field(default_factory=list)
    flow_samples: list[list] = field(default_factory=list)
    round_decode_ms: list[float] = field(default_factory=list)
    candidate_gen_ms: list[float] = field(default_factory=list)
    # 物理时间成本分解与事件密度统计（跨所有 worker 求和后归一化，消除 Δt 漂移误导）
    batch_events: int = 0
    batch_physical_s: float = 0.0
    raw_cost_sum: float = 0.0
    waiting_cost_sum: float = 0.0
    interruption_cost_sum: float = 0.0
    latency_cost_sum: float = 0.0
    non_exempt_switch_penalty_sum: float = 0.0
    # 方案 1 逐流局域子团队信用采样缓存（仅在 local_credit_weight > 0 时填充）
    step_flow_rewards: list[dict[int, float]] = field(default_factory=list)
    step_local_neighbors: list[dict[int, frozenset[int]]] = field(default_factory=list)
    step_flow_states: list[dict[int, tuple[int, int, int, int]]] = field(default_factory=list)


def continuous_time_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    durations: torch.Tensor,
    bootstrap_value: float | torch.Tensor,
    discount_rate: float,
    gae_lambda: float = 0.95,
    *,
    gae_decay_rate: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按式(34)–(35)计算连续物理时间 TD 残差与广义优势估计（GAE）。

    相邻事件间隔 Δt_n 异步变化时，使用物理时间连续折现因子 exp(-β Δt_n)，
    保证在轨迹中插入纯观察心跳不会改变优化目标（步频时间一致性）。
    返回的 targets = values + advantages 为未标准化物理回报拟合目标。
    """
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != durations.shape or not rewards.numel():
        raise ValueError("rewards、values 与 durations 必须是同形且非空的一维张量")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda 必须在 [0,1] 内")
    if discount_rate <= 0.0:
        raise ValueError("discount_rate 必须为正数")
    discounts = torch.exp(-discount_rate * durations.clamp_min(0.0))
    # 兼容既有逐事件模式。物理秒模式只改变 TD 迹，不改变奖励折扣与 bootstrap。
    if gae_decay_rate is not None and not 0.0 <= gae_decay_rate < float("inf"):
        raise ValueError("gae_decay_rate 必须为有限非负数")
    trace_factors = (
        discounts * gae_lambda
        if gae_decay_rate is None
        else torch.exp(-(discount_rate + gae_decay_rate) * durations.clamp_min(0.0))
    )
    next_values = torch.cat((values[1:], values.new_tensor([float(bootstrap_value)])))
    deltas = rewards + discounts * next_values - values
    advantages = torch.zeros_like(deltas)
    trace = values.new_zeros(())
    for index in reversed(range(len(deltas))):
        trace = deltas[index] + trace_factors[index] * trace
        advantages[index] = trace
    return advantages, values + advantages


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
