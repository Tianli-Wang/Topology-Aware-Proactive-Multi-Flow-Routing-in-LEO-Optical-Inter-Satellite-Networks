"""可运行的平均奖励图多智能体 PPO 骨架。

本实现服务于代码闭环和后续研究扩展：平均奖励基线使用当前旧策略
片段均值，短片段估计有噪声；状态也未必已达到稳态。该训练器不声称
有限样本 PPO 更新保证平均奖励单调提升，也未实现严格局部执行观测。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from pathlib import Path
import random
from typing import TYPE_CHECKING

import torch

from .graph import build_graph
from .model import GraphActorCritic
from .rollout import Rollout, average_reward_gae, joint_probability_ratio

if TYPE_CHECKING:
    from leo_routing.core.environment import RoutingEnv


@dataclass(frozen=True)
class TrainConfig:
    """小规模 CPU 冒烟训练默认值；正式实验应另行调参与统计评估。"""

    rollout_steps: int = 32
    updates: int = 2
    epochs: int = 2
    learning_rate: float = 3e-4
    hidden_dim: int = 32
    message_steps: int = 2
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 7
    torch_num_threads: int = 1

    def __post_init__(self):
        for name in ("rollout_steps", "updates", "epochs", "hidden_dim", "torch_num_threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.message_steps < 0 or not isinstance(self.message_steps, int):
            raise ValueError("message_steps 必须是非负整数")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("gae_lambda 或 clip_epsilon 超出有效范围")
        for name in ("learning_rate", "max_grad_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        for name in ("entropy_coefficient", "value_coefficient"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} 必须是有限非负数")


def collect_rollout(env, model: GraphActorCritic, length: int) -> Rollout:
    """从当前物理状态继续采样；不 reset，也不因流完成而截断网络过程。"""
    rollout = Rollout()
    allow_rejection = env.config.allow_rejection
    with torch.no_grad():
        for _ in range(length):
            graph = build_graph(env.observe(), allow_rejection)
            decision = model.act(graph)
            result = env.step(decision.actions)
            if result.terminated or result.truncated:
                raise RuntimeError("持续运行训练器要求环境不在 rollout 内终止或截断")
            rollout.graphs.append(graph)
            rollout.action_indices.append(decision.action_indices)
            rollout.log_probabilities.append(float(decision.joint_log_prob))
            rollout.values.append(float(decision.value))
            rollout.rewards.append(float(result.reward))
        # 最后一条 transition 后的真实状态，不用任意终点常数替代。
        last_graph = build_graph(env.observe(), allow_rejection)
        rollout.bootstrap_value = float(model.value(last_graph))
    return rollout


def _update(model, optimizer, rollout: Rollout, config: TrainConfig) -> dict:
    rewards = torch.tensor(rollout.rewards, dtype=torch.float32)
    old_values = torch.tensor(rollout.values, dtype=torch.float32)
    old_logs = torch.tensor(rollout.log_probabilities, dtype=torch.float32)
    # 每轮仅用旧策略数据估计一次，所有 PPO epoch 都固定这个平均奖励。
    # 正式实验可替换为充分长的旧策略数据估计，避免短片段的噪声。
    reward_baseline = float(rewards.mean())
    advantages, targets = average_reward_gae(
        rewards, old_values, rollout.bootstrap_value, reward_baseline, config.gae_lambda
    )
    # 差分价值允许整体平移。将同一旧数据批次的目标均值固定到零，
    # 用平方误差同时学习相对差异与此批次的常数锚；不改动优势本身。
    targets = (targets - targets.mean()).detach()
    advantages = advantages.detach()
    diagnostics = {}
    for _ in range(config.epochs):
        evaluated = [model.evaluate(graph, actions)
                     for graph, actions in zip(rollout.graphs, rollout.action_indices)]
        new_logs = torch.stack([item[0] for item in evaluated])
        values = torch.stack([item[1] for item in evaluated])
        entropy = torch.stack([item[2] for item in evaluated]).mean()
        ratio = joint_probability_ratio(new_logs, old_logs)
        unclipped = ratio * advantages
        clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages
        actor_loss = -torch.minimum(unclipped, clipped).mean()
        value_loss = (values - targets).square().mean()
        loss = (actor_loss + config.value_coefficient * value_loss
                - config.entropy_coefficient * entropy)
        if not torch.isfinite(loss):
            raise FloatingPointError("PPO 损失出现非有限值，请减小更新幅度并检查联合概率比")
        optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("PPO 梯度出现非有限值")
        optimizer.step()
        diagnostics = {
            "loss": float(loss.detach()), "actor_loss": float(actor_loss.detach()),
            "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
            "gradient_norm": float(gradient_norm),
            "joint_ratio_min": float(ratio.min().detach()),
            "joint_ratio_max": float(ratio.max().detach()),
            "mean_reward": reward_baseline,
            "bootstrap_value": rollout.bootstrap_value,
        }
    return diagnostics


def train(env, config: TrainConfig, output_dir: Path | str) -> dict:
    """训练当前环境并保存 checkpoint；调用方决定何时显式 reset。

    此函数不会重置环境。多次调用会继续推进同一个物理过程，但会新建
    模型；恢复策略权重可用 load_policy，完整随机轨迹恢复尚未实现。
    输出文件已存在时会报错，避免无意覆盖既有实验。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(path.exists() for path in artifacts):
        raise FileExistsError(f"实验输出已存在，请指定新目录：{output_dir}")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_threads = torch.get_num_threads()
    # 小型图在大量 CPU 线程下调度开销很高；结束后恢复调用方线程设置。
    torch.set_num_threads(config.torch_num_threads)
    try:
        model = GraphActorCritic(config.hidden_dim, config.message_steps)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        initial = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        initial_actor = torch.cat([p.detach().flatten().clone()
                                   for name, p in model.named_parameters() if name.startswith("actor_")])
        initial_time = env.time
        history = []
        with artifacts[1].open("x", encoding="utf-8") as log_file:
            for update_index in range(config.updates):
                rollout = collect_rollout(env, model, config.rollout_steps)
                metrics = _update(model, optimizer, rollout, config)
                metrics.update(update=update_index + 1, environment_time=env.time,
                               steps=(update_index + 1) * config.rollout_steps)
                history.append(metrics)
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
        final = torch.cat([p.detach().flatten() for p in model.parameters()])
        final_actor = torch.cat([p.detach().flatten()
                                 for name, p in model.named_parameters() if name.startswith("actor_")])
        summary = {
            "algorithm": "average_reward_graph_joint_ppo_prototype",
            "config": asdict(config), "initial_environment_time": initial_time,
            "final_environment_time": env.time,
            "total_steps": config.rollout_steps * config.updates,
            "final_step_index": env.observe().step_index,
            "parameter_l2_change": float((final - initial).norm()),
            "actor_parameter_l2_change": float((final_actor - initial_actor).norm()),
            "last_update": history[-1],
            "limitations": ["完整共享图观测，尚未限制为各流局部可用信息",
                            "旧策略平均奖励由当前短片段估计，尚未验证稳态与收敛",
                            "checkpoint 保存模型与优化器，不包含环境/随机状态的精确恢复"],
        }
        if hasattr(env, "summary"):
            # 同时保留网络服务统计，避免只看训练损失便判断策略质量。
            summary["environment"] = env.summary()
        environment_config = asdict(env.config) if is_dataclass(env.config) else vars(env.config).copy()
        summary["environment_config"] = environment_config
        scenario_config = getattr(env, 'scenario_config', None)
        summary['scenario_config'] = scenario_config
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "config": asdict(config), "environment_config": environment_config,
                    'scenario_config': scenario_config,
                    "allow_rejection": bool(env.config.allow_rejection), "summary": summary}, artifacts[0])
        artifacts[2].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                                encoding="utf-8")
        return summary
    finally:
        torch.set_num_threads(previous_threads)


class LoadedPolicy:
    """提供与基线相同的 select(snapshot) 接口，默认确定性评估。"""

    def __init__(self, model: GraphActorCritic, allow_rejection: bool, deterministic: bool,
                 environment_config: dict | None = None, scenario_config: dict | None = None):
        self.model = model.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.environment_config = environment_config
        self.scenario_config = scenario_config

    def select(self, snapshot):
        with torch.no_grad():
            return self.model.act(build_graph(snapshot, self.allow_rejection),
                                  deterministic=self.deterministic).actions


def load_policy(checkpoint: Path | str, allow_rejection: bool | None = None,
                deterministic: bool = True) -> LoadedPolicy:
    """读取本框架生成的权重；仅用于策略评估，不冒充完整实验续训。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = TrainConfig(**saved["config"])
    model = GraphActorCritic(config.hidden_dim, config.message_steps)
    model.load_state_dict(saved["model_state"])
    # 默认复用训练时的动作集；显式传入才改变评估时的拒绝动作可用性。
    if allow_rejection is None:
        allow_rejection = saved.get("allow_rejection", True)
    return LoadedPolicy(model, allow_rejection, deterministic,
                        saved.get("environment_config"), saved.get('scenario_config'))
