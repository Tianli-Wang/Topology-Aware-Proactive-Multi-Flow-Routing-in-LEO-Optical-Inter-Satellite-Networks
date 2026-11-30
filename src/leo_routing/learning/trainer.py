"""连续物理时间图多智能体 PPO（GNN–MAPPO）及平均奖励对照训练器。

对齐论文 v12 第 IV–V 节：
1. 支持三种模型架构：r3_hetero（双通路异构图主方法）、r2_attention（无关系注意力对照）、
   legacy_homo（历史同构图兼容原型）；
2. 逐流顺序采样与临时资源核验：支持随机排列 / 到达顺序 / 逆序，严保 0 物理违例；
3. 连续物理时间 GAE（式(34)–(35)）：Critic 拟合未标准化团队回报，Actor 支持优势标准化、
   逐流裁剪（式(37)）与整轮联合概率比裁剪（E4 对照），并输出完整机制诊断指标。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, is_dataclass, replace
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.models import ActionKind
from .graph import HETERO_FLOW_DIM, build_graph, build_hetero_graph
from .model import GraphActorCritic, build_actor_critic
from .rollout import Rollout, average_reward_gae, continuous_time_gae, joint_probability_ratio

LEGACY_HETERO_FLOW_DIM = 10

if TYPE_CHECKING:
    from leo_routing.core.environment import RoutingEnv


@dataclass(frozen=True)
class TrainConfig:
    """GNN–MAPPO 训练超参数配置；默认值兼容冒烟测试与历史检查点。"""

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
    order_mode: str = "legacy"
    order_seed: int = 17
    discount_rate: float = 0.01
    btrdr_candidates: bool = True
    # 以下字段对应论文 v12 异构双通路主线及 E4/E5 消融开关，保留默认值确保向后兼容。
    arch: str = "legacy_homo"
    ablate_share: bool = False
    ablate_port: bool = False
    use_lookahead: bool = True
    normalize_advantage: bool = True
    clip_mode: str = "per_flow"
    device: str = "cpu"

    def __post_init__(self):
        if self.order_mode not in ("legacy", "random", "arrival", "reverse"):
            raise ValueError("未知轮内排序模式")
        if self.arch not in ("legacy_homo", "r3_hetero", "r2_attention"):
            raise ValueError("arch 必须是 legacy_homo、r3_hetero 或 r2_attention")
        if self.arch != "legacy_homo" and self.order_mode == "legacy":
            raise ValueError("异构图架构 r3_hetero/r2_attention 须搭配逐流顺序模式（如 random/arrival）")
        if self.clip_mode not in ("per_flow", "joint"):
            raise ValueError("clip_mode 必须是 per_flow 或 joint")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        if not math.isfinite(self.discount_rate) or self.discount_rate <= 0:
            raise ValueError("discount_rate 必须为有限正数")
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


@dataclass
class FlowSample:
    """保存行动前图及掩码，更新时只用新参数重算嵌入和所选动作概率。"""

    flow_id: int
    graph: object
    flow_index: int
    mask: torch.Tensor
    action_index: int
    old_log_prob: float
    only_keep: bool = False
    masked_candidates: int = 0
    total_candidates: int = 0


def _resolve_device(device_spec: str) -> torch.device:
    """解析运行设备；当显式要求 cuda 但不可用时直接报错。"""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置指定 device='cuda'，但当前环境中 CUDA 不可用")
    return torch.device(device_spec)


def _build_policy_graph(
    snapshot,
    *,
    allow_rejection: bool,
    ordered: bool,
    arch: str,
    use_lookahead: bool,
):
    """按模型架构选择构造四层异构图或兼容同构图。"""
    if arch in ("r3_hetero", "r2_attention"):
        return build_hetero_graph(snapshot, allow_cancel=ordered, use_lookahead=use_lookahead)
    return build_graph(snapshot, allow_rejection and not ordered, allow_cancel=ordered)


def sample_round(
    env,
    model,
    snapshot,
    order_rng,
    order_mode,
    deterministic: bool = False,
    *,
    arch: str = "legacy_homo",
    use_lookahead: bool = True,
):
    """按给定轮内顺位逐流生成动作，每步后立即刷新临时资源记录与图消息。"""
    flow_ids = sorted(snapshot.flows)
    if order_mode == "random":
        order = tuple(order_rng.sample(flow_ids, len(flow_ids)))
    else:
        order = tuple(
            sorted(
                flow_ids,
                key=lambda fid: (snapshot.flows[fid].arrival_time, fid),
                reverse=(order_mode == "reverse"),
            )
        )
    actions, samples = {}, []
    for fid in order:
        graph = _build_policy_graph(
            snapshot,
            allow_rejection=False,
            ordered=True,
            arch=arch,
            use_lookahead=use_lookahead,
        )
        index = graph.flow_ids.index(fid)
        options = graph.actions[index]
        previews = [env.preview_action(snapshot, fid, option) for option in options]
        valid_flags = [preview is not None for preview in previews]
        mask = torch.tensor(valid_flags, dtype=torch.bool)
        distribution = model.masked_distribution(graph, index, mask)
        choice = distribution.probs.argmax() if deterministic else distribution.sample()
        action_index = int(choice)

        total_cand = sum(1 for opt in options if opt.kind == ActionKind.ROUTE)
        masked_cand = sum(
            1 for opt, ok in zip(options, valid_flags) if opt.kind == ActionKind.ROUTE and not ok
        )
        only_keep = (
            sum(1 for ok in valid_flags if ok) == 1
            and bool(options)
            and options[0].kind == ActionKind.KEEP
            and valid_flags[0]
        )
        samples.append(
            FlowSample(
                flow_id=fid,
                graph=graph,
                flow_index=index,
                mask=mask,
                action_index=action_index,
                old_log_prob=float(distribution.log_prob(choice)),
                only_keep=only_keep,
                masked_candidates=masked_cand,
                total_candidates=total_cand,
            )
        )
        actions[fid] = options[action_index]
        snapshot = previews[action_index]
        # 已行动流只保留本轮确定的占用引用，撤去其未选候选需求，防止干扰后续流。
        snapshot = replace(
            snapshot,
            candidates={key: paths for key, paths in snapshot.candidates.items() if key != fid},
        )
    return order, actions, samples


def collect_rollout(env, model, length: int, config=None, order_rng=None) -> Rollout:
    """从当前物理状态继续采样；不 reset，也不因单流完成而截断网络过程。"""
    rollout = Rollout()
    allow_rejection = env.config.allow_rejection
    ordered = config is not None and config.order_mode != "legacy"
    arch = config.arch if config is not None else "legacy_homo"
    use_lookahead = config.use_lookahead if config is not None else True
    use_btrdr = config.btrdr_candidates if config is not None else True
    with torch.no_grad():
        for _ in range(length):
            snapshot = env.observe()
            if ordered and use_btrdr:
                snapshot = btrdr_candidate_snapshot(
                    snapshot,
                    processing_s=env.config.relay_processing_s,
                    use_lookahead=use_lookahead,
                )
            graph = _build_policy_graph(
                snapshot,
                allow_rejection=allow_rejection,
                ordered=ordered,
                arch=arch,
                use_lookahead=use_lookahead,
            )
            if ordered:
                # 集中 Critic 在抽取排列前读取轮首全网图，自然对均匀排列取期望。
                rollout.values.append(float(model.value(graph)))
                t_start = perf_counter()
                order, actions, samples = sample_round(
                    env,
                    model,
                    snapshot,
                    order_rng,
                    config.order_mode,
                    arch=arch,
                    use_lookahead=use_lookahead,
                )
                rollout.round_decode_ms.append((perf_counter() - t_start) * 1000.0)
                result = env.step(actions, order=order, discount_rate=config.discount_rate)
                rollout.flow_samples.append(samples)
                rollout.rewards.append(result.discounted_reward)
                rollout.durations.append(result.duration_s)
            else:
                decision = model.act(graph)
                result = env.step(decision.actions)
                rollout.action_indices.append(decision.action_indices)
                rollout.log_probabilities.append(float(decision.joint_log_prob))
                rollout.values.append(float(decision.value))
                rollout.rewards.append(float(result.reward))
            if result.terminated or result.truncated:
                raise RuntimeError("持续运行训练器要求环境不在 rollout 内终止或截断")
            rollout.graphs.append(graph)
        # 片段截断时利用末端真实下一状态的 Critic 估值补全后续回报（Bootstrap）。
        last_snapshot = env.observe()
        if ordered and use_btrdr:
            last_snapshot = btrdr_candidate_snapshot(
                last_snapshot,
                processing_s=env.config.relay_processing_s,
                use_lookahead=use_lookahead,
            )
        last_graph = _build_policy_graph(
            last_snapshot,
            allow_rejection=allow_rejection,
            ordered=ordered,
            arch=arch,
            use_lookahead=use_lookahead,
        )
        rollout.bootstrap_value = float(model.value(last_graph))
    return rollout


def _update(model, optimizer, rollout: Rollout, config: TrainConfig) -> dict:
    if config.order_mode != "legacy":
        return _update_ordered(model, optimizer, rollout, config)
    device = next(model.parameters()).device
    rewards = torch.tensor(rollout.rewards, dtype=torch.float32, device=device)
    old_values = torch.tensor(rollout.values, dtype=torch.float32, device=device)
    old_logs = torch.tensor(rollout.log_probabilities, dtype=torch.float32, device=device)
    reward_baseline = float(rewards.mean())
    advantages, targets = average_reward_gae(
        rewards, old_values, rollout.bootstrap_value, reward_baseline, config.gae_lambda
    )
    # 平均奖励分支：固定此批次目标均值为零，仅消除全局常数平移自由度，不改优势。
    targets = (targets - targets.mean()).detach()
    advantages = advantages.detach()
    diagnostics = {}
    for _ in range(config.epochs):
        evaluated = [
            model.evaluate(graph, actions)
            for graph, actions in zip(rollout.graphs, rollout.action_indices)
        ]
        new_logs = torch.stack([item[0] for item in evaluated])
        values = torch.stack([item[1] for item in evaluated])
        entropy = torch.stack([item[2] for item in evaluated]).mean()
        ratio = joint_probability_ratio(new_logs, old_logs)
        unclipped = ratio * advantages
        clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages
        actor_loss = -torch.minimum(unclipped, clipped).mean()
        value_loss = (values - targets).square().mean()
        loss = (
            actor_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("PPO 损失出现非有限值，请减小更新幅度并检查联合概率比")
        optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("PPO 梯度出现非有限值")
        optimizer.step()
        diagnostics = {
            "loss": float(loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "gradient_norm": float(gradient_norm),
            "joint_ratio_min": float(ratio.min().detach()),
            "joint_ratio_max": float(ratio.max().detach()),
            "mean_reward": reward_baseline,
            "bootstrap_value": rollout.bootstrap_value,
        }
    return diagnostics


def _update_ordered(model, optimizer, rollout: Rollout, config: TrainConfig) -> dict:
    """基于连续物理时间 GAE 更新逐流 MAPPO（支持逐流裁剪与整轮联合裁剪对照）。"""
    device = next(model.parameters()).device
    rewards = torch.tensor(rollout.rewards, dtype=torch.float32, device=device)
    old_values = torch.tensor(rollout.values, dtype=torch.float32, device=device)
    durations = torch.tensor(rollout.durations, dtype=torch.float32, device=device)
    raw_advantages, targets = continuous_time_gae(
        rewards,
        old_values,
        durations,
        rollout.bootstrap_value,
        config.discount_rate,
        config.gae_lambda,
    )
    # Critic 必须拟合未标准化的物理团队回报；Actor 可选标准化优势以稳定步长。
    targets = targets.detach()
    raw_advantages = raw_advantages.detach()
    if (
        config.normalize_advantage
        and raw_advantages.numel() > 1
        and float(raw_advantages.std(unbiased=False)) > 1e-8
    ):
        actor_advantages = (raw_advantages - raw_advantages.mean()) / (
            raw_advantages.std(unbiased=False) + 1e-8
        )
    else:
        actor_advantages = raw_advantages

    target_var = float(targets.var(unbiased=False)) if targets.numel() > 1 else 0.0
    explained_var = (
        1.0 - float((targets - old_values).var(unbiased=False)) / target_var
        if target_var > 1e-12
        else 0.0
    )

    last_diag = {}
    for _ in range(config.epochs):
        values = torch.stack([model.value(graph) for graph in rollout.graphs])
        actor_sum = values.new_zeros(())
        entropy_sum = values.new_zeros(())
        total_flows = 0
        clipped_flows = 0
        clipped_by_k: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        approx_kl_sum = 0.0
        joint_abs_log_ratio_sum = 0.0
        non_empty_events = 0

        for samples, adv in zip(rollout.flow_samples, actor_advantages):
            k_flows = len(samples)
            if k_flows == 0:
                continue
            non_empty_events += 1
            event_log_diff = values.new_zeros(())
            for sample in samples:
                dist = model.masked_distribution(sample.graph, sample.flow_index, sample.mask)
                action = torch.tensor(sample.action_index, device=device)
                new_lp = dist.log_prob(action)
                log_diff = new_lp - sample.old_log_prob
                ratio = log_diff.exp()
                event_log_diff = event_log_diff + log_diff
                entropy_sum = entropy_sum + dist.entropy()

                if config.clip_mode == "per_flow":
                    clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon)
                    actor_sum = actor_sum + torch.minimum(ratio * adv, clipped * adv)
                    is_clipped = int(abs(float(ratio.detach()) - 1.0) > config.clip_epsilon)
                    clipped_flows += is_clipped
                    clipped_by_k[str(k_flows)][0] += is_clipped
                    clipped_by_k[str(k_flows)][1] += 1
                total_flows += 1
                approx_kl_sum += float(((ratio - 1.0) - log_diff).detach())

            joint_abs_log_ratio_sum += abs(float(event_log_diff.detach()))
            if config.clip_mode == "joint":
                joint_ratio = event_log_diff.exp()
                clipped_joint = joint_ratio.clamp(
                    1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
                )
                actor_sum = actor_sum + torch.minimum(joint_ratio * adv, clipped_joint * adv)
                is_clipped = int(abs(float(joint_ratio.detach()) - 1.0) > config.clip_epsilon)
                clipped_flows += is_clipped
                clipped_by_k[str(k_flows)][0] += is_clipped
                clipped_by_k[str(k_flows)][1] += 1

        actor_loss = -actor_sum / len(rewards)
        entropy = entropy_sum / len(rewards)
        value_loss = (values - targets).square().mean()
        loss = (
            actor_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("逐流 MAPPO 损失出现非有限值")
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()

        denom_clip = total_flows if config.clip_mode == "per_flow" else non_empty_events
        last_diag = {
            "loss": float(loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "gradient_norm": float(norm),
            "mean_reward": float(rewards.mean()),
            "bootstrap_value": rollout.bootstrap_value,
            "explained_variance": explained_var,
            "clip_fraction": (clipped_flows / denom_clip) if denom_clip > 0 else 0.0,
            "clip_fraction_by_k": {
                k: (cnt[0] / cnt[1]) for k, cnt in sorted(clipped_by_k.items(), key=lambda item: int(item[0]))
            },
            "approx_kl": (approx_kl_sum / total_flows) if total_flows > 0 else 0.0,
            "joint_log_ratio_abs_mean": (
                joint_abs_log_ratio_sum / non_empty_events if non_empty_events > 0 else 0.0
            ),
        }

    # 汇总本轮采样的轮内静态统计量（只保持比例、候选被掩码屏蔽比例、平均流数与解码耗时）
    all_samples = [s for event_samples in rollout.flow_samples for s in event_samples]
    total_cand = sum(s.total_candidates for s in all_samples)
    masked_cand = sum(s.masked_candidates for s in all_samples)
    only_keep_cnt = sum(1 for s in all_samples if s.only_keep)
    last_diag.update(
        mean_k_flows=(len(all_samples) / len(rollout.flow_samples)) if rollout.flow_samples else 0.0,
        only_keep_ratio=(only_keep_cnt / len(all_samples)) if all_samples else 0.0,
        masked_candidate_ratio=(masked_cand / total_cand) if total_cand > 0 else 0.0,
        mean_round_decode_ms=(
            sum(rollout.round_decode_ms) / len(rollout.round_decode_ms)
            if rollout.round_decode_ms
            else 0.0
        ),
    )
    return last_diag


def train(env, config: TrainConfig, output_dir: Path | str) -> dict:
    """训练当前环境并保存 checkpoint；调用方决定何时显式 reset。"""
    if config.order_mode != "legacy" and not env.config.event_driven:
        raise ValueError("逐流 MAPPO 训练需要启用 event_driven")
    order_rng = random.Random(config.order_seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [output_dir / name for name in ("checkpoint.pt", "training.jsonl", "summary.json")]
    if any(path.exists() for path in artifacts):
        raise FileExistsError(f"实验输出已存在，请指定新目录：{output_dir}")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = _resolve_device(config.device)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_num_threads)
    try:
        model = build_actor_critic(
            arch=config.arch,
            hidden_dim=config.hidden_dim,
            message_steps=config.message_steps,
            typed_critic=(config.order_mode != "legacy"),
            ablate_share=config.ablate_share,
            ablate_port=config.ablate_port,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        initial = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        initial_actor = torch.cat([
            p.detach().flatten().clone()
            for name, p in model.named_parameters()
            if name.startswith("actor_")
        ])
        initial_time = env.time
        history = []
        with artifacts[1].open("x", encoding="utf-8") as log_file:
            for update_index in range(config.updates):
                rollout = collect_rollout(env, model, config.rollout_steps, config, order_rng)
                metrics = _update(model, optimizer, rollout, config)
                metrics.update(
                    update=update_index + 1,
                    environment_time=env.time,
                    steps=(update_index + 1) * config.rollout_steps,
                )
                history.append(metrics)
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
        final = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        final_actor = torch.cat([
            p.detach().flatten().clone()
            for name, p in model.named_parameters()
            if name.startswith("actor_")
        ])
        algo_name = (
            "average_reward_graph_joint_ppo_prototype"
            if config.order_mode == "legacy"
            else f"continuous_time_sequential_{config.arch}_mappo"
        )
        summary = {
            "algorithm": algo_name,
            "config": asdict(config),
            "resolved_device": str(device),
            "initial_environment_time": initial_time,
            "final_environment_time": env.time,
            "total_steps": config.rollout_steps * config.updates,
            "final_step_index": env.observe().step_index,
            "parameter_l2_change": float((final - initial).norm().cpu()),
            "actor_parameter_l2_change": float((final_actor - initial_actor).norm().cpu()),
            "last_update": history[-1],
        }
        if hasattr(env, "summary"):
            summary["environment"] = env.summary()
        environment_config = asdict(env.config) if is_dataclass(env.config) else vars(env.config).copy()
        summary["environment_config"] = environment_config
        scenario_config = getattr(env, "scenario_config", None)
        summary["scenario_config"] = scenario_config
        torch.save(
            {
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "config": asdict(config),
                "environment_config": environment_config,
                "scenario_config": scenario_config,
                "allow_rejection": bool(env.config.allow_rejection),
                "summary": summary,
            },
            artifacts[0],
        )
        artifacts[2].write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return summary
    finally:
        torch.set_num_threads(previous_threads)


class LoadedPolicy:
    """提供与基线一致的评估接口，自动按检查点对应的架构与顺序协议运行。"""

    def __init__(
        self,
        model,
        allow_rejection: bool,
        deterministic: bool,
        environment_config: dict | None = None,
        scenario_config: dict | None = None,
        order_mode: str = "legacy",
        order_seed: int = 17,
        btrdr_candidates: bool = False,
        *,
        arch: str = "legacy_homo",
        use_lookahead: bool = True,
    ):
        self.model = model.eval()
        self.allow_rejection = allow_rejection
        self.deterministic = deterministic
        self.environment_config = environment_config
        self.scenario_config = scenario_config
        self.order_mode = order_mode
        self.order_rng = random.Random(order_seed)
        self.btrdr_candidates = btrdr_candidates
        self.arch = arch
        self.use_lookahead = use_lookahead

    def step(self, env, snapshot):
        """按权重对应的执行协议推进环境，避免顺序策略落到旧仲裁器。"""
        if self.order_mode == "legacy":
            return env.step(self.select(snapshot))
        if self.btrdr_candidates:
            snapshot = btrdr_candidate_snapshot(
                snapshot,
                processing_s=env.config.relay_processing_s,
                use_lookahead=self.use_lookahead,
            )
        with torch.no_grad():
            order, actions, _ = sample_round(
                env,
                self.model,
                snapshot,
                self.order_rng,
                self.order_mode,
                self.deterministic,
                arch=self.arch,
                use_lookahead=self.use_lookahead,
            )
        return env.step(actions, order=order)

    def select(self, snapshot):
        if self.order_mode != "legacy":
            raise ValueError("逐流策略需要调用 step(env, snapshot) 以核验轮内资源")
        with torch.no_grad():
            return self.model.act(
                build_graph(snapshot, self.allow_rejection),
                deterministic=self.deterministic,
            ).actions


def _migrate_legacy_hetero_state(
    state_dict: dict[str, torch.Tensor], hidden_dim: int
) -> dict[str, torch.Tensor]:
    """将旧版 10 维流特征异构检查点（R3/R2）的首层权重无损迁移至当前流特征维度。

    旧版 phi_f 输入拼接为 [x_flow(10), pooled_paths(H)]；新版为 [x_flow(15), pooled_paths(H)]。
    迁移时保留前 10 列、在中间 [10:15] 补零，并将旧路径池化列顺移至 [15:]，保持前向数值严格等价。
    """
    if HETERO_FLOW_DIM == LEGACY_HETERO_FLOW_DIM:
        return state_dict
    migrated = dict(state_dict)
    legacy_cols = LEGACY_HETERO_FLOW_DIM + hidden_dim
    target_cols = HETERO_FLOW_DIM + hidden_dim
    for key in ("actor_encoder.phi_f.0.weight", "critic_encoder.phi_f.0.weight"):
        weight = migrated.get(key)
        if weight is None or weight.shape != (hidden_dim, legacy_cols):
            continue
        padded = weight.new_zeros((hidden_dim, target_cols))
        padded[:, :LEGACY_HETERO_FLOW_DIM] = weight[:, :LEGACY_HETERO_FLOW_DIM]
        padded[:, HETERO_FLOW_DIM:] = weight[:, LEGACY_HETERO_FLOW_DIM:]
        migrated[key] = padded
    return migrated


def load_policy(
    checkpoint: Path | str,
    allow_rejection: bool | None = None,
    deterministic: bool = True,
    order_seed: int | None = None,
    *,
    device: str = "cpu",
) -> LoadedPolicy:
    """读取本框架生成的权重，兼容历史同构检查点、旧 10 维异构检查点与当前 v12 异构双通路检查点。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = TrainConfig(**saved["config"])
    typed_critic = False
    if config.arch == "legacy_homo":
        typed_critic = (
            saved["model_state"]["critic_head.0.weight"].shape[1] == 3 * config.hidden_dim + 3
        )
    state_dict = saved["model_state"]
    if config.arch in ("r3_hetero", "r2_attention"):
        state_dict = _migrate_legacy_hetero_state(state_dict, config.hidden_dim)
    target_device = _resolve_device(device)
    model = build_actor_critic(
        arch=config.arch,
        hidden_dim=config.hidden_dim,
        message_steps=config.message_steps,
        typed_critic=typed_critic,
        ablate_share=config.ablate_share,
        ablate_port=config.ablate_port,
    ).to(target_device)
    model.load_state_dict(state_dict)
    if allow_rejection is None:
        allow_rejection = saved.get("allow_rejection", True)
    return LoadedPolicy(
        model,
        allow_rejection,
        deterministic,
        saved.get("environment_config"),
        saved.get("scenario_config"),
        config.order_mode,
        config.order_seed if order_seed is None else order_seed,
        saved["config"].get("btrdr_candidates", False),
        arch=config.arch,
        use_lookahead=config.use_lookahead,
    )
