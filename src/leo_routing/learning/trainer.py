"""连续物理时间异构图多智能体 PPO（GNN–MAPPO）训练与评估器。

对齐论文 v12 第 IV–V 节：
1. 支持两种异构图架构：r3_hetero（双通路异构图主方法）与 r2_attention（无关系注意力对照）；
2. 逐流顺序采样与临时资源核验：支持随机排列 / 到达顺序 / 逆序，严保 0 物理违例；
3. 连续物理时间 GAE（式(34)–(35)）：Critic 拟合未标准化团队回报，Actor 支持优势标准化、
   逐流裁剪（式(37)）与整轮联合概率比裁剪（Proto-Order 对照），并输出完整机制诊断指标。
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

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_node_sequence
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from .graph import (
    HETERO_DEMAND_DIM,
    HETERO_EDGE_DIM,
    HETERO_FLOW_DIM,
    HETERO_GLOBAL_DIM,
    HETERO_PATH_DIM,
    HETERO_PATH_EDGE_DIM,
    HETERO_TERMINAL_DIM,
    LEGACY_HETERO_EDGE_DIM,
    LEGACY_HETERO_FLOW_DIM_V1,
    LEGACY_HETERO_FLOW_DIM_V2,
    LEGACY_HETERO_PATH_DIM,
    LEGACY_HETERO_TERMINAL_DIM,
    RoundGraphCache,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from .hetero_model import build_actor_critic
from .local_credit import (
    VALID_LOCAL_CREDIT_MODES,
    compute_crossfitted_local_advantages,
    compute_local_neighbors,
    compute_rollout_local_stats,
    extract_flow_state_flags,
)
from .peer_opp import compute_critic_bw_flow_features, compute_peer_opp_features
from .rollout import Rollout, continuous_time_gae

LEGACY_HETERO_FLOW_DIM = LEGACY_HETERO_FLOW_DIM_V1

if TYPE_CHECKING:
    from leo_routing.core.environment import RoutingEnv


@dataclass(frozen=True)
class TrainConfig:
    """论文 v12 连续物理时间异构图 GNN–MAPPO 训练超参数配置。"""

    rollout_steps: int = 32
    updates: int = 2
    epochs: int = 2
    learning_rate: float = 3e-4
    critic_learning_rate: float | None = None
    hidden_dim: int = 32
    gae_lambda: float = 0.95
    # 默认沿用历史逐事件迹与固定事件 rollout；启用时以物理秒为单位。
    gae_decay_rate: float | None = None
    rollout_physical_seconds: float | None = None
    rollout_event_cap: int = 256
    train_event_budget: int | None = None
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 7
    torch_num_threads: int = 1
    order_mode: str = "random"
    order_seed: int = 17
    discount_rate: float = 0.01
    btrdr_candidates: bool = True
    arch: str = "r3_hetero"
    ablate_share: bool = False
    ablate_port: bool = False
    # P0-2 / P0-3 异构图池化、统一动作头与竞争感知 Critic 开关（默认全开；设 False 可用于逐模块消融）
    enable_alt_pool: bool = True
    enable_bottleneck_pool: bool = True
    enable_unified_head: bool = True
    enable_critic_comp_readout: bool = True
    use_lookahead: bool = True
    normalize_advantage: bool = True
    clip_mode: str = "per_flow"
    device: str = "cpu"
    compact_graph: bool | None = None
    # 可选 BTRDR-Rand 训练预热物理时长（秒）；>0 时跳过空网 0→稳态爬坡期，避免失真 Critic 估值
    warmup_seconds: float = 0.0
    # 每个 PPO epoch 内将采集批次随机划分为多少个 minibatch 分别执行梯度裁剪与参数更新（默认 1 保持与全批更新完全兼容）
    num_minibatches: int = 1
    # BTRDR-Rand 行为克隆（BC）预热采集的决策轮数（0 表示关闭；>0 时在 PPO 前先对齐专家基础守恒行为）
    bc_warmup_steps: int = 0
    # 行为克隆预热的优化轮数与学习率
    bc_epochs: int = 8
    bc_learning_rate: float = 2e-3
    # 前若干次 PPO update 冻结 Actor 仅训练 Critic，防止初期高方差估值冲散 BC 策略
    critic_warmup_updates: int = 0
    # 可选按真实交互事件数对齐 Critic 独立预热期（物理时长模式下各轮事件数可变，设 None 沿用 critic_warmup_updates）
    critic_warmup_events: int | None = None
    # 诊断默认关闭；两个 R3 分块上限为空时沿用设备自适应规则。
    profile_collect: bool = False
    r3_chunk_size: int | None = None
    r3_max_demands_per_chunk: int | None = None
    # 仅训练期生效的奖励塑形权重覆写（None 表示沿用环境原始 weights）；评估与落盘检查点始终保留纯净原始权重
    train_switch_weight: float | None = None
    train_pat_start_weight: float | None = None
    # 训练期冷建链塑形末轮退火目标权重（None 表示全程保持 train_pat_start_weight 常量）
    train_pat_start_weight_final: float | None = None
    # 冷建链塑形权重开始线性退火的训练进度比例（0.5 表示前半程维持初值、后半程线性退火至 final）
    train_pat_start_anneal_start_ratio: float = 0.5
    # 冷建链塑形权重线性退火结束的训练进度比例（默认 1.0 保持旧行为；设为 0.5 等可提前结束退火，后半程保持终值常量）
    train_pat_start_anneal_end_ratio: float = 1.0
    # 训练期切换塑形豁免阈值（秒）：对服务路径剩余寿命 ≤ 该阈值且未传完的流免除 switch 惩罚
    train_switch_exempt_proactive_s: float | None = None
    # Actor 解冻后线性学习率预热轮数与逐步衰减的 BC 锚定 KL 正则系数
    actor_warmup_updates: int = 0
    bc_kl_coef: float = 0.0
    # 首个 rollout 后按经验成本率将 Critic 末层偏置对齐至稳态连续折扣价值 V0 = r_rate / beta，消除零初值乐观偏差与 Δt 套利
    critic_steady_state_init: bool = False
    # 在支持 BF16 的 CUDA 设备上启用混合精度前向（Tensor Core 加速），数值归约与损失仍保持 FP32
    use_amp_bf16: bool = True
    # 仅用于并行 R3 基线。缺省值保持历史检查点行为，0 倍学习率表示完成预训练后冻结编码器。
    critic_readout_fp32: bool = False
    advantage_mode: str = "legacy"
    actor_encoder_lr_scale: float = 1.0
    # 基线引导残差 Actor 先验偏置 β0 (>0 时在当前 BTRDR 参考动作槽注入 β0，使起点等价 BTRDR-Rand)
    btrdr_residual_prior: float = 0.0
    # 构造 BTRDR 参考动作所用的主动切换触发阈值（秒）
    btrdr_proactive_trigger_s: float = 5.0
    # 安全跳过阈值 τ_safe（秒）：在服无 target 且剩余寿命 > τ_safe 或能传完尾包时直接走 KEEP 快路径
    safe_keep_min_life_s: float | None = None
    # 训练期跳过仅有唯一合法动作（num_valid == 1）的流：其 Actor 梯度严格为 0，省去构图/推理/IPC/反传开销
    skip_forced_actor_samples: bool = True
    # R3 架构在训练采样与 BC/CF 阶段直接构造并保存单流数学等价局部依赖子图（保留全局 Critic 全图）
    use_local_actor_graph: bool = True
    # 并行训练中使每个有真实选择的事件获得同等总优势权重。
    actor_equal_active_event_weight: bool = False
    # 反事实成对排序预训练数据路径与超参数（None 表示关闭）
    cf_dataset_path: str | None = None
    cf_pretrain_epochs: int = 25
    cf_pretrain_lr: float = 1e-3
    cf_gain_threshold: float = 2.0
    # 双窗标签用于原始方案；长期优先方案独立计算两窗排序损失。
    cf_long_horizon_ranking: bool = False
    cf_temperature: float = 10.0
    cf_residual_l2: float = 1e-3
    cf_kl_coef: float = 0.0
    # 可选直接复用同架构/同配置预训练产物（after_bc.pt / after_cf.pt），超参扫描时免除重复预热开销
    init_bc_checkpoint: str | None = None
    init_cf_checkpoint: str | None = None
    # ======================== Track 2（默认关闭的可选实验开关） ========================
    # 5.2 Worker 动态步数负载均衡：按上一轮各 worker 每事件耗时的 EMA 反比调整本轮事件数，保持总事件预算一致
    dynamic_worker_steps: bool = False
    # 物理窗负载均衡属于可选训练实验：总目标秒数恒定，各轨迹的截断位置会改变。
    physical_window_schedule: str = "fixed"
    dynamic_worker_min_ratio: float = 0.5
    dynamic_worker_max_ratio: float = 1.5
    dynamic_worker_ema_alpha: float = 0.5
    # 5.3 采样与更新异步重叠（1-step off-policy）：GPU 更新第 k 批的同时，CPU worker 使用旧权重并行采样第 k+1 批
    async_rollout_overlap: bool = False
    # 异步滞后采样可选裁剪阈值（None 表示沿用 clip_epsilon）
    async_clip_epsilon: float | None = None
    # 共享窗口每次续领的物理秒数。默认沿用标称窗口的十分之一，旧配置行为不变。
    # 对具有整秒决策时钟的 Heavy 场景，可配合整数上下限设置为 1 秒，减少跨事件超采。
    shared_window_increment_s: float | None = None
    # 方案 1：逐流局域子团队优势信用分配（0.0 表示关闭，保持纯团队优势）
    local_credit_weight: float = 0.0
    local_credit_mode: str = "terminal_top3"
    local_credit_decay_rate: float = 0.05
    local_credit_min_horizon_s: float = 2.0
    # Track A：零初始化因果同伴机会成本残差头与 PPO 配方调度开关
    enable_peer_opp_head: bool = False
    peer_opp_dim: int = 8
    center_expiring_peer_opp: bool = False
    peer_expiring_trigger_s: float = 10.0
    # 分层动作概率分解头：保持大类探索概率与候选路径数量解耦，无硬掩码下消除初始切换风暴
    enable_hierarchical_head: bool = False
    # 分层动作类别偏置初值，4 态依次为：稳态留守、临期切换、待接入建链、已有目标在建；
    # 6 态额外补充：[4] 降速可扩带宽迁移态、[5] 同伴解堵协同让路态
    hier_route_bias_init: tuple[float, ...] = (-3.5, 1.5, 2.0, -2.5)
    # 场景 B Wave 2 扩展开关：Critic 真实瓶颈带宽支路、PeerOpp 线性先验尺度、临期主动预切 PAT 塑形豁免
    enable_critic_bw_head: bool = False
    peer_opp_bw_prior_scale: float = 0.0
    train_pat_exempt_proactive: bool = False
    # 方案 A：仅对“原在建目标健康且预计按期就绪、却仍改切冷链”的临期重选动作取消豁免
    train_retarget_charge_viable_target: bool = False
    # 方案 C：训练期 FOU 扫描驻留时长随机化倍率区间 (low, high)；None 表示保持 1.0× 不变
    train_pat_dwell_scale_range: tuple[float, float] | None = None
    # Wave 3 调优：12 维同伴残差头独立学习率倍率，以及仅清空同伴维度、保留自身带宽的公平消融开关
    actor_peer_head_lr_scale: float = 1.0
    ablate_peer_opp_peer_cols: bool = False
    # 第三组单因素消融。保留原维度、图消息及六态门控，只在修正头前屏蔽等待代价。
    ablate_peer_wait: bool = False
    entropy_coefficient_final: float | None = None
    lr_schedule: str = "constant"
    actor_lr_min_ratio: float = 0.1
    actor_encoder_lr_scale_after: float | None = None
    actor_encoder_lr_switch_actor_step: int | None = None
    # 纯 RL 防过载漂移与防初期切换风暴开关（默认关闭以保持完全向后兼容）
    reset_env_every_updates: int | None = None
    init_keep_logit_bias: float = 0.0

    def __post_init__(self):
        if self.order_mode not in ("random", "arrival", "reverse"):
            raise ValueError("未知轮内排序模式：须为 random、arrival 或 reverse")
        if self.arch not in ("r3_hetero", "r2_attention"):
            raise ValueError("arch 必须是 r3_hetero 或 r2_attention")
        if self.clip_mode not in ("per_flow", "joint"):
            raise ValueError("clip_mode 必须是 per_flow 或 joint")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device 必须是 cpu、cuda 或 auto")
        if not math.isfinite(self.discount_rate) or self.discount_rate <= 0:
            raise ValueError("discount_rate 必须为有限正数")
        for name in (
            "rollout_steps",
            "updates",
            "epochs",
            "hidden_dim",
            "torch_num_threads",
            "num_minibatches",
            "bc_epochs",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if (
            isinstance(self.bc_warmup_steps, bool)
            or not isinstance(self.bc_warmup_steps, int)
            or self.bc_warmup_steps < 0
        ):
            raise ValueError("bc_warmup_steps 必须是非负整数")
        if (
            isinstance(self.critic_warmup_updates, bool)
            or not isinstance(self.critic_warmup_updates, int)
            or self.critic_warmup_updates < 0
        ):
            raise ValueError("critic_warmup_updates 必须是非负整数")
        if self.critic_warmup_events is not None and (
            isinstance(self.critic_warmup_events, bool)
            or not isinstance(self.critic_warmup_events, int)
            or self.critic_warmup_events < 0
        ):
            raise ValueError("critic_warmup_events 必须是 None 或非负整数")
        for name in ("r3_chunk_size", "r3_max_demands_per_chunk"):
            value = getattr(self, name)
            if value is not None and (
                self.arch != "r3_hetero" or type(value) is not int or value <= 0
            ):
                raise ValueError(f"{name} 仅支持 R3，且必须是正整数或 None")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("gae_lambda 或 clip_epsilon 超出有效范围")
        if self.gae_decay_rate is not None and not 0 <= self.gae_decay_rate < float("inf"):
            raise ValueError("gae_decay_rate 必须为有限非负数")
        if self.rollout_physical_seconds is not None and not 0 < self.rollout_physical_seconds < float("inf"):
            raise ValueError("rollout_physical_seconds 必须为有限正数")
        if type(self.rollout_event_cap) is not int or self.rollout_event_cap < 1:
            raise ValueError("rollout_event_cap 必须为正整数")
        if self.train_event_budget is not None and (
            type(self.train_event_budget) is not int or self.train_event_budget < 1
        ):
            raise ValueError("train_event_budget 必须为正整数")
        for name in ("learning_rate", "max_grad_norm", "bc_learning_rate"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        if not math.isfinite(self.warmup_seconds) or self.warmup_seconds < 0.0:
            raise ValueError("warmup_seconds 必须是非负有限数")
        if self.critic_learning_rate is not None and (
            not math.isfinite(self.critic_learning_rate) or self.critic_learning_rate <= 0
        ):
            raise ValueError("critic_learning_rate 必须是 None 或有限正数")
        for name in ("entropy_coefficient", "value_coefficient"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} 必须是有限非负数")
        for name in ("btrdr_residual_prior", "btrdr_proactive_trigger_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} 必须是有限非负数")
        for name in (
            "train_switch_weight",
            "train_pat_start_weight",
            "train_pat_start_weight_final",
            "train_switch_exempt_proactive_s",
            "safe_keep_min_life_s",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} 必须是 None 或有限非负数")
        if (
            isinstance(self.train_pat_start_anneal_start_ratio, bool)
            or not isinstance(self.train_pat_start_anneal_start_ratio, (int, float))
            or not math.isfinite(self.train_pat_start_anneal_start_ratio)
            or not (0.0 <= float(self.train_pat_start_anneal_start_ratio) <= 1.0)
        ):
            raise ValueError("train_pat_start_anneal_start_ratio 必须在 [0.0, 1.0] 内")
        if (
            isinstance(self.train_pat_start_anneal_end_ratio, bool)
            or not isinstance(self.train_pat_start_anneal_end_ratio, (int, float))
            or not math.isfinite(self.train_pat_start_anneal_end_ratio)
            or not (0.0 <= float(self.train_pat_start_anneal_end_ratio) <= 1.0)
        ):
            raise ValueError("train_pat_start_anneal_end_ratio 必须在 [0.0, 1.0] 内")
        if float(self.train_pat_start_anneal_end_ratio) < float(self.train_pat_start_anneal_start_ratio):
            raise ValueError("train_pat_start_anneal_end_ratio 不能小于 train_pat_start_anneal_start_ratio")
        if (
            isinstance(self.actor_warmup_updates, bool)
            or not isinstance(self.actor_warmup_updates, int)
            or self.actor_warmup_updates < 0
        ):
            raise ValueError("actor_warmup_updates 必须是非负整数")
        if (
            isinstance(self.bc_kl_coef, bool)
            or not isinstance(self.bc_kl_coef, (int, float))
            or not math.isfinite(self.bc_kl_coef)
            or self.bc_kl_coef < 0.0
        ):
            raise ValueError("bc_kl_coef 必须是有限非负数")
        if not isinstance(self.critic_steady_state_init, bool):
            raise ValueError("critic_steady_state_init 必须是布尔值")
        if not isinstance(self.critic_readout_fp32, bool):
            raise ValueError("critic_readout_fp32 必须为布尔值")
        if self.advantage_mode not in ("legacy", "pooled", "history_rms"):
            raise ValueError("未知 advantage_mode")
        if self.advantage_mode != "legacy" and not self.normalize_advantage:
            raise ValueError("显式优势模式需要开启 normalize_advantage")
        if not 0 <= self.actor_encoder_lr_scale <= 1:
            raise ValueError("actor_encoder_lr_scale 需在 0 和 1 之间")
        if not isinstance(self.use_amp_bf16, bool):
            raise ValueError("use_amp_bf16 必须是布尔值")
        if not isinstance(self.skip_forced_actor_samples, bool):
            raise ValueError("skip_forced_actor_samples 必须是布尔值")
        if not isinstance(self.use_local_actor_graph, bool):
            raise ValueError("use_local_actor_graph 必须是布尔值")
        for name in ("enable_alt_pool", "enable_bottleneck_pool", "enable_unified_head", "enable_critic_comp_readout"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} 必须是布尔值")
        if not isinstance(self.dynamic_worker_steps, bool):
            raise ValueError("dynamic_worker_steps 必须是布尔值")
        if self.physical_window_schedule not in ("fixed", "forecast", "shared_budget") or (
            self.physical_window_schedule != "fixed" and self.rollout_physical_seconds is None
        ):
            raise ValueError("物理窗口调度须为 fixed、forecast 或 shared_budget，动态模式需要物理窗口")
        increment = self.shared_window_increment_s
        if increment is not None and (
            isinstance(increment, bool) or not isinstance(increment, (int, float))
            or not math.isfinite(increment) or increment <= 1e-10
        ):
            raise ValueError("shared_window_increment_s 须为超过共享余额容差 1e-10 的有限秒数")
        for name in ("dynamic_worker_min_ratio", "dynamic_worker_max_ratio", "dynamic_worker_ema_alpha"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} 必须是有限数值")
        if not (0.0 < float(self.dynamic_worker_min_ratio) <= 1.0 <= float(self.dynamic_worker_max_ratio)):
            raise ValueError("需满足 0 < dynamic_worker_min_ratio <= 1 <= dynamic_worker_max_ratio")
        if not (0.0 < float(self.dynamic_worker_ema_alpha) <= 1.0):
            raise ValueError("dynamic_worker_ema_alpha 必须在 (0, 1] 内")
        if not isinstance(self.async_rollout_overlap, bool):
            raise ValueError("async_rollout_overlap 必须是布尔值")
        if self.async_clip_epsilon is not None and (
            isinstance(self.async_clip_epsilon, bool)
            or not isinstance(self.async_clip_epsilon, (int, float))
            or not math.isfinite(self.async_clip_epsilon)
            or float(self.async_clip_epsilon) <= 0.0
        ):
            raise ValueError("async_clip_epsilon 必须是 None 或有限正数")
        if self.actor_equal_active_event_weight and (
            not self.skip_forced_actor_samples or self.clip_mode != "per_flow"
        ):
            raise ValueError("等事件 Actor 权重要求按流裁剪且跳过强迫样本")
        if self.cf_dataset_path is not None and (not isinstance(self.cf_dataset_path, str) or not self.cf_dataset_path.strip()):
            raise ValueError("cf_dataset_path 必须是 None 或非空字符串")
        if isinstance(self.cf_pretrain_epochs, bool) or not isinstance(self.cf_pretrain_epochs, int) or self.cf_pretrain_epochs <= 0:
            raise ValueError("cf_pretrain_epochs 必须是正整数")
        for name in ("cf_pretrain_lr", "cf_temperature"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} 必须是有限正数")
        for name in ("cf_gain_threshold", "cf_residual_l2", "cf_kl_coef"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} 必须是有限非负数")
        if (
            isinstance(self.local_credit_weight, bool)
            or not isinstance(self.local_credit_weight, (int, float))
            or not math.isfinite(self.local_credit_weight)
            or not 0.0 <= float(self.local_credit_weight) <= 1.0
        ):
            raise ValueError("local_credit_weight 必须是 [0, 1] 内的有限数值")
        if self.local_credit_mode not in VALID_LOCAL_CREDIT_MODES:
            raise ValueError(f"未知 local_credit_mode：{self.local_credit_mode}")
        if float(self.local_credit_weight) > 0.0 and self.clip_mode != "per_flow":
            raise ValueError("启用局域信用分配要求 clip_mode == 'per_flow'")
        if (
            isinstance(self.local_credit_decay_rate, bool)
            or not isinstance(self.local_credit_decay_rate, (int, float))
            or not math.isfinite(self.local_credit_decay_rate)
            or float(self.local_credit_decay_rate) < 0.0
        ):
            raise ValueError("local_credit_decay_rate 必须是有限非负数")
        if (
            isinstance(self.local_credit_min_horizon_s, bool)
            or not isinstance(self.local_credit_min_horizon_s, (int, float))
            or not math.isfinite(self.local_credit_min_horizon_s)
            or float(self.local_credit_min_horizon_s) <= 0.0
        ):
            raise ValueError("local_credit_min_horizon_s 必须是有限正数")
        if not isinstance(self.enable_peer_opp_head, bool):
            raise ValueError("enable_peer_opp_head 必须是布尔值")
        if isinstance(self.peer_opp_dim, bool) or not isinstance(self.peer_opp_dim, int) or self.peer_opp_dim <= 0:
            raise ValueError("peer_opp_dim 必须是正整数")
        if not isinstance(self.center_expiring_peer_opp, bool):
            raise ValueError("center_expiring_peer_opp 必须是布尔值")
        if (
            isinstance(self.peer_expiring_trigger_s, bool)
            or not isinstance(self.peer_expiring_trigger_s, (int, float))
            or not math.isfinite(self.peer_expiring_trigger_s)
            or float(self.peer_expiring_trigger_s) <= 0.0
        ):
            raise ValueError("peer_expiring_trigger_s 必须是有限正数")
        if not isinstance(self.enable_hierarchical_head, bool):
            raise ValueError("enable_hierarchical_head 必须是布尔值")
        if not isinstance(self.enable_critic_bw_head, bool):
            raise ValueError("enable_critic_bw_head 必须是布尔值")
        if (
            isinstance(self.peer_opp_bw_prior_scale, bool)
            or not isinstance(self.peer_opp_bw_prior_scale, (int, float))
            or not math.isfinite(self.peer_opp_bw_prior_scale)
            or float(self.peer_opp_bw_prior_scale) < 0.0
        ):
            raise ValueError("peer_opp_bw_prior_scale 必须是非负有限数")
        if not isinstance(self.train_pat_exempt_proactive, bool):
            raise ValueError("train_pat_exempt_proactive 必须是布尔值")
        if not isinstance(self.train_retarget_charge_viable_target, bool):
            raise ValueError("train_retarget_charge_viable_target 必须是布尔值")
        if self.train_pat_dwell_scale_range is not None:
            if (
                not isinstance(self.train_pat_dwell_scale_range, (tuple, list))
                or len(self.train_pat_dwell_scale_range) != 2
            ):
                raise ValueError("train_pat_dwell_scale_range 必须是 None 或长度为 2 的正数区间")
            lo_raw, hi_raw = self.train_pat_dwell_scale_range
            if (
                isinstance(lo_raw, bool)
                or isinstance(hi_raw, bool)
                or not isinstance(lo_raw, (int, float))
                or not isinstance(hi_raw, (int, float))
            ):
                raise ValueError("train_pat_dwell_scale_range 端点必须是有限正实数")
            lo, hi = float(lo_raw), float(hi_raw)
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
                raise ValueError("train_pat_dwell_scale_range 须满足 0 < low <= high 且为有限数")
            object.__setattr__(self, "train_pat_dwell_scale_range", (lo, hi))
        if (
            isinstance(self.actor_peer_head_lr_scale, bool)
            or not isinstance(self.actor_peer_head_lr_scale, (int, float))
            or not math.isfinite(self.actor_peer_head_lr_scale)
            or float(self.actor_peer_head_lr_scale) <= 0.0
        ):
            raise ValueError("actor_peer_head_lr_scale 必须是有限正数")
        if not isinstance(self.ablate_peer_wait, bool):
            raise ValueError("ablate_peer_wait 必须是布尔值")
        if self.ablate_peer_wait and (
            not self.enable_peer_opp_head or self.peer_opp_dim != 13
            or self.ablate_peer_opp_peer_cols or self.ablate_share or self.ablate_port
        ):
            raise ValueError("单独屏蔽等待代价要求保留 13 维修正头和两个图消息通道")
        if not isinstance(self.ablate_peer_opp_peer_cols, bool):
            raise ValueError("ablate_peer_opp_peer_cols 必须是布尔值")
        if isinstance(self.hier_route_bias_init, (str, bytes)) or not isinstance(
            self.hier_route_bias_init, (tuple, list)
        ) or len(self.hier_route_bias_init) not in (4, 6):
            raise ValueError("hier_route_bias_init 必须是长度为 4 或 6 的数值序列")
        parsed_biases: list[float] = []
        for item in self.hier_route_bias_init:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                raise ValueError("hier_route_bias_init 的每个元素都必须是有限浮点数")
            parsed_biases.append(float(item))
        object.__setattr__(self, "hier_route_bias_init", tuple(parsed_biases))
        if self.entropy_coefficient_final is not None and (
            isinstance(self.entropy_coefficient_final, bool)
            or not isinstance(self.entropy_coefficient_final, (int, float))
            or not math.isfinite(self.entropy_coefficient_final)
            or float(self.entropy_coefficient_final) < 0.0
        ):
            raise ValueError("entropy_coefficient_final 必须是 None 或有限非负数")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule 必须是 'constant' 或 'cosine'")
        if (
            isinstance(self.actor_lr_min_ratio, bool)
            or not isinstance(self.actor_lr_min_ratio, (int, float))
            or not math.isfinite(self.actor_lr_min_ratio)
            or not (0.0 < float(self.actor_lr_min_ratio) <= 1.0)
        ):
            raise ValueError("actor_lr_min_ratio 必须在 (0, 1] 内")
        if self.actor_encoder_lr_scale_after is not None and (
            isinstance(self.actor_encoder_lr_scale_after, bool)
            or not isinstance(self.actor_encoder_lr_scale_after, (int, float))
            or not math.isfinite(self.actor_encoder_lr_scale_after)
            or float(self.actor_encoder_lr_scale_after) < 0.0
        ):
            raise ValueError("actor_encoder_lr_scale_after 必须是 None 或有限非负数")
        if self.actor_encoder_lr_switch_actor_step is not None and (
            isinstance(self.actor_encoder_lr_switch_actor_step, bool)
            or not isinstance(self.actor_encoder_lr_switch_actor_step, int)
            or self.actor_encoder_lr_switch_actor_step <= 0
        ):
            raise ValueError("actor_encoder_lr_switch_actor_step 必须是 None 或正整数")
        if self.reset_env_every_updates is not None and (
            isinstance(self.reset_env_every_updates, bool)
            or not isinstance(self.reset_env_every_updates, int)
            or self.reset_env_every_updates <= 0
        ):
            raise ValueError("reset_env_every_updates 必须是 None 或正整数")
        if (
            isinstance(self.init_keep_logit_bias, bool)
            or not isinstance(self.init_keep_logit_bias, (int, float))
            or not math.isfinite(self.init_keep_logit_bias)
        ):
            raise ValueError("init_keep_logit_bias 必须是有限浮点数")


def split_actor_critic_params(
    model: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """按参数名前缀严格拆分 Actor 与 Critic 参数组，供独立优化与独立梯度裁剪使用。"""
    actor_params: list[torch.nn.Parameter] = []
    critic_params: list[torch.nn.Parameter] = []
    unassigned: list[str] = []
    for name, param in model.named_parameters():
        if name.startswith("actor_"):
            actor_params.append(param)
        elif name.startswith("critic_"):
            critic_params.append(param)
        else:
            unassigned.append(name)
    if unassigned:
        raise ValueError(f"存在未归属 Actor/Critic 的模型参数：{unassigned}")
    if not actor_params or not critic_params:
        raise ValueError("Actor 或 Critic 参数组为空，无法解耦优化")
    return actor_params, critic_params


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
    only_keep_or_cancel: bool = False
    masked_candidates: int = 0
    total_candidates: int = 0
    distinct_node_sequences: int = 0
    btrdr_ref_slot: int = -1
    peer_opp_features: torch.Tensor | None = None


def _resolve_device(device_spec: str) -> torch.device:
    """解析运行设备；当显式要求 cuda 但不可用时直接报错。"""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置指定 device='cuda'，但当前环境中 CUDA 不可用")
    return torch.device(device_spec)


def _is_safe_stable_keep(
    snapshot,
    fid: int,
    safe_keep_min_life_s: float | None,
    use_lookahead: bool,
) -> bool:
    """判断在服稳态流是否可安全走 KEEP 快路径（跳过 8 路预检与子图 GNN 推理）。"""
    if safe_keep_min_life_s is None or not use_lookahead:
        return False
    flow = snapshot.flows.get(fid)
    if flow is None or flow.service_path is None or flow.target_path is not None:
        return False
    min_life = min(
        (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
        default=0.0,
    )
    rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
    return min_life > float(safe_keep_min_life_s) or rem_tx <= min_life


def _select_action_index(
    distribution,
    *,
    deterministic: bool,
    enable_hierarchical_head: bool,
    has_cancel: bool,
) -> torch.Tensor:
    """根据策略类别选择采样或确定性贪心动作；对分层动作头执行两阶段分层贪心解码。

    分层策略将动作分解为“动作大类 (KEEP / CANCEL / ROUTE)”与“具体候选路径”；
    若在确定性评估下直接对展平向量做 argmax，M 条候选路径会将 ROUTE 总概率均摊为 1/M，
    致使 P(ROUTE)=70% 时单条路径概率仅 8.75% 而不敌 KEEP 的 30%。两阶段贪心先比
    P(ROUTE)=sum_{p} P(p) 与 P(KEEP)/P(CANCEL)，确认切入 ROUTE 后再选路径内部最优槽位。
    """
    if not deterministic:
        return distribution.sample()
    if not enable_hierarchical_head:
        return distribution.probs.argmax()

    probs = distribution.probs
    r_start = 2 if has_cancel else 1
    p_keep = probs[0]
    p_cancel = probs[1] if (has_cancel and probs.shape[0] > 1) else probs.new_tensor(-1.0)
    has_routes = probs.shape[0] > r_start
    p_route = probs[r_start:].sum() if has_routes else probs.new_tensor(-1.0)
    if has_routes and float(p_route) > 0.0 and (p_route >= p_keep) and (p_route >= p_cancel):
        return probs[r_start:].argmax() + r_start
    if has_cancel and (p_cancel > p_keep):
        return torch.tensor(1, device=probs.device, dtype=torch.long)
    return torch.tensor(0, device=probs.device, dtype=torch.long)


def _btrdr_ref_action_index(
    snapshot,
    fid: int,
    options,
    valid_flags: list[bool],
    proactive_trigger_s: float,
    use_lookahead: bool,
) -> int:
    """结合已有候选池与物理掩码在 O(1) 内查询当前顺位下的 BTRDR 参考动作槽位。"""
    flow = snapshot.flows[fid]
    if flow.target_path is not None:
        return 0
    if flow.service_path is not None and use_lookahead:
        min_life = min(
            (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
            default=0.0,
        )
        rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
        if min_life > proactive_trigger_s or rem_tx <= min_life:
            return 0
    for idx, (opt, ok) in enumerate(zip(options, valid_flags)):
        if ok and opt.kind == ActionKind.ROUTE:
            return idx
    return 0


def sample_round(
    env,
    model,
    snapshot,
    order_rng,
    order_mode,
    deterministic: bool = False,
    *,
    arch: str = "r3_hetero",
    use_lookahead: bool = True,
    compact_edges: bool | None = None,
    readiness_cache: dict | None = None,
    round_cache: RoundGraphCache | None = None,
    save_forced_graph: bool = True,
    use_local_actor_graph: bool = True,
    decision_observer=None,
    replay_intervention=None,
    btrdr_residual_prior: float = 0.0,
    btrdr_proactive_trigger_s: float = 5.0,
    safe_keep_min_life_s: float | None = None,
    peer_expiring_trigger_s: float = 10.0,
):
    """按给定轮内顺位逐流生成动作，每步后立即刷新临时资源记录与图消息。"""
    del arch
    use_compact = (len(snapshot.links) > 500) if compact_edges is None else compact_edges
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
    ep_ratios = compute_endpoint_avail_ratios(snapshot) if use_compact else None
    # 同一决策轮内各流共享就绪特征缓存，避免未变动路径重复执行 FOU-PAT 数值积分
    local_readiness_cache = readiness_cache if readiness_cache is not None else {}
    if round_cache is None:
        round_cache = RoundGraphCache(snapshot)
    can_preview_batch = getattr(env, "can_preview_actions", None)
    can_preview = getattr(env, "can_preview_action", None)
    actions, samples = {}, []
    for fid in order:
        # 首个 Actor 可以复用 Critic 的轮首图。尚未行动的流的候选槽位
        # 也可以从轮首图读取，前序动作对物理可行性的影响由当前快照的掩码体现。
        initial_graph = round_cache.base
        if initial_graph is None:
            initial_graph = build_hetero_graph(
                snapshot,
                allow_cancel=True,
                use_lookahead=use_lookahead,
                compact_edges=use_compact,
                endpoint_avail_ratios=ep_ratios,
                readiness_cache=local_readiness_cache,
                round_cache=round_cache,
            )
        index = initial_graph.flow_ids.index(fid)
        options = initial_graph.actions[index]
        # 掩码构建阶段先检查 τ_safe 稳态流快路径，避免无谓的 8 路预检与子图推理
        if _is_safe_stable_keep(snapshot, fid, safe_keep_min_life_s, use_lookahead):
            previews = None
            valid_flags = [True] + [False] * (len(options) - 1)
            ref_slot = 0 if btrdr_residual_prior > 0.0 else -1
        else:
            if can_preview_batch is not None:
                previews = None
                valid_flags = can_preview_batch(snapshot, fid, options)
            elif can_preview is not None:
                previews = None
                valid_flags = [can_preview(snapshot, fid, option) for option in options]
            else:
                previews = [env.preview_action(snapshot, fid, option) for option in options]
                valid_flags = [preview is not None for preview in previews]
            ref_slot = (
                _btrdr_ref_action_index(
                    snapshot, fid, options, valid_flags, btrdr_proactive_trigger_s, use_lookahead
                )
                if btrdr_residual_prior > 0.0
                else -1
            )
        mask = torch.tensor(valid_flags, dtype=torch.bool)
        num_valid = sum(valid_flags)
        # 当唯一合法动作且处于确定性评估或无需保存强迫样本子图时，直接走无推理快路径
        forced = num_valid == 1 and (deterministic or not save_forced_graph)
        need_peer_opp = (
            getattr(model, "enable_peer_opp_head", False)
            or getattr(model, "enable_hierarchical_head", False)
        )
        peer_in_dim = (
            int(model.actor_peer_head.in_dim)
            if getattr(model, "actor_peer_head", None) is not None
            else int(getattr(model, "peer_opp_dim", 8))
        )
        peer_opp = (
            compute_peer_opp_features(
                env,
                snapshot,
                fid,
                options,
                valid_flags,
                readiness_cache=local_readiness_cache,
                use_lookahead=use_lookahead,
                proactive_trigger_s=btrdr_proactive_trigger_s,
                expiring_trigger_s=peer_expiring_trigger_s,
                out_dim=peer_in_dim,
            )
            if (not forced and need_peer_opp)
            else None
        )
        graph = initial_graph
        sample_flow_index = index
        # R3 在训练采样与评估阶段统一直出数学等价局部依赖子图（保留全局图给轮首 Critic）
        use_direct_local = (
            use_local_actor_graph
            and not forced
            and getattr(model, "arch", None) == "r3_hetero"
            and round_cache.base is not None
            and not round_cache.topology_overflow
            and round_cache.base.flow_features.shape[0] > 4
        )
        if forced:
            if not save_forced_graph:
                # 唯一合法动作的概率恒为 1、梯度恒为 0，无需组装或保留子步图供 Actor 反传。
                graph = None
            elif actions:
                graph = round_cache.build_substep_graph(
                    snapshot,
                    allow_cancel=True,
                    use_lookahead=use_lookahead,
                    compact_edges=use_compact,
                    endpoint_avail_ratios=ep_ratios,
                    readiness_cache=local_readiness_cache,
                )
            action_index = valid_flags.index(True)
            old_log_prob = 0.0
        elif use_direct_local:
            # 一步完成未决流过滤与 R3 局部子图直出，避免全图中间切片后再丢弃
            graph, sample_flow_index = round_cache.build_local_substep_graph(
                snapshot,
                index,
                allow_cancel=True,
                use_lookahead=use_lookahead,
                compact_edges=use_compact,
                endpoint_avail_ratios=ep_ratios,
                readiness_cache=local_readiness_cache,
            )
            dist_kwargs = {"peer_opp_features": peer_opp} if peer_opp is not None else {}
            distribution = (
                model.masked_distribution(
                    graph,
                    sample_flow_index,
                    mask,
                    _is_local=True,
                    prior_slot=ref_slot,
                    prior_bonus=btrdr_residual_prior,
                    **dist_kwargs,
                )
                if btrdr_residual_prior != 0.0
                else model.masked_distribution(
                    graph, sample_flow_index, mask, _is_local=True, **dist_kwargs
                )
            )
            choice = _select_action_index(
                distribution,
                deterministic=deterministic,
                enable_hierarchical_head=bool(getattr(model, "enable_hierarchical_head", False)),
                has_cancel=bool(initial_graph.has_cancel[index]),
            )
            action_index = int(choice)
            old_log_prob = float(distribution.log_prob(choice).detach())
        else:
            if actions:
                graph = round_cache.build_substep_graph(
                    snapshot,
                    allow_cancel=True,
                    use_lookahead=use_lookahead,
                    compact_edges=use_compact,
                    endpoint_avail_ratios=ep_ratios,
                    readiness_cache=local_readiness_cache,
                )
            # 随机采样保留原先的随机数消耗，包括只有一个合法动作的情况。
            dist_kwargs = {"peer_opp_features": peer_opp} if peer_opp is not None else {}
            distribution = (
                model.masked_distribution(
                    graph,
                    index,
                    mask,
                    prior_slot=ref_slot,
                    prior_bonus=btrdr_residual_prior,
                    **dist_kwargs,
                )
                if btrdr_residual_prior != 0.0
                else model.masked_distribution(graph, index, mask, **dist_kwargs)
            )
            choice = _select_action_index(
                distribution,
                deterministic=deterministic,
                enable_hierarchical_head=bool(getattr(model, "enable_hierarchical_head", False)),
                has_cancel=bool(initial_graph.has_cancel[index]),
            )
            action_index = int(choice)
            old_log_prob = float(distribution.log_prob(choice).detach())

        if decision_observer is not None:
            # 这里的可行性与分数已经包含前序流对端口与信道的占用。
            decision_observer(snapshot, fid, options, valid_flags, action_index,
                              None if forced else distribution.probs.tolist())

        total_cand = sum(1 for opt in options if opt.kind == ActionKind.ROUTE)
        masked_cand = sum(
            1 for opt, ok in zip(options, valid_flags) if opt.kind == ActionKind.ROUTE and not ok
        )
        flow_source = snapshot.flows[fid].source
        distinct_seqs = len({
            path_node_sequence(flow_source, opt.path)
            for opt in options
            if opt.kind == ActionKind.ROUTE and opt.path
        })
        only_keep = (
            num_valid == 1
            and bool(options)
            and options[0].kind == ActionKind.KEEP
            and valid_flags[0]
        )
        only_keep_or_cancel = not any(
            ok for opt, ok in zip(options, valid_flags) if opt.kind == ActionKind.ROUTE
        )
        samples.append(
            FlowSample(
                flow_id=fid,
                graph=graph,
                # 局部子图与全图分别写入对应的有效流节点下标，供后续 PPO 合批打分准确寻址
                flow_index=sample_flow_index,
                mask=mask,
                action_index=action_index,
                old_log_prob=old_log_prob,
                only_keep=only_keep,
                only_keep_or_cancel=only_keep_or_cancel,
                masked_candidates=masked_cand,
                total_candidates=total_cand,
                distinct_node_sequences=distinct_seqs,
                btrdr_ref_slot=ref_slot,
                peer_opp_features=peer_opp,
            )
        )
        # 只允许确定性反事实评估在资源提交前替换单流动作。后续流必须基于
        # 新占用重新推理，不能直接改整轮输出字典，否则可能产生端口冲突。
        if replay_intervention is not None:
            if not deterministic or decision_observer is not None:
                raise ValueError("回放干预须独立于训练采样和正式追踪")
            alt = replay_intervention(snapshot, options, samples[-1],
                                      None if forced else distribution.probs)
            if alt is not None:
                if forced or not 0 <= alt < len(options) or not valid_flags[alt]:
                    raise ValueError("反事实动作不可行")
                action_index = alt
                samples[-1].action_index = alt
                samples[-1].old_log_prob = float(distribution.logits[alt].detach())
        actions[fid] = options[action_index]
        next_snapshot = (
            env.preview_action(snapshot, fid, options[action_index])
            if previews is None
            else previews[action_index]
        )
        round_cache.advance(snapshot, next_snapshot, fid)
        snapshot = next_snapshot
        # 已行动流只保留本轮确定的占用引用，撤去其未选候选需求，防止干扰后续流。
        if fid in snapshot.candidates:
            new_cands = dict(snapshot.candidates)
            del new_cands[fid]
            snapshot = replace(snapshot, candidates=new_cands)
    return order, actions, samples


def collect_rollout(env, model, length: int, config=None, order_rng=None, *, timings: dict | None = None,
                    extend_window=None) -> Rollout:
    """从当前物理状态继续采样；不 reset，也不因单流完成而截断网络过程。"""
    rollout = Rollout()
    cfg = config or TrainConfig()
    if order_rng is None:
        order_rng = random.Random(cfg.order_seed)
    with torch.no_grad():
        # 直接接力 env.step() 返回的 result.snapshot，消除每步重复调用 env.observe()
        started = perf_counter() if timings is not None else 0.0
        snapshot = env.observe()
        if timings is not None:
            timings.update(observe_s=perf_counter()-started, round_graph_s=0.0,
                           sample_critic_s=0.0, env_step_s=0.0)
        target_seconds = cfg.rollout_physical_seconds
        # 只在真实事件边界停止，避免为对齐物理时间而插入额外决策事件。
        for _ in range(length if target_seconds is None else min(length, cfg.rollout_event_cap)):
            if cfg.btrdr_candidates:
                t_cand = perf_counter()
                snapshot = btrdr_candidate_snapshot(
                    snapshot,
                    processing_s=env.config.relay_processing_s,
                    max_paths=env.config.max_paths,
                    use_lookahead=cfg.use_lookahead,
                    max_hops=env.config.max_hops,
                )
                rollout.candidate_gen_ms.append((perf_counter() - t_cand) * 1000.0)
            else:
                rollout.candidate_gen_ms.append(0.0)
            started = perf_counter() if timings is not None else 0.0
            use_compact = (
                (len(snapshot.links) > 500)
                if cfg.compact_graph is None
                else cfg.compact_graph
            )
            step_readiness_cache: dict = {}
            round_cache = RoundGraphCache(snapshot)
            graph = build_hetero_graph(
                snapshot,
                allow_cancel=True,
                use_lookahead=cfg.use_lookahead,
                compact_edges=use_compact,
                readiness_cache=step_readiness_cache,
                round_cache=round_cache,
            )
            if getattr(model, "enable_critic_bw_head", False):
                graph.critic_bw_flow_features = compute_critic_bw_flow_features(
                    env, snapshot, graph.flow_ids
                )
            if timings is not None:
                now = perf_counter()
                timings["round_graph_s"] += now - started
                started = now
            # 集中 Critic 在抽取排列前读取轮首全网图，自然对均匀排列取期望。
            rollout.values.append(float(model.value(graph)))
            if float(cfg.local_credit_weight) > 0.0:
                # 严格在出手前记录轮首可观测直接竞争邻域与流状态标志
                rollout.step_local_neighbors.append(
                    compute_local_neighbors(snapshot, mode=cfg.local_credit_mode)
                )
                rollout.step_flow_states.append(extract_flow_state_flags(snapshot))
            t_start = perf_counter()
            if timings is not None:
                timings["sample_critic_s"] += t_start - started
            order, actions, samples = sample_round(
                env,
                model,
                snapshot,
                order_rng,
                cfg.order_mode,
                arch=cfg.arch,
                use_lookahead=cfg.use_lookahead,
                compact_edges=use_compact,
                readiness_cache=step_readiness_cache,
                round_cache=round_cache,
                save_forced_graph=not cfg.skip_forced_actor_samples,
                use_local_actor_graph=cfg.use_local_actor_graph,
                btrdr_residual_prior=cfg.btrdr_residual_prior,
                btrdr_proactive_trigger_s=cfg.btrdr_proactive_trigger_s,
                safe_keep_min_life_s=cfg.safe_keep_min_life_s,
                peer_expiring_trigger_s=cfg.peer_expiring_trigger_s,
            )
            rollout.round_decode_ms.append((perf_counter() - t_start) * 1000.0)
            started = perf_counter() if timings is not None else 0.0
            result = env.step(actions, order=order, discount_rate=cfg.discount_rate)
            rollout.batch_events += 1
            rollout.batch_physical_s += float(result.duration_s)
            # 部分轻量环境只提供奖励与时长，缺少分项时仅跳过诊断累计。
            components = getattr(result, "components", {})
            w_c = float(components.get("waiting", 0.0))
            i_c = float(components.get("interruption", 0.0))
            l_c = float(components.get("latency", 0.0))
            sw_c = float(components.get("switch", 0.0))
            rollout.waiting_cost_sum += w_c
            rollout.interruption_cost_sum += i_c
            rollout.latency_cost_sum += l_c
            rollout.raw_cost_sum += w_c + i_c + l_c
            rollout.non_exempt_switch_penalty_sum += sw_c
            if timings is not None:
                timings["env_step_s"] += perf_counter() - started
            rollout.flow_samples.append(samples)
            rollout.rewards.append(result.discounted_reward)
            rollout.durations.append(result.duration_s)
            if float(cfg.local_credit_weight) > 0.0:
                flow_rew = getattr(result, "flow_discounted_rewards", None)
                if flow_rew is None:
                    flow_costs = getattr(result, "flow_costs", None)
                    flow_rew = {fid: -float(c) for fid, c in flow_costs.items()} if flow_costs else {}
                rollout.step_flow_rewards.append(dict(flow_rew))
            if result.terminated or result.truncated:
                raise RuntimeError("持续运行训练器要求环境不在 rollout 内终止或截断")
            rollout.graphs.append(graph)
            # 优先复用 step() 已生成的快照；兼容未返回 snapshot 字段的轻量测试替身环境
            next_snapshot = getattr(result, "snapshot", None)
            snapshot = next_snapshot if next_snapshot is not None else env.observe()
            if target_seconds is not None and rollout.batch_physical_s + 1e-9 >= target_seconds:
                # 保留这一条连续轨迹和同一组旧策略概率，仅在真实事件边界尝试续领预算。
                # 领取过程不切片、不额外 bootstrap；到达事件数上限时也不会预留无法使用的下一段。
                if extend_window is None or rollout.batch_events >= min(length, cfg.rollout_event_cap):
                    break
                # 单个环境事件可能跨过多个小配额；先用已经产生的物理时间抵扣续领额度，
                # 再判断是否进入下一事件，以免为已经完成的目标额外产生动作。
                while rollout.batch_physical_s + 1e-9 >= target_seconds:
                    new_target = extend_window()
                    if new_target <= target_seconds:
                        break
                    target_seconds = new_target
                if rollout.batch_physical_s + 1e-9 >= target_seconds:
                    break
        # 片段截断时利用末端真实下一状态的 Critic 估值补全后续回报（Bootstrap）。
        # Bootstrap 独立计量，避免掺入逐事件候选生成和轮首图时间。
        started = perf_counter() if timings is not None else 0.0
        last_snapshot = snapshot
        if cfg.btrdr_candidates:
            last_snapshot = btrdr_candidate_snapshot(
                last_snapshot,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=cfg.use_lookahead,
                max_hops=env.config.max_hops,
            )
        use_compact = (
            (len(last_snapshot.links) > 500)
            if cfg.compact_graph is None
            else cfg.compact_graph
        )
        last_graph = build_hetero_graph(
            last_snapshot,
            allow_cancel=True,
            use_lookahead=cfg.use_lookahead,
            compact_edges=use_compact,
        )
        if getattr(model, "enable_critic_bw_head", False):
            last_graph.critic_bw_flow_features = compute_critic_bw_flow_features(
                env, last_snapshot, last_graph.flow_ids
            )
        rollout.bootstrap_value = float(model.value(last_graph))
        if timings is not None:
            timings["bootstrap_s"] = perf_counter() - started
            timings["btrdr_s"] = sum(rollout.candidate_gen_ms) / 1000.0
            timings["sample_round_s"] = sum(rollout.round_decode_ms) / 1000.0
            timings["sum_k"] = sum(len(samples) for samples in rollout.flow_samples)
            timings["sum_k2"] = sum(len(samples)**2 for samples in rollout.flow_samples)
    return rollout


def _update(
    model,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_params: list[torch.nn.Parameter],
    critic_params: list[torch.nn.Parameter],
    rollout: Rollout,
    config: TrainConfig,
) -> dict:
    """基于连续物理时间 GAE 更新逐流 MAPPO（Actor 与 Critic 独立裁剪与优化）。"""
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
        gae_decay_rate=config.gae_decay_rate,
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

    local_sample_advs: list[float] | None = None
    local_sample_weights: list[float] | None = None
    local_diag: dict[str, float] = {}
    if (
        float(config.local_credit_weight) > 0.0
        and config.clip_mode == "per_flow"
        and rollout.step_flow_rewards
    ):
        active_fids_per_step = [
            [
                int(s.flow_id)
                for s in samples
                if not (s.graph is None or int(s.mask.sum()) <= 1)
            ]
            for samples in rollout.flow_samples
        ]
        if any(active_fids_per_step):
            rets, feats, horizons = compute_rollout_local_stats(
                rollout.step_flow_rewards,
                rollout.durations,
                rollout.step_local_neighbors,
                rollout.step_flow_states,
                active_fids_per_step,
                decay_rate=float(config.local_credit_decay_rate),
            )
            local_sample_advs, local_sample_weights, local_diag = compute_crossfitted_local_advantages(
                [rets],
                [feats],
                [horizons],
                min_horizon_s=float(config.local_credit_min_horizon_s),
                local_weight=float(config.local_credit_weight),
            )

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
        local_cursor = 0

        for samples, adv in zip(rollout.flow_samples, actor_advantages):
            k_flows = len(samples)
            if k_flows == 0:
                continue
            non_empty_events += 1
            event_log_diff = values.new_zeros(())
            for sample in samples:
                if sample.graph is None or int(sample.mask.sum()) <= 1:
                    # 唯一合法动作对 Actor 梯度严格为 0：跳过前向推理，仅保留常数目标与按流数统计。
                    if config.clip_mode == "per_flow":
                        actor_sum = actor_sum + adv.detach()
                        clipped_by_k[str(k_flows)][1] += 1
                    total_flows += 1
                    continue
                sample_adv = adv
                if local_sample_advs is not None and local_sample_weights is not None:
                    eff_w = local_sample_weights[local_cursor]
                    l_adv = local_sample_advs[local_cursor]
                    sample_adv = (1.0 - eff_w) * adv + eff_w * adv.new_tensor(l_adv)
                    local_cursor += 1
                peer_opp = getattr(sample, "peer_opp_features", None)
                dist = (
                    model.masked_distribution(
                        sample.graph, sample.flow_index, sample.mask, peer_opp_features=peer_opp
                    )
                    if peer_opp is not None
                    else model.masked_distribution(sample.graph, sample.flow_index, sample.mask)
                )
                action = torch.tensor(sample.action_index, device=device)
                new_lp = dist.log_prob(action)
                log_diff = new_lp - sample.old_log_prob
                ratio = log_diff.exp()
                event_log_diff = event_log_diff + log_diff
                entropy_sum = entropy_sum + dist.entropy()

                if config.clip_mode == "per_flow":
                    clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon)
                    actor_sum = actor_sum + torch.minimum(ratio * sample_adv, clipped * sample_adv)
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
        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()
        loss.backward()
        # 独立裁剪 Actor 与 Critic 梯度，防止 Critic 初期回归误差压制策略梯度。
        actor_norm = torch.nn.utils.clip_grad_norm_(
            actor_params, config.max_grad_norm, error_if_nonfinite=True
        )
        critic_norm = torch.nn.utils.clip_grad_norm_(
            critic_params, config.max_grad_norm, error_if_nonfinite=True
        )
        actor_optimizer.step()
        critic_optimizer.step()

        denom_clip = total_flows if config.clip_mode == "per_flow" else non_empty_events
        last_diag = {
            "loss": float(loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "gradient_norm": math.hypot(float(actor_norm), float(critic_norm)),
            "actor_gradient_norm": float(actor_norm),
            "critic_gradient_norm": float(critic_norm),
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

    # 汇总本轮采样的轮内静态统计量（只保持比例、仅保持/取消比例、候选多样性、被掩码比例、平均流数与两类耗时）
    all_samples = [s for event_samples in rollout.flow_samples for s in event_samples]
    total_cand = sum(s.total_candidates for s in all_samples)
    masked_cand = sum(s.masked_candidates for s in all_samples)
    only_keep_cnt = sum(1 for s in all_samples if s.only_keep)
    only_kc_cnt = sum(1 for s in all_samples if s.only_keep_or_cancel)
    seq_sum = sum(s.distinct_node_sequences for s in all_samples)
    last_diag.update(
        mean_k_flows=(len(all_samples) / len(rollout.flow_samples)) if rollout.flow_samples else 0.0,
        mean_candidates_per_flow=(total_cand / len(all_samples)) if all_samples else 0.0,
        mean_distinct_node_sequences=(seq_sum / len(all_samples)) if all_samples else 0.0,
        only_keep_ratio=(only_keep_cnt / len(all_samples)) if all_samples else 0.0,
        only_keep_or_cancel_ratio=(only_kc_cnt / len(all_samples)) if all_samples else 0.0,
        masked_candidate_ratio=(masked_cand / total_cand) if total_cand > 0 else 0.0,
        mean_candidate_gen_ms=(
            sum(rollout.candidate_gen_ms) / len(rollout.candidate_gen_ms)
            if rollout.candidate_gen_ms
            else 0.0
        ),
        mean_round_decode_ms=(
            sum(rollout.round_decode_ms) / len(rollout.round_decode_ms)
            if rollout.round_decode_ms
            else 0.0
        ),
        local_credit_baseline_r2=float(local_diag.get("local_baseline_r2", 0.0)),
        local_credit_adv_std=float(local_diag.get("local_adv_std", 0.0)),
        local_credit_mean_nbr_size=float(local_diag.get("mean_nbr_size", 0.0)),
        local_credit_mean_eff_weight=float(local_diag.get("mean_eff_local_weight", 0.0)),
    )
    return last_diag


def train(
    env,
    config: TrainConfig,
    output_dir: Path | str,
    *,
    show_progress: bool = False,
) -> dict:
    """训练当前环境并保存 checkpoint；调用方决定何时显式 reset。"""
    if not env.config.event_driven:
        raise ValueError("逐流异构图 MAPPO 训练需要启用 event_driven")
    if config.actor_equal_active_event_weight:
        raise ValueError("等事件 Actor 权重需使用并行 MAPPO 训练入口")
    if config.train_event_budget is not None:
        raise ValueError("训练总事件预算需使用并行 MAPPO 训练入口")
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
            ablate_share=config.ablate_share,
            ablate_port=config.ablate_port,
            enable_alt_pool=config.enable_alt_pool,
            enable_bottleneck_pool=config.enable_bottleneck_pool,
            enable_unified_head=config.enable_unified_head,
            enable_critic_comp_readout=config.enable_critic_comp_readout,
            enable_peer_opp_head=config.enable_peer_opp_head,
            peer_opp_dim=config.peer_opp_dim,
            center_expiring_peer_opp=config.center_expiring_peer_opp,
            enable_hierarchical_head=config.enable_hierarchical_head,
            hier_route_bias_init=config.hier_route_bias_init,
            enable_critic_bw_head=config.enable_critic_bw_head,
            peer_opp_bw_prior_scale=config.peer_opp_bw_prior_scale,
            ablate_peer_opp_peer_cols=config.ablate_peer_opp_peer_cols,
            ablate_peer_wait=config.ablate_peer_wait,
        ).to(device)
        if (
            config.init_keep_logit_bias != 0.0
            and config.bc_warmup_steps <= 0
            and config.cf_dataset_path is None
        ):
            # 纯 RL 随机起点注入可学习 KEEP 初始偏置，在不修改网络与 C++ 接口的前提下缓解初期切换风暴
            with torch.no_grad():
                model.actor_keep_head[-1].bias.add_(float(config.init_keep_logit_bias))
        actor_params, critic_params = split_actor_critic_params(model)
        critic_lr = (
            config.critic_learning_rate
            if config.critic_learning_rate is not None
            else config.learning_rate
        )
        actor_optimizer = torch.optim.Adam(actor_params, lr=config.learning_rate)
        critic_optimizer = torch.optim.Adam(critic_params, lr=critic_lr)
        initial = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        initial_actor = torch.cat([p.detach().flatten().clone() for p in actor_params])
        initial_time = env.time
        history = []
        with artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"train({config.arch})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            for update_index in range(config.updates):
                limit = config.rollout_steps if config.rollout_physical_seconds is None else config.rollout_event_cap
                rollout = collect_rollout(env, model, limit, config, order_rng)
                metrics = _update(
                    model,
                    actor_optimizer,
                    critic_optimizer,
                    actor_params,
                    critic_params,
                    rollout,
                    config,
                )
                metrics.update(
                    update=update_index + 1,
                    environment_time=env.time,
                    steps=(history[-1]["steps"] if history else 0) + rollout.batch_events,
                )
                history.append(metrics)
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
                pbar.set_postfix(
                    ev=f"{metrics['explained_variance']:.2f}",
                    v_loss=f"{metrics['value_loss']:.2f}",
                    ent=f"{metrics['entropy']:.2f}",
                    t=f"{env.time:.0f}s",
                    refresh=False,
                )
                pbar.update(1)
        final = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        final_actor = torch.cat([p.detach().flatten().clone() for p in actor_params])
        algo_name = f"continuous_time_sequential_{config.arch}_mappo"
        summary = {
            "algorithm": algo_name,
            "config": asdict(config),
            "resolved_device": str(device),
            "initial_environment_time": initial_time,
            "final_environment_time": env.time,
            "total_steps": history[-1]["steps"],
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
                # 旧检查点无此字段；严格复现旧特征可使用提交 2714165。
                "pat_feature_version": 2,
                "graph_feature_version": 2,
                "model_structure_version": 3,
                "optimizer_state": {
                    "actor": actor_optimizer.state_dict(),
                    "critic": critic_optimizer.state_dict(),
                },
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
        order_mode: str = "random",
        order_seed: int = 17,
        btrdr_candidates: bool = True,
        *,
        arch: str = "r3_hetero",
        use_lookahead: bool = True,
        btrdr_residual_prior: float = 0.0,
        btrdr_proactive_trigger_s: float = 5.0,
        safe_keep_min_life_s: float | None = None,
        peer_expiring_trigger_s: float = 10.0,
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
        self.decision_observer = None
        self.btrdr_residual_prior = float(btrdr_residual_prior)
        self.btrdr_proactive_trigger_s = float(btrdr_proactive_trigger_s)
        self.safe_keep_min_life_s = safe_keep_min_life_s
        self.peer_expiring_trigger_s = float(peer_expiring_trigger_s)

    def decide(self, env, snapshot):
        """生成当前轮的 (order, actions) 决策并更新轮内诊断，便于计入计算时延后校验提交。"""
        if self.btrdr_candidates:
            snapshot = btrdr_candidate_snapshot(
                snapshot,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=self.use_lookahead,
                max_hops=env.config.max_hops,
            )
        with torch.no_grad():
            order, actions, samples = sample_round(
                env,
                self.model,
                snapshot,
                self.order_rng,
                self.order_mode,
                self.deterministic,
                arch=self.arch,
                use_lookahead=self.use_lookahead,
                compact_edges=(len(snapshot.links) > 500),
                save_forced_graph=False,
                decision_observer=self.decision_observer,
                replay_intervention=getattr(self, "replay_intervention", None),
                btrdr_residual_prior=self.btrdr_residual_prior,
                btrdr_proactive_trigger_s=self.btrdr_proactive_trigger_s,
                safe_keep_min_life_s=self.safe_keep_min_life_s,
                peer_expiring_trigger_s=self.peer_expiring_trigger_s,
            )
        self.last_round_stats = {
            "k_flows": len(samples),
            "total_candidates": sum(s.total_candidates for s in samples),
            "masked_candidates": sum(s.masked_candidates for s in samples),
            "only_keep": sum(1 for s in samples if s.only_keep),
            "only_keep_or_cancel": sum(1 for s in samples if s.only_keep_or_cancel),
            "distinct_node_sequences": sum(s.distinct_node_sequences for s in samples),
        }
        return order, actions

    def step(self, env, snapshot, *, until: float | None = None):
        """按检查点对应的逐流顺序执行协议推进环境。"""
        order, actions = self.decide(env, snapshot)
        if until is not None:
            return env.step(actions, order=order, until=until)
        return env.step(actions, order=order)


def _migrate_legacy_hetero_state(
    state_dict: dict[str, torch.Tensor],
    hidden_dim: int,
    *,
    arch: str = "r3_hetero",
) -> dict[str, torch.Tensor]:
    """将旧版异构检查点首层权重无损迁移至当前特征维度。

    1. 兼容 10 维与 15 维旧版流特征（phi_f）、14 维旧版路径特征（path_init）、
       14 维旧版物理边特征（edge_init、phi_z、phi_s、phi_c、phi_r、q/k/v_proj）
       与 5 维旧版终端特征（phi_c），对新增列严格按拼接位置补零；
    2. 兼容未含对数计数列的 R3 检查点（phi_r 末尾补零 2 列）；
    3. 对不含需求关系编码器 phi_d 的旧检查点，将其全部权重与偏置严格置零，
       保证 z_rel == 0，使迁移前后分布与价值估计保持数值严格等价。
    """
    migrated = dict(state_dict)

    for prefix in ("actor_encoder", "critic_encoder"):
        # 1) path_init.0: 14 -> HETERO_PATH_DIM (18)
        k_path = f"{prefix}.path_init.0.weight"
        w_path = migrated.get(k_path)
        if w_path is not None and w_path.shape == (hidden_dim, LEGACY_HETERO_PATH_DIM):
            padded = w_path.new_zeros((hidden_dim, HETERO_PATH_DIM))
            padded[:, :LEGACY_HETERO_PATH_DIM] = w_path
            migrated[k_path] = padded

        # 2) edge_init.0: 14 -> HETERO_EDGE_DIM (18)
        k_edge = f"{prefix}.edge_init.0.weight"
        w_edge = migrated.get(k_edge)
        if w_edge is not None and w_edge.shape == (hidden_dim, LEGACY_HETERO_EDGE_DIM):
            padded = w_edge.new_zeros((hidden_dim, HETERO_EDGE_DIM))
            padded[:, :LEGACY_HETERO_EDGE_DIM] = w_edge
            migrated[k_edge] = padded

        # 3) phi_f.0: 10+H or 15+H -> 18+H
        k_flow = f"{prefix}.phi_f.0.weight"
        w_flow = migrated.get(k_flow)
        if w_flow is not None:
            for old_f_dim in (LEGACY_HETERO_FLOW_DIM_V1, LEGACY_HETERO_FLOW_DIM_V2):
                if old_f_dim != HETERO_FLOW_DIM and w_flow.shape == (hidden_dim, old_f_dim + hidden_dim):
                    padded = w_flow.new_zeros((hidden_dim, HETERO_FLOW_DIM + hidden_dim))
                    padded[:, :old_f_dim] = w_flow[:, :old_f_dim]
                    padded[:, HETERO_FLOW_DIM:] = w_flow[:, old_f_dim:]
                    migrated[k_flow] = padded
                    break

        # 4) phi_z.0: [h0_path(H), h_flow(H), x_edge(14->18), pe_feat(4)]
        k_z = f"{prefix}.phi_z.0.weight"
        w_z = migrated.get(k_z)
        old_z_cols = 2 * hidden_dim + LEGACY_HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM
        new_z_cols = 2 * hidden_dim + HETERO_EDGE_DIM + HETERO_PATH_EDGE_DIM
        if w_z is not None and w_z.shape == (hidden_dim, old_z_cols):
            padded = w_z.new_zeros((hidden_dim, new_z_cols))
            split_at = 2 * hidden_dim + LEGACY_HETERO_EDGE_DIM
            padded[:, :split_at] = w_z[:, :split_at]
            padded[:, 2 * hidden_dim + HETERO_EDGE_DIM :] = w_z[:, split_at:]
            migrated[k_z] = padded

        # 5) phi_d: 旧检查点缺少需求关系编码器时严格置零，保证 z_rel == 0
        k_d0_w = f"{prefix}.phi_d.0.weight"
        if k_d0_w not in migrated:
            ref_tensor = next(iter(migrated.values()))
            d_in = hidden_dim + HETERO_EDGE_DIM + HETERO_DEMAND_DIM
            migrated[f"{prefix}.phi_d.0.weight"] = ref_tensor.new_zeros((hidden_dim, d_in))
            migrated[f"{prefix}.phi_d.0.bias"] = ref_tensor.new_zeros((hidden_dim,))
            migrated[f"{prefix}.phi_d.2.weight"] = ref_tensor.new_zeros((hidden_dim, hidden_dim))
            migrated[f"{prefix}.phi_d.2.bias"] = ref_tensor.new_zeros((hidden_dim,))

        if arch == "r3_hetero":
            # 6) phi_s.0: [z(H), x_edge(14->18)]
            k_s = f"{prefix}.phi_s.0.weight"
            w_s = migrated.get(k_s)
            if w_s is not None and w_s.shape == (hidden_dim, hidden_dim + LEGACY_HETERO_EDGE_DIM):
                padded = w_s.new_zeros((hidden_dim, hidden_dim + HETERO_EDGE_DIM))
                padded[:, : hidden_dim + LEGACY_HETERO_EDGE_DIM] = w_s
                migrated[k_s] = padded

            # 7) phi_c.0: [z(H), x_edge(14->18), x_term(5->7)]
            k_c = f"{prefix}.phi_c.0.weight"
            w_c = migrated.get(k_c)
            old_c_cols = hidden_dim + LEGACY_HETERO_EDGE_DIM + LEGACY_HETERO_TERMINAL_DIM
            new_c_cols = hidden_dim + HETERO_EDGE_DIM + HETERO_TERMINAL_DIM
            if w_c is not None and w_c.shape == (hidden_dim, old_c_cols):
                padded = w_c.new_zeros((hidden_dim, new_c_cols))
                e_end = hidden_dim + LEGACY_HETERO_EDGE_DIM
                padded[:, :e_end] = w_c[:, :e_end]
                t_start = hidden_dim + HETERO_EDGE_DIM
                padded[:, t_start : t_start + LEGACY_HETERO_TERMINAL_DIM] = w_c[:, e_end:]
                migrated[k_c] = padded

            # 8) phi_r.0: [x_edge(14->18), m_share(H), m_port(H), (可选 2 维对数计数)]
            k_r = f"{prefix}.phi_r.0.weight"
            w_r = migrated.get(k_r)
            if w_r is not None:
                old_r_nocnt = LEGACY_HETERO_EDGE_DIM + 2 * hidden_dim
                old_r_cnt = old_r_nocnt + 2
                cur_r_nocnt = HETERO_EDGE_DIM + 2 * hidden_dim
                target_r_cols = cur_r_nocnt + 2
                if w_r.shape == (hidden_dim, old_r_nocnt):
                    padded = w_r.new_zeros((hidden_dim, target_r_cols))
                    padded[:, :LEGACY_HETERO_EDGE_DIM] = w_r[:, :LEGACY_HETERO_EDGE_DIM]
                    padded[:, HETERO_EDGE_DIM : HETERO_EDGE_DIM + 2 * hidden_dim] = w_r[
                        :, LEGACY_HETERO_EDGE_DIM:
                    ]
                    migrated[k_r] = padded
                elif w_r.shape == (hidden_dim, old_r_cnt):
                    padded = w_r.new_zeros((hidden_dim, target_r_cols))
                    padded[:, :LEGACY_HETERO_EDGE_DIM] = w_r[:, :LEGACY_HETERO_EDGE_DIM]
                    padded[:, HETERO_EDGE_DIM:] = w_r[:, LEGACY_HETERO_EDGE_DIM:]
                    migrated[k_r] = padded
                elif w_r.shape == (hidden_dim, cur_r_nocnt):
                    padded = w_r.new_zeros((hidden_dim, target_r_cols))
                    padded[:, :cur_r_nocnt] = w_r
                    migrated[k_r] = padded
        else:
            # R2 注意力对照：q_proj, k_proj, v_proj.0 (H+14 -> H+18), phi_r.0 (14+H -> 18+H)
            for proj_key in (f"{prefix}.q_proj.weight", f"{prefix}.k_proj.weight", f"{prefix}.v_proj.0.weight"):
                w_p = migrated.get(proj_key)
                if w_p is not None and w_p.shape == (hidden_dim, hidden_dim + LEGACY_HETERO_EDGE_DIM):
                    padded = w_p.new_zeros((hidden_dim, hidden_dim + HETERO_EDGE_DIM))
                    padded[:, : hidden_dim + LEGACY_HETERO_EDGE_DIM] = w_p
                    migrated[proj_key] = padded
            k_r = f"{prefix}.phi_r.0.weight"
            w_r = migrated.get(k_r)
            if w_r is not None and w_r.shape == (hidden_dim, LEGACY_HETERO_EDGE_DIM + hidden_dim):
                padded = w_r.new_zeros((hidden_dim, HETERO_EDGE_DIM + hidden_dim))
                padded[:, :LEGACY_HETERO_EDGE_DIM] = w_r[:, :LEGACY_HETERO_EDGE_DIM]
                padded[:, HETERO_EDGE_DIM:] = w_r[:, LEGACY_HETERO_EDGE_DIM:]
                migrated[k_r] = padded

        # 9) P0-2 编码器极值+注意力残差池化（仅 r3_hetero）：旧检查点缺失时严格置零以退化为精确均值
        if arch == "r3_hetero":
            ref_tensor = next(iter(migrated.values()))
            for pool_name in ("flow_pool_ext", "demand_pool_ext", "hop_pool_ext"):
                p_prefix = f"{prefix}.{pool_name}"
                if f"{p_prefix}.attn_score.weight" not in migrated:
                    migrated[f"{p_prefix}.attn_score.weight"] = ref_tensor.new_zeros((1, hidden_dim))
                if f"{p_prefix}.res_proj.0.weight" not in migrated:
                    migrated[f"{p_prefix}.res_proj.0.weight"] = ref_tensor.new_zeros(
                        (hidden_dim, 2 * hidden_dim)
                    )
                if f"{p_prefix}.res_proj.2.weight" not in migrated:
                    migrated[f"{p_prefix}.res_proj.2.weight"] = ref_tensor.new_zeros(
                        (hidden_dim, hidden_dim)
                    )

    # 10) P0-2 竞争感知统一动作头：旧检查点缺失时残差与协同门控权重严格置零，保证与旧策略分布逐位等价
    ref_tensor = next(iter(migrated.values()))
    if "actor_post_cand_pool.attn_score.weight" not in migrated:
        migrated["actor_post_cand_pool.attn_score.weight"] = ref_tensor.new_zeros((1, hidden_dim))
    if "actor_post_cand_pool.res_proj.0.weight" not in migrated:
        migrated["actor_post_cand_pool.res_proj.0.weight"] = ref_tensor.new_zeros(
            (hidden_dim, 2 * hidden_dim)
        )
    if "actor_post_cand_pool.res_proj.2.weight" not in migrated:
        migrated["actor_post_cand_pool.res_proj.2.weight"] = ref_tensor.new_zeros(
            (hidden_dim, hidden_dim)
        )
    for act_name in ("keep", "cancel"):
        proj_p = f"actor_{act_name}_act_proj"
        norm_p = f"actor_{act_name}_act_norm"
        ctx_p = f"actor_{act_name}_ctx_head"
        scale_k = f"actor_{act_name}_uni_scale"
        if f"{proj_p}.0.weight" not in migrated:
            migrated[f"{proj_p}.0.weight"] = ref_tensor.new_zeros((hidden_dim, 4 * hidden_dim))
            migrated[f"{proj_p}.0.bias"] = ref_tensor.new_zeros((hidden_dim,))
            migrated[f"{proj_p}.2.weight"] = ref_tensor.new_zeros((hidden_dim, hidden_dim))
            migrated[f"{proj_p}.2.bias"] = ref_tensor.new_zeros((hidden_dim,))
        if f"{norm_p}.weight" not in migrated:
            migrated[f"{norm_p}.weight"] = ref_tensor.new_ones((hidden_dim,))
            migrated[f"{norm_p}.bias"] = ref_tensor.new_zeros((hidden_dim,))
        if f"{ctx_p}.0.weight" not in migrated:
            migrated[f"{ctx_p}.0.weight"] = ref_tensor.new_zeros((hidden_dim, 3 * hidden_dim))
            migrated[f"{ctx_p}.0.bias"] = ref_tensor.new_zeros((hidden_dim,))
            migrated[f"{ctx_p}.2.weight"] = ref_tensor.new_zeros((1, hidden_dim))
            migrated[f"{ctx_p}.2.bias"] = ref_tensor.new_zeros((1,))
        if scale_k not in migrated:
            migrated[scale_k] = ref_tensor.new_zeros(())

    # 11) P0-3 流级加性竞争感知 Critic 读出：旧检查点缺失时残差头权重严格置零，保证 v_sum == 0.0
    flow_hidden = max(16, hidden_dim // 2)
    if "critic_flow_self_head.0.weight" not in migrated:
        migrated["critic_flow_self_head.0.weight"] = ref_tensor.new_zeros((flow_hidden, hidden_dim))
        migrated["critic_flow_self_head.0.bias"] = ref_tensor.new_zeros((flow_hidden,))
        migrated["critic_flow_self_head.2.weight"] = ref_tensor.new_zeros((1, flow_hidden))
        migrated["critic_flow_self_head.2.bias"] = ref_tensor.new_zeros((1,))
    for norm_name in ("critic_path_norm", "critic_dem_norm"):
        if f"{norm_name}.weight" not in migrated:
            migrated[f"{norm_name}.weight"] = ref_tensor.new_ones((hidden_dim,))
            migrated[f"{norm_name}.bias"] = ref_tensor.new_zeros((hidden_dim,))
    if "critic_flow_comp_head.0.weight" not in migrated:
        migrated["critic_flow_comp_head.0.weight"] = ref_tensor.new_zeros((flow_hidden, 2 * hidden_dim))
        migrated["critic_flow_comp_head.0.bias"] = ref_tensor.new_zeros((flow_hidden,))
        migrated["critic_flow_comp_head.2.weight"] = ref_tensor.new_zeros((1, flow_hidden))
        migrated["critic_flow_comp_head.2.bias"] = ref_tensor.new_zeros((1,))
    return migrated


def load_policy(
    checkpoint: Path | str,
    allow_rejection: bool | None = None,
    deterministic: bool = True,
    order_seed: int | None = None,
    *,
    device: str = "cpu",
) -> LoadedPolicy:
    """读取 v12 异构图检查点（兼容旧 10 维流特征及无对数计数 phi_r 检查点迁移）。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raw_cfg = {k: v for k, v in saved["config"].items() if k != "message_steps"}
    config = TrainConfig(**raw_cfg)
    state_dict = _migrate_legacy_hetero_state(
        saved["model_state"], config.hidden_dim, arch=config.arch
    )
    # 兼容历史 5 维同伴头检查点与当前 8 维检查点：从权重矩阵自动推断输入维度
    peer_w = state_dict.get("actor_peer_head.linear.weight")
    inferred_peer_dim = int(peer_w.shape[1]) if peer_w is not None else int(config.peer_opp_dim)
    hier_b = state_dict.get("actor_hier_route_bias")
    inferred_hier_bias = (
        tuple(float(x) for x in hier_b.tolist()) if hier_b is not None else config.hier_route_bias_init
    )
    inferred_critic_bw = any(k.startswith("critic_bw_flow_head.") for k in state_dict)
    target_device = _resolve_device(device)
    model = build_actor_critic(
        arch=config.arch,
        hidden_dim=config.hidden_dim,
        ablate_share=config.ablate_share,
        ablate_port=config.ablate_port,
        enable_alt_pool=config.enable_alt_pool,
        enable_bottleneck_pool=config.enable_bottleneck_pool,
        enable_unified_head=config.enable_unified_head,
        enable_critic_comp_readout=config.enable_critic_comp_readout,
        enable_peer_opp_head=config.enable_peer_opp_head,
        peer_opp_dim=inferred_peer_dim,
        center_expiring_peer_opp=config.center_expiring_peer_opp,
        enable_hierarchical_head=config.enable_hierarchical_head,
        hier_route_bias_init=inferred_hier_bias,
        enable_critic_bw_head=inferred_critic_bw,
        ablate_peer_opp_peer_cols=config.ablate_peer_opp_peer_cols,
        ablate_peer_wait=config.ablate_peer_wait,
    ).to(target_device)
    model.load_state_dict(state_dict)
    if allow_rejection is None:
        allow_rejection = saved.get("allow_rejection", False)
    return LoadedPolicy(
        model,
        allow_rejection,
        deterministic,
        saved.get("environment_config"),
        saved.get("scenario_config"),
        config.order_mode,
        config.order_seed if order_seed is None else order_seed,
        saved["config"].get("btrdr_candidates", True),
        arch=config.arch,
        use_lookahead=config.use_lookahead,
        btrdr_residual_prior=config.btrdr_residual_prior,
        btrdr_proactive_trigger_s=config.btrdr_proactive_trigger_s,
        safe_keep_min_life_s=config.safe_keep_min_life_s,
        peer_expiring_trigger_s=config.peer_expiring_trigger_s,
    )
