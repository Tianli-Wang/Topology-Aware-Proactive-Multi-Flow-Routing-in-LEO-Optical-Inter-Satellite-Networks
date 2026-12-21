"""跨平台（Windows/Linux）多进程并行采样、GPU 合批更新与配对并行评估引擎。

设计要点（针对本项目的串行单轨迹与高核数服务器分工）：
1. 并行采样（CPU）：每个工作进程维护一个独立、持久的 RoutingEnv（不同随机种子与可选错开轨道相位），
   单进程内部严格按连续时间事件与随机流序串行仿真；多核并行使每轮经验采集吞吐线性扩展；
2. 合批更新（GPU/CUDA）：主进程将多条独立轨迹各自算完连续时间 GAE（绝不跨轨迹边界），
   打包为分块不连通超图送到 GPU 做 Actor/Critic 解耦裁剪更新；
3. 配对并发评估（CPU）：支持 BTRDR-Rand、Hetero-MAPPO、Attn-MAPPO、DGA-IES 与 GRouting
   在相同外生种子（含 arrival SHA256 一致性校验）上的并行评测与 Section VI-C 全指标聚合。
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from copy import deepcopy
import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
import hashlib
import json
import math
import multiprocessing
from multiprocessing import connection as mp_connection
from multiprocessing.reduction import ForkingPickler
import os
from pathlib import Path
import random
from statistics import mean, stdev
import threading
from time import perf_counter, process_time
from typing import Any

import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, ActionKind
from leo_routing.core.progress import make_progress
from .batching import (
    _BATCHED_ARCHES,
    PackedRollout,
    _attach_r3_port_cache_to_actor_chunks,
    _attach_r3_port_cache_to_critic_chunks,
    _batched_actor_logprobs_and_entropy,
    _batched_critic_values,
    _forward_actor_chunk,
    _forward_actor_chunk_masked_logits,
    _forward_critic_chunk,
    _merge_actor_chunks,
    _merge_critic_chunks,
    _move_actor_chunks,
    _move_critic_chunks,
    _pack_chunk_indices_ffd,
    _prepare_actor_chunks,
    _prepare_critic_chunks,
    _split_event_sample_spans,
    _split_graph_indices,
    is_trainable_actor_sample,
    pack_rollout_for_ipc,
    resolve_chunk_limits,
)
from .graph import RoundGraphCache, build_hetero_graph, compute_endpoint_avail_ratios
from .hetero_model import build_actor_critic, extract_local_actor_subgraph
from .local_credit import compute_crossfitted_local_advantages, compute_rollout_local_stats
from .rollout import Rollout, continuous_time_gae
from .trainer import (
    FlowSample,
    TrainConfig,
    _resolve_device,
    collect_rollout,
    load_policy,
    split_actor_critic_params,
)


def _configured_chunk_limits(
    config: TrainConfig, device: torch.device, *, arch: str | None = None,
) -> tuple[int, int]:
    """统一解析 learner 和 worker 预合批上限，显式配置优先于设备默认值。"""
    actual_arch = config.arch if arch is None else arch
    graph_limit, demand_limit = resolve_chunk_limits(
        actual_arch,
        device,
        local_actor_graph=bool(config.use_local_actor_graph),
    )
    if actual_arch == "r3_hetero":
        return config.r3_chunk_size or graph_limit, config.r3_max_demands_per_chunk or demand_limit
    return graph_limit, demand_limit


def scheduled_pat_start_weight(cfg: TrainConfig, batch_idx: int) -> float | None:
    """计算第 batch_idx 轮（0-indexed）生效的冷建链 PAT 塑形权重。

    未设置 ``train_pat_start_weight`` 时返回 ``None``；未设置 ``train_pat_start_weight_final`` 时
    全程保持常量；否则在进度区间 ``[start_ratio, end_ratio]`` 内线性退火至目标终值，
    此后保持 ``final`` 常量以保证训练尾段奖励平稳。
    """
    if cfg.train_pat_start_weight is None:
        return None
    w0 = float(cfg.train_pat_start_weight)
    if cfg.train_pat_start_weight_final is None:
        return w0
    w1 = float(cfg.train_pat_start_weight_final)
    total = max(1, int(cfg.updates) - 1)
    idx = max(0, int(batch_idx))
    if idx >= total:
        return w1
    start_ratio = float(cfg.train_pat_start_anneal_start_ratio)
    end_ratio = float(cfg.train_pat_start_anneal_end_ratio)
    start_idx = start_ratio * float(total)
    end_idx = end_ratio * float(total)
    if float(idx) >= end_idx and start_idx < float(total):
        return w1
    if float(idx) <= start_idx or start_idx >= float(total):
        return w0
    frac = min(1.0, max(0.0, (float(idx) - start_idx) / max(1e-12, end_idx - start_idx)))
    return w0 + frac * (w1 - w0)


def _sample_pat_dwell_scaled_raw(
    raw_config: dict,
    scale_range: tuple[float, float] | None,
    sample_seed: int,
) -> dict:
    """方案 C：按确定性种子在指定倍率区间内缩放训练环境的 FOU 扫描驻留时长（不改动原配置）。"""
    if scale_range is None:
        return raw_config
    from leo_routing.core.pat import FOUPATConfig

    lo, hi = float(scale_range[0]), float(scale_range[1])
    mult = random.Random(int(sample_seed) * 2654435761 + 17).uniform(lo, hi)
    cfg_copy = deepcopy(raw_config)
    env_cfg = dict(cfg_copy.get("environment") or {})
    fou_pat = dict(env_cfg.get("fou_pat") or {})
    base_dwell = float(fou_pat.get("dwell_s", FOUPATConfig().dwell_s))
    fou_pat["dwell_s"] = base_dwell * mult
    # 在构建仿真环境前先校验物理参数合法性
    FOUPATConfig(**fou_pat)
    env_cfg["fou_pat"] = fou_pat
    cfg_copy["environment"] = env_cfg
    return cfg_copy


def apply_training_shaping_weights(
    raw_config: dict,
    *,
    switch_weight: float | None = None,
    pat_start_weight: float | None = None,
    exempt_proactive_s: float | None = None,
    pat_exempt_proactive: bool | None = None,
    retarget_charge_viable_target: bool | None = None,
) -> dict:
    """生成仅用于训练环境采样的配置副本，在不改动原始配置的前提下覆写训练塑形权重与预切豁免阈值。"""
    cfg_copy = deepcopy(raw_config)
    if (
        switch_weight is None
        and pat_start_weight is None
        and exempt_proactive_s is None
        and pat_exempt_proactive is None
        and retarget_charge_viable_target is None
    ):
        return cfg_copy
    env_cfg = dict(cfg_copy.get("environment") or {})
    if switch_weight is not None or pat_start_weight is not None:
        weights = dict(env_cfg.get("weights") or {})
        if switch_weight is not None:
            weights["switch"] = float(switch_weight)
        if pat_start_weight is not None:
            weights["pat_start"] = float(pat_start_weight)
        env_cfg["weights"] = weights
    if exempt_proactive_s is not None:
        env_cfg["switch_shaping_exempt_proactive_s"] = float(exempt_proactive_s)
    if pat_exempt_proactive is not None:
        env_cfg["pat_shaping_exempt_proactive"] = bool(pat_exempt_proactive)
    if retarget_charge_viable_target is not None:
        env_cfg["retarget_charge_viable_target"] = bool(retarget_charge_viable_target)
    cfg_copy["environment"] = env_cfg
    return cfg_copy


def _restore_unshaped_weights(raw_config: dict, env_config_dict: dict) -> None:
    """将落盘及检查点中的 environment_config 塑形权重与豁免阈值还原为未含训练塑形的原始口径。"""
    orig_env = raw_config.get("environment") or {}
    env_config_dict["switch_shaping_exempt_proactive_s"] = orig_env.get(
        "switch_shaping_exempt_proactive_s"
    )
    env_config_dict["pat_shaping_exempt_proactive"] = bool(
        orig_env.get("pat_shaping_exempt_proactive", False)
    )
    env_config_dict["retarget_charge_viable_target"] = bool(
        orig_env.get("retarget_charge_viable_target", False)
    )
    orig_weights = orig_env.get("weights")
    if isinstance(orig_weights, dict):
        env_config_dict["weights"] = asdict(CostWeights(**orig_weights))
    elif isinstance(orig_weights, CostWeights):
        env_config_dict["weights"] = asdict(orig_weights)
    else:
        kind = (raw_config.get("scenario") or {}).get("kind", "small_constellation")
        if kind == "two_flow":
            probe = build_env_from_raw(0, raw_config)
            env_config_dict["weights"] = asdict(probe.config.weights)
        else:
            env_config_dict["weights"] = asdict(CostWeights())


def calibrate_critic_steady_state_bias(
    model: torch.nn.Module,
    rollouts: list,
    discount_rate: float,
) -> dict | None:
    """按首个 rollout 片段的经验物理时间成本率校准 Critic 末层偏置至稳态连续折扣价值。

    在连续时间设定中，真实稳态价值量级约为 r_rate / discount_rate（例如 -2200）。
    若 Critic 末层偏置从 0 起步，初期存在巨大正向乐观偏差（如 +2200），会导致单步
    TD 残差随 Δt_n 呈负斜率漂移，诱发策略通过高频无效换路缩短 Δt_n 来套取虚假正优势。
    因 critic_head[-1] 为无激活线性层，平移偏置与同步平移已采集 rollout 的 values /
    bootstrap_value 在数值上与从稳态初值直接采样完全等价。
    """
    if not rollouts or not math.isfinite(discount_rate) or discount_rate <= 0.0:
        return None
    critic_head = getattr(model, "critic_head", None)
    if critic_head is None or len(critic_head) == 0:
        return None
    last_layer = critic_head[-1]
    if getattr(last_layer, "bias", None) is None:
        return None

    total_r = sum(float(sum(r.rewards)) for r in rollouts)
    total_dt = sum(float(sum(r.durations)) for r in rollouts)
    if total_dt <= 1e-9:
        return None
    cur_vals = [float(v) for r in rollouts for v in r.values]
    if not cur_vals:
        return None

    reward_rate = total_r / total_dt
    target_v0 = reward_rate / float(discount_rate)
    cur_v0 = mean(cur_vals)
    shift = float(target_v0 - cur_v0)

    with torch.no_grad():
        last_layer.bias.add_(shift)
    for r in rollouts:
        r.values = [float(v) + shift for v in r.values]
        r.bootstrap_value = float(r.bootstrap_value) + shift

    return {
        "reward_rate": float(reward_rate),
        "target_v0": float(target_v0),
        "cur_v0": float(cur_v0),
        "shift": float(shift),
    }


def _amp_bf16_context(device: torch.device, enabled: bool):
    """在支持 BF16 的 CUDA 设备上启用混合精度前向，数值归约保持 FP32。"""
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _raise_nofile_limit(min_soft: int = 262144) -> None:
    """在 POSIX 系统上适当抬高文件描述符软上限，防止 PyTorch 跨进程 DupFd 触发 EMFILE。"""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, min_soft) if hard > 0 else min_soft
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ImportError, OSError, ValueError):
        pass


def _configure_worker_threads() -> None:
    """强制工作进程内 BLAS 与 PyTorch 单线程运行，防止多进程拉起过多线程争锁。"""
    _raise_nofile_limit()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def build_env_from_raw(
    seed: int,
    raw_config: dict,
    *,
    start_time_offset_s: float = 0.0,
    shared_table_spec: dict | None = None,
    pat_seed: int | None = None,
) -> RoutingEnv:
    """根据纯字典配置构造独立的 RoutingEnv（可供多进程 spawn 安全复用）。"""
    from leo_routing.scenario.mega_constellation import make_mega_constellation
    from leo_routing.scenario.scenario import make_small_constellation
    from leo_routing.scenario.two_flow import make_two_flow_contention_scenario

    cfg_copy = deepcopy(raw_config)
    scenario = dict(cfg_copy.get("scenario", {"kind": "small_constellation"}))
    kind = scenario.get("kind", "small_constellation")
    traffic_seed = int(seed)
    # 显式从轨迹种子派生独立 PAT 种子（不同实验种子各自独立抽样，同轨迹种子跨方法配对一致）
    eff_pat_seed = (traffic_seed * 1_000_003 + 17) if pat_seed is None else int(pat_seed)
    if kind == "mega_constellation":
        if start_time_offset_s > 0.0:
            base_offset = float(scenario.get("start_time_offset_s", 0.0))
            scenario["start_time_offset_s"] = base_offset + start_time_offset_s
        default_env, geometry, traffic, resolved_scenario = make_mega_constellation(
            traffic_seed, scenario, shared_table_spec=shared_table_spec
        )
    elif kind == "small_constellation":
        default_env, geometry, traffic, resolved_scenario = make_small_constellation(traffic_seed, scenario)
    elif kind == "two_flow":
        default_env, geometry, traffic, resolved_scenario = make_two_flow_contention_scenario(
            traffic_seed, scenario
        )
    else:
        raise ValueError(f"未知场景类型：{kind}")

    env_dict = {**asdict(default_env), **cfg_copy.get("environment", {})}
    if isinstance(env_dict.get("weights"), dict):
        env_dict["weights"] = CostWeights(**env_dict["weights"])
    env = RoutingEnv(EnvConfig(**env_dict), geometry, traffic, pat_seed=eff_pat_seed)
    env.scenario_config = resolved_scenario
    env.traffic_seed = traffic_seed
    env.pat_seed = eff_pat_seed
    return env


def _warmup_env_with_btrdr(
    env: RoutingEnv,
    warmup_seconds: float,
    order_seed: int,
    use_lookahead: bool,
) -> None:
    """使用 BTRDR-Rand 将训练环境预热至稳态活跃流密度，消除空网冷启单调爬坡对 Critic 估值的干扰。"""
    if warmup_seconds <= 0.0:
        return
    from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy

    policy = BTRDRRandPolicy(
        order_seed=order_seed,
        use_lookahead=use_lookahead,
        max_paths=env.config.max_paths,
    )
    target_t = env.time + float(warmup_seconds)
    max_steps = max(200, int(warmup_seconds * 12))
    snap = env.observe()
    for _ in range(max_steps):
        if env.time >= target_t - 1e-9:
            break
        order, actions = policy.decide(env, snap)
        res = env.step(actions, order=order, until=target_t)
        snap = res.snapshot


def _compute_bc_class_accuracies(
    correct_flags: list[bool],
    bc_classes: list[int],
) -> dict[str, float]:
    """按 4 类行为标签汇总 BC Top-1 准确率（0=keep, 1=init, 2=recover, 3=proactive）。"""
    ok_cnt = [0, 0, 0, 0]
    tot_cnt = [0, 0, 0, 0]
    for ok, cls_id in zip(correct_flags, bc_classes):
        tot_cnt[cls_id] += 1
        if ok:
            ok_cnt[cls_id] += 1
    route_tot = tot_cnt[1] + tot_cnt[2] + tot_cnt[3]
    route_ok = ok_cnt[1] + ok_cnt[2] + ok_cnt[3]
    return {
        "keep_acc": (ok_cnt[0] / tot_cnt[0]) if tot_cnt[0] > 0 else 1.0,
        "route_acc": (route_ok / route_tot) if route_tot > 0 else 1.0,
        "route_init_acc": (ok_cnt[1] / tot_cnt[1]) if tot_cnt[1] > 0 else 1.0,
        "route_recover_acc": (ok_cnt[2] / tot_cnt[2]) if tot_cnt[2] > 0 else 1.0,
        "route_proactive_acc": (ok_cnt[3] / tot_cnt[3]) if tot_cnt[3] > 0 else 1.0,
    }


def _evaluate_bc_actor_chunks(
    model: torch.nn.Module,
    actor_chunks: list[tuple],
    chunk_meta: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[float, dict[str, float]]:
    """在 eval 模式下统计 Actor 分块的加权平均交叉熵损失及 4 类 Top-1 准确率。"""
    was_training = model.training
    model.eval()
    w_loss_sum = 0.0
    w_total = 0.0
    ok_cnt = [0, 0, 0, 0]
    tot_cnt = [0, 0, 0, 0]
    with torch.no_grad():
        for chunk_data, (weights_t, cls_t, acts_t) in zip(actor_chunks, chunk_meta):
            masked_logits, _, _ = _forward_actor_chunk_masked_logits(model, chunk_data)
            log_probs_all = masked_logits - masked_logits.logsumexp(dim=-1, keepdim=True)
            lps = log_probs_all.gather(1, acts_t.unsqueeze(1)).squeeze(1)
            preds = masked_logits.argmax(dim=-1)
            correct = preds == acts_t
            w_loss_sum += float((-(weights_t * lps)).sum())
            w_total += float(weights_t.sum())
            for cls_id in (0, 1, 2, 3):
                cls_mask = cls_t == cls_id
                if bool(cls_mask.any()):
                    ok_cnt[cls_id] += int(correct[cls_mask].sum())
                    tot_cnt[cls_id] += int(cls_mask.sum())
    if was_training:
        model.train()
    mean_loss = (w_loss_sum / w_total) if w_total > 0.0 else 0.0
    route_tot = tot_cnt[1] + tot_cnt[2] + tot_cnt[3]
    route_ok = ok_cnt[1] + ok_cnt[2] + ok_cnt[3]
    accs = {
        "keep_acc": (ok_cnt[0] / tot_cnt[0]) if tot_cnt[0] > 0 else 1.0,
        "route_acc": (route_ok / route_tot) if route_tot > 0 else 1.0,
        "route_init_acc": (ok_cnt[1] / tot_cnt[1]) if tot_cnt[1] > 0 else 1.0,
        "route_recover_acc": (ok_cnt[2] / tot_cnt[2]) if tot_cnt[2] > 0 else 1.0,
        "route_proactive_acc": (ok_cnt[3] / tot_cnt[3]) if tot_cnt[3] > 0 else 1.0,
    }
    return mean_loss, accs


def _bc_warmup_actor_from_btrdr(
    model: torch.nn.Module,
    actor_params: list[torch.nn.Parameter],
    raw_config: dict,
    config: TrainConfig,
    device: torch.device,
    *,
    shared_table_spec: dict | None = None,
) -> dict:
    """用 BTRDR-Rand 专家轨迹对 Actor 做轻量行为克隆预热，消除初始盲目高频重路由切换风暴。"""
    from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy

    t_start = perf_counter()
    bc_seed = int(config.seed) + 7919
    bc_order_seed = int(config.order_seed) + 7919
    env = build_env_from_raw(bc_seed, raw_config, shared_table_spec=shared_table_spec)
    try:
        if config.warmup_seconds > 0.0:
            _warmup_env_with_btrdr(
                env, config.warmup_seconds, bc_order_seed, config.use_lookahead
            )
        expert = BTRDRRandPolicy(
            order_seed=bc_order_seed,
            use_lookahead=config.use_lookahead,
            max_paths=env.config.max_paths,
        )
        order_rng = random.Random(bc_order_seed)
        bc_samples: list[FlowSample] = []
        # 4 类行为标签：0=keep，1=初次接入 route_init，2=中断恢复 route_recover，3=主动预切 route_proactive
        bc_classes: list[int] = []
        # 标记 keep 样本是否为当前在传流，下采样时优先保留主动预切判定边界附近的样本
        keep_is_active_service: list[bool] = []

        for _ in range(config.bc_warmup_steps):
            snap = env.observe()
            if config.btrdr_candidates and snap.flows:
                snap = btrdr_candidate_snapshot(
                    snap,
                    processing_s=env.config.relay_processing_s,
                    max_paths=env.config.max_paths,
                    use_lookahead=config.use_lookahead,
                    max_hops=env.config.max_hops,
                )
            flow_ids = sorted(snap.flows)
            if not flow_ids:
                env.step({}, order=(), discount_rate=config.discount_rate)
                continue
            if config.order_mode == "random":
                order = tuple(order_rng.sample(flow_ids, len(flow_ids)))
            else:
                order = tuple(
                    sorted(
                        flow_ids,
                        key=lambda fid: (snap.flows[fid].arrival_time, fid),
                        reverse=(config.order_mode == "reverse"),
                    )
                )
            use_compact = (
                (len(snap.links) > 500) if config.compact_graph is None else config.compact_graph
            )
            ep_ratios = compute_endpoint_avail_ratios(snap) if use_compact else None
            readiness_cache: dict = {}
            round_cache = RoundGraphCache(snap)
            can_preview_batch = getattr(env, "can_preview_actions", None)
            can_preview = getattr(env, "can_preview_action", None)
            actions: dict[int, Action] = {}

            for fid in order:
                # 仅在首次访问轮首时构建全图；动作列表直接从轮首图读取，延后到需要入库时再直出局部子图
                initial_graph = round_cache.base
                if initial_graph is None:
                    initial_graph = build_hetero_graph(
                        snap,
                        allow_cancel=True,
                        use_lookahead=config.use_lookahead,
                        compact_edges=use_compact,
                        endpoint_avail_ratios=ep_ratios,
                        readiness_cache=readiness_cache,
                        round_cache=round_cache,
                    )
                index = initial_graph.flow_ids.index(fid)
                options = initial_graph.actions[index]
                if can_preview_batch is not None:
                    previews = None
                    valid_flags = can_preview_batch(snap, fid, options)
                elif can_preview is not None:
                    previews = None
                    valid_flags = [can_preview(snap, fid, opt) for opt in options]
                else:
                    previews = [env.preview_action(snap, fid, opt) for opt in options]
                    valid_flags = [pv is not None for pv in previews]
                mask = torch.tensor(valid_flags, dtype=torch.bool)

                # 按 BTRDRRandPolicy 规则确定专家动作索引：在建目标或寿命充足的在服流 KEEP，其余优先选首个可行 ROUTE
                flow = snap.flows[fid]
                keep_idx = 0
                first_route_idx = next(
                    (
                        idx
                        for idx, (opt, ok) in enumerate(zip(options, valid_flags))
                        if ok and opt.kind == ActionKind.ROUTE
                    ),
                    None,
                )
                if flow.target_path is not None:
                    expert_idx = keep_idx
                elif flow.service_path is not None and config.use_lookahead:
                    min_life = min(
                        (snap.future_lifetime.get(e, 0.0) for e in flow.service_path),
                        default=0.0,
                    )
                    rem_tx = flow.remaining_data / max(flow.rate, 1e-6)
                    if min_life > expert.proactive_trigger_s or rem_tx <= min_life:
                        expert_idx = keep_idx
                    elif first_route_idx is not None:
                        expert_idx = first_route_idx
                    else:
                        expert_idx = keep_idx
                elif first_route_idx is not None:
                    expert_idx = first_route_idx
                else:
                    expert_idx = keep_idx

                if sum(valid_flags) > 1:
                    chosen_kind = options[expert_idx].kind
                    if chosen_kind != ActionKind.ROUTE:
                        cls_id = 0
                    elif flow.service_path is not None:
                        cls_id = 3
                    elif flow.ever_served:
                        cls_id = 2
                    else:
                        cls_id = 1
                    if (
                        config.use_local_actor_graph
                        and getattr(model, "arch", None) == "r3_hetero"
                        and round_cache.base is not None
                        and not round_cache.topology_overflow
                        and initial_graph.flow_features.shape[0] > 4
                    ):
                        sample_graph, sample_index = round_cache.build_local_substep_graph(
                            snap,
                            index,
                            allow_cancel=True,
                            use_lookahead=config.use_lookahead,
                            compact_edges=use_compact,
                            endpoint_avail_ratios=ep_ratios,
                            readiness_cache=readiness_cache,
                        )
                    else:
                        sample_graph = (
                            round_cache.build_substep_graph(
                                snap,
                                allow_cancel=True,
                                use_lookahead=config.use_lookahead,
                                compact_edges=use_compact,
                                endpoint_avail_ratios=ep_ratios,
                                readiness_cache=readiness_cache,
                            )
                            if actions
                            else initial_graph
                        )
                        sample_index = index
                    bc_samples.append(
                        FlowSample(
                            flow_id=fid,
                            graph=sample_graph,
                            flow_index=sample_index,
                            mask=mask,
                            action_index=expert_idx,
                            old_log_prob=0.0,
                        )
                    )
                    bc_classes.append(cls_id)
                    keep_is_active_service.append(cls_id == 0 and flow.service_path is not None)

                chosen = options[expert_idx]
                actions[fid] = chosen
                if chosen.kind != ActionKind.KEEP:
                    next_snap = (
                        previews[expert_idx]
                        if previews is not None
                        else env.preview_action(snap, fid, chosen)
                    )
                    if next_snap is not None:
                        round_cache.advance(snap, next_snap, fid)
                        snap = replace(
                            next_snap,
                            candidates={k: v for k, v in snap.candidates.items() if k != fid},
                        )

            env.step(actions, order=order, discount_rate=config.discount_rate)
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()

    if not bc_samples:
        return {
            "n_samples": 0,
            "n_keep": 0,
            "n_keep_raw": 0,
            "n_route": 0,
            "n_route_init": 0,
            "n_route_recover": 0,
            "n_route_proactive": 0,
            "route_weight": 1.0,
            "init_bc_loss": 0.0,
            "final_bc_loss": 0.0,
            "keep_acc": 1.0,
            "route_acc": 1.0,
            "route_init_acc": 1.0,
            "route_recover_acc": 1.0,
            "route_proactive_acc": 1.0,
            "bc_seconds": perf_counter() - t_start,
        }

    # 1. 保留 100% 全部 ROUTE 样本，并对过多的 KEEP 样本做确定性下采样（优先保留在服流 KEEP 边界样本）
    route_indices = [idx for idx, cls_id in enumerate(bc_classes) if cls_id != 0]
    active_keep_indices = [
        idx for idx, (cls_id, is_srv) in enumerate(zip(bc_classes, keep_is_active_service))
        if cls_id == 0 and is_srv
    ]
    other_keep_indices = [
        idx for idx, (cls_id, is_srv) in enumerate(zip(bc_classes, keep_is_active_service))
        if cls_id == 0 and not is_srv
    ]
    n_keep_raw = len(active_keep_indices) + len(other_keep_indices)
    n_route_raw = len(route_indices)
    if n_route_raw > 0 and n_keep_raw > max(512, 4 * n_route_raw):
        target_keep = max(512, 4 * n_route_raw)
        keep_rng = random.Random(bc_seed + 13)
        if len(active_keep_indices) >= target_keep:
            kept_keep_indices = keep_rng.sample(active_keep_indices, target_keep)
        else:
            need_other = target_keep - len(active_keep_indices)
            kept_keep_indices = active_keep_indices + keep_rng.sample(other_keep_indices, need_other)
    else:
        kept_keep_indices = active_keep_indices + other_keep_indices

    selected_indices = route_indices + kept_keep_indices
    # 确定性打乱样本顺序，避免各类别集中分布在单个 minibatch 内影响梯度稳定性
    random.Random(bc_seed + 29).shuffle(selected_indices)
    bc_samples = [bc_samples[idx] for idx in selected_indices]
    bc_classes = [bc_classes[idx] for idx in selected_indices]

    cls_counts = [0, 0, 0, 0]
    for cls_id in bc_classes:
        cls_counts[cls_id] += 1
    n_keep = cls_counts[0]
    n_route_init = cls_counts[1]
    n_route_recover = cls_counts[2]
    n_route_proactive = cls_counts[3]
    n_route = n_route_init + n_route_recover + n_route_proactive

    # 2. 4 类精细平衡加权：将 KEEP 总权重均分给存在的各 ROUTE 子类，防止主动预切/恢复被多数类或初次接入淹没
    if n_route > 0:
        active_route_cls = [c for c in (1, 2, 3) if cls_counts[c] > 0]
        target_per_route_cls = float(max(1, n_keep)) / float(len(active_route_cls))
        cls_weights = {0: 1.0}
        for c in active_route_cls:
            cls_weights[c] = min(32.0, target_per_route_cls / float(cls_counts[c]))
        sample_weights = [cls_weights[c] for c in bc_classes]
        route_weight = sum(w for w, c in zip(sample_weights, bc_classes) if c != 0) / float(n_route)
    else:
        sample_weights = [1.0] * len(bc_samples)
        route_weight = 1.0

    bc_optimizer = torch.optim.Adam(actor_params, lr=config.bc_learning_rate)
    # 样本极少时（如单元测试仅数条样本）避免拆分为单样本噪声小批，常规规模仍保持 >=4 个 minibatch
    n_mb_target = max(1, min(max(4, int(config.num_minibatches)), len(bc_samples) // 4))

    if model.arch in _BATCHED_ARCHES:
        default_chunk_size, max_demands = _configured_chunk_limits(config, device, arch=model.arch)
        bc_chunk_size = min(default_chunk_size, max(1, len(bc_samples) // n_mb_target))
        sample_graphs = [s.graph for s in bc_samples]
        spans = _split_graph_indices(
            sample_graphs, chunk_size=bc_chunk_size, max_demands_per_chunk=max_demands
        )
        actor_chunks = _prepare_actor_chunks(
            bc_samples,
            device,
            chunk_size=bc_chunk_size,
            max_demands_per_chunk=max_demands,
            spans=spans,
        )
        if model.arch == "r3_hetero" and not getattr(model, "ablate_port", False):
            actor_chunks = _attach_r3_port_cache_to_actor_chunks(actor_chunks)
        chunk_meta: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for s_start, s_end in spans:
            w_t = torch.tensor(sample_weights[s_start:s_end], dtype=torch.float32, device=device)
            c_t = torch.tensor(bc_classes[s_start:s_end], dtype=torch.long, device=device)
            a_t = torch.tensor(
                [s.action_index for s in bc_samples[s_start:s_end]], dtype=torch.long, device=device
            )
            chunk_meta.append((w_t, c_t, a_t))

        init_bc_loss, _ = _evaluate_bc_actor_chunks(model, actor_chunks, chunk_meta)
        total_w = sum(sample_weights)
        model.train()
        for _ in range(config.bc_epochs):
            mb_groups = _partition_chunk_indices(len(actor_chunks), n_mb_target)
            # 按全局平均 minibatch 权重缩放，避免小 batch 内按 mb_w_sum 归一化抹除少数类加权
            avg_mb_w = total_w / max(1, len(mb_groups))
            for mb_indices in mb_groups:
                bc_optimizer.zero_grad()
                mb_loss_val = 0.0
                for idx in mb_indices:
                    w_t = chunk_meta[idx][0]
                    with _amp_bf16_context(device, config.use_amp_bf16):
                        masked_logits, acts_t, _ = _forward_actor_chunk_masked_logits(
                            model, actor_chunks[idx]
                        )
                    masked_logits = masked_logits.float()
                    log_probs_all = masked_logits - masked_logits.logsumexp(dim=-1, keepdim=True)
                    lps = log_probs_all.gather(1, acts_t.unsqueeze(1)).squeeze(1)
                    chunk_loss = -(w_t * lps).sum() / max(avg_mb_w, 1e-8)
                    chunk_loss.backward()
                    mb_loss_val += float(chunk_loss.detach())
                if not math.isfinite(mb_loss_val):
                    raise FloatingPointError("行为克隆预热损失出现非有限值")
                torch.nn.utils.clip_grad_norm_(
                    actor_params, config.max_grad_norm, error_if_nonfinite=True
                )
                bc_optimizer.step()

        final_bc_loss, accs = _evaluate_bc_actor_chunks(model, actor_chunks, chunk_meta)
    else:
        init_bc_loss = 0.0
        final_bc_loss = 0.0
        accs = _compute_bc_class_accuracies([], [])
        model.train()
        for ep in range(config.bc_epochs):
            bc_optimizer.zero_grad()
            w_sum = sum(sample_weights)
            losses = []
            correct_flags: list[bool] = []
            for s, w in zip(bc_samples, sample_weights):
                dist = model.masked_distribution(s.graph, s.flow_index, s.mask)
                act_t = torch.tensor(s.action_index, dtype=torch.long, device=dist.logits.device)
                lp = dist.log_prob(act_t)
                losses.append(-w * lp)
                if ep in (0, config.bc_epochs - 1):
                    correct_flags.append(int(dist.probs.argmax()) == s.action_index)
            total_loss = torch.stack(losses).sum() / max(w_sum, 1e-8)
            if ep == 0:
                init_bc_loss = float(total_loss.detach())
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor_params, config.max_grad_norm, error_if_nonfinite=True
            )
            bc_optimizer.step()
            final_bc_loss = float(total_loss.detach())
            if ep == config.bc_epochs - 1:
                accs = _compute_bc_class_accuracies(correct_flags, bc_classes)

    return {
        "n_samples": len(bc_samples),
        "n_keep": n_keep,
        "n_keep_raw": n_keep_raw,
        "n_route": n_route,
        "n_route_init": n_route_init,
        "n_route_recover": n_route_recover,
        "n_route_proactive": n_route_proactive,
        "route_weight": float(route_weight),
        "init_bc_loss": float(init_bc_loss),
        "final_bc_loss": float(final_bc_loss),
        "keep_acc": float(accs["keep_acc"]),
        "route_acc": float(accs["route_acc"]),
        "route_init_acc": float(accs["route_init_acc"]),
        "route_recover_acc": float(accs["route_recover_acc"]),
        "route_proactive_acc": float(accs["route_proactive_acc"]),
        "bc_seconds": perf_counter() - t_start,
    }




def _prepare_cf_entries(
    raw_items: list[dict],
    config: TrainConfig,
    val_seed: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """解析反事实采样样本为训练/验证条目，计算双窗保守净收益与软分布目标。"""
    temp = max(float(config.cf_temperature), 1e-6)
    gain_thr = float(config.cf_gain_threshold)
    prepared: list[dict] = []
    for it in raw_items:
        mask = it["mask"].to(dtype=torch.bool).cpu()
        n_actions = int(mask.shape[0])
        if n_actions <= 1 or int(mask.sum()) <= 1:
            continue
        ref_slot = int(it["btrdr_ref_slot"])
        if not (0 <= ref_slot < n_actions) or not bool(mask[ref_slot]):
            continue

        # 双窗方向明显相反的动作保留真实收益供评估，但不据此监督策略偏好。
        ambiguous_slots = set()
        slot_gain30 = {ref_slot: 0.0}
        slot_gains: dict[int, float] = {ref_slot: 0.0}
        slot_gain60: dict[int, float] = {ref_slot: 0.0}
        for ea in it.get("eval_actions", ()):
            s = int(ea["slot"])
            if not (0 <= s < n_actions) or not bool(mask[s]):
                continue
            d30 = float(ea["delta_c30"])
            d60 = float(ea["delta_c60"])
            if s == ref_slot:
                slot_gains[s] = 0.0
                slot_gain60[s] = 0.0
            else:
                g = min(d30, d60)
                if g <= 0.0 and max(d30, d60) > gain_thr:
                    ambiguous_slots.add(s)
                slot_gain30[s] = d30
                slot_gains[s] = g
                slot_gain60[s] = d60

        if len(slot_gains) <= 1:
            continue

        best_alt_gain = max((g for s, g in slot_gains.items() if s != ref_slot), default=0.0)
        is_pos = best_alt_gain > gain_thr
        eval_slots = sorted(slot_gains)
        eval_mask = torch.zeros((n_actions,), dtype=torch.bool)
        eval_mask[eval_slots] = True
        target_probs = torch.zeros((n_actions,), dtype=torch.float32)
        supervised_slots = [s for s in eval_slots if s not in ambiguous_slots]
        loss_mask = eval_mask.clone()
        if ambiguous_slots:
            loss_mask[sorted(ambiguous_slots)] = False
        if is_pos:
            scores = torch.tensor(
                [max(-50.0, min(50.0, slot_gains[s])) / temp for s in supervised_slots],
                dtype=torch.float32,
            )
            probs = torch.softmax(scores, dim=0)
            for idx_s, s in enumerate(supervised_slots):
                target_probs[s] = probs[idx_s]
            raw_w = 1.0 + math.log1p(max(0.0, best_alt_gain))
        else:
            target_probs[ref_slot] = 1.0
            raw_w = 1.0

        if config.cf_long_horizon_ranking:
            # 对所有已回放的动作直接构造同状态排序。先减最大值再做 softmax，
            # 保留大收益/大损失的相对次序。未回放的合法动作不参与任一窗口的监督。
            def window_target(gains):
                values = torch.tensor([gains[s] for s in eval_slots], dtype=torch.float64)
                return torch.softmax((values - values.max()) / temp, dim=0).float()

            # 混合目标的交叉熵等于两个窗口交叉熵的加权和；权重事先固定。
            target_probs[eval_slots] = 0.9 * window_target(slot_gain60) + 0.1 * window_target(slot_gain30)
            loss_mask = eval_mask.clone()

        raw_graph = it["graph"]
        raw_fidx = int(it["flow_index"])
        # 对历史保存的全图反事实条目按需裁剪为 R3 等价局部子图，避免重复占满 GPU/CPU 内存
        if (
            raw_graph is not None
            and config.use_local_actor_graph
            and config.arch == "r3_hetero"
            and not getattr(raw_graph, "is_local_actor_graph", False)
            and raw_graph.flow_features.shape[0] > 4
        ):
            cf_graph, cf_fidx = extract_local_actor_subgraph(raw_graph, raw_fidx)
        else:
            cf_graph, cf_fidx = raw_graph, raw_fidx
        sample = FlowSample(
            flow_id=0,
            graph=cf_graph,
            flow_index=cf_fidx,
            mask=mask,
            action_index=ref_slot,
            old_log_prob=0.0,
            btrdr_ref_slot=ref_slot,
        )
        prepared.append(
            {
                "sample": sample,
                "seed": int(it.get("seed", 0)),
                "ref_slot": ref_slot,
                "is_pos": is_pos,
                "raw_weight": float(raw_w),
                "eval_mask": eval_mask,
                "loss_mask": loss_mask,
                "target_probs": target_probs,
                "slot_gains": slot_gains,
                "slot_gain60": slot_gain60,
            }
        )

    if not prepared:
        raise ValueError("反事实数据集有效样本为空")

    seeds = sorted({e["seed"] for e in prepared})
    if len(seeds) >= 2:
        val_seed = seeds[-1] if val_seed is None else val_seed
        if val_seed not in seeds:
            raise ValueError("指定的内部验证种子不在数据集中")
        train_entries = [e for e in prepared if e["seed"] != val_seed]
        val_entries = [e for e in prepared if e["seed"] == val_seed]
    else:
        rng = random.Random(int(config.seed) + 4099)
        idx_all = list(range(len(prepared)))
        rng.shuffle(idx_all)
        n_val = max(1, len(idx_all) // 7) if len(idx_all) > 1 else 1
        val_set = set(idx_all[:n_val])
        train_entries = [prepared[i] for i in range(len(prepared)) if i not in val_set]
        val_entries = [prepared[i] for i in range(len(prepared)) if i in val_set]
        if not train_entries:
            train_entries = list(val_entries)

    # 平衡正收益偏离样本与保持基线样本的总权重，且将正负样本总权重比限制在 <=3.0 防止过度偏离
    # 若只剩基线有明确标签，该状态对排序没有监督信息，仍可进入验证集。
    train_entries = [e for e in train_entries if e["loss_mask"].sum().item() > 1]
    if not train_entries:
        raise ValueError("训练种子中没有可监督的动作对")
    sum_pos = sum(e["raw_weight"] for e in train_entries if e["is_pos"])
    sum_neg = sum(e["raw_weight"] for e in train_entries if not e["is_pos"])
    pos_scale = 1.0
    if sum_pos > 0.0 and sum_neg > 0.0:
        if sum_pos > 3.0 * sum_neg:
            pos_scale = (3.0 * sum_neg) / sum_pos
        elif sum_pos < sum_neg:
            pos_scale = min(3.0, sum_neg / sum_pos)
    for e in train_entries:
        e["weight"] = (e["raw_weight"] * pos_scale) if e["is_pos"] else e["raw_weight"]
    for e in val_entries:
        e["weight"] = e["raw_weight"]
    return train_entries, val_entries


def _build_cf_chunk_targets(
    entries: list[dict],
    actor_chunks: list[tuple],
    spans: list[tuple[int, int]],
    device: torch.device,
) -> list[dict]:
    meta = []
    for chunk_data, (s_start, s_end) in zip(actor_chunks, spans):
        max_actions = int(chunk_data[2])
        sub = entries[s_start:s_end]
        n_sub = len(sub)
        w_t = torch.tensor([e["weight"] for e in sub], dtype=torch.float32, device=device)
        eval_mask_pad = torch.zeros((n_sub, max_actions), dtype=torch.bool, device=device)
        loss_mask_pad = torch.zeros_like(eval_mask_pad)
        target_pad = torch.zeros((n_sub, max_actions), dtype=torch.float32, device=device)
        for row_i, e in enumerate(sub):
            m_len = int(e["eval_mask"].shape[0])
            eval_mask_pad[row_i, :m_len] = e["eval_mask"].to(device)
            loss_mask_pad[row_i, :m_len] = e["loss_mask"].to(device)
            target_pad[row_i, :m_len] = e["target_probs"].to(device)
        meta.append({"weights": w_t, "eval_mask": eval_mask_pad, "loss_mask": loss_mask_pad, "target_probs": target_pad, "entries": sub})
    return meta


def _apply_prior_to_raw_logits(
    raw_logits: torch.Tensor,
    ref_slots_t: torch.Tensor | None,
    prior_bonus: float,
) -> torch.Tensor:
    if prior_bonus == 0.0 or ref_slots_t is None:
        return raw_logits
    max_actions = raw_logits.shape[1]
    valid_ref = (ref_slots_t >= 0) & (ref_slots_t < max_actions)
    if not bool(valid_ref.any()):
        return raw_logits
    out = raw_logits.clone()
    rows = valid_ref.nonzero(as_tuple=False).squeeze(-1)
    out[rows, ref_slots_t[rows]] = out[rows, ref_slots_t[rows]] + float(prior_bonus)
    return out


def _evaluate_cf_batched(
    model: torch.nn.Module,
    actor_chunks: list[tuple],
    chunk_meta: list[dict],
    prior_bonus: float,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    w_loss_sum = 0.0
    w_total = 0.0
    pos_hit = 0
    pos_tot = 0
    neg_stay = 0
    neg_tot = 0
    gain60_sum = 0.0
    n_tot = 0
    with torch.no_grad():
        for chunk_data, meta in zip(actor_chunks, chunk_meta):
            raw_logits, _, masks_pad = _forward_actor_chunk_masked_logits(model, chunk_data, prior_bonus=0.0)
            ref_slots_t = chunk_data[10] if len(chunk_data) == 11 else None
            prior_logits = _apply_prior_to_raw_logits(raw_logits, ref_slots_t, prior_bonus).float()
            eval_logits = prior_logits.masked_fill(~meta["loss_mask"], -torch.inf)
            eval_lp = eval_logits - eval_logits.logsumexp(dim=-1, keepdim=True)
            ce = -(meta["target_probs"] * eval_lp.masked_fill(~meta["loss_mask"], 0.0)).sum(dim=-1)
            w_loss_sum += float((meta["weights"] * ce).sum())
            w_total += float(meta["weights"].sum())

            preds = prior_logits.masked_fill(~meta["eval_mask"], -torch.inf).argmax(dim=-1).cpu().tolist()
            for pred, e in zip(preds, meta["entries"]):
                n_tot += 1
                g60 = float(e["slot_gain60"].get(int(pred), 0.0))
                gain60_sum += g60
                if e["is_pos"]:
                    pos_tot += 1
                    if float(e["slot_gains"].get(int(pred), 0.0)) > 0.0:
                        pos_hit += 1
                else:
                    neg_tot += 1
                    if int(pred) == e["ref_slot"]:
                        neg_stay += 1
    if was_training:
        model.train()
    return {
        "loss": (w_loss_sum / w_total) if w_total > 0.0 else 0.0,
        "pos_recall": (pos_hit / pos_tot) if pos_tot > 0 else 1.0,
        "neg_stay_rate": (neg_stay / neg_tot) if neg_tot > 0 else 1.0,
        "expected_gain_60": (gain60_sum / n_tot) if n_tot > 0 else 0.0,
    }


def _evaluate_cf_unbatched(
    model: torch.nn.Module,
    entries: list[dict],
    prior_bonus: float,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    w_loss_sum = 0.0
    w_total = 0.0
    pos_hit = 0
    pos_tot = 0
    neg_stay = 0
    neg_tot = 0
    gain60_sum = 0.0
    with torch.no_grad():
        for e in entries:
            s = e["sample"]
            dist = model.masked_distribution(
                s.graph,
                s.flow_index,
                s.mask,
                prior_slot=e["ref_slot"],
                prior_bonus=prior_bonus,
            )
            dev = dist.logits.device
            eval_m = e["loss_mask"].to(dev)
            tgt = e["target_probs"].to(dev)
            eval_logits = dist.logits.masked_fill(~eval_m, -torch.inf)
            eval_lp = eval_logits - eval_logits.logsumexp(dim=-1, keepdim=True)
            ce = -(tgt * eval_lp.masked_fill(~eval_m, 0.0)).sum()
            w_loss_sum += float(ce) * e["weight"]
            w_total += e["weight"]
            pred = int(dist.logits.masked_fill(~e["eval_mask"].to(dev), -torch.inf).argmax())
            gain60_sum += float(e["slot_gain60"].get(pred, 0.0))
            if e["is_pos"]:
                pos_tot += 1
                if float(e["slot_gains"].get(pred, 0.0)) > 0.0:
                    pos_hit += 1
            else:
                neg_tot += 1
                if pred == e["ref_slot"]:
                    neg_stay += 1
    if was_training:
        model.train()
    n_tot = len(entries)
    return {
        "loss": (w_loss_sum / w_total) if w_total > 0.0 else 0.0,
        "pos_recall": (pos_hit / pos_tot) if pos_tot > 0 else 1.0,
        "neg_stay_rate": (neg_stay / neg_tot) if neg_tot > 0 else 1.0,
        "expected_gain_60": (gain60_sum / n_tot) if n_tot > 0 else 0.0,
    }


def _pretrain_actor_from_counterfactual(
    model: torch.nn.Module,
    actor_params: list[torch.nn.Parameter],
    config: TrainConfig,
    device: torch.device,
    *,
    raw_items: list[dict] | None = None,
    val_seed: int | None = None,
) -> dict:
    """利用带双窗净收益标签的反事实数据集对 Actor 执行成对排序/软分布预训练。"""
    t_start = perf_counter()
    # 留一法调用方只传外层训练数据，保证检查点选择接触不到外层测试种子。
    if raw_items is None:
        if config.cf_dataset_path is None:
            raise ValueError("未指定 cf_dataset_path")
        raw_items = torch.load(config.cf_dataset_path, weights_only=False)
    train_entries, val_entries = _prepare_cf_entries(raw_items, config, val_seed)
    random.Random(int(config.seed) + 7331).shuffle(train_entries)

    n_train_pos = sum(1 for e in train_entries if e["is_pos"])
    n_val_pos = sum(1 for e in val_entries if e["is_pos"])
    prior_bonus = float(config.btrdr_residual_prior)
    res_l2_coef = float(config.cf_residual_l2)
    cf_optimizer = torch.optim.Adam(actor_params, lr=float(config.cf_pretrain_lr))

    def _snapshot_actor():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("actor_")}

    def _restore_actor(state: dict[str, torch.Tensor]):
        cur = model.state_dict()
        for k, v in state.items():
            cur[k].copy_(v.to(cur[k].device))

    best_score: tuple[int, float, float] | None = None
    best_epoch = 0
    best_val: dict[str, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    if model.arch in _BATCHED_ARCHES:
        default_chunk, max_demands = _configured_chunk_limits(config, device, arch=model.arch)
        cf_chunk_size = min(64, default_chunk, max(1, len(train_entries) // 4))
        train_samples = [e["sample"] for e in train_entries]
        train_spans = _split_graph_indices(
            [s.graph for s in train_samples], chunk_size=cf_chunk_size, max_demands_per_chunk=max_demands
        )
        train_chunks = _prepare_actor_chunks(
            train_samples, device, chunk_size=cf_chunk_size, max_demands_per_chunk=max_demands, spans=train_spans
        )
        if model.arch == "r3_hetero" and not getattr(model, "ablate_port", False):
            train_chunks = _attach_r3_port_cache_to_actor_chunks(train_chunks)
        train_meta = _build_cf_chunk_targets(train_entries, train_chunks, train_spans, device)

        val_samples = [e["sample"] for e in val_entries]
        val_spans = _split_graph_indices(
            [s.graph for s in val_samples], chunk_size=min(64, default_chunk), max_demands_per_chunk=max_demands
        )
        val_chunks = _prepare_actor_chunks(
            val_samples, device, chunk_size=min(64, default_chunk), max_demands_per_chunk=max_demands, spans=val_spans
        )
        if model.arch == "r3_hetero" and not getattr(model, "ablate_port", False):
            val_chunks = _attach_r3_port_cache_to_actor_chunks(val_chunks)
        val_meta = _build_cf_chunk_targets(val_entries, val_chunks, val_spans, device)

        init_val = _evaluate_cf_batched(model, val_chunks, val_meta, prior_bonus)
        best_val = dict(init_val)
        best_state = _snapshot_actor()
        best_score = (1 if init_val["neg_stay_rate"] >= 0.75 else 0, init_val["expected_gain_60"], -init_val["loss"])

        n_mb = max(4, min(len(train_chunks), max(1, (len(train_entries) + 63) // 64)))
        model.train()
        for ep in range(1, int(config.cf_pretrain_epochs) + 1):
            for mb_indices in _partition_chunk_indices(len(train_chunks), n_mb):
                cf_optimizer.zero_grad()
                mb_w_sum = sum(float(train_meta[idx]["weights"].sum()) for idx in mb_indices)
                mb_loss_val = 0.0
                for idx in mb_indices:
                    chunk_data = train_chunks[idx]
                    meta = train_meta[idx]
                    with _amp_bf16_context(device, config.use_amp_bf16):
                        raw_logits, _, masks_pad = _forward_actor_chunk_masked_logits(
                            model, chunk_data, prior_bonus=0.0
                        )
                    raw_logits = raw_logits.float()
                    ref_slots_t = chunk_data[10] if len(chunk_data) == 11 else None
                    prior_logits = _apply_prior_to_raw_logits(raw_logits, ref_slots_t, prior_bonus)
                    eval_logits = prior_logits.masked_fill(~meta["loss_mask"], -torch.inf)
                    eval_lp = eval_logits - eval_logits.logsumexp(dim=-1, keepdim=True)
                    ce = -(meta["target_probs"] * eval_lp.masked_fill(~meta["loss_mask"], 0.0)).sum(dim=-1)
                    if res_l2_coef > 0.0:
                        valid_cnt = masks_pad.sum(dim=-1).clamp(min=1).to(torch.float32)
                        res_sq = raw_logits.masked_fill(~masks_pad, 0.0).square().sum(dim=-1) / valid_cnt
                        sample_loss = ce + res_l2_coef * res_sq
                    else:
                        sample_loss = ce
                    chunk_loss = (meta["weights"] * sample_loss).sum() / max(mb_w_sum, 1e-8)
                    chunk_loss.backward()
                    mb_loss_val += float(chunk_loss.detach())
                if not math.isfinite(mb_loss_val):
                    raise FloatingPointError("反事实排序预训练损失出现非有限值")
                torch.nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm, error_if_nonfinite=True)
                cf_optimizer.step()

            cur_val = _evaluate_cf_batched(model, val_chunks, val_meta, prior_bonus)
            cur_score = (1 if cur_val["neg_stay_rate"] >= 0.75 else 0, cur_val["expected_gain_60"], -cur_val["loss"])
            if cur_score > best_score:
                best_score = cur_score
                best_epoch = ep
                best_val = dict(cur_val)
                best_state = _snapshot_actor()
    else:
        init_val = _evaluate_cf_unbatched(model, val_entries, prior_bonus)
        best_val = dict(init_val)
        best_state = _snapshot_actor()
        best_score = (1 if init_val["neg_stay_rate"] >= 0.75 else 0, init_val["expected_gain_60"], -init_val["loss"])
        model.train()
        for ep in range(1, int(config.cf_pretrain_epochs) + 1):
            cf_optimizer.zero_grad()
            w_sum = sum(e["weight"] for e in train_entries)
            losses = []
            for e in train_entries:
                s = e["sample"]
                raw_dist = model.masked_distribution(s.graph, s.flow_index, s.mask)
                prior_dist = model.masked_distribution(
                    s.graph, s.flow_index, s.mask, prior_slot=e["ref_slot"], prior_bonus=prior_bonus
                )
                dev = prior_dist.logits.device
                eval_m = e["loss_mask"].to(dev)
                tgt = e["target_probs"].to(dev)
                eval_logits = prior_dist.logits.masked_fill(~eval_m, -torch.inf)
                eval_lp = eval_logits - eval_logits.logsumexp(dim=-1, keepdim=True)
                ce = -(tgt * eval_lp.masked_fill(~eval_m, 0.0)).sum()
                if res_l2_coef > 0.0:
                    m_dev = s.mask.to(dev)
                    valid_cnt = m_dev.sum().clamp(min=1).to(torch.float32)
                    res_sq = raw_dist.logits.masked_fill(~m_dev, 0.0).square().sum() / valid_cnt
                    s_loss = ce + res_l2_coef * res_sq
                else:
                    s_loss = ce
                losses.append(e["weight"] * s_loss)
            total_loss = torch.stack(losses).sum() / max(w_sum, 1e-8)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm, error_if_nonfinite=True)
            cf_optimizer.step()
            cur_val = _evaluate_cf_unbatched(model, val_entries, prior_bonus)
            cur_score = (1 if cur_val["neg_stay_rate"] >= 0.75 else 0, cur_val["expected_gain_60"], -cur_val["loss"])
            if cur_score > best_score:
                best_score = cur_score
                best_epoch = ep
                best_val = dict(cur_val)
                best_state = _snapshot_actor()

    assert best_state is not None and best_val is not None
    _restore_actor(best_state)
    return {
        "n_train": len(train_entries),
        "n_val": len(val_entries),
        "n_train_pos": n_train_pos,
        "n_val_pos": n_val_pos,
        "init_val_loss": float(init_val["loss"]),
        "final_val_loss": float(best_val["loss"]),
        "best_epoch": int(best_epoch),
        "val_pos_recall": float(best_val["pos_recall"]),
        "val_neg_stay_rate": float(best_val["neg_stay_rate"]),
        "val_expected_gain_60": float(best_val["expected_gain_60"]),
        "cf_seconds": perf_counter() - t_start,
    }


@dataclass
class _RolloutWeights:
    """把一次派发的模型快照按数据类型合并，每种类型只传一个共享存储句柄。"""

    blocks: list[tuple[torch.Tensor, list[tuple[str, torch.Size]]]]

    @classmethod
    def capture(cls, model: torch.nn.Module) -> _RolloutWeights:
        # 逐张量发送会让每个进程逐一向父进程索取文件描述符，64 路并发时排队明显。
        # 只合并相同设备、相同类型的参数与缓冲区，保留整型计数器、布尔掩码等原始精度。
        groups = defaultdict(list)
        for name, value in model.state_dict().items():
            groups[value.device, value.dtype].append((name, value.detach()))
        blocks = []
        for group in groups.values():
            # cat 即使只有一个张量也会分配独立存储，父进程随后执行 PPO 不会改变已派发权重。
            # 在源设备合并后一次搬到 CPU，同一批所有采样进程只读共享这块快照。
            flat = torch.cat([value.reshape(-1) for _, value in group]).cpu()
            blocks.append((flat.share_memory_(), [(name, value.shape) for name, value in group]))
        return cls(blocks)

    def unpack(self) -> dict[str, torch.Tensor]:
        # 只创建视图。后续 load_state_dict 负责拷入进程私有模型，避免把共享区用作可写参数。
        state = {}
        for flat, layout in self.blocks:
            parts = flat.split([shape.numel() for _, shape in layout])
            for (name, shape), part in zip(layout, parts):
                state[name] = part.view(shape)
        return state


def _rollout_worker_loop(
    conn,
    raw_config: dict,
    worker_id: int,
    train_cfg_dict: dict,
    base_seed: int,
    base_order_seed: int,
    phase_stride_s: float,
    shared_table_spec: dict | None = None,
    pack_chunk_size: int = 32,
    pack_max_demands: int | None = None,
    window_budget=None,
) -> None:
    """持久化 CPU 采样工作进程：跨多次 PPO 更新持续推进各自独立的连续时间环境。"""
    env = None
    try:
        _configure_worker_threads()
        cfg = TrainConfig(**{**train_cfg_dict, "device": "cpu", "torch_num_threads": 1})
        worker_seed = base_seed + worker_id * 1009
        worker_order_seed = base_order_seed + worker_id * 1009
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        env = build_env_from_raw(
            worker_seed,
            _sample_pat_dwell_scaled_raw(raw_config, cfg.train_pat_dwell_scale_range, worker_seed),
            start_time_offset_s=worker_id * phase_stride_s,
            shared_table_spec=shared_table_spec,
        )
        if not env.config.event_driven:
            raise ValueError("逐流异构图 MAPPO 并行训练需要启用 event_driven")
        _warmup_env_with_btrdr(env, cfg.warmup_seconds, worker_order_seed, cfg.use_lookahead)
        model = build_actor_critic(
            arch=cfg.arch,
            hidden_dim=cfg.hidden_dim,
            ablate_share=cfg.ablate_share,
            ablate_port=cfg.ablate_port,
            enable_alt_pool=cfg.enable_alt_pool,
            enable_bottleneck_pool=cfg.enable_bottleneck_pool,
            enable_unified_head=cfg.enable_unified_head,
            enable_critic_comp_readout=cfg.enable_critic_comp_readout,
            enable_peer_opp_head=cfg.enable_peer_opp_head,
            peer_opp_dim=cfg.peer_opp_dim,
            center_expiring_peer_opp=cfg.center_expiring_peer_opp,
            enable_hierarchical_head=cfg.enable_hierarchical_head,
            hier_route_bias_init=cfg.hier_route_bias_init,
            enable_critic_bw_head=cfg.enable_critic_bw_head,
            peer_opp_bw_prior_scale=cfg.peer_opp_bw_prior_scale,
            ablate_peer_opp_peer_cols=cfg.ablate_peer_opp_peer_cols,
            ablate_peer_wait=cfg.ablate_peer_wait,
        ).to("cpu")
        model.eval()
        order_rng = random.Random(worker_order_seed)
        worker_batch_idx = 0
        reset_epoch = 0
        conn.send(("ready", worker_id))

        while True:
            if cfg.profile_collect:
                # 等待派发属于空闲时间；消息可读后才计权重接收与反序列化。
                conn.poll(None)
                receive_start, cpu_start = perf_counter(), process_time()
            msg = conn.recv()
            if msg is None:
                break
            if len(msg) == 4:
                state_dict_cpu, rollout_steps, include_actor_chunks, target_s = msg
                # 只替换本次片段的物理时长；随机流、环境状态和事件上限沿用本进程的配置。
                cfg = replace(cfg, rollout_physical_seconds=target_s)
            elif len(msg) == 3:
                state_dict_cpu, rollout_steps, include_actor_chunks = msg
            else:
                state_dict_cpu, rollout_steps = msg
                include_actor_chunks = True
            # 每个环境先取得保底窗口。只有本批确实较快的环境才会从共享余额领取额外配额。
            # 余额由父进程在本批派发前重置，多个 worker 通过同一把锁避免重复领取。
            worker_cfg = cfg
            claimed = cfg.rollout_physical_seconds
            if window_budget is not None:
                nominal = cfg.rollout_physical_seconds
                claimed = nominal * cfg.dynamic_worker_min_ratio
                worker_cfg = replace(cfg, rollout_physical_seconds=claimed)

            def extend_window():
                nonlocal claimed
                with window_budget.get_lock():
                    # 仅改变续领粒度，不能为了对齐时间人为插入物理事件。余额和单环境上限仍是硬约束。
                    increment = cfg.shared_window_increment_s or nominal / 10
                    delta = min(increment, window_budget.value,
                                nominal * cfg.dynamic_worker_max_ratio - claimed)
                    if delta > 1e-10:
                        window_budget.value -= delta
                        claimed += delta
                return claimed
            # perf_counter 跨同一台主机的进程共享时钟，可对齐派发、发送和收齐时间。
            timing = {} if cfg.profile_collect else None
            # 保留旧字典消息的兼容路径，并将解包时间计入权重接收，便于前后对照。
            if isinstance(state_dict_cpu, _RolloutWeights):
                state_dict_cpu = state_dict_cpu.unpack()
            received = perf_counter() if timing is not None else 0.0
            model.load_state_dict(state_dict_cpu)
            if (
                cfg.reset_env_every_updates is not None
                and worker_batch_idx > 0
                and worker_batch_idx % int(cfg.reset_env_every_updates) == 0
            ):
                # 周期性将并行环境重置回初始错峰稳态分布，消除早期随机探索造成的长期过载漂移
                reset_epoch += 1
                if env is not None and hasattr(env.geometry, "close"):
                    env.geometry.close()
                cur_seed = worker_seed + reset_epoch * 100_003
                cur_order_seed = worker_order_seed + reset_epoch * 100_003
                env = build_env_from_raw(
                    cur_seed,
                    _sample_pat_dwell_scaled_raw(raw_config, cfg.train_pat_dwell_scale_range, cur_seed),
                    start_time_offset_s=worker_id * phase_stride_s,
                    shared_table_spec=shared_table_spec,
                )
                _warmup_env_with_btrdr(env, cfg.warmup_seconds, cur_order_seed, cfg.use_lookahead)
                order_rng = random.Random(cur_order_seed)
            # 动态同步当前轮次的冷建链 PAT 退火权重到 worker 环境配置，仅作用于训练期奖励
            cur_pat_w = scheduled_pat_start_weight(cfg, worker_batch_idx)
            if cur_pat_w is not None and env.config.weights.pat_start != cur_pat_w:
                env.config = replace(
                    env.config,
                    weights=replace(env.config.weights, pat_start=cur_pat_w),
                )
            worker_batch_idx += 1
            collect_start = perf_counter()
            rollout = collect_rollout(
                env, model, rollout_steps, worker_cfg, order_rng, timings=timing,
                extend_window=extend_window if window_budget is not None else None,
            )
            pack_start = perf_counter()
            collect_seconds = pack_start - collect_start
            # 合批架构在 worker 侧预合并分块并剥离无用字段；Critic 独立预热期不打包 Actor 分块以省 CPU 与 Pipe 传输
            payload = (
                pack_rollout_for_ipc(
                    rollout,
                    arch=cfg.arch,
                    clip_mode=cfg.clip_mode,
                    chunk_size=pack_chunk_size,
                    max_demands_per_chunk=pack_max_demands,
                    skip_forced=cfg.skip_forced_actor_samples,
                    include_actor_chunks=bool(include_actor_chunks),
                    local_credit_decay_rate=float(cfg.local_credit_decay_rate),
                )
                if cfg.arch in _BATCHED_ARCHES
                else rollout
            )
            pack_seconds = perf_counter() - pack_start
            if timing is not None:
                timing.update(receive_started_at=receive_start, received_at=received,
                              weight_receive_s=received-receive_start,
                              weight_load_s=collect_start-received, pack_s=pack_seconds)
                busy_parts = ("observe_s", "round_graph_s", "sample_critic_s", "env_step_s",
                              "bootstrap_s", "btrdr_s", "sample_round_s")
                timing["worker_unattributed_s"] = collect_seconds - sum(timing[k] for k in busy_parts)
                send_start = perf_counter()
            conn.send(
                (
                    "ok",
                    payload,
                    {
                        "env_time": float(env.time),
                        "collect_s": collect_seconds,
                        "pack_s": float(pack_seconds),
                        "worker_busy_s": float(collect_seconds + pack_seconds),
                        "arrivals": int(env.totals["arrivals"]),
                        "completions": int(env.totals["completions"]),
                        "invalid": int(env.totals["invalid"]),
                        "batch_events": int(rollout.batch_events),
                        "batch_physical_s": float(rollout.batch_physical_s),
                        "worker_target_s": claimed,
                        "raw_cost_sum": float(rollout.raw_cost_sum),
                        "waiting_cost_sum": float(rollout.waiting_cost_sum),
                        "interruption_cost_sum": float(rollout.interruption_cost_sum),
                        "latency_cost_sum": float(rollout.latency_cost_sum),
                        "non_exempt_switch_penalty_sum": float(rollout.non_exempt_switch_penalty_sum),
                    },
                )
            )
            if timing is not None:
                sent = perf_counter()
                # 实际 payload 已发送完毕，此时才知道 send 的序列化与阻塞时间。
                timing.update(ipc_send_s=sent-send_start, sent_at=sent, busy_s=sent-receive_start,
                              busy_cpu_s=process_time()-cpu_start)
                conn.send(timing)
    except BaseException as exc:  # pragma: no cover - 仅在子进程异常时将堆栈传回主进程
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None and hasattr(env.geometry, "close"):
            env.geometry.close()
        conn.close()


def update_worker_step_ema(
    prev_ema: list[float] | None,
    worker_stats: Sequence[dict],
    *,
    alpha: float = 0.5,
) -> list[float]:
    """按各 worker 最近一轮真实单事件耗时（含打包时间）更新指数滑动均值（秒/事件）。"""
    cur_rates: list[float] = []
    for ws in worker_stats:
        prof = ws.get("profile")
        if isinstance(prof, dict) and "busy_s" in prof:
            busy_s = float(prof["busy_s"])
        else:
            busy_s = float(ws.get("worker_busy_s", ws.get("collect_s", 0.0)))
        n_ev = max(int(ws.get("batch_events", 1)), 1)
        cur_rates.append(max(busy_s / float(n_ev), 1e-6))
    if prev_ema is None or len(prev_ema) != len(cur_rates):
        return cur_rates
    a = float(alpha)
    return [(1.0 - a) * float(old) + a * cur for old, cur in zip(prev_ema, cur_rates)]


def allocate_dynamic_worker_steps(
    total_events: int,
    sec_per_event: Sequence[float],
    *,
    min_ratio: float = 0.5,
    max_ratio: float = 1.5,
) -> list[int]:
    """按各 worker 单事件耗时倒数分配事件步数，在保证总事件数恒定的前提下削平尾部等待。"""
    w_cnt = len(sec_per_event)
    if w_cnt <= 0:
        raise ValueError("sec_per_event 不能为空")
    if total_events < w_cnt:
        raise ValueError(f"total_events({total_events}) 不能少于 worker 数({w_cnt})")
    if w_cnt == 1:
        return [int(total_events)]

    mean_steps = float(total_events) / float(w_cnt)
    low = min(total_events // w_cnt, max(1, int(math.floor(mean_steps * float(min_ratio)))))
    high = max(int(math.ceil(mean_steps)), int(math.ceil(mean_steps * float(max_ratio))))
    inv_costs = [1.0 / max(float(c), 1e-6) for c in sec_per_event]

    # 对单调分段线性函数 f(lam)=sum(clamp(lam * inv_costs[i], low, high)) 做二分求解，确保连续配额严格求和为 total_events
    min_inv = min(inv_costs)
    lo_lam = 0.0
    hi_lam = float(high) / max(min_inv, 1e-12)
    target = float(total_events)
    for _ in range(64):
        mid = 0.5 * (lo_lam + hi_lam)
        s = sum(min(float(high), max(float(low), mid * w)) for w in inv_costs)
        if s < target:
            lo_lam = mid
        else:
            hi_lam = mid
    opt_lam = 0.5 * (lo_lam + hi_lam)
    alloc = [min(float(high), max(float(low), opt_lam * w)) for w in inv_costs]

    # 在 [low, high] 边界约束下执行最大余数取整，并强制返回纯 Python int（兼容 ParallelRolloutPool 严格类型校验）
    steps = [max(low, min(high, int(math.floor(x)))) for x in alloc]
    diff = int(total_events) - sum(steps)
    if diff > 0:
        order = sorted(
            (i for i in range(w_cnt) if steps[i] < high),
            key=lambda i: (alloc[i] - steps[i], inv_costs[i], -i),
            reverse=True,
        )
        for i in order[:diff]:
            steps[i] += 1
    elif diff < 0:
        order = sorted(
            (i for i in range(w_cnt) if steps[i] > low),
            key=lambda i: (alloc[i] - steps[i], -inv_costs[i], i),
        )
        for i in order[: (-diff)]:
            steps[i] -= 1
    steps = [int(v) for v in steps]
    assert sum(steps) == int(total_events) and all(low <= v <= high for v in steps)
    return steps


@dataclass
class _PendingCollect:
    """异步采样预取句柄：记录派发时刻并由后台线程持续排空多进程 Pipe，防止 OS 管道阻塞 GPU 更新。"""

    steps: list[int]
    include_actor_chunks: bool
    profiling: bool
    started: float
    dispatched: float
    dispatch_starts: list[float]
    single_state_cpu: dict | None = None
    raw_payloads: list[bytes | None] | None = None
    recv_times: list[float] | None = None
    recv_durations: list[float] | None = None
    profile_timings: list[dict | None] | None = None
    profile_durations: list[float] | None = None
    wait_s_total: float = 0.0
    receiver_error: BaseException | None = None
    receiver_thread: threading.Thread | None = None


def balanced_physical_windows(
    target: float, rates: Sequence[float], low_ratio: float, high_ratio: float
) -> list[float]:
    """按每仿真秒的实测墙钟分配有界窗口；二分求共同忙时，使目标窗口之和守恒。"""
    low, high = target * low_ratio, target * high_ratio
    left, right = 0.0, high * max(rates)
    for _ in range(52):
        mid = (left + right) / 2
        if sum(min(high, max(low, mid / rate)) for rate in rates) < target * len(rates):
            left = mid
        else:
            right = mid
    return [min(high, max(low, right / rate)) for rate in rates]


class ParallelRolloutPool:
    """持久化多环境并行采样池（num_workers=1 时自动退化为零拷贝进程内模式）。"""

    def __init__(
        self,
        raw_config: dict,
        config: TrainConfig,
        *,
        num_workers: int = 1,
        phase_stride_s: float = 0.0,
    ) -> None:
        if isinstance(num_workers, bool) or num_workers < 1:
            raise ValueError("num_workers 必须是正整数")
        self.raw_config = deepcopy(raw_config)
        self.config = config
        self.num_workers = int(num_workers)
        self.phase_stride_s = float(phase_stride_s)
        self._processes: list = []
        self._conns: list = []
        self._shared_table = None
        self._single_env: RoutingEnv | None = None
        self._single_model = None
        self._single_order_rng = None
        self._pending_collect: _PendingCollect | None = None
        self.last_collect_profile: dict | None = None
        self._physical_rates: list[float] | None = None
        self._window_budget = None
        self._single_batch_idx = 0
        self._single_reset_epoch = 0

        if self.num_workers == 1:
            self._single_env = build_env_from_raw(
                config.seed,
                _sample_pat_dwell_scaled_raw(self.raw_config, config.train_pat_dwell_scale_range, config.seed),
            )
            if not self._single_env.config.event_driven:
                raise ValueError("逐流异构图 MAPPO 训练需要启用 event_driven")
            _warmup_env_with_btrdr(
                self._single_env, config.warmup_seconds, config.order_seed, config.use_lookahead
            )
            self._single_order_rng = random.Random(config.order_seed)
        else:
            # 提前上调文件描述符软限制，避免 96/128 worker 初始化时向子进程继承 1024 导致 EMFILE
            _raise_nofile_limit()
            from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

            self._shared_table = SharedWalkerGeometryTable(
                self.raw_config,
                max_start_offset_s=(
                    max(0, self.num_workers - 1) * max(0.0, self.phase_stride_s)
                    + max(0.0, float(config.warmup_seconds))
                ),
                enabled=True,
            )
            ctx = multiprocessing.get_context("spawn")
            if config.physical_window_schedule == "shared_budget":
                self._window_budget = ctx.Value("d", 0.0)
            cfg_dict = asdict(config)
            pack_chunk_size, pack_max_demands = _configured_chunk_limits(
                config, _resolve_device(config.device)
            )
            try:
                for wid in range(self.num_workers):
                    parent_conn, child_conn = ctx.Pipe()
                    proc = ctx.Process(
                        target=_rollout_worker_loop,
                        args=(
                            child_conn,
                            self.raw_config,
                            wid,
                            cfg_dict,
                            config.seed,
                            config.order_seed,
                            self.phase_stride_s,
                            self._shared_table.spec,
                            pack_chunk_size,
                            pack_max_demands,
                            self._window_budget,
                        ),
                        daemon=True,
                    )
                    proc.start()
                    child_conn.close()
                    self._processes.append(proc)
                    self._conns.append(parent_conn)
                for wid, conn in enumerate(self._conns):
                    tag = conn.recv()
                    if not isinstance(tag, tuple) or tag[0] != "ready":
                        raise RuntimeError(f"采样进程 {wid} 初始化失败：{tag}")
            except Exception:
                self.close()
                raise

    def has_pending_collect(self) -> bool:
        """返回当前是否存在尚未回收的异步预取采样批次。"""
        return self._pending_collect is not None

    def start_collect(
        self,
        model: torch.nn.Module,
        rollout_steps: int | list[int],
        *,
        include_actor_chunks: bool = True,
    ) -> None:
        """下发当前权重与各 worker 采样步数并在后台持续接收管道字节，支持与 GPU PPO 异步重叠。"""
        if self._pending_collect is not None:
            raise RuntimeError("上一批异步采样尚未通过 finish_collect() 回收")
        steps = (
            [rollout_steps] * self.num_workers
            if isinstance(rollout_steps, int)
            else list(rollout_steps)
        )
        if len(steps) != self.num_workers or any(type(n) is not int or n <= 0 for n in steps):
            raise ValueError("每个 worker 必须有一个正的片段长度")
        profiling = bool(self.config.profile_collect)
        if profiling and self.num_workers == 1:
            # 进程内路径没有 IPC，当前诊断只对多进程采样定义。
            raise ValueError("profile_collect 需要至少两个 worker")
        started = perf_counter()

        if self.num_workers == 1:
            device = next(model.parameters()).device
            single_state_cpu = (
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
                if device.type != "cpu"
                else None
            )
            self._pending_collect = _PendingCollect(
                steps=steps,
                include_actor_chunks=bool(include_actor_chunks),
                profiling=profiling,
                started=started,
                dispatched=perf_counter(),
                dispatch_starts=[],
                single_state_cpu=single_state_cpu,
            )
            return

        state_cpu = _RolloutWeights.capture(model)
        dispatch_starts: list[float] = []
        targets = None
        if self._window_budget is not None:
            self._window_budget.value = (self.num_workers * self.config.rollout_physical_seconds
                                         * (1 - self.config.dynamic_worker_min_ratio))
        if self.config.physical_window_schedule == "forecast" and self._physical_rates is not None:
            targets = balanced_physical_windows(
                self.config.rollout_physical_seconds, self._physical_rates,
                self.config.dynamic_worker_min_ratio, self.config.dynamic_worker_max_ratio,
            )
        for wid, (conn, length) in enumerate(zip(self._conns, steps)):
            if profiling:
                dispatch_starts.append(perf_counter())
            message = (state_cpu, length, bool(include_actor_chunks))
            conn.send(message if targets is None else (*message, targets[wid]))
        dispatched = perf_counter()

        req = _PendingCollect(
            steps=steps,
            include_actor_chunks=bool(include_actor_chunks),
            profiling=profiling,
            started=started,
            dispatched=dispatched,
            dispatch_starts=dispatch_starts,
            raw_payloads=[None] * self.num_workers,
            recv_times=[0.0] * self.num_workers,
            recv_durations=[0.0] * self.num_workers,
            profile_timings=[None] * self.num_workers,
            profile_durations=[0.0] * self.num_workers,
        )

        conns_snapshot = list(self._conns)

        def _drain_pipes() -> None:
            pending_conns = {conn: wid for wid, conn in enumerate(conns_snapshot)}
            try:
                while pending_conns:
                    wait_start = perf_counter()
                    ready = mp_connection.wait(pending_conns.keys())
                    if profiling:
                        req.wait_s_total += perf_counter() - wait_start
                    for conn in ready:
                        wid = pending_conns.pop(conn)
                        t_recv0 = perf_counter()
                        data = conn.recv_bytes()
                        t_recv1 = perf_counter()
                        req.raw_payloads[wid] = data
                        req.recv_durations[wid] = t_recv1 - t_recv0
                        req.recv_times[wid] = t_recv1
                        if profiling:
                            t_p0 = perf_counter()
                            req.profile_timings[wid] = conn.recv()
                            req.profile_durations[wid] = perf_counter() - t_p0
            except BaseException as exc:  # pragma: no cover - 仅在管道异常关闭时捕获回抛主线程
                req.receiver_error = exc

        recv_thread = threading.Thread(target=_drain_pipes, name="rollout-ipc-drain", daemon=True)
        req.receiver_thread = recv_thread
        self._pending_collect = req
        recv_thread.start()

    def finish_collect(
        self,
        *,
        sync_model: torch.nn.Module | None = None,
    ) -> tuple[list[Rollout | PackedRollout], list[dict]]:
        """等待后台采样与管道排空全部完成，反序列化并按 wid 确定性顺序返回结果。"""
        req = self._pending_collect
        if req is None:
            raise RuntimeError("没有正在进行的采样批次可供 finish_collect() 回收")
        self._pending_collect = None
        finish_enter = perf_counter()

        if self.num_workers == 1:
            assert self._single_env is not None and self._single_order_rng is not None
            if req.single_state_cpu is not None:
                if self._single_model is None:
                    self._single_model = build_actor_critic(
                        arch=self.config.arch,
                        hidden_dim=self.config.hidden_dim,
                        ablate_share=self.config.ablate_share,
                        ablate_port=self.config.ablate_port,
                        enable_alt_pool=self.config.enable_alt_pool,
                        enable_bottleneck_pool=self.config.enable_bottleneck_pool,
                        enable_unified_head=self.config.enable_unified_head,
                        enable_critic_comp_readout=self.config.enable_critic_comp_readout,
                        enable_peer_opp_head=self.config.enable_peer_opp_head,
                        peer_opp_dim=self.config.peer_opp_dim,
                        center_expiring_peer_opp=self.config.center_expiring_peer_opp,
                        enable_hierarchical_head=self.config.enable_hierarchical_head,
                        hier_route_bias_init=self.config.hier_route_bias_init,
                        enable_critic_bw_head=self.config.enable_critic_bw_head,
                        peer_opp_bw_prior_scale=self.config.peer_opp_bw_prior_scale,
                        ablate_peer_opp_peer_cols=self.config.ablate_peer_opp_peer_cols,
                        ablate_peer_wait=self.config.ablate_peer_wait,
                    ).to("cpu")
                    self._single_model.eval()
                self._single_model.load_state_dict(req.single_state_cpu)
                sample_model = self._single_model
            else:
                if sync_model is None:
                    raise RuntimeError("CPU 单进程模式缺少模型引用")
                sample_model = sync_model
            if (
                self.config.reset_env_every_updates is not None
                and self._single_batch_idx > 0
                and self._single_batch_idx % int(self.config.reset_env_every_updates) == 0
            ):
                # 单进程模式同步执行周期环境重置与预热，确保与多进程语义一致
                self._single_reset_epoch += 1
                if hasattr(self._single_env.geometry, "close"):
                    self._single_env.geometry.close()
                cur_seed = self.config.seed + self._single_reset_epoch * 100_003
                cur_order_seed = self.config.order_seed + self._single_reset_epoch * 100_003
                self._single_env = build_env_from_raw(
                    cur_seed,
                    _sample_pat_dwell_scaled_raw(self.raw_config, self.config.train_pat_dwell_scale_range, cur_seed),
                )
                _warmup_env_with_btrdr(
                    self._single_env,
                    self.config.warmup_seconds,
                    cur_order_seed,
                    self.config.use_lookahead,
                )
                self._single_order_rng = random.Random(cur_order_seed)
            # 单进程模式同步更新当前轮次的冷建链 PAT 退火权重
            cur_pat_w = scheduled_pat_start_weight(self.config, self._single_batch_idx)
            if cur_pat_w is not None and self._single_env.config.weights.pat_start != cur_pat_w:
                self._single_env.config = replace(
                    self._single_env.config,
                    weights=replace(self._single_env.config.weights, pat_start=cur_pat_w),
                )
            self._single_batch_idx += 1
            collect_start = perf_counter()
            rollout = collect_rollout(
                self._single_env,
                sample_model,
                req.steps[0],
                self.config,
                self._single_order_rng,
            )
            collect_s = perf_counter() - collect_start
            stats = {
                "collect_s": collect_s,
                "pack_s": 0.0,
                "worker_busy_s": collect_s,
                "env_time": float(self._single_env.time),
                "arrivals": int(self._single_env.totals["arrivals"]),
                "completions": int(self._single_env.totals["completions"]),
                "invalid": int(self._single_env.totals["invalid"]),
                "batch_events": int(rollout.batch_events),
                "batch_physical_s": float(rollout.batch_physical_s),
                "raw_cost_sum": float(rollout.raw_cost_sum),
                "waiting_cost_sum": float(rollout.waiting_cost_sum),
                "interruption_cost_sum": float(rollout.interruption_cost_sum),
                "latency_cost_sum": float(rollout.latency_cost_sum),
                "non_exempt_switch_penalty_sum": float(rollout.non_exempt_switch_penalty_sum),
            }
            return [rollout], [stats]

        if req.receiver_thread is not None:
            req.receiver_thread.join()
        if req.receiver_error is not None:
            raise req.receiver_error

        rollouts: list = [None] * self.num_workers
        worker_stats: list[dict] = [{} for _ in range(self.num_workers)]
        assert req.raw_payloads is not None and req.recv_times is not None and req.recv_durations is not None
        deserialize_start = perf_counter()
        for wid in range(self.num_workers):
            data = req.raw_payloads[wid]
            if data is None:
                raise RuntimeError(f"采样进程 {wid} 未返回有效载荷")
            reply = ForkingPickler.loads(data)
            req.raw_payloads[wid] = None
            if not isinstance(reply, tuple) or reply[0] != "ok":
                raise RuntimeError(f"采样进程 {wid} 运行失败：{reply}")
            rollouts[wid] = reply[1]
            worker_stats[wid] = reply[2]
            if req.profiling:
                assert req.profile_timings is not None
                timing = req.profile_timings[wid]
                assert timing is not None
                timing.update(
                    dispatch_started_at=req.dispatch_starts[wid],
                    parent_received_at=req.recv_times[wid],
                )
                worker_stats[wid]["profile"] = timing
        deserialize_s = perf_counter() - deserialize_start
        if self.config.physical_window_schedule == "forecast":
            # 以实际推进的物理秒数为分母；只读取已完成窗口，避免利用未来事件。
            rates = [max(1e-9, w["worker_busy_s"]) / max(1e-9, w["batch_physical_s"])
                     for w in worker_stats]
            alpha = self.config.dynamic_worker_ema_alpha
            self._physical_rates = rates if self._physical_rates is None else [
                alpha * new + (1 - alpha) * old for new, old in zip(rates, self._physical_rates)
            ]

        if req.profiling:
            wall = perf_counter() - req.started
            receive_s = sum(req.recv_durations)
            profile_receive_s = sum(req.profile_durations or ())
            phases = dict(
                weight_dispatch_s=req.dispatched - req.started,
                wait_ready_s=req.wait_s_total,
                receive_bytes_s=receive_s,
                deserialize_s=deserialize_s,
                profile_receive_s=profile_receive_s,
            )
            self.last_collect_profile = dict(
                collect_wall_s=wall,
                exposed_wait_s=perf_counter() - finish_enter,
                **phases,
                parent_unattributed_s=wall - sum(phases.values()),
            )
        return rollouts, worker_stats

    def collect(
        self,
        model: torch.nn.Module,
        rollout_steps: int | list[int],
        *,
        include_actor_chunks: bool = True,
    ) -> tuple[list[Rollout | PackedRollout], list[dict]]:
        """同步权重并采集独立轨迹；传列表时可为每条轨迹指定不同事件数。"""
        self.start_collect(model, rollout_steps, include_actor_chunks=include_actor_chunks)
        return self.finish_collect(sync_model=model)

    def primary_env_summary(self) -> dict | None:
        if self._single_env is not None:
            return self._single_env.summary()
        return None

    def primary_env_configs(self) -> tuple[dict, dict | None]:
        spec = self._shared_table.spec if self._shared_table is not None else None
        env = self._single_env or build_env_from_raw(
            self.config.seed,
            self.raw_config,
            shared_table_spec=spec,
        )
        env_cfg = asdict(env.config) if is_dataclass(env.config) else vars(env.config).copy()
        sc_cfg = getattr(env, "scenario_config", None)
        if self._single_env is None and hasattr(env.geometry, "close"):
            env.geometry.close()
        return env_cfg, sc_cfg

    def close(self) -> None:
        pending = self._pending_collect
        self._pending_collect = None
        for conn in self._conns:
            try:
                conn.send(None)
                conn.close()
            except OSError:
                pass
        for proc in self._processes:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        if pending is not None and pending.receiver_thread is not None and pending.receiver_thread.is_alive():
            pending.receiver_thread.join(timeout=2.0)
        self._conns.clear()
        self._processes.clear()
        if self._shared_table is not None:
            self._shared_table.close()
            self._shared_table = None
        if self._single_env is not None and hasattr(self._single_env.geometry, "close"):
            self._single_env.geometry.close()

    def __enter__(self) -> ParallelRolloutPool:
        _raise_nofile_limit()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _partition_chunk_indices(n_chunks: int, num_minibatches: int) -> list[list[int]]:
    """将分块索引均匀随机切分为不超过可用块数的 minibatch 索引列表。"""
    if n_chunks <= 0:
        return []
    # num_minibatches <= 1 时跳过 randperm，保持与全批更新完全一致的随机流与顺序
    if num_minibatches <= 1:
        return [list(range(n_chunks))]
    n_mb = min(int(num_minibatches), n_chunks)
    perm = torch.randperm(n_chunks).tolist()
    return [perm[i::n_mb] for i in range(n_mb)]


def _actor_groups(
    model,
    params,
    scale,
    *,
    split_encoder: bool = False,
    peer_head_lr_scale: float = 1.0,
):
    """按原参数次序连续分组，确保检查点中优化器参数顺序和历史诊断工具一致。

    支持为底层图编码器（`scale`）与顶层同伴残差头（`peer_head_lr_scale`）独立设置学习率倍率。
    """
    peer_scale = float(peer_head_lr_scale)
    if scale == 1 and not split_encoder and peer_scale == 1.0:
        return params
    encoder = {id(p) for p in model.actor_encoder.parameters()}
    peer_head = getattr(model, "actor_peer_head", None)
    peer_ids = {id(p) for p in peer_head.parameters()} if peer_head is not None else set()
    groups = []
    for param in params:
        is_enc = id(param) in encoder
        is_peer = (not is_enc) and (id(param) in peer_ids)
        ratio = scale if is_enc else (peer_scale if is_peer else 1.0)
        if (
            not groups
            or groups[-1]["lr_scale"] != ratio
            or groups[-1].get("is_encoder", False) != is_enc
        ):
            groups.append({"params": [], "lr_scale": ratio, "is_encoder": is_enc})
        groups[-1]["params"].append(param)
    return groups


def _history_scale(advantages, group, update_actor):
    """滞后一批的公共尺度。用价值预热批初始化，保存到 Adam 参数组以随优化器一起续训。"""
    previous = group.get("advantage_ms")
    if previous is None and update_actor:
        raise ValueError("history_rms 需要先执行至少一轮 Critic 预热")
    current = float(advantages.square().mean())
    # 先固定本批要用的分母，再纳入当前样本。预热批不更新策略，允许用自身初始化。
    scale = math.sqrt(previous if previous is not None else current)
    group["advantage_ms"] = current if previous is None else 0.9 * previous + 0.1 * current
    return advantages / max(scale, 1e-8)


def update_mappo_from_rollouts(
    model,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_params: list[torch.nn.Parameter],
    critic_params: list[torch.nn.Parameter],
    rollouts: list[Rollout | PackedRollout],
    config: TrainConfig,
    *,
    normalize_per_env: bool = True,
    chunk_size: int | None = None,
    epoch_callback=None,
    update_actor: bool = True,
    actor_cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
    coalesce_minibatches: bool = True,
    cache_r3_port: bool = True,
    bc_ref_model=None,
    bc_kl_coef: float = 0.0,
    ppo_profile: dict | None = None,
    is_stale_policy: bool = False,
    entropy_coefficient: float | None = None,
) -> dict:
    """跨多条独立轨迹计算连续时间 GAE 并执行合批（GPU/CPU）Actor–Critic 解耦更新。"""
    t_update_start = perf_counter() if ppo_profile is not None else 0.0
    eff_ent_coef = float(
        config.entropy_coefficient if entropy_coefficient is None else entropy_coefficient
    )
    device = next(model.parameters()).device
    if actor_cuda_events is not None and (
        device.type != "cuda" or model.arch not in _BATCHED_ARCHES or not update_actor
    ):
        raise ValueError("Actor CUDA 计时需要 CUDA 合批 Actor 更新")
    packed_flags = [isinstance(r, PackedRollout) for r in rollouts]
    is_packed = bool(rollouts) and all(packed_flags)
    if any(packed_flags) and not is_packed:
        raise TypeError("update_mappo_from_rollouts 不支持混用 Rollout 与 PackedRollout")
    if is_packed:
        if model.arch not in _BATCHED_ARCHES:
            raise ValueError(f"PackedRollout 仅支持合批架构，收到：{model.arch}")
        for r in rollouts:
            assert isinstance(r, PackedRollout)
            if r.arch != model.arch or r.clip_mode != config.clip_mode:
                raise ValueError(
                    f"PackedRollout 配置不匹配：packed=({r.arch}, {r.clip_mode}) vs ({model.arch}, {config.clip_mode})"
                )

    env_advantages: list[torch.Tensor] = []
    env_targets: list[torch.Tensor] = []
    env_graphs: list = []
    env_samples: list = []
    all_rewards: list[float] = []
    all_old_values: list[float] = []

    for rollout in rollouts:
        rewards = torch.tensor(rollout.rewards, dtype=torch.float32, device=device)
        old_values = torch.tensor(rollout.values, dtype=torch.float32, device=device)
        durations = torch.tensor(rollout.durations, dtype=torch.float32, device=device)
        raw_adv, targets = continuous_time_gae(
            rewards,
            old_values,
            durations,
            rollout.bootstrap_value,
            config.discount_rate,
            config.gae_lambda,
            gae_decay_rate=config.gae_decay_rate,
        )
        env_advantages.append(raw_adv.detach())
        env_targets.append(targets.detach())
        if not is_packed:
            env_graphs.extend(rollout.graphs)
            env_samples.extend(rollout.flow_samples)
        all_rewards.extend(rollout.rewards)
        all_old_values.extend(rollout.values)

    raw_advantages = torch.cat(env_advantages, dim=0)
    targets = torch.cat(env_targets, dim=0)
    old_values_all = torch.tensor(all_old_values, dtype=torch.float32, device=device)
    rewards_all = torch.tensor(all_rewards, dtype=torch.float32, device=device)

    model.critic_readout_fp32 = config.critic_readout_fp32
    if config.normalize_advantage:
        if config.advantage_mode == "history_rms":
            actor_advantages = _history_scale(raw_advantages, actor_optimizer.param_groups[0], update_actor)
        elif normalize_per_env and config.advantage_mode == "legacy":
            norm_chunks = []
            for chunk in env_advantages:
                if chunk.numel() > 1 and float(chunk.std(unbiased=False)) > 1e-8:
                    norm_chunks.append((chunk - chunk.mean()) / (chunk.std(unbiased=False) + 1e-8))
                else:
                    norm_chunks.append(chunk)
            actor_advantages = torch.cat(norm_chunks, dim=0)
        elif raw_advantages.numel() > 1 and float(raw_advantages.std(unbiased=False)) > 1e-8:
            actor_advantages = (raw_advantages - raw_advantages.mean()) / (
                raw_advantages.std(unbiased=False) + 1e-8
            )
        else:
            actor_advantages = raw_advantages
    else:
        actor_advantages = raw_advantages

    target_var = float(targets.var(unbiased=False)) if targets.numel() > 1 else 0.0
    explained_var = (
        1.0 - float((targets - old_values_all).var(unbiased=False)) / target_var
        if target_var > 1e-12
        else 0.0
    )

    skip_forced = bool(getattr(config, "skip_forced_actor_samples", True))
    all_raw_samples: list = []
    flat_samples: list = []
    active_event_ranges: list[tuple[int, int]] = []
    event_total_k: list[int] = []
    if is_packed:
        active_offset = 0
        total_flows = 0
        for r in rollouts:
            assert isinstance(r, PackedRollout)
            r_k_list = (
                r.event_total_k
                if r.event_total_k
                else [e - s for s, e in r.event_sample_ranges]
            )
            event_total_k.extend(r_k_list)
            for s_s, s_e in r.event_sample_ranges:
                active_event_ranges.append((active_offset + s_s, active_offset + s_e))
            active_offset += r.active_flows if r.event_total_k else r.total_flows
            total_flows += r.total_flows
        active_flows = active_offset
    else:
        for samples in env_samples:
            all_raw_samples.extend(samples)
            event_total_k.append(len(samples))
            s_start = len(flat_samples)
            if skip_forced:
                for s in samples:
                    if is_trainable_actor_sample(s):
                        flat_samples.append(s)
            else:
                flat_samples.extend(samples)
            active_event_ranges.append((s_start, len(flat_samples)))
        total_flows = len(all_raw_samples)
        active_flows = len(flat_samples)

    # 按架构与设备显存自适应选择分块粒度；显式传入 chunk_size 时优先尊重调用方指定值
    default_chunk_size, max_demands = _configured_chunk_limits(config, device, arch=model.arch)
    eff_chunk_size = default_chunk_size if chunk_size is None else int(chunk_size)
    num_events = len(rewards_all)
    non_empty_ev_ids = [idx for idx, k in enumerate(event_total_k) if k > 0]
    non_empty_events = len(non_empty_ev_ids)
    active_non_empty_events = sum(1 for s, e in active_event_ranges if e > s)
    base_event_advantages = actor_advantages
    event_equal_scales: torch.Tensor | None = None
    if config.actor_equal_active_event_weight and active_non_empty_events:
        # 降低同一事件内大量有效流对共享优势的重复计权。保持有效样本总权重，
        # 从而与原配置使用相同量级的学习率；Critic 目标和优势归一化不变。
        multiplicity = actor_advantages.new_tensor([e - s for s, e in active_event_ranges])
        mean_count = active_flows / active_non_empty_events
        event_equal_scales = mean_count / multiplicity.clamp_min(1)
        actor_advantages = actor_advantages * event_equal_scales

    # 预先建立可训练样本到事件/原始轮流数 K_e 的映射，供局域优势混合与分块元信息复用
    sample_event_idx = [0] * active_flows
    sample_k_flows = [0] * active_flows
    for ev_idx, (s_start, s_end) in enumerate(active_event_ranges):
        k_f = event_total_k[ev_idx]
        for idx in range(s_start, s_end):
            sample_event_idx[idx] = ev_idx
            sample_k_flows[idx] = k_f

    # 方案 1：计算跨轨迹交叉拟合的逐流局域子团队优势，并与未等权团队优势按剩余窗口混合
    sample_adv: torch.Tensor | None = None
    local_diag: dict[str, float] = {}
    if (
        float(getattr(config, "local_credit_weight", 0.0)) > 0.0
        and config.clip_mode == "per_flow"
        and active_flows > 0
        and update_actor
    ):
        if is_packed:
            per_r_rets = [r.sample_local_returns for r in rollouts]  # type: ignore[union-attr]
            per_r_feats = [r.sample_local_features for r in rollouts]  # type: ignore[union-attr]
            per_r_hors = [r.sample_local_horizons for r in rollouts]  # type: ignore[union-attr]
        else:
            per_r_rets = []
            per_r_feats = []
            per_r_hors = []
            for r in rollouts:
                assert isinstance(r, Rollout)
                if getattr(r, "step_flow_rewards", None):
                    r_active_fids = [
                        [
                            int(s.flow_id)
                            for s in ev_samples
                            if (not skip_forced or is_trainable_actor_sample(s))
                        ]
                        for ev_samples in r.flow_samples
                    ]
                    r_rets, r_feats, r_hors = compute_rollout_local_stats(
                        r.step_flow_rewards,
                        r.durations,
                        r.step_local_neighbors,
                        r.step_flow_states,
                        r_active_fids,
                        decay_rate=float(config.local_credit_decay_rate),
                    )
                else:
                    r_rets, r_feats, r_hors = [], [], []
                per_r_rets.append(r_rets)
                per_r_feats.append(r_feats)
                per_r_hors.append(r_hors)
        if sum(len(x) for x in per_r_rets) == active_flows:
            local_advs, eff_weights, local_diag = compute_crossfitted_local_advantages(
                per_r_rets,
                per_r_feats,
                per_r_hors,
                min_horizon_s=float(config.local_credit_min_horizon_s),
                local_weight=float(config.local_credit_weight),
            )
            sample_ev_t = torch.tensor(sample_event_idx, dtype=torch.long, device=device)
            local_adv_t = torch.tensor(local_advs, dtype=torch.float32, device=device)
            eff_w_t = torch.tensor(eff_weights, dtype=torch.float32, device=device)
            # 先按未等权事件优势与逐流局域优势混合，再统一施加事件等权倍率
            sample_adv = (1.0 - eff_w_t) * base_event_advantages[sample_ev_t] + eff_w_t * local_adv_t
            if event_equal_scales is not None:
                sample_adv = sample_adv * event_equal_scales[sample_ev_t]

    # 计算被跳过的唯一合法动作（零梯度）样本在 Actor 损失与按流数统计中的精确常数补偿
    forced_clip_k_counts: dict[str, int] = defaultdict(int)
    if config.clip_mode == "per_flow":
        forced_per_ev = [
            event_total_k[e] - (active_event_ranges[e][1] - active_event_ranges[e][0])
            for e in range(num_events)
        ]
        forced_const_obj = (
            torch.tensor(forced_per_ev, dtype=torch.float32, device=device) * actor_advantages
        ).sum().detach()
        if config.actor_equal_active_event_weight:
            forced_const_obj = actor_advantages.new_zeros(())
        for e, f_cnt in enumerate(forced_per_ev):
            if f_cnt > 0:
                forced_clip_k_counts[str(event_total_k[e])] += f_cnt
    else:
        forced_joint_mask = [
            1.0
            if (event_total_k[e] > 0 and active_event_ranges[e][1] == active_event_ranges[e][0])
            else 0.0
            for e in range(num_events)
        ]
        forced_const_obj = (
            torch.tensor(forced_joint_mask, dtype=torch.float32, device=device) * actor_advantages
        ).sum().detach()
        for e, flag in enumerate(forced_joint_mask):
            if flag > 0.0:
                forced_clip_k_counts[str(event_total_k[e])] += 1

    if model.arch in _BATCHED_ARCHES:
        if ppo_profile is not None:
            ppo_profile["gae_adv_s"] = perf_counter() - t_update_start
        h2d_critic_s = 0.0
        h2d_actor_s = 0.0
        if is_packed:
            critic_chunks = []
            actor_chunks = []
            actor_spans: list[tuple[int, int]] = []
            sample_old_lps: list[float] = []
            active_offset = 0
            for r in rollouts:
                assert isinstance(r, PackedRollout)
                if ppo_profile is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_hc = perf_counter()
                critic_chunks.extend(_move_critic_chunks(r.critic_chunks_cpu, device))
                if ppo_profile is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    h2d_critic_s += perf_counter() - t_hc
                    t_ha = perf_counter()
                # Critic 独立预热阶段完全跳过 Actor H2D 传输、张量封装与端口缓存构造
                if update_actor and r.actor_chunks_cpu:
                    actor_chunks.extend(_move_actor_chunks(r.actor_chunks_cpu, device))
                    for a_s, a_e in r.actor_spans:
                        actor_spans.append((active_offset + a_s, active_offset + a_e))
                if ppo_profile is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    h2d_actor_s += perf_counter() - t_ha
                sample_old_lps.extend(r.sample_old_lps)
                active_offset += r.active_flows if r.event_total_k else r.total_flows
        else:
            # 启用多 minibatch 时收紧未打包分块粒度，确保单进程/小批量场景也可切分出足够的块
            critic_chunk_size = (
                min(eff_chunk_size, max(1, len(env_graphs) // config.num_minibatches))
                if config.num_minibatches > 1 and env_graphs
                else eff_chunk_size
            )
            if ppo_profile is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_hc = perf_counter()
            critic_chunks = _prepare_critic_chunks(
                env_graphs,
                device,
                chunk_size=critic_chunk_size,
                max_demands_per_chunk=max_demands,
            )
            if ppo_profile is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                h2d_critic_s = perf_counter() - t_hc
                t_ha = perf_counter()
            sample_graphs = [s.graph for s in flat_samples]
            if update_actor and flat_samples:
                actor_chunk_size = (
                    min(eff_chunk_size, max(1, len(flat_samples) // config.num_minibatches))
                    if config.num_minibatches > 1
                    else eff_chunk_size
                )
                actor_spans = (
                    _split_event_sample_spans(
                        sample_graphs,
                        active_event_ranges,
                        chunk_size=actor_chunk_size,
                        max_demands_per_chunk=max_demands,
                    )
                    if config.clip_mode == "joint"
                    else _split_graph_indices(
                        sample_graphs,
                        chunk_size=actor_chunk_size,
                        max_demands_per_chunk=max_demands,
                    )
                )
                actor_chunks = _prepare_actor_chunks(
                    flat_samples,
                    device,
                    chunk_size=actor_chunk_size,
                    max_demands_per_chunk=max_demands,
                    spans=actor_spans,
                )
            else:
                actor_spans = []
                actor_chunks = []
            if ppo_profile is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                h2d_actor_s = perf_counter() - t_ha
            sample_old_lps = [float(s.old_log_prob) for s in flat_samples]

        # 预计算各 Critic 分块对应的全局事件切片范围，供随机打乱 minibatch 时精确索引 targets
        critic_chunk_slices: list[tuple[int, int]] = []
        ev_cursor = 0
        for chunk in critic_chunks:
            n_sub = chunk[3]
            critic_chunk_slices.append((ev_cursor, ev_cursor + n_sub))
            ev_cursor += n_sub

        # 预先建立分块与旧对数概率的索引映射，供分块梯度累积复用
        actor_chunk_meta: list[dict] = []
        if update_actor and actor_chunks:
            for start, end in actor_spans:
                ev_idx_t = torch.tensor(sample_event_idx[start:end], dtype=torch.long, device=device)
                old_lp_t = torch.tensor(sample_old_lps[start:end], dtype=torch.float32, device=device)
                n_flows_chunk = end - start
                if config.clip_mode == "joint":
                    unique_ev, local_ev_idx = torch.unique(ev_idx_t, sorted=True, return_inverse=True)
                    ev_adv_t = actor_advantages[unique_ev]
                    ev_k_cpu = [event_total_k[e_id] for e_id in unique_ev.tolist()]
                    actor_chunk_meta.append({
                        "ev_idx": ev_idx_t,
                        "old_lp": old_lp_t,
                        "local_ev_idx": local_ev_idx,
                        "n_ev": len(ev_k_cpu),
                        "ev_adv": ev_adv_t,
                        "n_flows": n_flows_chunk,
                        "clip_k_labels": ev_k_cpu,
                    })
                else:
                    actor_chunk_meta.append({
                        "ev_idx": ev_idx_t,
                        "old_lp": old_lp_t,
                        "adv": (sample_adv[start:end] if sample_adv is not None else actor_advantages[ev_idx_t]),
                        "n_flows": n_flows_chunk,
                        "clip_k_labels": sample_k_flows[start:end],
                    })
        non_empty_ev_t = torch.tensor(non_empty_ev_ids, dtype=torch.long, device=device)

        port_cache_s = 0.0
        if cache_r3_port and model.arch == "r3_hetero" and not getattr(model, "ablate_port", False):
            if ppo_profile is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pc = perf_counter()
            # 在进入多 epoch 循环前一次性在目标设备上预计算静态端口分组与竞争计数，避免重复排序与 GPU->CPU 同步
            critic_chunks = _attach_r3_port_cache_to_critic_chunks(critic_chunks)
            if update_actor and actor_chunks:
                actor_chunks = _attach_r3_port_cache_to_actor_chunks(actor_chunks)
            if ppo_profile is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                port_cache_s = perf_counter() - t_pc

        critic_chunk_graphs = [int(c[3]) for c in critic_chunks]
        critic_chunk_demands = [int(c[0].demand_flow_idx.shape[0]) for c in critic_chunks]
        actor_chunk_graphs = [int(c[1]) for c in actor_chunks]
        actor_chunk_demands = [int(c[0].demand_flow_idx.shape[0]) for c in actor_chunks]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        last_diag: dict = {}
        denom_clip = total_flows if config.clip_mode == "per_flow" else non_empty_events
        eff_clip_eps = (
            float(config.async_clip_epsilon)
            if (is_stale_policy and config.async_clip_epsilon is not None)
            else float(config.clip_epsilon)
        )
        stale_init_kl_sum = 0.0
        stale_init_ratio_sum = 0.0
        stale_init_ratio_abs_dev_sum = 0.0
        stale_init_count = 0
        stale_init_clip_count = 0
        stale_init_clip_denom = 0
        critic_prof_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        actor_prof_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        critic_cpu_s = 0.0
        actor_cpu_s = 0.0
        for epoch_index in range(config.epochs):
            # 1) Critic 按 minibatch 随机打乱分块并分别执行梯度裁剪与参数更新
            critic_mb_groups = _partition_chunk_indices(len(critic_chunks), config.num_minibatches)
            v_sq_terms: list[torch.Tensor] = []
            critic_norms: list[float] = []
            if ppo_profile is not None:
                if device.type == "cuda":
                    c_start = torch.cuda.Event(enable_timing=True)
                    c_start.record()
                else:
                    t_c_epoch = perf_counter()
            for mb_indices in critic_mb_groups:
                critic_optimizer.zero_grad(set_to_none=True)
                mb_events = sum(
                    critic_chunk_slices[idx][1] - critic_chunk_slices[idx][0]
                    for idx in mb_indices
                )
                mb_v_sq: list[torch.Tensor] = []
                if coalesce_minibatches and model.arch == "r3_hetero" and len(mb_indices) > 1:
                    critic_bins = _pack_chunk_indices_ffd(
                        mb_indices,
                        critic_chunk_graphs,
                        critic_chunk_demands,
                        eff_chunk_size,
                        max_demands,
                    )
                    critic_items = (
                        _merge_critic_chunks(
                            [critic_chunks[idx] for idx in b],
                            [
                                targets[critic_chunk_slices[idx][0] : critic_chunk_slices[idx][1]]
                                for idx in b
                            ],
                        )
                        for b in critic_bins
                    )
                else:
                    critic_items = (
                        (
                            critic_chunks[idx],
                            targets[critic_chunk_slices[idx][0] : critic_chunk_slices[idx][1]],
                        )
                        for idx in mb_indices
                    )
                for chunk, target_slice in critic_items:
                    with _amp_bf16_context(device, config.use_amp_bf16):
                        v_chunk = _forward_critic_chunk(model, chunk)
                    v_sq = (v_chunk.float() - target_slice).square().sum()
                    (config.value_coefficient * v_sq / mb_events).backward()
                    mb_v_sq.append(v_sq.detach())
                    v_sq_terms.append(v_sq.detach())
                mb_v_loss = float(torch.stack(mb_v_sq).sum()) / mb_events
                if not math.isfinite(mb_v_loss):
                    raise FloatingPointError("并行 MAPPO Critic 损失出现非有限值")
                critic_norms.append(
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            critic_params, config.max_grad_norm, error_if_nonfinite=True
                        )
                    )
                )
                critic_optimizer.step()
            if ppo_profile is not None:
                if device.type == "cuda":
                    c_end = torch.cuda.Event(enable_timing=True)
                    c_end.record()
                    critic_prof_events.append((c_start, c_end))
                else:
                    critic_cpu_s += perf_counter() - t_c_epoch

            # 2) Actor 按 minibatch 随机打乱分块并保持梯度均值尺度与全批等价（Critic 独立预热期跳过 Actor 更新）
            actor_obj_terms: list[torch.Tensor] = []
            ent_terms: list[torch.Tensor] = []
            kl_terms: list[torch.Tensor] = []
            bc_kl_terms: list[torch.Tensor] = []
            clip_flags_list: list[torch.Tensor] = []
            epoch_clip_k_labels: list[int] = []
            actor_norms: list[float] = []
            event_log_diff_acc = torch.zeros((num_events,), dtype=torch.float32, device=device)

            if update_actor and actor_chunks:
                if actor_cuda_events is not None or (ppo_profile is not None and device.type == "cuda"):
                    # 诊断事件覆盖整个 Actor 区间，调用方在更新结束后统一同步。
                    actor_start = torch.cuda.Event(enable_timing=True)
                    actor_start.record()
                elif ppo_profile is not None:
                    t_a_epoch = perf_counter()
                actor_mb_groups = _partition_chunk_indices(len(actor_chunks), config.num_minibatches)
                for mb_order_idx, mb_indices in enumerate(actor_mb_groups):
                    actor_optimizer.zero_grad(set_to_none=True)
                    # 按 minibatch 所含可训练流数/非空可训练事件占比缩放全局事件分母，使梯度期望与全批完全同尺度
                    if config.clip_mode == "per_flow":
                        mb_flows = sum(actor_chunk_meta[idx]["n_flows"] for idx in mb_indices)
                        mb_denom = num_events * (mb_flows / active_flows)
                    else:
                        mb_ev_cnt = sum(actor_chunk_meta[idx]["n_ev"] for idx in mb_indices)
                        mb_denom = num_events * (mb_ev_cnt / active_non_empty_events)
                    mb_actor_obj: list[torch.Tensor] = []
                    mb_ent: list[torch.Tensor] = []

                    if coalesce_minibatches and model.arch == "r3_hetero" and len(mb_indices) > 1:
                        actor_bins = _pack_chunk_indices_ffd(
                            mb_indices,
                            actor_chunk_graphs,
                            actor_chunk_demands,
                            eff_chunk_size,
                            max_demands,
                        )
                        actor_items = (
                            _merge_actor_chunks(
                                [actor_chunks[idx] for idx in b],
                                [actor_chunk_meta[idx] for idx in b],
                                config.clip_mode,
                            )
                            for b in actor_bins
                        )
                    else:
                        actor_items = (
                            (actor_chunks[idx], actor_chunk_meta[idx]) for idx in mb_indices
                        )

                    for chunk_data, meta in actor_items:
                        epoch_clip_k_labels.extend(meta["clip_k_labels"])
                        with _amp_bf16_context(device, config.use_amp_bf16):
                            masked_logits, acts_t, masks_pad = _forward_actor_chunk_masked_logits(
                                model, chunk_data, prior_bonus=config.btrdr_residual_prior
                            )
                        masked_logits = masked_logits.float()
                        log_probs_all = masked_logits - masked_logits.logsumexp(
                            dim=-1, keepdim=True
                        )
                        new_lps = log_probs_all.gather(1, acts_t.unsqueeze(1)).squeeze(1)
                        probs_all = log_probs_all.exp()
                        safe_log_probs = log_probs_all.masked_fill(~masks_pad, 0.0)
                        ents = -(probs_all * safe_log_probs).sum(dim=-1)
                        if bc_ref_model is not None and bc_kl_coef > 0.0:
                            with torch.no_grad(), _amp_bf16_context(device, config.use_amp_bf16):
                                ref_logits, _, _ = _forward_actor_chunk_masked_logits(
                                    bc_ref_model, chunk_data, prior_bonus=config.btrdr_residual_prior
                                )
                            ref_logits = ref_logits.float()
                            ref_log_probs = ref_logits - ref_logits.logsumexp(
                                dim=-1, keepdim=True
                            )
                            ref_probs = ref_log_probs.exp()
                            safe_ref_lp = ref_log_probs.masked_fill(~masks_pad, 0.0)
                            chunk_bc_kl_sum = (
                                (ref_probs * (safe_ref_lp - safe_log_probs))
                                .masked_fill(~masks_pad, 0.0)
                                .sum()
                            )
                        else:
                            chunk_bc_kl_sum = None
                        log_diff = new_lps - meta["old_lp"]
                        ratio = log_diff.exp()
                        ent_sum = ents.sum()
                        with torch.no_grad():
                            event_log_diff_acc.index_add_(0, meta["ev_idx"], log_diff.detach())
                            kl_terms.append(((ratio.detach() - 1.0) - log_diff.detach()).sum())
                            if epoch_index == 0 and mb_order_idx == 0:
                                r_det = ratio.detach()
                                ld_det = log_diff.detach()
                                stale_init_kl_sum += float(((r_det - 1.0) - ld_det).sum())
                                stale_init_ratio_sum += float(r_det.sum())
                                stale_init_ratio_abs_dev_sum += float((r_det - 1.0).abs().sum())
                                stale_init_count += int(r_det.numel())

                        if config.clip_mode == "per_flow":
                            adv = meta["adv"]
                            clipped = ratio.clamp(1.0 - eff_clip_eps, 1.0 + eff_clip_eps)
                            actor_obj = torch.minimum(ratio * adv, clipped * adv).sum()
                            with torch.no_grad():
                                c_flags = (ratio.detach() - 1.0).abs() > eff_clip_eps
                                clip_flags_list.append(c_flags)
                                if epoch_index == 0 and mb_order_idx == 0:
                                    stale_init_clip_count += int(c_flags.sum())
                                    stale_init_clip_denom += int(c_flags.numel())
                        else:
                            ev_log_diff = log_diff.new_zeros((meta["n_ev"],)).index_add(
                                0, meta["local_ev_idx"], log_diff
                            )
                            joint_ratio = ev_log_diff.exp()
                            adv = meta["ev_adv"]
                            clipped_j = joint_ratio.clamp(
                                1.0 - eff_clip_eps, 1.0 + eff_clip_eps
                            )
                            actor_obj = torch.minimum(joint_ratio * adv, clipped_j * adv).sum()
                            with torch.no_grad():
                                c_flags = (joint_ratio.detach() - 1.0).abs() > eff_clip_eps
                                clip_flags_list.append(c_flags)
                                if epoch_index == 0 and mb_order_idx == 0:
                                    stale_init_clip_count += int(c_flags.sum())
                                    stale_init_clip_denom += int(c_flags.numel())

                        mb_loss_term = -actor_obj - eff_ent_coef * ent_sum
                        if chunk_bc_kl_sum is not None:
                            mb_loss_term = mb_loss_term + float(bc_kl_coef) * chunk_bc_kl_sum
                            bc_kl_terms.append(chunk_bc_kl_sum.detach())
                        (mb_loss_term / mb_denom).backward()
                        detached_obj = actor_obj.detach()
                        detached_ent = ent_sum.detach()
                        mb_actor_obj.append(detached_obj)
                        mb_ent.append(detached_ent)
                        actor_obj_terms.append(detached_obj)
                        ent_terms.append(detached_ent)

                    mb_actor_loss = -float(torch.stack(mb_actor_obj).sum()) / mb_denom
                    mb_ent_loss = float(torch.stack(mb_ent).sum()) / mb_denom
                    if not math.isfinite(mb_actor_loss) or not math.isfinite(mb_ent_loss):
                        raise FloatingPointError("并行 MAPPO Actor 损失出现非有限值")
                    actor_norms.append(
                        float(
                            torch.nn.utils.clip_grad_norm_(
                                actor_params, config.max_grad_norm, error_if_nonfinite=True
                            )
                        )
                    )
                    actor_optimizer.step()
                if actor_cuda_events is not None or (ppo_profile is not None and device.type == "cuda"):
                    actor_end = torch.cuda.Event(enable_timing=True)
                    actor_end.record()
                    if actor_cuda_events is not None:
                        actor_cuda_events.append((actor_start, actor_end))
                    if ppo_profile is not None:
                        actor_prof_events.append((actor_start, actor_end))
                elif ppo_profile is not None:
                    actor_cpu_s += perf_counter() - t_a_epoch

            # 每个 epoch 在末尾汇总全局等价损失、平均梯度范数与裁剪诊断指标
            value_loss_val = (
                float(torch.stack(v_sq_terms).sum()) / num_events if v_sq_terms else 0.0
            )
            if update_actor:
                actor_obj_total = (
                    torch.stack(actor_obj_terms).sum()
                    if actor_obj_terms
                    else targets.new_zeros(())
                ) + forced_const_obj
                actor_loss_val = -float(actor_obj_total) / num_events
            else:
                actor_loss_val = 0.0
            entropy_val = (
                float(torch.stack(ent_terms).sum()) / num_events if ent_terms else 0.0
            )
            loss_val = (
                actor_loss_val
                + config.value_coefficient * value_loss_val
                - eff_ent_coef * entropy_val
            )
            if not math.isfinite(loss_val):
                raise FloatingPointError("并行 MAPPO 损失出现非有限值")

            actor_norm = mean(actor_norms) if actor_norms else 0.0
            critic_norm = mean(critic_norms) if critic_norms else 0.0

            approx_kl_sum = float(torch.stack(kl_terms).sum()) if kl_terms else 0.0
            joint_abs_log_ratio_sum = (
                float(event_log_diff_acc[non_empty_ev_t].abs().sum())
                if non_empty_events > 0
                else 0.0
            )
            clipped_by_k: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            clipped_flows = 0
            if clip_flags_list:
                flags_cpu = torch.cat(clip_flags_list, dim=0).cpu().tolist()
                for is_c, k_val in zip(flags_cpu, epoch_clip_k_labels):
                    inc = 1 if is_c else 0
                    clipped_flows += inc
                    slot = clipped_by_k[str(k_val)]
                    slot[0] += inc
                    slot[1] += 1
            if update_actor:
                for k_str, cnt in forced_clip_k_counts.items():
                    clipped_by_k[k_str][1] += cnt

            last_diag = {
                "loss": loss_val,
                "actor_loss": actor_loss_val,
                "value_loss": value_loss_val,
                "entropy": entropy_val,
                "gradient_norm": math.hypot(float(actor_norm), float(critic_norm)),
                "actor_gradient_norm": float(actor_norm),
                "critic_gradient_norm": float(critic_norm),
                "mean_reward": float(rewards_all.mean()),
                "bootstrap_value": float(mean([r.bootstrap_value for r in rollouts])),
                "explained_variance": explained_var,
                "clip_fraction": (clipped_flows / denom_clip) if denom_clip > 0 else 0.0,
                "clip_fraction_by_k": {
                    k: (cnt[0] / cnt[1])
                    for k, cnt in sorted(clipped_by_k.items(), key=lambda item: int(item[0]))
                },
                "approx_kl": (approx_kl_sum / total_flows) if total_flows > 0 else 0.0,
                "bc_kl": (
                    float(torch.stack(bc_kl_terms).sum()) / total_flows
                    if (bc_kl_terms and total_flows > 0)
                    else 0.0
                ),
                "joint_log_ratio_abs_mean": (
                    joint_abs_log_ratio_sum / non_empty_events if non_empty_events > 0 else 0.0
                ),
                "num_minibatches": int(config.num_minibatches),
                "actor_updated": bool(update_actor),
                "is_stale_policy": bool(is_stale_policy),
                "effective_clip_epsilon": float(eff_clip_eps),
                "stale_init_kl": (
                    stale_init_kl_sum / stale_init_count if stale_init_count > 0 else 0.0
                ),
                "stale_init_ratio_mean": (
                    stale_init_ratio_sum / stale_init_count if stale_init_count > 0 else 1.0
                ),
                "stale_init_ratio_abs_dev": (
                    stale_init_ratio_abs_dev_sum / stale_init_count if stale_init_count > 0 else 0.0
                ),
                "stale_init_clip_fraction": (
                    stale_init_clip_count / stale_init_clip_denom if stale_init_clip_denom > 0 else 0.0
                ),
                "active_flows": int(active_flows),
                "active_non_empty_events": int(active_non_empty_events),
                "mean_active_flows_per_active_event": (
                    float(active_flows) / float(active_non_empty_events)
                    if active_non_empty_events > 0
                    else 0.0
                ),
                "local_credit_baseline_r2": float(local_diag.get("local_baseline_r2", 0.0)),
                "local_credit_adv_std": float(local_diag.get("local_adv_std", 0.0)),
                "local_credit_mean_nbr_size": float(local_diag.get("mean_nbr_size", 0.0)),
                "local_credit_mean_eff_weight": float(local_diag.get("mean_eff_local_weight", 0.0)),
            }
            if epoch_callback:
                epoch_callback(epoch_index + 1)
        if ppo_profile is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                critic_s = sum(s.elapsed_time(e) for s, e in critic_prof_events) / 1000.0
                actor_s = sum(s.elapsed_time(e) for s, e in actor_prof_events) / 1000.0
            else:
                critic_s = critic_cpu_s
                actor_s = actor_cpu_s
            ppo_profile.update({
                "h2d_critic_s": h2d_critic_s,
                "h2d_actor_s": h2d_actor_s,
                "h2d_total_s": h2d_critic_s + h2d_actor_s,
                "port_cache_s": port_cache_s,
                "critic_s": critic_s,
                "actor_s": actor_s,
            })
    else:
        critic_chunks = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        last_diag = {}
        for epoch_index in range(config.epochs):
            values = _batched_critic_values(
                model,
                env_graphs,
                chunk_size=eff_chunk_size,
                max_demands_per_chunk=max_demands,
                prepared_chunks=None,
            )
            value_loss = (values - targets).square().mean()
            clipped_flows = 0
            clipped_by_k = defaultdict(lambda: [0, 0])
            approx_kl_sum = 0.0
            joint_abs_log_ratio_sum = 0.0

            if update_actor:
                if flat_samples:
                    new_lps_all, ent_all = _batched_actor_logprobs_and_entropy(
                        model,
                        flat_samples,
                        chunk_size=eff_chunk_size,
                        max_demands_per_chunk=max_demands,
                        prepared_chunks=None,
                    )
                    entropy_sum = ent_all.sum() if ent_all.numel() > 0 else values.new_zeros(())
                else:
                    new_lps_all = values.new_zeros((0,))
                    entropy_sum = values.new_zeros(())
                actor_sum = values.new_zeros(()) + forced_const_obj

                for ev_idx, ((s_start, s_end), adv) in enumerate(zip(active_event_ranges, actor_advantages)):
                    k_flows = event_total_k[ev_idx]
                    if s_end <= s_start:
                        continue
                    event_log_diff = values.new_zeros(())
                    for idx in range(s_start, s_end):
                        sample = flat_samples[idx]
                        new_lp = new_lps_all[idx]
                        log_diff = new_lp - sample.old_log_prob
                        ratio = log_diff.exp()
                        event_log_diff = event_log_diff + log_diff
                        if config.clip_mode == "per_flow":
                            clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon)
                            actor_sum = actor_sum + torch.minimum(ratio * adv, clipped * adv)
                            is_clipped = int(abs(float(ratio.detach()) - 1.0) > config.clip_epsilon)
                            clipped_flows += is_clipped
                            clipped_by_k[str(k_flows)][0] += is_clipped
                            clipped_by_k[str(k_flows)][1] += 1
                        approx_kl_sum += float(((ratio - 1.0) - log_diff).detach())
                    joint_abs_log_ratio_sum += abs(float(event_log_diff.detach()))
                    if config.clip_mode == "joint":
                        joint_ratio = event_log_diff.exp()
                        clipped_j = joint_ratio.clamp(
                            1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
                        )
                        actor_sum = actor_sum + torch.minimum(joint_ratio * adv, clipped_j * adv)
                        is_clipped = int(abs(float(joint_ratio.detach()) - 1.0) > config.clip_epsilon)
                        clipped_flows += is_clipped
                        clipped_by_k[str(k_flows)][0] += is_clipped
                        clipped_by_k[str(k_flows)][1] += 1
                for k_str, cnt in forced_clip_k_counts.items():
                    clipped_by_k[k_str][1] += cnt

                actor_loss = -actor_sum / len(rewards_all)
                entropy = entropy_sum / len(rewards_all)
                loss = (
                    actor_loss
                    + config.value_coefficient * value_loss
                    - eff_ent_coef * entropy
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("并行 MAPPO 损失出现非有限值")
                actor_optimizer.zero_grad(set_to_none=True)
                critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                actor_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        actor_params, config.max_grad_norm, error_if_nonfinite=True
                    )
                    if flat_samples
                    else 0.0
                )
                critic_norm = torch.nn.utils.clip_grad_norm_(
                    critic_params, config.max_grad_norm, error_if_nonfinite=True
                )
                if flat_samples:
                    actor_optimizer.step()
                critic_optimizer.step()
            else:
                actor_loss = values.new_zeros(())
                entropy = values.new_zeros(())
                loss = config.value_coefficient * value_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("并行 MAPPO Critic 损失出现非有限值")
                critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                actor_norm = 0.0
                critic_norm = torch.nn.utils.clip_grad_norm_(
                    critic_params, config.max_grad_norm, error_if_nonfinite=True
                )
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
                "mean_reward": float(rewards_all.mean()),
                "bootstrap_value": float(mean([r.bootstrap_value for r in rollouts])),
                "explained_variance": explained_var,
                "clip_fraction": (clipped_flows / denom_clip) if denom_clip > 0 else 0.0,
                "clip_fraction_by_k": {
                    k: (cnt[0] / cnt[1])
                    for k, cnt in sorted(clipped_by_k.items(), key=lambda item: int(item[0]))
                },
                "approx_kl": (approx_kl_sum / total_flows) if total_flows > 0 else 0.0,
                "joint_log_ratio_abs_mean": (
                    joint_abs_log_ratio_sum / non_empty_events if non_empty_events > 0 else 0.0
                ),
                "actor_updated": bool(update_actor),
                "active_flows": int(active_flows),
                "active_non_empty_events": int(active_non_empty_events),
                "mean_active_flows_per_active_event": (
                    float(active_flows) / float(active_non_empty_events)
                    if active_non_empty_events > 0
                    else 0.0
                ),
                "local_credit_baseline_r2": float(local_diag.get("local_baseline_r2", 0.0)),
                "local_credit_adv_std": float(local_diag.get("local_adv_std", 0.0)),
                "local_credit_mean_nbr_size": float(local_diag.get("mean_nbr_size", 0.0)),
                "local_credit_mean_eff_weight": float(local_diag.get("mean_eff_local_weight", 0.0)),
            }

            if epoch_callback:
                epoch_callback(epoch_index + 1)

    # 抽样测量打分头 tanh 前幅值与饱和率（复用首批轮首图，开销极小）
    abs_u_vals: list[torch.Tensor] = []
    sat_vals: list[torch.Tensor] = []
    if critic_chunks:
        with torch.no_grad():
            bg0 = critic_chunks[0][0]
            hf, hp, _ = model.actor_encoder.encode(bg0)
            if hp.shape[0] > 0:
                _, u0 = model.score_paths(hf[bg0.path_owner_flow], hp)
                abs_u_vals.append(u0.abs())
                sat_vals.append((1.0 - torch.tanh(u0).pow(2) < 0.01).to(torch.float32))
    if abs_u_vals:
        u_cat = torch.cat(abs_u_vals, dim=0)
        s_cat = torch.cat(sat_vals, dim=0)
        last_diag["actor_tanh_mean_abs_u"] = float(u_cat.mean())
        last_diag["actor_tanh_sat_ratio"] = float(s_cat.mean())
    else:
        last_diag["actor_tanh_mean_abs_u"] = 0.0
        last_diag["actor_tanh_sat_ratio"] = 0.0

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )

    if is_packed:
        total_cand = sum(r.total_candidates for r in rollouts)
        masked_cand = sum(r.masked_candidates for r in rollouts)
        only_keep_cnt = sum(r.only_keep_count for r in rollouts)
        only_kc_cnt = sum(r.only_keep_or_cancel_count for r in rollouts)
        seq_sum = sum(r.distinct_node_sequences for r in rollouts)
    else:
        total_cand = sum(s.total_candidates for s in all_raw_samples)
        masked_cand = sum(s.masked_candidates for s in all_raw_samples)
        only_keep_cnt = sum(1 for s in all_raw_samples if s.only_keep)
        only_kc_cnt = sum(1 for s in all_raw_samples if s.only_keep_or_cancel)
        seq_sum = sum(s.distinct_node_sequences for s in all_raw_samples)
    cand_ms = [ms for r in rollouts for ms in r.candidate_gen_ms]
    dec_ms = [ms for r in rollouts for ms in r.round_decode_ms]
    num_events = len(event_total_k)
    last_diag.update(
        mean_k_flows=(total_flows / num_events) if num_events > 0 else 0.0,
        mean_candidates_per_flow=(total_cand / total_flows) if total_flows else 0.0,
        mean_distinct_node_sequences=(seq_sum / total_flows) if total_flows else 0.0,
        only_keep_ratio=(only_keep_cnt / total_flows) if total_flows else 0.0,
        only_keep_or_cancel_ratio=(only_kc_cnt / total_flows) if total_flows else 0.0,
        masked_candidate_ratio=(masked_cand / total_cand) if total_cand > 0 else 0.0,
        mean_candidate_gen_ms=(sum(cand_ms) / len(cand_ms)) if cand_ms else 0.0,
        mean_round_decode_ms=(sum(dec_ms) / len(dec_ms)) if dec_ms else 0.0,
        peak_vram_mb=peak_vram_mb,
        num_workers=len(rollouts),
    )
    return last_diag


def train_parallel_mappo(
    raw_config: dict,
    config: TrainConfig,
    output_dir: Path | str,
    *,
    num_workers: int = 1,
    phase_stride_s: float = 0.0,
    normalize_per_env: bool = True,
    show_progress: bool = False,
    observer=None,
    checkpoint_updates: tuple[int, ...] = (),
) -> dict:
    """运行多进程并行采集 + GPU 合批更新的连续时间 MAPPO 训练并保存标准检查点。"""
    output_dir = Path(output_dir)
    stages = set(checkpoint_updates)
    if any(update < 0 or update >= config.updates for update in stages):
        raise ValueError("阶段检查点须早于最后一次更新，0 表示 BC 结束")
    if 0 in stages and config.bc_warmup_steps <= 0 and config.cf_dataset_path is None:
        raise ValueError("保存第 0 阶段检查点需要启用 BC 或 CF 预训练")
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
        actor_params, critic_params = split_actor_critic_params(model)
        critic_lr = (
            config.critic_learning_rate
            if config.critic_learning_rate is not None
            else config.learning_rate
        )
        def _make_adam(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
            """CUDA 设备优先启用单步融合内核 fused=True，降低 Adam 小张量循环发射开销。"""
            if device.type == "cuda":
                try:
                    return torch.optim.Adam(params, lr=lr, fused=True)
                except (RuntimeError, TypeError):
                    pass
            return torch.optim.Adam(params, lr=lr)

        actor_optimizer = _make_adam(
            _actor_groups(
                model,
                actor_params,
                config.actor_encoder_lr_scale,
                split_encoder=(config.actor_encoder_lr_scale_after is not None),
                peer_head_lr_scale=config.actor_peer_head_lr_scale,
            ),
            config.learning_rate,
        )
        for pg in actor_optimizer.param_groups:
            pg["lr"] = float(config.learning_rate) * pg.get("lr_scale", 1.0)
        critic_optimizer = _make_adam(critic_params, critic_lr)
        algo_name = f"continuous_time_sequential_{config.arch}_mappo"

        def save_checkpoint(path, summary):
            # 所有阶段复用标准格式，评估器可以像加载最终权重一样直接加载。
            temporary = path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    # 旧检查点无此字段；严格复现旧特征可使用提交 2714165。
                    "pat_feature_version": 2,
                    "graph_feature_version": 2,
                    "model_structure_version": 3,
                    "optimizer_state": {"actor": actor_optimizer.state_dict(), "critic": critic_optimizer.state_dict()},
                    "config": asdict(config),
                    "environment_config": env_config_dict,
                    "scenario_config": scenario_config_dict,
                    "allow_rejection": allow_rej,
                    "summary": summary,
                },
                temporary,
            )
            temporary.replace(path)

        is_resumed = bool(observer and getattr(observer, "spec", {}).get("parent_run"))
        has_pretrain_reuse = bool(
            (config.init_bc_checkpoint is not None or config.init_cf_checkpoint is not None)
            and not is_resumed
        )
        if observer:
            # 可选续训只载入模型和优化器；新任务仍按原有方式初始化各条环境轨迹。
            observer.initialize(model, actor_optimizer, critic_optimizer)
        if config.btrdr_residual_prior > 0.0 and not is_resumed and not has_pretrain_reuse:
            # 启用基线引导残差先验时缩小 Actor 末层输出权重，使初始策略平稳等价于 BTRDR-Rand
            with torch.no_grad():
                for layer in model.actor_output_layers():
                    layer.weight.mul_(0.05)
                    if layer.bias is not None:
                        layer.bias.mul_(0.05)
        if (
            not is_resumed
            and not has_pretrain_reuse
            and config.bc_warmup_steps <= 0
            and config.cf_dataset_path is None
            and config.init_keep_logit_bias != 0.0
        ):
            # 纯 RL 随机起点注入可学习 KEEP 末层初始偏置，缓解无 BC 起点下的初期切换风暴
            with torch.no_grad():
                model.actor_keep_head[-1].bias.add_(float(config.init_keep_logit_bias))
        initial = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        initial_actor = torch.cat([p.detach().flatten().clone() for p in actor_params])
        history: list[dict] = []
        critic_init_stats: dict | None = None

        t_train_start = perf_counter()
        # 仅对训练期环境池与 BC 预热施加可选 shaping 权重，原始 raw_config 保留纯净评估口径
        train_raw = apply_training_shaping_weights(
            raw_config,
            switch_weight=config.train_switch_weight,
            pat_start_weight=config.train_pat_start_weight,
            exempt_proactive_s=config.train_switch_exempt_proactive_s,
            pat_exempt_proactive=config.train_pat_exempt_proactive,
            retarget_charge_viable_target=config.train_retarget_charge_viable_target,
        )
        with ParallelRolloutPool(
            train_raw,
            config,
            num_workers=num_workers,
            phase_stride_s=phase_stride_s,
        ) as pool, artifacts[1].open("x", encoding="utf-8") as log_file, make_progress(
            total=config.updates,
            desc=f"parallel_train({config.arch},w={num_workers})",
            unit="upd",
            enabled=show_progress,
        ) as pbar:
            env_config_dict, scenario_config_dict = pool.primary_env_configs()
            if (
                config.train_switch_weight is not None
                or config.train_pat_start_weight is not None
                or config.train_switch_exempt_proactive_s is not None
                or config.train_pat_exempt_proactive
            ):
                _restore_unshaped_weights(raw_config, env_config_dict)
            allow_rej = bool(env_config_dict.get("allow_rejection", False))
            def _load_reused_pretrain_ckpt(ckpt_path_str: str, stage_label: str) -> None:
                """校验并复用已有 BC/CF 阶段检查点，避免同架构超参扫描重复付出预训练开销。"""
                ckpt_file = Path(ckpt_path_str)
                if not ckpt_file.exists():
                    raise FileNotFoundError(f"预训练复用检查点不存在（{stage_label}）：{ckpt_file}")
                loaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
                loaded_cfg = loaded.get("config") or {}
                for field_name in (
                    "arch",
                    "hidden_dim",
                    "ablate_share",
                    "ablate_port",
                    "enable_alt_pool",
                    "enable_bottleneck_pool",
                    "enable_unified_head",
                    "enable_critic_comp_readout",
                ):
                    if field_name in loaded_cfg and loaded_cfg[field_name] != getattr(config, field_name):
                        raise ValueError(
                            f"复用 {stage_label} 检查点 {ckpt_file} 与当前配置不匹配："
                            f"{field_name} 期望 {getattr(config, field_name)}，实际为 {loaded_cfg[field_name]}"
                        )
                if config.enable_peer_opp_head:
                    incompat = model.load_state_dict(loaded["model_state"], strict=False)
                    non_peer_missing = [
                        k for k in incompat.missing_keys if not k.startswith("actor_peer_head.")
                    ]
                    if non_peer_missing or incompat.unexpected_keys:
                        raise ValueError(
                            f"复用 {stage_label} 检查点 {ckpt_file} 状态字典不匹配："
                            f"missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys}"
                        )
                    if model.actor_peer_head is not None and incompat.missing_keys:
                        model.actor_peer_head.reset_output_zero()
                else:
                    model.load_state_dict(loaded["model_state"])
                print(f"[{stage_label}_reuse] loaded checkpoint={ckpt_file}", flush=True)

            bc_warmup_stats: dict | None = None
            bc_ref_model = None
            cf_reused = bool(config.init_cf_checkpoint is not None and not is_resumed)
            bc_reused = bool(config.init_bc_checkpoint is not None and not is_resumed and not cf_reused)
            if cf_reused:
                assert config.init_cf_checkpoint is not None
                _load_reused_pretrain_ckpt(config.init_cf_checkpoint, "cf_pretrain")
                if config.bc_kl_coef > 0.0 or config.cf_kl_coef > 0.0:
                    bc_ref_model = deepcopy(model).to(device).eval()
                    for p in bc_ref_model.parameters():
                        p.requires_grad_(False)
            elif bc_reused or config.bc_warmup_steps > 0:
                if bc_reused:
                    assert config.init_bc_checkpoint is not None
                    _load_reused_pretrain_ckpt(config.init_bc_checkpoint, "bc_warmup")
                else:
                    shared_spec = (
                        pool._shared_table.spec if pool._shared_table is not None else None
                    )
                    bc_warmup_stats = _bc_warmup_actor_from_btrdr(
                        model,
                        actor_params,
                        train_raw,
                        config,
                        device,
                        shared_table_spec=shared_spec,
                    )
                    print(
                        "[bc_warmup] "
                        f"samples={bc_warmup_stats['n_samples']} "
                        f"(keep={bc_warmup_stats['n_keep']}/{bc_warmup_stats['n_keep_raw']}, "
                        f"route={bc_warmup_stats['n_route']}"
                        f"[init={bc_warmup_stats['n_route_init']}, "
                        f"recover={bc_warmup_stats['n_route_recover']}, "
                        f"proactive={bc_warmup_stats['n_route_proactive']}], "
                        f"w={bc_warmup_stats['route_weight']:.2f}) "
                        f"loss={bc_warmup_stats['init_bc_loss']:.3f}->{bc_warmup_stats['final_bc_loss']:.3f} "
                        f"acc=(keep={bc_warmup_stats['keep_acc']:.3f}, route={bc_warmup_stats['route_acc']:.3f} "
                        f"[init={bc_warmup_stats['route_init_acc']:.3f}, "
                        f"recover={bc_warmup_stats['route_recover_acc']:.3f}, "
                        f"proactive={bc_warmup_stats['route_proactive_acc']:.3f}]) "
                        f"time={bc_warmup_stats['bc_seconds']:.2f}s",
                        flush=True,
                    )
                if config.bc_kl_coef > 0.0:
                    # 冻结 BC 锚定参考网络，防止 Actor 解冻初期因高方差策略梯度冲毁前瞻预切先验
                    bc_ref_model = deepcopy(model).to(device).eval()
                    for p in bc_ref_model.parameters():
                        p.requires_grad_(False)
                if 0 in stages and not bc_reused:
                    save_checkpoint(output_dir / "after_bc.pt", {"algorithm": algo_name, "update": 0})
            cf_pretrain_stats: dict | None = None
            if not cf_reused and config.cf_dataset_path is not None:
                cf_pretrain_stats = _pretrain_actor_from_counterfactual(
                    model, actor_params, config, device
                )
                print(
                    "[cf_pretrain] "
                    f"train={cf_pretrain_stats['n_train']} (pos={cf_pretrain_stats['n_train_pos']}) "
                    f"val={cf_pretrain_stats['n_val']} (pos={cf_pretrain_stats['n_val_pos']}) "
                    f"val_loss={cf_pretrain_stats['init_val_loss']:.3f}->{cf_pretrain_stats['final_val_loss']:.3f} "
                    f"best_ep={cf_pretrain_stats['best_epoch']} "
                    f"pos_rec={cf_pretrain_stats['val_pos_recall']:.3f} "
                    f"neg_stay={cf_pretrain_stats['val_neg_stay_rate']:.3f} "
                    f"exp_gain60={cf_pretrain_stats['val_expected_gain_60']:+.3f} "
                    f"time={cf_pretrain_stats['cf_seconds']:.2f}s",
                    flush=True,
                )
                if config.cf_kl_coef > 0.0 and bc_ref_model is None:
                    # 冻结反事实预训练参考网络，避免 PPO 初期高方差策略梯度破坏排序边界
                    bc_ref_model = deepcopy(model).to(device).eval()
                    for p in bc_ref_model.parameters():
                        p.requires_grad_(False)
                if 0 in stages:
                    save_checkpoint(output_dir / "after_cf.pt", {"algorithm": algo_name, "update": 0})
            # 在 BC 和反事实预训练结束后才冻结，避免影响预训练或独立 Critic 的更新；
            # 若后续配置了解冻/切换编码器倍率，则保持可导由参数组 lr_scale 精确控制。
            encoder_initially_frozen = (
                config.actor_encoder_lr_scale == 0
                and (
                    config.actor_encoder_lr_scale_after is None
                    or config.actor_encoder_lr_scale_after == 0
                )
            )
            if encoder_initially_frozen:
                model.actor_encoder.requires_grad_(False)
            for group in actor_optimizer.param_groups:
                group["lr"] = config.learning_rate * group.get("lr_scale", 1.0)
            worker_step_ema: list[float] | None = None
            prefetched_for_update: int | None = None
            prefetch_dispatch_s = 0.0
            prefetch_started_at = 0.0
            actor_updates_done = 0

            def _is_actor_update(upd_idx: int, used_events: int) -> bool:
                """判定当前更新是否解冻 Actor；支持同时按轮次与按物理交互事件数对齐 Critic 预热期。"""
                if upd_idx < config.critic_warmup_updates:
                    return False
                if config.critic_warmup_events is not None and used_events < config.critic_warmup_events:
                    return False
                return True

            def _plan_steps_for_update(used_events: int, ema: list[float] | None) -> int | list[int] | None:
                limit = (
                    config.rollout_steps
                    if config.rollout_physical_seconds is None
                    else config.rollout_event_cap
                )
                if config.train_event_budget is not None:
                    remaining = config.train_event_budget - used_events
                    if remaining < num_workers:
                        return None
                    limit = min(limit, remaining // num_workers)
                if (
                    config.dynamic_worker_steps
                    and num_workers > 1
                    and config.rollout_physical_seconds is None
                    and ema is not None
                ):
                    return allocate_dynamic_worker_steps(
                        int(limit) * num_workers,
                        ema,
                        min_ratio=config.dynamic_worker_min_ratio,
                        max_ratio=config.dynamic_worker_max_ratio,
                    )
                return int(limit)

            for update_index in range(config.updates):
                # 工作台通过可选观察器记录采样阶段。命令行调用默认跳过全部回调。
                if observer:
                    observer.phase("rollout_started", update_index + 1)
                used_before = history[-1]["steps"] if history else 0
                update_actor = _is_actor_update(update_index, used_before)
                if prefetched_for_update == update_index:
                    t_wait0 = perf_counter()
                    rollouts, worker_stats = pool.finish_collect(sync_model=model)
                    t_collect = prefetch_dispatch_s + (perf_counter() - t_wait0)
                    async_span_s = perf_counter() - prefetch_started_at
                    batch_is_stale = True
                    prefetched_for_update = None
                else:
                    planned_steps = _plan_steps_for_update(used_before, worker_step_ema)
                    if planned_steps is None:
                        if not history:
                            raise ValueError("训练总事件预算必须至少等于 worker 数")
                        break
                    t0 = perf_counter()
                    # Critic 独立预热期不打包与传输 Actor 分块，显著节省 worker 侧 pack 与主进程 Pipe 反序列化
                    rollouts, worker_stats = pool.collect(
                        model, planned_steps, include_actor_chunks=update_actor
                    )
                    t_collect = perf_counter() - t0
                    async_span_s = t_collect
                    batch_is_stale = False

                batch_total_events = sum(int(ws.get("batch_events", 0)) for ws in worker_stats)
                if config.dynamic_worker_steps and num_workers > 1:
                    worker_step_ema = update_worker_step_ema(
                        worker_step_ema, worker_stats, alpha=config.dynamic_worker_ema_alpha
                    )

                if update_index == 0 and config.critic_steady_state_init and not is_resumed:
                    critic_init_stats = calibrate_critic_steady_state_bias(
                        model, rollouts, config.discount_rate
                    )
                    if critic_init_stats is not None:
                        print(
                            "[critic_init] "
                            f"reward_rate={critic_init_stats['reward_rate']:.3f}/s "
                            f"cur_v0={critic_init_stats['cur_v0']:.2f} "
                            f"target_v0={critic_init_stats['target_v0']:.2f} "
                            f"shift={critic_init_stats['shift']:.2f}",
                            flush=True,
                        )
                if observer:
                    observer.phase("rollout_completed", update_index + 1)
                    observer.phase("ppo_started", update_index + 1)

                # Track 2 (5.3)：在完成 Critic 初值校准且进入 GPU PPO 更新前，立即把当前旧权重派发给 worker 预取第 k+1 批
                if (
                    config.async_rollout_overlap
                    and num_workers > 1
                    and (update_index + 1) < config.updates
                ):
                    next_steps = _plan_steps_for_update(
                        used_before + batch_total_events, worker_step_ema
                    )
                    if next_steps is not None:
                        next_update_actor = _is_actor_update(
                            update_index + 1, used_before + batch_total_events
                        )
                        t_disp0 = perf_counter()
                        pool.start_collect(
                            model, next_steps, include_actor_chunks=next_update_actor
                        )
                        prefetch_started_at = t_disp0
                        prefetch_dispatch_s = perf_counter() - t_disp0
                        prefetched_for_update = update_index + 1

                total_actor_updates = max(1, int(config.updates) - int(config.critic_warmup_updates))
                cur_ent_coef = float(config.entropy_coefficient)
                cur_actor_lr = float(config.learning_rate)
                cur_encoder_lr = float(config.learning_rate) * float(config.actor_encoder_lr_scale)
                cur_bc_kl_coef = 0.0
                if update_actor:
                    actor_updates_done += 1
                    actor_step = actor_updates_done
                    enc_scale_now = float(config.actor_encoder_lr_scale)
                    if (
                        config.actor_encoder_lr_scale_after is not None
                        and config.actor_encoder_lr_switch_actor_step is not None
                        and actor_step >= int(config.actor_encoder_lr_switch_actor_step)
                    ):
                        enc_scale_now = float(config.actor_encoder_lr_scale_after)
                        for pg in actor_optimizer.param_groups:
                            if pg.get("is_encoder", False):
                                pg["lr_scale"] = enc_scale_now

                    if config.actor_warmup_updates > 0 and actor_step <= config.actor_warmup_updates:
                        lr_mult = actor_step / float(config.actor_warmup_updates)
                    elif config.lr_schedule == "cosine":
                        decay_span = max(1, total_actor_updates - int(config.actor_warmup_updates))
                        progress = min(
                            1.0,
                            max(
                                0.0,
                                float(actor_step - int(config.actor_warmup_updates)) / float(decay_span),
                            ),
                        )
                        min_r = float(config.actor_lr_min_ratio)
                        lr_mult = min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * progress))
                    else:
                        lr_mult = 1.0
                    cur_actor_lr = float(config.learning_rate) * lr_mult
                    cur_encoder_lr = cur_actor_lr * enc_scale_now
                    for pg in actor_optimizer.param_groups:
                        pg["lr"] = float(config.learning_rate) * lr_mult * pg.get("lr_scale", 1.0)

                    if config.entropy_coefficient_final is not None:
                        ent_frac = min(
                            1.0, float(actor_step - 1) / float(max(1, total_actor_updates - 1))
                        )
                        cur_ent_coef = float(config.entropy_coefficient) + (
                            float(config.entropy_coefficient_final)
                            - float(config.entropy_coefficient)
                        ) * ent_frac

                    if bc_ref_model is not None:
                        if config.bc_kl_coef > 0.0:
                            decay_steps = max(10, int(config.actor_warmup_updates) * 2)
                            cur_bc_kl_coef = max(
                                cur_bc_kl_coef,
                                float(config.bc_kl_coef)
                                * max(0.0, 1.0 - float(actor_step - 1) / float(decay_steps)),
                            )
                        if config.cf_kl_coef > 0.0:
                            # CF 参考锚点覆盖全部 Actor 更新阶段，逐步柔和衰减至 0.25 倍底噪
                            cf_span = max(10, int(config.updates) - int(config.critic_warmup_updates))
                            cf_scale = max(0.25, 1.0 - 0.75 * float(actor_step - 1) / float(cf_span))
                            cur_bc_kl_coef = max(cur_bc_kl_coef, float(config.cf_kl_coef) * cf_scale)
                t1 = perf_counter()
                metrics = update_mappo_from_rollouts(
                    model,
                    actor_optimizer,
                    critic_optimizer,
                    actor_params,
                    critic_params,
                    rollouts,
                    config,
                    normalize_per_env=normalize_per_env,
                    epoch_callback=(lambda epoch: observer.phase("epoch_completed", update_index + 1,
                                    {"epoch":epoch})) if observer else None,
                    update_actor=update_actor,
                    bc_ref_model=bc_ref_model,
                    bc_kl_coef=cur_bc_kl_coef,
                    is_stale_policy=batch_is_stale,
                    entropy_coefficient=cur_ent_coef,
                )
                t_update = perf_counter() - t1
                batch_total_physical_s = sum(float(ws.get("batch_physical_s", 0.0)) for ws in worker_stats)
                mean_event_dt_s = batch_total_physical_s / max(batch_total_events, 1)
                denom_s = max(batch_total_physical_s, 1e-9)
                raw_cost_per_physical_s = (
                    sum(float(ws.get("raw_cost_sum", 0.0)) for ws in worker_stats) / denom_s
                )
                waiting_per_physical_s = (
                    sum(float(ws.get("waiting_cost_sum", 0.0)) for ws in worker_stats) / denom_s
                )
                interruption_per_physical_s = (
                    sum(float(ws.get("interruption_cost_sum", 0.0)) for ws in worker_stats) / denom_s
                )
                non_exempt_switch_penalty_per_physical_s = (
                    sum(float(ws.get("non_exempt_switch_penalty_sum", 0.0)) for ws in worker_stats) / denom_s
                )
                worker_phys_list = [float(ws.get("batch_physical_s", 0.0)) for ws in worker_stats]
                if config.gae_decay_rate is not None:
                    gae_mode = "physical"
                    gae_effective_tau_s = 1.0 / (float(config.discount_rate) + float(config.gae_decay_rate))
                else:
                    gae_mode = "event"
                    if float(config.gae_lambda) < 1.0:
                        gae_effective_tau_s = 1.0 / (
                            float(config.discount_rate)
                            - math.log(max(float(config.gae_lambda), 1e-12)) / max(mean_event_dt_s, 1e-9)
                        )
                    else:
                        gae_effective_tau_s = 1.0 / float(config.discount_rate)
                peer_head = getattr(model, "actor_peer_head", None)
                peer_head_l2_norm = (
                    float(torch.cat([p.detach().flatten() for p in peer_head.parameters()]).norm().cpu())
                    if peer_head is not None
                    else 0.0
                )
                peer_head_out_l2_norm = (
                    float(
                        torch.cat(
                            [
                                peer_head.linear.weight.detach().flatten(),
                                peer_head.mlp[2].weight.detach().flatten(),
                            ]
                        )
                        .norm()
                        .cpu()
                    )
                    if peer_head is not None
                    else 0.0
                )
                hier_bias_param = getattr(model, "actor_hier_route_bias", None)
                metrics.update(
                    update=update_index + 1,
                    reset_env_every_updates=config.reset_env_every_updates,
                    init_keep_logit_bias=float(config.init_keep_logit_bias),
                    enable_hierarchical_head=bool(config.enable_hierarchical_head),
                    hier_route_bias=(
                        [float(x) for x in hier_bias_param.detach().cpu().tolist()]
                        if hier_bias_param is not None
                        else None
                    ),
                    cur_entropy_coef=cur_ent_coef,
                    cur_pat_start_weight=scheduled_pat_start_weight(config, update_index),
                    cur_actor_lr=cur_actor_lr,
                    cur_actor_encoder_lr=cur_encoder_lr,
                    cur_bc_kl_coef=cur_bc_kl_coef,
                    peer_head_l2_norm=peer_head_l2_norm,
                    peer_head_out_l2_norm=peer_head_out_l2_norm,
                    environment_time=worker_stats[0]["env_time"],
                    # 物理时长模式下各 worker 事件数可变，以真实交互数记账。
                    steps=(history[-1]["steps"] if history else 0) + batch_total_events,
                    rollout_collect_s=t_collect,
                    ppo_update_s=t_update,
                    total_invalid=sum(ws["invalid"] for ws in worker_stats),
                    batch_total_events=batch_total_events,
                    batch_total_physical_s=batch_total_physical_s,
                    rollout_target_s=config.rollout_physical_seconds,
                    rollout_cap_hit_ratio=(
                        sum(float(ws["batch_physical_s"]) + 1e-9 < ws.get("worker_target_s", config.rollout_physical_seconds)
                            for ws in worker_stats) / num_workers
                        if config.rollout_physical_seconds is not None else 0.0
                    ),
                    mean_event_dt_s=mean_event_dt_s,
                    # 同时报出物理时间奖励率，避免事件密度变化掩盖真实趋势。
                    reward_per_physical_s=metrics["mean_reward"] * batch_total_events / denom_s,
                    critic_readout_fp32=config.critic_readout_fp32,
                    advantage_mode=config.advantage_mode,
                    actor_encoder_lr_scale=config.actor_encoder_lr_scale,
                    gae_mode=gae_mode,
                    gae_effective_tau_s=gae_effective_tau_s,
                    actor_equal_active_event_weight=bool(config.actor_equal_active_event_weight),
                    worker_physical_s_min=min(worker_phys_list) if worker_phys_list else 0.0,
                    worker_physical_s_max=max(worker_phys_list) if worker_phys_list else 0.0,
                    worker_physical_s_mean=(
                        sum(worker_phys_list) / len(worker_phys_list) if worker_phys_list else 0.0
                    ),
                    raw_cost_per_physical_s=raw_cost_per_physical_s,
                    waiting_per_physical_s=waiting_per_physical_s,
                    interruption_per_physical_s=interruption_per_physical_s,
                    non_exempt_switch_penalty_per_physical_s=non_exempt_switch_penalty_per_physical_s,
                    async_collect_span_s=async_span_s,
                    async_overlap_saved_s=max(0.0, async_span_s - t_collect),
                    worker_steps_min=min(int(ws.get("batch_events", 0)) for ws in worker_stats),
                    worker_steps_max=max(int(ws.get("batch_events", 0)) for ws in worker_stats),
                )
                if config.physical_window_schedule != "fixed":
                    # 正式日志保留每个环境的目标、实采秒数和忙时，便于核查采样分布及长尾。
                    metrics["worker_target_physical_s"] = [
                        ws.get("worker_target_s", config.rollout_physical_seconds) for ws in worker_stats
                    ]
                    metrics["worker_actual_physical_s"] = worker_phys_list
                    metrics["worker_busy_s"] = [ws["worker_busy_s"] for ws in worker_stats]
                history.append(metrics)
                if observer:
                    # 附加统计仅用于工作台日志，吞吐分母含采样与本轮 PPO 优化。
                    metrics.update(environment_steps_per_second=batch_total_events/(t_collect+t_update),
                                   worker_collect_s=[ws["collect_s"] for ws in worker_stats],
                                   parameter_l2_change=float((torch.cat([p.detach().flatten() for p in model.parameters()])-initial).norm().cpu()),
                                   actor_parameter_l2_change=float((torch.cat([p.detach().flatten() for p in actor_params])-initial_actor).norm().cpu()))
                log_file.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log_file.flush()
                if update_index + 1 in stages:
                    completed = update_index + 1
                    save_checkpoint(output_dir / f"update-{completed:04d}.pt",
                                    {"algorithm": algo_name, "update": completed})
                pbar.set_postfix(
                    ev=f"{metrics['explained_variance']:.2f}",
                    r=f"{metrics['mean_reward']:.1f}",
                    col=f"{t_collect:.2f}s",
                    upd=f"{t_update:.2f}s",
                    refresh=False,
                )
                pbar.update(1)
                # 仅在优化器完成当前轮、日志已落盘时响应暂停或停止请求。
                if observer:
                    observer.boundary(metrics, model, actor_optimizer, critic_optimizer,
                                      env_config_dict, scenario_config_dict)
            env_sum = pool.primary_env_summary()

        final = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        final_actor = torch.cat([p.detach().flatten().clone() for p in actor_params])
        summary = {
            "algorithm": algo_name,
            "config": asdict(config),
            "num_workers": int(num_workers),
            "phase_stride_s": float(phase_stride_s),
            "resolved_device": str(device),
            "total_wall_seconds": perf_counter() - t_train_start,
            "total_steps": history[-1]["steps"],
            "parameter_l2_change": float((final - initial).norm().cpu()),
            "actor_parameter_l2_change": float((final_actor - initial_actor).norm().cpu()),
            "last_update": history[-1],
        }
        if bc_warmup_stats is not None:
            summary["bc_warmup"] = bc_warmup_stats
        if cf_pretrain_stats is not None:
            summary["cf_pretrain"] = cf_pretrain_stats
        if critic_init_stats is not None:
            summary["critic_init"] = critic_init_stats
        if env_sum is not None:
            summary["environment"] = env_sum
        summary["environment_config"] = env_config_dict
        summary["scenario_config"] = scenario_config_dict
        (output_dir / "config.json").write_text(
            json.dumps(
                {
                    "scenario": scenario_config_dict,
                    "environment": env_config_dict,
                    "training": asdict(config),
                    "num_workers": int(num_workers),
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        save_checkpoint(artifacts[0], summary)
        artifacts[2].write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return summary
    finally:
        torch.set_num_threads(previous_threads)


def load_any_policy(
    checkpoint: Path | str,
    *,
    deterministic: bool = True,
    order_seed: int | None = None,
    device: str = "cpu",
):
    """按 checkpoint.pt 内的算法标签统一加载全部 Phase 3 主线与对照策略。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    algo = str(saved.get("summary", {}).get("algorithm", "") or saved.get("algorithm", ""))
    if algo == "grouting_dqn":
        from .grouting import load_grouting_policy

        return load_grouting_policy(
            checkpoint, deterministic=deterministic, order_seed=order_seed, device=device
        )
    if algo == "dga_ies":
        from .dga_ies import load_dga_ies_policy

        return load_dga_ies_policy(
            checkpoint, deterministic=deterministic, order_seed=order_seed, device=device
        )
    if algo == "parallel_arb_mappo":
        from .proto_order import load_parallel_arb_policy

        return load_parallel_arb_policy(
            checkpoint, deterministic=deterministic, order_seed=order_seed, device=device
        )
    if algo == "cent_joint_mappo":
        from .proto_order import load_cent_joint_policy

        return load_cent_joint_policy(
            checkpoint, deterministic=deterministic, order_seed=order_seed, device=device
        )
    return load_policy(
        checkpoint,
        deterministic=deterministic,
        order_seed=order_seed,
        device=device,
    )


def _record_arrivals_for_fingerprint(snapshot, observed: dict) -> None:
    """只记录当前快照中已揭示的到达流元组，构造配对到达序列 SHA256 指纹。"""
    for task in snapshot.flows.values():
        if task.id not in observed:
            observed[task.id] = (
                int(task.id),
                int(task.source),
                int(task.destination),
                float(task.arrival_time),
                float(task.total_data),
                float(task.rate),
            )


def _sanitized_fallback_actions(
    env: RoutingEnv, actions: dict[int, Action], order: tuple[int, ...] | None
) -> dict[int, Action]:
    """当重规划次数达上限且仍有动作失效时，将冲突流稳妥回退为 KEEP 以确保零物理违例。"""
    if order is None:
        return actions
    snap = env.observe()
    safe = dict(actions)
    for fid in order:
        act = safe.get(fid, Action.keep())
        if act.kind == ActionKind.KEEP:
            continue
        nxt = env.preview_action(snap, fid, act)
        if nxt is None:
            safe[fid] = Action.keep()
        else:
            snap = nxt
    return safe


def _eval_single_seed_worker(args: tuple) -> dict:
    """单个 (method, seed) 配对有限窗评测任务，支持计算延迟推迟执行与顺位分箱等待遥测。"""
    (
        method_name,
        policy_spec,
        raw_config,
        seed,
        steps,
        until_s,
        max_steps,
        order_seed,
        compute_delay_mode,
        compute_delay_scale,
        per_flow_delay_ms,
        base_delay_ms,
        max_replans,
    ) = args[:13]
    shared_table_spec = args[13] if len(args) > 13 else None
    _configure_worker_threads()
    random.seed(seed)
    torch.manual_seed(seed)

    env = build_env_from_raw(seed, raw_config, shared_table_spec=shared_table_spec)
    replay = None
    try:
        # 仅显式指定回放目录时写盘。各进程独占自己的顺序种子和业务种子目录，
        # 用排他创建防止误覆盖历史结果。保存展开后的站点与业务对，离线查看无需 CSV。
        if policy_spec.get("replay_dir"):
            folder = Path(policy_spec["replay_dir"]) / f"order_{order_seed}" / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=False)
            metadata = dict(scenario=env.scenario_config, policy=method_name, seed=seed,
                            order_seed=order_seed, environment=asdict(env.config))
            (folder / "config.json").write_text(
                json.dumps(metadata, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            replay = (folder / "steps.jsonl").open("x", encoding="utf-8")
        return _eval_single_seed_with_env(
            env=env, replay=replay,
            method_name=method_name,
            policy_spec=policy_spec,
            seed=seed,
            steps=steps,
            until_s=until_s,
            max_steps=max_steps,
            order_seed=order_seed,
            compute_delay_mode=compute_delay_mode,
            compute_delay_scale=compute_delay_scale,
            per_flow_delay_ms=per_flow_delay_ms,
            base_delay_ms=base_delay_ms,
            max_replans=max_replans,
        )
    finally:
        if replay is not None:
            replay.close()
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def _eval_single_seed_with_env(
    *,
    env: RoutingEnv,
    replay=None,
    method_name: str,
    policy_spec: dict,
    seed: int,
    steps: int,
    until_s: float | None,
    max_steps: int | None,
    order_seed: int | None,
    compute_delay_mode: str,
    compute_delay_scale: float,
    per_flow_delay_ms: float,
    base_delay_ms: float,
    max_replans: int,
) -> dict:
    """在已构建环境上执行有限窗评测循环并统计顺位等待分箱与到达指纹。"""
    kind = policy_spec["kind"]
    if kind == "btrdr_rand":
        from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy

        policy = BTRDRRandPolicy(
            order_seed=order_seed if order_seed is not None else int(policy_spec.get("order_seed", 17)),
            proactive_trigger_s=float(policy_spec.get("proactive_trigger_s", 5.0)),
            use_lookahead=bool(policy_spec.get("use_lookahead", True)),
            max_paths=env.config.max_paths,
            bw_greedy=bool(policy_spec.get("bw_greedy", False)),
            # 只有第一组补充实验显式传入秒数。未指定时沿用原有五秒临期规则。
            upgrade_min_saving_s=policy_spec.get("upgrade_min_saving_s"),
            # 可选同伴等待代价权重。默认 None 完全保持原行为。
            peer_wait_weight=policy_spec.get("peer_wait_weight"),
        )
    elif kind == "checkpoint":
        policy = load_any_policy(
            policy_spec["path"],
            deterministic=bool(policy_spec.get("deterministic", True)),
            order_seed=order_seed,
            device="cpu",
        )
        # 允许统一对比口径在评估期显式覆写稳态保持掩码（不修改原始检查点文件）
        if "safe_keep_min_life_s" in policy_spec and hasattr(policy, "safe_keep_min_life_s"):
            policy.safe_keep_min_life_s = policy_spec["safe_keep_min_life_s"]
    else:
        raise ValueError(f"未知评测策略类型：{kind}")

    if replay is not None:
        # 将物理区间与决策证据分别接入只读回调，未请求导出时不触发额外计算。
        from leo_routing.learning.resource_replay import ResourceReplay
        recorder = ResourceReplay(replay)
        env.integration_observer = recorder.capture
        if kind == "checkpoint":
            policy.decision_observer = recorder.learned
        else:
            policy.candidate_observer = recorder.baseline

    observed: dict[int, tuple] = {}
    # 仅按需记录无延迟轨迹的动作指纹，将序列化留在决策计时区间之外。
    action_digest = hashlib.sha256() if policy_spec.get("action_digest") else None
    snapshot = env.observe()
    _record_arrivals_for_fingerprint(snapshot, observed)
    total_cost = 0.0
    comp_totals = defaultdict(float)
    round_ms_list: list[float] = []
    k_flows_sum = 0
    cand_total = 0
    cand_masked = 0
    only_keep_cnt = 0
    only_kc_cnt = 0
    seq_sum = 0
    decision_rounds = 0

    compute_delay_total_s = 0.0
    compute_delay_replans = 0
    first_rank_by_flow: dict[int, float] = {}
    rank_wait_bins = {"early": 0.0, "mid": 0.0, "late": 0.0}

    def _accumulate_stats() -> None:
        nonlocal decision_rounds, k_flows_sum, cand_total, cand_masked, only_keep_cnt, only_kc_cnt, seq_sum
        stats = getattr(policy, "last_round_stats", None)
        if stats:
            decision_rounds += 1
            k_flows_sum += stats.get("k_flows", 0)
            cand_total += stats.get("total_candidates", 0)
            cand_masked += stats.get("masked_candidates", 0)
            only_keep_cnt += stats.get("only_keep", 0)
            only_kc_cnt += stats.get("only_keep_or_cancel", 0)
            seq_sum += stats.get("distinct_node_sequences", 0)

    def _record_first_ranks(order_used: tuple[int, ...] | None, fids_fallback) -> None:
        if order_used is None:
            for fid in fids_fallback:
                first_rank_by_flow.setdefault(fid, 0.5)
            return
        k_n = len(order_used)
        for pos, fid in enumerate(order_used):
            if fid not in first_rank_by_flow:
                first_rank_by_flow[fid] = (pos / (k_n - 1)) if k_n > 1 else 0.0

    def _run_one_round(cur_snap, cur_until: float | None):
        nonlocal total_cost, compute_delay_total_s, compute_delay_replans
        t_r = perf_counter()
        order, actions = policy.decide(env, cur_snap)
        decide_s = perf_counter() - t_r
        round_ms_list.append(decide_s * 1000.0)
        _accumulate_stats()
        _record_first_ranks(order, cur_snap.flows.keys())

        if compute_delay_mode != "none":
            replans_used = 0
            while True:
                k_cur = len(cur_snap.flows)
                if k_cur == 0:
                    delay_s = 0.0
                elif compute_delay_mode == "measured":
                    delay_s = decide_s * compute_delay_scale
                else:
                    delay_s = (
                        (base_delay_ms + k_cur * per_flow_delay_ms)
                        * 1e-3
                        * compute_delay_scale
                    )
                if delay_s > 0.0:
                    t_before_d = env.time
                    d_cost, d_comp, _ = env.advance_for_compute_delay(delay_s, until=cur_until)
                    compute_delay_total_s += env.time - t_before_d
                    total_cost += d_cost
                    for ck, cv in d_comp.items():
                        comp_totals[ck] += cv
                    _record_arrivals_for_fingerprint(env.observe(), observed)
                if cur_until is not None and env.time >= cur_until - 1e-9:
                    return None
                ok, actions, order = env.validate_deferred_actions(actions, order)
                if ok:
                    break
                if replans_used >= max_replans:
                    actions = _sanitized_fallback_actions(env, actions, order)
                    break
                replans_used += 1
                compute_delay_replans += 1
                cur_snap = env.observe()
                _record_arrivals_for_fingerprint(cur_snap, observed)
                t_re = perf_counter()
                order, actions = policy.decide(env, cur_snap)
                decide_s = perf_counter() - t_re
                round_ms_list.append(decide_s * 1000.0)
                _accumulate_stats()
                _record_first_ranks(order, cur_snap.flows.keys())

        if action_digest is not None:
            # 用终端对表示每一跳，保留物理路径中的平行链路与跳序。
            decision = [
                (fid, act.kind.value, [edge.endpoints for edge in act.path] if act.path is not None else None)
                for fid, act in sorted(actions.items())
            ]
            action_digest.update(json.dumps(
                [float(cur_snap.time).hex(), order, decision], separators=(",", ":")
            ).encode("utf-8"))
            action_digest.update(b"\n")

        res = (
            env.step(actions, order=order, until=cur_until)
            if cur_until is not None
            else env.step(actions, order=order)
        )
        total_cost += res.cost
        for ck, cv in res.components.items():
            comp_totals[ck] += cv
        _record_arrivals_for_fingerprint(res.snapshot, observed)
        return res

    t_eval_start = perf_counter()
    hit_max_steps = False
    if until_s is not None:
        # 步数保护上限与 _warmup_env_with_btrdr 保持一致（12x），避免 heavy 高事件率下误触发截尾
        eff_max_steps = max_steps if max_steps is not None else max(200, int(until_s * 12))
        step_cnt = 0
        while env.time < until_s - 1e-9:
            if step_cnt >= eff_max_steps:
                hit_max_steps = True
                break
            res = _run_one_round(snapshot, until_s)
            step_cnt += 1
            if res is None:
                break
            snapshot = res.snapshot
    else:
        for _ in range(steps):
            res = _run_one_round(snapshot, None)
            if res is None:
                break
            snapshot = res.snapshot

    elapsed = perf_counter() - t_eval_start
    arrival_rows = sorted(observed.values(), key=lambda row: (row[3], row[0]))
    fingerprint = hashlib.sha256(
        json.dumps(arrival_rows, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()

    env_sum = env.summary()
    time_s = float(env_sum["time_seconds"])
    # 按各流实际在环境积分阶段累计的等待流秒，精准归入其首次出现时的顺位分箱
    for fid, wait_s in env.flow_waiting_seconds.items():
        if wait_s <= 0.0:
            continue
        r = first_rank_by_flow.get(fid, 0.5)
        if r < (1.0 / 3.0):
            rank_wait_bins["early"] += float(wait_s)
        elif r < (2.0 / 3.0):
            rank_wait_bins["mid"] += float(wait_s)
        else:
            rank_wait_bins["late"] += float(wait_s)
    if replay is not None:
        # 积分回调仅覆盖左端点，补齐窗口终点，保留最后一次完成和释放后的资源状态。
        recorder.capture(env, 0.0)
    return {
        "method": method_name,
        "seed": int(seed),
        "traffic_seed": int(getattr(env, "traffic_seed", seed)),
        "pat_seed": int(getattr(env, "pat_seed", getattr(env, "_seed", 0))),
        "order_seed": order_seed,
        "time_seconds": time_s,
        "steps": int(env_sum["steps"]),
        "hit_max_steps": hit_max_steps,
        "arrivals": int(env_sum["arrivals"]),
        "completions": int(env_sum["completions"]),
        "unfinished": int(env_sum["unfinished"]),
        "completion_rate": float(env_sum["completion_rate"]),
        "total_cost": float(total_cost),
        "cost_per_physical_second": float(total_cost / time_s) if time_s > 0.0 else 0.0,
        "switch_cost": float(comp_totals.get("switch", 0.0)),
        "qos_cost_per_physical_second": (
            float((total_cost - comp_totals.get("switch", 0.0)) / time_s) if time_s > 0.0 else 0.0
        ),
        "waiting_flow_seconds": float(env_sum["waiting_flow_seconds"]),
        "interruption_flow_seconds": float(env_sum["interruption_flow_seconds"]),
        "early_rank_wait_s": float(rank_wait_bins["early"]),
        "mid_rank_wait_s": float(rank_wait_bins["mid"]),
        "late_rank_wait_s": float(rank_wait_bins["late"]),
        "mean_first_rank_pos": (
            sum(first_rank_by_flow.values()) / len(first_rank_by_flow)
            if first_rank_by_flow
            else 0.0
        ),
        "compute_delay_total_s": float(compute_delay_total_s),
        "compute_delay_replans": int(compute_delay_replans),
        "compute_delay_replan_rate": (
            compute_delay_replans / max(decision_rounds, 1)
        ),
        "mean_completion_seconds": env_sum["mean_completion_seconds"],
        "mean_propagation_seconds": env_sum["mean_propagation_seconds"],
        "mean_end_to_end_seconds": env_sum["mean_end_to_end_seconds"],
        "mean_effective_rate_bps": env_sum.get("mean_effective_rate_bps"),
        "elephant_completions": int(env_sum.get("elephant_completions", 0)),
        "mice_completions": int(env_sum.get("mice_completions", 0)),
        "elephant_mean_completion_seconds": env_sum.get("elephant_mean_completion_seconds"),
        "mice_mean_completion_seconds": env_sum.get("mice_mean_completion_seconds"),
        "tx_utilization": env_sum["tx_utilization"],
        "used_utilization": env_sum["used_utilization"],
        "switches": int(env_sum["switches"]),
        # 仅提前升级实验启用这些计数。预测节省可能涉及同一条流的多次
        # 决策，不能直接求和当成实际完工时间收益。未测的方法留空。
        "early_upgrade_requests": (
            policy.early_upgrade_requests if policy_spec.get("upgrade_min_saving_s") is not None else None
        ),
        "early_upgrade_gain_sum_s": (
            policy.early_upgrade_gain_sum_s if policy_spec.get("upgrade_min_saving_s") is not None else None
        ),
        "switches_per_second": float(env_sum["switches"]) / max(time_s, 1e-6),
        "pat_starts": int(env_sum["pat_starts"]),
        "isl_starts": int(env_sum["isl_starts"]),
        "gsl_starts": int(env_sum["gsl_starts"]),
        "pat_failures": int(env_sum["pat_failures"]),
        "handover_timely_ready": int(env_sum.get("handover_timely_ready", 0)),
        "handover_missed_expiry": int(env_sum.get("handover_missed_expiry", 0)),
        "proactive_timely_ready_rate": env_sum.get("proactive_timely_ready_rate"),
        "invalid": int(env_sum["invalid"]),
        "delivered_bits": float(env_sum["delivered_bits"]),
        "mean_k_flows": (k_flows_sum / decision_rounds) if decision_rounds > 0 else 0.0,
        "mean_candidates_per_flow": (cand_total / k_flows_sum) if k_flows_sum > 0 else 0.0,
        "mean_distinct_node_sequences": (seq_sum / k_flows_sum) if k_flows_sum > 0 else 0.0,
        "only_keep_ratio": (only_keep_cnt / k_flows_sum) if k_flows_sum > 0 else 0.0,
        "only_keep_or_cancel_ratio": (only_kc_cnt / k_flows_sum) if k_flows_sum > 0 else 0.0,
        "masked_candidate_ratio": (cand_masked / cand_total) if cand_total > 0 else 0.0,
        "mean_step_wall_ms": (sum(round_ms_list) / len(round_ms_list)) if round_ms_list else 0.0,
        "p90_step_wall_ms": (
            sorted(round_ms_list)[math.ceil(0.9 * len(round_ms_list)) - 1]
            if round_ms_list else 0.0
        ),
        "actions_sha256": action_digest.hexdigest() if action_digest is not None else None,
        "elapsed_seconds": float(elapsed),
        "actual_arrivals_sha256": fingerprint,
        "_arrival_rows": arrival_rows,
    }


def evaluate_methods_parallel(
    raw_config: dict,
    methods: dict[str, dict],
    seeds: list[int],
    *,
    steps: int = 120,
    until_s: float | None = None,
    max_steps: int | None = None,
    order_seeds: list[int] | None = None,
    num_workers: int = 1,
    compute_delay_mode: str = "none",
    compute_delay_scale: float = 1.0,
    per_flow_delay_ms: float = 15.0,
    base_delay_ms: float = 5.0,
    max_replans: int = 3,
    allow_truncated_in_summary: bool = False,
    show_progress: bool = False,
    on_run_complete=None,
) -> dict:
    """在配对随机种子上并行评测多类路由方法并检验外生到达序列完全一致。"""
    if not methods:
        raise ValueError("待评测方法集合不能为空")
    if not seeds:
        raise ValueError("评测随机种子列表不能为空")
    if compute_delay_mode not in ("none", "measured", "per_flow"):
        raise ValueError("compute_delay_mode 必须是 none、measured 或 per_flow")
    _raise_nofile_limit()
    o_seeds = list(order_seeds) if order_seeds else [17]
    tasks = []
    for method_name, spec in methods.items():
        for seed in seeds:
            for o_seed in o_seeds:
                tasks.append(
                    (
                        method_name,
                        spec,
                        raw_config,
                        int(seed),
                        int(steps),
                        until_s,
                        max_steps,
                        int(o_seed),
                        compute_delay_mode,
                        float(compute_delay_scale),
                        float(per_flow_delay_ms),
                        float(base_delay_ms),
                        int(max_replans),
                    )
                )

    runs: list[dict] = []
    if num_workers <= 1 or len(tasks) == 1:
        with make_progress(
            total=len(tasks),
            desc="eval_main_perf",
            unit="run",
            enabled=show_progress,
        ) as pbar:
            for task in tasks:
                row = _eval_single_seed_worker(task)
                runs.append(row)
                if on_run_complete is not None:
                    on_run_complete(len(runs), len(tasks))
                pbar.update(1)
    else:
        ctx = multiprocessing.get_context("spawn")
        max_w = min(int(num_workers), len(tasks))
        from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

        with SharedWalkerGeometryTable(raw_config, enabled=True) as shared_table:
            mp_tasks = [(*t, shared_table.spec) for t in tasks]
            with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool, make_progress(
                total=len(mp_tasks),
                desc=f"eval_main_perf(w={max_w})",
                unit="run",
                enabled=show_progress,
            ) as pbar:
                # 按实际完成顺序刷新进度；最终报告仍使用固定顺序。
                for future in as_completed(pool.submit(_eval_single_seed_worker, task) for task in mp_tasks):
                    row = future.result()
                    runs.append(row)
                    if on_run_complete is not None:
                        on_run_complete(len(runs), len(tasks))
                    pbar.update(1)

    task_order = {(task[0], task[3], task[7]): index for index, task in enumerate(tasks)}
    runs.sort(key=lambda row: task_order[row["method"], row["seed"], row["order_seed"]])

    # 校验同一种子下外生到达序列一致性，并识别出现 hit_max_steps 截尾的待重跑配对组：
    # - 全部完整跑满 until_s（hit_max_steps=False）的运行必须具有完全一致的到达 SHA256；
    # - 若存在触及步数保护上限（hit_max_steps=True）的提前停止运行，其已观察到达序列须为完整到达序列的严格前缀；
    # - 正式汇总（allow_truncated_in_summary=False）仅纳入全部方法均未截尾且到达严格一致的完整配对种子。
    rows_by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in runs:
        rows_by_seed[row["seed"]].append(row)
    paired_prefix_verified = True
    strict_until_sha_match = True
    expected_runs_per_seed = len(methods) * len(o_seeds)
    complete_seeds: list[int] = []
    truncated_seeds: list[int] = []
    needs_rerun_seeds: list[int] = []
    for seed in sorted(rows_by_seed):
        group = rows_by_seed[seed]
        full_fps = {r["actual_arrivals_sha256"] for r in group if not r["hit_max_steps"]}
        all_fps = {r["actual_arrivals_sha256"] for r in group}
        if len(full_fps) > 1:
            strict_until_sha_match = False
            paired_prefix_verified = False
        if len(all_fps) > 1:
            strict_until_sha_match = False
        ref_row = max(group, key=lambda r: (not r["hit_max_steps"], len(r["_arrival_rows"])))
        ref_arrivals = ref_row["_arrival_rows"]
        seed_prefix_ok = True
        for r in group:
            sub_arrivals = r["_arrival_rows"]
            if len(sub_arrivals) > len(ref_arrivals) or ref_arrivals[: len(sub_arrivals)] != sub_arrivals:
                paired_prefix_verified = False
                seed_prefix_ok = False
        has_trunc = any(bool(r["hit_max_steps"]) for r in group)
        if has_trunc:
            truncated_seeds.append(int(seed))
        if (
            not has_trunc
            and len(group) == expected_runs_per_seed
            and len(full_fps) == 1
            and seed_prefix_ok
        ):
            complete_seeds.append(int(seed))
        else:
            needs_rerun_seeds.append(int(seed))

    complete_seed_set = set(complete_seeds)
    complete_paired_verified = (len(complete_seeds) == len(rows_by_seed)) and paired_prefix_verified

    for row in runs:
        row.pop("_arrival_rows", None)

    # 先对排列种子取均值得到轨迹级样本，再汇总跨轨迹均值与标准差（对齐论文第 VI-A 节口径）
    traj_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in runs:
        traj_groups[(row["method"], row["seed"])].append(row)

    traj_rows: list[dict] = []
    numeric_keys = (
        "time_seconds",
        "arrivals",
        "completions",
        "unfinished",
        "completion_rate",
        "total_cost",
        "cost_per_physical_second",
        "switch_cost",
        "qos_cost_per_physical_second",
        "waiting_flow_seconds",
        "interruption_flow_seconds",
        "early_rank_wait_s",
        "mid_rank_wait_s",
        "late_rank_wait_s",
        "mean_first_rank_pos",
        "compute_delay_total_s",
        "compute_delay_replans",
        "compute_delay_replan_rate",
        "mean_completion_seconds",
        "mean_propagation_seconds",
        "mean_end_to_end_seconds",
        "mean_effective_rate_bps",
        "elephant_completions",
        "mice_completions",
        "elephant_mean_completion_seconds",
        "mice_mean_completion_seconds",
        "tx_utilization",
        "used_utilization",
        "switches",
        "switches_per_second",
        "pat_starts",
        "isl_starts",
        "gsl_starts",
        "pat_failures",
        "invalid",
        "mean_k_flows",
        "mean_candidates_per_flow",
        "mean_distinct_node_sequences",
        "only_keep_ratio",
        "only_keep_or_cancel_ratio",
        "masked_candidate_ratio",
        "handover_timely_ready",
        "handover_missed_expiry",
        "proactive_timely_ready_rate",
        "mean_step_wall_ms",
        "p90_step_wall_ms",
        "elapsed_seconds",
    )
    for (method_name, seed), sub_rows in sorted(traj_groups.items()):
        has_trunc = any(bool(r["hit_max_steps"]) for r in sub_rows)
        paired_complete = int(seed) in complete_seed_set
        t_row: dict[str, Any] = {
            "method": method_name,
            "seed": seed,
            "n_order_seeds": len(sub_rows),
            "has_truncated_run": has_trunc,
            "paired_complete": paired_complete,
        }
        for k in numeric_keys:
            vals = [r[k] for r in sub_rows if r.get(k) is not None]
            t_row[k] = mean(vals) if vals else None
        traj_rows.append(t_row)

    summary_rows: list[dict] = []
    for method_name in methods:
        m_trajs_all = [r for r in traj_rows if r["method"] == method_name]
        m_trajs = (
            m_trajs_all
            if allow_truncated_in_summary
            else [r for r in m_trajs_all if r["paired_complete"]]
        )
        s_row: dict[str, Any] = {
            "method": method_name,
            "n_seeds": len(m_trajs),
            "n_total_seeds": len(m_trajs_all),
            "n_complete_seeds": sum(1 for r in m_trajs_all if r["paired_complete"]),
            "hit_max_steps_runs": sum(1 for r in runs if r["method"] == method_name and r["hit_max_steps"]),
        }
        for k in numeric_keys:
            vals = [r[k] for r in m_trajs if r.get(k) is not None]
            s_row[f"{k}_mean"] = mean(vals) if vals else None
            s_row[f"{k}_std"] = stdev(vals) if len(vals) > 1 else None
        summary_rows.append(s_row)

    return {
        "paired_arrivals_verified": paired_prefix_verified,
        "strict_until_sha_match": strict_until_sha_match,
        "complete_paired_verified": complete_paired_verified,
        "complete_seeds": complete_seeds,
        "truncated_seeds": truncated_seeds,
        "needs_rerun_seeds": needs_rerun_seeds,
        "total_invalid": sum(r["invalid"] for r in runs),
        "runs": runs,
        "trajectory_means": traj_rows,
        "summary": summary_rows,
    }


def write_eval_outputs(report: dict, output_dir: Path | str) -> None:
    """将评测逐次明晰、均值摘要与 JSON 报告统一落盘。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("main_perf_runs.csv", report.get("runs", [])),
        ("main_perf_summary.csv", report.get("summary", [])),
    ):
        if rows:
            with (out / fname).open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (out / "main_perf_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
