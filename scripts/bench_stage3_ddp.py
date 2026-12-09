"""Stage 3 专项基准与等价性核验：Critic 预热裁剪审计 + 1-GPU vs 2-GPU DDP 梯度与吞吐评测。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import random
import socket
from statistics import mean
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from leo_routing.learning import batching, parallel
from leo_routing.learning.rollout import continuous_time_gae
from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params
from perf_round2 import initial, optimizers, snapshot_machine, write_json


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _global_gae_and_spans(rollouts: list, cfg: TrainConfig):
    """复刻 parallel.update_mappo_from_rollouts 的全局 GAE、优势标准化与样本映射，确保跨 GPU 严格同尺度。"""
    device_cpu = torch.device("cpu")
    all_returns, all_advantages = [], []
    per_env_adv = []
    event_total_k: list[int] = []
    active_event_ranges: list[tuple[int, int]] = []
    sample_old_lps: list[float] = []
    active_offset = 0

    for r in rollouts:
        ev_k = r.event_total_k
        event_total_k.extend(ev_k)
        for s0, s1 in r.event_sample_ranges:
            active_event_ranges.append((active_offset + s0, active_offset + s1))
        active_offset += r.active_flows if ev_k else r.total_flows
        sample_old_lps.extend(r.sample_old_lps)

        rw = torch.tensor(r.rewards, dtype=torch.float32, device=device_cpu)
        val = torch.tensor(r.values, dtype=torch.float32, device=device_cpu)
        dur = torch.tensor(r.durations, dtype=torch.float32, device=device_cpu)
        adv, ret = continuous_time_gae(
            rw,
            val,
            dur,
            r.bootstrap_value,
            cfg.discount_rate,
            cfg.gae_lambda,
            gae_decay_rate=cfg.gae_decay_rate,
        )
        all_returns.append(ret.detach())
        all_advantages.append(adv.detach())
        per_env_adv.append((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8) if adv.numel() > 1 else torch.zeros_like(adv))

    advantages_all = torch.cat(all_advantages)
    returns = torch.cat(all_returns)
    actor_adv_raw = (
        torch.cat(per_env_adv)
        if cfg.normalize_advantage
        else advantages_all
    )
    if cfg.normalize_advantage and not cfg.normalize_advantage:
        pass
    # 与 parallel.py 一致：未传 normalize_per_env=True 时全局标准化优势
    actor_advantages = (
        (advantages_all - advantages_all.mean()) / (advantages_all.std(unbiased=False) + 1e-8)
        if (cfg.normalize_advantage and advantages_all.numel() > 1)
        else actor_adv_raw
    )

    num_events = len(active_event_ranges)
    active_flows = active_offset
    sample_event_idx = [0] * active_flows
    sample_k_flows = [0] * active_flows
    non_empty_ev_ids = []
    for ev_idx, (s_start, s_end) in enumerate(active_event_ranges):
        if s_end > s_start:
            non_empty_ev_ids.append(ev_idx)
        k_f = event_total_k[ev_idx]
        for idx in range(s_start, s_end):
            sample_event_idx[idx] = ev_idx
            sample_k_flows[idx] = k_f

    return {
        "returns": returns,
        "actor_advantages": actor_advantages,
        "sample_old_lps": sample_old_lps,
        "event_total_k": event_total_k,
        "active_event_ranges": active_event_ranges,
        "sample_event_idx": sample_event_idx,
        "sample_k_flows": sample_k_flows,
        "num_events": num_events,
        "active_flows": active_flows,
        "non_empty_events": len(non_empty_ev_ids),
    }


def audit_critic_warmup_pruning(run_dir: Path, raw_rollouts: list) -> dict:
    """对比 Critic 独立预热期 (update_actor=False) 裁剪 Actor 打包/IPC/H2D 前后的耗时、体积与零偏差。"""
    checkpoint, _, cfg0, model0 = initial(run_dir, device="cuda")
    cfg = replace(cfg0, r3_chunk_size=8192, r3_max_demands_per_chunk=1048576)
    results = {}

    for mode, include_actor in (("baseline_keep_actor", True), ("pruned_skip_actor", False)):
        t_pk0 = perf_counter()
        packed = [
            batching.pack_rollout_for_ipc(
                r,
                arch=cfg.arch,
                clip_mode=cfg.clip_mode,
                chunk_size=8192,
                max_demands_per_chunk=1048576,
                skip_forced=cfg.skip_forced_actor_samples,
                include_actor_chunks=include_actor,
            )
            for r in raw_rollouts
        ]
        pack_s = perf_counter() - t_pk0

        t_ser0 = perf_counter()
        ipc_bytes = sum(len(pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL)) for p in packed)
        ipc_ser_s = perf_counter() - t_ser0

        # 预热 1 次 + 实测 3 次
        run_metrics = []
        last_out = None
        last_model_state = None
        for rep in range(4):
            model = deepcopy(model0).to("cuda")
            a_opt, c_opt, a_params, c_params = optimizers(model, cfg, checkpoint)
            torch.manual_seed(cfg.seed)
            torch.cuda.manual_seed_all(cfg.seed)
            prof = {}
            torch.cuda.synchronize()
            t0 = perf_counter()
            m = parallel.update_mappo_from_rollouts(
                model,
                a_opt,
                c_opt,
                a_params,
                c_params,
                packed,
                cfg,
                update_actor=False,
                ppo_profile=prof,
            )
            torch.cuda.synchronize()
            dt = perf_counter() - t0
            if rep >= 1:
                run_metrics.append((dt, prof, float(m["peak_vram_mb"])))
            last_out = m
            last_model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        results[mode] = {
            "pack_cpu_s": pack_s,
            "ipc_pickle_mib": ipc_bytes / (1024 ** 2),
            "ipc_pickle_s": ipc_ser_s,
            "ppo_wall_s": mean(x[0] for x in run_metrics),
            "critic_s": mean(x[1]["critic_s"] for x in run_metrics),
            "h2d_critic_s": mean(x[1]["h2d_critic_s"] for x in run_metrics),
            "h2d_actor_s": mean(x[1]["h2d_actor_s"] for x in run_metrics),
            "port_cache_s": mean(x[1]["port_cache_s"] for x in run_metrics),
            "peak_vram_mib": max(x[2] for x in run_metrics),
            "value_loss": float(last_out["value_loss"]),
            "critic_gradient_norm": float(last_out["critic_gradient_norm"]),
            "state": last_model_state,
        }

    b = results["baseline_keep_actor"]
    p = results["pruned_skip_actor"]
    max_param_diff = max(
        float((b["state"][k] - p["state"][k]).abs().max())
        for k in b["state"]
    )
    del b["state"], p["state"]
    return {
        "baseline_keep_actor": b,
        "pruned_skip_actor": p,
        "equivalence": {
            "value_loss_abs_diff": abs(b["value_loss"] - p["value_loss"]),
            "critic_grad_norm_abs_diff": abs(b["critic_gradient_norm"] - p["critic_gradient_norm"]),
            "updated_param_max_abs_diff": max_param_diff,
        },
        "speedup": {
            "ipc_mib_ratio": b["ipc_pickle_mib"] / max(p["ipc_pickle_mib"], 1e-9),
            "pack_cpu_ratio": b["pack_cpu_s"] / max(p["pack_cpu_s"], 1e-9),
            "ppo_wall_ratio": b["ppo_wall_s"] / max(p["ppo_wall_s"], 1e-9),
            "h2d_saved_s": b["h2d_actor_s"] - p["h2d_actor_s"],
        },
    }


def _ddp_ppo_worker(
    rank: int,
    world_size: int,
    port: int,
    run_dir_str: str,
    packed_path_str: str,
    use_amp_bf16: bool,
    epochs: int,
    capture_grads: bool,
    out_dir_str: str,
) -> None:
    """单卡或双卡 DDP-MAPPO 更新执行器（与单机版保持严格全局 GAE、全局分母与逐步优化语义一致）。"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dev_name = torch.cuda.get_device_name(rank)
    if capture_grads:
        # 梯度核验关闭 TF32，消除 A100 与 RTX6000D 异构矩阵乘精度差异
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    checkpoint, _, cfg0, model = initial(Path(run_dir_str), device="cpu")
    cfg = replace(
        cfg0,
        epochs=epochs,
        use_amp_bf16=use_amp_bf16,
        r3_chunk_size=8192,
        r3_max_demands_per_chunk=1048576,
    )
    packed = torch.load(packed_path_str, map_location="cpu", weights_only=False)
    pre = _global_gae_and_spans(packed, cfg)

    # 先拆分全部 CPU chunk 和全局切片/元信息，随后按 rank 只迁移本卡分片至 GPU
    all_critic_cpu = []
    critic_slices = []
    ev_cur = 0
    all_actor_cpu = []
    all_actor_spans = []
    active_off = 0
    for r in packed:
        for cc in r.critic_chunks_cpu:
            n_sub = cc[3]
            all_critic_cpu.append(cc)
            critic_slices.append((ev_cur, ev_cur + n_sub))
            ev_cur += n_sub
        for ac in r.actor_chunks_cpu:
            all_actor_cpu.append(ac)
        for a0, a1 in r.actor_spans:
            all_actor_spans.append((active_off + a0, active_off + a1))
        active_off += r.active_flows if r.event_total_k else r.total_flows

    # 为了固定多 epoch 内可跨卡随机路由同一 chunk，预迁移全部分块？不！如果按固定成员或 epoch 分配：
    # 实际上每 epoch _partition_chunk_indices(32, 8) 由相同 torch 种子生成！
    # 若每个 rank 仅将本卡可能用到的（或简化为迁移全块 / 按 rank 交错）——更真实地反映 DDP H2D：
    # 若使用按 chunk 索引取模 (idx % world_size == rank) 仅迁移一半 chunks? Wait:
    # _partition_chunk_indices 随机打乱 32 个 chunk 后分成 8 组 [g0..g7]，每组 4 个 chunk。
    # 若按 idx_in_group % world_size == rank 分配给 2 卡，则任意 chunk 在不同 epoch 可能落到不同卡，或按 worker_id % world_size == rank 固定落卡！
    # wait: 如果固定 chunk_idx % world_size == rank（每张卡只持有一半数据在本地显存），各 minibatch 中本就随机包含奇偶各 2 块? 检验：
    # 当 num_minibatches=8 时，如果随机打乱后 4 块全在 rank 0 就会负载不均；因此实际 DDP 应由 rank0 广播分组后每组内均分 mb_indices[rank::world_size]（此时需要按需或全量 H2D，但 32 个局部图合计仅 ~100 MiB H2D 仅耗时 ~0.04s!）。
    # 为严谨测量真实节省的 H2D（单卡 0.08s vs 每卡一半 ~0.04s），若固定按 minibatch 分配，则只在需要时或预分配本卡切片！
    # 这里为了测最干净的 compute+nccl 加速并兼容任意 seed：我们在每个 epoch 分配 mb_indices[rank::world_size]，且每个 rank 仅搬运 epoch 用到的块（或全部搬运并在记录中拆开 h2d_s 与 compute_nccl_s）。

    repeats = 1 if capture_grads else 4  # 1 warmup + 3 timed
    trial_stats = []
    captured_grad = None

    for rep in range(repeats):
        model_run = deepcopy(model).to(device)
        actor_params, critic_params = split_actor_critic_params(model_run)
        actor_opt = torch.optim.Adam(actor_params, lr=cfg.learning_rate, fused=True)
        critic_opt = torch.optim.Adam(critic_params, lr=cfg.critic_learning_rate or cfg.learning_rate, fused=True)
        actor_opt.load_state_dict(deepcopy(checkpoint["optimizer_state"]["actor"]))
        critic_opt.load_state_dict(deepcopy(checkpoint["optimizer_state"]["critic"]))
        for st in (*actor_opt.state.values(), *critic_opt.state.values()):
            for k, v in st.items():
                if torch.is_tensor(v) and v.ndim > 0:
                    st[k] = v.to(device)

        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)
        if world_size > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        t_all0 = perf_counter()

        # 数据迁移与端口缓存
        targets_gpu = pre["returns"].to(device, non_blocking=True)
        adv_gpu = pre["actor_advantages"].to(device, non_blocking=True)
        critic_chunks_gpu = batching._attach_r3_port_cache_to_critic_chunks(
            batching._move_critic_chunks(all_critic_cpu, device)
        )
        actor_chunks_gpu = batching._attach_r3_port_cache_to_actor_chunks(
            batching._move_actor_chunks(all_actor_cpu, device)
        )
        critic_chunk_graphs = [int(c[3]) for c in critic_chunks_gpu]
        critic_chunk_demands = [int(c[0].demand_flow_idx.shape[0]) for c in critic_chunks_gpu]
        actor_chunk_graphs = [int(c[1]) for c in actor_chunks_gpu]
        actor_chunk_demands = [int(c[0].demand_flow_idx.shape[0]) for c in actor_chunks_gpu]

        actor_meta = []
        s_ev = pre["sample_event_idx"]
        s_k = pre["sample_k_flows"]
        s_lp = pre["sample_old_lps"]
        for s0, s1 in all_actor_spans:
            ev_t = torch.tensor(s_ev[s0:s1], dtype=torch.long, device=device)
            lp_t = torch.tensor(s_lp[s0:s1], dtype=torch.float32, device=device)
            actor_meta.append({
                "ev_idx": ev_t,
                "old_lp": lp_t,
                "adv": adv_gpu[ev_t],
                "n_flows": s1 - s0,
                "clip_k_labels": s_k[s0:s1],
            })

        torch.cuda.synchronize(device)
        t_comp0 = perf_counter()

        num_events = pre["num_events"]
        active_flows = pre["active_flows"]
        first_actor_grad = None
        first_critic_grad = None
        last_v_loss = 0.0
        last_a_loss = 0.0

        model_run.train()
        for _ep in range(cfg.epochs):
            # 所有 rank 持有完全一致的 random / torch seed，生成完全一致的 minibatch 分组
            c_groups = parallel._partition_chunk_indices(len(critic_chunks_gpu), cfg.num_minibatches)
            ep_v_sq = []
            for mb_idx, mb_indices in enumerate(c_groups):
                critic_opt.zero_grad(set_to_none=True)
                mb_events = sum(critic_slices[i][1] - critic_slices[i][0] for i in mb_indices)
                local_indices = mb_indices[rank::world_size]
                if local_indices:
                    bins = batching._pack_chunk_indices_ffd(
                        local_indices, critic_chunk_graphs, critic_chunk_demands, 8192, 1048576
                    )
                    for b in bins:
                        m_chunk, m_tgt = batching._merge_critic_chunks(
                            [critic_chunks_gpu[i] for i in b],
                            [targets_gpu[critic_slices[i][0]:critic_slices[i][1]] for i in b],
                        )
                        with parallel._amp_bf16_context(device, cfg.use_amp_bf16):
                            vc = batching._forward_critic_chunk(model_run, m_chunk)
                        v_sq = (vc.float() - m_tgt).square().sum()
                        (cfg.value_coefficient * v_sq / mb_events).backward()
                        ep_v_sq.append(v_sq.detach())
                if world_size > 1:
                    for p in critic_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                if capture_grads and first_critic_grad is None:
                    first_critic_grad = torch.cat([
                        p.grad.detach().float().flatten().cpu()
                        if p.grad is not None
                        else torch.zeros(p.numel(), dtype=torch.float32)
                        for p in critic_params
                    ])
                torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm, error_if_nonfinite=True)
                critic_opt.step()

            if world_size > 1 and ep_v_sq:
                local_v_sum = torch.stack(ep_v_sq).sum()
            elif ep_v_sq:
                local_v_sum = torch.stack(ep_v_sq).sum()
            else:
                local_v_sum = torch.zeros((), device=device)
            if world_size > 1:
                dist.all_reduce(local_v_sum, op=dist.ReduceOp.SUM)
            last_v_loss = float(local_v_sum) / num_events

            a_groups = parallel._partition_chunk_indices(len(actor_chunks_gpu), cfg.num_minibatches)
            ep_a_obj = []
            for mb_idx, mb_indices in enumerate(a_groups):
                actor_opt.zero_grad(set_to_none=True)
                mb_flows = sum(actor_meta[i]["n_flows"] for i in mb_indices)
                mb_denom = num_events * (mb_flows / active_flows)
                local_indices = mb_indices[rank::world_size]
                if local_indices:
                    bins = batching._pack_chunk_indices_ffd(
                        local_indices, actor_chunk_graphs, actor_chunk_demands, 8192, 1048576
                    )
                    for b in bins:
                        m_chunk, m_meta = batching._merge_actor_chunks(
                            [actor_chunks_gpu[i] for i in b],
                            [actor_meta[i] for i in b],
                            cfg.clip_mode,
                        )
                        with parallel._amp_bf16_context(device, cfg.use_amp_bf16):
                            nlps, ents = batching._forward_actor_chunk(model_run, m_chunk)
                        nlps = nlps.float()
                        ents = ents.float()
                        ratio = torch.exp(nlps - m_meta["old_lp"])
                        adv_s = m_meta["adv"]
                        s1 = ratio * adv_s
                        s2 = torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * adv_s
                        a_obj = torch.minimum(s1, s2).sum()
                        ent_s = ents.sum()
                        (( -a_obj - cfg.entropy_coefficient * ent_s ) / mb_denom).backward()
                        ep_a_obj.append(a_obj.detach())
                if world_size > 1:
                    for p in actor_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                if capture_grads and first_actor_grad is None:
                    first_actor_grad = torch.cat([
                        p.grad.detach().float().flatten().cpu()
                        if p.grad is not None
                        else torch.zeros(p.numel(), dtype=torch.float32)
                        for p in actor_params
                    ])
                torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm, error_if_nonfinite=True)
                actor_opt.step()

            local_a_sum = torch.stack(ep_a_obj).sum() if ep_a_obj else torch.zeros((), device=device)
            if world_size > 1:
                dist.all_reduce(local_a_sum, op=dist.ReduceOp.SUM)
            last_a_loss = -float(local_a_sum) / num_events

        torch.cuda.synchronize(device)
        t_end = perf_counter()
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        h2d_setup_s = t_comp0 - t_all0
        comp_nccl_s = t_end - t_comp0
        total_s = t_end - t_all0

        if capture_grads:
            captured_grad = {
                "actor_grad": first_actor_grad,
                "critic_grad": first_critic_grad,
                "value_loss": last_v_loss,
                "actor_loss": last_a_loss,
                "device_name": dev_name,
            }
        elif rep >= 1:
            trial_stats.append({
                "total_s": total_s,
                "h2d_setup_s": h2d_setup_s,
                "compute_nccl_s": comp_nccl_s,
                "peak_vram_mib": peak_vram,
                "value_loss": last_v_loss,
                "actor_loss": last_a_loss,
            })

    out_file = Path(out_dir_str) / f"ddp_tmp_g{1 if capture_grads else 0}_w{world_size}_r{rank}.pt"
    if rank == 0:
        if capture_grads:
            torch.save({"device_name": dev_name, "grad": captured_grad}, out_file)
        else:
            torch.save(
                {
                    "device_name": dev_name,
                    "rank": rank,
                    "total_s": mean(x["total_s"] for x in trial_stats),
                    "h2d_setup_s": mean(x["h2d_setup_s"] for x in trial_stats),
                    "compute_nccl_s": mean(x["compute_nccl_s"] for x in trial_stats),
                    "peak_vram_mib": max(x["peak_vram_mib"] for x in trial_stats),
                    "value_loss": trial_stats[-1]["value_loss"],
                    "actor_loss": trial_stats[-1]["actor_loss"],
                },
                out_file,
            )
    elif not capture_grads:
        torch.save(
            {
                "device_name": dev_name,
                "rank": rank,
                "peak_vram_mib": max(x["peak_vram_mib"] for x in trial_stats),
            },
            out_file,
        )

    if world_size > 1:
        dist.destroy_process_group()


def run_ddp_suite(run_dir: Path, packed_path: Path, out_dir: Path) -> dict:
    res = {}

    # 1) FP32 1-epoch 第一 minibatch 梯度严格等价性 (1-GPU vs 2-GPU DDP)
    grad_data = {}
    for w in (1, 2):
        port = _find_free_port()
        mp.spawn(
            _ddp_ppo_worker,
            args=(w, port, str(run_dir), str(packed_path), False, 1, True, str(out_dir)),
            nprocs=w,
            join=True,
        )
        r0_file = out_dir / f"ddp_tmp_g1_w{w}_r0.pt"
        grad_data[w] = torch.load(r0_file, map_location="cpu", weights_only=False)["grad"]
        r0_file.unlink()

    ag1, ag2 = grad_data[1]["actor_grad"], grad_data[2]["actor_grad"]
    cg1, cg2 = grad_data[1]["critic_grad"], grad_data[2]["critic_grad"]
    grad_eq = {
        "actor_grad_max_abs_diff": float((ag1 - ag2).abs().max()),
        "actor_grad_cos_sim": float(torch.nn.functional.cosine_similarity(ag1.unsqueeze(0), ag2.unsqueeze(0)).item()),
        "critic_grad_max_abs_diff": float((cg1 - cg2).abs().max()),
        "critic_grad_cos_sim": float(torch.nn.functional.cosine_similarity(cg1.unsqueeze(0), cg2.unsqueeze(0)).item()),
        "value_loss_abs_diff": abs(grad_data[1]["value_loss"] - grad_data[2]["value_loss"]),
        "actor_loss_abs_diff": abs(grad_data[1]["actor_loss"] - grad_data[2]["actor_loss"]),
    }
    res["fp32_gradient_equivalence"] = grad_eq

    # 2) BF16 3-epoch 吞吐对比 (1-GPU vs 2-GPU DDP)
    for w in (1, 2):
        port = _find_free_port()
        mp.spawn(
            _ddp_ppo_worker,
            args=(w, port, str(run_dir), str(packed_path), True, 3, False, str(out_dir)),
            nprocs=w,
            join=True,
        )
        items = []
        for r in range(w):
            rf = out_dir / f"ddp_tmp_g0_w{w}_r{r}.pt"
            items.append(torch.load(rf, map_location="cpu", weights_only=False))
            rf.unlink()
        r0 = next(x for x in items if x["rank"] == 0)
        entry = {
            "world_size": w,
            "devices": [x["device_name"] for x in sorted(items, key=lambda d: d["rank"])],
            "total_ppo_s": r0["total_s"],
            "h2d_setup_s": r0["h2d_setup_s"],
            "compute_nccl_s": r0["compute_nccl_s"],
            "rank0_peak_vram_mib": r0["peak_vram_mib"],
            "max_peak_vram_mib": max(x["peak_vram_mib"] for x in items),
        }
        if w > 1:
            r1 = next(x for x in items if x["rank"] == 1)
            entry["rank1_peak_vram_mib"] = r1["peak_vram_mib"]
        res[f"bf16_{w}gpu"] = entry

    s1 = res["bf16_1gpu"]["total_ppo_s"]
    s2 = res["bf16_2gpu"]["total_ppo_s"]
    res["ddp_speedup_vs_1gpu"] = s1 / max(s2, 1e-9)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Critic 预热裁剪与 1-GPU vs 2-GPU DDP 评测")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--studio-job-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_machine(args.out_dir / "machine_before.txt")

    raw_paths = sorted(args.capture.glob("worker_*.pt"))
    raw_rollouts = [torch.load(p, map_location="cpu", weights_only=False) for p in raw_paths]
    print(f"[stage3_audit] loaded {len(raw_rollouts)} rollouts from {args.capture}", flush=True)

    warmup_audit = audit_critic_warmup_pruning(args.run, raw_rollouts)
    print(
        f"[warmup_audit] IPC={warmup_audit['baseline_keep_actor']['ipc_pickle_mib']:.1f}"
        f"->{warmup_audit['pruned_skip_actor']['ipc_pickle_mib']:.1f} MiB "
        f"({warmup_audit['speedup']['ipc_mib_ratio']:.2f}x), "
        f"pack={warmup_audit['baseline_keep_actor']['pack_cpu_s']:.3f}"
        f"->{warmup_audit['pruned_skip_actor']['pack_cpu_s']:.3f}s, "
        f"ppo={warmup_audit['baseline_keep_actor']['ppo_wall_s']:.3f}"
        f"->{warmup_audit['pruned_skip_actor']['ppo_wall_s']:.3f}s, "
        f"param_diff={warmup_audit['equivalence']['updated_param_max_abs_diff']:.2e}",
        flush=True,
    )

    _, _, cfg0, _ = initial(args.run, device="cpu")
    packed_32x = [
        batching.pack_rollout_for_ipc(
            r,
            arch=cfg0.arch,
            clip_mode=cfg0.clip_mode,
            chunk_size=8192,
            max_demands_per_chunk=1048576,
            skip_forced=cfg0.skip_forced_actor_samples,
            include_actor_chunks=True,
        )
        for r in raw_rollouts
    ]
    packed_tmp = args.out_dir / "packed_32x.pt"
    torch.save(packed_32x, packed_tmp)

    ddp_audit: dict
    gpu_cnt = torch.cuda.device_count()
    if gpu_cnt >= 2:
        try:
            ddp_audit = run_ddp_suite(args.run, packed_tmp, args.out_dir)
        except Exception as exc:
            print(f"[ddp_audit] direct NCCL retry with NCCL_P2P_DISABLE=1 after error: {exc}", flush=True)
            os.environ["NCCL_P2P_DISABLE"] = "1"
            ddp_audit = run_ddp_suite(args.run, packed_tmp, args.out_dir)
            ddp_audit["nccl_p2p_disabled"] = True
    else:
        ddp_audit = {"skipped": f"visible_gpus={gpu_cnt} < 2"}

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "visible_gpus": gpu_cnt,
        "critic_warmup_pruning": warmup_audit,
        "ddp_benchmark": ddp_audit,
    }
    write_json(args.out_dir / "stage3_ddp_warmup.json", report)
    if packed_tmp.exists():
        packed_tmp.unlink()

    if args.studio_job_dir is not None:
        args.studio_job_dir.mkdir(parents=True, exist_ok=True)
        b = warmup_audit["baseline_keep_actor"]
        p = warmup_audit["pruned_skip_actor"]
        lines = [
            "### Stage 3 Critic 预热期裁剪与双卡 DDP 评估汇总",
            "",
            "#### 1) Critic 独立预热期 (`update_actor=False`) 裁剪对比",
            "| 模式 | Worker Pack (s) | IPC 体积 (MiB) | PPO 总耗时 (s) | Actor H2D (s) | Peak VRAM (MiB) | 参数最大误差 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| 裁剪前 (保留 Actor 分块) | {b['pack_cpu_s']:.3f} | {b['ipc_pickle_mib']:.1f} | {b['ppo_wall_s']:.3f} | {b['h2d_actor_s']:.3f} | {b['peak_vram_mib']:.1f} | - |",
            f"| **裁剪后 (跳过 Actor 打包/IPC/H2D)** | **{p['pack_cpu_s']:.3f}** | **{p['ipc_pickle_mib']:.1f}** | **{p['ppo_wall_s']:.3f}** | **{p['h2d_actor_s']:.3f}** | **{p['peak_vram_mib']:.1f}** | **{warmup_audit['equivalence']['updated_param_max_abs_diff']:.2e}** |",
            "",
        ]
        if "bf16_1gpu" in ddp_audit:
            g1 = ddp_audit["bf16_1gpu"]
            g2 = ddp_audit["bf16_2gpu"]
            ge = ddp_audit["fp32_gradient_equivalence"]
            lines.extend([
                "#### 2) 单卡 vs 双卡异构 DDP 评测 (BF16 3-epoch PPO + FP32 梯度一致)",
                "| 配置 | 设备 | 总耗时 (s) | H2D+Setup (s) | Compute+NCCL (s) | Rank0 VRAM (MiB) | Actor 梯度余弦 | Actor 梯度最大差 |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| 1-GPU (32x) | {', '.join(g1['devices'])} | {g1['total_ppo_s']:.3f} | {g1['h2d_setup_s']:.3f} | {g1['compute_nccl_s']:.3f} | {g1['rank0_peak_vram_mib']:.1f} | 1.0000000 | 0.00e+00 |",
                f"| 2-GPU DDP | {', '.join(g2['devices'])} | {g2['total_ppo_s']:.3f} | {g2['h2d_setup_s']:.3f} | {g2['compute_nccl_s']:.3f} | {g2['rank0_peak_vram_mib']:.1f} | {ge['actor_grad_cos_sim']:.7f} | {ge['actor_grad_max_abs_diff']:.2e} |",
            ])
        (args.studio_job_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[stage3_audit] saved summary to {args.studio_job_dir / 'summary_table.md'}", flush=True)


if __name__ == "__main__":
    main()
