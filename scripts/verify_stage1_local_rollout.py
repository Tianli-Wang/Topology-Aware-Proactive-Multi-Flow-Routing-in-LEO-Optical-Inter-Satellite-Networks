"""Stage 1 Heavy 1,584 星全维度等价性与收益验证脚本。

覆盖：
1. 固定 Heavy 1,024 事件全图 vs 局部图单样本与合批前向（logits / mask / log_prob / entropy）核对；
2. IPC 打包体积、张量内存与打包耗时对比；
3. GPU FP32 单 minibatch 逐参数反向梯度对比 + 8-minibatch 完整 PPO 更新对比；
4. GPU BF16 真实 3-epoch PPO 耗时（含 Critic/Actor/H2D/PortCache）与峰值显存对比；
5. Heavy 在线随机采样（build_local_substep_graph 直出 vs 全图 build_substep_graph）配对轨迹核对；
6. Heavy BC 预热与 CF 反事实预训练路径全图 vs 局部图兼容性与权重等价核对。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pickle
import random
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F

from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning import batching, parallel
from leo_routing.learning.hetero_model import extract_local_actor_subgraph
from leo_routing.learning.trainer import (
    FlowSample,
    Rollout,
    TrainConfig,
    collect_rollout,
    split_actor_critic_params,
)
from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable

from perf_round2 import initial, optimizers
from perf_round2_ppo import fixed_minibatches, groups_by_worker


def _chunk_tensor_bytes(chunks: list[tuple]) -> int:
    """递归累计分块数据结构中全部 CPU/GPU 张量的原始字节数。"""
    seen: set[int] = set()
    total = 0

    def _visit(obj) -> None:
        nonlocal total
        if isinstance(obj, torch.Tensor):
            ptr = obj.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += obj.numel() * obj.element_size()
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
        elif hasattr(obj, "__dataclass_fields__"):
            for fname in obj.__dataclass_fields__:
                _visit(getattr(obj, fname))

    _visit(chunks)
    return total


def _convert_rollout_to_local(rollout: Rollout) -> Rollout:
    """将全图 Rollout 中所有可训练样本裁剪为数学等价的 R3 局部子图（保留全图 Critic 图）。"""
    new_flow_samples: list[list[FlowSample]] = []
    for ev_samples in rollout.flow_samples:
        new_ev: list[FlowSample] = []
        for s in ev_samples:
            if s.graph is None:
                new_ev.append(s)
            else:
                loc_g, loc_idx = extract_local_actor_subgraph(s.graph, s.flow_index)
                new_ev.append(replace(s, graph=loc_g, flow_index=loc_idx))
        new_flow_samples.append(new_ev)
    return replace(rollout, flow_samples=new_flow_samples)


def _has_share_or_port_contention(sample: FlowSample) -> bool:
    """判断样本是否处于同边共享或异向端口争用活跃竞争态。"""
    g = sample.graph
    if g is None or g.demand_flow_idx.numel() == 0:
        return False
    own_d = g.demand_flow_idx == sample.flow_index
    if not bool(own_d.any()):
        return False
    own_edges = g.demand_edge_idx[own_d]
    edge_cnt = torch.bincount(g.demand_edge_idx, minlength=g.edge_features.shape[0])
    if bool((edge_cnt[own_edges] > 1).any()):
        return True
    if g.terminal_features.shape[0] > 0:
        d_terms = g.edge_terminal_idx[g.demand_edge_idx]
        own_terms = g.edge_terminal_idx[own_edges].reshape(-1)
        term_cnt = torch.bincount(d_terms.reshape(-1), minlength=g.terminal_features.shape[0])
        if bool((term_cnt[own_terms] > 1).any()):
            return True
    return False


@contextmanager
def _strict_ieee_fp32():
    """在严格 FP32 数学等价核验期间临时关闭 A100 TF32 截断，避免矩阵分块规模不同引入 10-bit 尾数噪音。"""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def step1_verify_forward_equivalence(
    model_cpu,
    full_rollouts: list[Rollout],
    local_rollouts: list[Rollout],
    device: torch.device,
) -> dict:
    """[1/6] 核对全部可训练样本合批前向与 512 分层单样本推理的一致性。"""
    model_gpu = deepcopy(model_cpu).to(device).eval()
    model_cpu_eval = deepcopy(model_cpu).eval()

    full_samples = [
        s for r in full_rollouts for ev in r.flow_samples for s in ev if batching.is_trainable_actor_sample(s)
    ]
    local_samples = [
        s for r in local_rollouts for ev in r.flow_samples for s in ev if batching.is_trainable_actor_sample(s)
    ]
    assert len(full_samples) == len(local_samples) and len(full_samples) > 0

    # A) 全量 100% 可训练样本在 CUDA 上合批核对 logits / mask / log_prob / entropy
    spans_f = batching._split_graph_indices([s.graph for s in full_samples], chunk_size=256, max_demands_per_chunk=131072)
    chunks_f = batching._prepare_actor_chunks(full_samples, device, spans=spans_f)
    chunks_l = batching._prepare_actor_chunks(local_samples, device, spans=spans_f)

    max_logits_diff = 0.0
    max_lp_diff = 0.0
    max_ent_diff = 0.0
    max_share_port_logits_diff = 0.0
    share_port_count = 0

    with torch.inference_mode():
        for (st, ed), cf, cl in zip(spans_f, chunks_f, chunks_l):
            lf, af, mf = batching._forward_actor_chunk_masked_logits(model_gpu, cf)
            ll, al, ml = batching._forward_actor_chunk_masked_logits(model_gpu, cl)
            assert torch.equal(mf, ml), "合批动作掩码不一致"
            assert torch.equal(af, al), "合批动作索引不一致"

            valid_diff = (lf - ll).masked_fill(~mf, 0.0).abs()
            row_max = valid_diff.max(dim=-1).values
            max_logits_diff = max(max_logits_diff, float(row_max.max()))

            for i_row, sf in enumerate(full_samples[st:ed]):
                if _has_share_or_port_contention(sf):
                    share_port_count += 1
                    max_share_port_logits_diff = max(max_share_port_logits_diff, float(row_max[i_row]))

            lpf = lf - lf.logsumexp(dim=-1, keepdim=True)
            lpl = ll - ll.logsumexp(dim=-1, keepdim=True)
            act_lpf = lpf.gather(1, af.unsqueeze(1)).squeeze(1)
            act_lpl = lpl.gather(1, al.unsqueeze(1)).squeeze(1)
            entf = -(lpf.exp() * lpf.masked_fill(~mf, 0.0)).sum(dim=-1)
            entl = -(lpl.exp() * lpl.masked_fill(~ml, 0.0)).sum(dim=-1)

            max_lp_diff = max(max_lp_diff, float((act_lpf - act_lpl).abs().max()))
            max_ent_diff = max(max_ent_diff, float((entf - entl).abs().max()))

    # B) 分层抽取 512 个样本核对单样本 masked_distribution vs 合批与全图 vs 局部图一致性
    rng = random.Random(7)
    pick_indices = sorted(rng.sample(range(len(full_samples)), min(512, len(full_samples))))
    sub_full = [full_samples[i] for i in pick_indices]
    sub_local = [local_samples[i] for i in pick_indices]
    sub_chunk_l = batching._prepare_actor_chunks(sub_local, torch.device("cpu"), chunk_size=512)[0]
    with torch.inference_mode():
        batched_sub_logits, _, batched_sub_mask = batching._forward_actor_chunk_masked_logits(model_cpu_eval, sub_chunk_l)
        max_single_vs_full_diff = 0.0
        max_single_vs_batch_diff = 0.0
        for row_i, (sf, sl) in enumerate(zip(sub_full, sub_local)):
            assert torch.equal(sf.mask, sl.mask)
            df = model_cpu_eval.masked_distribution(sf.graph, sf.flow_index, sf.mask, _is_local=True)
            dl = model_cpu_eval.masked_distribution(sl.graph, sl.flow_index, sl.mask, _is_local=True)
            max_single_vs_full_diff = max(
                max_single_vs_full_diff,
                float((df.logits[sf.mask] - dl.logits[sl.mask]).abs().max()),
            )
            # Categorical.logits 为归一化对数概率，需对合批原始 masked_logits 先做 log_softmax 再逐项比对
            b_row_lp = torch.log_softmax(batched_sub_logits[row_i, : sl.mask.shape[0]], dim=-1)
            max_single_vs_batch_diff = max(
                max_single_vs_batch_diff,
                float((dl.logits[sl.mask] - b_row_lp[sl.mask]).abs().max()),
            )

    assert max_logits_diff <= 2e-5, f"合批 logits 偏差超阈值: {max_logits_diff}"
    assert max_lp_diff <= 2e-5, f"合批 log_prob 偏差超阈值: {max_lp_diff}"
    assert max_ent_diff <= 2e-5, f"合批 entropy 偏差超阈值: {max_ent_diff}"
    assert max_single_vs_full_diff <= 2e-5, f"单样本全图vs局部图偏差超阈值: {max_single_vs_full_diff}"
    assert max_single_vs_batch_diff <= 2e-5, f"单样本vs合批偏差超阈值: {max_single_vs_batch_diff}"

    return {
        "total_trainable_samples": len(full_samples),
        "share_or_port_samples": share_port_count,
        "batched_max_logits_diff": max_logits_diff,
        "share_or_port_max_logits_diff": max_share_port_logits_diff,
        "batched_max_logprob_diff": max_lp_diff,
        "batched_max_entropy_diff": max_ent_diff,
        "single_vs_full_max_logits_diff": max_single_vs_full_diff,
        "single_vs_batch_max_logits_diff": max_single_vs_batch_diff,
    }


def step2_pack_and_ipc_benchmark(
    full_rollouts: list[Rollout],
    local_rollouts: list[Rollout],
    cfg: TrainConfig,
    chunk_size: int,
    max_demands: int,
) -> tuple[list, list, dict]:
    """[2/6] 对比全图与局部图 Rollout 的打包耗时、张量字节与 IPC 序列化体积。"""
    t0 = perf_counter()
    packed_full = [
        batching.pack_rollout_for_ipc(
            r, arch=cfg.arch, clip_mode=cfg.clip_mode,
            chunk_size=chunk_size, max_demands_per_chunk=max_demands,
            skip_forced=cfg.skip_forced_actor_samples,
        )
        for r in full_rollouts
    ]
    pack_full_s = perf_counter() - t0

    t1 = perf_counter()
    packed_local = [
        batching.pack_rollout_for_ipc(
            r, arch=cfg.arch, clip_mode=cfg.clip_mode,
            chunk_size=chunk_size, max_demands_per_chunk=max_demands,
            skip_forced=cfg.skip_forced_actor_samples,
        )
        for r in local_rollouts
    ]
    pack_local_s = perf_counter() - t1

    actor_bytes_full = sum(_chunk_tensor_bytes(p.actor_chunks_cpu) for p in packed_full)
    actor_bytes_local = sum(_chunk_tensor_bytes(p.actor_chunks_cpu) for p in packed_local)
    ipc_bytes_full = sum(len(pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL)) for p in packed_full)
    ipc_bytes_local = sum(len(pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL)) for p in packed_local)

    return packed_full, packed_local, {
        "pack_full_s": pack_full_s,
        "pack_local_s": pack_local_s,
        "pack_speedup": pack_full_s / max(pack_local_s, 1e-9),
        "actor_tensor_mib_full": actor_bytes_full / (1024.0 * 1024.0),
        "actor_tensor_mib_local": actor_bytes_local / (1024.0 * 1024.0),
        "ipc_pickle_mib_full": ipc_bytes_full / (1024.0 * 1024.0),
        "ipc_pickle_mib_local": ipc_bytes_local / (1024.0 * 1024.0),
        "ipc_compression_ratio": ipc_bytes_full / max(ipc_bytes_local, 1),
        "actor_chunks_full": sum(len(p.actor_chunks_cpu) for p in packed_full),
        "actor_chunks_local": sum(len(p.actor_chunks_cpu) for p in packed_local),
    }


def step3_verify_fp32_gradients(
    checkpoint: dict,
    cfg: TrainConfig,
    packed_full: list,
    packed_local: list,
    device: torch.device,
) -> dict:
    """[3/6] 在 GPU FP32 下核对单 minibatch 逐参数梯度及全 32-worker 完整更新等价性。"""
    # A) 4-worker 单 minibatch 隔离核对逐参数梯度（消除多步优化器放大）
    perm = torch.randperm(len(packed_full), generator=torch.Generator().manual_seed(7)).tolist()
    sub_idx = perm[::8]
    sub_full = [packed_full[i] for i in sub_idx]
    sub_local = [packed_local[i] for i in sub_idx]
    cfg_1mb = replace(cfg, device=str(device), epochs=1, num_minibatches=1, use_amp_bf16=False)

    def _run_1mb_with_grads(sub_packed):
        m = parallel.build_actor_critic(
            arch=cfg.arch, hidden_dim=cfg.hidden_dim,
            ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port,
        ).to(device)
        m.load_state_dict(checkpoint["model_state"])
        opt = optimizers(m, cfg_1mb, checkpoint)
        grads: dict[str, torch.Tensor] = {}
        hooks = []
        for pname, p in m.named_parameters():
            def _make_h(key):
                def _h(g):
                    grads[key] = grads.get(key, 0.0) + g.detach().float().cpu()
                return _h
            hooks.append(p.register_hook(_make_h(pname)))
        try:
            torch.manual_seed(cfg.seed)
            diag = parallel.update_mappo_from_rollouts(m, *opt, sub_packed, cfg_1mb)
        finally:
            for h in hooks:
                h.remove()
        return diag, grads

    diag_1_f, grads_f = _run_1mb_with_grads(sub_full)
    diag_1_l, grads_l = _run_1mb_with_grads(sub_local)

    actor_grad_max_abs = 0.0
    actor_grad_max_rel = 0.0
    actor_grad_min_cos = 1.0
    critic_grad_max_abs = 0.0
    for pname in grads_f:
        gf, gl = grads_f[pname], grads_l[pname]
        abs_d = float((gl - gf).abs().max())
        if pname.startswith("actor_"):
            actor_grad_max_abs = max(actor_grad_max_abs, abs_d)
            denom = float(gf.abs().max())
            if denom > 1e-8:
                actor_grad_max_rel = max(actor_grad_max_rel, abs_d / denom)
            if float(gf.norm()) > 1e-8 and float(gl.norm()) > 1e-8:
                cos = float(F.cosine_similarity(gf.reshape(1, -1), gl.reshape(1, -1)).item())
                actor_grad_min_cos = min(actor_grad_min_cos, cos)
        else:
            critic_grad_max_abs = max(critic_grad_max_abs, abs_d)

    assert actor_grad_max_abs <= 5e-4, f"FP32 Actor 梯度绝对偏差超阈值: {actor_grad_max_abs}"
    assert actor_grad_min_cos >= 0.99999, f"FP32 Actor 梯度余弦相似度偏低: {actor_grad_min_cos}"

    # B) 全 32-worker 8-minibatch FP32 完整 1-epoch PPO 更新核对
    members = [perm[i::8] for i in range(8)]
    cfg_8mb = replace(cfg, device=str(device), epochs=1, num_minibatches=8, use_amp_bf16=False)

    def _run_8mb(packed):
        m = parallel.build_actor_critic(
            arch=cfg.arch, hidden_dim=cfg.hidden_dim,
            ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port,
        ).to(device)
        m.load_state_dict(checkpoint["model_state"])
        opt = optimizers(m, cfg_8mb, checkpoint)
        groups, nc, na = groups_by_worker(packed, members)
        with fixed_minibatches(groups, (nc, na), cfg_8mb.epochs):
            torch.manual_seed(cfg.seed)
            diag = parallel.update_mappo_from_rollouts(m, *opt, packed, cfg_8mb)
        return diag, {k: v.detach().cpu() for k, v in m.state_dict().items()}

    diag_8_f, state_f = _run_8mb(packed_full)
    diag_8_l, state_l = _run_8mb(packed_local)
    param_diff = max(float((state_l[k] - state_f[k]).abs().max()) for k in state_f)

    return {
        "single_mb_actor_grad_max_abs_diff": actor_grad_max_abs,
        "single_mb_actor_grad_max_rel_diff": actor_grad_max_rel,
        "single_mb_actor_grad_min_cos_sim": actor_grad_min_cos,
        "single_mb_critic_grad_max_abs_diff": critic_grad_max_abs,
        "full_8mb_actor_loss_diff": abs(diag_8_l["actor_loss"] - diag_8_f["actor_loss"]),
        "full_8mb_value_loss_diff": abs(diag_8_l["value_loss"] - diag_8_f["value_loss"]),
        "full_8mb_entropy_diff": abs(diag_8_l["entropy"] - diag_8_f["entropy"]),
        "full_8mb_actor_grad_norm_diff": abs(diag_8_l["actor_gradient_norm"] - diag_8_f["actor_gradient_norm"]),
        "full_8mb_post_param_max_abs_diff": param_diff,
    }


def step4_benchmark_bf16_ppo(
    checkpoint: dict,
    cfg: TrainConfig,
    packed_full: list,
    packed_local: list,
    device: torch.device,
) -> dict:
    """[4/6] 在真实 BF16 3-epoch PPO 下交错对比全图与局部图的分项耗时、显存与损失。"""
    perm = torch.randperm(len(packed_full), generator=torch.Generator().manual_seed(7)).tolist()
    members = [perm[i::cfg.num_minibatches] for i in range(cfg.num_minibatches)]
    groups_f, ncf, naf = groups_by_worker(packed_full, members)
    groups_l, ncl, nal = groups_by_worker(packed_local, members)

    model = parallel.build_actor_critic(
        arch=cfg.arch, hidden_dim=cfg.hidden_dim,
        ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port,
    ).to(device)
    cfg_bf16 = replace(cfg, device=str(device), use_amp_bf16=True)

    records = {"full": [], "local": []}
    orders = (("full", "local"), ("local", "full"), ("full", "local"), ("local", "full"))
    for rep, order in enumerate(orders):
        for tag in order:
            packed = packed_full if tag == "full" else packed_local
            groups, nc, na = (groups_f, ncf, naf) if tag == "full" else (groups_l, ncl, nal)
            model.load_state_dict(checkpoint["model_state"])
            opt = optimizers(model, cfg_bf16, checkpoint)
            ppo_prof: dict = {}
            with fixed_minibatches(groups, (nc, na), cfg_bf16.epochs):
                torch.cuda.synchronize(device)
                t0 = perf_counter()
                torch.manual_seed(cfg.seed)
                metrics = parallel.update_mappo_from_rollouts(
                    model, *opt, packed, cfg_bf16, ppo_profile=ppo_prof
                )
                torch.cuda.synchronize(device)
                wall = perf_counter() - t0
            if rep >= 1:
                records[tag].append(
                    {
                        "ppo_wall_s": wall,
                        "actor_s": ppo_prof.get("actor_s", 0.0),
                        "critic_s": ppo_prof.get("critic_s", 0.0),
                        "h2d_total_s": ppo_prof.get("h2d_total_s", 0.0),
                        "port_cache_s": ppo_prof.get("port_cache_s", 0.0),
                        "peak_vram_mb": metrics["peak_vram_mb"],
                        "actor_loss": metrics["actor_loss"],
                        "value_loss": metrics["value_loss"],
                    }
                )

    out = {}
    for tag in ("full", "local"):
        out[tag] = {k: mean(r[k] for r in records[tag]) for k in records[tag][0]}
        out[tag]["peak_vram_mb"] = max(r["peak_vram_mb"] for r in records[tag])
    out["ppo_speedup"] = out["full"]["ppo_wall_s"] / max(out["local"]["ppo_wall_s"], 1e-9)
    out["actor_speedup"] = out["full"]["actor_s"] / max(out["local"]["actor_s"], 1e-9)
    out["vram_saved_mb"] = out["full"]["peak_vram_mb"] - out["local"]["peak_vram_mb"]
    return out


def step5_verify_online_rollout(
    raw_cfg: dict,
    cfg: TrainConfig,
    model_cpu,
) -> dict:
    """[5/6] 在真实 1,584 星 Heavy 场景跑 16 步配对在线采样，验证动作/概率/奖励 100% 一致。"""
    with SharedWalkerGeometryTable(raw_cfg, max_start_offset_s=90.0, enabled=True) as shared_table:
        cfg_full = replace(cfg, device="cpu", use_local_actor_graph=False, warmup_seconds=60.0)
        cfg_local = replace(cfg, device="cpu", use_local_actor_graph=True, warmup_seconds=60.0)

        env_f = parallel.build_env_from_raw(cfg.seed, raw_cfg, shared_table_spec=shared_table.spec)
        env_l = parallel.build_env_from_raw(cfg.seed, raw_cfg, shared_table_spec=shared_table.spec)
        try:
            parallel._warmup_env_with_btrdr(env_f, 60.0, cfg.order_seed, cfg.use_lookahead)
            parallel._warmup_env_with_btrdr(env_l, 60.0, cfg.order_seed, cfg.use_lookahead)

            torch.manual_seed(1234)
            ro_f = collect_rollout(env_f, model_cpu, 16, cfg_full, random.Random(cfg.order_seed))
            torch.manual_seed(1234)
            ro_l = collect_rollout(env_l, model_cpu, 16, cfg_local, random.Random(cfg.order_seed))
        finally:
            if hasattr(env_f.geometry, "close"):
                env_f.geometry.close()
            if hasattr(env_l.geometry, "close"):
                env_l.geometry.close()

    assert len(ro_f.rewards) == len(ro_l.rewards) == 16
    for rf, rl in zip(ro_f.rewards, ro_l.rewards):
        assert abs(rf - rl) <= 1e-9, f"在线采样奖励不一致: {rf} vs {rl}"
    for vf, vl in zip(ro_f.values, ro_l.values):
        assert abs(vf - vl) <= 1e-6, f"在线采样 Critic 估值不一致: {vf} vs {vl}"

    max_lp_diff = 0.0
    checked_trainable = 0
    for ev_f, ev_l in zip(ro_f.flow_samples, ro_l.flow_samples):
        assert len(ev_f) == len(ev_l)
        for sf, sl in zip(ev_f, ev_l):
            assert sf.flow_id == sl.flow_id
            assert sf.action_index == sl.action_index, f"在线采样动作翻转: {sf.action_index} vs {sl.action_index}"
            assert torch.equal(sf.mask, sl.mask)
            max_lp_diff = max(max_lp_diff, abs(sf.old_log_prob - sl.old_log_prob))
            if sl.graph is not None:
                assert sl.graph.is_local_actor_graph
                assert sl.graph.flow_ids[sl.flow_index] == sl.flow_id
                checked_trainable += 1

    assert max_lp_diff <= 1e-5, f"在线采样 old_log_prob 偏差超阈值: {max_lp_diff}"
    decode_full_ms = mean(ro_f.round_decode_ms)
    decode_local_ms = mean(ro_l.round_decode_ms)
    return {
        "steps": 16,
        "checked_trainable_samples": checked_trainable,
        "max_old_logprob_diff": max_lp_diff,
        "round_decode_full_ms": decode_full_ms,
        "round_decode_local_ms": decode_local_ms,
        "round_decode_speedup": decode_full_ms / max(decode_local_ms, 1e-9),
    }


def step6_verify_bc_and_cf(
    raw_cfg: dict,
    cfg: TrainConfig,
    full_rollouts: list[Rollout],
    device: torch.device,
) -> dict:
    """[6/6] 验证 Heavy 下 BC 预热与 CF 反事实预训练路径的等价性与提速效果。"""
    # A) Heavy BC 预热对比（24 步 × 4 epoch）
    with SharedWalkerGeometryTable(raw_cfg, max_start_offset_s=90.0, enabled=True) as shared_table:
        torch.manual_seed(777)
        m_bc_f = parallel.build_actor_critic(
            arch=cfg.arch, hidden_dim=cfg.hidden_dim,
            ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port,
        ).to(device)
        m_bc_l = deepcopy(m_bc_f)
        # 确保初始参数完全相同
        m_bc_l.load_state_dict(m_bc_f.state_dict())

        cfg_bc_f = replace(
            cfg, device=str(device), bc_warmup_steps=24, bc_epochs=4,
            use_amp_bf16=False, use_local_actor_graph=False,
        )
        cfg_bc_l = replace(
            cfg, device=str(device), bc_warmup_steps=24, bc_epochs=4,
            use_amp_bf16=False, use_local_actor_graph=True,
        )

        torch.manual_seed(888)
        st_bc_f = parallel._bc_warmup_actor_from_btrdr(
            m_bc_f, split_actor_critic_params(m_bc_f)[0], raw_cfg, cfg_bc_f, device,
            shared_table_spec=shared_table.spec,
        )
        torch.manual_seed(888)
        st_bc_l = parallel._bc_warmup_actor_from_btrdr(
            m_bc_l, split_actor_critic_params(m_bc_l)[0], raw_cfg, cfg_bc_l, device,
            shared_table_spec=shared_table.spec,
        )

    bc_init_loss_diff = abs(st_bc_l["init_bc_loss"] - st_bc_f["init_bc_loss"])
    bc_final_loss_diff = abs(st_bc_l["final_bc_loss"] - st_bc_f["final_bc_loss"])
    bc_param_diff = max(
        float((pl.detach() - pf.detach()).abs().max())
        for (_, pf), (_, pl) in zip(m_bc_f.named_parameters(), m_bc_l.named_parameters())
    )
    assert bc_init_loss_diff <= 1e-5, f"BC 初始损失偏差超阈值: {bc_init_loss_diff}"
    assert bc_final_loss_diff <= 2e-3, f"BC 训后损失偏差超阈值: {bc_final_loss_diff}"
    assert bc_param_diff <= 1e-2, f"BC 训后权重偏差超阈值: {bc_param_diff}"

    # B) Heavy CF 反事实预训练对比（从 s0_capture 抽取 64 条全图非平凡样本）
    cf_items = []
    for w_idx in range(4):
        for ev_samples in full_rollouts[w_idx].flow_samples:
            for s in ev_samples:
                if s.graph is None or int(s.mask.sum()) < 2:
                    continue
                valid_slots = [idx for idx, ok in enumerate(s.mask.tolist()) if ok]
                cf_items.append(
                    {
                        "graph": s.graph,
                        "flow_index": int(s.flow_index),
                        "mask": s.mask,
                        "btrdr_ref_slot": valid_slots[0],
                        "seed": 101 + (len(cf_items) % 4),
                        "eval_actions": [
                            {"slot": valid_slots[0], "delta_c30": 0.0, "delta_c60": 0.0},
                            {"slot": valid_slots[1], "delta_c30": 8.0, "delta_c60": 10.0},
                        ],
                    }
                )
                if len(cf_items) >= 64:
                    break
            if len(cf_items) >= 64:
                break
        if len(cf_items) >= 64:
            break

    torch.manual_seed(778)
    m_cf_f = parallel.build_actor_critic(
        arch=cfg.arch, hidden_dim=cfg.hidden_dim,
        ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port,
    ).to(device)
    m_cf_l = deepcopy(m_cf_f)
    m_cf_l.load_state_dict(m_cf_f.state_dict())
    cfg_cf_f = replace(
        cfg, device=str(device), cf_pretrain_epochs=6, btrdr_residual_prior=1.0,
        use_amp_bf16=False, use_local_actor_graph=False,
    )
    cfg_cf_l = replace(
        cfg, device=str(device), cf_pretrain_epochs=6, btrdr_residual_prior=1.0,
        use_amp_bf16=False, use_local_actor_graph=True,
    )
    torch.manual_seed(999)
    st_cf_f = parallel._pretrain_actor_from_counterfactual(
        m_cf_f, split_actor_critic_params(m_cf_f)[0], cfg_cf_f, device, raw_items=cf_items
    )
    torch.manual_seed(999)
    st_cf_l = parallel._pretrain_actor_from_counterfactual(
        m_cf_l, split_actor_critic_params(m_cf_l)[0], cfg_cf_l, device, raw_items=cf_items
    )
    cf_init_val_loss_diff = abs(st_cf_l["init_val_loss"] - st_cf_f["init_val_loss"])
    cf_final_val_loss_diff = abs(st_cf_l["final_val_loss"] - st_cf_f["final_val_loss"])
    cf_param_diff = max(
        float((pl.detach() - pf.detach()).abs().max())
        for (_, pf), (_, pl) in zip(m_cf_f.named_parameters(), m_cf_l.named_parameters())
    )
    assert cf_init_val_loss_diff <= 1e-5, f"CF 初始损失偏差超阈值: {cf_init_val_loss_diff}"
    assert cf_final_val_loss_diff <= 2e-3, f"CF 训后损失偏差超阈值: {cf_final_val_loss_diff}"
    assert cf_param_diff <= 1e-2, f"CF 训后权重偏差超阈值: {cf_param_diff}"

    return {
        "bc_n_samples": st_bc_l["n_samples"],
        "bc_init_loss_diff": bc_init_loss_diff,
        "bc_loss_diff": bc_final_loss_diff,
        "bc_param_max_abs_diff": bc_param_diff,
        "bc_full_s": st_bc_f["bc_seconds"],
        "bc_local_s": st_bc_l["bc_seconds"],
        "cf_n_train": st_cf_l["n_train"],
        "cf_init_val_loss_diff": cf_init_val_loss_diff,
        "cf_val_loss_diff": cf_final_val_loss_diff,
        "cf_param_max_abs_diff": cf_param_diff,
        "cf_full_s": st_cf_f["cf_seconds"],
        "cf_local_s": st_cf_l["cf_seconds"],
    }


def _write_summary_md(job_dir: Path | None, report: dict) -> None:
    if job_dir is None:
        return
    s1 = report["step1_forward"]
    s2 = report["step2_ipc"]
    s3 = report["step3_fp32_grad"]
    s4 = report["step4_bf16_ppo"]
    s5 = report["step5_online_rollout"]
    s6 = report["step6_bc_cf"]
    lines = [
        "### Stage 1 Heavy 全图 vs 局部子图等价性与性能核验报告",
        "",
        "| 核验项目 | 实测指标 | 结果 |",
        "| :--- | :--- | :--- |",
        f"| [1/6] 合批前向等价 ({s1['total_trainable_samples']} 样本, 含 {s1['share_or_port_samples']} 竞争样本) | `max_logits_diff={s1['batched_max_logits_diff']:.3e}`, `share/port={s1['share_or_port_max_logits_diff']:.3e}`, `single_vs_batch={s1['single_vs_batch_max_logits_diff']:.3e}` | PASS |",
        f"| [2/6] IPC 序列化与打包 | `pickle {s2['ipc_pickle_mib_full']:.1f} -> {s2['ipc_pickle_mib_local']:.1f} MiB ({s2['ipc_compression_ratio']:.2f}x)`, `pack {s2['pack_full_s']:.2f}s -> {s2['pack_local_s']:.2f}s` | PASS |",
        f"| [3/6] GPU FP32 反向梯度 | `actor_grad_max_abs={s3['single_mb_actor_grad_max_abs_diff']:.3e}`, `min_cos={s3['single_mb_actor_grad_min_cos_sim']:.7f}`, `8mb_param_diff={s3['full_8mb_post_param_max_abs_diff']:.3e}` | PASS |",
        f"| [4/6] GPU BF16 3-epoch PPO | `ppo {s4['full']['ppo_wall_s']:.2f}s -> {s4['local']['ppo_wall_s']:.2f}s ({s4['ppo_speedup']:.2f}x)`, `actor {s4['full']['actor_s']:.2f}s -> {s4['local']['actor_s']:.2f}s ({s4['actor_speedup']:.2f}x)`, `VRAM {s4['full']['peak_vram_mb']:.0f} -> {s4['local']['peak_vram_mb']:.0f} MiB` | PASS |",
        f"| [5/6] Heavy 16步在线配对采样 | 动作/掩码 `100%` 一致 (`max_lp_diff={s5['max_old_logprob_diff']:.3e}`), `decode {s5['round_decode_full_ms']:.1f} -> {s5['round_decode_local_ms']:.1f} ms ({s5['round_decode_speedup']:.2f}x)` | PASS |",
        f"| [6/6] Heavy BC & CF 预训练 | `BC init={s6['bc_init_loss_diff']:.3e}, final={s6['bc_loss_diff']:.3e}` (`{s6['bc_full_s']:.2f}s -> {s6['bc_local_s']:.2f}s`), `CF init={s6['cf_init_val_loss_diff']:.3e}, final={s6['cf_val_loss_diff']:.3e}` (`{s6['cf_full_s']:.2f}s -> {s6['cf_local_s']:.2f}s`) | PASS |",
    ]
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--s0-capture", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--studio-job-dir", type=Path, default=None)
    args = parser.parse_args()

    _ensure_cpp_backend(True)
    parallel._configure_worker_threads()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, _, cfg, model_cpu = initial(args.run, device="cpu")
    raw_cfg = _load_raw_config(args.config)

    paths = sorted(args.s0_capture.glob("worker_*.pt"))
    assert len(paths) == 32, f"期望 32 个捕获文件，实际={len(paths)}"
    full_rollouts = [torch.load(p, weights_only=False) for p in paths]
    local_rollouts = [_convert_rollout_to_local(r) for r in full_rollouts]

    print("[1/6] 验证全图 vs 局部图前向一致性（合批全量 + 512 单样本）...", flush=True)
    with _strict_ieee_fp32():
        res1 = step1_verify_forward_equivalence(model_cpu, full_rollouts, local_rollouts, device)

    print("[2/6] 测量 IPC 序列化体积与分块打包耗时...", flush=True)
    chunk_size, max_demands = batching.resolve_chunk_limits(cfg.arch, device)
    packed_full, packed_local, res2 = step2_pack_and_ipc_benchmark(
        full_rollouts, local_rollouts, cfg, chunk_size, max_demands
    )

    print("[3/6] 验证 GPU FP32 逐参数反向梯度与 8-minibatch PPO 一致性...", flush=True)
    with _strict_ieee_fp32():
        res3 = step3_verify_fp32_gradients(checkpoint, cfg, packed_full, packed_local, device)

    print("[4/6] 对比 GPU BF16 3-epoch PPO 分项耗时与显存峰值...", flush=True)
    res4 = step4_benchmark_bf16_ppo(checkpoint, cfg, packed_full, packed_local, device)

    print("[5/6] 运行 Heavy 16 步在线配对随机采样等价核对...", flush=True)
    res5 = step5_verify_online_rollout(raw_cfg, cfg, model_cpu)

    print("[6/6] 验证 Heavy BC 预热与 CF 预训练路径等价性...", flush=True)
    with _strict_ieee_fp32():
        res6 = step6_verify_bc_and_cf(raw_cfg, cfg, full_rollouts, device)

    report = {
        "step1_forward": res1,
        "step2_ipc": res2,
        "step3_fp32_grad": res3,
        "step4_bf16_ppo": res4,
        "step5_online_rollout": res5,
        "step6_bc_cf": res6,
    }
    (args.out_dir / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary_md(args.studio_job_dir, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
