"""P0-3 流级加性竞争感知 Critic 读出梯度审计与估值对比验证脚本。

在完全冻结 P0-1 异构图特征与 P0-2 Actor 结构（仅切换 enable_critic_comp_readout）的前提下，
使用相同隐藏层宽度（hidden_dim=64）与 3 个初始化种子（7, 19, 43），配对对比：
- C0_legacy_critic:    enable_critic_comp_readout=False（仅消费早期 c_flow 与原始边 c_edge 均值）
- C1_p03_comp_critic:  enable_critic_comp_readout=True （接入流级加性自身价值 + 竞争后路径/需求上下文读出）

覆盖四组核心验证实验：
- 实验 1：Critic 逐模块梯度审计（验证 Critic 编码器后段 12 个模块梯度从 4/12 打通至 12/12）
- 实验 2：同节点/路径/边特征、仅端口竞争拓扑不同的估值分辨与竞争附加代价拟合（3 种子）
- 实验 3：真实高并发 1584 星 Heavy 场景（configs/v12_phase3_mega_heavy.json）固定 15s 物理时间窗
          连续时间回报留出泛化拟合（24 训练种子×8 步 / 8 留出种子×12 步，交错预热去自相关，3 初始化种子，附全局 Ridge 参考上限）
- 实验 4：Heavy 1584 星稳态（60s 预热后 16 步）单图 vs 合批等价性、稳态偏置校准及耗时基准
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from copy import deepcopy
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.core.progress import make_progress
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.batching import _batched_critic_values
from leo_routing.learning.graph import (
    RoundGraphCache,
    build_hetero_graph,
    compute_endpoint_avail_ratios,
)
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import (
    build_env_from_raw,
    calibrate_critic_steady_state_bias,
)
from leo_routing.learning.trainer import split_actor_critic_params
from leo_routing.scenario.mega_constellation import SharedWalkerGeometryTable
from leo_routing.scenario.traffic import ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario


def _explained_variance(preds: list[float], targets: list[float]) -> float:
    """计算连续目标值的可解释方差比 EV = 1 - Var(y - y_hat) / Var(y)。"""
    n = len(targets)
    if n < 2:
        return 0.0
    m_y = sum(targets) / n
    var_y = sum((y - m_y) ** 2 for y in targets) / n
    if var_y <= 1e-12:
        return 0.0
    errs = [y - p for y, p in zip(targets, preds)]
    m_e = sum(errs) / n
    var_e = sum((e - m_e) ** 2 for e in errs) / n
    return float(1.0 - var_e / var_y)


# ==============================================================================
# 实验 1：Critic 逐模块梯度审计
# ==============================================================================

def _run_exp1_gradient_audit() -> dict:
    """在同时存在端口争用与同边共享的快照上审计 Critic 各模块的梯度 L2 范数。"""
    _, geom_c, traf_c, _ = make_two_flow_contention_scenario(
        parameters={"mode": "contention", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_c = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False),
        geom_c,
        traf_c,
    )
    snap_c = btrdr_candidate_snapshot(env_c.observe())
    g_c = build_hetero_graph(snap_c, allow_cancel=True, use_lookahead=True)

    _, geom_s, traf_s, _ = make_two_flow_contention_scenario(
        parameters={"mode": "share", "delta_s": 2.0, "hold_q_s": 6.0, "backup_d_s": 5.0}
    )
    env_s = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=1.0, channel_slots=4, allow_rejection=False),
        geom_s,
        traf_s,
    )
    snap_s = btrdr_candidate_snapshot(env_s.observe())
    g_s = build_hetero_graph(snap_s, allow_cancel=True, use_lookahead=True)

    enc_modules = (
        "path_init",
        "edge_init",
        "flow_pool_ext",
        "phi_f",
        "phi_z",
        "demand_pool_ext",
        "phi_d",
        "phi_s",
        "phi_c",
        "phi_r",
        "hop_pool_ext",
        "phi_p",
    )
    head_modules = (
        "critic_head",
        "critic_flow_self_head",
        "critic_path_norm",
        "critic_dem_norm",
        "critic_flow_comp_head",
    )

    report = {}
    for name, comp_on in (("C0_legacy_critic", False), ("C1_p03_comp_critic", True)):
        torch.manual_seed(7)
        model = build_actor_critic("r3_hetero", 64, enable_critic_comp_readout=comp_on)
        model.zero_grad()
        (model.value(g_c) + model.value(g_s)).backward()

        enc_norms = {}
        active_cnt = 0
        for mod_name in enc_modules:
            mod = getattr(model.critic_encoder, mod_name)
            sq = sum(float(p.grad.pow(2).sum()) for p in mod.parameters() if p.grad is not None)
            norm = math.sqrt(sq)
            enc_norms[mod_name] = norm
            if norm > 1e-8:
                active_cnt += 1

        head_norms = {}
        for h_name in head_modules:
            mod = getattr(model, h_name)
            sq = sum(float(p.grad.pow(2).sum()) for p in mod.parameters() if p.grad is not None)
            head_norms[h_name] = math.sqrt(sq)

        report[name] = {
            "active_encoder_modules": active_cnt,
            "total_encoder_modules": len(enc_modules),
            "encoder_grad_norms": enc_norms,
            "head_grad_norms": head_norms,
        }
    return report


# ==============================================================================
# 实验 2：同节点/路径/边特征、不同端口竞争拓扑的连续价值估计分辨
# ==============================================================================

def _build_exp2_pair(backup_d_s: float, *, delta_a: float = 4.0) -> tuple[dict, dict]:
    """构造节点/路径/边特征完全相同的成对快照（无端口冲突 vs 共享端口 (1,0) 冲突）。

    通过保持相同的几何拓扑，先建好争用图 `g_contend`，再复制其全部特征矩阵并将流 B 首选边
    的终端替换至完全正交空闲端口构建 `g_disjoint`：
    - 两者拥有逐元素相等的 flow_features / path_features / edge_features / demand_features / global_features；
    - 唯一差异在于 edge_terminal_idx 是否让流 A 主路与流 B 主路争用终端 (1, 0)；
    - 真实多流总等待附加代价分别为 `0.0`（无冲突）与 `min(delta_a, backup_d_s)`（有冲突）。
    """
    _, geom_c, traf_c, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "contention",
            "primary_pat_s": 2.0,
            "delta_s": delta_a,
            "hold_q_s": 8.0,
            "backup_d_s": backup_d_s,
            "repeat_interval_s": None,
        }
    )
    env_c = RoutingEnv(
        EnvConfig(event_driven=True, delta_t=60.0, channel_slots=4, lookahead=60.0, allow_rejection=False),
        geom_c,
        traf_c,
    )
    snap_c = btrdr_candidate_snapshot(env_c.observe())
    g_contend = build_hetero_graph(snap_c, allow_cancel=True, use_lookahead=True)

    # 复制全部张量并将流 B 首选物理边映射到额外空白端子，生成节点特征全同的无冲突对照图
    g_disjoint = deepcopy(g_contend)
    # 找出流 B 首选路径独有的边 (Edge(1, 0, 4, 0))：该边与流 A 主路 (1,0; 2,0) 共享终端 (1,0)
    # 若流 B 无其他终端变化，只需给 g_disjoint 扩容 1 个与旧端特征一致的新空白终端并重绑流 B 首选出边即可
    shared_term_idx = int(g_contend.edge_terminal_idx[0, 0])
    # 直接通过边末端编号定位共用同一终端但属于流 B 的边
    term_counts = torch.bincount(g_contend.edge_terminal_idx.flatten())
    contested_terms = set((term_counts > 1).nonzero(as_tuple=False).flatten().tolist())
    # 在本场景中有两条边共享同一终端：流 A 的 (1,0;2,0) 与流 B 的 (1,0;4,0)
    b_path_idxs = (g_contend.path_owner_flow == 1).nonzero(as_tuple=False).flatten().tolist()
    b_edges_set = set(
        int(g_contend.pe_edge_idx[i])
        for i in range(int(g_contend.pe_path_idx.shape[0]))
        if int(g_contend.pe_path_idx[i]) in b_path_idxs
    )
    moved_edge = None
    for e_i in sorted(b_edges_set):
        t0, t1 = int(g_contend.edge_terminal_idx[e_i, 0]), int(g_contend.edge_terminal_idx[e_i, 1])
        if t0 in contested_terms or t1 in contested_terms:
            moved_edge = (e_i, t0 if t0 in contested_terms else t1)
            break
    assert moved_edge is not None, "未能定位流 B 的端口争用边"
    e_i, old_t = moved_edge
    new_t_idx = int(g_disjoint.terminal_features.shape[0])
    g_disjoint = deepcopy(g_contend)
    g_disjoint.terminal_features = torch.cat(
        [g_disjoint.terminal_features, g_contend.terminal_features[old_t : old_t + 1].clone()],
        dim=0,
    )
    et_new = g_disjoint.edge_terminal_idx.clone()
    if int(et_new[e_i, 0]) == old_t:
        et_new[e_i, 0] = new_t_idx
    else:
        et_new[e_i, 1] = new_t_idx
    g_disjoint.edge_terminal_idx = et_new
    del shared_term_idx

    # 验证 node/path/edge/demand/global 特征逐元素严格相等
    torch.testing.assert_close(g_contend.flow_features, g_disjoint.flow_features)
    torch.testing.assert_close(g_contend.path_features, g_disjoint.path_features)
    torch.testing.assert_close(g_contend.edge_features, g_disjoint.edge_features)
    torch.testing.assert_close(g_contend.global_features, g_disjoint.global_features)

    # 连续回报目标（只对比相对总等待回报 = -(4.0 + 冲突附加代价)）
    base_wait = 4.0  # 流 A 与流 B 各自 2.0s 主路 PAT 等待
    extra = min(float(delta_a), float(backup_d_s))
    return (
        {"cond": f"disjoint_dB={backup_d_s:.1f}", "topology": "disjoint", "d_b": float(backup_d_s), "graph": g_disjoint, "target": -base_wait},
        {"cond": f"contend_dB={backup_d_s:.1f}", "topology": "contend", "d_b": float(backup_d_s), "graph": g_contend, "target": -(base_wait + extra)},
    )


def _run_exp2_topology_discrimination(seeds: tuple[int, ...] = (7, 19, 43)) -> tuple[dict, list[dict]]:
    """拟合 Critic 并评估同特征不同端口竞争拓扑的价值区分能力。"""
    train_items = [
        item
        for d_b in (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0)
        for item in _build_exp2_pair(d_b)
    ]
    test_items = [
        item
        for d_b in (0.8, 2.5, 6.0, 10.0)
        for item in _build_exp2_pair(d_b)
    ]

    summary = {}
    details_rows: list[dict] = []
    for name, comp_on in (("C0_legacy_critic", False), ("C1_p03_comp_critic", True)):
        seed_evs, seed_maes, seed_gaps = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            model = build_actor_critic("r3_hetero", 64, enable_critic_comp_readout=comp_on)
            mean_tgt = mean(it["target"] for it in train_items)
            with torch.no_grad():
                model.critic_head[-1].bias.fill_(mean_tgt)
            _, critic_params = split_actor_critic_params(model)
            opt = torch.optim.AdamW(critic_params, lr=1e-3, weight_decay=1e-4)
            rng = random.Random(seed)

            model.train()
            for _ in range(120):
                order = list(range(len(train_items)))
                rng.shuffle(order)
                batch_g = [train_items[i]["graph"] for i in order]
                batch_y = torch.tensor([train_items[i]["target"] for i in order], dtype=torch.float32)
                opt.zero_grad()
                preds = _batched_critic_values(model, batch_g, chunk_size=len(batch_g))
                loss = F.smooth_l1_loss(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 2.0)
                opt.step()

            model.eval()
            with torch.inference_mode():
                preds = _batched_critic_values(model, [it["graph"] for it in test_items], chunk_size=len(test_items)).tolist()
            targets = [it["target"] for it in test_items]
            ev = _explained_variance(preds, targets)
            mae = mean(abs(p - y) for p, y in zip(preds, targets))
            # 统计成对样本中 V(disjoint) - V(contend) 与真实差距的吻合度
            pair_gaps = []
            for idx in range(0, len(test_items), 2):
                pred_gap = preds[idx] - preds[idx + 1]
                pair_gaps.append(pred_gap)
            seed_evs.append(ev)
            seed_maes.append(mae)
            seed_gaps.append(mean(pair_gaps))
            for it, p in zip(test_items, preds):
                details_rows.append(
                    {
                        "exp": "exp2_topology",
                        "variant": name,
                        "seed": seed,
                        "cond": it["cond"],
                        "pred": p,
                        "target": it["target"],
                    }
                )
        summary[name] = {
            "n_evals": len(test_items) * len(seeds),
            "ev_mean": mean(seed_evs),
            "mae_mean": mean(seed_maes),
            "mean_pred_disjoint_minus_contend": mean(seed_gaps),
            "true_disjoint_minus_contend": mean(
                test_items[i]["target"] - test_items[i + 1]["target"]
                for i in range(0, len(test_items), 2)
            ),
        }
    return summary, details_rows


# ==============================================================================
# 实验 3：真实高并发 1584 星 Heavy 场景固定 15s 物理时间窗连续回报留出泛化拟合
# ==============================================================================

def _collect_heavy_seed_returns(args: tuple) -> list[dict]:
    """在独立子进程中采集单个 1584 星 Heavy 种子的稳态全网图与固定物理时间窗折现回报。"""
    seed, raw, shared_table_spec, warmup_s, warmup_max_events, n_steps, h_phys, beta, max_tail_events = args
    _ensure_cpp_backend(True)
    torch.set_num_threads(1)
    env = build_env_from_raw(seed, raw, shared_table_spec=shared_table_spec)
    items: list[dict] = []
    try:
        policy = BTRDRRandPolicy(order_seed=17 + seed, use_lookahead=True, max_paths=env.config.max_paths)
        snap = env.observe()
        for _ in range(warmup_max_events):
            if env.time >= warmup_s - 1e-9:
                break
            order, acts = policy.decide(env, snap)
            snap = env.step(acts, order=order, until=warmup_s).snapshot

        ep_graphs = []
        ep_rewards: list[float] = []
        ep_dts: list[float] = []
        # 主采集阶段：按步记录候选快照异构图及环境转移收益与物理时间间隔
        for _ in range(n_steps):
            cand_snap = btrdr_candidate_snapshot(
                snap,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=True,
                max_hops=env.config.max_hops,
            )
            g0 = build_hetero_graph(
                cand_snap,
                allow_cancel=True,
                use_lookahead=True,
                compact_edges=True,
                endpoint_avail_ratios=compute_endpoint_avail_ratios(cand_snap),
            )
            order, acts = policy.decide(env, cand_snap)
            res = env.step(acts, order=order)
            ep_graphs.append(g0)
            ep_rewards.append(float(res.reward))
            ep_dts.append(float(res.duration_s))
            snap = res.snapshot

        # 尾部仅用 BTRDR 推进环境补足最后一步之后的 H_phys 秒物理窗，避免冗余建图开销
        tail_t = 0.0
        for _ in range(max_tail_events):
            if tail_t >= h_phys - 1e-9:
                break
            order, acts = policy.decide(env, snap)
            res = env.step(acts, order=order)
            ep_rewards.append(float(res.reward))
            ep_dts.append(float(res.duration_s))
            tail_t += float(res.duration_s)
            snap = res.snapshot

        # 计算每步固定 H_phys=15s 物理时间窗内的连续时间折现回报 G_n^beta(H_phys)
        for t in range(n_steps):
            g_ret = 0.0
            elapsed = 0.0
            for k in range(t, len(ep_rewards)):
                dt = ep_dts[k]
                if elapsed + dt <= h_phys:
                    g_ret += math.exp(-beta * elapsed) * ep_rewards[k]
                    elapsed += dt
                else:
                    # 跨越物理时间窗边界的最后一步按剩余时间比例线性截断，消除边界截断方差
                    frac = (h_phys - elapsed) / max(dt, 1e-9)
                    g_ret += math.exp(-beta * elapsed) * ep_rewards[k] * frac
                    break
            items.append(
                {
                    "seed": seed,
                    "step": t,
                    "graph": ep_graphs[t],
                    "target": g_ret,
                }
            )
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()
    return items


def _collect_heavy_returns_parallel(
    seeds: tuple[int, ...],
    raw: dict,
    shared_table_spec,
    *,
    desc: str,
    n_steps: int = 8,
    h_phys: float = 15.0,
    beta: float = 0.01,
) -> list[dict]:
    """使用共享轨道表与 spawn 多进程池并行采集 Heavy 1584 星连续物理时间窗回报（交错预热降低轨内自相关）。"""
    tasks = [
        (sd, raw, shared_table_spec, 60.0 + (sd % 6) * 15.0, 600, n_steps, h_phys, beta, 160)
        for sd in seeds
    ]
    ctx = multiprocessing.get_context("spawn")
    max_workers = min(8, os.cpu_count() or 1, len(tasks))
    by_seed: dict[int, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool, make_progress(
        total=len(tasks), desc=desc, unit="seed"
    ) as pbar:
        futures = [pool.submit(_collect_heavy_seed_returns, t) for t in tasks]
        for fut in as_completed(futures):
            rows = fut.result()
            if rows:
                by_seed[int(rows[0]["seed"])] = rows
            pbar.update(1)
    ordered: list[dict] = []
    for sd in seeds:
        ordered.extend(by_seed.get(sd, []))
    return ordered


def _run_exp3_heavy_holdout_fit(
    raw: dict,
    shared_table_spec,
    seeds: tuple[int, ...] = (7, 19, 43),
) -> tuple[dict, list[dict]]:
    """在真实高并发 1584 星 Heavy 场景上配对评估 Critic 对未见业务种子 15s 物理回报的拟合泛化。"""
    train_data = _collect_heavy_returns_parallel(
        tuple(range(401, 425)),
        raw,
        shared_table_spec,
        desc="Exp3 Heavy训练集(24种子)",
        n_steps=8,
    )
    test_data = _collect_heavy_returns_parallel(
        tuple(range(431, 439)),
        raw,
        shared_table_spec,
        desc="Exp3 Heavy留出集(8种子)",
        n_steps=12,
    )
    train_mean = mean(d["target"] for d in train_data)
    test_targets = [d["target"] for d in test_data]
    test_mean = mean(test_targets)
    test_std = float(torch.tensor(test_targets, dtype=torch.float32).std())

    # 同步计算 10 维全局上下文特征标准化 Ridge 回归作为宏观线性参考上限
    x_tr = torch.stack([d["graph"].global_features for d in train_data])
    y_tr = torch.tensor([d["target"] for d in train_data], dtype=torch.float32)
    x_te = torch.stack([d["graph"].global_features for d in test_data])
    mu_x, sd_x = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    a_tr = torch.cat([(x_tr - mu_x) / sd_x, torch.ones(len(train_data), 1)], dim=1)
    a_te = torch.cat([(x_te - mu_x) / sd_x, torch.ones(len(test_data), 1)], dim=1)
    w_ridge = torch.linalg.solve(a_tr.T @ a_tr + 5.0 * torch.eye(a_tr.shape[1]), a_tr.T @ y_tr)
    ridge_preds = (a_te @ w_ridge).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary: dict = {
        "global_ridge_baseline": {
            "ev": _explained_variance(ridge_preds, test_targets),
            "rmse": math.sqrt(mean((p - y) ** 2 for p, y in zip(ridge_preds, test_targets))),
            "mae": mean(abs(p - y) for p, y in zip(ridge_preds, test_targets)),
        }
    }
    details_rows: list[dict] = []
    test_graphs = [d["graph"] for d in test_data]

    for name, comp_on in (("C0_legacy_critic", False), ("C1_p03_comp_critic", True)):
        seed_evs, seed_rmses, seed_maes = [], [], []
        for seed in make_progress(seeds, desc=f"Exp3 拟合 {name}", unit="seed"):
            torch.manual_seed(seed)
            model = build_actor_critic("r3_hetero", 64, enable_critic_comp_readout=comp_on).to(device)
            if not comp_on:
                # 旧版均值池化架构需使用训练集均值偏置初始化，否则常偏置收敛过慢
                with torch.no_grad():
                    model.critic_head[-1].bias.fill_(train_mean)
            _, critic_params = split_actor_critic_params(model)
            opt = torch.optim.AdamW(critic_params, lr=5e-4, weight_decay=1e-2)
            rng = random.Random(seed)

            model.train()
            for _ in range(30):
                order = list(range(len(train_data)))
                rng.shuffle(order)
                for s in range(0, len(order), 32):
                    mb = order[s : s + 32]
                    mb_g = [train_data[i]["graph"] for i in mb]
                    mb_y = torch.tensor(
                        [train_data[i]["target"] for i in mb], dtype=torch.float32, device=device
                    )
                    opt.zero_grad()
                    preds = _batched_critic_values(model, mb_g, chunk_size=32)
                    # 与真实 MAPPO (parallel.py) 保持一致的均方价值回归损失
                    loss = (preds - mb_y).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 2.0)
                    opt.step()

            model.eval()
            with torch.inference_mode():
                preds = _batched_critic_values(model, test_graphs, chunk_size=32).cpu().tolist()
            ev = _explained_variance(preds, test_targets)
            rmse = math.sqrt(mean((p - y) ** 2 for p, y in zip(preds, test_targets)))
            mae = mean(abs(p - y) for p, y in zip(preds, test_targets))
            seed_evs.append(ev)
            seed_rmses.append(rmse)
            seed_maes.append(mae)
            for d, p in zip(test_data, preds):
                details_rows.append(
                    {
                        "exp": "exp3_heavy_1584_holdout",
                        "variant": name,
                        "seed": seed,
                        "cond": f"env{d['seed']}_step{d['step']}",
                        "pred": p,
                        "target": d["target"],
                    }
                )
        summary[name] = {
            "train_samples": len(train_data),
            "test_samples": len(test_data),
            "train_return_mean": train_mean,
            "test_return_mean": test_mean,
            "test_return_std": test_std,
            "ev_mean": mean(seed_evs),
            "ev_per_seed": {str(sd): ev for sd, ev in zip(seeds, seed_evs)},
            "rmse_mean": mean(seed_rmses),
            "mae_mean": mean(seed_maes),
        }
    return summary, details_rows


# ==============================================================================
# 实验 4：Heavy 1584 星稳态单图 vs 合批等价性、稳态校准及耗时基准
# ==============================================================================

def _run_exp4_heavy_benchmark(raw: dict, shared_table_spec, steps: int = 16) -> dict:
    """在 1584 星 Heavy 稳态下验证 Critic 单图/合批一致、稳态校准一致及前后开销变化。"""
    env = build_env_from_raw(401, raw, shared_table_spec=shared_table_spec)
    try:
        policy = BTRDRRandPolicy(order_seed=17, use_lookahead=True, max_paths=env.config.max_paths)
        snap = env.observe()
        for _ in make_progress(range(300), desc="Exp4 Heavy预热60s", unit="evt"):
            if env.time >= 60.0 - 1e-9:
                break
            order, acts = policy.decide(env, snap)
            snap = env.step(acts, order=order, until=60.0).snapshot

        graphs = []
        rewards = []
        durations = []
        for _ in make_progress(range(steps), desc="Exp4 采样16步全网图", unit="step"):
            cand_snap = btrdr_candidate_snapshot(
                snap,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=True,
                max_hops=env.config.max_hops,
            )
            g0 = build_hetero_graph(
                cand_snap,
                allow_cancel=True,
                use_lookahead=True,
                compact_edges=True,
                endpoint_avail_ratios=compute_endpoint_avail_ratios(cand_snap),
            )
            graphs.append(g0)
            order, acts = policy.decide(env, cand_snap)
            res = env.step(acts, order=order)
            rewards.append(float(res.reward))
            durations.append(float(res.duration_s))
            snap = res.snapshot

        out = {}
        for name, comp_on in (("C0_legacy_critic", False), ("C1_p03_comp_critic", True)):
            torch.manual_seed(7)
            model = build_actor_critic("r3_hetero", 64, enable_critic_comp_readout=comp_on).eval()
            with torch.no_grad():
                t0 = perf_counter()
                single_vals = torch.stack([model.value(g) for g in graphs])
                t_single_ms = ((perf_counter() - t0) / len(graphs)) * 1000.0

                t1 = perf_counter()
                batch_vals = _batched_critic_values(model, graphs, chunk_size=len(graphs))
                t_batch_ms = (perf_counter() - t1) * 1000.0
                max_batch_err = float((single_vals - batch_vals).abs().max())

                from types import SimpleNamespace
                fake_rollout = SimpleNamespace(
                    rewards=rewards,
                    durations=durations,
                    values=single_vals.tolist(),
                    bootstrap_value=float(single_vals[-1]),
                )
                calibrate_critic_steady_state_bias(model, [fake_rollout], discount_rate=0.01)
                after_cal = torch.stack([model.value(g) for g in graphs])
                expected_cal = torch.tensor(fake_rollout.values, dtype=torch.float32)
                max_cal_err = float((after_cal - expected_cal).abs().max())
                max_cal_rel_err = max_cal_err / max(float(expected_cal.abs().max()), 1.0)

            out[name] = {
                "steps_measured": len(graphs),
                "mean_single_critic_ms": t_single_ms,
                "batched_16_critic_ms": t_batch_ms,
                "mean_batched_per_graph_ms": t_batch_ms / len(graphs),
                "max_batched_vs_single_err": max_batch_err,
                "max_steady_bias_shift_err": max_cal_err,
                "max_steady_bias_shift_rel_err": max_cal_rel_err,
            }
        return out
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/p0_3_critic_validation"))
    p.add_argument("--heavy-steps", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    exp1 = _run_exp1_gradient_audit()
    exp2, exp2_rows = _run_exp2_topology_discrimination()

    raw_heavy = _load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    _ensure_cpp_backend(True)
    with SharedWalkerGeometryTable(raw_heavy, enabled=True) as shared_table:
        exp3, exp3_rows = _run_exp3_heavy_holdout_fit(raw_heavy, shared_table.spec)
        exp4 = _run_exp4_heavy_benchmark(raw_heavy, shared_table.spec, steps=args.heavy_steps)

    summary = {
        "exp1_gradient_audit": exp1,
        "exp2_same_feature_topology": exp2,
        "exp3_heavy_1584_holdout_return": exp3,
        "exp4_heavy_critic": exp4,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.output / "details.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["exp", "variant", "seed", "cond", "pred", "target"])
        for r in exp2_rows + exp3_rows:
            w.writerow([r["exp"], r["variant"], r["seed"], r["cond"], f"{r['pred']:.4f}", f"{r['target']:.4f}"])
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
