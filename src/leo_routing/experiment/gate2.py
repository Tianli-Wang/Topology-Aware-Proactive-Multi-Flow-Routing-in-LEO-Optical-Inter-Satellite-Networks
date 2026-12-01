"""论文 v12 Phase 2（Gate 2）两流解析边界核验、双通路消息消融与决策翻转验收流水线。

对应大纲第 VI-D 节（TF-Verify 与 Msg-Abl）及开发检查表 Phase 2：
1. verify_tf_analytic_and_coverage：检验两流 contention 在 d ∈ {0.5, 1, 2, 3, 5, 8} s 下的
   候选入池覆盖率、-δ + min(q, d) 精确等待差解析边界、share 共享物理边单次 PAT 与双槽位占用，
   以及 handover_contention 先建后拆口径；
2. train_multi_d_branch：统一使用与评估一致的 1 s 决策时钟（delta_t = 1.0 s），跨全组 d 并行环境
   联合训练共享参数 Hetero-MAPPO（支持完整版、w/o m^port 与 w/o m^share 消融），逐环境独立计算
   连续时间 GAE 后合批执行 Actor/Critic 独立裁剪更新，并记录初态 A 先手优势分解诊断；
3. diagnose_a_first_signal：固定 A 先手，用配对随机种子分别强制 A 首步选首选与选备路，由同一冻结
   策略推进后续交互，精确测量单次到达与周期窗口下的配对条件折扣回报差 ΔG_{det-prim}(d)；
4. evaluate_flip_curve / evaluate_share_branch：测定各分支绕行概率曲线、真实累计成本与截尾计数；
5. run_gate2_verification：导出 gate2_report.json 与 flip_curve.csv，并输出 Gate 2 硬指标判定。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import csv
import json
import math
import multiprocessing
from pathlib import Path
import queue
import random
from time import perf_counter

import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot, candidate_pool_diagnostics
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, ActionKind, Edge
from leo_routing.core.progress import make_progress
from leo_routing.learning.graph import HeteroGraphInput, build_hetero_graph
from leo_routing.learning.hetero_model import HeteroFlowActorCritic, _scatter_mean
from leo_routing.learning.rollout import continuous_time_gae
from leo_routing.learning.trainer import (
    TrainConfig,
    collect_rollout,
    sample_round,
    split_actor_critic_params,
)
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario

DEFAULT_D_VALUES: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0)

_EDGE_A_PRIM = Edge(1, 0, 2, 0)
_EDGE_A_BAK = Edge(0, 1, 5, 0)
_EDGE_B_PRIM = Edge(1, 0, 4, 0)
_EDGE_B_BAK = Edge(3, 1, 6, 0)
_EDGE_OLD = Edge(0, 2, 2, 2)


def _locate_slot_indices(
    options: tuple[Action, ...], edge_prim: Edge, edge_bak: Edge
) -> tuple[int, int]:
    """定位候选动作列表中首选路径与备选路径的槽位索引。"""
    prim_idx = -1
    bak_idx = -1
    for idx, opt in enumerate(options):
        if opt.kind != ActionKind.ROUTE or not opt.path:
            continue
        if edge_prim in opt.path:
            prim_idx = idx
        elif edge_bak in opt.path:
            bak_idx = idx
    if prim_idx < 0 or bak_idx < 0:
        raise RuntimeError("BTRDR 候选池缺少预期的首选或备选路径")
    return prim_idx, bak_idx


def _classify_a_action(option: Action) -> str:
    """将流 A 的候选动作归类为 keep / prim / detour / other，供优势信号分解使用。"""
    if option.kind == ActionKind.KEEP:
        return "keep"
    if option.kind == ActionKind.ROUTE and option.path:
        if _EDGE_A_PRIM in option.path:
            return "prim"
        if _EDGE_A_BAK in option.path:
            return "detour"
    return "other"


def verify_tf_analytic_and_coverage(
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    *,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
) -> dict:
    """校验 TF-Verify 两流候选入池覆盖率、-δ+min(q,d) 精确等待差及同边共享/主动切换口径。"""
    contention_rows: list[dict] = []
    max_analytic_err = 0.0
    all_covered = True
    total_invalid = 0

    for d_val in d_values:
        cfg, geom, traf, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "contention",
                "primary_pat_s": primary_pat_s,
                "delta_s": delta_s,
                "hold_q_s": hold_q_s,
                "backup_d_s": d_val,
                "repeat_interval_s": None,
            }
        )
        # 分支 1：A 占首选，B 按 d vs q 决定走备路或等终端释放后再走首选
        env1 = RoutingEnv(cfg, geom, traf)
        snap1 = btrdr_candidate_snapshot(env1.observe(), processing_s=cfg.relay_processing_s)
        pool_diag = candidate_pool_diagnostics(snap1)
        p_a_prim = next((p for p in snap1.candidates[0] if _EDGE_A_PRIM in p), None)
        p_a_bak = next((p for p in snap1.candidates[0] if _EDGE_A_BAK in p), None)
        p_b_prim = next((p for p in snap1.candidates[1] if _EDGE_B_PRIM in p), None)
        p_b_bak = next((p for p in snap1.candidates[1] if _EDGE_B_BAK in p), None)
        covered = all(p is not None for p in (p_a_prim, p_a_bak, p_b_prim, p_b_bak))
        all_covered = all_covered and covered

        env1.step(
            {
                0: Action.route(p_a_prim),
                1: Action.route(p_b_bak) if d_val <= hold_q_s else Action.keep(),
            }
        )
        while env1.flows:
            cur = env1.observe()
            acts = {fid: Action.keep() for fid in cur.flows}
            if (
                1 in cur.flows
                and cur.flows[1].service_path is None
                and cur.flows[1].target_path is None
            ):
                if env1.preview_action(cur, 1, Action.route(p_b_prim)) is not None:
                    acts[1] = Action.route(p_b_prim)
            env1.step(acts)

        # 分支 2：A 主动绕行让路，B 占首选
        _, geom2, traf2, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "contention",
                "primary_pat_s": primary_pat_s,
                "delta_s": delta_s,
                "hold_q_s": hold_q_s,
                "backup_d_s": d_val,
                "repeat_interval_s": None,
            }
        )
        env2 = RoutingEnv(cfg, geom2, traf2)
        env2.step({0: Action.route(p_a_bak), 1: Action.route(p_b_prim)})
        while env2.flows:
            env2.step({fid: Action.keep() for fid in env2.flows})

        s1 = env1.summary()
        s2 = env2.summary()
        observed_diff = s1["waiting_flow_seconds"] - s2["waiting_flow_seconds"]
        analytic_diff = -delta_s + min(hold_q_s, d_val)
        err = abs(observed_diff - analytic_diff)
        max_analytic_err = max(max_analytic_err, err)
        total_invalid += s1["invalid"] + s2["invalid"]
        contention_rows.append(
            {
                "d_s": d_val,
                "covered": covered,
                "mean_candidates_per_flow": pool_diag["mean_candidates_per_flow"],
                "mean_distinct_node_sequences": pool_diag["mean_distinct_node_sequences"],
                "wait_a_prim_s": s1["waiting_flow_seconds"],
                "wait_a_bak_s": s2["waiting_flow_seconds"],
                "observed_wait_diff_s": observed_diff,
                "analytic_wait_diff_s": analytic_diff,
                "abs_error_s": err,
                "invalid": s1["invalid"] + s2["invalid"],
            }
        )

    # 2. 同边共享校验：A 与 B 共用关键物理边 _EDGE_A_PRIM = (1,0; 2,0)。
    # 全网除共享边外还包含 3 条零建链耗时的独立接入边，因此必须直接按共享物理边核验：
    # (a) _EDGE_A_PRIM 整个交互过程仅启动 1 次 PAT；
    # (b) 两流同轮提交后在 _EDGE_A_PRIM 上同时占用 2 个容量单位。
    cfg_s, geom_s, traf_s, _ = make_two_flow_contention_scenario(
        parameters={
            "mode": "share",
            "primary_pat_s": primary_pat_s,
            "delta_s": delta_s,
            "hold_q_s": hold_q_s,
            "backup_d_s": 5.0,
            "repeat_interval_s": None,
        }
    )
    env_s = RoutingEnv(cfg_s, geom_s, traf_s)
    snap_s = btrdr_candidate_snapshot(env_s.observe(), processing_s=cfg_s.relay_processing_s)
    p_sa = next((p for p in snap_s.candidates[0] if _EDGE_A_PRIM in p), None)
    p_sb_share = next((p for p in snap_s.candidates[1] if _EDGE_A_PRIM in p), None)
    p_sb_bak = next((p for p in snap_s.candidates[1] if _EDGE_B_BAK in p), None)
    share_covered = all(p is not None for p in (p_sa, p_sb_share, p_sb_bak))
    all_covered = all_covered and share_covered
    res_s0 = env_s.step({0: Action.route(p_sa), 1: Action.route(p_sb_share)}, order=(0, 1))
    shared_concurrent_slots = int(res_s0.snapshot.occupied_slots.get(_EDGE_A_PRIM, 0))
    while env_s.flows:
        env_s.step({fid: Action.keep() for fid in env_s.flows})
    share_sum = env_s.summary()
    shared_edge_pat_starts = int(env_s.edge_pat_starts[_EDGE_A_PRIM])
    total_invalid += share_sum["invalid"]

    # 3. 主动切换口径校验：L=4s 零中断实占 6s；L=1s 中断 1s 实占 7s
    handover_rows = []
    for old_life in (4.0, 1.0):
        cfg_h, geom_h, traf_h, res_h = make_two_flow_contention_scenario(
            parameters={
                "mode": "handover_contention",
                "primary_pat_s": primary_pat_s,
                "delta_s": delta_s,
                "hold_q_s": hold_q_s,
                "backup_d_s": 5.0,
                "old_link_lifetime_s": old_life,
                "handover_lead_s": 1.0,
                "repeat_interval_s": None,
            }
        )
        env_h = RoutingEnv(cfg_h, geom_h, traf_h)
        env_h.step({0: Action.route((_EDGE_OLD,))})
        snap_h = btrdr_candidate_snapshot(env_h.observe(), processing_s=cfg_h.relay_processing_s)
        p_ha = next((p for p in snap_h.candidates[0] if _EDGE_A_PRIM in p), None)
        p_hb = next((p for p in snap_h.candidates[1] if _EDGE_B_BAK in p), None)
        ho_cov = p_ha is not None and p_hb is not None
        all_covered = all_covered and ho_cov
        t0 = env_h.time
        env_h.step({0: Action.route(p_ha), 1: Action.route(p_hb)}, order=(0, 1))
        while 0 in env_h.flows:
            env_h.step({fid: Action.keep() for fid in env_h.flows})
        crit_hold = env_h.time - t0
        while env_h.flows:
            env_h.step({fid: Action.keep() for fid in env_h.flows})
        h_sum = env_h.summary()
        total_invalid += h_sum["invalid"]
        handover_rows.append(
            {
                "old_link_lifetime_s": old_life,
                "covered": ho_cov,
                "expected_effective_hold_q_s": res_h["effective_hold_q_s"],
                "observed_crit_hold_s": crit_hold,
                "expected_interruption_s": res_h["handover_interruption_s"],
                "observed_interruption_s": h_sum["interruption_flow_seconds"],
                "invalid": h_sum["invalid"],
            }
        )

    passed = (
        all_covered
        and max_analytic_err < 1e-9
        and total_invalid == 0
        and shared_edge_pat_starts == 1
        and shared_concurrent_slots == 2
        and all(
            abs(r["observed_crit_hold_s"] - r["expected_effective_hold_q_s"]) < 1e-9
            and abs(r["observed_interruption_s"] - r["expected_interruption_s"]) < 1e-9
            for r in handover_rows
        )
    )
    return {
        "passed": passed,
        "all_covered": all_covered,
        "max_analytic_error_s": max_analytic_err,
        "total_invalid": total_invalid,
        "contention": contention_rows,
        "share": {
            "covered": share_covered,
            "shared_edge_pat_starts": shared_edge_pat_starts,
            "shared_edge_concurrent_slots": shared_concurrent_slots,
            "network_pat_starts": share_sum["pat_starts"],
            "waiting_flow_seconds": share_sum["waiting_flow_seconds"],
            "invalid": share_sum["invalid"],
        },
        "handover": handover_rows,
    }


def _summarize_a_first_rollout_signal(
    env_d_tags: list[float],
    rollouts: list,
    env_advantages: list[torch.Tensor],
    env_targets: list[torch.Tensor],
    actor_advantages: torch.Tensor,
) -> dict:
    """从 PPO 采样轨迹中单独剥离两流新到达初态与 A 先手样本，诊断估值与优势信号。"""
    arrival_old_vals: list[float] = []
    arrival_targets: list[float] = []
    per_d_v0: dict[str, list[float]] = defaultdict(list)
    per_d_g0: dict[str, list[float]] = defaultdict(list)
    per_d_act: dict[str, dict[str, dict[str, float | int]]] = defaultdict(
        lambda: {
            k: {"count": 0, "raw_adv_sum": 0.0, "norm_adv_sum": 0.0}
            for k in ("keep", "prim", "detour")
        }
    )

    offset = 0
    a_first_total = 0
    for d_val, rollout, raw_adv_t, tgt_t in zip(
        env_d_tags, rollouts, env_advantages, env_targets
    ):
        d_key = str(d_val)
        for step_idx, (graph, samples) in enumerate(zip(rollout.graphs, rollout.flow_samples)):
            ff = graph.flow_features
            # 新到达两流初态：活跃流恰为 2 条、在网逗留为 0，且均无在服路径与在建目标路径
            is_fresh_pair = (
                ff.shape[0] == 2
                and bool(torch.all(ff[:, 3] < 1e-6))
                and bool(torch.all(ff[:, 5] < 0.5))
                and bool(torch.all(ff[:, 7] < 0.5))
            )
            if not is_fresh_pair:
                continue
            v_val = float(rollout.values[step_idx])
            g_val = float(tgt_t[step_idx])
            arrival_old_vals.append(v_val)
            arrival_targets.append(g_val)
            per_d_v0[d_key].append(v_val)
            per_d_g0[d_key].append(g_val)

            if len(samples) == 2 and samples[0].flow_id < samples[1].flow_id:
                s_a = samples[0]
                chosen_opt = s_a.graph.actions[s_a.flow_index][s_a.action_index]
                act_label = _classify_a_action(chosen_opt)
                if act_label in per_d_act[d_key]:
                    rec = per_d_act[d_key][act_label]
                    rec["count"] = int(rec["count"]) + 1
                    rec["raw_adv_sum"] = float(rec["raw_adv_sum"]) + float(raw_adv_t[step_idx])
                    rec["norm_adv_sum"] = float(rec["norm_adv_sum"]) + float(
                        actor_advantages[offset + step_idx]
                    )
                    a_first_total += 1
        offset += len(rollout.rewards)

    if len(arrival_targets) > 1:
        t_tensor = torch.tensor(arrival_targets, dtype=torch.float32)
        v_tensor = torch.tensor(arrival_old_vals, dtype=torch.float32)
        t_var = float(t_tensor.var(unbiased=False))
        arrival_ev = (
            1.0 - float((t_tensor - v_tensor).var(unbiased=False)) / t_var
            if t_var > 1e-12
            else 0.0
        )
    else:
        arrival_ev = 0.0

    by_d_summary: dict[str, dict] = {}
    for d_key in sorted(set(per_d_v0) | set(per_d_act), key=float):
        v_list = per_d_v0.get(d_key, [])
        g_list = per_d_g0.get(d_key, [])
        acts_out = {}
        for k, rec in per_d_act[d_key].items():
            cnt = int(rec["count"])
            acts_out[k] = {
                "count": cnt,
                "mean_raw_adv": (float(rec["raw_adv_sum"]) / cnt) if cnt > 0 else None,
                "mean_norm_adv": (float(rec["norm_adv_sum"]) / cnt) if cnt > 0 else None,
            }
        by_d_summary[d_key] = {
            "arrival_count": len(g_list),
            "mean_critic_v0": (sum(v_list) / len(v_list)) if v_list else None,
            "mean_target_g0": (sum(g_list) / len(g_list)) if g_list else None,
            "a_first_actions": acts_out,
        }

    return {
        "fresh_arrival_events": len(arrival_targets),
        "a_first_fresh_events": a_first_total,
        "arrival_explained_variance": arrival_ev,
        "by_d": by_d_summary,
    }


def _merge_disjoint_graphs(
    graphs: list[HeteroGraphInput],
) -> tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, list[int], list[tuple[int, int]]]:
    """将多个互不相交的异构图无损拼接为一个分块不连通超图，保持 R3 消息传递数值严格等价。"""
    f_off = p_off = e_off = t_off = d_off = 0
    ffs, pfs, efs, tfs = [], [], [], []
    pof, pep, pee, ped, pef = [], [], [], [], []
    df, de, et, hc = [], [], [], []
    f_gid, e_gid = [], []
    f_starts: list[int] = []
    p_slices: list[tuple[int, int]] = []

    for gi, g in enumerate(graphs):
        nf = g.flow_features.shape[0]
        np_ = g.path_features.shape[0]
        ne = g.edge_features.shape[0]
        nt = g.terminal_features.shape[0]
        nd = g.demand_flow_idx.shape[0]

        ffs.append(g.flow_features)
        pfs.append(g.path_features)
        efs.append(g.edge_features)
        tfs.append(g.terminal_features)
        pof.append(g.path_owner_flow + f_off)
        pep.append(g.pe_path_idx + p_off)
        pee.append(g.pe_edge_idx + e_off)
        ped.append(g.pe_demand_idx + d_off)
        pef.append(g.pe_features)
        df.append(g.demand_flow_idx + f_off)
        de.append(g.demand_edge_idx + e_off)
        et.append(g.edge_terminal_idx + t_off)
        hc.extend(g.has_cancel)

        f_gid.append(torch.full((nf,), gi, dtype=torch.long))
        e_gid.append(torch.full((ne,), gi, dtype=torch.long))
        f_starts.append(f_off)
        p_slices.append((p_off, p_off + np_))

        f_off += nf
        p_off += np_
        e_off += ne
        t_off += nt
        d_off += nd

    merged = HeteroGraphInput(
        flow_features=torch.cat(ffs, dim=0),
        path_features=torch.cat(pfs, dim=0),
        edge_features=torch.cat(efs, dim=0),
        terminal_features=torch.cat(tfs, dim=0),
        global_features=torch.stack([g.global_features for g in graphs], dim=0),
        flow_ids=(),
        actions=(),
        path_owner_flow=torch.cat(pof, dim=0),
        path_action_slot=torch.empty(0, dtype=torch.long),
        pe_path_idx=torch.cat(pep, dim=0),
        pe_edge_idx=torch.cat(pee, dim=0),
        pe_demand_idx=torch.cat(ped, dim=0),
        pe_features=torch.cat(pef, dim=0),
        demand_flow_idx=torch.cat(df, dim=0),
        demand_edge_idx=torch.cat(de, dim=0),
        edge_terminal_idx=torch.cat(et, dim=0),
        flow_counts=(0, 0, 0),
        has_cancel=tuple(hc),
    )
    return (
        merged,
        torch.cat(f_gid, dim=0),
        torch.cat(e_gid, dim=0),
        f_starts,
        p_slices,
    )


def _to_device_graph(graph: HeteroGraphInput, device: torch.device) -> HeteroGraphInput:
    """将合并后的异构图全部张量一次性迁移到目标计算设备，避免每个 PPO epoch 重复跨 PCIe 拷贝。"""
    if graph.flow_features.device == device:
        return graph
    return HeteroGraphInput(
        flow_features=graph.flow_features.to(device),
        path_features=graph.path_features.to(device),
        edge_features=graph.edge_features.to(device),
        terminal_features=graph.terminal_features.to(device),
        global_features=graph.global_features.to(device),
        flow_ids=graph.flow_ids,
        actions=graph.actions,
        path_owner_flow=graph.path_owner_flow.to(device),
        path_action_slot=graph.path_action_slot.to(device),
        pe_path_idx=graph.pe_path_idx.to(device),
        pe_edge_idx=graph.pe_edge_idx.to(device),
        pe_demand_idx=graph.pe_demand_idx.to(device),
        pe_features=graph.pe_features.to(device),
        demand_flow_idx=graph.demand_flow_idx.to(device),
        demand_edge_idx=graph.demand_edge_idx.to(device),
        edge_terminal_idx=graph.edge_terminal_idx.to(device),
        flow_counts=graph.flow_counts,
        has_cancel=graph.has_cancel,
    )


def _prepare_critic_chunks(
    graphs: list[HeteroGraphInput],
    device: torch.device,
    chunk_size: int = 32,
) -> list[tuple[HeteroGraphInput, torch.Tensor, torch.Tensor, int]]:
    """预先合并并驻留 Critic 分块超图，供多轮 PPO epoch 直接复用。"""
    chunks = []
    for start in range(0, len(graphs), chunk_size):
        sub = graphs[start : start + chunk_size]
        bg, fgid, egid, _, _ = _merge_disjoint_graphs(sub)
        chunks.append((_to_device_graph(bg, device), fgid.to(device), egid.to(device), len(sub)))
    return chunks


def _prepare_actor_chunks(
    flat_samples: list,
    device: torch.device,
    chunk_size: int = 32,
) -> list[tuple[HeteroGraphInput, list, list[int], list[tuple[int, int]], list[torch.Tensor], list[torch.Tensor]]]:
    """预先合并并驻留 Actor 分块超图及掩码/动作张量，消除每个 epoch 的重复构图与设备传输。"""
    chunks = []
    for start in range(0, len(flat_samples), chunk_size):
        sub = flat_samples[start : start + chunk_size]
        bg, _, _, f_starts, p_slices = _merge_disjoint_graphs([s.graph for s in sub])
        masks_dev = [s.mask.to(device) for s in sub]
        acts_dev = [torch.tensor(s.action_index, device=device) for s in sub]
        chunks.append((_to_device_graph(bg, device), sub, f_starts, p_slices, masks_dev, acts_dev))
    return chunks


_BATCHED_ARCHES: tuple[str, ...] = ("r3_hetero", "r2_attention")


def _batched_critic_values(
    model: HeteroFlowActorCritic,
    graphs: list[HeteroGraphInput],
    chunk_size: int = 32,
    *,
    prepared_chunks: list | None = None,
) -> torch.Tensor:
    """按固定分块大小（控制容斥表/注意力内存）合批计算 Critic 状态价值，与逐图调用严格等价。"""
    if model.arch not in _BATCHED_ARCHES:
        return torch.stack([model.value(g) for g in graphs])
    device = model.critic_head[0].weight.device
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else _prepare_critic_chunks(graphs, device, chunk_size)
    )
    outputs: list[torch.Tensor] = []
    for bg, fgid, egid, n_sub in chunks:
        c_flow, _, c_edge = model.critic_encoder.encode(bg)
        flow_pool = _scatter_mean(c_flow, fgid, n_sub)
        edge_pool = _scatter_mean(c_edge, egid, n_sub)
        v_in = torch.cat([flow_pool, edge_pool, bg.global_features], dim=-1)
        outputs.append(model.critic_head(v_in).squeeze(-1))
    return torch.cat(outputs, dim=0)


def _batched_actor_logprobs_and_entropy(
    model: HeteroFlowActorCritic,
    flat_samples: list,
    chunk_size: int = 32,
    *,
    prepared_chunks: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按固定分块大小合批计算全部 FlowSample 的新策略 log_prob 与条件熵，与逐样本调用严格等价。"""
    device = next(model.parameters()).device
    if not flat_samples:
        empty = torch.zeros((0,), dtype=torch.float32, device=device)
        return empty, empty
    if model.arch not in _BATCHED_ARCHES:
        lps, ents = [], []
        for s in flat_samples:
            dist = model.masked_distribution(s.graph, s.flow_index, s.mask)
            lps.append(dist.log_prob(torch.tensor(s.action_index, device=device)))
            ents.append(dist.entropy())
        return torch.stack(lps), torch.stack(ents)

    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else _prepare_actor_chunks(flat_samples, device, chunk_size)
    )
    all_lps: list[torch.Tensor] = []
    all_ents: list[torch.Tensor] = []
    for bg, sub, f_starts, p_slices, masks_dev, acts_dev in chunks:
        h_flow, h_path, _ = model.actor_encoder.encode(bg)
        owner = bg.path_owner_flow
        h_flow_norm = model.actor_flow_norm(h_flow)
        keep_all = model.actor_keep_head(h_flow_norm).squeeze(-1)
        cancel_all = model.actor_cancel_head(h_flow_norm).squeeze(-1)
        if h_path.shape[0] > 0:
            path_scores_all, _ = model.score_paths(h_flow[owner], h_path)
        else:
            path_scores_all = h_flow.new_zeros((0,))

        for i, s in enumerate(sub):
            gf_idx = f_starts[i] + s.flow_index
            logit_parts = [keep_all[gf_idx : gf_idx + 1]]
            if s.graph.has_cancel[s.flow_index]:
                logit_parts.append(cancel_all[gf_idx : gf_idx + 1])
            pa, pb = p_slices[i]
            if pb > pa:
                sub_owner = owner[pa:pb]
                pm = sub_owner == gf_idx
                if pm.any():
                    logit_parts.append(path_scores_all[pa:pb][pm])
            logits = torch.cat(logit_parts, dim=0)
            dist = torch.distributions.Categorical(
                logits=logits.masked_fill(~masks_dev[i], -torch.inf)
            )
            all_lps.append(dist.log_prob(acts_dev[i]))
            all_ents.append(dist.entropy())

    return torch.stack(all_lps), torch.stack(all_ents)


def _ppo_update_multi_env(
    model: HeteroFlowActorCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_params: list[torch.nn.Parameter],
    critic_params: list[torch.nn.Parameter],
    rollouts: list,
    config: TrainConfig,
    *,
    env_d_tags: list[float] | None = None,
    normalize_per_env: bool = False,
    critic_extra_epochs: int = 0,
    prefix_baseline: bool = False,
) -> dict:
    """对多 d 并行环境分别算连续时间 GAE（不跨轨迹边界），再合批独立裁剪更新 Actor 与 Critic。"""
    device = next(model.parameters()).device
    if prefix_baseline and config.clip_mode != "per_flow":
        raise ValueError("行动前价值基线需要逐流裁剪")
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
        )
        env_advantages.append(raw_adv.detach())
        env_targets.append(targets.detach())
        env_graphs.extend(rollout.graphs)
        env_samples.extend(rollout.flow_samples)
        all_rewards.extend(rollout.rewards)
        all_old_values.extend(rollout.values)

    raw_advantages = torch.cat(env_advantages, dim=0)
    targets = torch.cat(env_targets, dim=0)
    old_values_all = torch.tensor(all_old_values, dtype=torch.float32, device=device)
    rewards_all = torch.tensor(all_rewards, dtype=torch.float32, device=device)

    if config.normalize_advantage:
        if normalize_per_env:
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

    tags = env_d_tags if env_d_tags is not None else [float(i) for i in range(len(rollouts))]
    a_first_signal = _summarize_a_first_rollout_signal(
        tags, rollouts, env_advantages, env_targets, actor_advantages
    )

    target_var = float(targets.var(unbiased=False)) if targets.numel() > 1 else 0.0
    explained_var = (
        1.0 - float((targets - old_values_all).var(unbiased=False)) / target_var
        if target_var > 1e-12
        else 0.0
    )

    flat_samples: list = []
    event_sample_ranges: list[tuple[int, int]] = []
    for samples in env_samples:
        s_start = len(flat_samples)
        flat_samples.extend(samples)
        event_sample_ranges.append((s_start, len(flat_samples)))

    prefix_graphs = []
    prefix_targets = targets[:0]
    flow_advantages = None
    prefix_chunks = None
    if prefix_baseline:
        # 同轮物理时间为零，后行动流沿用完整轮次的价值目标。
        # 价值基线只读取当前动作采样前的临时图，包含此前流已执行的预留与释放。
        event_ids = [n for n, samples in enumerate(env_samples) for _ in samples]
        prefix_ids = [i for start, end in event_sample_ranges for i in range(start + 1, end)]
        prefix_graphs = [flat_samples[i].graph for i in prefix_ids]
        flow_advantages = actor_advantages[event_ids].clone()
        if prefix_ids:
            prefix_events = [event_ids[i] for i in prefix_ids]
            prefix_targets = targets[prefix_events]
            prefix_chunks = (
                _prepare_critic_chunks(prefix_graphs, device)
                if model.arch in _BATCHED_ARCHES
                else None
            )
            with torch.no_grad():
                old_prefix_values = _batched_critic_values(model, prefix_graphs, prepared_chunks=prefix_chunks)
            # 用旧轮首价值减去旧行动前价值来修正优势，固定采样时的基线与归一化尺度。
            scales = torch.ones_like(raw_advantages)
            if config.normalize_advantage:
                groups = scales.split([chunk.numel() for chunk in env_advantages]) if normalize_per_env else (scales,)
                source_groups = env_advantages if normalize_per_env else (raw_advantages,)
                for scale, source in zip(groups, source_groups):
                    std = source.std(unbiased=False)
                    if float(std) > 1e-8:
                        scale.fill_(std + 1e-8)
            flow_advantages[prefix_ids] += (old_values_all[prefix_events] - old_prefix_values) / scales[prefix_events]

    critic_chunks = (
        _prepare_critic_chunks(env_graphs, device)
        if model.arch in _BATCHED_ARCHES
        else None
    )
    actor_chunks = (
        _prepare_actor_chunks(flat_samples, device)
        if (model.arch in _BATCHED_ARCHES and flat_samples)
        else None
    )

    last_diag: dict = {}
    for _ in range(config.epochs):
        values = _batched_critic_values(model, env_graphs, prepared_chunks=critic_chunks)
        new_lps_all, ent_all = _batched_actor_logprobs_and_entropy(
            model, flat_samples, prepared_chunks=actor_chunks
        )
        actor_sum = values.new_zeros(())
        entropy_sum = ent_all.sum() if ent_all.numel() > 0 else values.new_zeros(())
        total_flows = len(flat_samples)
        clipped_flows = 0
        approx_kl_sum = 0.0

        for (s_start, s_end), adv in zip(event_sample_ranges, actor_advantages):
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
                    flow_adv = adv if flow_advantages is None else flow_advantages[idx]
                    actor_sum = actor_sum + torch.minimum(ratio * flow_adv, clipped * flow_adv)
                    clipped_flows += int(abs(float(ratio.detach()) - 1.0) > config.clip_epsilon)
                approx_kl_sum += float(((ratio - 1.0) - log_diff).detach())
            if config.clip_mode == "joint":
                joint_ratio = event_log_diff.exp()
                clipped_j = joint_ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon)
                actor_sum = actor_sum + torch.minimum(joint_ratio * adv, clipped_j * adv)
                clipped_flows += int(abs(float(joint_ratio.detach()) - 1.0) > config.clip_epsilon)

        actor_loss = -actor_sum / len(rewards_all)
        entropy = entropy_sum / len(rewards_all)
        value_loss = (values - targets).square().mean()
        if prefix_graphs:
            prefix_values = _batched_critic_values(model, prefix_graphs, prepared_chunks=prefix_chunks)
            value_loss = ((values - targets).square().sum()
                          + (prefix_values - prefix_targets).square().sum()) / (targets.numel() + prefix_targets.numel())
        loss = (
            actor_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Gate 2 联合 PPO 损失出现非有限值")
        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()
        loss.backward()
        # 独立裁剪 Actor 与 Critic 梯度，防止 Critic 初期回归大梯度压制策略梯度。
        actor_norm = torch.nn.utils.clip_grad_norm_(
            actor_params, config.max_grad_norm, error_if_nonfinite=True
        )
        critic_norm = torch.nn.utils.clip_grad_norm_(
            critic_params, config.max_grad_norm, error_if_nonfinite=True
        )
        actor_optimizer.step()
        critic_optimizer.step()

        last_diag = {
            "loss": float(loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "gradient_norm": math.hypot(float(actor_norm), float(critic_norm)),
            "actor_gradient_norm": float(actor_norm),
            "critic_gradient_norm": float(critic_norm),
            "mean_reward": float(rewards_all.mean()),
            "explained_variance": explained_var,
            "arrival_explained_variance": a_first_signal["arrival_explained_variance"],
            "a_first_fresh_events": a_first_signal["a_first_fresh_events"],
            "a_first_signal": a_first_signal,
            "clip_fraction": (clipped_flows / total_flows) if total_flows > 0 else 0.0,
            "approx_kl": (approx_kl_sum / total_flows) if total_flows > 0 else 0.0,
        }

    # Critic 与 Actor 参数严格不相交：补充少量纯 Critic 回归步，加速占总事件仅 ~7% 的初态 V0(d) 区分度收敛
    for _ in range(critic_extra_epochs):
        c_values = _batched_critic_values(model, env_graphs, prepared_chunks=critic_chunks)
        c_loss = config.value_coefficient * (c_values - targets).square().mean()
        critic_optimizer.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            critic_params, config.max_grad_norm, error_if_nonfinite=True
        )
        critic_optimizer.step()
        last_diag["value_loss"] = float((c_values.detach() - targets).square().mean())

    all_samples = [s for r in rollouts for ev in r.flow_samples for s in ev]
    total_cand = sum(s.total_candidates for s in all_samples)
    masked_cand = sum(s.masked_candidates for s in all_samples)
    only_keep_cnt = sum(1 for s in all_samples if s.only_keep)
    only_kc_cnt = sum(1 for s in all_samples if s.only_keep_or_cancel)
    seq_sum = sum(s.distinct_node_sequences for s in all_samples)
    cand_ms = [ms for r in rollouts for ms in r.candidate_gen_ms]
    dec_ms = [ms for r in rollouts for ms in r.round_decode_ms]
    num_events = sum(len(r.flow_samples) for r in rollouts)
    last_diag.update(
        mean_k_flows=(len(all_samples) / num_events) if num_events > 0 else 0.0,
        mean_candidates_per_flow=(total_cand / len(all_samples)) if all_samples else 0.0,
        mean_distinct_node_sequences=(seq_sum / len(all_samples)) if all_samples else 0.0,
        only_keep_ratio=(only_keep_cnt / len(all_samples)) if all_samples else 0.0,
        only_keep_or_cancel_ratio=(only_kc_cnt / len(all_samples)) if all_samples else 0.0,
        masked_candidate_ratio=(masked_cand / total_cand) if total_cand > 0 else 0.0,
        mean_candidate_gen_ms=(sum(cand_ms) / len(cand_ms)) if cand_ms else 0.0,
        mean_round_decode_ms=(sum(dec_ms) / len(dec_ms)) if dec_ms else 0.0,
    )
    return last_diag


def _build_a_first_probe_graphs(
    *,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
) -> dict[float, tuple[HeteroGraphInput, int, int, int]]:
    """构造 d=1.0 与 d=5.0 下流 A 先手初始竞争图及首选/备路相对索引，供训练期饱和探针复用。"""
    probes: dict[float, tuple[HeteroGraphInput, int, int, int]] = {}
    for d_val in (1.0, 5.0):
        cfg, geom, traf, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "contention",
                "primary_pat_s": primary_pat_s,
                "delta_s": delta_s,
                "hold_q_s": hold_q_s,
                "backup_d_s": d_val,
                "repeat_interval_s": None,
            }
        )
        env = RoutingEnv(cfg, geom, traf)
        snap = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
        g = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True)
        idx_a = g.flow_ids.index(0)
        opts_a = g.actions[idx_a]
        prim_slot, bak_slot = _locate_slot_indices(opts_a, _EDGE_A_PRIM, _EDGE_A_BAK)
        path_offset = 1 + int(g.has_cancel[idx_a])
        probes[d_val] = (g, idx_a, prim_slot - path_offset, bak_slot - path_offset)
    return probes


def _measure_a_first_saturation_and_sensitivity(
    model: HeteroFlowActorCritic,
    probe_graphs: dict[float, tuple[HeteroGraphInput, int, int, int]],
) -> dict[str, float]:
    """在当前冻结权重下测量 Actor 打分头 tanh 前幅值 |u|、饱和单元比例及 A 先手对 d 敏感度 D。"""
    abs_u_chunks: list[torch.Tensor] = []
    sat_chunks: list[torch.Tensor] = []
    margin_by_d: dict[float, float] = {}
    with torch.no_grad():
        for d_val, (g, idx_a, prim_rel, bak_rel) in probe_graphs.items():
            h_flow, h_path, _ = model.actor_encoder.encode(g)
            path_mask = g.path_owner_flow.to(h_flow.device) == idx_a
            h_path_a = h_path[path_mask]
            hf_rep = h_flow[idx_a].unsqueeze(0).expand(h_path_a.shape[0], -1)
            scores, u = model.score_paths(hf_rep, h_path_a)
            abs_u_chunks.append(u.abs())
            tanh_deriv = 1.0 - torch.tanh(u).pow(2)
            sat_chunks.append((tanh_deriv < 0.01).to(torch.float32))
            margin_by_d[d_val] = float(scores[prim_rel] - scores[bak_rel])
    all_abs_u = torch.cat(abs_u_chunks, dim=0)
    all_sat = torch.cat(sat_chunks, dim=0)
    return {
        "actor_tanh_mean_abs_u": float(all_abs_u.mean()),
        "actor_tanh_sat_ratio": float(all_sat.mean()),
        "a_first_d_sensitivity": abs(margin_by_d[5.0] - margin_by_d[1.0]),
    }


def train_multi_d_branch(
    branch_name: str,
    *,
    mode: str = "contention",
    arch: str = "r3_hetero",
    ablate_share: bool = False,
    ablate_port: bool = False,
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    replicas_per_d: int = 2,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
    repeat_interval_s: float = 15.0,
    updates: int = 160,
    rollout_steps: int = 60,
    epochs: int = 4,
    critic_extra_epochs: int = 0,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    critic_learning_rate: float | None = 3e-3,
    entropy_coefficient: float = 0.012,
    gae_lambda: float = 0.99,
    discount_rate: float = 0.12,
    normalize_per_env: bool = True,
    update_device: str = "auto",
    prefix_baseline: bool = False,
    seed: int = 17,
    order_seed: int = 27,
    verbose: bool = False,
    show_progress: bool = False,
    progress_queue=None,
    output_dir: Path | str | None = None,
) -> tuple[HeteroFlowActorCritic, dict]:
    """在统一的 1 s 决策时钟下跨全组 d 并行环境训练单一共享 Hetero-MAPPO，并保存兼容检查点。

    采用“CPU 逐步低延迟采样 + 可选 CUDA 合批反向传播”混合执行：两流 7 节点微图在 CPU 上单步前向
    显著快于跨 PCIe 启动，而 700+ 张不连通超图合批更新在 GPU 上快约 8 倍，数值严格等价。
    """
    if replicas_per_d < 1:
        raise ValueError("replicas_per_d 必须为正整数")
    if update_device not in ("cpu", "cuda", "auto"):
        raise ValueError("update_device 必须是 cpu、cuda 或 auto")
    resolved_dev = torch.device(
        "cuda"
        if (update_device == "auto" and torch.cuda.is_available()) or update_device == "cuda"
        else "cpu"
    )
    if update_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定 update_device='cuda'，但当前环境 CUDA 不可用")

    random.seed(seed)
    torch.manual_seed(seed)
    order_rng = random.Random(order_seed)
    resolved_critic_lr = (
        critic_learning_rate if critic_learning_rate is not None else learning_rate
    )
    train_cfg = TrainConfig(
        rollout_steps=rollout_steps,
        updates=updates,
        epochs=epochs,
        learning_rate=learning_rate,
        critic_learning_rate=resolved_critic_lr,
        gae_lambda=gae_lambda,
        hidden_dim=hidden_dim,
        entropy_coefficient=entropy_coefficient,
        seed=seed,
        order_mode="random",
        order_seed=order_seed,
        discount_rate=discount_rate,
        btrdr_candidates=True,
        arch=arch,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
        use_lookahead=True,
        normalize_advantage=True,
        clip_mode="per_flow",
        device="cpu",
    )

    envs: list[RoutingEnv] = []
    env_d_tags: list[float] = []
    ref_env_cfg = None
    ref_scenario_cfg = None
    for d_val in d_values:
        for rep_idx in range(replicas_per_d):
            env_seed = seed + rep_idx * 1009
            env_cfg, geom, traf, resolved = make_two_flow_contention_scenario(
                env_seed,
                {
                    "mode": mode,
                    "primary_pat_s": primary_pat_s,
                    "delta_s": delta_s,
                    "hold_q_s": hold_q_s,
                    "backup_d_s": d_val,
                    "repeat_interval_s": repeat_interval_s,
                    "horizon_s": None,
                },
            )
            # 严格保持与评估一致的 1.0 s 决策时钟（env_cfg.delta_t == 1.0），不修改心跳间隔。
            envs.append(RoutingEnv(env_cfg, geom, traf))
            env_d_tags.append(float(d_val))
            if rep_idx == 0 and (ref_env_cfg is None or math.isclose(d_val, delta_s)):
                ref_env_cfg = env_cfg
                ref_scenario_cfg = resolved

    cpu_model = HeteroFlowActorCritic(
        hidden_dim=hidden_dim,
        arch=arch,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
    )
    if resolved_dev.type == "cuda":
        train_model = HeteroFlowActorCritic(
            hidden_dim=hidden_dim,
            arch=arch,
            ablate_share=ablate_share,
            ablate_port=ablate_port,
        ).to(resolved_dev)
        train_model.load_state_dict(cpu_model.state_dict())
    else:
        train_model = cpu_model

    actor_params, critic_params = split_actor_critic_params(train_model)
    actor_optimizer = torch.optim.Adam(actor_params, lr=learning_rate)
    critic_optimizer = torch.optim.Adam(critic_params, lr=resolved_critic_lr)

    history: list[dict] = []
    probe_graphs = _build_a_first_probe_graphs(
        delta_s=delta_s,
        hold_q_s=hold_q_s,
        primary_pat_s=primary_pat_s,
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    t_begin = perf_counter()
    try:
        use_local_pbar = bool(show_progress and progress_queue is None)
        with make_progress(
            total=updates,
            desc=branch_name,
            unit="upd",
            enabled=use_local_pbar,
        ) as pbar:
            for update_idx in range(updates):
                rollouts = [
                    collect_rollout(env, cpu_model, rollout_steps, train_cfg, order_rng)
                    for env in envs
                ]
                diag = _ppo_update_multi_env(
                    train_model,
                    actor_optimizer,
                    critic_optimizer,
                    actor_params,
                    critic_params,
                    rollouts,
                    train_cfg,
                    env_d_tags=env_d_tags,
                    normalize_per_env=normalize_per_env,
                    critic_extra_epochs=critic_extra_epochs,
                    prefix_baseline=prefix_baseline,
                )
                if train_model is not cpu_model:
                    with torch.no_grad():
                        for p_cpu, p_dev in zip(cpu_model.parameters(), train_model.parameters()):
                            p_cpu.copy_(p_dev.detach().cpu())
                sat_diag = _measure_a_first_saturation_and_sensitivity(cpu_model, probe_graphs)
                diag.update(sat_diag)
                diag["update"] = update_idx + 1
                history.append(diag)
                if progress_queue is not None:
                    progress_queue.put((
                        branch_name,
                        1,
                        float(diag["explained_variance"]),
                        float(diag["arrival_explained_variance"]),
                        float(diag["actor_tanh_sat_ratio"]),
                        float(diag["a_first_d_sensitivity"]),
                    ))
                elif use_local_pbar:
                    pbar.update(1)
                    pbar.set_postfix(
                        ev=f"{diag['explained_variance']:.2f}",
                        u=f"{diag['actor_tanh_mean_abs_u']:.2f}",
                        sat=f"{diag['actor_tanh_sat_ratio']:.2f}",
                        D=f"{diag['a_first_d_sensitivity']:.2f}",
                    )
                if verbose and ((update_idx + 1) % 20 == 0 or update_idx + 1 == updates):
                    print(
                        f"[{branch_name}] upd={update_idx + 1}/{updates} "
                        f"dev={resolved_dev.type} "
                        f"ev={diag['explained_variance']:.3f} "
                        f"arr_ev={diag['arrival_explained_variance']:.3f} "
                        f"|u|={diag['actor_tanh_mean_abs_u']:.2f} "
                        f"sat={diag['actor_tanh_sat_ratio']:.2f} "
                        f"D={diag['a_first_d_sensitivity']:.2f} "
                        f"af_n={diag['a_first_fresh_events']} "
                        f"v_loss={diag['value_loss']:.3f} "
                        f"ent={diag['entropy']:.3f}",
                        flush=True,
                    )
    finally:
        torch.set_num_threads(previous_threads)

    elapsed_s = perf_counter() - t_begin
    summary = {
        "branch": branch_name,
        "mode": mode,
        "arch": arch,
        "ablate_share": ablate_share,
        "ablate_port": ablate_port,
        "d_values": list(d_values),
        "replicas_per_d": replicas_per_d,
        "normalize_per_env": normalize_per_env,
        "prefix_baseline": prefix_baseline,
        "critic_extra_epochs": critic_extra_epochs,
        "resolved_update_device": str(resolved_dev),
        "elapsed_seconds": elapsed_s,
        "config": asdict(train_cfg),
        "last_update": history[-1],
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        env_cfg_dict = asdict(ref_env_cfg)
        torch.save(
            {
                "model_state": {k: v.detach().cpu() for k, v in cpu_model.state_dict().items()},
                "optimizer_state": {
                    "actor": actor_optimizer.state_dict(),
                    "critic": critic_optimizer.state_dict(),
                },
                "config": asdict(train_cfg),
                "environment_config": env_cfg_dict,
                "scenario_config": ref_scenario_cfg,
                "allow_rejection": bool(ref_env_cfg.allow_rejection),
                "summary": summary,
            },
            out_path / "checkpoint.pt",
        )
        with (out_path / "training.jsonl").open("w", encoding="utf-8") as stream:
            for item in history:
                compact = {k: v for k, v in item.items() if k != "a_first_signal"}
                stream.write(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")
        (out_path / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return cpu_model, summary


def _run_forced_a_first_branch(
    model: HeteroFlowActorCritic,
    *,
    d_val: float,
    force_detour: bool,
    paired_seed: int,
    discount_rate: float,
    repeat_interval_s: float | None,
    max_steps: int,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
    deterministic_continuation: bool = False,
) -> dict:
    """在固定 A 先手下强制流 0 首动作（首选或备路），用配对随机种子运行同一冻结策略至结束。"""
    cfg, geom, traf, _ = make_two_flow_contention_scenario(
        paired_seed,
        {
            "mode": "contention",
            "primary_pat_s": primary_pat_s,
            "delta_s": delta_s,
            "hold_q_s": hold_q_s,
            "backup_d_s": d_val,
            "repeat_interval_s": repeat_interval_s,
            "horizon_s": None,
        },
    )
    env = RoutingEnv(cfg, geom, traf)
    snap0 = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
    target_edge = _EDGE_A_BAK if force_detour else _EDGE_A_PRIM
    forced_path = next(p for p in snap0.candidates[0] if target_edge in p)
    forced_act_a = Action.route(forced_path)

    # 先按逐流协议提交流 0 的强制动作并撤除其未选候选，再在流 1 决策前重置配对随机流
    snap_after_a = env.preview_action(snap0, 0, forced_act_a)
    snap_after_a = replace(
        snap_after_a,
        candidates={k: v for k, v in snap_after_a.candidates.items() if k != 0},
    )

    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(paired_seed)
        torch.manual_seed(paired_seed)
        order_rng = random.Random(paired_seed)
        with torch.no_grad():
            g_b = build_hetero_graph(snap_after_a, allow_cancel=True, use_lookahead=True)
            idx_b = g_b.flow_ids.index(1)
            opts_b = g_b.actions[idx_b]
            mask_b = torch.tensor(
                [env.preview_action(snap_after_a, 1, opt) is not None for opt in opts_b],
                dtype=torch.bool,
            )
            dist_b = model.masked_distribution(g_b, idx_b, mask_b)
            choice_b = (
                int(dist_b.probs.argmax())
                if deterministic_continuation
                else int(dist_b.sample())
            )
            act_b = opts_b[choice_b]
            if act_b.kind == ActionKind.KEEP:
                b_first_label = "keep"
            elif act_b.path and _EDGE_B_PRIM in act_b.path:
                b_first_label = "prim"
            elif act_b.path and _EDGE_B_BAK in act_b.path:
                b_first_label = "bak"
            else:
                b_first_label = "other"

            res0 = env.step(
                {0: forced_act_a, 1: act_b}, order=(0, 1), discount_rate=discount_rate
            )
            disc_return = float(res0.discounted_reward)
            elapsed_s = float(res0.duration_s)
            total_cost = float(res0.cost)
            steps = 1

            while steps < max_steps:
                if repeat_interval_s is None and not env.flows:
                    break
                cur_snap = btrdr_candidate_snapshot(
                    env.observe(), processing_s=cfg.relay_processing_s
                )
                cur_order, cur_acts, _ = sample_round(
                    env,
                    model,
                    cur_snap,
                    order_rng,
                    "random",
                    deterministic=deterministic_continuation,
                    arch=model.arch,
                    use_lookahead=True,
                )
                res_k = env.step(cur_acts, order=cur_order, discount_rate=discount_rate)
                disc_return += math.exp(-discount_rate * elapsed_s) * float(
                    res_k.discounted_reward
                )
                elapsed_s += float(res_k.duration_s)
                total_cost += float(res_k.cost)
                steps += 1
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)

    env_sum = env.summary()
    return {
        "disc_return": disc_return,
        "waiting_s": float(env_sum["waiting_flow_seconds"]),
        "total_cost": total_cost,
        "b_first_label": b_first_label,
        "truncated": bool(repeat_interval_s is None and env.flows),
        "invalid": int(env_sum["invalid"]),
    }


def diagnose_a_first_signal(
    model: HeteroFlowActorCritic,
    *,
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    discount_rate: float = 0.12,
    paired_seeds: tuple[int, ...] = tuple(range(101, 117)),
    periodic_steps: int = 30,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
) -> list[dict]:
    """在 1 s 统一时钟下用配对随机种子测量强制 A 首选 vs A 备路的条件折扣回报差 ΔG(d)。"""
    model.eval()
    rows: list[dict] = []
    with torch.no_grad():
        for d_val in d_values:
            cfg0, geom0, traf0, _ = make_two_flow_contention_scenario(
                parameters={
                    "mode": "contention",
                    "primary_pat_s": primary_pat_s,
                    "delta_s": delta_s,
                    "hold_q_s": hold_q_s,
                    "backup_d_s": d_val,
                    "repeat_interval_s": None,
                }
            )
            env0 = RoutingEnv(cfg0, geom0, traf0)
            snap0 = btrdr_candidate_snapshot(env0.observe(), processing_s=cfg0.relay_processing_s)
            g0 = build_hetero_graph(snap0, allow_cancel=True, use_lookahead=True)
            v0 = float(model.value(g0))

            single_prim_g, single_det_g = [], []
            single_prim_w, single_det_w = [], []
            per_prim_g, per_det_g = [], []
            b_given_prim: dict[str, int] = defaultdict(int)
            b_given_det: dict[str, int] = defaultdict(int)

            for p_seed in paired_seeds:
                sp = _run_forced_a_first_branch(
                    model,
                    d_val=d_val,
                    force_detour=False,
                    paired_seed=p_seed,
                    discount_rate=discount_rate,
                    repeat_interval_s=None,
                    max_steps=50,
                    delta_s=delta_s,
                    hold_q_s=hold_q_s,
                    primary_pat_s=primary_pat_s,
                )
                sd = _run_forced_a_first_branch(
                    model,
                    d_val=d_val,
                    force_detour=True,
                    paired_seed=p_seed,
                    discount_rate=discount_rate,
                    repeat_interval_s=None,
                    max_steps=50,
                    delta_s=delta_s,
                    hold_q_s=hold_q_s,
                    primary_pat_s=primary_pat_s,
                )
                single_prim_g.append(sp["disc_return"])
                single_det_g.append(sd["disc_return"])
                single_prim_w.append(sp["waiting_s"])
                single_det_w.append(sd["waiting_s"])
                b_given_prim[sp["b_first_label"]] += 1
                b_given_det[sd["b_first_label"]] += 1

                pp = _run_forced_a_first_branch(
                    model,
                    d_val=d_val,
                    force_detour=False,
                    paired_seed=p_seed,
                    discount_rate=discount_rate,
                    repeat_interval_s=15.0,
                    max_steps=periodic_steps,
                    delta_s=delta_s,
                    hold_q_s=hold_q_s,
                    primary_pat_s=primary_pat_s,
                )
                pd = _run_forced_a_first_branch(
                    model,
                    d_val=d_val,
                    force_detour=True,
                    paired_seed=p_seed,
                    discount_rate=discount_rate,
                    repeat_interval_s=15.0,
                    max_steps=periodic_steps,
                    delta_s=delta_s,
                    hold_q_s=hold_q_s,
                    primary_pat_s=primary_pat_s,
                )
                per_prim_g.append(pp["disc_return"])
                per_det_g.append(pd["disc_return"])

            n_s = len(paired_seeds)
            single_diffs = [gd - gp for gd, gp in zip(single_det_g, single_prim_g)]
            per_diffs = [gd - gp for gd, gp in zip(per_det_g, per_prim_g)]
            rows.append(
                {
                    "d_s": d_val,
                    "critic_v0": v0,
                    "single_mean_G_prim": sum(single_prim_g) / n_s,
                    "single_mean_G_det": sum(single_det_g) / n_s,
                    "single_delta_G_det_minus_prim": sum(single_diffs) / n_s,
                    "single_wait_prim_s": sum(single_prim_w) / n_s,
                    "single_wait_det_s": sum(single_det_w) / n_s,
                    "periodic_mean_G_prim": sum(per_prim_g) / n_s,
                    "periodic_mean_G_det": sum(per_det_g) / n_s,
                    "periodic_delta_G_det_minus_prim": sum(per_diffs) / n_s,
                    "b_action_rates_given_a_prim": {
                        k: cnt / n_s for k, cnt in sorted(b_given_prim.items())
                    },
                    "b_action_rates_given_a_det": {
                        k: cnt / n_s for k, cnt in sorted(b_given_det.items())
                    },
                }
            )
    return rows


def evaluate_flip_curve(
    model: HeteroFlowActorCritic,
    *,
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    delta_s: float = 2.0,
    hold_q_s: float = 6.0,
    primary_pat_s: float = 2.0,
    random_seeds: tuple[int, ...] = (11, 13, 17, 19, 23),
) -> list[dict]:
    """在固定 A 先选、固定 B 先选与随机顺位下测定模型跨 d 的绕行概率、真实累计成本与截尾情况。"""
    model.eval()
    rows: list[dict] = []
    with torch.no_grad():
        for d_val in d_values:
            cfg, geom, traf, _ = make_two_flow_contention_scenario(
                parameters={
                    "mode": "contention",
                    "primary_pat_s": primary_pat_s,
                    "delta_s": delta_s,
                    "hold_q_s": hold_q_s,
                    "backup_d_s": d_val,
                    "repeat_interval_s": None,
                }
            )
            env0 = RoutingEnv(cfg, geom, traf)
            snap0 = btrdr_candidate_snapshot(env0.observe(), processing_s=cfg.relay_processing_s)
            g0 = build_hetero_graph(snap0, allow_cancel=True, use_lookahead=True)

            # 1) 固定 A 先选 (order = (0, 1))
            idx_a = g0.flow_ids.index(0)
            opts_a = g0.actions[idx_a]
            mask_a = torch.tensor(
                [env0.preview_action(snap0, 0, opt) is not None for opt in opts_a],
                dtype=torch.bool,
            )
            probs_a = model.masked_distribution(g0, idx_a, mask_a).probs
            a_prim_slot, a_bak_slot = _locate_slot_indices(opts_a, _EDGE_A_PRIM, _EDGE_A_BAK)
            a_det_slot = int(probs_a.argmax())

            # 2) 固定 B 先选 (order = (1, 0))：B 先按确定性动作选路，再测 A 的后手概率
            idx_b = g0.flow_ids.index(1)
            opts_b = g0.actions[idx_b]
            mask_b = torch.tensor(
                [env0.preview_action(snap0, 1, opt) is not None for opt in opts_b],
                dtype=torch.bool,
            )
            probs_b = model.masked_distribution(g0, idx_b, mask_b).probs
            b_prim_slot, b_bak_slot = _locate_slot_indices(opts_b, _EDGE_B_PRIM, _EDGE_B_BAK)
            b_det_slot = int(probs_b.argmax())
            snap_after_b = env0.preview_action(snap0, 1, opts_b[b_det_slot])
            snap_after_b = replace(
                snap_after_b,
                candidates={k: v for k, v in snap_after_b.candidates.items() if k != 1},
            )
            g1 = build_hetero_graph(snap_after_b, allow_cancel=True, use_lookahead=True)
            idx_a1 = g1.flow_ids.index(0)
            opts_a1 = g1.actions[idx_a1]
            mask_a1 = torch.tensor(
                [env0.preview_action(snap_after_b, 0, opt) is not None for opt in opts_a1],
                dtype=torch.bool,
            )
            probs_a1 = model.masked_distribution(g1, idx_a1, mask_a1).probs
            a1_prim_slot, a1_bak_slot = _locate_slot_indices(opts_a1, _EDGE_A_PRIM, _EDGE_A_BAK)
            a1_det_slot = int(probs_a1.argmax())

            # 3) 随机排列完整仿真：直接累加 step_result.cost，单列完成轨迹与截尾轨迹
            completed_waits: list[float] = []
            completed_costs: list[float] = []
            all_costs: list[float] = []
            rand_detours = 0
            rand_invalid = 0
            truncated_episodes = 0
            unfinished_flows_total = 0

            for o_seed in random_seeds:
                c_r, g_r, t_r, _ = make_two_flow_contention_scenario(
                    parameters={
                        "mode": "contention",
                        "primary_pat_s": primary_pat_s,
                        "delta_s": delta_s,
                        "hold_q_s": hold_q_s,
                        "backup_d_s": d_val,
                        "repeat_interval_s": None,
                    }
                )
                env_r = RoutingEnv(c_r, g_r, t_r)
                rng = random.Random(o_seed)
                first_snap = btrdr_candidate_snapshot(
                    env_r.observe(), processing_s=c_r.relay_processing_s
                )
                order0, acts0, _ = sample_round(
                    env_r,
                    model,
                    first_snap,
                    rng,
                    "random",
                    deterministic=True,
                    arch=model.arch,
                    use_lookahead=True,
                )
                if acts0[0].path and _EDGE_A_BAK in acts0[0].path:
                    rand_detours += 1
                res0 = env_r.step(acts0, order=order0)
                ep_cost = float(res0.cost)
                steps_left = 50
                while env_r.flows and steps_left > 0:
                    cur_snap = btrdr_candidate_snapshot(
                        env_r.observe(), processing_s=c_r.relay_processing_s
                    )
                    cur_order, cur_acts, _ = sample_round(
                        env_r,
                        model,
                        cur_snap,
                        rng,
                        "random",
                        deterministic=True,
                        arch=model.arch,
                        use_lookahead=True,
                    )
                    res_k = env_r.step(cur_acts, order=cur_order)
                    ep_cost += float(res_k.cost)
                    steps_left -= 1

                r_sum = env_r.summary()
                all_costs.append(ep_cost)
                rand_invalid += int(r_sum["invalid"])
                if env_r.flows:
                    truncated_episodes += 1
                    unfinished_flows_total += len(env_r.flows)
                else:
                    completed_waits.append(float(r_sum["waiting_flow_seconds"]))
                    completed_costs.append(ep_cost)

            completed_episodes = len(random_seeds) - truncated_episodes
            rows.append(
                {
                    "d_s": d_val,
                    "analytic_wait_diff_s": -delta_s + min(hold_q_s, d_val),
                    "p_a_keep_a_first": float(probs_a[0]),
                    "p_a_prim_a_first": float(probs_a[a_prim_slot]),
                    "p_a_detour_a_first": float(probs_a[a_bak_slot]),
                    "a_prim_det_a_first": int(a_det_slot == a_prim_slot),
                    "a_detour_det_a_first": int(a_det_slot == a_bak_slot),
                    "p_b_prim_b_first": float(probs_b[b_prim_slot]),
                    "p_b_detour_b_first": float(probs_b[b_bak_slot]),
                    "a_prim_masked_after_b": int(not bool(mask_a1[a1_prim_slot])),
                    "p_a_detour_b_first": float(probs_a1[a1_bak_slot]),
                    "a_detour_det_b_first": int(a1_det_slot == a1_bak_slot),
                    "a_detour_rate_random": rand_detours / len(random_seeds),
                    "completed_episodes": completed_episodes,
                    "truncated_episodes": truncated_episodes,
                    "unfinished_flows_total": unfinished_flows_total,
                    "mean_wait_s_random": (
                        sum(completed_waits) / len(completed_waits)
                        if completed_waits
                        else None
                    ),
                    "mean_total_cost_random": (
                        sum(completed_costs) / len(completed_costs)
                        if completed_costs
                        else None
                    ),
                    "mean_total_cost_all_random": sum(all_costs) / len(all_costs),
                    "invalid_random": rand_invalid,
                }
            )
    return rows


def evaluate_share_branch(
    *,
    updates: int = 30,
    rollout_steps: int = 60,
    replicas_per_d: int = 2,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    critic_learning_rate: float | None = 3e-3,
    discount_rate: float = 0.12,
    update_device: str = "auto",
    seed: int = 17,
    show_progress: bool = False,
    progress_queue=None,
) -> dict:
    """在同边共享（mode=share）配对场景上比较完整版与 w/o m^share 分支的复用表现。"""
    results: dict[str, dict] = {}
    for name, ablate_share in (("hetero_full", False), ("wo_share", True)):
        model, train_sum = train_multi_d_branch(
            f"share_{name}",
            mode="share",
            ablate_share=ablate_share,
            ablate_port=False,
            d_values=(5.0,),
            replicas_per_d=replicas_per_d,
            updates=updates,
            rollout_steps=rollout_steps,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            critic_learning_rate=critic_learning_rate,
            discount_rate=discount_rate,
            update_device=update_device,
            seed=seed,
            order_seed=seed + 10,
            show_progress=show_progress,
            progress_queue=progress_queue,
        )
        # 在确定性单次 share 场景上测试同边复用
        cfg, geom, traf, _ = make_two_flow_contention_scenario(
            parameters={
                "mode": "share",
                "primary_pat_s": 2.0,
                "delta_s": 2.0,
                "hold_q_s": 6.0,
                "backup_d_s": 5.0,
                "repeat_interval_s": None,
            }
        )
        env = RoutingEnv(cfg, geom, traf)
        snap0 = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
        g0 = build_hetero_graph(snap0, allow_cancel=True, use_lookahead=True)
        # 先令 A 选首选触发 (1,0;2,0) 共享，再测 B 的复用概率
        p_a_prim = next(p for p in snap0.candidates[0] if _EDGE_A_PRIM in p)
        snap_after_a = env.preview_action(snap0, 0, Action.route(p_a_prim))
        snap_after_a = replace(
            snap_after_a,
            candidates={k: v for k, v in snap_after_a.candidates.items() if k != 0},
        )
        g1 = build_hetero_graph(snap_after_a, allow_cancel=True, use_lookahead=True)
        idx_b1 = g1.flow_ids.index(1)
        opts_b1 = g1.actions[idx_b1]
        mask_b1 = torch.tensor(
            [env.preview_action(snap_after_a, 1, opt) is not None for opt in opts_b1],
            dtype=torch.bool,
        )
        with torch.no_grad():
            probs_b1 = model.masked_distribution(g1, idx_b1, mask_b1).probs
        b_share_slot, b_bak_slot = _locate_slot_indices(opts_b1, _EDGE_A_PRIM, _EDGE_B_BAK)

        # 全流程随机顺位跑完一次共享交互，直接累加真实 step_result.cost 并记录共享边 PAT 启动数
        rng = random.Random(17)
        s_init = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
        ord0, act0, _ = sample_round(env, model, s_init, rng, "random", deterministic=True)
        res0 = env.step(act0, order=ord0)
        ep_cost = float(res0.cost)
        peak_shared_slots = int(res0.snapshot.occupied_slots.get(_EDGE_A_PRIM, 0))
        steps_left = 50
        while env.flows and steps_left > 0:
            cur_s = btrdr_candidate_snapshot(env.observe(), processing_s=cfg.relay_processing_s)
            ord_k, act_k, _ = sample_round(env, model, cur_s, rng, "random", deterministic=True)
            res_k = env.step(act_k, order=ord_k)
            ep_cost += float(res_k.cost)
            peak_shared_slots = max(
                peak_shared_slots, int(res_k.snapshot.occupied_slots.get(_EDGE_A_PRIM, 0))
            )
            steps_left -= 1
        env_sum = env.summary()

        results[name] = {
            "p_b_share_after_a": float(probs_b1[b_share_slot]),
            "p_b_detour_after_a": float(probs_b1[b_bak_slot]),
            "shared_edge_pat_starts": int(env.edge_pat_starts[_EDGE_A_PRIM]),
            "shared_edge_peak_slots": peak_shared_slots,
            "network_pat_starts": env_sum["pat_starts"],
            "waiting_flow_seconds": env_sum["waiting_flow_seconds"],
            "total_cost": ep_cost,
            "completions": env_sum["completions"],
            "truncated": int(bool(env.flows)),
            "invalid": env_sum["invalid"],
            "train_last_loss": train_sum["last_update"]["loss"],
            "g0_flow_count": len(g0.flow_ids),
        }
    return results


def _run_contention_branch_job(job: dict) -> tuple[str, dict]:
    """子进程入口：独立训练并评测单个 contention 消融分支。"""
    b_name = job["b_name"]
    progress_label = job.get("progress_label", b_name)
    model, train_sum = train_multi_d_branch(
        progress_label,
        mode="contention",
        arch=job.get("arch", "r3_hetero"),
        ablate_share=job["ablate_share"],
        ablate_port=job["ablate_port"],
        d_values=job["d_values"],
        replicas_per_d=job["replicas_per_d"],
        updates=job["updates"],
        rollout_steps=job["rollout_steps"],
        epochs=job["epochs"],
        critic_extra_epochs=job["critic_extra_epochs"],
        hidden_dim=job["hidden_dim"],
        learning_rate=job["learning_rate"],
        critic_learning_rate=job["critic_learning_rate"],
        entropy_coefficient=job["entropy_coefficient"],
        gae_lambda=job["gae_lambda"],
        discount_rate=job["discount_rate"],
        normalize_per_env=job["normalize_per_env"],
        update_device=job["update_device"],
        prefix_baseline=job.get("prefix_baseline", False),
        seed=job["seed"],
        order_seed=job["seed"] + 10,
        verbose=job["verbose"],
        show_progress=job.get("show_progress", False),
        progress_queue=job.get("progress_queue"),
        output_dir=job["output_dir"],
    )
    curve = evaluate_flip_curve(model, d_values=job["d_values"])
    paired_diag = diagnose_a_first_signal(
        model, d_values=job["d_values"], discount_rate=job["discount_rate"]
    )
    return b_name, {
        "train_summary": train_sum,
        "flip_curve": curve,
        "paired_a_first_diagnostic": paired_diag,
    }


def _run_multiseed_branch_job(job: dict) -> tuple[str, int, dict]:
    """多种子进程池子任务包装器：返回 (分支名, 随机种子, 分支完整评测结果)。"""
    b_name, rep = _run_contention_branch_job(job)
    return b_name, int(job["seed"]), rep


def _run_share_eval_job(job: dict) -> dict:
    """子进程入口：独立训练并评测同边共享配对分支。"""
    return evaluate_share_branch(
        updates=job["updates"],
        rollout_steps=job["rollout_steps"],
        replicas_per_d=job["replicas_per_d"],
        hidden_dim=job["hidden_dim"],
        learning_rate=job["learning_rate"],
        critic_learning_rate=job["critic_learning_rate"],
        discount_rate=job["discount_rate"],
        update_device=job["update_device"],
        seed=job["seed"],
        show_progress=job.get("show_progress", False),
        progress_queue=job.get("progress_queue"),
    )


def run_gate2_verification(
    output_dir: Path | str,
    *,
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    replicas_per_d: int = 2,
    updates: int = 160,
    rollout_steps: int = 60,
    epochs: int = 4,
    critic_extra_epochs: int = 0,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    critic_learning_rate: float | None = 3e-3,
    entropy_coefficient: float = 0.012,
    gae_lambda: float = 0.99,
    discount_rate: float = 0.12,
    normalize_per_env: bool = True,
    update_device: str = "auto",
    parallel_branches: bool = True,
    seed: int = 17,
    verbose: bool = False,
    show_progress: bool = False,
) -> dict:
    """执行完整 Gate 2 机制核验、三分支跨 d 训练、翻转曲线评测、配对回报诊断与报告导出。"""
    out_path = Path(output_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"Gate 2 输出目录非空，请指定新目录：{out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    tf_verify = verify_tf_analytic_and_coverage(d_values=d_values)

    branches_spec = (
        ("hetero_full", False, False),
        ("wo_port", False, True),
        ("wo_share", True, False),
    )
    use_parallel = bool(parallel_branches and updates >= 10)
    worker_dev = "cpu" if (use_parallel and update_device == "auto") else update_device
    share_updates = min(30, updates)

    jobs = [
        {
            "b_name": b_name,
            "ablate_share": ab_share,
            "ablate_port": ab_port,
            "d_values": d_values,
            "replicas_per_d": replicas_per_d,
            "updates": updates,
            "rollout_steps": rollout_steps,
            "epochs": epochs,
            "critic_extra_epochs": critic_extra_epochs,
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "critic_learning_rate": critic_learning_rate,
            "entropy_coefficient": entropy_coefficient,
            "gae_lambda": gae_lambda,
            "discount_rate": discount_rate,
            "normalize_per_env": normalize_per_env,
            "update_device": worker_dev,
            "seed": seed,
            "verbose": verbose,
            "show_progress": bool(show_progress and not use_parallel),
            "output_dir": out_path / b_name,
        }
        for b_name, ab_share, ab_port in branches_spec
    ]
    share_job = {
        "updates": share_updates,
        "rollout_steps": rollout_steps,
        "replicas_per_d": replicas_per_d,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "critic_learning_rate": critic_learning_rate,
        "discount_rate": discount_rate,
        "update_device": worker_dev,
        "seed": seed,
        "show_progress": bool(show_progress and not use_parallel),
    }

# 多种子 Gate 2 分支定义：分支名 -> (编码器架构, ablate_share, ablate_port)
_BRANCH_SPECS: dict[str, tuple[str, bool, bool]] = {
    "hetero_full": ("r3_hetero", False, False),
    "wo_port": ("r3_hetero", False, True),
    "wo_share": ("r3_hetero", True, False),
    "attn_mappo": ("r2_attention", False, False),
}


def _drain_progress_queue(pqueue, pbar, *, block: bool) -> bool:
    """从跨进程进度队列消费一条（或阻塞等待一条）更新并刷新 tqdm 后缀。返回是否成功消费。"""
    try:
        item = pqueue.get(timeout=0.5) if block else pqueue.get_nowait()
    except queue.Empty:
        return False
    b_name, step_n, ev_v, _arr_ev_v, sat_v, sens_v = item
    pbar.update(step_n)
    pbar.set_postfix(
        branch=b_name,
        ev=f"{ev_v:.2f}",
        sat=f"{sat_v:.2f}",
        D=f"{sens_v:.2f}",
    )
    return True


def _run_parallel_jobs_with_progress(
    jobs: list[dict],
    *,
    fn,
    total_updates: int,
    desc: str,
    show_progress: bool,
    share_job: dict | None = None,
) -> tuple[list, object | None]:
    """在 4 进程池中并行执行分支任务，并在主进程统一维护带 ETA 的单条 tqdm 进度条。"""
    workers = max(1, min(4, len(jobs) + (1 if share_job is not None else 0)))
    if show_progress:
        with multiprocessing.Manager() as manager:
            pqueue = manager.Queue()
            for job in jobs:
                job["progress_queue"] = pqueue
            if share_job is not None:
                share_job["progress_queue"] = pqueue
            with ProcessPoolExecutor(max_workers=workers) as pool, make_progress(
                total=total_updates,
                desc=desc,
                unit="upd",
                enabled=True,
            ) as pbar:
                futs = [pool.submit(fn, j) for j in jobs]
                share_fut = pool.submit(_run_share_eval_job, share_job) if share_job is not None else None
                all_futs = futs + ([share_fut] if share_fut is not None else [])
                while True:
                    got = _drain_progress_queue(pqueue, pbar, block=True)
                    if not got and all(fut.done() for fut in all_futs):
                        break
                while _drain_progress_queue(pqueue, pbar, block=False):
                    pass
                results = [fut.result() for fut in futs]
                share_res = share_fut.result() if share_fut is not None else None
                return results, share_res
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, j) for j in jobs]
        share_fut = pool.submit(_run_share_eval_job, share_job) if share_job is not None else None
        results = [fut.result() for fut in futs]
        share_res = share_fut.result() if share_fut is not None else None
        return results, share_res


def _summarize_branch_seed_report(branch_name: str, seed: int, rep: dict) -> dict:
    """提取单个 (分支, 种子) 的翻转判据、饱和度与 d 敏感度摘要。"""
    curve = rep["flip_curve"]
    last = rep["train_summary"]["last_update"]
    low_d_rows = [r for r in curve if r["d_s"] < 2.0]
    high_d_rows = [r for r in curve if r["d_s"] > 2.0]
    detour_probs = [r["p_a_detour_a_first"] for r in curve]
    low_d_max_detour = max((r["p_a_detour_a_first"] for r in low_d_rows), default=1.0)
    low_d_min_prim = min((r["p_a_prim_a_first"] for r in low_d_rows), default=0.0)
    high_d_min_detour = min((r["p_a_detour_a_first"] for r in high_d_rows), default=0.0)
    detour_range = (max(detour_probs) - min(detour_probs)) if detour_probs else 1.0
    total_invalid = sum(r["invalid_random"] for r in curve)
    total_truncated = sum(r["truncated_episodes"] for r in curve)
    if branch_name == "wo_port":
        flip_passed = bool(detour_range < 0.05 and total_invalid == 0)
        strict_no_flip = bool(detour_range < 1e-5 and total_invalid == 0)
    else:
        flip_passed = bool(
            low_d_rows
            and high_d_rows
            and low_d_max_detour < 0.25
            and low_d_min_prim > 0.75
            and high_d_min_detour > 0.75
            and total_invalid == 0
        )
        strict_no_flip = None
    return {
        "branch": branch_name,
        "seed": seed,
        "flip_passed": flip_passed,
        "strict_no_flip_passed": strict_no_flip,
        "low_d_max_detour_prob": low_d_max_detour,
        "low_d_min_prim_prob": low_d_min_prim,
        "high_d_min_detour_prob": high_d_min_detour,
        "detour_prob_range": detour_range,
        "truncated_episodes": total_truncated,
        "invalid_random": total_invalid,
        "last_ev": float(last["explained_variance"]),
        "last_arr_ev": float(last["arrival_explained_variance"]),
        "last_mean_abs_u": float(last["actor_tanh_mean_abs_u"]),
        "last_sat_ratio": float(last["actor_tanh_sat_ratio"]),
        "last_d_sensitivity": float(last["a_first_d_sensitivity"]),
        "a_first_detour_probs": {str(r["d_s"]): round(r["p_a_detour_a_first"], 4) for r in curve},
        "a_first_prim_probs": {str(r["d_s"]): round(r["p_a_prim_a_first"], 4) for r in curve},
    }


def run_multiseed_gate2_check(
    output_dir: Path | str,
    *,
    seeds: tuple[int, ...] = (7, 17, 42, 73, 101),
    branches: tuple[str, ...] = ("hetero_full", "wo_port"),
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    replicas_per_d: int = 2,
    updates: int = 160,
    rollout_steps: int = 60,
    epochs: int = 4,
    critic_extra_epochs: int = 0,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    critic_learning_rate: float | None = 3e-3,
    entropy_coefficient: float = 0.012,
    gae_lambda: float = 0.99,
    discount_rate: float = 0.12,
    normalize_per_env: bool = True,
    update_device: str = "auto",
    parallel_branches: bool = True,
    prefix_baseline: bool = False,
    verbose: bool = False,
    show_progress: bool = False,
) -> dict:
    """在多种子上联合跑指定消融分支，汇总翻转成功率、饱和比例与 d 敏感度，实时刷新 tqdm ETA。"""
    for b_name in branches:
        if b_name not in _BRANCH_SPECS:
            raise ValueError(f"未知 Gate 2 分支名称：{b_name}")
    out_path = Path(output_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"Gate 2 多种子输出目录非空，请指定新目录：{out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    tf_verify = verify_tf_analytic_and_coverage(d_values=d_values)
    use_parallel = bool(parallel_branches and len(branches) * len(seeds) > 1 and updates >= 10)
    worker_dev = "cpu" if (use_parallel and update_device == "auto") else update_device

    jobs: list[dict] = []
    for b_name in branches:
        b_arch, ab_share, ab_port = _BRANCH_SPECS[b_name]
        for s in seeds:
            jobs.append(
                {
                    "b_name": b_name,
                    "progress_label": f"{b_name}@s{s}",
                    "arch": b_arch,
                    "ablate_share": ab_share,
                    "ablate_port": ab_port,
                    "d_values": d_values,
                    "replicas_per_d": replicas_per_d,
                    "updates": updates,
                    "rollout_steps": rollout_steps,
                    "epochs": epochs,
                    "critic_extra_epochs": critic_extra_epochs,
                    "hidden_dim": hidden_dim,
                    "learning_rate": learning_rate,
                    "critic_learning_rate": critic_learning_rate,
                    "entropy_coefficient": entropy_coefficient,
                    "gae_lambda": gae_lambda,
                    "discount_rate": discount_rate,
                    "normalize_per_env": normalize_per_env,
                    "update_device": worker_dev,
                    "prefix_baseline": prefix_baseline,
                    "seed": int(s),
                    "verbose": verbose,
                    "show_progress": bool(show_progress and not use_parallel),
                    "output_dir": out_path / b_name / f"seed_{s}",
                }
            )

    nested_reports: dict[str, dict[str, dict]] = {b_name: {} for b_name in branches}
    if use_parallel:
        total_updates = len(jobs) * updates
        raw_results, _ = _run_parallel_jobs_with_progress(
            jobs,
            fn=_run_multiseed_branch_job,
            total_updates=total_updates,
            desc="Gate2-MultiSeed",
            show_progress=show_progress,
        )
        for b_name, s, rep in raw_results:
            nested_reports[b_name][str(s)] = rep
    else:
        for j in jobs:
            b_name, s, rep = _run_multiseed_branch_job(j)
            nested_reports[b_name][str(s)] = rep

    seed_summaries: dict[str, list[dict]] = {}
    branch_agg: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for b_name in branches:
        rows_for_branch: list[dict] = []
        for s in seeds:
            rep = nested_reports[b_name][str(s)]
            rows_for_branch.append(_summarize_branch_seed_report(b_name, int(s), rep))
            for r in rep["flip_curve"]:
                csv_rows.append({"branch": b_name, "seed": int(s), **r})
        seed_summaries[b_name] = rows_for_branch
        pass_cnt = sum(1 for item in rows_for_branch if item["flip_passed"])
        branch_agg[b_name] = {
            "pass_count": pass_cnt,
            "total_seeds": len(rows_for_branch),
            "pass_rate": pass_cnt / len(rows_for_branch),
            "mean_last_sat_ratio": sum(item["last_sat_ratio"] for item in rows_for_branch)
            / len(rows_for_branch),
            "mean_last_abs_u": sum(item["last_mean_abs_u"] for item in rows_for_branch)
            / len(rows_for_branch),
            "mean_last_d_sensitivity": sum(item["last_d_sensitivity"] for item in rows_for_branch)
            / len(rows_for_branch),
        }

    report = {
        "tf_verify_passed": tf_verify["passed"],
        "seeds": [int(s) for s in seeds],
        "branches": list(branches),
        "branch_summary": branch_agg,
        "seed_summaries": seed_summaries,
        "details": nested_reports,
    }
    (out_path / "multiseed_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if csv_rows:
        with (out_path / "multiseed_flip_curve.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    return report


def run_gate2_verification(
    output_dir: Path | str,
    *,
    d_values: tuple[float, ...] = DEFAULT_D_VALUES,
    replicas_per_d: int = 2,
    updates: int = 160,
    rollout_steps: int = 60,
    epochs: int = 4,
    critic_extra_epochs: int = 0,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    critic_learning_rate: float | None = 3e-3,
    entropy_coefficient: float = 0.012,
    gae_lambda: float = 0.99,
    discount_rate: float = 0.12,
    normalize_per_env: bool = True,
    update_device: str = "auto",
    parallel_branches: bool = True,
    prefix_baseline: bool = False,
    seed: int = 17,
    verbose: bool = False,
    show_progress: bool = False,
) -> dict:
    """执行完整 Gate 2 机制核验、三分支跨 d 训练、翻转曲线评测、配对回报诊断与报告导出。"""
    out_path = Path(output_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"Gate 2 输出目录非空，请指定新目录：{out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    tf_verify = verify_tf_analytic_and_coverage(d_values=d_values)

    branches_spec = (
        ("hetero_full", False, False),
        ("wo_port", False, True),
        ("wo_share", True, False),
    )
    use_parallel = bool(parallel_branches and updates >= 10)
    worker_dev = "cpu" if (use_parallel and update_device == "auto") else update_device
    share_updates = min(30, updates)

    jobs = [
        {
            "b_name": b_name,
            "ablate_share": ab_share,
            "ablate_port": ab_port,
            "d_values": d_values,
            "replicas_per_d": replicas_per_d,
            "updates": updates,
            "rollout_steps": rollout_steps,
            "epochs": epochs,
            "critic_extra_epochs": critic_extra_epochs,
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "critic_learning_rate": critic_learning_rate,
            "entropy_coefficient": entropy_coefficient,
            "gae_lambda": gae_lambda,
            "discount_rate": discount_rate,
            "normalize_per_env": normalize_per_env,
            "update_device": worker_dev,
            "prefix_baseline": prefix_baseline,
            "seed": seed,
            "verbose": verbose,
            "show_progress": bool(show_progress and not use_parallel),
            "output_dir": out_path / b_name,
        }
        for b_name, ab_share, ab_port in branches_spec
    ]
    share_job = {
        "updates": share_updates,
        "rollout_steps": rollout_steps,
        "replicas_per_d": replicas_per_d,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "critic_learning_rate": critic_learning_rate,
        "discount_rate": discount_rate,
        "update_device": worker_dev,
        "seed": seed,
        "show_progress": bool(show_progress and not use_parallel),
    }

    branch_reports: dict[str, dict] = {}
    csv_rows: list[dict] = []
    if use_parallel:
        total_updates = len(branches_spec) * updates + 2 * share_updates
        raw_results, share_eval = _run_parallel_jobs_with_progress(
            jobs,
            fn=_run_contention_branch_job,
            total_updates=total_updates,
            desc="Gate2",
            show_progress=show_progress,
            share_job=share_job,
        )
        for b_name, rep in raw_results:
            branch_reports[b_name] = rep
    else:
        for j in jobs:
            b_name, rep = _run_contention_branch_job(j)
            branch_reports[b_name] = rep
        share_eval = _run_share_eval_job(share_job)

    for b_name, _, _ in branches_spec:
        for row in branch_reports[b_name]["flip_curve"]:
            csv_rows.append({"branch": b_name, **row})

    # Gate 2 硬验收判据：
    # 1) d < 2 时不仅要求 P(A绕行) < 0.25，还同时要求 P(A首选) > 0.75（防止高 KEEP 假阳性）；
    # 2) d > 2 时要求 P(A绕行) > 0.75；
    # 3) w/o m^port 跨 d 极差 < 1e-5；
    # 4) 零物理违例且完整模型无截尾轨迹。
    full_curve = branch_reports["hetero_full"]["flip_curve"]
    wo_port_curve = branch_reports["wo_port"]["flip_curve"]
    low_d_rows = [r for r in full_curve if r["d_s"] < 2.0]
    high_d_rows = [r for r in full_curve if r["d_s"] > 2.0]
    low_d_detour_probs = [r["p_a_detour_a_first"] for r in low_d_rows]
    low_d_prim_probs = [r["p_a_prim_a_first"] for r in low_d_rows]
    high_d_detour_probs = [r["p_a_detour_a_first"] for r in high_d_rows]
    wo_port_probs = [r["p_a_detour_a_first"] for r in wo_port_curve]
    wo_port_range = max(wo_port_probs) - min(wo_port_probs)

    total_eval_invalid = sum(
        row["invalid_random"] for row in csv_rows
    ) + sum(item["invalid"] for item in share_eval.values())
    full_truncated = sum(r["truncated_episodes"] for r in full_curve) + int(
        share_eval["hetero_full"]["truncated"]
    )

    verdict = {
        "tf_verify_passed": tf_verify["passed"],
        "hetero_flip_passed": bool(
            low_d_detour_probs
            and low_d_prim_probs
            and high_d_detour_probs
            and max(low_d_detour_probs) < 0.25
            and min(low_d_prim_probs) > 0.75
            and min(high_d_detour_probs) > 0.75
        ),
        "wo_port_no_flip_passed": wo_port_range < 1e-5,
        "no_truncation_passed": full_truncated == 0,
        "zero_violations_passed": total_eval_invalid == 0 and tf_verify["total_invalid"] == 0,
        "hetero_low_d_max_detour_prob": max(low_d_detour_probs) if low_d_detour_probs else None,
        "hetero_low_d_min_prim_prob": min(low_d_prim_probs) if low_d_prim_probs else None,
        "hetero_high_d_min_detour_prob": min(high_d_detour_probs) if high_d_detour_probs else None,
        "wo_port_detour_prob_range": wo_port_range,
        "hetero_truncated_episodes": full_truncated,
    }
    verdict["all_passed"] = (
        verdict["tf_verify_passed"]
        and verdict["hetero_flip_passed"]
        and verdict["wo_port_no_flip_passed"]
        and verdict["no_truncation_passed"]
        and verdict["zero_violations_passed"]
    )

    report = {
        "verdict": verdict,
        "tf_verify": tf_verify,
        "branches": branch_reports,
        "share_eval": share_eval,
    }
    (out_path / "gate2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if csv_rows:
        with (out_path / "flip_curve.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="运行论文 v12 Phase 2（Gate 2）两流验证与消息消融实验")
    parser.add_argument("--output", type=Path, required=True, help="Gate 2 实验输出目录")
    parser.add_argument("--replicas-per-d", type=int, default=2)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--rollout-steps", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--critic-extra-epochs", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--critic-lr", type=float, default=3e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.012)
    parser.add_argument("--gae-lambda", type=float, default=0.99)
    parser.add_argument("--discount-rate", type=float, default=0.12)
    parser.add_argument("--pool-env-advantage", action="store_true", help="跨全组 d 混合标准化优势（默认按单环境独立标准化）")
    parser.add_argument("--prefix-baseline", action="store_true", help="启用同轮前序决策专属顺序价值基线")
    parser.add_argument("--update-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-parallel-branches", action="store_true", help="禁用多分支进程池并行执行")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="指定多个随机种子执行批量验收")
    parser.add_argument(
        "--branches",
        nargs="+",
        choices=("hetero_full", "wo_port", "wo_share", "attn_mappo"),
        default=None,
        help="多种子模式下仅运行指定分支",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="关闭实时进度条显示")
    args = parser.parse_args(argv)

    if args.seeds is not None or args.branches is not None:
        seeds = tuple(args.seeds) if args.seeds is not None else (args.seed,)
        branches = tuple(args.branches) if args.branches is not None else ("hetero_full", "wo_port")
        report = run_multiseed_gate2_check(
            args.output,
            seeds=seeds,
            branches=branches,
            replicas_per_d=args.replicas_per_d,
            updates=args.updates,
            rollout_steps=args.rollout_steps,
            epochs=args.epochs,
            critic_extra_epochs=args.critic_extra_epochs,
            hidden_dim=args.hidden_dim,
            learning_rate=args.lr,
            critic_learning_rate=args.critic_lr,
            entropy_coefficient=args.entropy_coef,
            gae_lambda=args.gae_lambda,
            discount_rate=args.discount_rate,
            normalize_per_env=not args.pool_env_advantage,
            update_device=args.update_device,
            parallel_branches=not args.no_parallel_branches,
            prefix_baseline=args.prefix_baseline,
            verbose=args.verbose,
            show_progress=not args.no_progress,
        )
        brief = {
            "output": str(args.output.resolve()),
            "tf_verify_passed": report["tf_verify_passed"],
            "branch_summary": report["branch_summary"],
            "seed_summaries": report["seed_summaries"],
        }
        print(json.dumps(brief, ensure_ascii=False, indent=2, allow_nan=False))
        return

    report = run_gate2_verification(
        args.output,
        replicas_per_d=args.replicas_per_d,
        updates=args.updates,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        critic_extra_epochs=args.critic_extra_epochs,
        hidden_dim=args.hidden_dim,
        learning_rate=args.lr,
        critic_learning_rate=args.critic_lr,
        entropy_coefficient=args.entropy_coef,
        gae_lambda=args.gae_lambda,
        discount_rate=args.discount_rate,
        normalize_per_env=not args.pool_env_advantage,
        update_device=args.update_device,
        parallel_branches=not args.no_parallel_branches,
        prefix_baseline=args.prefix_baseline,
        seed=args.seed,
        verbose=args.verbose,
        show_progress=not args.no_progress,
    )
    brief = {
        "output": str(args.output.resolve()),
        "verdict": report["verdict"],
        "hetero_full_a_first_probs": {
            str(r["d_s"]): {
                "prim": round(r["p_a_prim_a_first"], 4),
                "detour": round(r["p_a_detour_a_first"], 4),
                "keep": round(r["p_a_keep_a_first"], 4),
            }
            for r in report["branches"]["hetero_full"]["flip_curve"]
        },
        "wo_port_a_first_detour_probs": {
            str(r["d_s"]): round(r["p_a_detour_a_first"], 4)
            for r in report["branches"]["wo_port"]["flip_curve"]
        },
        "wo_share_a_first_detour_probs": {
            str(r["d_s"]): round(r["p_a_detour_a_first"], 4)
            for r in report["branches"]["wo_share"]["flip_curve"]
        },
        "share_eval": report["share_eval"],
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
