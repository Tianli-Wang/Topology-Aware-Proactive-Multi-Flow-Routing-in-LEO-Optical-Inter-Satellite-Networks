"""论文 v12 Phase 3 巨型星座主表实验（Main-Perf）、吞吐基准与本地端到端验证流水线。

提供四个子命令（`python -m leo_routing.experiment.phase3 <subcommand>`）：
1. benchmark：量化 1,584 星向量化几何预计算、单步 observe() / BTRDR 搜索 / 紧凑构图耗时、
   CPU 多进程（1 vs N）采样加速比，以及 CUDA 合批反向传播耗时与显存峰值；
2. train：按方法名调度并行训练（hetero_mappo / attn_mappo / wo_port / wo_share /
   wo_peer_msg / wo_lookahead / dga_ies / grouting），原生支持 --workers 多进程采样与 --device cuda 更新；
3. eval：在配对种子上并行评估 btrdr_rand 与多个已训练检查点，自动校验外生到达指纹一致
   与零违例，汇总 Main-Perf 全套 Section VI-C 指标表与 CSV/JSON；
4. smoke：一键在真实 1,584 星 + 36 热门 OD 场景上用本地 GPU + 多核 CPU 跑通全部 5 个方法。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot, has_cpp_btrdr
from leo_routing.core.progress import make_progress
from leo_routing.learning.dga_ies import DGAIESTrainConfig, train_dga_ies
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.grouting import GRoutingTrainConfig, train_grouting
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import (
    ParallelRolloutPool,
    apply_training_shaping_weights,
    build_env_from_raw,
    evaluate_methods_parallel,
    train_parallel_mappo,
    update_mappo_from_rollouts,
    write_eval_outputs,
)
from leo_routing.learning.proto_order import (
    CentJointTrainConfig,
    ParallelArbTrainConfig,
    train_cent_joint,
    train_parallel_arb,
)
from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params


def _load_raw_config(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) - {"environment", "training", "scenario", "baselines"}:
        raise ValueError("Phase 3 配置顶层键仅允许 environment / training / scenario / baselines")
    return data


def _build_mappo_config(
    raw: dict,
    method: str,
    *,
    seed: int,
    updates: int | None,
    rollout_steps: int | None,
    device: str,
) -> TrainConfig:
    params = dict(raw.get("training", {}))
    params["seed"] = int(seed)
    params["device"] = device
    if updates is not None:
        params["updates"] = int(updates)
    if rollout_steps is not None:
        params["rollout_steps"] = int(rollout_steps)
    if method == "hetero_mappo":
        params.update(arch="r3_hetero", ablate_share=False, ablate_port=False, use_lookahead=True)
    elif method == "attn_mappo":
        params.update(arch="r2_attention", ablate_share=False, ablate_port=False, use_lookahead=True)
    elif method == "wo_port":
        params.update(arch="r3_hetero", ablate_share=False, ablate_port=True, use_lookahead=True)
    elif method == "wo_share":
        params.update(arch="r3_hetero", ablate_share=True, ablate_port=False, use_lookahead=True)
    elif method == "wo_peer_msg":
        params.update(arch="r3_hetero", ablate_share=True, ablate_port=True, use_lookahead=True)
    elif method == "wo_lookahead":
        params.update(arch="r3_hetero", ablate_share=False, ablate_port=False, use_lookahead=False)
    elif method == "seq_arrival":
        params.update(arch="r3_hetero", order_mode="arrival", clip_mode="per_flow", use_lookahead=True)
    elif method == "joint_clip":
        params.update(arch="r3_hetero", order_mode="random", clip_mode="joint", use_lookahead=True)
    else:
        raise ValueError(f"未知 MAPPO 分支方法：{method}")
    return TrainConfig(**params)


def run_benchmark(
    config_path: Path,
    *,
    workers: int = 4,
    rollout_steps: int = 8,
    device: str = "auto",
    warmup_steps: int = 20,
    show_progress: bool = True,
) -> dict:
    """全面压测 1,584 星场景几何建表、BTRDR 搜索、多进程加速比与 GPU 显存峰值。"""
    raw = _load_raw_config(config_path)

    with make_progress(
        total=6,
        desc=f"benchmark(w={workers})",
        unit="stage",
        enabled=show_progress,
        mininterval=0.1,
    ) as pbar:
        # 1. 测量几何初始化 + 环境构造耗时
        pbar.set_postfix(stage="env_init", refresh=False)
        t0 = perf_counter()
        env = build_env_from_raw(7, raw)
        env_init_s = perf_counter() - t0
        pbar.update(1)

        # 预跑 warmup_steps 步积累并发流后再测稳态单步耗时
        pbar.set_postfix(stage="warmup", refresh=False)
        from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy

        warm_policy = BTRDRRandPolicy(order_seed=17)
        snap = env.observe()
        for _ in range(warmup_steps):
            res = warm_policy.step(env, snap)
            snap = res.snapshot
        pbar.update(1)

        pbar.set_postfix(stage="profile_step", refresh=False)
        obs_ms = []
        btrdr_ms = []
        compact_graph_ms = []
        for _ in range(5):
            t_obs = perf_counter()
            s = env.observe()
            obs_ms.append((perf_counter() - t_obs) * 1000.0)

            t_cand = perf_counter()
            s_cand = btrdr_candidate_snapshot(
                s,
                processing_s=env.config.relay_processing_s,
                max_paths=env.config.max_paths,
                use_lookahead=True,
                max_hops=env.config.max_hops,
            )
            btrdr_ms.append((perf_counter() - t_cand) * 1000.0)

            t_gr = perf_counter()
            g = build_hetero_graph(
                s_cand, allow_cancel=True, use_lookahead=True, compact_edges=True
            )
            compact_graph_ms.append((perf_counter() - t_gr) * 1000.0)
        pbar.update(1)

        # 2. 测量 workers=1 vs workers=N 并行采样加速比及 CUDA 合批更新速度与显存
        resolved_dev = (
            "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        )
        if resolved_dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("benchmark 指定了 device=cuda 但当前环境 CUDA 不可用")
        base_cfg = _build_mappo_config(
            raw, "hetero_mappo", seed=7, updates=1, rollout_steps=rollout_steps, device=resolved_dev
        )
        model = build_actor_critic(arch="r3_hetero", hidden_dim=base_cfg.hidden_dim).to(resolved_dev)
        ap, cp = split_actor_critic_params(model)
        ao = torch.optim.Adam(ap, lr=base_cfg.learning_rate)
        co = torch.optim.Adam(cp, lr=base_cfg.learning_rate)

        pbar.set_postfix(stage="collect_w1", refresh=False)
        with ParallelRolloutPool(raw, base_cfg, num_workers=1) as pool1:
            t_w1 = perf_counter()
            r1, _ = pool1.collect(model, rollout_steps)
            collect_w1_s = perf_counter() - t_w1
        pbar.update(1)

        pbar.set_postfix(stage=f"collect_w{workers}", refresh=False)
        with ParallelRolloutPool(raw, base_cfg, num_workers=workers, phase_stride_s=30.0) as pooln:
            t_wn = perf_counter()
            rn, _ = pooln.collect(model, rollout_steps)
            collect_wn_s = perf_counter() - t_wn
        pbar.update(1)

        pbar.set_postfix(stage="cuda_update", refresh=False)
        t_upd = perf_counter()
        upd_diag = update_mappo_from_rollouts(model, ao, co, ap, cp, rn, base_cfg)
        update_s = perf_counter() - t_upd
        pbar.update(1)

    total_transitions_w1 = rollout_steps
    total_transitions_wn = rollout_steps * workers
    w1_rate = total_transitions_w1 / max(collect_w1_s, 1e-6)
    wn_rate = total_transitions_wn / max(collect_wn_s, 1e-6)

    report = {
        "config": str(config_path),
        "btrdr_backend": "cpp_btrdr_search" if has_cpp_btrdr() else "python_fallback",
        "satellites": env.geometry.n_sat if hasattr(env.geometry, "n_sat") else len(env.geometry.nodes),
        "total_links_registered": len(env.geometry.edges),
        "active_flows_after_warmup": len(env.flows),
        "compact_graph_edges": int(g.edge_features.shape[0]),
        "compact_graph_demands": int(g.demand_flow_idx.shape[0]),
        "env_init_seconds": env_init_s,
        "mean_observe_ms": sum(obs_ms) / len(obs_ms),
        "mean_btrdr_ms": sum(btrdr_ms) / len(btrdr_ms),
        "mean_compact_graph_ms": sum(compact_graph_ms) / len(compact_graph_ms),
        "workers_benchmark": {
            "rollout_steps_per_worker": rollout_steps,
            "w1_collect_seconds": collect_w1_s,
            "w1_steps_per_second": w1_rate,
            "wn_workers": workers,
            "wn_collect_seconds": collect_wn_s,
            "wn_steps_per_second": wn_rate,
            "throughput_speedup": wn_rate / max(w1_rate, 1e-6),
        },
        "gpu_update_benchmark": {
            "device": resolved_dev,
            "gpu_name": torch.cuda.get_device_name(0) if resolved_dev == "cuda" else "cpu",
            "batch_rollout_steps": total_transitions_wn,
            "update_seconds": update_s,
            "peak_vram_mb": upd_diag["peak_vram_mb"],
            "mean_k_flows": upd_diag["mean_k_flows"],
        },
    }
    return report


def _ensure_cpp_backend(require_cpp: bool) -> str:
    """检查当前激活的 BTRDR 搜索后端；启用严格模式时缺失原生扩展直接报错。"""
    backend = "cpp_btrdr_search" if has_cpp_btrdr() else "python_fallback"
    if require_cpp and backend != "cpp_btrdr_search":
        raise RuntimeError(
            "已启用 --require-cpp，但 C++17 扩展 btrdr_search 未加载；请先运行 python setup.py build_ext --inplace。"
        )
    return backend


def run_train_method(
    config_path: Path,
    method: str,
    output_dir: Path,
    *,
    workers: int = 4,
    seed: int = 7,
    updates: int | None = None,
    rollout_steps: int | None = None,
    device: str = "auto",
    phase_stride_s: float = 30.0,
    population_size: int | None = None,
    show_progress: bool = True,
    checkpoint_updates: tuple[int, ...] = (),
) -> dict:
    """按方法名称启动 Phase 3 并行训练并落盘标准检查点。"""
    raw = _load_raw_config(config_path)
    tr_raw = dict(raw.get("training", {}))

    if method in (
        "hetero_mappo",
        "attn_mappo",
        "wo_port",
        "wo_share",
        "wo_peer_msg",
        "wo_lookahead",
        "seq_arrival",
        "joint_clip",
    ):
        cfg = _build_mappo_config(
            raw, method, seed=seed, updates=updates, rollout_steps=rollout_steps, device=device
        )
        # 打印解析后的生效参数，保证 WebUI 日志与实际训练检查点使用同一口径。
        print("[mappo_protocol] " + json.dumps(dict(
            gae_mode="physical" if cfg.gae_decay_rate is not None else "event",
            gae_decay_rate=cfg.gae_decay_rate, gae_lambda=cfg.gae_lambda,
            rollout_steps=cfg.rollout_steps, rollout_physical_seconds=cfg.rollout_physical_seconds,
            rollout_event_cap=cfg.rollout_event_cap, train_event_budget=cfg.train_event_budget,
            btrdr_residual_prior=cfg.btrdr_residual_prior,
            safe_keep_min_life_s=cfg.safe_keep_min_life_s,
            dynamic_worker_steps=cfg.dynamic_worker_steps,
            physical_window_schedule=cfg.physical_window_schedule,
            async_rollout_overlap=cfg.async_rollout_overlap,
            async_clip_epsilon=cfg.async_clip_epsilon,
            train_switch_exempt_proactive_s=cfg.train_switch_exempt_proactive_s,
            bc_warmup_steps=cfg.bc_warmup_steps, train_switch_weight=cfg.train_switch_weight,
            critic_warmup_updates=cfg.critic_warmup_updates,
            critic_warmup_events=cfg.critic_warmup_events,
            actor_equal_active_event_weight=cfg.actor_equal_active_event_weight,
            enable_critic_comp_readout=cfg.enable_critic_comp_readout,
        ), ensure_ascii=False), flush=True)
        return train_parallel_mappo(
            raw,
            cfg,
            output_dir,
            num_workers=workers,
            phase_stride_s=phase_stride_s,
            show_progress=show_progress,
            checkpoint_updates=checkpoint_updates,
        )

    if checkpoint_updates:
        raise ValueError("阶段检查点仅支持 MAPPO 训练方法")

    # 其余学习基线同样在训练期应用一致的 shaping 权重，保证训练激励对齐而 eval 保持纯净 v12 口径
    train_raw = apply_training_shaping_weights(
        raw,
        switch_weight=tr_raw.get("train_switch_weight"),
        pat_start_weight=tr_raw.get("train_pat_start_weight"),
    )

    if method == "parallel_arb":
        p_cfg = ParallelArbTrainConfig(
            rollout_steps=int(rollout_steps or tr_raw.get("rollout_steps", 16)),
            updates=int(updates or tr_raw.get("updates", 20)),
            epochs=int(tr_raw.get("epochs", 2)),
            hidden_dim=int(tr_raw.get("hidden_dim", 64)),
            learning_rate=float(tr_raw.get("learning_rate", 3e-4)),
            discount_rate=float(tr_raw.get("discount_rate", 0.01)),
            seed=int(seed),
            use_lookahead=bool(tr_raw.get("use_lookahead", True)),
            device=device,
            critic_steady_state_init=bool(tr_raw.get("critic_steady_state_init", False)),
        )
        return train_parallel_arb(
            train_raw,
            p_cfg,
            output_dir,
            num_workers=workers,
            phase_stride_s=phase_stride_s,
            show_progress=show_progress,
        )

    if method == "cent_joint":
        c_cfg = CentJointTrainConfig(
            rollout_steps=int(rollout_steps or tr_raw.get("rollout_steps", 16)),
            updates=int(updates or tr_raw.get("updates", 20)),
            epochs=int(tr_raw.get("epochs", 2)),
            hidden_dim=int(tr_raw.get("hidden_dim", 64)),
            learning_rate=float(tr_raw.get("learning_rate", 3e-4)),
            discount_rate=float(tr_raw.get("discount_rate", 0.01)),
            seed=int(seed),
            use_lookahead=bool(tr_raw.get("use_lookahead", True)),
            device=device,
            critic_steady_state_init=bool(tr_raw.get("critic_steady_state_init", False)),
        )
        return train_cent_joint(
            train_raw,
            c_cfg,
            output_dir,
            num_workers=workers,
            phase_stride_s=phase_stride_s,
            show_progress=show_progress,
        )

    if method == "grouting":
        g_cfg = GRoutingTrainConfig(
            rollout_steps=int(rollout_steps or tr_raw.get("rollout_steps", 16)),
            updates=int(updates or tr_raw.get("updates", 20)),
            hidden_dim=int(tr_raw.get("hidden_dim", 64)),
            discount_rate=float(tr_raw.get("discount_rate", 0.01)),
            seed=int(seed),
            order_seed=int(tr_raw.get("order_seed", 17)),
            order_mode=str(tr_raw.get("order_mode", "random")),
            use_lookahead=bool(tr_raw.get("use_lookahead", True)),
            device=device,
        )
        return train_grouting(
            train_raw,
            g_cfg,
            output_dir,
            num_workers=workers,
            phase_stride_s=phase_stride_s,
            show_progress=show_progress,
        )

    if method == "dga_ies":
        # 未显式指定种群大小时按 workers 对齐偶种群，保证 DGA-IES 与 MAPPO 环境交互步数口径一致
        raw_pop = tr_raw.get("population_size")
        eff_pop_size = (
            int(population_size)
            if population_size is not None
            else (int(raw_pop) if raw_pop is not None else max(2, (int(workers) // 2) * 2))
        )
        d_cfg = DGAIESTrainConfig(
            rollout_steps=int(rollout_steps or tr_raw.get("rollout_steps", 16)),
            updates=int(updates or tr_raw.get("updates", 20)),
            population_size=eff_pop_size,
            hidden_dim=int(tr_raw.get("hidden_dim", 64)),
            discount_rate=float(tr_raw.get("discount_rate", 0.01)),
            seed=int(seed),
            order_seed=int(tr_raw.get("order_seed", 17)),
            order_mode=str(tr_raw.get("order_mode", "random")),
            use_lookahead=bool(tr_raw.get("use_lookahead", True)),
            device="cpu",
        )
        return train_dga_ies(
            train_raw,
            d_cfg,
            output_dir,
            num_workers=workers,
            phase_stride_s=phase_stride_s,
            show_progress=show_progress,
        )

    raise ValueError(f"未知训练方法：{method}")


def run_local_smoke(
    config_path: Path,
    output_dir: Path,
    *,
    workers: int = 4,
    device: str = "cuda",
    updates: int = 4,
    rollout_steps: int = 8,
    eval_until_s: float = 30.0,
    max_eval_steps: int = 120,
    eval_seeds: list[int] | None = None,
    show_progress: bool = True,
) -> dict:
    """在真实 1,584 星场景端到端验证 5 类对比方法训练（CUDA+多进程）、加载与配对评估。"""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"smoke 输出目录非空，请指定新目录：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = _load_raw_config(config_path)

    trained_methods = ("hetero_mappo", "attn_mappo", "grouting", "dga_ies")
    train_summaries = {}
    eval_specs: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True}
    }

    for m in trained_methods:
        m_dir = output_dir / "checkpoints" / m
        train_summaries[m] = run_train_method(
            config_path,
            m,
            m_dir,
            workers=workers,
            seed=7,
            updates=updates,
            rollout_steps=rollout_steps,
            device=device,
            phase_stride_s=30.0,
            population_size=8,
            show_progress=show_progress,
        )
        eval_specs[m] = {"kind": "checkpoint", "path": str((m_dir / "checkpoint.pt").resolve())}

    seeds = eval_seeds or [101, 102]
    eval_report = evaluate_methods_parallel(
        raw,
        eval_specs,
        seeds,
        until_s=eval_until_s,
        max_steps=max_eval_steps,
        order_seeds=[17],
        num_workers=workers,
        show_progress=show_progress,
    )
    write_eval_outputs(eval_report, output_dir / "eval")

    report = {
        "status": "passed"
        if (eval_report["total_invalid"] == 0 and eval_report["paired_arrivals_verified"])
        else "failed",
        "config": str(config_path),
        "workers": workers,
        "device": device,
        "train_summaries": {
            k: {
                "algorithm": v["algorithm"],
                "resolved_device": v["resolved_device"],
                "total_wall_seconds": v["total_wall_seconds"],
                "total_steps": v["total_steps"],
                "last_update": v["last_update"],
            }
            for k, v in train_summaries.items()
        },
        "eval_summary": eval_report["summary"],
        "paired_arrivals_verified": eval_report["paired_arrivals_verified"],
        "total_invalid": eval_report["total_invalid"],
    }
    (output_dir / "smoke_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def run_proto_smoke(
    config_path: Path,
    output_dir: Path,
    *,
    workers: int = 4,
    device: str = "cuda",
    updates: int = 3,
    rollout_steps: int = 6,
    eval_until_s: float = 30.0,
    max_eval_steps: int = 120,
    eval_seeds: list[int] | None = None,
    show_progress: bool = True,
) -> dict:
    """在 1,584 星场景验证 Proto-Order 五组协议对照及 Main-Perf 计算时延对照。"""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"proto-smoke 输出目录非空，请指定新目录：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = _load_raw_config(config_path)

    proto_methods = ("hetero_mappo", "seq_arrival", "joint_clip", "parallel_arb", "cent_joint")
    train_summaries = {}
    eval_specs: dict[str, dict] = {}
    for m in proto_methods:
        m_dir = output_dir / "checkpoints" / m
        train_summaries[m] = run_train_method(
            config_path,
            m,
            m_dir,
            workers=workers,
            seed=7,
            updates=updates,
            rollout_steps=rollout_steps,
            device=device,
            phase_stride_s=30.0,
            show_progress=show_progress,
        )
        eval_specs[m] = {"kind": "checkpoint", "path": str((m_dir / "checkpoint.pt").resolve())}

    seeds = eval_seeds or [101, 102]
    proto_eval = evaluate_methods_parallel(
        raw,
        eval_specs,
        seeds,
        until_s=eval_until_s,
        max_steps=max_eval_steps,
        order_seeds=[17],
        num_workers=workers,
        compute_delay_mode="none",
        show_progress=show_progress,
    )
    write_eval_outputs(proto_eval, output_dir / "proto_eval")

    # 额外验证 Main-Perf 计入整轮计算延迟对照（per_flow 延迟模型 + measured 实测模型）
    delay_eval = evaluate_methods_parallel(
        raw,
        {
            "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True},
            "hetero_mappo": eval_specs["hetero_mappo"],
        },
        seeds,
        until_s=eval_until_s,
        max_steps=max_eval_steps,
        order_seeds=[17],
        num_workers=workers,
        compute_delay_mode="per_flow",
        per_flow_delay_ms=15.0,
        show_progress=show_progress,
    )
    write_eval_outputs(delay_eval, output_dir / "compute_delay_eval")

    ordered_invalid = sum(
        r["invalid"]
        for r in proto_eval["runs"]
        if r["method"] in ("hetero_mappo", "seq_arrival", "joint_clip", "cent_joint")
    )
    delay_total_s = sum(r["compute_delay_total_s"] for r in delay_eval["runs"])
    passed = (
        proto_eval["paired_arrivals_verified"]
        and delay_eval["paired_arrivals_verified"]
        and ordered_invalid == 0
        and delay_eval["total_invalid"] == 0
        and delay_total_s > 0.0
    )
    report = {
        "status": "passed" if passed else "failed",
        "config": str(config_path),
        "workers": workers,
        "device": device,
        "ordered_proto_invalid": ordered_invalid,
        "compute_delay_eval_invalid": delay_eval["total_invalid"],
        "compute_delay_total_s_across_runs": delay_total_s,
        "proto_summary": proto_eval["summary"],
        "compute_delay_summary": delay_eval["summary"],
        "train_summaries": {
            k: {
                "algorithm": v["algorithm"],
                "resolved_device": v["resolved_device"],
                "total_wall_seconds": v["total_wall_seconds"],
                "last_update": v["last_update"],
            }
            for k, v in train_summaries.items()
        },
    }
    (output_dir / "proto_smoke_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="论文 v12 Phase 3 巨型星座主表实验与基准测试")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="测算 1584 星单步耗时、多进程采样加速比与 GPU 显存")
    p_bench.add_argument("--config", type=Path, default=Path("configs/v12_phase3_local_smoke.json"))
    p_bench.add_argument("--workers", type=int, default=4)
    p_bench.add_argument("--rollout-steps", type=int, default=8)
    p_bench.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p_bench.add_argument("--require-cpp", action="store_true", help="强制要求 C++17 btrdr_search 后端已加载")
    p_bench.add_argument("--no-progress", action="store_true")

    p_train = sub.add_parser("train", help="按方法名执行 Phase 3 并行训练")
    p_train.add_argument("--config", type=Path, required=True)
    p_train.add_argument(
        "--method",
        required=True,
        choices=(
            "hetero_mappo",
            "attn_mappo",
            "wo_port",
            "wo_share",
            "wo_peer_msg",
            "wo_lookahead",
            "seq_arrival",
            "joint_clip",
            "parallel_arb",
            "cent_joint",
            "dga_ies",
            "grouting",
        ),
    )
    p_train.add_argument("--output", type=Path, required=True)
    p_train.add_argument("--workers", type=int, default=4)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--updates", type=int, default=None)
    p_train.add_argument("--checkpoint-updates", type=int, nargs="+", default=(),
                         help="额外保存指定更新后的权重，0 表示 BC 结束")
    p_train.add_argument("--rollout-steps", type=int, default=None)
    p_train.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="DGA-IES 种群大小；未指定时按 workers 对齐，保证环境交互步数预算与 MAPPO 一致",
    )
    p_train.add_argument("--phase-stride-s", type=float, default=30.0)
    p_train.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p_train.add_argument("--require-cpp", action="store_true", help="强制要求 C++17 btrdr_search 后端已加载")
    p_train.add_argument("--no-progress", action="store_true")

    p_eval = sub.add_parser("eval", help="在配对种子上并行评估全部基线与检查点")
    p_eval.add_argument("--config", type=Path, required=True)
    p_eval.add_argument("--output", type=Path, required=True)
    p_eval.add_argument("--checkpoint", action="append", default=[], help="格式 NAME=PATH")
    p_eval.add_argument("--include-btrdr-rand", action="store_true", default=True)
    p_eval.add_argument("--no-btrdr-rand", action="store_true")
    p_eval.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p_eval.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    p_eval.add_argument("--until", type=float, default=600.0)
    p_eval.add_argument("--steps", type=int, default=120)
    p_eval.add_argument("--max-steps", type=int, default=None)
    p_eval.add_argument("--use-steps", action="store_true")
    p_eval.add_argument("--compute-delay-mode", choices=("none", "measured", "per_flow"), default="none")
    p_eval.add_argument("--compute-delay-scale", type=float, default=1.0)
    p_eval.add_argument("--per-flow-delay-ms", type=float, default=15.0)
    p_eval.add_argument("--base-delay-ms", type=float, default=5.0)
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument("--require-cpp", action="store_true", help="强制要求 C++17 btrdr_search 后端已加载")
    p_eval.add_argument("--no-progress", action="store_true")

    p_smoke = sub.add_parser("smoke", help="本地 1584 星五方方法端到端验证（CUDA + 多进程）")
    p_smoke.add_argument("--config", type=Path, default=Path("configs/v12_phase3_local_smoke.json"))
    p_smoke.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / f"phase3_smoke_{datetime.now():%Y%m%d_%H%M%S}",
    )
    p_smoke.add_argument("--workers", type=int, default=4)
    p_smoke.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    p_smoke.add_argument("--updates", type=int, default=4)
    p_smoke.add_argument("--rollout-steps", type=int, default=8)
    p_smoke.add_argument("--eval-until", type=float, default=30.0)
    p_smoke.add_argument("--max-eval-steps", type=int, default=120)
    p_smoke.add_argument("--no-progress", action="store_true")

    p_proto = sub.add_parser("proto-smoke", help="验证 Proto-Order 执行协议对照与计算时延对照")
    p_proto.add_argument("--config", type=Path, default=Path("configs/v12_phase3_local_smoke.json"))
    p_proto.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / f"phase3_proto_smoke_{datetime.now():%Y%m%d_%H%M%S}",
    )
    p_proto.add_argument("--workers", type=int, default=4)
    p_proto.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    p_proto.add_argument("--updates", type=int, default=3)
    p_proto.add_argument("--rollout-steps", type=int, default=6)
    p_proto.add_argument("--eval-until", type=float, default=30.0)
    p_proto.add_argument("--max-eval-steps", type=int, default=120)
    p_proto.add_argument("--no-progress", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        _ensure_cpp_backend(bool(args.require_cpp))
        rep = run_benchmark(
            args.config,
            workers=args.workers,
            rollout_steps=args.rollout_steps,
            device=args.device,
            show_progress=not args.no_progress,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.command == "train":
        backend = _ensure_cpp_backend(bool(args.require_cpp))
        print(f"[phase3] train method={args.method} btrdr_backend={backend}", flush=True)
        res = run_train_method(
            args.config,
            args.method,
            args.output,
            workers=args.workers,
            seed=args.seed,
            updates=args.updates,
            rollout_steps=args.rollout_steps,
            device=args.device,
            phase_stride_s=args.phase_stride_s,
            population_size=args.population_size,
            show_progress=not args.no_progress,
            checkpoint_updates=tuple(args.checkpoint_updates),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "eval":
        backend = _ensure_cpp_backend(bool(args.require_cpp))
        print(f"[phase3] eval btrdr_backend={backend}", flush=True)
        raw = _load_raw_config(args.config)
        methods: dict[str, dict] = {}
        if args.include_btrdr_rand and not args.no_btrdr_rand:
            methods["btrdr_rand"] = {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True}
        for spec in args.checkpoint:
            if "=" not in spec:
                raise ValueError(f"--checkpoint 格式须为 NAME=PATH，收到：{spec}")
            name, path = spec.split("=", 1)
            methods[name] = {"kind": "checkpoint", "path": path}
        rep = evaluate_methods_parallel(
            raw,
            methods,
            args.seeds,
            steps=args.steps,
            until_s=None if args.use_steps else args.until,
            max_steps=args.max_steps,
            order_seeds=args.order_seeds,
            num_workers=args.workers,
            compute_delay_mode=args.compute_delay_mode,
            compute_delay_scale=args.compute_delay_scale,
            per_flow_delay_ms=args.per_flow_delay_ms,
            base_delay_ms=args.base_delay_ms,
            show_progress=not args.no_progress,
        )
        write_eval_outputs(rep, args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output.resolve()),
                    "paired_arrivals_verified": rep["paired_arrivals_verified"],
                    "total_invalid": rep["total_invalid"],
                    "summary": rep["summary"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "smoke":
        rep = run_local_smoke(
            args.config,
            args.output,
            workers=args.workers,
            device=args.device,
            updates=args.updates,
            rollout_steps=args.rollout_steps,
            eval_until_s=args.eval_until,
            max_eval_steps=args.max_eval_steps,
            show_progress=not args.no_progress,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.command == "proto-smoke":
        rep = run_proto_smoke(
            args.config,
            args.output,
            workers=args.workers,
            device=args.device,
            updates=args.updates,
            rollout_steps=args.rollout_steps,
            eval_until_s=args.eval_until,
            max_eval_steps=args.max_eval_steps,
            show_progress=not args.no_progress,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
