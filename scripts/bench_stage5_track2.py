"""阶段 5（Track 2 可选开关）Heavy 全链路 A/B 基准脚本。

对比默认开启等价优化的 Track 1 同步基线与三项可选加速开关：
- 5.1 `safe_keep_min_life_s = 15.0`（稳态流直接 KEEP 跳过 8 路预检与子图推理）
- 5.2 `dynamic_worker_steps = True`（按各 worker 上轮每事件耗时 EMA 反比动态配额）
- 5.3 `async_rollout_overlap = True`（GPU PPO 与 CPU 下一批 Rollout 采样异步重叠）
- 5.1 + 5.2 + 5.3 联合加速分支
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import psutil
import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import parallel
from leo_routing.learning.batching import PackedRollout
from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params


def _tree_rss_mib() -> float:
    """统计当前进程及所有子进程（含采样 worker 池）的常驻内存总和（MiB）。"""
    proc = psutil.Process()
    total = 0
    for child in [proc, *proc.children(recursive=True)]:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            continue
    return float(total) / (1024.0 * 1024.0)


def _make_adam(params, lr: float, state_dict: dict | None, *, device: torch.device) -> torch.optim.Adam:
    """与 train_parallel_mappo 一致：CUDA 上优先使用 fused Adam。"""
    kwargs = {"lr": float(lr)}
    if device.type == "cuda":
        kwargs["fused"] = True
    try:
        opt = torch.optim.Adam(params, **kwargs)
    except (TypeError, RuntimeError):
        opt = torch.optim.Adam(params, lr=float(lr))
    if state_dict is not None:
        opt.load_state_dict(deepcopy(state_dict))
        # fused Adam 在加载 CPU state 后确保张量位于同一设备
        if device.type == "cuda":
            for state in opt.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        state[k] = v.to(device)
    return opt


def _load_ckpt_and_model(
    ckpt_path: Path,
    *,
    device: torch.device,
    safe_keep_min_life_s: float | None,
    dynamic_worker_steps: bool,
    async_rollout_overlap: bool,
    async_clip_epsilon: float | None,
):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    run_cfg_path = ckpt_path.parent / "config.json"
    if not run_cfg_path.exists():
        raise FileNotFoundError(f"缺少同级 config.json：{run_cfg_path}")
    raw = json.loads(run_cfg_path.read_text(encoding="utf-8"))
    raw_tr = {k: v for k, v in ckpt["config"].items() if k != "message_steps"}
    base_cfg = TrainConfig(**raw_tr)
    cfg = replace(
        base_cfg,
        device=str(device.type),
        profile_collect=True,
        critic_warmup_updates=0,
        safe_keep_min_life_s=safe_keep_min_life_s,
        dynamic_worker_steps=bool(dynamic_worker_steps),
        async_rollout_overlap=bool(async_rollout_overlap),
        async_clip_epsilon=async_clip_epsilon,
    )
    torch.manual_seed(cfg.seed)
    model = parallel.build_actor_critic(
        arch=cfg.arch,
        hidden_dim=cfg.hidden_dim,
        ablate_share=cfg.ablate_share,
        ablate_port=cfg.ablate_port,
    )
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    actor_params, critic_params = split_actor_critic_params(model)
    actor_opt = _make_adam(actor_params, cfg.learning_rate, ckpt["optimizer_state"]["actor"], device=device)
    critic_opt = _make_adam(
        critic_params,
        cfg.critic_learning_rate or cfg.learning_rate,
        ckpt["optimizer_state"]["critic"],
        device=device,
    )
    return ckpt, raw, cfg, model, actor_opt, critic_opt, actor_params, critic_params


def _make_safe_keep_checkpoint(src_ckpt: Path, dst_ckpt: Path, *, safe_keep_min_life_s: float) -> Path:
    """基于参考 checkpoint 写出仅修改 safe_keep_min_life_s 的独立检查点（用于评估对照）。"""
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    ckpt["config"] = dict(ckpt["config"])
    ckpt["config"]["safe_keep_min_life_s"] = float(safe_keep_min_life_s)
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst_ckpt)
    return dst_ckpt


def _count_active_flows(rollouts: list) -> int:
    total = 0
    for r in rollouts:
        if isinstance(r, PackedRollout):
            total += int(r.active_flows if r.event_total_k else r.total_flows)
        else:
            for ev in r.flow_samples:
                total += len(ev)
    return total


def _extract_worker_diag(pool: parallel.ParallelRolloutPool, worker_stats: list[dict]) -> dict:
    prof = pool.last_collect_profile or {}
    times = [ws["profile"] for ws in worker_stats]
    busy = [float(t["busy_s"]) for t in times]
    m_busy = mean(busy) if busy else 0.0
    max_busy = max(busy) if busy else 0.0
    ev_counts = [int(ws.get("batch_events", 0)) for ws in worker_stats]
    return {
        "tail_s": max(0.0, float(prof.get("collect_wall_s", 0.0)) - min(busy)) if busy else 0.0,
        "max_over_mean_busy": (max_busy / m_busy) if m_busy > 1e-9 else 1.0,
        "worker_steps_min": min(ev_counts) if ev_counts else 0,
        "worker_steps_max": max(ev_counts) if ev_counts else 0,
        "btrdr_sum_s": sum(float(t["btrdr_s"]) for t in times),
        "sample_round_sum_s": sum(float(t["sample_round_s"]) for t in times),
        "env_step_sum_s": sum(float(t["env_step_s"]) for t in times),
        "pack_sum_s": sum(float(t["pack_s"]) for t in times),
    }


def _write_markdown(job_dir: Path | None, summaries: list[dict]) -> None:
    if job_dir is None or not summaries:
        return
    lines = [
        "### Stage 5（Track 2 可选加速开关）Heavy 64-Worker A/B 实测对比",
        "",
        "| 实验配置 | SafeKeep | DynSteps | Async | **单轮总耗时 (s)** | 加速比 | 暴露采样耗时 (s) | 异步采样跨度 (s) | 重叠节省 (s) | PPO (s) | Tail (s) | Max/Mean | Step区间 | Active流数 | Stale Init KL | Stale Clip% | Peak VRAM (MiB) | Tree RSS (MiB) |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    base_wall = summaries[0]["update_total_s"]
    for s in summaries:
        sk = f"{s['safe_keep_min_life_s']:.0f}s" if s["safe_keep_min_life_s"] is not None else "OFF"
        dy = "ON" if s["dynamic_worker_steps"] else "OFF"
        ay = "ON" if s["async_rollout_overlap"] else "OFF"
        sp = base_wall / s["update_total_s"]
        lines.append(
            f"| `{s['arm']}` | {sk} | {dy} | {ay} | **{s['update_total_s']:.2f}** | **{sp:.2f}x** | "
            f"{s['exposed_collect_s']:.2f} | {s['async_collect_span_s']:.2f} | {s['overlap_saved_s']:.2f} | "
            f"{s['ppo_wall_s']:.2f} | {s['tail_s']:.2f} | {s['max_over_mean_busy']:.2f}x | "
            f"{s['worker_steps_min']}–{s['worker_steps_max']} | {s['active_flows']:.0f} | "
            f"{s['stale_init_kl']:.4f} | {s['stale_init_clip_fraction'] * 100.0:.2f}% | "
            f"{s['peak_vram_max_mib']:.1f} | {s['tree_rss_max_mib']:.1f} |"
        )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_arm(
    arm_name: str,
    ckpt_path: Path,
    *,
    workers: int,
    events_per_worker: int,
    warmup_rounds: int,
    measured_rounds: int,
    safe_keep_min_life_s: float | None,
    dynamic_worker_steps: bool,
    async_rollout_overlap: bool,
    async_clip_epsilon: float | None,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    ckpt, raw, cfg, model, actor_opt, critic_opt, actor_params, critic_params = _load_ckpt_and_model(
        ckpt_path,
        device=device,
        safe_keep_min_life_s=safe_keep_min_life_s,
        dynamic_worker_steps=dynamic_worker_steps,
        async_rollout_overlap=async_rollout_overlap,
        async_clip_epsilon=async_clip_epsilon,
    )
    total_events = int(workers) * int(events_per_worker)
    total_rounds = int(warmup_rounds) + int(measured_rounds)
    phase_stride_s = float(ckpt.get("summary", {}).get("phase_stride_s", 30.0))
    ema: list[float] | None = None
    round_rows: list[dict] = []

    def _plan_steps(cur_ema: list[float] | None) -> list[int]:
        if dynamic_worker_steps and workers > 1 and cur_ema is not None:
            return parallel.allocate_dynamic_worker_steps(
                total_events,
                cur_ema,
                min_ratio=cfg.dynamic_worker_min_ratio,
                max_ratio=cfg.dynamic_worker_max_ratio,
            )
        return [int(events_per_worker)] * int(workers)

    with parallel.ParallelRolloutPool(
        raw, cfg, num_workers=workers, phase_stride_s=phase_stride_s
    ) as pool, make_progress(total=total_rounds, desc=f"S5 {arm_name}", unit="round") as bar:
        if async_rollout_overlap:
            # 预先完成第 0 批初始采样，使后续全部测量轮次均处于稳定的“派发 k+1 -> PPO(k) -> 收回 k+1”流水线中
            cur_steps = _plan_steps(ema)
            cur_rollouts, cur_stats = pool.collect(model, cur_steps, include_actor_chunks=True)
            if dynamic_worker_steps:
                ema = parallel.update_worker_step_ema(ema, cur_stats, alpha=cfg.dynamic_worker_ema_alpha)
            next_worker_diag = _extract_worker_diag(pool, cur_stats)
            next_async_span = float((pool.last_collect_profile or {}).get("collect_wall_s", 0.0))

            for r_idx in range(total_rounds):
                t_iter0 = perf_counter()
                planned_next = _plan_steps(ema)
                t_disp0 = perf_counter()
                pool.start_collect(model, planned_next, include_actor_chunks=True)
                dispatch_s = perf_counter() - t_disp0

                ppo_prof: dict = {}
                t_ppo0 = perf_counter()
                diag = parallel.update_mappo_from_rollouts(
                    model,
                    actor_opt,
                    critic_opt,
                    actor_params,
                    critic_params,
                    cur_rollouts,
                    cfg,
                    normalize_per_env=True,
                    update_actor=True,
                    ppo_profile=ppo_prof,
                    is_stale_policy=(r_idx > 0),
                )
                ppo_s = perf_counter() - t_ppo0

                t_wait0 = perf_counter()
                nxt_rollouts, nxt_stats = pool.finish_collect(sync_model=model)
                wait_s = perf_counter() - t_wait0
                iter_wall_s = perf_counter() - t_iter0
                rss_mib = _tree_rss_mib()

                nxt_span = float((pool.last_collect_profile or {}).get("collect_wall_s", 0.0))
                exposed_s = dispatch_s + wait_s
                nxt_wdiag = _extract_worker_diag(pool, nxt_stats)
                if dynamic_worker_steps:
                    ema = parallel.update_worker_step_ema(ema, nxt_stats, alpha=cfg.dynamic_worker_ema_alpha)

                round_rows.append(
                    {
                        "arm": arm_name,
                        "round": r_idx,
                        "measured": r_idx >= warmup_rounds,
                        "update_total_s": iter_wall_s,
                        "exposed_collect_s": exposed_s,
                        "async_collect_span_s": nxt_span,
                        "overlap_saved_s": max(0.0, nxt_span - exposed_s),
                        "ppo_wall_s": ppo_s,
                        "actor_s": float(ppo_prof.get("actor_s", 0.0)),
                        "critic_s": float(ppo_prof.get("critic_s", 0.0)),
                        "h2d_total_s": float(ppo_prof.get("h2d_total_s", 0.0)),
                        "tail_s": float(nxt_wdiag["tail_s"]),
                        "max_over_mean_busy": float(nxt_wdiag["max_over_mean_busy"]),
                        "worker_steps_min": int(nxt_wdiag["worker_steps_min"]),
                        "worker_steps_max": int(nxt_wdiag["worker_steps_max"]),
                        "btrdr_sum_s": float(nxt_wdiag["btrdr_sum_s"]),
                        "sample_round_sum_s": float(nxt_wdiag["sample_round_sum_s"]),
                        "env_step_sum_s": float(nxt_wdiag["env_step_sum_s"]),
                        "pack_sum_s": float(nxt_wdiag["pack_sum_s"]),
                        "active_flows": _count_active_flows(cur_rollouts),
                        "stale_init_kl": float(diag.get("stale_init_kl", 0.0)),
                        "stale_init_ratio_abs_dev": float(diag.get("stale_init_ratio_abs_dev", 0.0)),
                        "stale_init_clip_fraction": float(diag.get("stale_init_clip_fraction", 0.0)),
                        "clip_fraction": float(diag.get("clip_fraction", 0.0)),
                        "approx_kl": float(diag.get("approx_kl", 0.0)),
                        "peak_vram_mib": float(diag.get("peak_vram_mb", 0.0)),
                        "tree_rss_mib": float(rss_mib),
                    }
                )
                cur_rollouts, cur_stats = nxt_rollouts, nxt_stats
                bar.update(1)
        else:
            for r_idx in range(total_rounds):
                t_iter0 = perf_counter()
                steps = _plan_steps(ema)
                t_col0 = perf_counter()
                rollouts, stats = pool.collect(model, steps, include_actor_chunks=True)
                col_s = perf_counter() - t_col0
                wdiag = _extract_worker_diag(pool, stats)
                if dynamic_worker_steps:
                    ema = parallel.update_worker_step_ema(ema, stats, alpha=cfg.dynamic_worker_ema_alpha)

                ppo_prof = {}
                t_ppo0 = perf_counter()
                diag = parallel.update_mappo_from_rollouts(
                    model,
                    actor_opt,
                    critic_opt,
                    actor_params,
                    critic_params,
                    rollouts,
                    cfg,
                    normalize_per_env=True,
                    update_actor=True,
                    ppo_profile=ppo_prof,
                    is_stale_policy=False,
                )
                ppo_s = perf_counter() - t_ppo0
                iter_wall_s = perf_counter() - t_iter0
                rss_mib = _tree_rss_mib()
                round_rows.append(
                    {
                        "arm": arm_name,
                        "round": r_idx,
                        "measured": r_idx >= warmup_rounds,
                        "update_total_s": iter_wall_s,
                        "exposed_collect_s": col_s,
                        "async_collect_span_s": col_s,
                        "overlap_saved_s": 0.0,
                        "ppo_wall_s": ppo_s,
                        "actor_s": float(ppo_prof.get("actor_s", 0.0)),
                        "critic_s": float(ppo_prof.get("critic_s", 0.0)),
                        "h2d_total_s": float(ppo_prof.get("h2d_total_s", 0.0)),
                        "tail_s": float(wdiag["tail_s"]),
                        "max_over_mean_busy": float(wdiag["max_over_mean_busy"]),
                        "worker_steps_min": int(wdiag["worker_steps_min"]),
                        "worker_steps_max": int(wdiag["worker_steps_max"]),
                        "btrdr_sum_s": float(wdiag["btrdr_sum_s"]),
                        "sample_round_sum_s": float(wdiag["sample_round_sum_s"]),
                        "env_step_sum_s": float(wdiag["env_step_sum_s"]),
                        "pack_sum_s": float(wdiag["pack_sum_s"]),
                        "active_flows": _count_active_flows(rollouts),
                        "stale_init_kl": float(diag.get("stale_init_kl", 0.0)),
                        "stale_init_ratio_abs_dev": float(diag.get("stale_init_ratio_abs_dev", 0.0)),
                        "stale_init_clip_fraction": float(diag.get("stale_init_clip_fraction", 0.0)),
                        "clip_fraction": float(diag.get("clip_fraction", 0.0)),
                        "approx_kl": float(diag.get("approx_kl", 0.0)),
                        "peak_vram_mib": float(diag.get("peak_vram_mb", 0.0)),
                        "tree_rss_mib": float(rss_mib),
                    }
                )
                bar.update(1)

    meas = [r for r in round_rows if r["measured"]]
    assert meas
    summary = {
        "arm": arm_name,
        "workers": int(workers),
        "events_per_worker": int(events_per_worker),
        "total_events_per_update": int(total_events),
        "safe_keep_min_life_s": safe_keep_min_life_s,
        "dynamic_worker_steps": bool(dynamic_worker_steps),
        "async_rollout_overlap": bool(async_rollout_overlap),
        "async_clip_epsilon": async_clip_epsilon,
        "measured_rounds": len(meas),
        "update_total_s": mean(r["update_total_s"] for r in meas),
        "exposed_collect_s": mean(r["exposed_collect_s"] for r in meas),
        "async_collect_span_s": mean(r["async_collect_span_s"] for r in meas),
        "overlap_saved_s": mean(r["overlap_saved_s"] for r in meas),
        "ppo_wall_s": mean(r["ppo_wall_s"] for r in meas),
        "actor_s": mean(r["actor_s"] for r in meas),
        "critic_s": mean(r["critic_s"] for r in meas),
        "h2d_total_s": mean(r["h2d_total_s"] for r in meas),
        "tail_s": mean(r["tail_s"] for r in meas),
        "max_over_mean_busy": mean(r["max_over_mean_busy"] for r in meas),
        "worker_steps_min": min(r["worker_steps_min"] for r in meas),
        "worker_steps_max": max(r["worker_steps_max"] for r in meas),
        "btrdr_sum_s": mean(r["btrdr_sum_s"] for r in meas),
        "sample_round_sum_s": mean(r["sample_round_sum_s"] for r in meas),
        "env_step_sum_s": mean(r["env_step_sum_s"] for r in meas),
        "pack_sum_s": mean(r["pack_sum_s"] for r in meas),
        "active_flows": mean(r["active_flows"] for r in meas),
        "stale_init_kl": mean(r["stale_init_kl"] for r in meas),
        "stale_init_ratio_abs_dev": mean(r["stale_init_ratio_abs_dev"] for r in meas),
        "stale_init_clip_fraction": mean(r["stale_init_clip_fraction"] for r in meas),
        "clip_fraction": mean(r["clip_fraction"] for r in meas),
        "approx_kl": mean(r["approx_kl"] for r in meas),
        "peak_vram_max_mib": max(r["peak_vram_mib"] for r in meas),
        "tree_rss_max_mib": max(r["tree_rss_mib"] for r in meas),
    }
    return summary, round_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 (Track 2) 重型负载 A/B 基准测试")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt"),
    )
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--events-per-worker", type=int, default=32)
    parser.add_argument("--warmup-rounds", type=int, default=2)
    parser.add_argument("--measured-rounds", type=int, default=5)
    parser.add_argument("--safe-keep-s", type=float, default=15.0)
    parser.add_argument("--async-clip-epsilon", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--studio-job-dir", type=Path, default=None)
    parser.add_argument("--make-safe-keep-ckpt", type=Path, default=None)
    parser.add_argument("--only-make-ckpt", action="store_true")
    args = parser.parse_args()

    if args.make_safe_keep_ckpt is not None:
        dst = _make_safe_keep_checkpoint(
            args.checkpoint, args.make_safe_keep_ckpt, safe_keep_min_life_s=args.safe_keep_s
        )
        print(f"[stage5] wrote safe_keep={args.safe_keep_s}s checkpoint: {dst}", flush=True)
        if args.only_make_ckpt:
            return

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = [
        ("T1_sync_baseline", None, False, False),
        ("T2_5_1_safe_keep_15s", float(args.safe_keep_s), False, False),
        ("T2_5_2_dynamic_steps", None, True, False),
        ("T2_5_3_async_overlap", None, False, True),
        ("T2_5_123_combined", float(args.safe_keep_s), True, True),
    ]

    summaries: list[dict] = []
    all_rows: list[dict] = []
    for arm_name, sk, dyn, asy in arms:
        print(f"\n[stage5] === Running arm: {arm_name} ===", flush=True)
        summary, rows = run_arm(
            arm_name,
            args.checkpoint,
            workers=args.workers,
            events_per_worker=args.events_per_worker,
            warmup_rounds=args.warmup_rounds,
            measured_rounds=args.measured_rounds,
            safe_keep_min_life_s=sk,
            dynamic_worker_steps=dyn,
            async_rollout_overlap=asy,
            async_clip_epsilon=args.async_clip_epsilon if asy else None,
            device=device,
        )
        summaries.append(summary)
        all_rows.extend(rows)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        _write_markdown(args.studio_job_dir, summaries)
        (args.output / "stage5_track2_summary.json").write_text(
            json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    csv_path = args.output / "stage5_track2_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[stage5] completed all {len(summaries)} arms -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
