"""P1 物理时间 GAE、物理时间 Rollout 与等活动事件加权 5 组控制变量闭环对照验证脚本。

在完全冻结 P0-1 异构图特征、P0-2 Actor 结构、P0-3 流级加性竞争 Critic 读出以及相同 BC
预热起点的前提下，严格控制总交互事件预算（默认 8192 事件，含 2048 事件 Critic 预热），
系统对照 5 组 MAPPO 训练机制配置：
- R0_event_lam95:      固定 32 事件/worker + 逐事件 gae_lambda=0.95 + 默认均权
- R1_event_k005:       固定 32 事件/worker + 物理时间 gae_decay_rate=0.05 + 默认均权
- R2_phys6_k005:       目标 6.0s 物理时间 Rollout（cap=256）+ gae_decay_rate=0.05 + 默认均权
- R2e_phys6_k005_eqw:  目标 6.0s 物理时间 Rollout（cap=256）+ gae_decay_rate=0.05 + 等活动事件加权
- R3_phys10_k005_eqw:  目标 10.0s 物理时间 Rollout（cap=384）+ gae_decay_rate=0.05 + 等活动事件加权

覆盖两组核心验证实验：
- 实验 0：物理时间 GAE 心跳插值不变性与有效时间常数定量审计
- 实验 1：Heavy 1584 星同起点同事件预算控制变量训练，及 6 个未见业务种子（501..506）
          300s 闭环仿真独立对照评测（对比 BTRDR_Rand、BC_Anchor 与 5 组 MAPPO 产物）
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean
from time import perf_counter

import torch

from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.parallel import evaluate_methods_parallel, train_parallel_mappo
from leo_routing.learning.rollout import continuous_time_gae
from leo_routing.learning.trainer import TrainConfig


# ==============================================================================
# 实验 0：物理时间 GAE 心跳插值不变性与有效时间常数审计
# ==============================================================================

def _run_exp0_gae_invariance_audit() -> dict:
    """定量对比插入 0/1/3/7 个零代价一致性观察心跳时物理 GAE 与旧版逐事件 GAE 的漂移。"""
    beta = 0.01
    gae_lambda = 0.95
    gae_decay = 0.05
    v0 = -10.0
    v1 = -12.0
    v_boot = -11.0
    r0 = -2.0
    r1 = -3.0

    rows: list[dict] = []
    ref_phys: float | None = None
    ref_evt: float | None = None
    for n_hb in (0, 1, 3, 7):
        n_sub = n_hb + 1
        seg_dt = 1.0 / n_sub
        dts = [seg_dt] * n_sub + [1.0]
        rs = [r0] + [0.0] * n_hb + [r1]
        # 按时间折现一致性构造无偏中间状态价值：V(t) = exp(-beta * (1.0 - t)) * V1
        vs = [v0] + [math.exp(-beta * (1.0 - idx * seg_dt)) * v1 for idx in range(1, n_sub)] + [v1]

        t_rs = torch.tensor(rs, dtype=torch.float32)
        t_vs = torch.tensor(vs, dtype=torch.float32)
        t_dts = torch.tensor(dts, dtype=torch.float32)

        adv_phys, _ = continuous_time_gae(
            t_rs, t_vs, t_dts, v_boot, discount_rate=beta, gae_lambda=gae_lambda, gae_decay_rate=gae_decay
        )
        adv_evt, _ = continuous_time_gae(
            t_rs, t_vs, t_dts, v_boot, discount_rate=beta, gae_lambda=gae_lambda, gae_decay_rate=None
        )
        p0 = float(adv_phys[0])
        e0 = float(adv_evt[0])
        if ref_phys is None:
            ref_phys = p0
            ref_evt = e0
        rows.append(
            {
                "heartbeats_inserted": n_hb,
                "phys_adv0": p0,
                "phys_drift": abs(p0 - ref_phys),
                "event_adv0": e0,
                "event_drift": abs(e0 - ref_evt),
            }
        )

    return {
        "beta": beta,
        "gae_lambda": gae_lambda,
        "gae_decay_rate": gae_decay,
        "phys_tau_s": 1.0 / (beta + gae_decay),
        "cases": rows,
    }


# ==============================================================================
# 实验 1：Heavy 1584 星 5 组控制变量闭环训练与未见种子 300s 独立评测
# ==============================================================================

VARIANTS: tuple[tuple[str, dict], ...] = (
    (
        "R0_event_lam95",
        {
            "rollout_steps": 32,
            "rollout_physical_seconds": None,
            "gae_decay_rate": None,
            "actor_equal_active_event_weight": False,
        },
    ),
    (
        "R1_event_k005",
        {
            "rollout_steps": 32,
            "rollout_physical_seconds": None,
            "gae_decay_rate": 0.05,
            "actor_equal_active_event_weight": False,
        },
    ),
    (
        "R2_phys6_k005",
        {
            "rollout_steps": 32,
            "rollout_physical_seconds": 6.0,
            "rollout_event_cap": 256,
            "gae_decay_rate": 0.05,
            "actor_equal_active_event_weight": False,
        },
    ),
    (
        "R2e_phys6_k005_eqw",
        {
            "rollout_steps": 32,
            "rollout_physical_seconds": 6.0,
            "rollout_event_cap": 256,
            "gae_decay_rate": 0.05,
            "actor_equal_active_event_weight": True,
        },
    ),
    (
        "R3_phys10_k005_eqw",
        {
            "rollout_steps": 32,
            "rollout_physical_seconds": 10.0,
            "rollout_event_cap": 384,
            "gae_decay_rate": 0.05,
            "actor_equal_active_event_weight": True,
        },
    ),
)


def _summarize_training_log(jsonl_path: Path, wall_s: float) -> dict:
    """从并行训练逐更新 JSONL 日志汇总事件密度、物理时间跨度与收敛遥测。"""
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows, f"训练日志为空：{jsonl_path}"
    first3 = rows[: min(3, len(rows))]
    last3 = rows[-min(3, len(rows)) :]
    # 剔除因总事件预算剩余不足而主动截短的最后一轮更新，以准确反映真实物理上限命中率
    rows_excl_final = rows[:-1] if len(rows) > 1 else rows
    return {
        "updates_done": len(rows),
        "total_events": int(rows[-1]["steps"]),
        "train_wall_s": float(wall_s),
        "mean_event_dt_s": mean(float(r["mean_event_dt_s"]) for r in rows),
        "worker_physical_s_mean": mean(float(r["worker_physical_s_mean"]) for r in rows),
        "rollout_cap_hit_ratio_mean": mean(float(r["rollout_cap_hit_ratio"]) for r in rows),
        "rollout_cap_hit_ratio_excl_final": mean(
            float(r["rollout_cap_hit_ratio"]) for r in rows_excl_final
        ),
        "gae_effective_tau_s_mean": mean(float(r["gae_effective_tau_s"]) for r in rows),
        "mean_active_flows_per_active_event": mean(
            float(r.get("mean_active_flows_per_active_event", 0.0)) for r in rows
        ),
        "actor_updated_count": sum(1 for r in rows if bool(r.get("actor_updated", False))),
        "critic_ev_peak": max(float(r["explained_variance"]) for r in rows),
        "critic_ev_last3_mean": mean(float(r["explained_variance"]) for r in last3),
        "value_loss_last3_mean": mean(float(r["value_loss"]) for r in last3),
        "raw_cost_per_s_first3": mean(float(r["raw_cost_per_physical_s"]) for r in first3),
        "raw_cost_per_s_last3": mean(float(r["raw_cost_per_physical_s"]) for r in last3),
    }


def _run_exp1_heavy_control_study(
    *,
    output_dir: Path,
    reuse_bc: bool,
    workers: int,
    eval_workers: int,
    budget: int,
    eval_until_s: float,
) -> dict:
    """执行共享 BC 预热、5 组同事件预算并行 MAPPO 训练与 6 未见种子 300s 闭环独立评测。"""
    raw = _load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    _ensure_cpp_backend(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1A. 共享 BC 锚点（仅在缺省或未传 --reuse-bc 时重新训练，确保 5 组起点严格一致）
    bc_dir = output_dir / "bc_anchor"
    bc_ckpt = bc_dir / "after_bc.pt"
    if not (reuse_bc and bc_ckpt.exists()):
        if bc_dir.exists():
            shutil.rmtree(bc_dir)
        bc_cfg = TrainConfig(
            **{
                **raw["training"],
                "bc_warmup_steps": 400,
                "bc_epochs": 20,
                "updates": 1,
                "rollout_steps": 4,
                "critic_warmup_updates": 1,
                "device": device,
                "safe_keep_min_life_s": None,
                "dynamic_worker_steps": False,
                "async_rollout_overlap": False,
            }
        )
        t_bc0 = perf_counter()
        train_parallel_mappo(
            raw,
            bc_cfg,
            bc_dir,
            num_workers=min(4, workers),
            show_progress=True,
            checkpoint_updates=(0,),
        )
        bc_wall_s = perf_counter() - t_bc0
    else:
        bc_wall_s = 0.0
    assert bc_ckpt.exists(), f"未找到共享 BC 锚点：{bc_ckpt}"

    # 1B. 5 组严格同总事件预算并行 MAPPO 训练
    train_reports: dict[str, dict] = {}
    checkpoints: dict[str, Path] = {}
    for name, overrides in VARIANTS:
        run_dir = output_dir / name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        tr_dict = dict(raw["training"])
        tr_dict.update(
            {
                **overrides,
                "train_event_budget": int(budget),
                "critic_warmup_updates": 0,
                "critic_warmup_events": 2048,
                "updates": 100,
                "init_bc_checkpoint": str(bc_ckpt),
                "bc_warmup_steps": 0,
                "actor_warmup_updates": 2,
                "bc_kl_coef": 0.03,
                "epochs": 3,
                "num_minibatches": 8,
                "device": device,
                "safe_keep_min_life_s": None,
                "dynamic_worker_steps": False,
                "async_rollout_overlap": False,
            }
        )
        cfg = TrainConfig(**tr_dict)
        t0 = perf_counter()
        train_parallel_mappo(raw, cfg, run_dir, num_workers=workers, show_progress=True)
        wall_s = perf_counter() - t0
        train_reports[name] = _summarize_training_log(run_dir / "training.jsonl", wall_s)
        checkpoints[name] = run_dir / "checkpoint.pt"

    # 1C. 6 个未见业务种子（501..506）纯净原始权重 300s 闭环独立评测
    methods: dict[str, dict] = {
        "BTRDR_Rand": {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True},
        "BC_Anchor": {"kind": "checkpoint", "path": str(bc_ckpt), "deterministic": True},
    }
    for name, _ in VARIANTS:
        methods[name] = {"kind": "checkpoint", "path": str(checkpoints[name]), "deterministic": True}

    eval_seeds = [501, 502, 503, 504, 505, 506]
    eval_report = evaluate_methods_parallel(
        raw,
        methods,
        eval_seeds,
        until_s=eval_until_s,
        num_workers=eval_workers,
        compute_delay_mode="none",
        show_progress=True,
    )

    runs = eval_report.get("runs", [])
    if runs:
        with (output_dir / "eval_runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(runs[0]))
            writer.writeheader()
            writer.writerows(runs)

    summary_rows = {row["method"]: row for row in eval_report.get("summary", [])}
    btrdr_cost = float(summary_rows["BTRDR_Rand"]["total_cost_mean"])
    bc_cost = float(summary_rows["BC_Anchor"]["total_cost_mean"])

    eval_table: dict[str, dict] = {}
    for m_name, row in summary_rows.items():
        c_mean = float(row["total_cost_mean"])
        eval_table[m_name] = {
            "n_seeds": int(row["n_seeds"]),
            "total_cost_mean": c_mean,
            "total_cost_std": row.get("total_cost_std"),
            "cost_per_physical_second_mean": row.get("cost_per_physical_second_mean"),
            "waiting_flow_seconds_mean": row.get("waiting_flow_seconds_mean"),
            "interruption_flow_seconds_mean": row.get("interruption_flow_seconds_mean"),
            "mean_end_to_end_seconds_mean": row.get("mean_end_to_end_seconds_mean"),
            "completion_rate_mean": row.get("completion_rate_mean"),
            "switches_mean": row.get("switches_mean"),
            "delta_vs_btrdr_pct": ((c_mean - btrdr_cost) / btrdr_cost) * 100.0 if btrdr_cost > 0 else 0.0,
            "delta_vs_bc_pct": ((c_mean - bc_cost) / bc_cost) * 100.0 if bc_cost > 0 else 0.0,
        }

    return {
        "shared_bc_wall_s": bc_wall_s,
        "train_budget_events": budget,
        "eval_seeds": eval_seeds,
        "eval_until_s": eval_until_s,
        "paired_arrivals_verified": bool(eval_report["paired_arrivals_verified"]),
        "strict_until_sha_match": bool(eval_report["strict_until_sha_match"]),
        "complete_paired_verified": bool(eval_report["complete_paired_verified"]),
        "total_invalid": int(eval_report["total_invalid"]),
        "variants_train": train_reports,
        "variants_eval": eval_table,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/p1_mappo_validation"))
    p.add_argument("--reuse-bc", action="store_true", help="若已有共享 BC 锚点检查点则直接复用")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--eval-workers", type=int, default=12)
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--eval-until-s", type=float, default=300.0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    exp0 = _run_exp0_gae_invariance_audit()
    exp1 = _run_exp1_heavy_control_study(
        output_dir=args.output,
        reuse_bc=bool(args.reuse_bc),
        workers=int(args.workers),
        eval_workers=int(args.eval_workers),
        budget=int(args.budget),
        eval_until_s=float(args.eval_until_s),
    )
    summary = {
        "exp0_gae_invariance": exp0,
        "exp1_heavy_control_study": exp1,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
