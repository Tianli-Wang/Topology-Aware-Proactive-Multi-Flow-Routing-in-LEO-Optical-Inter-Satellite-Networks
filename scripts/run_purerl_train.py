"""纯 RL 整合实验配置生成与启动脚本（零 BC 预热、零 BC-KL、编码器全速开放）。

基于 Heavy 1584 星基准配置，消除单流 BC 归纳偏置与稳态过载漂移，构造三组纯 RL 对照：
1. b1_gnn：纯异构图 GNN + 稳态流安全跳过（safe_keep_min_life_s=10.0）+ 每 10 轮周期重置；
2. b2_peer：在 b1_gnn 基础上启用 5 维因果同伴机会成本残差头（enable_peer_opp_head=True）；
3. b0_bias：无规则安全跳过的纯裸端到端对照，通过可学习 KEEP 初始偏置（2.5）缓解初期切换风暴。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys


def build_purerl_config(base_raw: dict, arm: str, *, updates: int = 80, seed: int = 7) -> dict:
    """构造纯 RL 训练配置字典（剥离多余顶层键并移除全部 BC 约束）。"""
    cfg_raw = deepcopy(base_raw)
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})

    # 统一纯 RL 核心配方：零 BC 起点、零 BC 正则、编码器全速开放、pooled 优势、高探索退火与周期重置
    tr.update(
        {
            "updates": int(updates),
            "seed": int(seed),
            "device": "cuda",
            "bc_warmup_steps": 0,
            "init_bc_checkpoint": None,
            "init_cf_checkpoint": None,
            "bc_kl_coef": 0.0,
            "cf_kl_coef": 0.0,
            "actor_encoder_lr_scale": 1.0,
            "actor_encoder_lr_scale_after": None,
            "actor_encoder_lr_switch_actor_step": None,
            "advantage_mode": "pooled",
            "lr_schedule": "cosine",
            "learning_rate": 3e-4,
            "actor_lr_min_ratio": 0.1,
            "entropy_coefficient": 0.01,
            "entropy_coefficient_final": 0.001,
            "critic_warmup_updates": 4,
            "actor_warmup_updates": 3,
            "reset_env_every_updates": 10,
        }
    )

    if arm == "b1_gnn":
        tr.update(
            {
                "safe_keep_min_life_s": 10.0,
                "enable_peer_opp_head": False,
                "init_keep_logit_bias": 0.0,
            }
        )
    elif arm == "b2_peer":
        tr.update(
            {
                "safe_keep_min_life_s": 10.0,
                "enable_peer_opp_head": True,
                "init_keep_logit_bias": 0.0,
            }
        )
    elif arm == "b0_bias":
        tr.update(
            {
                "safe_keep_min_life_s": None,
                "enable_peer_opp_head": False,
                "init_keep_logit_bias": 2.5,
            }
        )
    else:
        raise ValueError(f"未知纯 RL 实验臂：{arm}")

    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成或运行纯 RL 对照配置")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("b1_gnn", "b2_peer", "b0_bias"), required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--checkpoint-updates", type=int, nargs="*", default=[10, 20, 30, 40, 50, 60, 70]
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    base_raw = json.loads(args.base_config.read_text(encoding="utf-8-sig"))
    patched = build_purerl_config(base_raw, args.arm, updates=args.updates, seed=args.seed)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[purerl_prepare] wrote arm={args.arm} seed={args.seed} config={args.output_config}", flush=True)

    if args.prepare_only:
        return
    if args.output_dir is None:
        raise ValueError("非 --prepare-only 模式必须指定 --output-dir")

    from leo_routing.experiment import phase3

    phase3._ensure_cpp_backend(True)
    res = phase3.run_train_method(
        args.output_config,
        "hetero_mappo",
        args.output_dir,
        workers=args.workers,
        seed=args.seed,
        updates=args.updates,
        device="cuda",
        phase_stride_s=30.0,
        show_progress=True,
        checkpoint_updates=tuple(args.checkpoint_updates),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
