"""Track A 对照实验配置生成与训练辅助脚本。

基于远端 Heavy 1584 星基准配置，生成两份严格配对的 50 轮训练配置：
1. base（当前最优基线配方）：legacy 优势、极低固定熵 0.0002、恒定学习率、无同伴残差头；
2. tracka（新特征 + 升级版 PPO 配方）：零初始化因果同伴机会成本残差头、pooled 优势、
   熵系数线性退火（0.005 -> 0.001）、余弦学习率衰减、编码器分阶段提速（0.1 -> 0.3）与温和 BC-KL；
3. recipe_only（纯新配方消融）：关闭同伴残差头（enable_peer_opp_head=False），其余全部与 tracka 一致，
   用于严格拆分“升级版训练配方”与“因果同伴特征残差头”各自贡献。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys


def build_arm_config(base_raw: dict, arm: str, *, updates: int = 50, seed: int = 7) -> dict:
    """根据实验臂名称构造纯净的 Phase 3 训练配置字典（剥离非标准顶层字段）。"""
    cfg_raw = deepcopy(base_raw)
    # _load_raw_config 仅允许 scenario / environment / training / baselines 四个顶层键
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})
    tr["updates"] = int(updates)
    tr["seed"] = int(seed)
    tr["device"] = "cuda"

    if arm == "base":
        tr.update(
            {
                "enable_peer_opp_head": False,
                "advantage_mode": "legacy",
                "entropy_coefficient": 0.0002,
                "entropy_coefficient_final": None,
                "lr_schedule": "constant",
                "actor_lr_min_ratio": 0.1,
                "actor_encoder_lr_scale": 0.1,
                "actor_encoder_lr_scale_after": None,
                "actor_encoder_lr_switch_actor_step": None,
                "bc_kl_coef": 0.03,
            }
        )
    elif arm in ("tracka", "recipe_only"):
        tr.update(
            {
                "enable_peer_opp_head": (arm == "tracka"),
                "advantage_mode": "pooled",
                "entropy_coefficient": 0.005,
                "entropy_coefficient_final": 0.001,
                "lr_schedule": "cosine",
                "actor_lr_min_ratio": 0.1,
                "actor_encoder_lr_scale": 0.1,
                "actor_encoder_lr_scale_after": 0.3,
                "actor_encoder_lr_switch_actor_step": 11,
                "bc_kl_coef": 0.015,
            }
        )
    else:
        raise ValueError(f"未知实验臂：{arm}")
    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成并可选运行 Track A 配对训练配置")
    parser.add_argument("--base-config", type=Path, required=True, help="基准 Heavy config.json 路径")
    parser.add_argument("--arm", choices=("base", "tracka", "recipe_only"), required=True)
    parser.add_argument("--output-config", type=Path, required=True, help="生成的配置文件输出路径")
    parser.add_argument("--output-dir", type=Path, default=None, help="若设置且非 --prepare-only 则直接启动训练")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-updates", type=int, nargs="*", default=[10, 20, 30, 40])
    parser.add_argument("--prepare-only", action="store_true", help="仅写出配置 JSON，交由 phase3 CLI 启动")
    args = parser.parse_args(argv)

    base_raw = json.loads(args.base_config.read_text(encoding="utf-8-sig"))
    patched = build_arm_config(base_raw, args.arm, updates=args.updates, seed=args.seed)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[tracka_prepare] wrote arm={args.arm} config={args.output_config}", flush=True)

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
