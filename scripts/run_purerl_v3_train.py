"""纯 RL v3 双轨精炼配置生成与启动脚本（训练期温和冷建链塑形 + 两阶段分层解码）。

在 Pure RL v2 基础上精准解决两项定量瓶颈：
1. t1_v3_pat015（轨道 1 v3）：保留 10s 稳态保持掩码与 8 维同伴头+临期去均值，
   仅在训练期引入温和冷建链启发塑形（train_pat_start_weight=0.15，评估期仍保持纯物理 0.0）
   并延训至 200 轮，抑制星间冷链 PAT 过度启动（2953 -> ~1600 次），正面冲刺超越 btrdr_rand / bc_masked；
2. t2_v3_hier_pat015（轨道 2 v3）：在无稳态硬掩码下，结合修复后的“两阶段分层确定性解码”与
   train_pat_start_weight=0.15 + train_switch_weight=0.5 (10s 临期豁免) + 缩放熵 4e-4->5e-5，
   训练 160 轮释放临期及时预切换与按需让路腾挪能力。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys


def build_purerl_v3_config(
    base_raw: dict,
    arm: str,
    *,
    updates: int | None = None,
    seed: int = 7,
    switch_weight: float = 0.5,
    pat_start_weight: float = 0.15,
) -> dict:
    """构造纯 RL v3 训练配置字典（零 BC、8 维同伴头、临期去均值与训练期冷建链塑形）。"""
    cfg_raw = deepcopy(base_raw)
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})

    if updates is None:
        updates = 200 if arm == "t1_v3_pat015" else 160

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
            "critic_warmup_updates": 4,
            "actor_warmup_updates": 3,
            "reset_env_every_updates": 10,
            "enable_peer_opp_head": True,
            "peer_opp_dim": 8,
            "center_expiring_peer_opp": True,
            "peer_expiring_trigger_s": 10.0,
            "init_keep_logit_bias": 0.0,
            "train_pat_start_weight": float(pat_start_weight),
        }
    )

    if arm == "t1_v3_pat015":
        tr.update(
            {
                "safe_keep_min_life_s": 10.0,
                "enable_hierarchical_head": False,
                "train_switch_weight": None,
                "train_switch_exempt_proactive_s": None,
                "entropy_coefficient": 0.01,
                "entropy_coefficient_final": 0.001,
            }
        )
    elif arm == "t2_v3_hier_pat015":
        tr.update(
            {
                "safe_keep_min_life_s": None,
                "enable_hierarchical_head": True,
                "train_switch_weight": float(switch_weight),
                "train_switch_exempt_proactive_s": 10.0,
                # 按无硬掩码每事件约 45 条活跃流缩放熵正则系数，防止高熵奖励压倒策略梯度
                "entropy_coefficient": 0.0004,
                "entropy_coefficient_final": 0.00005,
            }
        )
    else:
        raise ValueError(f"未知纯 RL v3 实验臂：{arm}")

    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成或启动纯 RL v3 双轨精炼实验")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("t1_v3_pat015", "t2_v3_hier_pat015"), required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--pat-start-weight", type=float, default=0.15)
    parser.add_argument("--checkpoint-updates", type=int, nargs="*", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    default_updates = 200 if args.arm == "t1_v3_pat015" else 160
    updates = int(args.updates) if args.updates is not None else default_updates
    if args.checkpoint_updates is not None:
        ckpts = tuple(int(x) for x in args.checkpoint_updates)
    elif args.arm == "t1_v3_pat015":
        ckpts = tuple(u for u in (120, 160) if u < updates)
    else:
        ckpts = tuple(u for u in (80, 120) if u < updates)

    base_raw = json.loads(args.base_config.read_text(encoding="utf-8-sig"))
    patched = build_purerl_v3_config(
        base_raw,
        args.arm,
        updates=updates,
        seed=args.seed,
        switch_weight=args.switch_weight,
        pat_start_weight=args.pat_start_weight,
    )
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[purerl_v3_prepare] arm={args.arm} seed={args.seed} updates={updates} "
        f"pat_w={args.pat_start_weight} ckpts={ckpts} config={args.output_config}",
        flush=True,
    )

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
        updates=updates,
        device="cuda",
        phase_stride_s=30.0,
        show_progress=True,
        checkpoint_updates=ckpts,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
