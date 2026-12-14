"""纯 RL v2 双轨对照配置生成与启动脚本（轨道 1 扩维+去均值 vs 轨道 2 分层头+温和切换代价）。

基于 Heavy 1584 星基准配置，消除 BC 归纳偏置并构造两组双轨实验臂：
1. t1_lowsw：低切换口径升级臂 —— 保留 10s 稳态保持掩码 + 每 10 轮重置，
   启用 8 维因果同伴头（含自身临期紧迫度与解堵收益）+ 临期路径内去均值门控，默认 160 轮；
2. t2_hier_sw05：无硬掩码腾挪臂 —— 移除稳态硬掩码，启用分层动作概率头（-3.5 / +1.5 / +2.0 / -2.5）
   + 8 维同伴头（含解堵收益与去均值）+ 温和切换代价（weights.switch=0.5, exempt=10s），默认 80 轮。
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
import sys


def build_purerl_v2_config(
    base_raw: dict,
    arm: str,
    *,
    updates: int | None = None,
    seed: int = 7,
    switch_weight: float = 0.5,
) -> dict:
    """构造纯 RL v2 训练配置字典（零 BC、零 BC-KL、全速编码器与 pooled 优势）。"""
    cfg_raw = deepcopy(base_raw)
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})

    if updates is None:
        updates = 160 if arm == "t1_lowsw" else 80

    # 双轨共享的纯 RL 优化基础配方：零 BC 起点、全网络 1.0x LR、余弦退火、熵退火 0.01 -> 0.001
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
            "enable_peer_opp_head": True,
            "peer_opp_dim": 8,
            "center_expiring_peer_opp": True,
            "peer_expiring_trigger_s": 10.0,
            "init_keep_logit_bias": 0.0,
        }
    )

    if arm == "t1_lowsw":
        tr.update(
            {
                "safe_keep_min_life_s": 10.0,
                "enable_hierarchical_head": False,
                "train_switch_weight": None,
                "train_switch_exempt_proactive_s": None,
            }
        )
    elif arm == "t2_hier_sw05":
        tr.update(
            {
                "safe_keep_min_life_s": None,
                "enable_hierarchical_head": True,
                "train_switch_weight": float(switch_weight),
                "train_switch_exempt_proactive_s": 10.0,
                # 注意：无稳态掩码时每事件约 45 条非强迫流（轨道 1 仅 ~2–3 条），
                # parallel.py 按事件对各流熵求和（ent ~ 8-10 nat），因此熵系数需按流数比例下调约 25 倍，
                # 防止 0.01 * H (~0.10) 压过 PPO 策略梯度 (~0.008) 而反推模型走向全员乱切高熵态。
                "entropy_coefficient": 0.0004,
                "entropy_coefficient_final": 0.00005,
            }
        )
    else:
        raise ValueError(f"未知纯 RL v2 实验臂：{arm}")

    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成或启动纯 RL v2 双轨对照实验")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("t1_lowsw", "t2_hier_sw05"), required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--checkpoint-updates", type=int, nargs="*", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    default_updates = 160 if args.arm == "t1_lowsw" else 80
    updates = int(args.updates) if args.updates is not None else default_updates
    if args.checkpoint_updates is not None:
        ckpts = tuple(int(x) for x in args.checkpoint_updates)
    elif args.arm == "t1_lowsw":
        ckpts = tuple(u for u in (40, 80, 120) if u < updates)
    else:
        ckpts = tuple(u for u in (20, 40, 60) if u < updates)

    base_raw = json.loads(args.base_config.read_text(encoding="utf-8-sig"))
    patched = build_purerl_v2_config(
        base_raw,
        args.arm,
        updates=updates,
        seed=args.seed,
        switch_weight=args.switch_weight,
    )
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[purerl_v2_prepare] arm={args.arm} seed={args.seed} updates={updates} "
        f"ckpts={ckpts} config={args.output_config}",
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
