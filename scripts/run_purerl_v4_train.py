"""纯 RL v4 双轨精炼配置生成与启动脚本（冷链 PAT 后半程退火 + 轨道 2 临期提权）。

在 Pure RL v3 基础上进一步解决“高闭环利用率”与“高竞争让路率”的权衡：
1. t1_v4_anneal（轨道 1 v4）：保留 10s 稳态保持掩码与 8 维同伴头+临期去均值，
   训练前半程保持 train_pat_start_weight=0.15 养成主干复用习惯，后半程线性退火至 0.0，
   在保住闭环低 PAT 启动的同时解除后半程对“冷链绕路让道”的长期抑制；
2. t2_v4_hier_anneal（轨道 2 v4）：无稳态硬掩码，维持分层动作头 + sw=0.5 (10s 临期豁免) +
   缩放熵 4e-4->5e-5，同时把临期换路偏置 hier_route_bias_init[1] 从 +1.5 提至 +2.5，
   配合 PAT 0.15->0.0 退火，将无硬掩码版及时预切换率从 38.5% 推向 60%+，冲刺 <65/s。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys


def build_purerl_v4_config(
    base_raw: dict,
    arm: str,
    *,
    updates: int | None = None,
    seed: int = 7,
    switch_weight: float = 0.5,
    pat_start_weight: float = 0.15,
    pat_start_weight_final: float = 0.0,
    pat_anneal_start_ratio: float = 0.5,
    hier_expiring_bias: float = 2.5,
    enable_peer_opp_head: bool = True,
    ablate_share: bool = False,
    ablate_port: bool = False,
) -> dict:
    """构造纯 RL v4 训练配置字典（支持冷链 PAT 线性退火、分层临期偏置与同伴信息消融开关）。"""
    cfg_raw = deepcopy(base_raw)
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})

    if updates is None:
        updates = 200 if arm == "t1_v4_anneal" else 160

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
            "enable_peer_opp_head": bool(enable_peer_opp_head),
            "peer_opp_dim": 8,
            "center_expiring_peer_opp": True,
            "peer_expiring_trigger_s": 10.0,
            "ablate_share": bool(ablate_share),
            "ablate_port": bool(ablate_port),
            "init_keep_logit_bias": 0.0,
            "train_pat_start_weight": float(pat_start_weight),
            "train_pat_start_weight_final": float(pat_start_weight_final),
            "train_pat_start_anneal_start_ratio": float(pat_anneal_start_ratio),
        }
    )

    if arm == "t1_v4_anneal":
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
    elif arm == "t2_v4_hier_anneal":
        tr.update(
            {
                "safe_keep_min_life_s": None,
                "enable_hierarchical_head": True,
                "hier_route_bias_init": [-3.5, float(hier_expiring_bias), 2.0, -2.5],
                "train_switch_weight": float(switch_weight),
                "train_switch_exempt_proactive_s": 10.0,
                # 按无硬掩码每事件约 45 条活跃流缩放熵正则系数，防止高熵奖励压倒策略梯度
                "entropy_coefficient": 0.0004,
                "entropy_coefficient_final": 0.00005,
            }
        )
    else:
        raise ValueError(f"未知纯 RL v4 实验臂：{arm}")

    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成或启动纯 RL v4 双轨退火提权训练实验")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("t1_v4_anneal", "t2_v4_hier_anneal"), required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--pat-start-weight", type=float, default=0.15)
    parser.add_argument("--pat-start-weight-final", type=float, default=0.0)
    parser.add_argument("--pat-anneal-start-ratio", type=float, default=0.5)
    parser.add_argument("--hier-expiring-bias", type=float, default=2.5)
    parser.add_argument("--no-peer-opp-head", action="store_true", help="关闭顶层 8 维同伴机会成本残差头")
    parser.add_argument("--ablate-share", action="store_true", help="关闭底层同边共享消息 m^share")
    parser.add_argument("--ablate-port", action="store_true", help="关闭底层异向端口争用消息 m^port")
    parser.add_argument("--checkpoint-updates", type=int, nargs="*", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    default_updates = 200 if args.arm == "t1_v4_anneal" else 160
    updates = int(args.updates) if args.updates is not None else default_updates
    if args.checkpoint_updates is not None:
        ckpts = tuple(int(x) for x in args.checkpoint_updates)
    elif args.arm == "t1_v4_anneal":
        ckpts = tuple(u for u in (120, 160) if u < updates)
    else:
        ckpts = tuple(u for u in (80, 120) if u < updates)

    base_raw = json.loads(args.base_config.read_text(encoding="utf-8-sig"))
    enable_peer_head = not bool(args.no_peer_opp_head)
    ablate_share = bool(args.ablate_share)
    ablate_port = bool(args.ablate_port)
    if ablate_share and ablate_port:
        train_method = "wo_peer_msg"
    elif ablate_share:
        train_method = "wo_share"
    elif ablate_port:
        train_method = "wo_port"
    else:
        train_method = "hetero_mappo"

    patched = build_purerl_v4_config(
        base_raw,
        args.arm,
        updates=updates,
        seed=args.seed,
        switch_weight=args.switch_weight,
        pat_start_weight=args.pat_start_weight,
        pat_start_weight_final=args.pat_start_weight_final,
        pat_anneal_start_ratio=args.pat_anneal_start_ratio,
        hier_expiring_bias=args.hier_expiring_bias,
        enable_peer_opp_head=enable_peer_head,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
    )
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[purerl_v4_prepare] arm={args.arm} method={train_method} seed={args.seed} updates={updates} "
        f"pat={args.pat_start_weight}->{args.pat_start_weight_final}@{args.pat_anneal_start_ratio} "
        f"hier_exp_bias={args.hier_expiring_bias} peer_head={enable_peer_head} "
        f"ablate_share={ablate_share} ablate_port={ablate_port} ckpts={ckpts} config={args.output_config}",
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
        train_method,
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
