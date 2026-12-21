"""配置驱动的双态场景（均质重负载场景 A / 热点突发与异构瓶颈带宽场景 B）纯 RL 训练脚本。

核心特性：
1. 完全由 `--base-config` 决定运行哪种场景：
   - `configs/v12_phase3_mega_heavy.json` -> 均质重负载场景 A（默认 8 维同伴特征）；
   - `configs/v12_phase3_mega_hotspot_hetbw.json` -> 北大西洋热点突发走廊 + 异构瓶颈带宽 + 大象/老鼠混流场景 B（自动启用 12 维瓶颈与业务分级同伴特征）；
2. 吸收 v4 经验，冷建链 PAT 权重默认退火至温和下限 `0.15 -> 0.05`（防止退火至 0.0 后策略后期漂移）；
3. 原生支持 `t1_anneal`（10s 稳态保持掩码）与 `t2_hier_anneal`（无稳态硬掩码 + 分层动作头），
   并通过 `--no-peer-opp-head --ablate-share --ablate-port` 支持三层同伴信息消融对照。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from leo_routing.learning.peer_opp import (
    COOP_HETBW_PEER_OPP_DIM,
    HETBW_PEER_OPP_DIM,
    PEER_OPP_DIM,
)


def infer_default_peer_opp_dim(base_raw: dict, *, coop_hier_gating: bool = False) -> int:
    """根据基础配置是否启用异构瓶颈带宽与协同门控自动选择 8 / 12 / 13 维同伴特征。"""
    env_cfg = base_raw.get("environment") or {}
    if env_cfg.get("link_bandwidth_profile") is not None:
        return COOP_HETBW_PEER_OPP_DIM if coop_hier_gating else HETBW_PEER_OPP_DIM
    return PEER_OPP_DIM


def build_hetbw_train_config(
    base_raw: dict,
    arm: str,
    *,
    updates: int | None = None,
    seed: int = 7,
    switch_weight: float = 0.5,
    pat_start_weight: float = 0.15,
    pat_start_weight_final: float = 0.05,
    pat_anneal_start_ratio: float = 0.5,
    pat_anneal_end_ratio: float = 1.0,
    hier_expiring_bias: float = 2.5,
    peer_opp_dim: int | None = None,
    enable_peer_opp_head: bool = True,
    ablate_share: bool = False,
    ablate_port: bool = False,
    enable_critic_bw_head: bool | None = None,
    pat_exempt_proactive: bool | None = None,
    peer_opp_bw_prior_scale: float = 0.0,
    entropy_final: float | None = None,
    learning_rate: float = 3e-4,
    peer_head_lr_scale: float = 1.0,
    ablate_peer_opp_peer_cols: bool = False,
    coop_hier_gating: bool = False,
    hier_bw_upgrade_bias: float = 0.5,
    hier_peer_unblock_bias: float = -1.0,
    retarget_charge_viable_target: bool = False,
    pat_dwell_scale_range: tuple[float, float] | None = None,
    init_checkpoint: Path | None = None,
    critic_lr: float | None = None,
    critic_warmup_updates: int = 4,
    actor_warmup_updates: int = 3,
    entropy_coef: float | None = None,
) -> dict:
    """构造同时兼容场景 A 与场景 B 的纯 RL 双轨训练配置字典。"""
    cfg_raw = deepcopy(base_raw)
    cfg_raw.pop("num_workers", None)
    tr = cfg_raw.setdefault("training", {})

    if updates is None:
        updates = 180 if arm == "t1_anneal" else 160

    has_hetbw = (cfg_raw.get("environment") or {}).get("link_bandwidth_profile") is not None
    use_coop_hier = bool(coop_hier_gating and arm == "t2_hier_anneal")
    resolved_peer_dim = (
        int(peer_opp_dim)
        if peer_opp_dim is not None
        else infer_default_peer_opp_dim(cfg_raw, coop_hier_gating=use_coop_hier)
    )
    resolved_critic_bw = (
        bool(enable_critic_bw_head) if enable_critic_bw_head is not None else has_hetbw
    )
    resolved_pat_exempt = (
        bool(pat_exempt_proactive)
        if pat_exempt_proactive is not None
        else (has_hetbw and arm == "t2_hier_anneal")
    )

    tr.update(
        {
            "updates": int(updates),
            "seed": int(seed),
            "device": "cuda",
            "bc_warmup_steps": 0,
            "init_bc_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
            "init_cf_checkpoint": None,
            "critic_steady_state_init": False if init_checkpoint is not None else tr.get("critic_steady_state_init", True),
            "bc_kl_coef": 0.0,
            "cf_kl_coef": 0.0,
            "actor_encoder_lr_scale": 1.0,
            "actor_encoder_lr_scale_after": None,
            "actor_encoder_lr_switch_actor_step": None,
            "advantage_mode": "pooled",
            "lr_schedule": "cosine",
            "learning_rate": float(learning_rate),
            "actor_lr_min_ratio": 0.1,
            "critic_warmup_updates": int(critic_warmup_updates),
            "actor_warmup_updates": int(actor_warmup_updates),
            "reset_env_every_updates": 10,
            "enable_peer_opp_head": bool(enable_peer_opp_head),
            "peer_opp_dim": resolved_peer_dim,
            "center_expiring_peer_opp": True,
            "peer_expiring_trigger_s": 10.0,
            "ablate_share": bool(ablate_share),
            "ablate_port": bool(ablate_port),
            "init_keep_logit_bias": 0.0,
            "train_pat_start_weight": float(pat_start_weight),
            "train_pat_start_weight_final": float(pat_start_weight_final),
            "train_pat_start_anneal_start_ratio": float(pat_anneal_start_ratio),
            "train_pat_start_anneal_end_ratio": float(pat_anneal_end_ratio),
            "enable_critic_bw_head": resolved_critic_bw,
            "train_pat_exempt_proactive": resolved_pat_exempt,
            "train_retarget_charge_viable_target": bool(retarget_charge_viable_target),
            "train_pat_dwell_scale_range": (
                [float(pat_dwell_scale_range[0]), float(pat_dwell_scale_range[1])]
                if pat_dwell_scale_range is not None
                else None
            ),
            "peer_opp_bw_prior_scale": float(peer_opp_bw_prior_scale),
            "actor_peer_head_lr_scale": float(peer_head_lr_scale),
            "ablate_peer_opp_peer_cols": bool(ablate_peer_opp_peer_cols),
        }
    )
    if critic_lr is not None:
        tr["critic_learning_rate"] = float(critic_lr)

    if arm == "t1_anneal":
        tr.update(
            {
                "safe_keep_min_life_s": 10.0,
                "enable_hierarchical_head": False,
                "train_switch_weight": None,
                "train_switch_exempt_proactive_s": None,
                "entropy_coefficient": 0.01,
                "entropy_coefficient_final": (
                    0.001 if entropy_final is None else float(entropy_final)
                ),
            }
        )
    elif arm == "t2_hier_anneal":
        hier_bias = (
            [
                -3.5,
                float(hier_expiring_bias),
                2.0,
                -2.5,
                float(hier_bw_upgrade_bias),
                float(hier_peer_unblock_bias),
            ]
            if use_coop_hier
            else [-3.5, float(hier_expiring_bias), 2.0, -2.5]
        )
        tr.update(
            {
                "safe_keep_min_life_s": None,
                "enable_hierarchical_head": True,
                "hier_route_bias_init": hier_bias,
                "train_switch_weight": float(switch_weight),
                "train_switch_exempt_proactive_s": 10.0,
                # 按每事件活跃流数自适应缩放熵系数，防止高熵正则压过协作梯度
                "entropy_coefficient": (0.0004 if entropy_coef is None else float(entropy_coef)),
                "entropy_coefficient_final": (
                    0.0001 if entropy_final is None else float(entropy_final)
                ),
            }
        )
    else:
        raise ValueError(f"未知训练实验臂：{arm}")

    return cfg_raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成或启动配置驱动的双态场景纯 RL 训练实验")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("t1_anneal", "t2_hier_anneal"), required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--pat-start-weight", type=float, default=0.15)
    parser.add_argument("--pat-start-weight-final", type=float, default=0.05)
    parser.add_argument("--pat-anneal-start-ratio", type=float, default=0.5)
    parser.add_argument("--pat-anneal-end-ratio", type=float, default=1.0)
    parser.add_argument("--hier-expiring-bias", type=float, default=2.5)
    parser.add_argument("--peer-opp-dim", type=int, default=None, help="覆写同伴特征维度（均质=8，异构=12）")
    parser.add_argument("--no-peer-opp-head", action="store_true", help="关闭顶层同伴机会成本残差头")
    parser.add_argument("--ablate-share", action="store_true", help="关闭底层同边共享消息 m^share")
    parser.add_argument("--ablate-port", action="store_true", help="关闭底层异向端口争用消息 m^port")
    parser.add_argument(
        "--enable-critic-bw-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否启用集中式 Critic 流级真实瓶颈带宽读出分支（默认随场景 B 自动开启）",
    )
    parser.add_argument(
        "--pat-exempt-proactive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否在训练期对必要临期主动预切换的冷建链免除 pat_start 塑形惩罚",
    )
    parser.add_argument(
        "--peer-opp-bw-prior-scale",
        type=float,
        default=0.0,
        help="12 维同伴头带宽线性维度温和可学习初值缩放因子（0.0 表示全零起点）",
    )
    parser.add_argument(
        "--entropy-final",
        type=float,
        default=None,
        help="覆写余弦/线性退火终值熵系数（t2_hier_anneal 默认 1e-4）",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Actor 基础学习率")
    parser.add_argument(
        "--peer-head-lr-scale",
        type=float,
        default=1.0,
        help="顶层同伴机会成本残差头相对 Actor 主干的学习率倍率",
    )
    parser.add_argument(
        "--ablate-peer-opp-peer-cols",
        action="store_true",
        help="公平消融：仅清零 12 维同伴特征中的同伴竞争维度 [1,2,3,4,7,11]，保留自身带宽与临期信号",
    )
    parser.add_argument(
        "--coop-hier-gating",
        action="store_true",
        help="启用 6 态协同机会感知分层门控，并伴随场景 B 自动开启 13 维带宽升级特征",
    )
    parser.add_argument(
        "--hier-bw-upgrade-bias",
        type=float,
        default=0.5,
        help="6 态分层门控中“带宽升级迁出机会态”初始路由偏置",
    )
    parser.add_argument(
        "--hier-peer-unblock-bias",
        type=float,
        default=-1.0,
        help="6 态分层门控中“同伴解堵协同让路态”初始路由偏置",
    )
    parser.add_argument(
        "--retarget-charge-viable-target",
        action="store_true",
        help="方案 A：仅对原在建目标健康且因果预计按期就绪、却仍改切冷链的临期重选取消豁免",
    )
    parser.add_argument(
        "--pat-dwell-scale-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="方案 C：训练期 FOU 扫描驻留时长随机化倍率区间（如 0.8 1.8）",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="方案 B：可选热启动检查点路径（复用权重并保留 Critic 偏置）",
    )
    parser.add_argument("--critic-lr", type=float, default=None, help="覆写 Critic 学习率")
    parser.add_argument("--critic-warmup-updates", type=int, default=4, help="Critic 独立预热轮数")
    parser.add_argument("--actor-warmup-updates", type=int, default=3, help="Actor 线性预热轮数")
    parser.add_argument("--entropy-coef", type=float, default=None, help="覆写初始熵系数")
    parser.add_argument("--checkpoint-updates", type=int, nargs="*", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    default_updates = 180 if args.arm == "t1_anneal" else 160
    updates = int(args.updates) if args.updates is not None else default_updates
    if args.checkpoint_updates is not None:
        ckpts = tuple(int(x) for x in args.checkpoint_updates if int(x) < updates)
    elif args.arm == "t1_anneal":
        ckpts = tuple(u for u in (100, 140) if u < updates)
    else:
        ckpts = tuple(u for u in (80, 120, 160) if u < updates)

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

    patched = build_hetbw_train_config(
        base_raw,
        args.arm,
        updates=updates,
        seed=args.seed,
        switch_weight=args.switch_weight,
        pat_start_weight=args.pat_start_weight,
        pat_start_weight_final=args.pat_start_weight_final,
        pat_anneal_start_ratio=args.pat_anneal_start_ratio,
        pat_anneal_end_ratio=args.pat_anneal_end_ratio,
        hier_expiring_bias=args.hier_expiring_bias,
        peer_opp_dim=args.peer_opp_dim,
        enable_peer_opp_head=enable_peer_head,
        ablate_share=ablate_share,
        ablate_port=ablate_port,
        enable_critic_bw_head=args.enable_critic_bw_head,
        pat_exempt_proactive=args.pat_exempt_proactive,
        peer_opp_bw_prior_scale=args.peer_opp_bw_prior_scale,
        entropy_final=args.entropy_final,
        learning_rate=args.learning_rate,
        peer_head_lr_scale=args.peer_head_lr_scale,
        ablate_peer_opp_peer_cols=bool(args.ablate_peer_opp_peer_cols),
        coop_hier_gating=bool(args.coop_hier_gating),
        hier_bw_upgrade_bias=args.hier_bw_upgrade_bias,
        hier_peer_unblock_bias=args.hier_peer_unblock_bias,
        retarget_charge_viable_target=bool(args.retarget_charge_viable_target),
        pat_dwell_scale_range=(
            (float(args.pat_dwell_scale_range[0]), float(args.pat_dwell_scale_range[1]))
            if args.pat_dwell_scale_range is not None
            else None
        ),
        init_checkpoint=args.init_checkpoint,
        critic_lr=args.critic_lr,
        critic_warmup_updates=args.critic_warmup_updates,
        actor_warmup_updates=args.actor_warmup_updates,
        entropy_coef=args.entropy_coef,
    )
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(patched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    eff_peer_dim = patched["training"]["peer_opp_dim"]
    eff_critic_bw = patched["training"]["enable_critic_bw_head"]
    eff_pat_ex = patched["training"]["train_pat_exempt_proactive"]
    eff_bw_prior = patched["training"]["peer_opp_bw_prior_scale"]
    eff_lr = patched["training"]["learning_rate"]
    eff_peer_lr = patched["training"]["actor_peer_head_lr_scale"]
    eff_abl_cols = patched["training"]["ablate_peer_opp_peer_cols"]
    eff_hier_bias = patched["training"].get("hier_route_bias_init")
    has_hetbw = patched.get("environment", {}).get("link_bandwidth_profile") is not None
    print(
        f"[hetbw_prepare] scenario={'B_hetbw_hotspot' if has_hetbw else 'A_uniform'} "
        f"arm={args.arm} method={train_method} seed={args.seed} updates={updates} peer_dim={eff_peer_dim} "
        f"coop_hier={bool(args.coop_hier_gating)} hier_bias={eff_hier_bias} "
        f"lr={eff_lr} peer_lr_scale={eff_peer_lr} critic_bw={eff_critic_bw} pat_exempt_proactive={eff_pat_ex} "
        f"bw_prior={eff_bw_prior} ablate_peer_cols={eff_abl_cols} "
        f"pat={args.pat_start_weight}->{args.pat_start_weight_final}@{args.pat_anneal_start_ratio}..{args.pat_anneal_end_ratio} "
        f"switch={args.switch_weight} "
        f"retarget_charge={bool(args.retarget_charge_viable_target)} "
        f"pat_dwell_range={args.pat_dwell_scale_range} "
        f"init_ckpt={args.init_checkpoint} "
        f"peer_head={enable_peer_head} ablate_share={ablate_share} ablate_port={ablate_port} "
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
