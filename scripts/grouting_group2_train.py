"""Group 2 独立 RL 基线（GRouting，光链路适配版 Graph-DQN）场景 B 训练启动脚本。

在严格公平的物理约束、异构带宽自身感知特征、训练期塑形权重（switch=0.25, pat=0.15→0.05,
10 秒临期豁免）、稳态预热（60s）、周期重置（每 10 轮）及相同物理训练预算
（200 轮 × 64 并行环境 × 10 s = 128,000 工作秒）下训练单一种子 GRouting，
并自动保存第 80 / 120 / 160 / 200 轮检查点供验证集（301–305）统一选点。

注意：文件名以 `_train.py` 结尾，以便 `scripts/studio_simulation.py` 自动识别为训练任务
并在 Studio WebUI 训练监控面板中展示任务卡与曲线。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from leo_routing.learning.grouting import GRoutingTrainConfig, train_grouting


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 Group 2 光链路适配版 GRouting（Graph-DQN）")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"),
        help="场景 B 配置文件路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="检查点与训练日志输出目录",
    )
    parser.add_argument("--seed", type=int, default=7, help="随机种子（7 / 17 / 27）")
    parser.add_argument("--workers", type=int, default=64, help="并行采样进程数")
    parser.add_argument("--updates", type=int, default=200, help="总更新轮数")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--phase-stride-s", type=float, default=30.0, help="并行环境相位错峰步长（秒）")
    parser.add_argument("--rollout-physical-seconds", type=float, default=10.0)
    parser.add_argument("--rollout-event-cap", type=int, default=512)
    parser.add_argument("--replay-capacity", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates-per-collect", type=int, default=32)
    parser.add_argument("--max-transitions-per-worker", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epsilon-start", type=float, default=0.20)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--stable-epsilon-scale", type=float, default=0.05)
    parser.add_argument("--reward-mode", choices=("per_flow", "team"), default="per_flow")
    parser.add_argument("--disable-dueling", action="store_true", help="关闭 Dueling 状态价值与优势分解")
    parser.add_argument("--n-step-physical-s", type=float, default=3.0, help="连续时间多步 N-step 回报窗口（秒）")
    parser.add_argument("--per-flow-cancel-penalty", type=float, default=0.25, help="逐流主动 CANCEL 在建目标的塑形惩罚")
    parser.add_argument("--disable-per-flow-pat-shaping", action="store_true", help="关闭逐流非豁免建链 PAT 塑形扣费")
    parser.add_argument("--target-sync-interval", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-gnn-layers", type=int, default=2)
    parser.add_argument("--warmup-seconds", type=float, default=60.0)
    parser.add_argument("--reset-env-every-updates", type=int, default=10)
    parser.add_argument(
        "--checkpoint-updates",
        type=int,
        nargs="*",
        default=[80, 120, 160],
        help="需要额外落盘的中间检查点轮次（1-indexed）",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))

    # 严格对齐主方法 Hetero-MAPPO（w5_coop_s7）的训练物理预算、塑形权重、预热与重置口径
    # 差异仅在于算法本身：GRouting 使用同构链路状态图 + 仅自身带宽特征 + Double-DQN，不含任何同伴竞争感知头
    cfg = GRoutingTrainConfig(
        rollout_steps=32,
        updates=int(args.updates),
        hidden_dim=int(args.hidden_dim),
        num_gnn_layers=int(args.num_gnn_layers),
        learning_rate=float(args.lr),
        discount_rate=0.01,
        batch_size=int(args.batch_size),
        replay_capacity=int(args.replay_capacity),
        updates_per_collect=int(args.updates_per_collect),
        target_sync_interval=int(args.target_sync_interval),
        epsilon_start=float(args.epsilon_start),
        epsilon_end=float(args.epsilon_end),
        max_grad_norm=2.0,
        seed=int(args.seed),
        order_seed=17,
        order_mode="random",
        use_lookahead=True,
        device=args.device,
        rollout_physical_seconds=float(args.rollout_physical_seconds),
        rollout_event_cap=int(args.rollout_event_cap),
        warmup_seconds=float(args.warmup_seconds),
        reset_env_every_updates=int(args.reset_env_every_updates),
        train_switch_weight=0.25,
        train_pat_start_weight=0.15,
        train_pat_start_weight_final=0.05,
        train_pat_start_anneal_start_ratio=0.5,
        train_switch_exempt_proactive_s=10.0,
        train_pat_exempt_proactive=True,
        enable_path_bw_features=True,
        use_local_graph=True,
        skip_forced_transitions=True,
        max_transitions_per_worker=int(args.max_transitions_per_worker),
        q_steady_state_init=(args.reward_mode == "team"),
        lr_schedule="cosine",
        lr_min_ratio=0.1,
        use_amp_bf16=True,
        checkpoint_updates=tuple(int(u) for u in args.checkpoint_updates),
        enable_action_type_bias=True,
        route_type_bias_init=(-1.5, 2.0, 2.0, -1.5, 0.3),
        cancel_bias_init=-1.5,
        stable_epsilon_scale=float(args.stable_epsilon_scale),
        reward_mode=str(args.reward_mode),
        enable_dueling=not bool(args.disable_dueling),
        n_step_physical_s=float(args.n_step_physical_s),
        per_flow_cancel_penalty=(
            float(args.per_flow_cancel_penalty) if args.reward_mode == "per_flow" else None
        ),
        per_flow_pat_shaping=(
            args.reward_mode == "per_flow" and not bool(args.disable_per_flow_pat_shaping)
        ),
    )

    print(
        f"[grouting_group2_train] 启动 seed={cfg.seed}, workers={args.workers}, "
        f"updates={cfg.updates}, reward_mode={cfg.reward_mode}, dueling={cfg.enable_dueling}, "
        f"n_step={cfg.n_step_physical_s}s, cancel_pen={cfg.per_flow_cancel_penalty}, "
        f"pat_sh={cfg.per_flow_pat_shaping}, "
        f"phys_budget={cfg.updates * args.workers * cfg.rollout_physical_seconds:.0f}s, "
        f"out={args.output_dir}",
        flush=True,
    )
    summary = train_grouting(
        raw_config,
        cfg,
        args.output_dir,
        num_workers=int(args.workers),
        phase_stride_s=float(args.phase_stride_s),
        show_progress=True,
    )
    last = summary["last_update"]
    print(
        f"[grouting_group2_train] 完成 seed={cfg.seed} | "
        f"wall={summary['total_wall_seconds']:.1f}s | "
        f"cum_phys={summary['cumulative_physical_s']:.1f}s | "
        f"last_raw={last['raw_cost_per_physical_s']:.3f} | "
        f"last_inv={last['total_invalid']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
