"""在 Studio 中按场景 B 的正式评测口径保存三种方法的逐步路由。"""

import argparse
from pathlib import Path

from eval_hetbw import (
    _load_clean_eval_raw, _make_baseline_methods, _verify_eval_integrity,
    evaluate_methods_parallel, write_eval_outputs,
)


def main():
    """只增加轨迹输出，检查点和两个基线共用业务、建链及调度顺序种子。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--order-seed", type=int, default=17)
    args = parser.parse_args()
    raw = _load_clean_eval_raw(Path("configs/v12_phase3_mega_hotspot_hetbw.json"),
                               switch_weight=0.0, exempt_proactive_s=None)
    baselines = _make_baseline_methods(args.order_seed)
    methods = {
        "Hetero-MAPPO": dict(kind="checkpoint", path=str(args.checkpoint.resolve(strict=True)),
                             deterministic=True, order_seed=args.order_seed),
        "BTRDR-BW": baselines["btrdr_bw_greedy"],
        "BTRDR-Rand": baselines["btrdr_rand"],
    }
    # 每个工作进程只写自己的方法目录。下级目录由评测器按顺序种子和测试种子区分。
    for name, spec in methods.items():
        spec["replay_dir"] = str(args.output_dir / name)
    report = evaluate_methods_parallel(
        raw, methods, [args.seed], until_s=600.0, max_steps=7200,
        order_seeds=[args.order_seed], num_workers=3, compute_delay_mode="none", show_progress=True)
    # 核对实际到达序列、完整时长和非法动作，避免把截断结果当成完整回放。
    _verify_eval_integrity(report, 600.0)
    write_eval_outputs(report, args.output_dir)


if __name__ == "__main__":
    main()
