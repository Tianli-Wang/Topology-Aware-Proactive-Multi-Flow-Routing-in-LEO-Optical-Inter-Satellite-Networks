"""对照固定物理窗与自适应物理窗，逐批记录耗时、尾部工作量和采样分布。"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import parallel
from leo_routing.learning.trainer import TrainConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--schedules", nargs="+", choices=["fixed", "forecast", "shared_budget"],
                        default=["fixed", "shared_budget"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = json.loads((args.run / "config.json").read_text())
    checkpoint = torch.load(args.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    original = TrainConfig(**checkpoint["config"])
    # 固定策略，避免两组样本分布变化引起权重漂移，掩盖调度本身的耗时差异。
    keys = ("arch", "hidden_dim", "ablate_share", "ablate_port", "enable_alt_pool",
            "enable_bottleneck_pool", "enable_unified_head", "enable_critic_comp_readout")
    model = parallel.build_actor_critic(**{k: getattr(original, k) for k in keys})
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as log, make_progress(
        total=len(args.seeds) * len(args.schedules) * args.windows, desc="长尾对照", unit="窗"
    ) as progress:
        for idx, seed in enumerate(args.seeds):
            # 不同种子交替先运行 A 或 B；每组新建进程池，每批沿同一环境连续推进。
            for schedule in (args.schedules if idx % 2 == 0 else reversed(args.schedules)):
                cfg = replace(original, seed=seed, profile_collect=True, physical_window_schedule=schedule)
                with parallel.ParallelRolloutPool(raw, cfg, num_workers=args.workers,
                        phase_stride_s=checkpoint["summary"]["phase_stride_s"]) as pool:
                    for window in range(args.windows):
                        batch, stats = pool.collect(model, cfg.rollout_event_cap)
                        # 保存逐环境统计和秒数，便于核验总预算及事件上限；丢弃大图后再收下一批。
                        row = dict(seed=seed, schedule=schedule, window=window, workers=stats,
                                   parent=pool.last_collect_profile,
                                   active_flows=sum(r.active_flows for r in batch))
                        print(json.dumps(row), file=log, flush=True)
                        busy = [w["worker_busy_s"] for w in stats]
                        wall = row["parent"]["collect_wall_s"]
                        print(f"seed={seed} 调度={schedule} 窗={window} 墙钟={wall:.2f} "
                              f"最慢={max(busy):.2f} 中位={median(busy):.2f}", flush=True)
                        del batch
                        progress.update()


if __name__ == "__main__":
    main()
