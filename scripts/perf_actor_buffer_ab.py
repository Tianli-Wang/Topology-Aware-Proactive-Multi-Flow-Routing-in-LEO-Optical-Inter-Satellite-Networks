"""在 Studio 中用同一 Heavy checkpoint 对照局部图缓冲区的两种交接方式。"""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import graph, parallel, trainer
from leo_routing.learning.hetero_model import HeteroFlowActorCritic


def _install_worker_timers():
    """由 spawn 子进程单独安装计时器，避免修改常规训练的热路径。"""
    totals = {}

    def time_method(cls, name, key):
        original = getattr(cls, name)

        def measured(*args, **kwargs):
            start = perf_counter()
            result = original(*args, **kwargs)
            totals[key] += perf_counter() - start
            if key == "cpp_actor_s" and result is not None:
                totals["cpp_actor_calls"] += 1
            return result

        setattr(cls, name, measured)

    keys = ("local_slice_s", "cpp_actor_s", "cpp_actor_calls")
    totals.update(dict.fromkeys(keys, 0))
    time_method(graph.RoundGraphCache, "build_local_substep_graph", "local_slice_s")
    time_method(HeteroFlowActorCritic, "_try_cpp_actor_logits", "cpp_actor_s")
    original_collect = parallel.collect_rollout

    def collect(*args, **kwargs):
        # 每次收集只累计本批采样，原有 worker 计时仍负责记录派发、全局构图和 IPC。
        totals.update(dict.fromkeys(keys, 0))
        rollout = original_collect(*args, **kwargs)
        kwargs["timings"].update(totals)
        return rollout

    parallel.collect_rollout = collect


def fingerprint(batch):
    """对比实际选中动作、掩码及回算所需的旧概率，不把计时混入指纹。"""
    digest = hashlib.sha256()
    for rollout in batch:
        digest.update(json.dumps([rollout.rewards, rollout.durations, rollout.sample_old_lps]).encode())
        for chunk in rollout.actor_chunks_cpu:
            for item in chunk:
                if isinstance(item, torch.Tensor):
                    digest.update(item.contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--order", default="ABBA", choices=["AB", "ABBA"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load(args.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    raw = json.loads((args.run / "config.json").read_text())
    # 沿用训练设备配置，以相同的显存档位选择 worker 图打包上限。
    # Actor / Critic 采样仍在 CPU，脚本不执行 GPU 更新。
    cfg = replace(trainer.TrainConfig(**ckpt["config"]), profile_collect=True)
    model = parallel.build_actor_critic(**{key: getattr(cfg, key) for key in (
        "arch", "hidden_dim", "ablate_share", "ablate_port", "enable_alt_pool",
        "enable_bottleneck_pool", "enable_unified_head", "enable_critic_comp_readout",
    )})
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with make_progress(total=len(args.order), desc="Heavy A/B", unit="批") as bar:
        for group in args.order:
            # 重新建池使每组从相同的星历相位、业务流量、随机种子与预热状态开始。
            os.environ["LEO_EXPERIMENT_DIRECT_ACTOR_BUFFERS"] = str(int(group == "B"))
            with parallel.ParallelRolloutPool(
                raw, cfg, num_workers=args.workers,
                phase_stride_s=ckpt["summary"]["phase_stride_s"],
            ) as pool:
                # 与正式训练一致：物理时间窗口用独立的事件上限，不能误用固定步数配置。
                limit = cfg.rollout_steps if cfg.rollout_physical_seconds is None else cfg.rollout_event_cap
                batch, stats = pool.collect(model, limit)
                parent = pool.last_collect_profile
            slow = max(range(len(stats)), key=lambda i: stats[i]["worker_busy_s"])
            row = dict(
                group=group, parent=parent, slow=slow, events=sum(s["batch_events"] for s in stats),
                median_busy_s=median(s["worker_busy_s"] for s in stats),
                physical_s=sum(s["batch_physical_s"] for s in stats),
                fingerprint=fingerprint(batch), stats=stats,
            )
            rows.append(row)
            del batch
            args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"{group}: {parent['collect_wall_s']:.2f}s, events={row['events']}, "
                  f"slow={slow}, fingerprint={row['fingerprint']}", flush=True)
            bar.update()


if __name__ == "__mp_main__":
    _install_worker_timers()
elif __name__ == "__main__":
    main()
