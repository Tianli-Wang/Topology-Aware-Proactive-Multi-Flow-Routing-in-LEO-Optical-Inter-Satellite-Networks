"""第二轮性能诊断入口。所有产物写入 outputs/perf_round2 的新子目录。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import subprocess
from statistics import mean
from time import perf_counter

import numpy as np
import psutil
import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import parallel
from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params


ROOT = Path("outputs/perf_round2")
RUN = Path("outputs/phase3_bc_shaping_hetero_medium_seed7/train/hetero_mappo/seed_7")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def snapshot_machine(path):
    """保存绑定范围、NUMA 1 当时运行过的进程，以及 GPU 4 的占用快照。"""
    with path.open("w", encoding="utf-8") as out:
        print(datetime.now(timezone.utc).isoformat(), "affinity", sorted(os.sched_getaffinity(0)), file=out)
        cpus = Path("/sys/devices/system/node/node1/cpulist").read_text().strip()
        print("NUMA 1 CPU", cpus, file=out)
        out.flush()
        for command in (["uptime"], ["free", "-h"], ["nvidia-smi", "-i", "4"]):
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        node = set()
        for part in cpus.split(","):
            ends = list(map(int, part.split("-")))
            node.update(range(ends[0], ends[-1] + 1))
        ps = subprocess.check_output(
            ["ps", "-eo", "psr,pid,ppid,user,pcpu,stat,comm", "--sort=-pcpu"], text=True)
        header, *rows = ps.splitlines()
        print(header, file=out)
        for row in rows:
            if int(row.split()[0]) in node:
                print(row, file=out)


def initial(run, *, device):
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    raw = json.loads((run / "config.json").read_text())
    cfg = replace(TrainConfig(**checkpoint["config"]), device=device)
    torch.manual_seed(cfg.seed)
    model = parallel.build_actor_critic(
        arch=cfg.arch, hidden_dim=cfg.hidden_dim,
        ablate_share=cfg.ablate_share, ablate_port=cfg.ablate_port)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint, raw, cfg, model


def optimizers(model, cfg, checkpoint):
    actor, critic = split_actor_critic_params(model)
    actor_opt = torch.optim.Adam(actor, lr=cfg.learning_rate)
    critic_opt = torch.optim.Adam(critic, lr=cfg.critic_learning_rate or cfg.learning_rate)
    actor_opt.load_state_dict(deepcopy(checkpoint["optimizer_state"]["actor"]))
    critic_opt.load_state_dict(deepcopy(checkpoint["optimizer_state"]["critic"]))
    return actor_opt, critic_opt, actor, critic


def csv_row(handle, row):
    writer = csv.DictWriter(handle, fieldnames=list(row))
    if handle.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    handle.flush()


def summary(values):
    return {"mean": mean(values), "min": min(values), "max": max(values),
            "range": max(values)-min(values)}


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else None


def _tree_rss_mib() -> float:
    """统计当前进程及全部子进程（含 Worker 采样池）的总常驻内存（MiB）。"""
    proc = psutil.Process()
    total_rss = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total_rss += p.memory_info().rss
        except psutil.Error:
            continue
    return total_rss / (1024.0 * 1024.0)


def _write_scan_markdown(job_dir: Path | None, groups: list[dict]) -> None:
    """向 Studio 任务目录输出扫描汇总表，便于 WebUI 卡片直接展示。"""
    if job_dir is None or not groups:
        return
    lines = [
        "### Heavy Workers 全链路扫描汇总（5 轮稳态均值）",
        "",
        "| Workers | Collect (s) | Tail (s) | Max/Mean | Observe (s) | BTRDR (s) | SampleRound (s) | EnvStep (s) | Pack+IPC (s) | PPO (s) | Critic (s) | Actor (s) | H2D (s) | Peak VRAM (MiB) | Tree RSS (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in groups:
        ws = g.get("worker_sum_seconds", {})
        pack_ipc = (
            ws.get("pack_s", {}).get("mean", 0.0) + ws.get("ipc_send_s", {}).get("mean", 0.0)
        )
        rss_val = g.get("tree_rss_mib", {}).get("max", 0.0)
        lines.append(
            f"| {g['worker_count']} | {g['collect_wall_s']['mean']:.2f} | {g['tail_s']['mean']:.2f} | "
            f"{g['max_over_mean_busy']['mean']:.2f}x | {ws.get('observe_s', {}).get('mean', 0.0):.2f} | "
            f"{ws.get('btrdr_s', {}).get('mean', 0.0):.2f} | {ws.get('sample_round_s', {}).get('mean', 0.0):.2f} | "
            f"{ws.get('env_step_s', {}).get('mean', 0.0):.2f} | {pack_ipc:.2f} | "
            f"{g['ppo_wall_s']['mean']:.2f} | {g['critic_s']['mean']:.2f} | {g['actor_s']['mean']:.2f} | "
            f"{g['h2d_total_s']['mean']:.2f} | {g['peak_mib']['max']:.1f} | {rss_val:.1f} |"
        )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def scan(args, output):
    """同一 checkpoint 起跑，每个 N 正常推进独立轨迹及 7 个完整 PPO 更新。"""
    groups = []
    total_updates = len(args.workers) * 7
    done_updates = 0
    for n in args.workers:
        stage = output / f"workers_{n}"
        stage.mkdir(parents=True, exist_ok=True)
        snapshot_machine(stage / "machine_before.txt")
        checkpoint, raw, cfg, model = initial(args.run, device="cuda")
        cfg = replace(cfg, profile_collect=True)
        model = model.cuda()
        opt = optimizers(model, cfg, checkpoint)
        steps = [1024//n + int(i < 1024 % n) for i in range(n)]
        records = []
        slowest = Counter()
        with (
            parallel.ParallelRolloutPool(
                raw, cfg, num_workers=n,
                phase_stride_s=checkpoint["summary"]["phase_stride_s"]) as pool,
            (stage / "updates.csv").open("w", encoding="utf-8", newline="") as updates,
            (stage / "workers.csv").open("w", encoding="utf-8", newline="") as workers,
            make_progress(total=7, desc=f"collect+PPO N={n}", unit="upd") as progress,
        ):
            for i in range(7):
                rollouts, stats = pool.collect(model, steps)
                rss_after_collect = _tree_rss_mib()
                phase = pool.last_collect_profile
                wall = phase["collect_wall_s"]
                times = [s["profile"] for s in stats]
                busy = [p["busy_s"] for p in times]
                active = [p["busy_s"] - p["ipc_send_s"] for p in times]
                flows = [p["sum_k"] for p in times]
                squared = [p["sum_k2"] for p in times]
                slow = max(range(n), key=busy.__getitem__)
                mean_busy = mean(busy)
                max_over_mean_busy = (busy[slow] / mean_busy) if mean_busy > 0 else 1.0
                if i >= 2:
                    slowest[slow] += 1
                for wid, (p, stat) in enumerate(zip(times, stats)):
                    csv_row(workers, dict(update=i+1, warmup=i<2, worker=wid, steps=steps[wid],
                                          env_time=stat["env_time"], collect_wall_s=wall, **p))
                torch.cuda.synchronize()
                started = perf_counter()
                ppo_prof = {}
                metrics = parallel.update_mappo_from_rollouts(
                    model, *opt, rollouts, cfg, ppo_profile=ppo_prof
                )
                torch.cuda.synchronize()
                ppo = perf_counter() - started
                tree_rss_mib = max(rss_after_collect, _tree_rss_mib())
                done_updates += 1
                print(
                    f"[{done_updates}/{total_updates}] workers={n} upd={i+1}/7 "
                    f"collect={wall:.2f}s tail={busy[slow]-mean_busy:.2f}s (max/mean={max_over_mean_busy:.2f}) "
                    f"ppo={ppo:.2f}s (critic={ppo_prof.get('critic_s', 0.0):.2f}s "
                    f"actor={ppo_prof.get('actor_s', 0.0):.2f}s h2d={ppo_prof.get('h2d_total_s', 0.0):.2f}s)",
                    flush=True,
                )
                row = dict(update=i+1, warmup=i<2, workers=n, events=sum(steps),
                           decisions=sum(flows), mean_k=mean(flows)*n/sum(steps),
                           collect_ms_per_decision=1000*wall/sum(flows), ppo_wall_s=ppo,
                           worker_occupancy=mean_busy/wall, occupancy_excluding_send=mean(active)/wall,
                           worker_cpu_occupancy=mean(p["busy_cpu_s"] for p in times)/wall,
                           slowest_worker=slow, tail_s=busy[slow]-mean_busy,
                           max_over_mean_busy=max_over_mean_busy,
                           corr_sum_k=correlation(flows, busy), corr_sum_k2=correlation(squared, busy),
                           peak_mib=metrics["peak_vram_mb"], tree_rss_mib=tree_rss_mib, **ppo_prof, **phase)
                csv_row(updates, row)
                if i >= 2:
                    records.append(row)
                progress.set_postfix(collect=f"{wall:.2f}s", ppo=f"{ppo:.2f}s")
                progress.update()
        record = {k: summary([r[k] for r in records if r[k] is not None])
                  for k in records[0] if k not in {"warmup", "update", "slowest_worker"}
                  and any(r[k] is not None for r in records)}
        with (stage / "workers.csv").open() as worker_file:
            measured = [row for row in csv.DictReader(worker_file) if row["warmup"] == "False"]
        phases = ("weight_receive_s", "weight_load_s", "observe_s", "btrdr_s", "round_graph_s",
                  "sample_critic_s", "sample_round_s", "env_step_s", "bootstrap_s", "pack_s",
                  "ipc_send_s", "worker_unattributed_s", "busy_s", "busy_cpu_s")
        worker_phases = {
            phase: summary([sum(float(r[phase]) for r in measured if int(r["update"]) == i)
                            for i in range(3, 8)])
            for phase in phases
        }
        record.update(worker_count=n, step_lengths=dict(Counter(steps)), slowest_counts=dict(slowest),
                      worker_sum_seconds=worker_phases)
        write_json(stage / "summary.json", record)
        snapshot_machine(stage / "machine_after.txt")
        groups.append(record)
        # 每档完成即写入拟合输入，后续档若中断也可核查已有实测。
        write_json(output / "scan_summary.json", groups)
        _write_scan_markdown(getattr(args, "studio_job_dir", None), groups)
    ns = np.array([g["worker_count"] for g in groups])
    if len(ns) >= 2:
        real = np.array([g["collect_wall_s"]["mean"] for g in groups])
        serial, parallel_part = np.linalg.lstsq(
            np.column_stack((np.ones(len(ns)), 1/ns)), real, rcond=None)[0]
        fitted = serial + parallel_part/ns
        write_json(output / "fit.json", dict(serial_s=serial, parallel_s=parallel_part,
                                            residual_s=dict(zip(map(int, ns), real-fitted))))


_original_worker = parallel._rollout_worker_loop


def capture_worker(conn, raw, worker_id, *rest):
    """采一次后保存原始轨迹，仍走正常采样、打包和 IPC；采集耗时不用于 A/B。"""
    original = parallel.collect_rollout

    def save(*args, **kwargs):
        rollout = original(*args, **kwargs)
        path = Path(os.environ["LEO_PERF_CAPTURE_DIR"]) / f"worker_{worker_id:02}.pt"
        torch.save(rollout, path)
        return rollout

    parallel.collect_rollout = save
    _original_worker(conn, raw, worker_id, *rest)


def capture(args, output):
    snapshot_machine(output / "machine_before.txt")
    checkpoint, raw, cfg, model = initial(args.run, device="cpu")
    # 只采样，不创建 CUDA 上下文；预合批保持 A100 的实际分块上限。
    cfg = replace(cfg, r3_chunk_size=256, r3_max_demands_per_chunk=32768)
    old_worker = parallel._rollout_worker_loop
    os.environ["LEO_PERF_CAPTURE_DIR"] = str(output.resolve())
    parallel._rollout_worker_loop = capture_worker
    try:
        with parallel.ParallelRolloutPool(
            raw, cfg, num_workers=32, phase_stride_s=checkpoint["summary"]["phase_stride_s"]
        ) as pool:
            rollouts, _ = pool.collect(model, 32)
            events_cnt = sum(len(x.values) for x in rollouts)
            decisions_cnt = sum(x.total_flows for x in rollouts)
            write_json(output / "capture.json", dict(
                checkpoint=str(args.run.resolve()), events=events_cnt,
                decisions=decisions_cnt))
            print(f"[1/1] capture done: events={events_cnt} decisions={decisions_cnt}", flush=True)
            job_dir = getattr(args, "studio_job_dir", None)
            if job_dir is not None:
                job_dir.mkdir(parents=True, exist_ok=True)
                (job_dir / "summary_table.md").write_text(
                    f"### Heavy 固定批次采样捕获完成\n\n- Events: `{events_cnt}`\n- Decisions: `{decisions_cnt}`\n- Output: `{output}`\n",
                    encoding="utf-8",
                )
    finally:
        parallel._rollout_worker_loop = old_worker
        del os.environ["LEO_PERF_CAPTURE_DIR"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scan", "capture", "local", "local-verify", "local-footprint", "local-suite", "ppo", "ppo-verify", "ppo-suite"])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--selection", type=Path, help="local-verify 使用的固定事件索引")
    parser.add_argument("--wait-pid", type=int, help="PPO 完成 CPU 准备后，等待该实验进程释放 GPU")
    parser.add_argument("--out-dir", type=Path, default=None, help="可选确定性输出目录")
    parser.add_argument("--studio-job-dir", type=Path, default=None, help="可选 Studio 任务目录（用于输出 summary_table.md）")
    args = parser.parse_args()
    if args.mode in {"local", "local-verify", "local-footprint", "local-suite", "ppo", "ppo-verify", "ppo-suite"} and args.capture is None:
        parser.error(f"{args.mode} 需要 --capture")
    if args.mode in {"local-verify", "local-footprint"} and args.selection is None:
        parser.error(f"{args.mode} 需要 --selection")
    if args.mode == "scan" and any(n < 2 or n > 1024 for n in args.workers):
        parser.error("--workers 的每个值必须在 2–1024 之间")
    if args.out_dir is not None:
        output = args.out_dir
        output.mkdir(parents=True, exist_ok=True)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output = ROOT / f"{args.mode}_{stamp}"
        output.mkdir(parents=True)
    print(output, flush=True)
    parallel._configure_worker_threads()
    parallel._raise_nofile_limit()
    if args.mode == "local":
        from perf_round2_local import local
        local(args, output)
    elif args.mode == "local-verify":
        from perf_round2_local import verify
        verify(args, output)
    elif args.mode == "local-footprint":
        from perf_round2_local import footprint
        footprint(args, output)
    elif args.mode == "local-suite":
        from perf_round2_local import local_suite
        local_suite(args, output)
    elif args.mode == "ppo":
        from perf_round2_ppo import ab
        ab(args, output)
    elif args.mode == "ppo-verify":
        from perf_round2_ppo import verify_one_minibatch
        verify_one_minibatch(args, output)
    elif args.mode == "ppo-suite":
        from perf_round2_ppo import ppo_suite
        ppo_suite(args, output)
    else:
        {"scan": scan, "capture": capture}[args.mode](args, output)


if __name__ == "__main__":
    main()
