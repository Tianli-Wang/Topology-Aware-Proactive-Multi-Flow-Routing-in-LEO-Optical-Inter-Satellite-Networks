"""由服务器 Studio 统一登记。先核验所有归档，再逐个（或并发）追踪指定种子及反例。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path

from audit_hetbw import compare, matrix, paired_rows
from trace_stage_interruptions import main as trace
from leo_routing.core.progress import make_progress


def verify(row, record, baseline):
    """核对原始分数及各项变化，拒绝顺位或检查点错误引发的轨迹漂移。"""
    expected = row["bw"] + (0 if baseline else row["delta"])
    if not math.isclose(record["cost_per_s"], expected, rel_tol=0, abs_tol=1e-6) or (
        record["arrivals_sha256"] != row["arrivals"]
        or record["pat_seed"] != int(row["pat_seed"])
        or record["order_seed"] != int(row["order_seed"])
        or record["traffic_seed"] != int(row["traffic_seed"])
    ):
        raise ValueError("回放与原始配对记录不符")


def _run_trace_task(argv: list[str]) -> str:
    """工作进程入口：执行单条轨迹逐流归因追踪并返回输出路径。"""
    trace(argv)
    return argv[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, action="append", required=True,
                        metavar=("CSV", "METHOD", "CHECKPOINT"))
    parser.add_argument("--config", default="configs/v12_phase3_mega_hotspot_hetbw.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="显式指定需要回放的测试种子列表；缺省时回放全部败局与中断上升胜局")
    parser.add_argument("--workers", type=int, default=1, help="并发追踪进程数（>1 时启用多进程回放）")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = [paired_rows(path, name) for path, name, _ in args.runs]
    table = matrix(data)
    if not all(Path(p).is_file() for _, _, p in args.runs):
        parser.error("缺少模型权重")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"matrix.json").write_text(json.dumps(dict(runs=args.runs, table=table,
                                                          models=data), indent=2), encoding="utf8")
    target_seeds = set(args.seeds) if args.seeds is not None else None
    jobs = [(i, seed, row) for i, run in enumerate(data) for seed, row in run.items()
            if (seed in target_seeds if target_seeds is not None else (row["delta"] > 0 or row["interruption_s"] > 0))]

    # 去重构建所有需回放的独立轨迹（BTRDR-BW 按种子去重，模型按 (i, seed) 去重）
    trace_tasks: dict[tuple[str, int, int], tuple[list[str], Path]] = {}
    for i, seed, row in jobs:
        base = ["--config", args.config, "--order-seed", row["order_seed"],
                "--traffic-seed", row["traffic_seed"]]
        bw_key = ("bw", -1, seed)
        if bw_key not in trace_tasks:
            bw_file = args.output / f"bw-{seed}.json"
            bw_cmd = base + ["--bw", "--output", str(bw_file)]
            if args.workers > 1:
                bw_cmd = ["--quiet-progress"] + bw_cmd
            trace_tasks[bw_key] = (bw_cmd, bw_file)
        m_key = ("model", i, seed)
        if m_key not in trace_tasks:
            m_file = args.output / f"model-{i}-{seed}.json"
            m_cmd = base + ["--checkpoint", args.runs[i][2], "--output", str(m_file)]
            if args.workers > 1:
                m_cmd = ["--quiet-progress"] + m_cmd
            trace_tasks[m_key] = (m_cmd, m_file)

    if args.workers > 1 and len(trace_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(trace_tasks))) as pool:
            futs = [pool.submit(_run_trace_task, cmd) for cmd, _ in trace_tasks.values()]
            for fut in make_progress(as_completed(futs), total=len(futs), unit="traj", desc="并发逐流归因追踪"):
                fut.result()
    else:
        for cmd, _ in make_progress(trace_tasks.values(), total=len(trace_tasks), unit="traj", desc="逐流归因追踪"):
            trace(cmd)

    cache = {}
    for i, seed, row in jobs:
        if seed not in cache:
            bw = json.loads((args.output / f"bw-{seed}.json").read_text(encoding="utf8"))
            verify(row, bw, True)
            cache[seed] = bw
        bw = cache[seed]
        model = json.loads((args.output / f"model-{i}-{seed}.json").read_text(encoding="utf8"))
        verify(row, model, False)
        for metric, key in (("switches", "switches"), ("pat_starts", "pat"),
                            ("interruption_flow_seconds", "interruption_s"),
                            ("handover_missed_expiry", "missed"), ("completions", "completed")):
            if not math.isclose(model["summary"][metric] - bw["summary"][metric],
                                row[key], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"归档与追踪的 {metric} 不符")
        result = compare(model, bw)
        (args.output / f"pair-{i}-{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
