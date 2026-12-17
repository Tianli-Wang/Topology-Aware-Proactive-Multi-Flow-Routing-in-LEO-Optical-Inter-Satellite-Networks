"""由服务器 Studio 统一登记。先核验所有归档，再逐个追踪败局和中断恶化的胜局。"""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, action="append", required=True,
                        metavar=("CSV", "METHOD", "CHECKPOINT"))
    parser.add_argument("--config", default="configs/v12_phase3_mega_hotspot_hetbw.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = [paired_rows(path, name) for path, name, _ in args.runs]
    table = matrix(data)
    if not all(Path(p).is_file() for _, _, p in args.runs):
        parser.error("缺少模型权重")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"matrix.json").write_text(json.dumps(dict(runs=args.runs, table=table,
                                                          models=data), indent=2), encoding="utf8")
    # 同一测试场景仅重放一次基线，同时加入中断增加但仍获胜的反例。
    cache = {}
    jobs = [(i, seed, row) for i, run in enumerate(data) for seed, row in run.items()
            if row["delta"] > 0 or row["interruption_s"] > 0]
    for i, seed, row in make_progress(jobs, unit="pair", desc="Hetero-MAPPO / BTRDR-BW"):
        base = ["--config", args.config, "--order-seed", row["order_seed"],
                "--traffic-seed", row["traffic_seed"]]
        if seed not in cache:
            file = args.output/f"bw-{seed}.json"
            trace(base + ["--bw", "--output", str(file)])
            cache[seed] = json.loads(file.read_text(encoding="utf8"))
        bw = cache[seed]
        verify(row, bw, True)
        path = args.output/f"model-{i}-{seed}.json"
        trace(base + ["--checkpoint", args.runs[i][2], "--output", str(path)])
        model = json.loads(path.read_text(encoding="utf8"))
        verify(row, model, False)
        for metric, key in (("switches", "switches"), ("pat_starts", "pat"),
                            ("interruption_flow_seconds", "interruption_s"),
                            ("handover_missed_expiry", "missed"), ("completions", "completed")):
            if not math.isclose(model["summary"][metric] - bw["summary"][metric],
                                row[key], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"归档与追踪的 {metric} 不符")
        result = compare(model, bw)
        (args.output/f"pair-{i}-{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
