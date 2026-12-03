"""独立 CPU 配对评估进程，使用现有评估器的到达序列校验与统计口径。"""

import json
import sys
import time
import shutil
import traceback

from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs
from .store import DATA, write_json


def evaluate(run_id, job_id):
    folder = DATA / run_id / "evaluation" / job_id
    status = folder / "status.json"
    try:
        job = json.loads((folder / "request.json").read_text(encoding="utf8"))
        config = json.loads((DATA / run_id / "config.json").read_text(encoding="utf8"))
        if "scenario" in job:
            config["scenario"] = job["scenario"]
            config["environment"] = job["environment"]
        if job["traffic_scale"] is not None:
            config["scenario"]["traffic_scale"] = job["traffic_scale"]
        write_json(status, dict(status="RUNNING", started=time.time()))
        methods = {
            "MAPPO": {
                "kind": "checkpoint",
                "path": str(DATA / run_id / "checkpoints" / job["checkpoint"]),
            }
        }
        if job["baseline"]:
            methods["BTRDR-Rand"] = {"kind": "btrdr_rand"}
        report = evaluate_methods_parallel(
            config,
            methods,
            job["seeds"],
            steps=job["steps"],
            num_workers=1,
            show_progress=True,
        )
        write_eval_outputs(report, folder)
        if job.get("automatic"):
            # 只比较同一实验固定协议的独立评估。以单位物理时间代价最小为优。
            score = report["summary"][0]["cost_per_physical_second_mean"]
            models = DATA / run_id / "checkpoints"
            record = models / "best.json"
            if score is not None and (
                not record.exists() or score < json.loads(record.read_text())["score"]
            ):
                temp = models / "best.tmp"
                shutil.copyfile(models / job["checkpoint"], temp)
                temp.replace(models / "best.pt")
                write_json(
                    record,
                    dict(score=score, checkpoint=job["checkpoint"], evaluation=job_id),
                )
        write_json(status, dict(status="COMPLETED", ended=time.time()))
    except Exception as exc:
        traceback.print_exc()
        write_json(status, dict(status="FAILED", error=str(exc)))


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
