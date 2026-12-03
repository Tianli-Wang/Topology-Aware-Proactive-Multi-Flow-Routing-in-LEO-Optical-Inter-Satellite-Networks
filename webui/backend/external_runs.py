"""只读发现同一账户在受信项目目录启动的 Phase 3 CLI 训练。"""

import json
import os
from pathlib import Path

import psutil
from fastapi import APIRouter
from .store import ROOT

router = APIRouter()
SOURCE = "Topology-Aware-Proactive-Multi-Flow-Routing-in-LEO-Optical-Inter-Satellite-Networks"


def latest_updates(path):
    """只读尾部有限长度，丢弃首尾可能不完整的 JSONL 行，避免干扰训练写入。"""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 256 * 1024))
        if stream.tell():
            stream.readline()
        rows = []
        for line in stream:
            if line.endswith(b"\n"):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows[-100:]


@router.get("/api/runs/external/active")
def active():
    """仅识别原生模块的 train 子命令，不接受客户端传入进程号或文件路径。"""
    roots = {ROOT.resolve(), (ROOT.parent / SOURCE).resolve()}
    jobs = []
    for proc in psutil.process_iter(["name"]):
        if not (proc.info["name"] or "").lower().startswith("python"):
            continue
        try:
            if hasattr(os, "getuid") and proc.uids().real != os.getuid():
                continue
            argv = proc.cmdline()
            if argv[1:4] != ["-m", "leo_routing.experiment.phase3", "train"]:
                continue
            cwd = Path(proc.cwd()).resolve()
            if cwd not in roots:
                continue

            def value(key):
                return argv[argv.index(key) + 1] if key in argv else None

            output = (cwd / value("--output")).resolve()
            if not output.is_relative_to(cwd / "outputs"):
                continue
            log = (output / "training.jsonl").resolve()
            history = (
                latest_updates(log) if log.parent == output and log.is_file() else []
            )
            config = (cwd / value("--config")).resolve()
            if not config.is_relative_to(cwd / "configs") or config.suffix != ".json":
                continue
            train = json.loads(config.read_text(encoding="utf8")).get("training", {})
            jobs.append(
                dict(
                    pid=proc.pid,
                    started=proc.create_time(),
                    name=config.stem,
                    method=value("--method"),
                    workers=value("--workers"),
                    device=value("--device"),
                    total_updates=value("--updates") or train.get("updates"),
                    output=str(output),
                    metrics=history[-1] if history else {},
                    reward_history=[r.get("mean_reward") for r in history],
                )
            )
        except (psutil.Error, OSError, TypeError, ValueError, IndexError):
            # 扫描时任务可能自然结束；其他用户或不能核实来源的进程不展示。
            continue
    return jobs
