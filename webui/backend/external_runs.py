"""只读发现同一账户在受信项目目录启动的 Phase 3 CLI 训练。"""

import json
import csv
import os
from pathlib import Path

import psutil
from fastapi import APIRouter
from .store import PROJECT_ROOT, ROOT

router = APIRouter()
SOURCE = "Topology-Aware-Proactive-Multi-Flow-Routing-in-LEO-Optical-Inter-Satellite-Networks"


def monitored_simulations(include_recent):
    """读取可信项目下的任务状态，按进程启动时刻识别退出或重用的 PID。"""
    base = PROJECT_ROOT / "outputs" / "studio_jobs"
    active_jobs, recent_jobs = [], []
    for manifest in base.glob("*/status.json"):
        try:
            if manifest.resolve() != manifest or manifest.stat().st_size > 64 * 1024:
                continue
            state = json.loads(manifest.read_text(encoding="utf-8"))
            # 显示名独立保存，运行中可改名，进度写入也不会覆盖它。
            label_path = manifest.with_name("display_name.txt")
            if label_path.resolve() == label_path and label_path.is_file() and label_path.stat().st_size <= 1024:
                label = label_path.read_text(encoding="utf-8").strip()
                if label:
                    state["name"] = label
            status = state["status"]
            if status == "RUNNING":
                try:
                    proc = psutil.Process(state["pid"])
                    if abs(proc.create_time() - state["started"]) > 0.1 or proc.status() == psutil.STATUS_ZOMBIE:
                        status = "FAILED"
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    status = "FAILED"
                if status == "FAILED":
                    state["error"] = "任务进程已退出，未写入最终状态"
            job = dict(
                state,
                status=status,
                output=str(manifest.parent),
                method="Phase 3",
                metrics={},
                pid=state["pid"] if status == "RUNNING" else None,
            )
            (active_jobs if status == "RUNNING" else recent_jobs).append(job)
        except (OSError, ValueError, TypeError, KeyError, psutil.Error):
            continue
    if include_recent:
        active_jobs.extend(sorted(recent_jobs, key=lambda j: j["started"], reverse=True)[:8])
    return active_jobs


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
def active(include_recent: bool = False):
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
    if include_recent:
        # 训练进程退出后，配对评估才可能生成结果。保留最近完成的实验供页面继续观察。
        known = {j["output"] for j in jobs}
        for root in roots:
            base = root / "outputs"
            files = [
                p
                for p in base.glob("phase3_*/train/*/seed_*/summary.json")
                if p.resolve() == p
            ]
            for p in sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)[:8]:
                folder = p.parent
                if str(folder) in known or not (folder / "training.jsonl").is_file():
                    continue
                try:
                    summary = json.loads(p.read_text(encoding="utf8"))
                    jobs.append(
                        dict(
                            output=str(folder),
                            name=folder.parents[2].name,
                            method=folder.parent.name,
                            device=summary.get("resolved_device"),
                            workers=summary.get("num_workers"),
                            total_updates=summary.get("config", {}).get("updates"),
                            metrics=summary.get("last_update", {}),
                            pid=None,
                        )
                    )
                    known.add(str(folder))
                except (OSError, ValueError):
                    continue
        for job in jobs:
            folder = Path(job["output"])
            log = folder / "training.jsonl"
            job["history"] = (
                latest_updates(log) if log.resolve() == log and log.is_file() else []
            )
            job["evaluations"] = []
            # 仅使用同实验、同训练种子、同方法的标准配对评估；其他协议单独存储。
            if folder.parents[1].name != "train" or not folder.name.startswith("seed_"):
                continue
            report = (
                folder.parents[2]
                / "eval"
                / ("train_" + folder.name)
                / "main_perf_summary.csv"
            )
            if report.is_file() and report.resolve() == report:
                try:
                    with report.open(encoding="utf-8-sig", newline="") as stream:
                        for row in csv.DictReader(stream):
                            delay = row.get("mean_end_to_end_seconds_mean")
                            if row.get("method") == job["method"] and delay:
                                job["evaluations"].append(
                                    [report.stat().st_mtime * 1000, float(delay) * 1000]
                                )
                except (OSError, ValueError):
                    pass
    return monitored_simulations(include_recent) + jobs
