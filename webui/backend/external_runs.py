"""只读发现同一账户在受信项目目录启动的 Phase 3 CLI 训练。"""

import csv
import json
import os
from pathlib import Path
import time

import psutil
from fastapi import APIRouter
from .store import PROJECT_ROOT, ROOT

router = APIRouter()
SOURCE = "Topology-Aware-Proactive-Multi-Flow-Routing-in-LEO-Optical-Inter-Satellite-Networks"


def _cli_option(argv: list[str], key: str) -> str | None:
    """从命令行参数中提取选项值，兼容 --key val 与 --key=val。"""
    for idx, token in enumerate(argv):
        if token == key and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(f"{key}="):
            return token.split("=", 1)[1]
    return None


def _is_phase3_train_argv(argv: list[str]) -> bool:
    """判断 Python 进程命令行是否为 Phase 3 训练入口，允许 -m 前存在 -u/-O 等短开关。"""
    for idx in range(1, len(argv)):
        token = argv[idx]
        if token == "-m":
            return argv[idx + 1 : idx + 3] == ["leo_routing.experiment.phase3", "train"]
        if not token.startswith("-"):
            return False
    return False


def _extract_script_label(argv: list[str]) -> str | None:
    """从 Python 子进程命令行提取执行模块或脚本名称，用于前端卡片标识。"""
    for idx in range(1, len(argv)):
        token = argv[idx]
        if token == "-m" and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith("-"):
            continue
        return Path(token).name
    return None


def _valid_output_path(raw: str | Path, base_dir: Path, roots: set[Path]) -> str | None:
    """校验训练输出目录必须落在受信根路径的 outputs 目录下。"""
    try:
        resolved = (base_dir / raw).resolve()
    except OSError:
        return None
    for root in roots:
        if resolved.is_relative_to(root / "outputs"):
            return str(resolved)
    return None


def _find_training_output(state: dict, proc: psutil.Process | None, roots: set[Path], direct) -> str | None:
    """解析 studio_jobs 关联的训练输出目录：优先读 manifest，其次从运行中子进程命令行提取。"""
    recorded = state.get("training_output")
    if isinstance(recorded, str) and recorded:
        for root in roots:
            valid = _valid_output_path(recorded, root, roots)
            if valid is not None:
                return valid
    if proc is not None:
        for p in [proc, *direct]:
            try:
                argv = p.cmdline()
                # 同时兼容 --output 与独立脚本使用的 --output-dir 参数
                out_val = _cli_option(argv, "--output") or _cli_option(argv, "--output-dir")
                if not out_val:
                    continue
                valid = _valid_output_path(out_val, Path(p.cwd()).resolve(), roots)
                if valid is not None:
                    return valid
            except (psutil.Error, OSError, ValueError):
                continue
    return None


EVAL_SUMMARY_FIELDS = (
    "n_seeds",
    "hit_max_steps_runs",
    "cost_per_physical_second_mean",
    "waiting_flow_seconds_mean",
    "interruption_flow_seconds_mean",
    "switches_mean",
    "compute_delay_total_s_mean",
    "completion_rate_mean",
    "mean_step_wall_ms_mean",
    "elapsed_seconds_mean",
    "invalid_mean",
)


def _read_eval_summary(folder: Path) -> list[dict]:
    """读取独立 eval 任务生成的 main_perf_summary.csv，供前端展示方法对比表。"""
    summary_path = folder / "main_perf_summary.csv"
    try:
        if (
            not summary_path.is_file()
            or summary_path.resolve() != summary_path
            or summary_path.stat().st_size > 512 * 1024
        ):
            return []
        rows = []
        with summary_path.open(encoding="utf-8-sig", newline="") as stream:
            for raw in csv.DictReader(stream):
                method = (raw.get("method") or "").strip()
                if not method:
                    continue
                item: dict = {"method": method}
                for key in EVAL_SUMMARY_FIELDS:
                    val = raw.get(key)
                    if val is None or val == "":
                        item[key] = None
                        continue
                    try:
                        num = float(val)
                        item[key] = int(num) if key in ("n_seeds", "hit_max_steps_runs") and num.is_integer() else num
                    except ValueError:
                        item[key] = val
                rows.append(item)
        return rows
    except (OSError, ValueError):
        return []


def _read_log_tail(paths: list[Path], max_bytes: int = 16384, max_lines: int = 60) -> str | None:
    """只读输出目录下非符号链接 output.log 的尾部有限字节，供前端查看最新脚本日志。"""
    for folder in paths:
        log_path = folder / "output.log"
        try:
            if not log_path.is_file() or log_path.resolve() != log_path:
                continue
            with log_path.open("rb") as stream:
                size = stream.seek(0, 2)
                stream.seek(max(0, size - max_bytes))
                if stream.tell():
                    stream.readline()
                text = stream.read().decode("utf-8", errors="replace").strip()
            if not text:
                continue
            lines = text.splitlines()
            return "\n".join(lines[-max_lines:])
        except OSError:
            continue
    return None


def _read_progress_file(paths: list[Path]) -> dict | None:
    """读取可选的 progress.json，允许独立脚本上报 completed / total / last_message。"""
    for folder in paths:
        progress_path = folder / "progress.json"
        try:
            if (
                not progress_path.is_file()
                or progress_path.resolve() != progress_path
                or progress_path.stat().st_size > 64 * 1024
            ):
                continue
            data = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            continue
    return None


def _read_analysis_summary(paths: list[Path]) -> tuple[dict | None, str | None]:
    """读取分析脚本产出的 summary_table.json 与 summary_table.md，便于在 WebUI 展示结果。"""
    analysis_summary: dict | None = None
    summary_markdown: str | None = None
    for folder in paths:
        if analysis_summary is None:
            json_path = folder / "summary_table.json"
            try:
                if (
                    json_path.is_file()
                    and json_path.resolve() == json_path
                    and json_path.stat().st_size <= 256 * 1024
                ):
                    parsed = json.loads(json_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and (
                        isinstance(parsed.get("rows"), list)
                        or "total_decisions" in parsed
                        or "num_replayed_states" in parsed
                    ):
                        analysis_summary = parsed
            except (OSError, ValueError):
                pass
        if summary_markdown is None:
            md_path = folder / "summary_table.md"
            try:
                if (
                    md_path.is_file()
                    and md_path.resolve() == md_path
                    and md_path.stat().st_size <= 64 * 1024
                ):
                    text = md_path.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        summary_markdown = text
            except OSError:
                pass
        if analysis_summary is not None and summary_markdown is not None:
            break
    return analysis_summary, summary_markdown


def _descendants(pid, index):
    """遍历本次请求的父子关系快照。用已访问集合防止进程退出或 PID 复用造成环路。"""
    seen = {pid}
    pending = list(index.get(pid, ()))
    while pending:
        child = pending.pop()
        if child.pid not in seen:
            seen.add(child.pid)
            yield child
            pending.extend(index.get(child.pid, ()))


def _collect_live_telemetry(live_proc, direct, children):
    """复用请求级进程快照，避免对每张卡反复扫描整台服务器的进程表。"""
    telemetry: dict = {}
    telemetry["live_children"] = len(children)
    total_rss = 0
    for proc in [live_proc, *children]:
        try:
            total_rss += proc.memory_info().rss
        except psutil.Error:
            continue
    if total_rss > 0:
        telemetry["rss_mb"] = round(total_rss / (1024 * 1024), 1)
    for proc in direct:
        try:
            argv = proc.cmdline()
        except (psutil.Error, OSError):
            continue
        script = _extract_script_label(argv)
        if script:
            telemetry["script"] = script
        if _is_phase3_train_argv(argv):
            telemetry["is_training"] = True
            break
    return telemetry


def monitored_simulations(include_recent, roots: set[Path] | None = None):
    """读取可信项目下的任务状态，按进程启动时刻识别退出或重用的 PID。"""
    if roots is None:
        roots = {ROOT.resolve(), (ROOT.parent / SOURCE).resolve(), PROJECT_ROOT.resolve()}
    base = PROJECT_ROOT / "outputs" / "studio_jobs"
    active_jobs, recent_jobs = [], []
    now = time.time()
    # Linux 上每次 children() 都会重新构建全机 PID 映射。首次遇到存活任务时才取一次。
    index = None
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
            # 兼容尚未更新的脚本：旧包装器等待前置任务时也写 RUNNING。
            if (status == "RUNNING" and not state.get("execution_started")
                    and str(state.get("last_message") or "").startswith("排队等待前置任务 ")):
                status = "QUEUED"
            live_proc = None
            if status in ("QUEUED", "RUNNING"):
                try:
                    proc = psutil.Process(state["pid"])
                    if abs(proc.create_time() - state["started"]) > 0.5 or proc.status() == psutil.STATUS_ZOMBIE:
                        status = "FAILED"
                    else:
                        live_proc = proc
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    status = "FAILED"
                if status == "FAILED":
                    state["error"] = "任务进程已退出，未写入最终状态"
            if status not in ("QUEUED", "RUNNING") and not include_recent:
                continue
            direct = []
            if live_proc is not None and status == "RUNNING":
                if index is None:
                    index = {}
                    for child in psutil.process_iter(["ppid"]):
                        index.setdefault(child.info.get("ppid"), []).append(child)
                direct = index.get(state["pid"], [])
            training_output = _find_training_output(state, live_proc, roots, direct) if status != "QUEUED" else None
            started = state.get("started")
            finished = state.get("finished")
            elapsed_seconds = None
            if status == "QUEUED" and isinstance(started, (int, float)):
                state["queued_seconds"] = max(0.0, now - float(started))
            # 新任务不计入排队耗时；历史任务没有 execution_started 则沿用旧口径。
            execution_started = state.get("execution_started") or started
            if status != "QUEUED" and isinstance(execution_started, (int, float)):
                end_ts = finished if status != "RUNNING" and isinstance(finished, (int, float)) else now
                if not (state.get("wait_job") and not state.get("execution_started")):
                    elapsed_seconds = max(0.0, float(end_ts) - float(execution_started))

            job = dict(
                state,
                status=status,
                output=str(manifest.parent),
                method=state.get("method") or "Phase 3",
                metrics={},
                pid=state["pid"] if status in ("QUEUED", "RUNNING") else None,
            )
            if elapsed_seconds is not None:
                job["elapsed_seconds"] = elapsed_seconds
            if training_output is not None:
                job["training_output"] = training_output

            candidate_dirs = [manifest.parent]
            if training_output is not None:
                candidate_dirs.insert(0, Path(training_output))

            if live_proc is not None and status == "RUNNING":
                telemetry = _collect_live_telemetry(live_proc, direct, list(_descendants(state["pid"], index)))
                for key, val in telemetry.items():
                    if key not in job or job[key] is None or key in ("live_children", "rss_mb"):
                        job[key] = val

            progress = _read_progress_file(candidate_dirs)
            if progress:
                if job.get("total") is None and isinstance(progress.get("total"), (int, float)):
                    job["total"] = int(progress["total"])
                if isinstance(progress.get("completed"), (int, float)):
                    prog_done = int(progress["completed"])
                    if prog_done > (job.get("completed") or 0):
                        job["completed"] = prog_done
                if not job.get("last_message"):
                    msg = progress.get("last_message") or progress.get("stage")
                    if isinstance(msg, str) and msg.strip():
                        job["last_message"] = msg.strip()[:240]

            log_tail = _read_log_tail([manifest.parent, *([Path(training_output)] if training_output else [])])
            if log_tail:
                job["log_tail"] = log_tail

            if state.get("kind") == "eval":
                eval_summary = _read_eval_summary(manifest.parent)
                if eval_summary:
                    job["eval_summary"] = eval_summary
            else:
                analysis_summary, summary_markdown = _read_analysis_summary(candidate_dirs)
                if analysis_summary is not None:
                    job["analysis_summary"] = analysis_summary
                if summary_markdown is not None:
                    job["summary_markdown"] = summary_markdown

            (active_jobs if status in ("QUEUED", "RUNNING") else recent_jobs).append(job)
        except (OSError, ValueError, TypeError, KeyError, psutil.Error):
            continue
    # 正在执行的任务在前；排队任务按登记顺序排列。
    active_jobs.sort(key=lambda j: (j["status"] != "RUNNING", -(j.get("started") or 0) if j["status"] == "RUNNING" else (j.get("started") or 0)))
    if include_recent:
        # 一批排队任务可能同时失败，给已完成的评估和训练保留独立名额。
        recent_jobs.sort(key=lambda j: j.get("finished") or j.get("started") or 0, reverse=True)
        active_jobs.extend([j for j in recent_jobs if j["status"] == "COMPLETED"][:12])
        active_jobs.extend([j for j in recent_jobs if j["status"] != "COMPLETED"][:4])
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
    roots = {ROOT.resolve(), (ROOT.parent / SOURCE).resolve(), PROJECT_ROOT.resolve()}
    jobs = []
    for proc in psutil.process_iter(["name"]):
        if not (proc.info["name"] or "").lower().startswith("python"):
            continue
        try:
            if hasattr(os, "getuid") and proc.uids().real != os.getuid():
                continue
            argv = proc.cmdline()
            if not _is_phase3_train_argv(argv):
                continue
            cwd = Path(proc.cwd()).resolve()
            if cwd not in roots:
                continue

            def value(key):
                return _cli_option(argv, key)

            out_arg = value("--output")
            cfg_arg = value("--config")
            if not out_arg or not cfg_arg:
                continue
            output = (cwd / out_arg).resolve()
            if not output.is_relative_to(cwd / "outputs"):
                continue
            log = (output / "training.jsonl").resolve()
            history = (
                latest_updates(log) if log.parent == output and log.is_file() else []
            )
            config = (cwd / cfg_arg).resolve()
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
                    history=history,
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
            if "reward_history" not in job:
                job["reward_history"] = [r.get("mean_reward") for r in job["history"]]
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

    # 将 studio_jobs 训练卡与对应的 phase3 train 记录合并去重，单张卡片同时展示进度状态与训练曲线。
    monitored = monitored_simulations(include_recent, roots)
    jobs_by_output = {j["output"]: j for j in jobs}
    merged_outputs: set[str] = set()
    for m in monitored:
        target = m.get("training_output")
        if not target:
            continue
        matched = jobs_by_output.get(target)
        if matched is not None:
            for key in ("metrics", "reward_history", "history", "evaluations", "total_updates", "device"):
                if key in matched:
                    m[key] = matched[key]
            if "reward_history" not in m:
                m["reward_history"] = [r.get("mean_reward") for r in (m.get("history") or [])]
            if matched.get("method"):
                m["method"] = matched["method"]
            m["is_training"] = True
            merged_outputs.add(target)
        else:
            folder = Path(target)
            log = folder / "training.jsonl"
            if log.is_file() and log.resolve() == log:
                hist = latest_updates(log)
                m["history"] = hist
                m["metrics"] = hist[-1] if hist else {}
                m["reward_history"] = [r.get("mean_reward") for r in hist]
                summary_path = folder / "summary.json"
                if summary_path.is_file() and summary_path.resolve() == summary_path:
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf8"))
                        m["total_updates"] = summary.get("config", {}).get("updates")
                        m["device"] = summary.get("resolved_device")
                    except (OSError, ValueError):
                        pass

    return monitored + [j for j in jobs if j["output"] not in merged_outputs]
