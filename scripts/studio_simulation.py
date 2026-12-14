"""启动可在 Studio 跟踪的脚本仿真，或运行独立 Phase 3 检查点评估。"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil


# 常见多进程或训练脚本输出的进度行格式（分片完成度 / Update 轮次 / 通用 [x/y] 计数）
_PROGRESS_PATTERNS = (
    re.compile(r"\bshard\s+(\d+)\s*/\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\bUpdate\s+(\d+)\s*/\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\[(\d+)\s*/\s*(\d+)\]"),
)


def _extract_cli_option(argv: list[str], flag: str) -> str | None:
    """从子命令参数列表中提取指定选项值，兼容 --flag val 与 --flag=val。"""
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def _detect_training_command(argv: list[str]) -> bool:
    """判断子命令是否为训练调用（Phase 3 train 子命令或 *_train.py 训练启动脚本）。"""
    for idx, token in enumerate(argv):
        if token == "-m" and idx + 2 < len(argv):
            return argv[idx + 1 : idx + 3] == ["leo_routing.experiment.phase3", "train"]
    for token in argv:
        if token.endswith("_train.py"):
            return True
    return False


def _extract_script_label(argv: list[str]) -> str | None:
    """从子命令中提取模块名或脚本文件名，便于 WebUI 区分训练与分析仿真。"""
    for idx, token in enumerate(argv):
        if token == "-m" and idx + 1 < len(argv):
            return argv[idx + 1]
    for token in argv:
        if token.endswith(".py"):
            return Path(token).name
    return Path(argv[0]).name if argv else None


def _run_command_with_log(command: list[str], log_path: Path, on_progress) -> None:
    """以流式管道运行子命令，将标准输出同步写入 output.log 并节流上报进度。"""
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    last_emit_at = 0.0
    last_total: int | None = None
    with log_path.open("a", encoding="utf-8") as log_file:
        for raw_line in iter(proc.stdout.readline, b""):
            text = raw_line.decode("utf-8", errors="replace")
            # 先原样回显到终端，避免掩盖原生进度条或调试日志。
            sys.stdout.write(text)
            sys.stdout.flush()
            clean_line = text.rstrip("\r\n")
            # 处理包含 \r 覆盖刷新的进度行，取最后一段有效文本持久化到日志。
            if "\r" in clean_line:
                clean_line = clean_line.rsplit("\r", 1)[-1]
            if clean_line:
                log_file.write(clean_line + "\n")
                log_file.flush()
                for pattern in _PROGRESS_PATTERNS:
                    match = pattern.search(clean_line)
                    if not match:
                        continue
                    done = int(match.group(1))
                    total = int(match.group(2))
                    if total <= 0:
                        continue
                    now = time.monotonic()
                    if (
                        now - last_emit_at >= 1.0
                        or done >= total
                        or total != last_total
                    ):
                        last_emit_at = now
                        last_total = total
                        on_progress(
                            completed=done,
                            total=total,
                            last_message=clean_line[:240],
                        )
                    break
    returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command)


def _wait_for_predecessor(project_root: Path, wait_job: str, folder: Path, publish) -> None:
    """排队等待前置 Studio 任务完成，确保多个基准任务在 WebUI 可见的同时串行独占硬件资源。"""
    status_file = project_root / "outputs" / "studio_jobs" / wait_job / "status.json"
    log_path = folder / "output.log"
    wait_msg = f"排队等待前置任务 {wait_job} 完成（独占 NUMA1+GPU4 防计时干扰）..."
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"[studio_simulation] {wait_msg}\n")
    publish(last_message=wait_msg)

    missing_checks = 0
    while True:
        if not status_file.is_file():
            missing_checks += 1
            if missing_checks > 20:
                raise RuntimeError(f"前置任务 {wait_job} 状态文件始终不存在，终止当前排队任务")
            time.sleep(3.0)
            continue

        try:
            prev = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            time.sleep(3.0)
            continue

        prev_status = prev.get("status")
        if prev_status == "COMPLETED":
            done_msg = f"前置任务 {wait_job} 已完成，开始执行当前任务..."
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(f"[studio_simulation] {done_msg}\n")
            publish(last_message=done_msg)
            return
        if prev_status in ("FAILED", "STOPPED"):
            raise RuntimeError(f"前置任务 {wait_job} 未成功结束（{prev_status}），终止当前排队任务")
        if prev_status in ("QUEUED", "RUNNING"):
            prev_pid = prev.get("pid")
            prev_started = prev.get("started")
            alive = False
            if isinstance(prev_pid, int) and isinstance(prev_started, (int, float)):
                try:
                    proc = psutil.Process(prev_pid)
                    if (
                        abs(proc.create_time() - float(prev_started)) <= 0.5
                        and proc.status() != psutil.STATUS_ZOMBIE
                    ):
                        alive = True
                except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.Error):
                    alive = False
            if not alive:
                raise RuntimeError(f"前置任务 {wait_job} 进程异常退出，终止当前排队任务")
        time.sleep(3.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--job", required=True, help="服务器上的唯一任务目录名")
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--wait-job",
        help="启动后先登记 QUEUED 状态，排队等待同一 project 下指定前置任务 COMPLETED 后再执行计算",
    )
    commands = parser.add_subparsers(dest="kind", required=True)
    shell = commands.add_parser("command")
    shell.add_argument("argv", nargs=argparse.REMAINDER)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("--config", type=Path, required=True)
    evaluation.add_argument("--checkpoint", action="append", default=[],
                            help="检查点路径或名称=路径，可重复")
    evaluation.add_argument("--include-btrdr-rand", action="store_true")
    evaluation.add_argument("--mode", choices=("none", "measured"), required=True)
    evaluation.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    evaluation.add_argument("--order-seeds", type=int, nargs="+", default=[17, 29, 43])
    evaluation.add_argument("--until", type=float, default=600.0)
    evaluation.add_argument("--max-steps", type=int, default=7200)
    args = parser.parse_args()
    if not args.job or Path(args.job).name != args.job or args.job in (".", ".."):
        parser.error("任务名须为单个目录名")
    if args.wait_job:
        if Path(args.wait_job).name != args.wait_job or args.wait_job in (".", ".."):
            parser.error("--wait-job 须为单个目录名")
        if args.wait_job == args.job:
            parser.error("--wait-job 不能指向当前任务自身")
    if args.kind == "command" and not args.argv:
        parser.error("command 需要指定可执行命令")
    methods = {}
    if args.kind == "eval":
        if args.include_btrdr_rand:
            methods["btrdr_rand"] = {"kind": "btrdr_rand", "use_lookahead": True}
        for spec in args.checkpoint:
            name, separator, path = spec.partition("=")
            if not separator:
                name, path = "hetero_mappo", spec
            if not name or not path or name in methods:
                parser.error("检查点需要非空且唯一的名称和有效路径")
            methods[name] = {
                "kind": "checkpoint",
                "path": str(Path(path).resolve()),
                "action_digest": args.mode == "none",
            }
        if not methods:
            parser.error("eval 需要 --checkpoint 或 --include-btrdr-rand")

    project_root = args.project.resolve()
    command = []
    training_output = None
    command_method = None
    command_device = None
    command_script = None
    is_training_cmd = False
    command_total_updates = None
    if args.kind == "command":
        # 在写入初始状态前解析子命令的 --output / --output-dir / --method / --device / --updates / --config，
        # 便于 WebUI 直接关联训练曲线、区分训练与分析仿真任务。
        command = args.argv[1:] if args.argv[0] == "--" else args.argv
        out_val = _extract_cli_option(command, "--output") or _extract_cli_option(
            command, "--output-dir"
        )
        if out_val:
            resolved_out = (project_root / out_val).resolve()
            if resolved_out.is_relative_to(project_root / "outputs"):
                training_output = str(resolved_out)
        command_method = _extract_cli_option(command, "--method")
        command_device = _extract_cli_option(command, "--device")
        command_script = _extract_script_label(command)
        is_training_cmd = _detect_training_command(command)
        updates_val = _extract_cli_option(command, "--updates")
        if updates_val:
            try:
                command_total_updates = int(updates_val)
            except ValueError:
                command_total_updates = None
        if command_total_updates is None and is_training_cmd:
            cfg_val = _extract_cli_option(command, "--config")
            if cfg_val:
                try:
                    cfg_path = (project_root / cfg_val).resolve()
                    if cfg_path.is_relative_to(project_root / "configs") and cfg_path.is_file():
                        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                        raw_updates = cfg_data.get("training", {}).get("updates")
                        if isinstance(raw_updates, int):
                            command_total_updates = raw_updates
                except (OSError, ValueError):
                    pass

    total_eval_runs = (
        len(methods) * len(args.seeds) * len(args.order_seeds) if args.kind == "eval" else None
    )
    eval_workers = (
        args.workers
        if args.workers is not None
        else min(30, total_eval_runs or 1, os.cpu_count() or 1)
    )
    folder = project_root / "outputs" / "studio_jobs" / args.job
    folder.mkdir(parents=True)
    state = {
        "name": args.name,
        "kind": args.kind,
        "pid": os.getpid(),
        "started": psutil.Process().create_time(),
        "workers": eval_workers if args.kind == "eval" else args.workers,
        "status": "QUEUED" if args.wait_job else "RUNNING",
        "wait_job": args.wait_job,
        "completed": 0,
        "total": total_eval_runs,
    }
    if training_output is not None:
        state["training_output"] = training_output
    if command_method:
        state["method"] = command_method
    if command_device:
        state["device"] = command_device
    if command_script:
        state["script"] = command_script
    if args.kind == "command":
        state["is_training"] = is_training_cmd
    if command_total_updates is not None:
        state["total_updates"] = command_total_updates

    def publish(**values):
        # 原子替换保证 WebUI 轮询期间只能读到完整的状态文件。
        state.update(values)
        temporary = folder / "status.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        temporary.replace(folder / "status.json")

    try:
        if args.wait_job:
            publish(last_message=f"排队等待前置任务 {args.wait_job} 完成")
            _wait_for_predecessor(project_root, args.wait_job, folder, publish)
        # started 用于校验包装进程的 PID；执行时间另记，避免将等待计入耗时。
        publish(status="RUNNING", execution_started=time.time(), last_message="正在执行")
        if args.kind == "eval":
            from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
            from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs

            _ensure_cpp_backend(True)
            report = evaluate_methods_parallel(
                _load_raw_config(args.config),
                methods,
                args.seeds,
                order_seeds=args.order_seeds,
                until_s=args.until,
                max_steps=args.max_steps,
                num_workers=eval_workers,
                compute_delay_mode=args.mode,
                show_progress=True,
                on_run_complete=lambda count, total: publish(completed=count, total=total),
            )
            write_eval_outputs(report, folder)
        else:
            # 完整仿真脚本保留原生 CLI 终端输出，同时镜像到 output.log 并上报进度。
            _run_command_with_log(command, folder / "output.log", publish)
    except KeyboardInterrupt:
        publish(status="STOPPED", finished=time.time(), last_message="收到停止请求")
        raise
    except BaseException as error:
        publish(status="FAILED", finished=time.time(), error=f"{type(error).__name__}: {error}")
        raise
    publish(status="COMPLETED", finished=time.time())


if __name__ == "__main__":
    main()
