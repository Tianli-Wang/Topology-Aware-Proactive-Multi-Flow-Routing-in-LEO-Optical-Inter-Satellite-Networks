"""启动可在 Studio 跟踪的脚本仿真，或运行独立 Phase 3 检查点评估。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def _extract_cli_option(argv: list[str], flag: str) -> str | None:
    """从子命令参数列表中提取指定选项值，兼容 --flag val 与 --flag=val。"""
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--job", required=True, help="服务器上的唯一任务目录名")
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int)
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
    if args.kind == "command":
        # 在写入初始状态前解析子命令的 --output 与 --method，便于 WebUI 直接关联训练曲线。
        command = args.argv[1:] if args.argv[0] == "--" else args.argv
        out_val = _extract_cli_option(command, "--output")
        if out_val:
            resolved_out = (project_root / out_val).resolve()
            if resolved_out.is_relative_to(project_root / "outputs"):
                training_output = str(resolved_out)
        command_method = _extract_cli_option(command, "--method")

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
        "status": "RUNNING",
        "completed": 0,
        "total": total_eval_runs,
    }
    if training_output is not None:
        state["training_output"] = training_output
    if command_method:
        state["method"] = command_method

    def publish(**values):
        # 原子替换保证 WebUI 轮询期间只能读到完整的状态文件。
        state.update(values)
        temporary = folder / "status.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        temporary.replace(folder / "status.json")

    publish()
    try:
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
            # 完整仿真脚本沿用原 CLI 和日志，工作台跟踪其实际退出状态。
            subprocess.run(command, check=True)
    except BaseException as error:
        publish(status="FAILED", finished=time.time(), error=f"{type(error).__name__}: {error}")
        raise
    publish(status="COMPLETED", finished=time.time())


if __name__ == "__main__":
    main()
