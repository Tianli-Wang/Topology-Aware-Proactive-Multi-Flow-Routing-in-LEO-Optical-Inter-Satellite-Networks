"""验证脚本训练退出后，六图仍能读取同一模型和训练种子的独立评估，以及 studio_jobs 曲线合并去重。"""
import json

from webui.backend import external_runs


def test_completed_run_delay_uses_paired_method_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [])
    pilot = tmp_path / "outputs" / "phase3_medium"
    model = pilot / "train" / "hetero_mappo" / "seed_7"
    model.mkdir(parents=True)
    row = {"update": 1, "mean_reward": -1, "entropy": 2}
    (model / "training.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    (model / "summary.json").write_text(json.dumps({"last_update": row}), encoding="utf8")
    # 不同种子的报告不能补作当前实验的数据点。
    for seed, delay in [(8, "0.9"), (7, "0.012")]:
        folder = pilot / "eval" / f"train_seed_{seed}"
        folder.mkdir(parents=True)
        (folder / "main_perf_summary.csv").write_text(
            f"method,mean_end_to_end_seconds_mean\nbtrdr_rand,0.08\nhetero_mappo,{delay}\n",
            encoding="utf-8-sig",
        )
        job, = external_runs.active(include_recent=True)
        assert job["history"] == [row]
        assert [p[1] for p in job["evaluations"]] == ([] if seed == 8 else [12])


def test_studio_job_merges_training_history_and_deduplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [])
    model = tmp_path / "outputs" / "phase3_test" / "train" / "hetero_mappo" / "seed_7"
    model.mkdir(parents=True)
    row = {"update": 1, "mean_reward": -3.5, "loss": 1.2, "explained_variance": 0.45}
    (model / "training.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    (model / "summary.json").write_text(
        json.dumps({"resolved_device": "cuda:0", "config": {"updates": 60}, "last_update": row}),
        encoding="utf8",
    )
    job_dir = tmp_path / "outputs" / "studio_jobs" / "job1"
    job_dir.mkdir(parents=True)
    (job_dir / "status.json").write_text(
        json.dumps(
            {
                "name": "Studio Managed Heavy Run",
                "kind": "command",
                "pid": 999999,
                "started": 100.0,
                "finished": 200.0,
                "workers": 48,
                "status": "COMPLETED",
                "completed": 0,
                "total": None,
                "training_output": str(model),
                "method": "hetero_mappo",
            }
        ),
        encoding="utf8",
    )
    items = external_runs.active(include_recent=True)
    assert len(items) == 1
    job = items[0]
    assert job["name"] == "Studio Managed Heavy Run"
    assert job["history"] == [row]
    assert job["metrics"] == row
    assert job["reward_history"] == [row["mean_reward"]]


def test_eval_studio_job_loads_eval_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [])
    eval_dir = tmp_path / "outputs" / "studio_jobs" / "eval_job1"
    eval_dir.mkdir(parents=True)
    (eval_dir / "status.json").write_text(
        json.dumps(
            {
                "name": "Heavy 600s Eval",
                "kind": "eval",
                "pid": 999998,
                "started": 300.0,
                "finished": 500.0,
                "workers": 30,
                "status": "COMPLETED",
                "completed": 30,
                "total": 30,
            }
        ),
        encoding="utf8",
    )
    (eval_dir / "main_perf_summary.csv").write_text(
        "method,n_seeds,hit_max_steps_runs,cost_per_physical_second_mean,waiting_flow_seconds_mean,interruption_flow_seconds_mean,switches_mean,compute_delay_total_s_mean,completion_rate_mean,mean_step_wall_ms_mean,elapsed_seconds_mean,invalid_mean\n"
        "btrdr_rand,5,0,75.082,17505.4,3000.2,165.9,0.0,0.9136,117.8,420.5,0.0\n"
        "hetero_mappo,5,0,74.310,15722.6,3726.3,5345.1,0.0,0.9139,227.3,759.3,0.0\n",
        encoding="utf-8-sig",
    )
    items = external_runs.active(include_recent=True)
    assert len(items) == 1
    job = items[0]
    assert job["kind"] == "eval"
    assert len(job["eval_summary"]) == 2
    assert job["eval_summary"][0]["method"] == "btrdr_rand"
    assert job["eval_summary"][0]["n_seeds"] == 5
    assert abs(job["eval_summary"][1]["cost_per_physical_second_mean"] - 74.310) < 1e-6


def test_active_matches_python_flags_before_module(tmp_path, monkeypatch):
    """带 -u/-O 等解释器参数启动的 phase3 train 进程应被正确识别。"""
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "toy.json").write_text(json.dumps({"training": {"updates": 12}}), encoding="utf8")
    out_dir = tmp_path / "outputs" / "phase3_u_flag" / "train" / "hetero_mappo" / "seed_7"
    out_dir.mkdir(parents=True)
    row = {"update": 1, "mean_reward": -2.0}
    (out_dir / "training.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")

    class _FakeProc:
        pid = 424242
        info = {"name": "python3"}

        def uids(self):
            class _U:
                real = external_runs.os.getuid() if hasattr(external_runs.os, "getuid") else 0

            return _U()

        def cmdline(self):
            return [
                "python",
                "-u",
                "-O",
                "-m",
                "leo_routing.experiment.phase3",
                "train",
                "--config",
                "configs/toy.json",
                "--method",
                "hetero_mappo",
                "--output",
                str(out_dir),
                "--workers",
                "8",
                "--device",
                "cuda:0",
            ]

        def cwd(self):
            return str(tmp_path)

        def create_time(self):
            return 1234.5

    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [_FakeProc()])
    items = external_runs.active(include_recent=False)
    assert len(items) == 1
    assert items[0]["pid"] == 424242
    assert items[0]["total_updates"] == 12
    assert items[0]["device"] == "cuda:0"


def test_monitored_simulations_sorting_telemetry_and_analysis_summary(tmp_path, monkeypatch):
    """验证活跃任务倒序排列、耗时/日志/进度读取，以及 counterfactual 分析摘要加载。"""
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [])

    class _FakeLiveProc:
        def __init__(self, ctime):
            self._ctime = ctime

        def create_time(self):
            return self._ctime

        def status(self):
            return external_runs.psutil.STATUS_RUNNING

        def children(self, recursive=False):
            raise AssertionError("任务卡不应逐个调用 children 扫描全机进程")

        def memory_info(self):
            class _Mem:
                rss = 64 * 1024 * 1024

            return _Mem()

        def cmdline(self):
            return ["python", "scripts/studio_simulation.py"]

    procs = {1001: _FakeLiveProc(100.0), 1002: _FakeLiveProc(200.0)}

    def _fake_process(pid):
        if pid in procs:
            return procs[pid]
        raise external_runs.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(external_runs.psutil, "Process", _fake_process)
    monkeypatch.setattr(external_runs.time, "time", lambda: 265.0)

    out_dir = tmp_path / "outputs" / "counterfactual_test"
    out_dir.mkdir(parents=True)
    (out_dir / "summary_table.json").write_text(
        json.dumps(
            {
                "total_decisions": 1000,
                "num_replayed_states": 14,
                "max_self_crn_err": 0.0,
                "rows": [{"category": "proactive_0_5", "n": 2, "mean_best_d60": 9.4}],
            }
        ),
        encoding="utf8",
    )
    (out_dir / "summary_table.md").write_text("# summary\n| cat |\n", encoding="utf8")

    older = tmp_path / "outputs" / "studio_jobs" / "job_old"
    older.mkdir(parents=True)
    (older / "status.json").write_text(
        json.dumps({"name": "Old Active", "kind": "command", "pid": 1001, "started": 100.0, "status": "RUNNING"}),
        encoding="utf8",
    )

    newer = tmp_path / "outputs" / "studio_jobs" / "job_new"
    newer.mkdir(parents=True)
    (newer / "status.json").write_text(
        json.dumps(
            {
                "name": "New Counterfactual",
                "kind": "command",
                "pid": 1002,
                "started": 200.0,
                "workers": 16,
                "status": "RUNNING",
                "training_output": str(out_dir),
            }
        ),
        encoding="utf8",
    )
    (newer / "output.log").write_text("line 1\nshard 3/16 done\n", encoding="utf8")
    (newer / "progress.json").write_text(
        json.dumps({"completed": 3, "total": 16, "stage": "running"}),
        encoding="utf8",
    )

    items = external_runs.active(include_recent=False)
    assert [it["name"] for it in items] == ["New Counterfactual", "Old Active"]
    top = items[0]
    assert abs(top["elapsed_seconds"] - 65.0) < 1e-6
    assert top["completed"] == 3
    assert top["total"] == 16
    assert top["last_message"] == "running"
    assert "shard 3/16 done" in top["log_tail"]
    assert top["analysis_summary"]["total_decisions"] == 1000
    assert top["analysis_summary"]["rows"][0]["category"] == "proactive_0_5"
    assert "# summary" in top["summary_markdown"]
    assert top["rss_mb"] == 64.0


def test_monitor_snapshot_and_recent_results(tmp_path, monkeypatch):
    """两层采样进程只计一次，排队连锁失败也不能把完成的结果全部挤掉。"""
    from types import SimpleNamespace

    task = SimpleNamespace(pid=2)
    worker = SimpleNamespace(pid=3)
    index = {1: [task], 2: [worker], 3: [task]}
    assert [p.pid for p in external_runs._descendants(1, index)] == [2, 3]
    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    for i in range(20):
        folder = tmp_path / "outputs" / "studio_jobs" / str(i)
        folder.mkdir(parents=True)
        state = dict(name=str(i), started=i, status="FAILED" if i else "COMPLETED")
        (folder / "status.json").write_text(json.dumps(state))
    rows = external_runs.monitored_simulations(True)
    assert rows[0]["status"] == "COMPLETED"
    assert len(rows) == 5


def test_studio_simulation_command_logs_progress_and_training_metadata(tmp_path, monkeypatch):
    """验证 studio_simulation.py command 模式写入 output.log、解析分片进度并提取训练元数据。"""
    import importlib.util
    import sys

    script_path = external_runs.Path(__file__).resolve().parents[2] / "scripts" / "studio_simulation.py"
    spec = importlib.util.spec_from_file_location("studio_simulation", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "demo.json").write_text(json.dumps({"training": {"updates": 42}}), encoding="utf8")

    # 1) 验证标准脚本命令的日志镜像与进度解析。
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "studio_simulation.py",
            "--project",
            str(tmp_path),
            "--job",
            "demo-sim",
            "--name",
            "Demo Sim",
            "--workers",
            "4",
            "command",
            "--",
            sys.executable,
            "-c",
            "print('[demo] shard 2/4 done', flush=True)",
        ],
    )
    mod.main()
    sim_dir = tmp_path / "outputs" / "studio_jobs" / "demo-sim"
    status = json.loads((sim_dir / "status.json").read_text(encoding="utf8"))
    assert status["status"] == "COMPLETED"
    assert status["completed"] == 2
    assert status["total"] == 4
    assert status["is_training"] is False
    assert "shard 2/4 done" in (sim_dir / "output.log").read_text(encoding="utf8")

    # 2) 验证训练命令元数据提取辅助函数。
    train_argv = [
        sys.executable,
        "-u",
        "-m",
        "leo_routing.experiment.phase3",
        "train",
        "--config",
        "configs/demo.json",
        "--device",
        "cuda:4",
    ]
    assert mod._detect_training_command(train_argv) is True
    assert mod._extract_script_label(train_argv) == "leo_routing.experiment.phase3"
    assert mod._extract_cli_option(train_argv, "--device") == "cuda:4"


def test_external_queued_jobs_are_visible_but_not_running(tmp_path, monkeypatch):
    """兼容新旧排队状态，执行耗时不把等待时间算进去。"""
    from types import SimpleNamespace

    monkeypatch.setattr(external_runs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(external_runs.time, "time", lambda: 150.0)
    monkeypatch.setattr(external_runs.psutil, "process_iter", lambda *_: [])
    proc = SimpleNamespace(
        create_time=lambda: 100.0,
        status=lambda: external_runs.psutil.STATUS_RUNNING,
        cmdline=lambda: [],
        memory_info=lambda: SimpleNamespace(rss=0),
    )
    monkeypatch.setattr(external_runs.psutil, "Process", lambda _: proc)
    for name, fields in {
        "legacy": dict(status="RUNNING", last_message="排队等待前置任务 train 完成"),
        "queued": dict(status="QUEUED", wait_job="train"),
        "running": dict(status="RUNNING", execution_started=140.0),
        "stopped": dict(status="STOPPED", finished=135.0, wait_job="train"),
    }.items():
        path = tmp_path / "outputs" / "studio_jobs" / name
        path.mkdir(parents=True)
        (path / "status.json").write_text(
            json.dumps(dict(name=name, kind="command", pid=123, started=100.0, **fields)),
            encoding="utf8",
        )
    active = external_runs.monitored_simulations(False)
    assert active[0]["name"] == "running"
    assert active[0]["elapsed_seconds"] == 10.0
    queued = [item for item in active if item["status"] == "QUEUED"]
    assert {item["name"] for item in queued} == {"legacy", "queued"}
    assert all(item["queued_seconds"] == 50.0 and "elapsed_seconds" not in item for item in queued)
    stopped = next(item for item in external_runs.monitored_simulations(True) if item["name"] == "stopped")
    assert stopped["status"] == "STOPPED" and "elapsed_seconds" not in stopped


def test_script_job_transitions_from_queued_to_running(tmp_path, monkeypatch):
    """任务包装器存在不代表在计算，前置任务返回后才记执行起点。"""
    import importlib.util
    import sys

    script = external_runs.Path(__file__).resolve().parents[2] / "scripts" / "studio_simulation.py"
    spec = importlib.util.spec_from_file_location("studio_queue_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    manifest = tmp_path / "outputs" / "studio_jobs" / "child" / "status.json"

    def read():
        return json.loads(manifest.read_text(encoding="utf8"))

    def wait(project, predecessor, folder, publish):
        assert predecessor == "parent"
        assert read()["status"] == "QUEUED"
        assert "execution_started" not in read()

    def run(command, log_path, publish):
        running = read()
        assert running["status"] == "RUNNING"
        assert running["execution_started"] >= running["started"]

    monkeypatch.setattr(module, "_wait_for_predecessor", wait)
    monkeypatch.setattr(module, "_run_command_with_log", run)
    monkeypatch.setattr(sys, "argv", [
        str(script), "--project", str(tmp_path), "--job", "child", "--name", "Child",
        "--wait-job", "parent", "command", "--", sys.executable, "-c", "pass",
    ])
    module.main()
    assert read()["status"] == "COMPLETED"
