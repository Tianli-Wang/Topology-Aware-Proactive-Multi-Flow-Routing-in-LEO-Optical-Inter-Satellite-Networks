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
