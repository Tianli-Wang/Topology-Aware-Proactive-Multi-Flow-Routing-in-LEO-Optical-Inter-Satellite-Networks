"""验证脚本训练退出后，六图仍能读取同一模型和训练种子的独立评估。"""
import json

from webui.backend import external_runs


def test_completed_run_delay_uses_paired_method_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(external_runs, "ROOT", tmp_path)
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
