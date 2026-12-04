"""用真实双流训练验证 API、进程跨服务存活、指标一致性与安全边界。"""

import json
import os
import time

from fastapi.testclient import TestClient


def test_training_lifecycle(tmp_path, monkeypatch):
    from webui.backend import main, store

    monkeypatch.setenv("RL_STUDIO_DATA", str(tmp_path))
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(store, "DATA", tmp_path)

    def client():
        return TestClient(main.app, base_url="http://localhost")

    def wait(c, route, values):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            row = c.get(route).json()
            assert row["status"] != "FAILED", row
            if row["status"] in values:
                return row
            time.sleep(0.15)
        raise AssertionError(row)

    with client() as c:
        templates = c.get("/api/config/templates").json()
        med_spec = templates["medium"]
        med_spec["training"]["train_switch_weight"] = 0.6
        med_spec["training"]["train_pat_start_weight"] = 0.3
        med_spec["training"]["critic_steady_state_init"] = True
        # 校验 WebUI 严格类型检查可接受浮点型训练 shaping 权重配置
        assert "medium" in templates
        from webui.backend.main import Experiment
        validated_med = main.validated(Experiment(**med_spec))
        assert validated_med["training"]["train_switch_weight"] == 0.6
        assert validated_med["training"]["train_pat_start_weight"] == 0.3
        assert validated_med["training"]["critic_steady_state_init"] is True

        spec = templates["v12_gate2_two_flow"]
        assert (
            c.post(
                "/api/runs", json=spec, headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        spec["training"].update(updates=3, rollout_steps=4, epochs=1)
        spec["eval_interval"] = 3
        run = c.post("/api/runs", json=spec).json()
        key = run["id"]
        route = "/api/runs/" + key
        c.post(route + "/start")
        wait(c, route, ["RUNNING"])
        assert c.post(route + "/pause").status_code == 200
        wait(c, route, ["PAUSED"])
    # 新服务接管同一 WAL 数据库，子进程仍在优化器安全边界等待。
    with client() as c:
        assert c.get(route).json()["status"] == "PAUSED"
        assert c.post(route + "/resume").status_code == 200
        wait(c, route, ["COMPLETED"])
        rows = [
            r["metrics"]
            for r in c.get(route + "/metrics").json()
            if r["event"] == "update_completed"
        ]
        source = (
            (tmp_path / key / "training" / "training.jsonl").read_text().splitlines()
        )
        assert rows == [json.loads(s) for s in source]
        assert rows[-1]["steps"] == 12
        assert (tmp_path / key / "checkpoints" / "latest.pt").is_file()
        # 使用相同种子、相同训练器关闭观察器重跑，逐张量核对最终模型。
        import torch
        from leo_routing.learning.parallel import train_parallel_mappo
        from leo_routing.learning.trainer import TrainConfig

        train_parallel_mappo(
            spec,
            TrainConfig(**spec["training"]),
            tmp_path / "control",
            show_progress=True,
        )

        def weights(path):
            return torch.load(path, map_location="cpu", weights_only=True)[
                "model_state"
            ]

        reference = weights(tmp_path / "control" / "checkpoint.pt")
        actual = weights(tmp_path / key / "checkpoints" / "latest.pt")
        assert all(torch.equal(reference[k], actual[k]) for k in reference)
        # 校验增强后的实验摘要、检查点元信息、按 run_id 过滤的评估列表以及归档/删除接口。
        refreshed = c.get(route).json()
        assert refreshed["last_update"] == 3
        assert refreshed["environment_steps"] == 12
        assert refreshed["has_numbered_checkpoint"] is True
        ckpts = c.get(route + "/checkpoints").json()
        assert any(item["name"] == "latest.pt" and item["is_latest"] for item in ckpts)
        assert any(item["name"].startswith("update-") and item["update"] == 3 for item in ckpts)
        assert c.get(route + "/logs/download").status_code == 200
        assert c.post(route + "/archive").json()["archived"] == 1
        assert c.post(route + "/unarchive").json()["archived"] == 0
        resumed = c.post(route + "/continue").json()["id"]
        c.post("/api/runs/" + resumed + "/start")
        wait(c, "/api/runs/" + resumed, ["COMPLETED"])
        deadline = time.monotonic() + 90
        while not (tmp_path / key / "checkpoints" / "best.pt").exists():
            assert time.monotonic() < deadline, c.get("/api/evaluations").json()
            time.sleep(0.3)
        evals = c.get(f"/api/evaluations?run_id={key}").json()
        assert evals and evals[0]["checkpoint"] == "update-000003.pt"
        assert evals[0]["automatic"] is True
        assert evals[0]["has_log"] is True
        assert c.get(f"/api/evaluations/{key}/{evals[0]['id']}/log").status_code == 200
        clone = c.post(route + "/clone").json()["id"]
        route = "/api/runs/" + clone
        c.post(route + "/start")
        wait(c, route, ["RUNNING"])
        assert c.delete(route).status_code == 409
        c.post(route + "/stop")
        wait(c, route, ["STOPPED"])
        assert c.delete(route).status_code == 200
        assert c.get(route).status_code == 404
