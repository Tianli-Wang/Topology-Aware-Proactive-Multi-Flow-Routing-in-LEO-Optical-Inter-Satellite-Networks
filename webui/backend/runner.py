"""独立训练入口。Web 进程只提交意图，优化器边界由本进程确认。"""

import json
import os
import random
import shutil
import sys
import time
import traceback
from dataclasses import asdict

import psutil
import torch
from leo_routing.learning.parallel import train_parallel_mappo
from leo_routing.learning.trainer import TrainConfig
from .store import DATA, db, state, write_json


class Stopped(Exception):
    """结束当前任务，通过上下文管理器回收采样进程。"""


class Adapter:
    def __init__(self, key, spec):
        self.key, self.spec = key, spec
        self.folder = DATA / key
        self.steps = 0

    def initialize(self, model, actor, critic):
        """仅加载平台索引中父实验的受信本地模型，保持新任务独立计数。"""
        parent = self.spec.get("parent_run")
        if parent:
            path = DATA / parent / "checkpoints" / self.spec["parent_checkpoint"]
            saved = torch.load(
                path, map_location=next(model.parameters()).device, weights_only=True
            )
            model.load_state_dict(saved["model_state"])
            actor.load_state_dict(saved["optimizer_state"]["actor"])
            critic.load_state_dict(saved["optimizer_state"]["critic"])

    def phase(self, event, update, metrics=None, status="RUNNING"):
        """完整保留训练器输出。阶段事件沿用上一个已提交的环境步数。"""
        metrics = metrics or {}
        timing = {
            k: metrics[k] for k in ("ppo_update_s", "rollout_collect_s") if k in metrics
        }
        record = dict(
            schema_version=1,
            timestamp=time.time(),
            run_id=self.key,
            event=event,
            update=update,
            total_updates=self.spec["training"]["updates"],
            environment_steps=self.steps,
            environment_time=metrics.get("environment_time"),
            metrics=metrics,
            timing=timing,
            status=status,
        )
        with (self.folder / "metrics.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def boundary(self, metrics, model, actor, critic, environment, scenario):
        """每个检查点只写一次网络参数。Worker 环境未序列化，不能精确续训。"""
        update = metrics["update"]
        self.steps = metrics["steps"]
        self.phase("update_completed", update, metrics)
        if update % self.spec.get("log_interval", 1) == 0:
            print(
                f"Update {update} · steps={self.steps} · mean_reward={metrics['mean_reward']:.6g}",
                flush=True,
            )
        saved = False
        paused = False
        evaluate_now = bool(
            self.spec["eval_interval"] and update % self.spec["eval_interval"] == 0
        )
        while True:
            with db() as conn:
                conn.execute("begin immediate")
                row = conn.execute(
                    "select status,save from runs where id=?", (self.key,)
                ).fetchone()
                status = row["status"]
                conn.execute("update runs set save=0 where id=?", (self.key,))
                if status == "PAUSING":
                    conn.execute(
                        "update runs set status='PAUSED' where id=?", (self.key,)
                    )
                elif status == "RUNNING" and update == self.spec["training"]["updates"]:
                    # 最后一轮进入落盘阶段后拒绝新的暂停请求，避免控制端误报已暂停。
                    conn.execute(
                        "update runs set status='FINALIZING' where id=?", (self.key,)
                    )
            if row["save"] or (
                not saved
                and (
                    status in ("STOPPING", "PAUSING")
                    or evaluate_now
                    or update % self.spec["checkpoint_interval"] == 0
                    or update == self.spec["training"]["updates"]
                )
            ):
                folder = self.folder / "checkpoints"
                path = folder / f"update-{update:06}.pt"
                payload = dict(
                    model_state=model.state_dict(),
                    optimizer_state=dict(
                        actor=actor.state_dict(), critic=critic.state_dict()
                    ),
                    config=self.spec["training"],
                    update=update,
                    environment_steps=self.steps,
                    environment_config=environment,
                    scenario_config=scenario,
                    allow_rejection=environment["allow_rejection"],
                    python_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=(
                        torch.cuda.get_rng_state_all()
                        if model_device_cuda(model)
                        else []
                    ),
                    summary={
                        "algorithm": f"continuous_time_sequential_{self.spec['training']['arch']}_mappo"
                    },
                )
                tmp = folder / "writing.tmp"
                # NumPy 随机状态转换为安全的基础类型，兼容 weights_only 检查点读取。
                import numpy as np

                rng = np.random.get_state()
                payload["numpy_rng"] = [rng[0], rng[1].tolist(), *rng[2:]]
                torch.save(payload, tmp)
                tmp.replace(path)
                shutil.copyfile(path, tmp)
                tmp.replace(folder / "latest.pt")
                saved = True
                self.phase("checkpoint_saved", update)
                if evaluate_now:
                    # 自动评估固定种子、步数和场景，独立于训练采样序列。
                    from uuid import uuid4

                    dest = self.folder / "evaluation" / str(uuid4())
                    dest.mkdir()
                    write_json(
                        dest / "request.json",
                        dict(
                            run_id=self.key,
                            checkpoint=path.name,
                            seeds=[10007],
                            steps=20,
                            baseline=False,
                            traffic_scale=None,
                            automatic=True,
                        ),
                    )
                    write_json(dest / "status.json", {"status": "QUEUED"})
                    evaluate_now = False
            if status == "STOPPING":
                raise Stopped
            if status == "PAUSING":
                paused = True
                self.phase("run_paused", update, status="PAUSED")
            if status not in ("PAUSING", "PAUSED"):
                if paused:
                    self.phase("run_resumed", update)
                break
            time.sleep(0.3)


def model_device_cuda(model):
    """仅查询当前模型已实际使用的 CUDA 上下文。"""
    return next(model.parameters()).is_cuda


def run(key):
    folder = DATA / key
    spec = json.loads((folder / "config.json").read_text(encoding="utf8"))
    adapter = Adapter(key, spec)
    try:
        with db() as conn:
            conn.execute(
                """update runs set pid=?,birth=?,pgid=?,status=case when status='STARTING'
                         then 'RUNNING' else status end where id=?""",
                (os.getpid(), psutil.Process().create_time(), os.getpid(), key),
            )
        adapter.phase("run_started", 0)
        summary = train_parallel_mappo(
            spec,
            TrainConfig(**spec["training"]),
            folder / "training",
            num_workers=spec["num_workers"],
            phase_stride_s=spec["phase_stride_s"],
            observer=adapter,
            show_progress=True,
        )
        write_json(folder / "summary.json", summary)
        status, error = "COMPLETED", None
    except Stopped:
        status, error = "STOPPED", None
        write_json(
            folder / "summary.json",
            dict(status=status, environment_steps=adapter.steps),
        )
    except Exception as exc:
        traceback.print_exc()
        status, error = "FAILED", str(exc) or type(exc).__name__
        if "not JSON compliant" in error or "out of range float" in error.lower():
            error = "检测到 NaN/Inf，详情见训练日志。" + error
        write_json(
            folder / "summary.json",
            dict(status=status, error=error, environment_steps=adapter.steps),
        )
    adapter.phase(
        "run_" + status.lower(),
        adapter.steps // (spec["training"]["rollout_steps"] * spec["num_workers"]),
        status=status,
    )
    state(key, status, error)


if __name__ == "__main__":
    run(sys.argv[1])
