"""RL Training Studio 单实例服务。队列持久化，训练子进程独立于浏览器和服务。"""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import psutil
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from leo_routing.learning.trainer import TrainConfig
from leo_routing.core.config import EnvConfig
from .sensors import cpu_temperature
from .store import ACTIVE, CONFIG_ROOT, DATA, PROJECT_ROOT, ROOT, db, state, write_json


class Experiment(BaseModel):
    """通过核心数据类校验数学参数；管理字段单独校验并限制文件范围。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    experiment_name: str = Field(default="Two-flow MAPPO", min_length=1, max_length=160)
    description: str = ""
    parent_run: UUID | None = None
    parent_checkpoint: str | None = Field(default=None, pattern=r"^update-[0-9]+\.pt$")
    tags: list[str] = []
    training: dict = {}
    environment: dict = {}
    scenario: dict = {"kind": "two_flow"}
    num_workers: int = Field(default=1, ge=1, le=128, strict=True)
    phase_stride_s: float = Field(default=0, ge=0)
    checkpoint_interval: int = Field(default=10, ge=1, strict=True)
    eval_interval: int = Field(default=0, ge=0, strict=True)
    log_interval: int = Field(default=1, ge=1, strict=True)
    gpu_devices: str = Field(default="", pattern=r"^(\d+(,\d+)*)?$")


def validated(spec):
    data = spec.model_dump(mode="json")
    if spec.parent_run or spec.parent_checkpoint:
        if not (
            spec.parent_run
            and spec.parent_checkpoint
            and (
                DATA / str(spec.parent_run) / "checkpoints" / spec.parent_checkpoint
            ).is_file()
        ):
            raise HTTPException(422, "续训需要已有实验的编号检查点")
    try:
        for cls, section in [(TrainConfig, "training"), (EnvConfig, "environment")]:
            values = data[section]
            if values.keys() - cls.__dataclass_fields__.keys():
                raise ValueError(f"{section} 含未知参数")
            # 严格检查每个已提供字段，保留场景工厂负责补齐的环境默认值。
            from typing import get_type_hints

            for k, v in values.items():
                if k != "weights":
                    TypeAdapter(get_type_hints(cls)[k]).validate_python(v, strict=True)
        data["training"] = asdict(TrainConfig(**data["training"]))
        TypeAdapter(EnvConfig).validate_python(data["environment"])
        scenario = data["scenario"]
        if scenario.get("kind") not in (
            "two_flow",
            "small_constellation",
            "mega_constellation",
        ):
            raise ValueError("未知场景")
        if PROJECT_ROOT != ROOT and scenario["kind"] != "two_flow":
            # 默认 CSV 也随模板来源移动；直接给定 stations/pairs 时仍由场景工厂优先使用。
            mega = scenario["kind"] == "mega_constellation"
            for key, inline, name in (
                ("ground_stations_file", "stations", "ground_stations_global.csv" if mega else "ground_stations.csv"),
                ("traffic_pairs_file", "pairs", "traffic_pairs_hot36.csv" if mega else "traffic_pairs.csv"),
            ):
                if inline not in scenario:
                    scenario.setdefault(key, f"configs/{name}")
        for k in ("traffic_pairs_file", "ground_stations_file"):
            if k in scenario:
                p = (PROJECT_ROOT / scenario[k]).resolve()
                if (
                    not p.is_relative_to(CONFIG_ROOT)
                    or p.suffix != ".csv"
                    or not p.is_file()
                ):
                    raise ValueError("场景 CSV 必须位于 configs 下")
                if PROJECT_ROOT != ROOT:
                    # 后续训练工作进程与评估独立启动，统一使用校验后的绝对路径。
                    scenario[k] = str(p)
        json.dumps(data, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc))
    return data


def getrun(key):
    with db() as conn:
        row = conn.execute("select * from runs where id=?", (str(key),)).fetchone()
    if not row:
        raise HTTPException(404, "实验不存在")
    return describe(row)


def latest_run_progress(folder, total_updates: int) -> dict:
    """从实验目录尾部O(1)读取训练最新进度与检查点概要，避免扫描全量历史。"""
    progress = {
        "last_update": 0,
        "total_updates": total_updates,
        "environment_steps": 0,
        "mean_reward": None,
        "explained_variance": None,
        "last_event": None,
        "last_event_time": None,
        "has_numbered_checkpoint": False,
        "checkpoint_count": 0,
        "best_info": None,
    }
    metrics_path = folder / "metrics.jsonl"
    if metrics_path.is_file():
        try:
            with metrics_path.open("rb") as stream:
                size = stream.seek(0, 2)
                stream.seek(max(0, size - 65536))
                if stream.tell():
                    stream.readline()
                tail_lines = [line for line in stream if line.endswith(b"\n")]
            # 倒序扫描尾部行，分别捕获最新任意阶段事件和最新一轮 update_completed 指标。
            found_update = False
            for raw_line in reversed(tail_lines):
                try:
                    rec = json.loads(raw_line)
                except ValueError:
                    continue
                if progress["last_event"] is None:
                    progress["last_event"] = rec.get("event")
                    progress["last_event_time"] = rec.get("timestamp")
                if not found_update and rec.get("event") == "update_completed":
                    m = rec.get("metrics") or {}
                    progress["last_update"] = rec.get("update", 0)
                    progress["environment_steps"] = rec.get("environment_steps", 0)
                    progress["mean_reward"] = m.get("mean_reward")
                    progress["explained_variance"] = m.get("explained_variance")
                    found_update = True
                if found_update and progress["last_event"] is not None:
                    break
        except OSError:
            pass

    checkpoint_dir = folder / "checkpoints"
    if checkpoint_dir.is_dir():
        numbered = list(checkpoint_dir.glob("update-*.pt"))
        progress["checkpoint_count"] = len(numbered)
        progress["has_numbered_checkpoint"] = len(numbered) > 0
        best_record = checkpoint_dir / "best.json"
        if best_record.is_file():
            try:
                best_data = json.loads(best_record.read_text(encoding="utf8"))
                progress["best_info"] = {
                    "checkpoint": best_data.get("checkpoint"),
                    "score": best_data.get("score"),
                    "evaluation": best_data.get("evaluation"),
                }
            except (OSError, ValueError):
                pass
    return progress


def describe(row):
    """由规范化配置和实际文件补全实验摘要，避免复制可能失效的模型文件指针。"""
    spec = json.loads(row["config"])
    folder = DATA / row["id"]
    checkpoint_dir = folder / "checkpoints"
    summary = latest_run_progress(folder, spec["training"]["updates"])
    return {
        **dict(row),
        **summary,
        "config": spec,
        "algorithm": f"continuous_time_sequential_{spec['training']['arch']}_mappo",
        "output_directory": str(folder),
        "latest_checkpoint": (
            "latest.pt" if (checkpoint_dir / "latest.pt").exists() else None
        ),
        "best_checkpoint": "best.pt" if (checkpoint_dir / "best.pt").exists() else None,
    }


def process(row):
    """联合核对 PID、系统创建时间与专属启动参数，防止 PID 回收后误操作。"""
    try:
        p = psutil.Process(row["pid"]) if row["pid"] else None
        if (
            p
            and p.create_time() == row["birth"]
            and p.cmdline()[-2:] == ["webui.backend.runner", row["id"]]
            and p.status() != psutil.STATUS_ZOMBIE
        ):
            return p
    except psutil.Error:
        pass


children = {}


def schedule():
    """事务内领取一个任务，每次最多占用一个训练槽位。重启后重新核实进程。"""
    for key, child in list(children.items()):
        if child.poll() is not None:
            del children[key]
    with db() as conn:
        conn.execute("begin immediate")
        for row in conn.execute("select * from runs"):
            if row["status"] in ACTIVE:
                if process(row) or (
                    not row["pid"] and time.time() - row["started"] < 30
                ):
                    return
                conn.execute(
                    "update runs set status='FAILED',ended=?,error=? where id=?",
                    (time.time(), "训练进程异常退出，请查看日志", row["id"]),
                )
        row = conn.execute(
            "select * from runs where requested=1 and status='QUEUED' order by created limit 1"
        ).fetchone()
        if not row:
            return
        key = row["id"]
        spec = json.loads(row["config"])
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
            "PYTHONUNBUFFERED": "1",
        }
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        try:
            if spec["training"]["device"] != "cpu":
                devices = gpu_stats()
                allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
                selected = spec["gpu_devices"] or (
                    (allowed or "").split(",")[0] if allowed is not None else "0"
                )
                indices = [int(x) for x in selected.split(",")]
                if allowed is not None and not set(selected.split(",")).issubset(
                    allowed.split(",")
                ):
                    raise ValueError("设备选择超出服务的 CUDA_VISIBLE_DEVICES 范围")
                if not devices or any(
                    i >= len(devices)
                    or devices[i]["used_mb"] > 256
                    or devices[i]["compute_processes"]
                    for i in indices
                ):
                    raise ValueError("GPU 未确认空闲或 NVML 不可用")
                env["CUDA_VISIBLE_DEVICES"] = ",".join(
                    devices[i]["uuid"] for i in indices
                )
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
            with (DATA / key / "logs" / "train.log").open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, "-m", "webui.backend.runner", key],
                    env=env,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                    creationflags=(
                        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                    ),
                )
            children[key] = child
            conn.execute(
                "update runs set status='STARTING',started=?,pid=?,birth=?,pgid=? where id=?",
                (
                    time.time(),
                    child.pid,
                    psutil.Process(child.pid).create_time(),
                    child.pid,
                    key,
                ),
            )
        except (ValueError, OSError, psutil.Error) as exc:
            conn.execute(
                "update runs set status='FAILED',ended=?,error=? where id=?",
                (time.time(), str(exc), key),
            )


async def dispatcher():
    while True:
        # 单个采样周期遇到瞬时文件占用时保留后台调度；异常写入服务日志供排查。
        for callback in (schedule, dispatch_evaluation):
            try:
                await asyncio.to_thread(callback)
            except Exception:
                import logging

                logging.getLogger("uvicorn.error").exception("工作台调度失败")
        await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(dispatcher())
    yield
    ssh_target.close()
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="RL Training Studio", lifespan=lifespan)
from .external_runs import router as external_router

app.include_router(external_router)
from . import ssh_target

app.include_router(ssh_target.router)
hosts = {"localhost", "127.0.0.1", "::1"}


def local(headers):
    """生产环境经 SSH/Tailscale 隧道转发到 loopback，拒绝外站浏览器请求。"""
    return urlsplit("//" + headers.get("host", "")).hostname in hosts and (
        not headers.get("origin") or urlsplit(headers["origin"]).hostname in hosts
    )


@app.middleware("http")
async def protect(request, call_next):
    if not local(request.headers):
        return JSONResponse({"detail": "仅接受本机或本地隧道访问"}, status_code=403)
    return await call_next(request)


@app.get("/api/health")
def health():
    return {"status": "ok", "max_active": 1, "data_directory": str(DATA)}


@app.get("/api/config/templates")
def templates():
    results = {}
    config_dir = CONFIG_ROOT
    # 仓库中的命令行场景也用于工作台评估，沿用原来的模板名与三个场景配置段。
    for p in sorted(config_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf8"))
        if "training" in d:
            results[p.stem] = validated(
                Experiment(**{k: d[k] for k in ("training", "environment", "scenario")})
            )
    # 工作台专用模板可设置实验名、说明和资源参数，使用与创建实验相同的校验。
    for p in sorted((config_dir / "webui").glob("*.json")):
        results[p.stem] = validated(
            Experiment.model_validate_json(p.read_text(encoding="utf8"))
        )
    return results


@app.get("/api/config/schema")
def schema():
    return {
        "experiment": Experiment.model_json_schema(),
        "training": TypeAdapter(TrainConfig).json_schema(),
        "environment": TypeAdapter(EnvConfig).json_schema(),
    }


@app.get("/api/runs")
def runs():
    with db() as conn:
        return [
            describe(r)
            for r in conn.execute("select * from runs order by created desc")
        ]


@app.post("/api/runs")
def create(spec: Experiment):
    data = validated(spec)
    key = str(uuid4())
    folder = DATA / key
    for name in ("logs", "checkpoints", "evaluation"):
        (folder / name).mkdir(parents=True)

    def git(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    dirty = git("status", "--porcelain", "--ignore-submodules=all")
    commit = git("rev-parse", "HEAD")
    write_json(folder / "config.json", data)
    write_json(
        folder / "metadata.json",
        dict(
            run_id=key,
            git_commit=commit,
            git_dirty=None if dirty is None else bool(dirty),
        ),
    )
    with db() as conn:
        conn.execute(
            "insert into runs(id,name,config,status,created,git_commit,dirty) values(?,?,?,'QUEUED',?,?,?)",
            (
                key,
                spec.experiment_name,
                json.dumps(data),
                time.time(),
                commit,
                None if dirty is None else bool(dirty),
            ),
        )
    return getrun(key)


@app.get("/api/runs/{key}")
def detail(key: UUID):
    return getrun(key)


@app.get("/api/runs/{key}/metrics")
def metrics(key: UUID):
    getrun(key)
    path = DATA / str(key) / "metrics.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


@app.get("/api/runs/{key}/logs")
def logs(key: UUID, tail_bytes: int = 65536):
    """读取训练进程标准输出尾部文本，默认 64 KiB，可通过 tail_bytes 调整窗口大小。"""
    getrun(key)
    p = DATA / str(key) / "logs" / "train.log"
    if not p.exists():
        return ""
    window = max(4096, min(tail_bytes, 1048576))
    with p.open("rb") as f:
        f.seek(max(0, p.stat().st_size - window))
        return f.read().decode("utf8", errors="replace")


@app.get("/api/runs/{key}/logs/download")
def download_logs(key: UUID):
    """下载完整训练日志文件。"""
    getrun(key)
    p = DATA / str(key) / "logs" / "train.log"
    if not p.is_file():
        raise HTTPException(404, "训练日志文件不存在")
    return FileResponse(p, filename=f"train-{key}.log")


@app.get("/api/runs/{key}/checkpoints")
def checkpoints(key: UUID):
    """列出检查点文件，补充更新时间、轮次号及 latest/best 标记。"""
    getrun(key)
    checkpoint_dir = DATA / str(key) / "checkpoints"
    if not checkpoint_dir.is_dir():
        return []
    best_target = None
    best_score = None
    best_record = checkpoint_dir / "best.json"
    if best_record.is_file():
        try:
            best_data = json.loads(best_record.read_text(encoding="utf8"))
            best_target = best_data.get("checkpoint")
            best_score = best_data.get("score")
        except (OSError, ValueError):
            pass

    items = []
    for p in sorted(checkpoint_dir.glob("*.pt")):
        st = p.stat()
        match = re.fullmatch(r"update-(\d+)\.pt", p.name)
        update_num = int(match[1]) if match else None
        is_best = p.name == "best.pt" or (best_target is not None and p.name == best_target)
        items.append(
            {
                "name": p.name,
                "bytes": st.st_size,
                "modified": st.st_mtime,
                "update": update_num,
                "is_latest": p.name == "latest.pt",
                "is_best": is_best,
                "best_score": best_score if is_best else None,
            }
        )
    return items


@app.post("/api/runs/{key}/{action}")
def control(key: UUID, action: str):
    row = getrun(key)
    if action == "continue":
        points = sorted(
            (DATA / str(key) / "checkpoints").glob("update-*.pt"),
            key=lambda p: int(p.stem[7:]),
        )
        if not points:
            raise HTTPException(409, "没有可用检查点")
        return create(
            Experiment(
                **{
                    **row["config"],
                    "parent_run": key,
                    "parent_checkpoint": points[-1].name,
                    "experiment_name": row["name"] + " · 近似续训",
                }
            )
        )
    if action == "clone":
        return create(
            Experiment(**{**row["config"], "experiment_name": row["name"] + " · 副本"})
        )
    with db() as conn:
        conn.execute("begin immediate")
        row = conn.execute("select * from runs where id=?", (str(key),)).fetchone()
        status = row["status"]
        changes = {
            "start": (["QUEUED"], "requested=1"),
            "pause": (["RUNNING"], "status='PAUSING'"),
            "resume": (["PAUSED"], "status='RUNNING'"),
            "checkpoint": (["RUNNING", "PAUSED"], "save=1"),
            "archive": (["QUEUED", "STOPPED", "COMPLETED", "FAILED"], "archived=1"),
            "unarchive": (["QUEUED", "STOPPED", "COMPLETED", "FAILED"], "archived=0"),
            "stop": (
                ["QUEUED", "STARTING", "RUNNING", "PAUSING", "PAUSED", "STOPPING"],
                (
                    "status='STOPPING'"
                    if status != "QUEUED"
                    else "status='STOPPED',ended=unixepoch()"
                ),
            ),
        }
        if action == "force-stop" and status in ACTIVE:
            p = process(row)
            if not p:
                raise HTTPException(409, "进程身份无法核实")
            if os.name == "nt":
                for worker in p.children(recursive=True):
                    worker.kill()
                p.kill()
            else:
                os.killpg(p.pid, signal.SIGKILL)
            changes[action] = (ACTIVE, "status='STOPPED',ended=unixepoch()")
        if action not in changes or status not in changes[action][0]:
            raise HTTPException(409, "当前状态不支持此操作")
        conn.execute(
            "update runs set " + changes[action][1] + " where id=?", (str(key),)
        )
    return getrun(key)


@app.delete("/api/runs/{key}")
def delete_run(key: UUID):
    """删除非活跃实验的数据库记录及其本地工作目录。"""
    key_str = str(key)
    with db() as conn:
        conn.execute("begin immediate")
        row = conn.execute("select * from runs where id=?", (key_str,)).fetchone()
        if not row:
            raise HTTPException(404, "实验不存在")
        if row["status"] in ACTIVE:
            raise HTTPException(409, "运行中的实验不可删除，请先停止")
        # 进程写入终态后可能正在退出清理，短暂等待后再校验是否仍存活，避免瞬时误报 409。
        proc = process(row)
        if proc is not None:
            with suppress(psutil.Error):
                proc.wait(timeout=2)
            if process(row) is not None:
                raise HTTPException(409, "训练进程仍在收尾退出，请稍后再试")
        conn.execute("delete from runs where id=?", (key_str,))
    folder = (DATA / key_str).resolve()
    # 确保目标目录严格位于数据根目录之下后再清理磁盘文件。
    if folder.is_relative_to(DATA.resolve()) and folder != DATA.resolve() and folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": key_str}


def gpu_stats():
    """NVML 缺失时返回空设备列表；卡级占用不计作训练进程占用。"""
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            result = []
            for i in range(nv.nvmlDeviceGetCount()):
                h = nv.nvmlDeviceGetHandleByIndex(i)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                result.append(
                    dict(
                        index=i,
                        name=nv.nvmlDeviceGetName(h),
                        uuid=nv.nvmlDeviceGetUUID(h),
                        compute_processes=[
                            dict(
                                pid=p.pid,
                                used_mb=(
                                    p.usedGpuMemory / 2**20
                                    if isinstance(p.usedGpuMemory, int)
                                    and 0 <= p.usedGpuMemory <= mem.total
                                    else None
                                ),
                            )
                            for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                        ],
                        used_mb=mem.used / 2**20,
                        total_mb=mem.total / 2**20,
                        util=nv.nvmlDeviceGetUtilizationRates(h).gpu,
                        temperature=nv.nvmlDeviceGetTemperature(h, 0),
                        watts=nv.nvmlDeviceGetPowerUsage(h) / 1000,
                    )
                )
            return result
        finally:
            nv.nvmlShutdown()
    except (ImportError, RuntimeError):
        return []
    except Exception:
        return []


@app.get("/api/system/resources")
def resources():
    DATA.mkdir(parents=True, exist_ok=True)
    processes = []
    cards = gpu_stats()
    gpu_memory = {
        p["pid"]: p["used_mb"] for card in cards for p in card["compute_processes"]
    }
    for row in runs():
        if row["status"] in ACTIVE and (p := process(row)):
            with suppress(psutil.Error):
                for proc in [p, *p.children(recursive=True)]:
                    processes.append(
                        dict(
                            pid=proc.pid,
                            role="训练主进程" if proc.pid == p.pid else "子进程",
                            gpu_memory_mb=gpu_memory.get(proc.pid),
                            rss_mb=proc.memory_info().rss / 2**20,
                            cpu_seconds=sum(proc.cpu_times()[:2]),
                        )
                    )
    return dict(
        cpu=psutil.cpu_percent(),
        cores=psutil.cpu_percent(percpu=True),
        cpu_temp=cpu_temperature(),
        memory=psutil.virtual_memory()._asdict(),
        swap=psutil.swap_memory()._asdict(),
        disk=shutil.disk_usage(DATA)._asdict(),
        gpus=cards,
        processes=processes,
    )


@app.websocket("/ws/runs/{key}")
async def updates(ws: WebSocket, key: UUID):
    if not local(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    offset = 0
    path = DATA / str(key) / "metrics.jsonl"
    try:
        while True:
            if path.exists():
                with path.open("rb") as stream:
                    stream.seek(offset)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        await ws.send_json(json.loads(line))
                        offset = stream.tell()
            # 空闲或已完成任务也要回收断开的连接，避免轮询协程长期残留。
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=0.5)
                if msg["type"] == "websocket.disconnect":
                    break
            except asyncio.TimeoutError:
                pass
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass


@app.websocket("/ws/system/resources")
async def live_resources(ws: WebSocket):
    if not local(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            await ws.send_json(await asyncio.to_thread(resources))
            await asyncio.sleep(2)
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass


class Evaluation(BaseModel):
    """评估仅接受平台自产的编号模型；固定文件名避免 latest 在运行时变化。"""

    run_id: UUID
    checkpoint: str = Field(pattern=r"^update-[0-9]+\.pt$")
    seeds: list[int] = Field(default=[7], min_length=1, max_length=32)
    steps: int = Field(default=20, ge=1, le=100000)
    traffic_scale: float | None = Field(default=None, gt=0)
    baseline: bool = True
    template: str | None = None


@app.post("/api/evaluations")
def launch_eval(job: Evaluation):
    key = str(job.run_id)
    row = getrun(key)
    if not (DATA / key / "checkpoints" / job.checkpoint).is_file():
        raise HTTPException(404, "模型不存在")
    config = row["config"]
    if job.template:
        config = templates().get(job.template)
        if config is None:
            raise HTTPException(422, "未知评估场景模板")
    if len(set(job.seeds)) != len(job.seeds):
        raise HTTPException(422, "评估种子必须互异")
    if job.traffic_scale is not None and config["scenario"]["kind"] == "two_flow":
        raise HTTPException(422, "双流验收场景不支持 traffic_scale")
    job_id = str(uuid4())
    folder = DATA / key / "evaluation" / job_id
    folder.mkdir()
    write_json(
        folder / "request.json",
        {
            **job.model_dump(mode="json"),
            "scenario": config["scenario"],
            "environment": config["environment"],
        },
    )
    write_json(folder / "status.json", {"status": "QUEUED"})
    return {"id": job_id}


def dispatch_evaluation():
    """单独调度 CPU 评估，每次领取一个。重启后校验旧任务 PID 再继续领取。"""
    pending = []
    for item in DATA.glob("*/evaluation/*/status.json"):
        status = json.loads(item.read_text(encoding="utf8"))
        if status["status"] in ("STARTING", "RUNNING"):
            identity = item.parent / "process.json"
            if identity.exists():
                proc_data = json.loads(identity.read_text(encoding="utf8"))
                with suppress(psutil.Error):
                    proc = psutil.Process(proc_data["pid"])
                    if (
                        proc.create_time() == proc_data["birth"]
                        and proc.status() != psutil.STATUS_ZOMBIE
                    ):
                        return
            write_json(item, {"status": "FAILED", "error": "评估进程异常退出"})
        if status["status"] == "QUEUED":
            pending.append(item)
    if not pending:
        return
    folder = min(pending, key=lambda p: p.stat().st_mtime).parent
    key, job_id = folder.parents[1].name, folder.name
    write_json(folder / "status.json", {"status": "STARTING"})
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
    }
    with (folder / "eval.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "webui.backend.evaluation", key, job_id],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
    children[job_id] = proc
    write_json(
        folder / "process.json",
        dict(pid=proc.pid, birth=psutil.Process(proc.pid).create_time()),
    )


@app.get("/api/evaluations")
def eval_list(run_id: UUID | None = None):
    """查询评估任务列表；提供 run_id 时仅扫描对应实验目录以降低磁盘 IO。"""
    from hashlib import sha256

    pattern = f"{run_id}/evaluation/*/status.json" if run_id else "*/evaluation/*/status.json"
    results = []
    for p in sorted(
        DATA.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        report = p.parent / "main_perf_report.json"
        status_data = json.loads(p.read_text(encoding="utf8"))
        # 用实际评估协议分组，避免跨场景、种子和评估窗口比较时延。
        comparison = {}
        meta = {}
        try:
            request = json.loads((p.parent / "request.json").read_text(encoding="utf8"))
            checkpoint = re.fullmatch(r"update-(\d+)\.pt", request["checkpoint"])
            if checkpoint:
                protocol = {
                    k: request.get(k)
                    for k in (
                        "scenario",
                        "environment",
                        "seeds",
                        "steps",
                        "traffic_scale",
                        "baseline",
                    )
                }
                comparison = dict(
                    checkpoint_update=int(checkpoint[1]),
                    evaluation_protocol=sha256(
                        json.dumps(protocol, sort_keys=True).encode()
                    ).hexdigest(),
                )
            meta = dict(
                checkpoint=request.get("checkpoint"),
                seeds=request.get("seeds"),
                steps=request.get("steps"),
                traffic_scale=request.get("traffic_scale"),
                baseline=request.get("baseline", True),
                template=request.get("template"),
                automatic=bool(request.get("automatic", False)),
                scenario_kind=(request.get("scenario") or {}).get("kind"),
                has_log=(p.parent / "eval.log").is_file(),
            )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        results.append(
            dict(
                id=p.parent.name,
                run_id=p.parents[2].name,
                **comparison,
                **meta,
                **status_data,
                summary=(
                    json.loads(report.read_text(encoding="utf8"))["summary"]
                    if report.exists() and status_data.get("status") == "COMPLETED"
                    else None
                ),
            )
        )
    return results


@app.get("/api/evaluations/{key}/{job}/log")
def evaluation_log(key: UUID, job: UUID):
    """读取指定评估任务的 eval.log 尾部 64 KiB 输出，便于排查异常。"""
    p = DATA / str(key) / "evaluation" / str(job) / "eval.log"
    if not p.is_file():
        return ""
    with p.open("rb") as f:
        f.seek(max(0, p.stat().st_size - 65536))
        return f.read().decode("utf8", errors="replace")


@app.get("/api/evaluations/{key}/{job}/{filename}")
def report_file(key: UUID, job: UUID, filename: str):
    """导出仅允许评估器实际写出的三个科研结果文件。"""
    if filename not in (
        "main_perf_report.json",
        "main_perf_runs.csv",
        "main_perf_summary.csv",
    ):
        raise HTTPException(404)
    path = DATA / str(key) / "evaluation" / str(job) / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=filename)


from .topology import router as topology_router

app.include_router(topology_router)


dist = ROOT / "webui" / "frontend" / "dist"
if dist.is_dir():
    @app.get("/", include_in_schema=False)
    def studio_index():
        """每次进入工作台重新验证入口，避免沿用指向旧构建资源的 HTML。"""
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
