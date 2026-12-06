"""训练服务与独立子进程共享的 SQLite 状态和文件约定。"""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 部署副本运行代码，配置目录可指向原仿真项目，默认沿用当前仓库。
PROJECT_ROOT = Path(os.environ.get("RL_STUDIO_PROJECT_ROOT", ROOT)).resolve()
CONFIG_ROOT = (PROJECT_ROOT / "configs").resolve()
DATA = Path(os.environ.get("RL_STUDIO_DATA", ROOT / "outputs" / "studio")).resolve()
ACTIVE = ("STARTING", "RUNNING", "PAUSING", "PAUSED", "STOPPING", "FINALIZING")
TERMINAL = ("STOPPED", "FAILED", "COMPLETED")


@contextmanager
def db():
    """每个事务独占连接，WAL 允许监控读取与训练状态写入同时进行。"""
    DATA.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATA / "studio.sqlite", timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("pragma journal_mode=WAL")
        conn.execute(
            """create table if not exists runs (
            id text primary key, name text, config text, status text, created real,
            started real, ended real, pid integer, birth real, pgid integer,
            requested integer default 0, save integer default 0, error text,
            archived integer default 0, git_commit text, dirty integer)"""
        )
        with conn:
            yield conn
    finally:
        conn.close()


def state(run_id, status, error=None):
    """进程自行记录终态，即使 Web 服务重启也保留结束时间与异常原因。"""
    with db() as conn:
        conn.execute(
            "update runs set status=?,error=?,ended=? where id=?",
            (status, error, time.time() if status in TERMINAL else None, run_id),
        )


def write_json(path, data):
    """同目录原子替换，避免读取半写入的元数据。"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)
