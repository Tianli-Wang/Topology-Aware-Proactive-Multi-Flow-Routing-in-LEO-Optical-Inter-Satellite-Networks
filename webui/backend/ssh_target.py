"""本机控制台的 SSH 传输层。浏览器只选择预配置目标，不接收命令或密钥。"""

import asyncio
from contextlib import suppress
import os
import socket
import subprocess
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket
from websockets.asyncio.client import connect as ws_connect

router = APIRouter()
HOST = "asus-server"
REMOTE_PORT = 18765
lock = asyncio.Lock()
child = None
port = None


def close():
    """仅回收本服务创建的本机 ssh 进程。远端服务与训练生命周期独立。"""
    global child, port
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    child, port = None, None


def endpoint():
    if child is None or child.poll() is not None:
        raise HTTPException(503, "SSH 未连接，请重新连接服务器")
    return f"127.0.0.1:{port}"


async def probe():
    async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
        r = await client.get("http://" + endpoint() + "/api/health")
        r.raise_for_status()
        info = r.json()
        if info.get("status") != "ok" or not info.get("data_directory"):
            raise ValueError("远端端口未返回训练服务健康信息")
        return {
            "target": HOST,
            "connected": True,
            "data_directory": info["data_directory"],
        }


@router.post("/api/ssh/connect")
async def open_tunnel():
    """序列化多个页面的连接请求。退出即清理，新连接从系统分配本地端口。"""
    global child, port
    async with lock:
        if child and child.poll() is None:
            try:
                return await probe()
            except (ValueError, httpx.HTTPError):
                close()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = [
            "ssh",
            "-N",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=6",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            "-L",
            f"127.0.0.1:{port}:127.0.0.1:{REMOTE_PORT}",
            HOST,
        ]
        try:
            child = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            for _ in range(25):
                await asyncio.sleep(0.25)
                if child.poll() is not None:
                    break
                try:
                    return await probe()
                except (ValueError, httpx.HTTPError):
                    continue
        except OSError:
            pass
        close()
        raise HTTPException(
            503, "连接失败，请检查本机 SSH 密钥、已知主机及远端 rl-studio-control 服务"
        )


@router.get("/api/ssh/status")
async def status():
    try:
        return await probe()
    except (ValueError, httpx.HTTPError, HTTPException):
        return {"target": HOST, "connected": False}


@router.api_route("/api/ssh/remote/{path:path}", methods=["GET", "POST", "DELETE"])
async def relay(path: str, request: Request):
    """转发平台业务 API，不转发认证头、浏览器 Cookie 或客户端指定的地址。"""
    if (
        path.split("/")[0]
        not in {"runs", "health", "system", "evaluations", "config", "topology"}
        or any(part in (".", "..", "") for part in path.split("/"))
        or any(c in path for c in "\\%?#")
    ):
        raise HTTPException(404)
    # 查看器的静态资源由本机提供；同目录的浏览和回放 API 才经 SSH 到远端。
    if request.method == "GET" and path.startswith("topology/"):
        from .topology import ASSETS, topology

        asset = path.removeprefix("topology/")
        if asset in ASSETS:
            return await asyncio.to_thread(topology, asset)
    if path in {"topology/directories", "topology/route-files"}:
        # 用户可以从书签直接打开远程查看器，首次读取时建立同一条 SSH 隧道。
        if child is None or child.poll() is not None:
            await open_tunnel()
    url = "http://" + endpoint() + "/api/" + path
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            r = await client.request(
                request.method,
                url,
                params=request.query_params,
                content=await request.body(),
                headers={"Content-Type": "application/json"},
            )
    except httpx.HTTPError:
        raise HTTPException(503, "远端服务连接中断，请核对任务状态后再操作")
    headers = {
        k: v
        for k, v in r.headers.items()
        if k in ("content-type", "content-disposition")
    }
    return Response(r.content, status_code=r.status_code, headers=headers)


@router.websocket("/ws/ssh/remote/runs/{key}")
async def live(ws: WebSocket, key: UUID):
    # WebSocket 不经过 HTTP 中间件，因此复用工作台的 loopback 同源校验。
    from .main import local

    if not local(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        async with ws_connect(
            "ws://" + endpoint() + f"/ws/runs/{key}", proxy=None
        ) as upstream:

            async def forward():
                async for frame in upstream:
                    await ws.send_text(frame)

            async def disconnected():
                while (await ws.receive())["type"] != "websocket.disconnect":
                    pass

            tasks = [asyncio.create_task(f()) for f in (forward, disconnected)]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except (HTTPException, OSError, RuntimeError, TimeoutError):
        pass
    finally:
        with suppress(RuntimeError, OSError):
            await ws.close()
