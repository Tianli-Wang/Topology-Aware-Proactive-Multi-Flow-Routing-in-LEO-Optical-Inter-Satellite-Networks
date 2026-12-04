"""为已有二维和三维回放页面提供受限的实验目录浏览与读取。"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .external_runs import SOURCE
from .store import DATA, ROOT

router = APIRouter(prefix="/api/topology")
ASSETS = {
    "leoRoutingWebUI.html",
    "leoRouting3DWebUI.html",
    "map.jpg",
    "leo_routing_adapter.js",
    "leo_routing_3d.js",
    "leo_routing_3d_math.js",
}
MAX_BYTES = 32 * 1024 * 1024


def roots():
    """只允许部署目录、原仿真仓库以及显式配置的 Studio 数据目录。"""
    choices = [
        ("仿真仓库 outputs", ROOT.parent / SOURCE / "outputs"),
        ("工作台部署 outputs", ROOT / "outputs"),
        ("Studio 实验", DATA),
    ]
    return {path.resolve(): name for name, path in choices if path.is_dir()}


def resolve_directory(raw, allowed):
    try:
        path = Path(raw).resolve()
        if not Path(raw).is_absolute() or not any(
            path.is_relative_to(p) for p in allowed
        ):
            raise HTTPException(403, "目录不在允许的实验输出范围内")
        if not path.is_dir():
            raise HTTPException(404, "实验目录不存在")
        return path
    except (OSError, ValueError) as exc:
        raise HTTPException(400, "无法读取实验目录") from exc


@router.get("/directories")
def directories(path: str = ""):
    allowed = roots()
    if not path or path == "实验输出":
        return dict(
            root="实验输出",
            current="实验输出",
            parent=None,
            directories=[dict(name=name, path=str(p)) for p, name in allowed.items()],
        )
    current = resolve_directory(path, allowed)
    try:
        children = [
            dict(name=p.name, path=str(p))
            for p in current.iterdir()
            if not p.name.startswith(".") and not p.is_symlink() and p.is_dir()
        ]
    except OSError as exc:
        raise HTTPException(403, "无法浏览此实验目录") from exc
    return dict(
        root="实验输出",
        current=str(current),
        parent="实验输出" if current in allowed else str(current.parent),
        directories=sorted(children, key=lambda p: p["name"].casefold()),
    )


class Selection(BaseModel):
    path: str


@router.post("/route-files")
def route_files(selection: Selection):
    """仅返回同目录成对存在的回放输入；限制体积，避免代理缓冲过大。"""
    selected = resolve_directory(selection.path, roots())
    files = []
    remaining = MAX_BYTES
    try:
        for log in sorted(selected.rglob("steps.jsonl")):
            config = log.with_name("config.json")
            if any(p.resolve() != p or not p.is_file() for p in (log, config)):
                continue
            for path in (config, log):
                with path.open("rb") as stream:
                    content = stream.read(remaining + 1)
                remaining -= len(content)
                if remaining < 0:
                    raise HTTPException(
                        413, "回放日志超过 32 MiB，请选择更具体的实验目录"
                    )
                # 仿真可能正写入末尾一行，只返回完整的 JSONL 记录。
                if path == log and not content.endswith(b"\n"):
                    content = content[: content.rfind(b"\n") + 1]
                files.append(
                    dict(
                        name=path.name,
                        relativePath=(
                            Path(selected.name) / path.relative_to(selected)
                        ).as_posix(),
                        text=content.decode("utf-8-sig"),
                    )
                )
    except (OSError, UnicodeError) as exc:
        raise HTTPException(400, "实验回放文件无法读取") from exc
    if not files:
        raise HTTPException(
            404, "目录内没有成对的 config.json 与 steps.jsonl 路由回放文件"
        )
    return dict(directory=str(selected), files=files)


@router.get("/{asset}")
def topology(asset: str):
    if asset not in ASSETS:
        raise HTTPException(404)
    path = ROOT / "external" / "Satellate-2D-visualization" / asset
    if not path.is_file():
        raise HTTPException(404, "可视化子模块尚未安装")
    if path.suffix == ".html":
        # 保留原页面和解析器，仅将旧独立服务的绝对 API 地址转为同目录地址。
        # 路径由浏览器解析，本机和 SSH 代理入口可以使用同一份页面。
        body = (
            path.read_text(encoding="utf8")
            .replace("/api/directories", "./directories")
            .replace("/api/route-files", "./route-files")
            .replace("payload.error ||", "payload.error || payload.detail ||")
        )
        body = body.replace(
            "服务器目录（需使用 python external/Satellate-2D-visualization/serve_leo_routing.py 启动）",
            "实验输出目录",
        )
        return HTMLResponse(body)
    return FileResponse(path)
