"""统一实验进度条封装：优先使用 tqdm 显示完成比例、吞吐速度与预计剩余时间（ETA）。

行为约定：
1. 输出默认指向 sys.stderr，并使用 disable=None 交给 tqdm 自动检测 TTY：
   - 在交互式终端（isatty() 为 True）中以单行 \\r 原地刷新显示进度；
   - 在重定向日志文件、管道或测试捕获（非 TTY）中自动静默，不向日志打印刷屏内容。
2. Windows 终端下预留两列安全边距，防止写满行尾触发 ConPTY 自动换行破坏原地刷新。
3. 当未安装 tqdm 或调用方显式禁用（enabled=False）时，自动降级为轻量化 No-op 包装器。
"""

from __future__ import annotations

import shutil
import sys
from typing import Any, Iterable, Iterator

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - 可选降级兜底路径
    _tqdm = None


class _NoOpProgress:
    """当禁用进度条或缺少 tqdm 依赖时的轻量空操作包装器。"""

    def __init__(self, iterable: Iterable[Any] | None = None) -> None:
        self._iterable = iterable

    def __enter__(self) -> _NoOpProgress:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def __iter__(self) -> Iterator[Any]:
        if self._iterable is None:
            return iter(())
        return iter(self._iterable)

    def update(self, n: int = 1) -> None:
        """空操作更新计数。"""
        del n

    def set_postfix(self, ordered_dict: dict[str, Any] | None = None, refresh: bool = True, **kwargs) -> None:
        """空操作更新后缀指标。"""
        del ordered_dict, refresh, kwargs

    def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        """空操作更新后缀文本。"""
        del s, refresh

    def write(self, s: str, file: Any | None = None, end: str = "\n", nolock: bool = False) -> None:
        """降级输出日志文本，兼容 tqdm.write 接口。"""
        del nolock
        print(s, file=file if file is not None else sys.stdout, end=end, flush=True)

    def close(self) -> None:
        """空操作关闭资源。"""
        return None


def make_progress(
    iterable: Iterable[Any] | None = None,
    *,
    total: int | None = None,
    desc: str = "",
    unit: str = "it",
    enabled: bool = True,
    leave: bool = True,
    mininterval: float = 0.5,
    file: Any | None = None,
) -> Any:
    """构造仅在交互终端原地刷新的进度条或轻量空包装器。

    参数：
    - iterable: 可选被迭代对象；为 None 时仅通过 .update(n) 手动推进进度；
    - total: 总步数，用于实时计算百分比与预计剩余时间（ETA）；
    - desc: 进度条左侧阶段名称；
    - unit: 步长单位（如 'step'、'upd'）；
    - enabled: 为 False 时直接返回无操作包装器；
    - leave: 完成后是否保留进度条行；
    - mininterval: 最小刷新间隔（秒），避免高频小循环拖慢计算速度；
    - file: 进度条输出流，默认 sys.stderr；非 TTY 时自动静默不写入日志。
    """
    if not enabled or _tqdm is None:
        return _NoOpProgress(iterable)
    target_file = sys.stderr if file is None else file
    is_tty = bool(getattr(target_file, "isatty", lambda: False)())
    tqdm_kwargs: dict[str, Any] = {
        "iterable": iterable,
        "total": total,
        "desc": desc,
        "unit": unit,
        "leave": leave,
        "mininterval": mininterval,
        "file": target_file,
        "disable": None,
        "position": 0,
    }
    if sys.platform == "win32" and is_tty:
        # Windows ConPTY 写满最右列会强制换行导致无法 \\r 原地刷新，需扣减 2 列余量。
        cols = shutil.get_terminal_size(fallback=(100, 24)).columns
        tqdm_kwargs["ncols"] = max(40, cols - 2)
        tqdm_kwargs["dynamic_ncols"] = False
    else:
        tqdm_kwargs["dynamic_ncols"] = True
    return _tqdm(**tqdm_kwargs)
