"""统一实验进度条封装：优先使用 tqdm 显示完成比例、吞吐速度与预计剩余时间（ETA）。

当未安装 tqdm 或调用方显式禁用（如单元测试中 enabled=False）时，
自动降级为轻量化无操作（No-op）包装器，保证接口一致且零额外打印干扰。
"""

from __future__ import annotations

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
) -> Any:
    """构造进度条或轻量空包装器。

    参数：
    - iterable: 可选被迭代对象；为 None 时仅通过 .update(n) 手动推进进度；
    - total: 总步数，用于实时计算百分比与预计剩余时间（ETA）；
    - desc: 进度条左侧阶段名称；
    - unit: 步长单位（如 'step'、'upd'）；
    - enabled: 为 False 时直接返回无操作包装器；
    - leave: 完成后是否保留进度条行；
    - mininterval: 最小刷新间隔（秒），避免高频小循环拖慢计算速度。
    """
    if not enabled or _tqdm is None:
        return _NoOpProgress(iterable)
    return _tqdm(
        iterable=iterable,
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        mininterval=mininterval,
        dynamic_ncols=True,
    )
