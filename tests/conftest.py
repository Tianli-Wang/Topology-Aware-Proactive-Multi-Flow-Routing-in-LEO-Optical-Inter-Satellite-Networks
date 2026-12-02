"""pytest 会话进度条插件：在交互式终端原地单行刷新进度，非 TTY 日志自动静默。"""

from __future__ import annotations

import sys
from typing import Any

from leo_routing.core.progress import make_progress


class _PytestProgressPlugin:
    """挂接 pytest 用例执行周期的 tqdm 进度条插件。"""

    def __init__(self, *, stream: Any | None = None) -> None:
        # 使用原始 sys.__stderr__ 绕开 pytest 输出捕获，确保进度条直达真实终端并在非 TTY 时自动静默。
        self._stream = sys.__stderr__ if stream is None else stream
        self._pbar: Any | None = None
        self._counted: set[str] = set()
        self._passed = 0
        self._failed = 0
        self._skipped = 0

    def _active(self) -> bool:
        """判断当前进度条是否处于交互终端启用状态。"""
        return self._pbar is not None and not bool(getattr(self._pbar, "disable", False))

    def pytest_collection_modifyitems(self, items: list[Any]) -> None:
        """用例收集完成后按总数创建单行刷新进度条。"""
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None
        self._counted.clear()
        self._passed = 0
        self._failed = 0
        self._skipped = 0
        if items:
            self._pbar = make_progress(
                total=len(items),
                desc="pytest",
                unit="test",
                enabled=True,
                leave=True,
                mininterval=0.1,
                file=self._stream,
            )

    def pytest_runtest_logreport(self, report: Any) -> None:
        """每完成一条用例（含 setup 阶段跳过/失败）刷新计数并推进一步。"""
        if self._pbar is None:
            return
        nodeid = getattr(report, "nodeid", "")
        when = getattr(report, "when", "")
        should_count = when == "call" or (
            when == "setup" and (getattr(report, "failed", False) or getattr(report, "skipped", False))
        )
        if not should_count or nodeid in self._counted:
            return
        self._counted.add(nodeid)
        if getattr(report, "passed", False):
            self._passed += 1
        elif getattr(report, "failed", False):
            self._failed += 1
        elif getattr(report, "skipped", False):
            self._skipped += 1
        short_name = nodeid.split("::")[-1] if nodeid else ""
        if len(short_name) > 28:
            short_name = short_name[:25] + "..."
        self._pbar.set_postfix(
            ok=self._passed,
            fail=self._failed,
            test=short_name,
            refresh=False,
        )
        self._pbar.update(1)

    def pytest_report_teststatus(self, report: Any, config: Any) -> tuple[str, str, str] | None:
        """真实终端下隐藏标准点号输出，避免 stdout 的 '.' 撕裂 stderr 的单行进度条。"""
        verbose = int(getattr(getattr(config, "option", None), "verbose", 0) or 0)
        if (
            self._active()
            and verbose <= 0
            and getattr(report, "when", "") == "call"
            and getattr(report, "passed", False)
        ):
            return ("passed", "", "PASSED")
        return None

    def pytest_sessionfinish(self) -> None:
        """测试会话结束时安全关闭进度条。"""
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None


def pytest_configure(config: Any) -> None:
    """非 --collect-only 模式下自动注册终端进度条插件。"""
    option = getattr(config, "option", None)
    if getattr(option, "collectonly", False):
        return
    if not config.pluginmanager.has_plugin("leo_pytest_progress"):
        config.pluginmanager.register(_PytestProgressPlugin(), name="leo_pytest_progress")
