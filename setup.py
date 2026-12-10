"""构建脚本：可选编译 C++17 BTRDR 搜索引擎扩展（默认无编译器时跳过并回退纯 Python；设 LEO_REQUIRE_CPP_EXT=1 时强制失败报错）。"""

from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """支持无 C++17 工具链环境正常安装并回退纯 Python 的可选扩展构建器。"""

    def run(self) -> None:
        try:
            super().run()
        except Exception as exc:
            if os.environ.get("LEO_REQUIRE_CPP_EXT") == "1":
                raise
            warnings.warn(
                f"C++17 btrdr_search 扩展构建失败，已跳过并将回退纯 Python 实现：{exc}",
                stacklevel=2,
            )

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            if os.environ.get("LEO_REQUIRE_CPP_EXT") == "1":
                raise
            warnings.warn(
                f"C++17 扩展 {ext.name} 编译失败，已跳过并将回退纯 Python 实现：{exc}",
                stacklevel=2,
            )


extra_compile_args = (
    ["/O2", "/std:c++17", "/utf-8"]
    if sys.platform == "win32"
    else ["-O3", "-std=c++17", "-fvisibility=hidden"]
)
actor_compile_args = (
    ["/O2", "/std:c++17", "/utf-8"]
    if sys.platform == "win32"
    else ["-O3", "-std=c++17", "-fvisibility=hidden", "-march=native"]
)

ext_modules = [
    Extension(
        name="leo_routing.core.btrdr_search",
        sources=["src/leo_routing/core/btrdr_search.cpp"],
        language="c++",
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="leo_routing.core.pat_fast",
        sources=["src/leo_routing/core/pat_fast.cpp"],
        language="c++",
        extra_compile_args=actor_compile_args,
    ),
    Extension(
        name="leo_routing.learning.r3_actor_infer",
        sources=["src/leo_routing/learning/r3_actor_infer.cpp"],
        language="c++",
        extra_compile_args=actor_compile_args,
    ),
    Extension(
        name="leo_routing.learning.graph_fast",
        sources=["src/leo_routing/learning/graph_fast.cpp"],
        language="c++",
        extra_compile_args=actor_compile_args,
    ),
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
