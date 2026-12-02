"""构建脚本：编译 C++17 BTRDR A* 批量搜索引擎扩展（可选，未编译时自动回退纯 Python）。"""

from __future__ import annotations

import sys

from setuptools import Extension, find_packages, setup

extra_compile_args = (
    ["/O2", "/std:c++17", "/utf-8"]
    if sys.platform == "win32"
    else ["-O3", "-std=c++17", "-fvisibility=hidden"]
)

ext_modules = [
    Extension(
        name="leo_routing.core.btrdr_search",
        sources=["src/leo_routing/core/btrdr_search.cpp"],
        language="c++",
        extra_compile_args=extra_compile_args,
    )
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
)
