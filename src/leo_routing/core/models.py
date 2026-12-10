"""仿真与策略共用的数据模型。

卫星、终端和任务编号统一从 0 开始。路径显式记录每一跳使用的终端对，
因此同一对卫星上的并行链路不会被误认为同一个物理资源。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


@dataclass(frozen=True, order=True, slots=True)
class Edge:
    """无向终端对链路，包含 ISL/GSL；较小节点编号在前以便去重。

    预计算并缓存不可变哈希值与两端点元组，消除千星异构图构建期间数百万次
    dataclass 重复字段哈希与临时端点元组构造开销。
    """

    i: int
    k: int
    j: int
    m: int
    _cached_hash: int = field(init=False, repr=False, compare=False)
    _endpoints: tuple[tuple[int, int], tuple[int, int]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.i < 0 or self.k < 0 or self.m < 0 or self.i >= self.j:
            raise ValueError("物理边必须满足 0 <= i < j，且终端编号非负")
        object.__setattr__(self, "_cached_hash", hash((self.i, self.k, self.j, self.m)))
        object.__setattr__(self, "_endpoints", ((self.i, self.k), (self.j, self.m)))

    def __hash__(self) -> int:
        return self._cached_hash

    @property
    def endpoints(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """返回两个实际占用的终端，供资源仲裁统一检查。"""
        return self._endpoints


# 元组顺序保留从源到宿的经过次序；每个 Edge 自身仍保持无向规范编号。
Path = tuple[Edge, ...]


class LinkStatus(str, Enum):
    """PAT 和 ACTIVE 占终端，只有 ACTIVE 提供有效数据交付。"""

    OFF = "OFF"
    PAT = "PAT"
    ACTIVE = "ACTIVE"


@dataclass
class LinkState:
    """物理边的动态状态，remaining_pat 的单位为秒。"""

    edge: Edge
    status: LinkStatus = LinkStatus.OFF
    remaining_pat: float = 0.0


@dataclass
class Flow:
    """按剩余数据完成的任务，不设置与动作无关的预抽生命周期。

    数据量以 bit 计，速率以 bit/s 计，与环境统计的 delivered_bits 一致。
    ever_served 区分初次等待与接入后的中断；服务路径和待建目标分别保留。
    """

    id: int
    source: int
    destination: int
    arrival_time: float
    total_data: float
    remaining_data: float
    rate: float
    service_path: Path | None = None
    target_path: Path | None = None
    ever_served: bool = False

    def __post_init__(self) -> None:
        if self.id < 0 or self.source < 0 or self.destination < 0:
            raise ValueError("任务及卫星编号必须非负")
        if self.source == self.destination:
            raise ValueError("源宿相同的本地任务不属于当前路由模型")
        if not math.isfinite(self.arrival_time) or self.arrival_time < 0:
            raise ValueError("到达时间必须是非负有限数")
        if not all(math.isfinite(x) for x in (self.total_data, self.remaining_data, self.rate)):
            raise ValueError("数据量和速率必须有限")
        if self.total_data <= 0 or self.rate <= 0:
            raise ValueError("数据量和有效速率必须为正")
        if not 0 <= self.remaining_data <= self.total_data:
            raise ValueError("剩余数据量必须位于 [0,total_data]")


class ActionKind(str, Enum):
    """保持（含等待）、选择目标物理路径、带未交付数据拒绝退出。"""

    KEEP = "KEEP"
    ROUTE = "ROUTE"
    REJECT = "REJECT"
    CANCEL = "CANCEL"


@dataclass(frozen=True)
class Action:
    """策略原始请求；仲裁不改变该请求的采样概率。"""

    kind: ActionKind = ActionKind.KEEP
    path: Path | None = None

    @classmethod
    def keep(cls) -> Action:
        """保留原有服务及正在建立的目标；无路径时即等待。"""
        return cls(ActionKind.KEEP)

    @classmethod
    def route(cls, path: Path) -> Action:
        """请求指定物理路径；执行层不能替换成其他候选路径。"""
        return cls(ActionKind.ROUTE, tuple(path))

    @classmethod
    def reject(cls) -> Action:
        """请求拒绝当前任务，产生拒绝成本而非完成事件。"""
        return cls(ActionKind.REJECT)

    @classmethod
    def cancel(cls) -> Action:
        """取消在建目标并保留当前服务路径。"""
        return cls(ActionKind.CANCEL)


@dataclass
class Snapshot:
    """同一决策时刻的独立状态快照，供所有流同步生成动作。

    available 是当前几何合法性；future_lifetime 是从现在起连续合法的
    时长，最多截断至 horizon。它描述几何而不保证未来终端空闲。
    phase 为几何周期归一化相位（无周期计划使用 0）；业务统计可在后续扩展。
    """

    time: float
    step_index: int
    links: dict[Edge, LinkState]
    flows: dict[int, Flow]
    candidates: dict[int, list[Path]]
    available: dict[Edge, bool]
    future_lifetime: dict[Edge, float]
    horizon: float
    phase: float
    # 当前物理距离使策略能够比较传播时延，而不只能按跳数猜测路径优劣。
    # 置于末尾并提供默认值，便于小型测试/旧快照逐步迁移到完整观测。
    distance_m: dict[Edge, float] = field(default_factory=dict)
    # 城市和卫星共享整数命名空间，但城市只能作为对应任务的端点。
    ground_nodes: frozenset[int] = frozenset()
    node_names: dict[int, str] = field(default_factory=dict)
    exogenous_phases: tuple[float, ...] = ()
    # 基线必须读取真实配置下的 PAT/光速和切换协议，不能在策略里硬编码2秒。
    pat_duration_s: dict[Edge, float] = field(default_factory=dict)
    light_speed: float = 299_792_458.0
    delta_t: float = 1.0
    switch_protocol: str = 'make_before_break'
    cost_weights: dict[str, float] = field(default_factory=dict)
    # 同一流在同一边上的服务与目标引用合计只占一槽。
    active_slots: dict[Edge, int] = field(default_factory=dict)
    occupied_slots: dict[Edge, int] = field(default_factory=dict)
    channel_slots: int | None = None
    pat_elapsed_s: dict[Edge, float] = field(default_factory=dict)
    # 以下三项为对齐 v12 物理层与因果观测边界的扩展字段，保留默认值以兼容历史快照。
    angular_rate_rad_s: dict[Edge, float] = field(default_factory=dict)
    pat_descriptors: dict[Edge, Any] = field(default_factory=dict)
    relay_processing_s: float = 0.0
    # 巨型星座几何帧静态压缩缓存（仅供 C++ BTRDR 增量覆盖路径只读复用，外部勿修改）
    btrdr_frame: dict[str, Any] | None = None
    # 物理终端到唯一占用边的增量映射 {(node, port): Edge}；为 None 时由调用方按需回退构造
    occupied_terminals: dict[tuple[int, int], Edge] | None = None
