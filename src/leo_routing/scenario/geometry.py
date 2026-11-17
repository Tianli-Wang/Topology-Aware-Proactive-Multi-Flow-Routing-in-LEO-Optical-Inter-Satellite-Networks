"""可替换的确定性几何接口与分段常量接触计划。

当前 ContactPlan 是验证仿真逻辑的最小输入，不计算真实轨道或指向角。
将来接入星历时，只需提供相同的 Geometry 接口和准确的几何事件时刻。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from leo_routing.core.models import Edge


class Geometry(Protocol):
    """环境只依赖此接口，业务和学习代码无需知道星历文件格式。"""

    nodes: tuple[int, ...]
    edges: tuple[Edge, ...]

    def available(self, edge: Edge, time: float) -> bool:
        """指定时刻的终端对是否满足全部几何条件。"""
        ...

    def distance(self, edge: Edge, time: float) -> float:
        """返回链路距离（米）。"""
        ...

    def next_event(self, time: float) -> float:
        """返回严格晚于 time 的下个几何变化时刻，无事件返回无穷大。"""
        ...

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        """当前起连续几何合法时长，最多返回 horizon。"""
        ...

    def phase(self, time: float) -> float:
        """外生几何相位，周期计划取 [0,1)，非周期计划取 0。"""
        ...


@dataclass(frozen=True)
class Contact:
    """单条终端对的接触窗口；窗口采用 [start,end) 半开区间。"""

    edge: Edge
    distance_m: float = 1_000_000.0
    windows: tuple[tuple[float, float], ...] = ((0.0, math.inf),)

    def __post_init__(self) -> None:
        if not math.isfinite(self.distance_m) or self.distance_m <= 0:
            raise ValueError("接触距离必须是正有限数（米）")
        # 归并相邻或重叠窗口，避免将连续可用的几何误判为一次失效。
        merged: list[tuple[float, float]] = []
        for start, end in sorted(self.windows):
            if not math.isfinite(start) or start < 0 or math.isnan(end) or end <= start:
                raise ValueError("接触窗口必须满足 0 <= start < end")
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((float(start), float(end)))
        object.__setattr__(self, "windows", tuple(merged))


class ContactPlan:
    """有限或周期接触计划，同一物理边只能定义一次。

    period=None 时使用绝对时间窗口；给定 period 时将窗口按周期重复。
    窗口内链路距离为常量，因此事件驱动积分可精确计算传播时延成本。
    """

    def __init__(
        self,
        nodes: tuple[int, ...],
        contacts: tuple[Contact, ...],
        period: float | None = None,
    ) -> None:
        if len(set(nodes)) != len(nodes) or any(node < 0 for node in nodes):
            raise ValueError("卫星节点编号必须非负且不重复")
        if period is not None and (not math.isfinite(period) or period <= 0):
            raise ValueError("几何周期必须是正有限数")
        self.nodes = tuple(sorted(nodes))
        self.period = period
        self._contacts = {contact.edge: contact for contact in contacts}
        if len(self._contacts) != len(contacts):
            raise ValueError("同一物理边的窗口应合并到一个 Contact 中")
        for contact in contacts:
            if contact.edge.i not in self.nodes or contact.edge.j not in self.nodes:
                raise ValueError("物理边引用了未定义卫星")
            if period is not None and any(end > period for _, end in contact.windows):
                raise ValueError("周期窗口必须完整位于 [0,period] 内")
        self.edges = tuple(sorted(self._contacts))
        self._events = tuple(sorted({
            value
            for contact in contacts
            for window in contact.windows
            for value in window
            if math.isfinite(value)
        }))

    def available(self, edge: Edge, time: float) -> bool:
        """按半开窗口判断；刚到 end 时链路已经失效。"""
        local_time = time if self.period is None else time % self.period
        return any(start <= local_time < end for start, end in self._contacts[edge].windows)

    def distance(self, edge: Edge, time: float) -> float:
        """当前最小实现距离不随时间变化，保留 time 参数以兼容星历提供器。"""
        return self._contacts[edge].distance_m

    def next_event(self, time: float) -> float:
        """查找下个窗口边界，不将当前边界重复作为新事件返回。"""
        if self.period is None:
            return next((event for event in self._events if event > time + 1e-10), math.inf)
        cycle = math.floor(time / self.period)
        # 周期末和下周期开始可能重合，使用集合去重并筛去当前时刻。
        candidates = {
            offset * self.period + event
            for offset in (cycle, cycle + 1)
            for event in self._events
            if offset * self.period + event > time + 1e-10
        }
        return min(candidates, default=math.inf)

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        """检测当前连续可用窗口；周期首尾相接时跨过周期边界继续检查。"""
        if horizon < 0 or not math.isfinite(horizon):
            raise ValueError("预测窗口必须是非负有限数")
        if not self.available(edge, time):
            return 0.0
        contact = self._contacts[edge]
        end_time = time + horizon
        if self.period is None:
            for start, end in contact.windows:
                if start <= time < end:
                    return min(horizon, end - time)
            return 0.0
        # 从任何相位走过一个完整周期仍不失效，即可判定此后永久可用。
        check_end = min(end_time, time + self.period)
        current = time
        while current < check_end - 1e-10:
            cycle = math.floor(current / self.period)
            boundaries = (
                offset * self.period + boundary
                for offset in (cycle, cycle + 1)
                for window in contact.windows
                for boundary in window
                if offset * self.period + boundary > current + 1e-10
            )
            next_boundary = min(boundaries, default=math.inf)
            if next_boundary >= check_end:
                return horizon
            if not self.available(edge, next_boundary):
                return min(horizon, next_boundary - time)
            current = next_boundary
        return horizon

    def phase(self, time: float) -> float:
        """相位仅用于观测编码，不能单独证明稳态条件成立。"""
        return 0.0 if self.period is None else (time % self.period) / self.period
