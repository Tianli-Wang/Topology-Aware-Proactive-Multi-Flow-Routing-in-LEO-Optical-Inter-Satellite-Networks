"""连续时刻业务输入，默认采用独立源宿对的齐次 Poisson 流。

业务生成与路由策略分离；同一随机种子得到相同到达序列，便于比较策略。
非齐次强度的积分/反演接口可在以后新增提供器中实现。
"""

from __future__ import annotations

import copy
import heapq
import math
import random
from typing import Iterable, Protocol, Sequence

from leo_routing.core.models import Flow


class Traffic(Protocol):
    """环境按不重叠时间片索取到达任务。"""

    def reset(self, seed: int | None = None) -> None:
        """显式启动新实验时才重置；rollout 边界不得调用。"""
        ...

    def arrivals(self, start: float, end: float) -> list[Flow]:
        """返回 [start,end) 的任务，按到达时间和编号排序。"""
        ...


class PoissonTraffic:
    """为每个源宿对维护下一次指数间隔到达，并用堆统一按时间推进。

    数据量均匀分布于 data_range，速率使用已知常数 rate。
    按时间推进而不是每个片段重新抽样，使改变 rollout 长度不会改变业务序列。
    """

    def __init__(
        self,
        rates: dict[tuple[int, int], float],
        data_range: tuple[float, float] = (4_000_000.0, 12_000_000.0),
        rate: float = 1_000_000.0,
        seed: int = 7,
        flow_classes: Sequence[dict] | None = None,
    ) -> None:
        if any(s < 0 or d < 0 or s == d for s, d in rates):
            raise ValueError("到达源宿必须是不同的非负卫星编号")
        if any(not math.isfinite(value) or value < 0 for value in rates.values()):
            raise ValueError("到达强度必须是非负有限数")
        low, high = data_range
        if not (0 < low <= high and math.isfinite(high)):
            raise ValueError("data_range 必须为正有限递增范围")
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("有效交付速率必须是正有限数")
        self._flow_class_specs: tuple[tuple[float, float, float, float], ...] | None = None
        if flow_classes is not None:
            if isinstance(flow_classes, (str, bytes, dict)) or not flow_classes:
                raise ValueError("flow_classes 必须是非空业务类别列表")
            parsed: list[tuple[float, float, float, float]] = []
            prob_sum = 0.0
            for idx, cls in enumerate(flow_classes):
                if not isinstance(cls, dict):
                    raise ValueError(f"flow_classes[{idx}] 必须是字典")
                prob = float(cls["prob"])
                if not math.isfinite(prob) or prob <= 0.0:
                    raise ValueError(f"flow_classes[{idx}].prob 必须是正有限数")
                dr = cls["data_range_bits"]
                if len(dr) != 2:
                    raise ValueError(f"flow_classes[{idx}].data_range_bits 必须包含上下界两个数值")
                cls_low, cls_high = float(dr[0]), float(dr[1])
                if not (0.0 < cls_low <= cls_high and math.isfinite(cls_high)):
                    raise ValueError(f"flow_classes[{idx}].data_range_bits 必须为正有限递增范围")
                cls_rate = float(cls["rate_bps"])
                if not math.isfinite(cls_rate) or cls_rate <= 0.0:
                    raise ValueError(f"flow_classes[{idx}].rate_bps 必须是正有限数")
                prob_sum += prob
                parsed.append((prob, cls_low, cls_high, cls_rate))
            if abs(prob_sum - 1.0) > 1e-6:
                raise ValueError(f"flow_classes 概率之和必须为 1.0（当前为 {prob_sum}）")
            # 预先归一化并构建累计概率表，确保抽样确定性与流切片无关性
            cum = 0.0
            specs: list[tuple[float, float, float, float]] = []
            for idx, (prob, cls_low, cls_high, cls_rate) in enumerate(parsed):
                cum = 1.0 if idx == len(parsed) - 1 else cum + (prob / prob_sum)
                specs.append((cum, cls_low, cls_high, cls_rate))
            self._flow_class_specs = tuple(specs)
        self.flow_classes = tuple(dict(c) for c in flow_classes) if flow_classes is not None else None
        self.rates = dict(sorted(rates.items()))
        self.data_range = data_range
        self.rate = rate
        self.seed = seed
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """重建相同随机源和首次到达，保证显式 reset 可复现实验。"""
        if seed is not None:
            self.seed = seed
        self._random = random.Random(self.seed)
        self._queue = [
            (self._random.expovariate(value), source, destination)
            for (source, destination), value in self.rates.items()
            if value > 0
        ]
        heapq.heapify(self._queue)
        self._next_id = 0
        self._last_end = 0.0

    def arrivals(self, start: float, end: float) -> list[Flow]:
        """按统一事件顺序抽数据量与下一到达，结果与切片方式无关。"""
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("索取区间必须满足 0 <= start <= end 且边界有限")
        if start < self._last_end - 1e-10:
            raise ValueError("业务输入不能重复读取重叠区间，请先 reset")
        result: list[Flow] = []
        while self._queue and self._queue[0][0] < end:
            arrival, source, destination = heapq.heappop(self._queue)
            if self._flow_class_specs is None:
                amount = self._random.uniform(*self.data_range)
                flow_rate = self.rate
            else:
                u = self._random.random()
                low_b, high_b, flow_rate = self._flow_class_specs[-1][1:]
                for cum_p, lo_i, hi_i, rate_i in self._flow_class_specs:
                    if u <= cum_p:
                        low_b, high_b, flow_rate = lo_i, hi_i, rate_i
                        break
                amount = self._random.uniform(low_b, high_b)
            task = Flow(self._next_id, source, destination, arrival, amount, amount, flow_rate)
            self._next_id += 1
            # 跳过调用者未读取的时间段仍消耗相同随机数，保证可复现。
            if arrival >= start:
                result.append(task)
            next_time = arrival + self._random.expovariate(self.rates[(source, destination)])
            heapq.heappush(self._queue, (next_time, source, destination))
        self._last_end = end
        return result


class ScriptedTraffic:
    """固定到达脚本，用于精确验证 PAT、冲突和任务完成的物理时序。"""

    def __init__(self, flows: Iterable[Flow] = ()) -> None:
        self._templates = tuple(sorted(copy.deepcopy(list(flows)), key=lambda f: (f.arrival_time, f.id)))
        if len({flow.id for flow in self._templates}) != len(self._templates):
            raise ValueError("脚本任务编号不能重复")
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """脚本本身没有随机性；接受 seed 参数以统一环境接口。"""
        self._last_end = 0.0

    def arrivals(self, start: float, end: float) -> list[Flow]:
        """每次返回独立副本，环境修改剩余数据不会污染下次实验模板。"""
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("索取区间必须满足 0 <= start <= end 且边界有限")
        if start < self._last_end - 1e-10:
            raise ValueError("业务输入不能重复读取重叠区间，请先 reset")
        self._last_end = end
        return copy.deepcopy([flow for flow in self._templates if start <= flow.arrival_time < end])
