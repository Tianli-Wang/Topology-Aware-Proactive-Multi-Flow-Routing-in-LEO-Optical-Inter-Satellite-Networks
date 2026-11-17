"""集中管理物理、候选路径和成本配置，避免实验参数散落在实现中。"""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class CostWeights:
    """对应论文式（16）的七类非负权重；演示默认值不是研究结论。"""

    waiting: float = 1.0
    interruption: float = 2.0
    latency: float = 0.1
    rejection: float = 20.0
    switch: float = 0.2
    pat_start: float = 0.1
    invalid: float = 2.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"成本权重 {name} 必须是非负有限数")


@dataclass(frozen=True)
class EnvConfig:
    """最小环境配置。

    决策间隔和 PAT 均以秒计；距离以米计。默认四终端的限制由输入的
    Edge 终端编号体现，环境本身允许将来更换终端数量而不改状态结构。
    """

    delta_t: float = 1.0
    pat_duration: float = 2.0
    lookahead: float = 12.0
    max_paths: int = 4
    max_hops: int = 5
    switch_protocol: str = "make_before_break"
    allow_rejection: bool = True
    latency_reference: float = 0.01
    light_speed: float = 299_792_458.0
    weights: CostWeights = field(default_factory=CostWeights)
    # 六个主基线在完整图上求路，无需为Actor预建候选；其他观测信息不变。
    generate_candidates: bool = True

    def __post_init__(self) -> None:
        for name in ("delta_t", "lookahead", "latency_reference", "light_speed"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是正有限数")
        if not math.isfinite(self.pat_duration) or self.pat_duration < 0:
            raise ValueError("pat_duration 必须是非负有限数，0 表示立即建链")
        for name in ("max_paths", "max_hops"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        if not isinstance(self.allow_rejection, bool):
            raise ValueError("allow_rejection 必须是布尔值")
        if not isinstance(self.generate_candidates, bool):
            raise ValueError('generate_candidates 必须是布尔值')
        if self.switch_protocol not in ("make_before_break", "break_before_make"):
            raise ValueError("切换协议只能选择 make_before_break 或 break_before_make")
