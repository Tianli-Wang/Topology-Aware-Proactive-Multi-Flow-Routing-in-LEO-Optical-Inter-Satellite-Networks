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
    # 统一由 BTRDR 在策略层按需生成 Top-8 候选路径，环境默认不在 observe() 预建旧版候选。
    generate_candidates: bool = False
    # 事件模式把 delta_t 用作全局心跳周期。固定模式保留已有基线的步长语义。
    event_driven: bool = False
    # 固定模式默认沿用历史的不限槽设置。事件模式缺省按 v9 取每边四槽。
    channel_slots: int | None = None
    relay_processing_s: float = 0.0
    # 建链耗时模式：deterministic 沿用固定名义 PAT；fou 启用式(6)随机视场不确定度模型。
    pat_mode: str = "deterministic"
    fou_pat: dict | None = None
    # 训练期可选：若设为非负秒数，则仅对无需主动预切的切换计入 switch 塑形惩罚，避免抑制濒断流前瞻预切
    switch_shaping_exempt_proactive_s: float | None = None
    # 训练期可选：为 True 时，对满足“必要临期主动预切换”的冷建链 PAT 启动豁免 pat_start 塑形惩罚
    pat_shaping_exempt_proactive: bool = False
    # 训练期可选（方案 A）：为 True 时，仅当临期流原在建目标仍健康且因果预计能按期就绪、
    # 却仍主动改切需要新冷建链的路径时取消豁免；救命改道与切向全激活共享路仍保持豁免
    retarget_charge_viable_target: bool = False
    # 异构链路瓶颈带宽配置：None 时严格保持全网均质速率 fast-path，非空时按链路类型/覆盖项计算 min_e b_e
    link_bandwidth_profile: dict | None = None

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
        if not isinstance(self.event_driven, bool):
            raise ValueError("event_driven 必须是布尔值")
        if self.channel_slots is not None and (
            isinstance(self.channel_slots, bool) or not isinstance(self.channel_slots, int) or self.channel_slots < 1
        ):
            raise ValueError("channel_slots 必须为正整数")
        if not math.isfinite(self.relay_processing_s) or self.relay_processing_s < 0:
            raise ValueError("relay_processing_s 必须是非负有限数")
        if self.switch_shaping_exempt_proactive_s is not None and (
            isinstance(self.switch_shaping_exempt_proactive_s, bool)
            or not math.isfinite(self.switch_shaping_exempt_proactive_s)
            or self.switch_shaping_exempt_proactive_s < 0
        ):
            raise ValueError("switch_shaping_exempt_proactive_s 必须是 None 或非负有限数")
        if not isinstance(self.pat_shaping_exempt_proactive, bool):
            raise ValueError("pat_shaping_exempt_proactive 必须是布尔值")
        if not isinstance(self.retarget_charge_viable_target, bool):
            raise ValueError("retarget_charge_viable_target 必须是布尔值")
        if self.switch_protocol not in ("make_before_break", "break_before_make"):
            raise ValueError("切换协议只能选择 make_before_break 或 break_before_make")
        if self.pat_mode not in ("deterministic", "fou"):
            raise ValueError("pat_mode 只能选择 deterministic 或 fou")
        if self.fou_pat is not None:
            if not isinstance(self.fou_pat, dict):
                raise ValueError("fou_pat 必须是配置字典")
            from leo_routing.core.pat import FOUPATConfig
            FOUPATConfig(**self.fou_pat)
        if self.link_bandwidth_profile is not None:
            if not isinstance(self.link_bandwidth_profile, dict):
                raise ValueError("link_bandwidth_profile 必须是配置字典")
            allowed_bw_keys = {
                "default_bps",
                "intra_plane_bps",
                "inter_plane_bps",
                "inter_plane_wide_bps",
                "gsl_bps",
                "edge_overrides",
            }
            unknown_bw = set(self.link_bandwidth_profile) - allowed_bw_keys
            if unknown_bw:
                raise ValueError(f"link_bandwidth_profile 包含未知配置键：{sorted(unknown_bw)}")
            for key, val in self.link_bandwidth_profile.items():
                if key == "edge_overrides":
                    if val is None:
                        continue
                    if not isinstance(val, dict):
                        raise ValueError("link_bandwidth_profile.edge_overrides 必须是字典")
                    for ov_k, ov_v in val.items():
                        if (
                            isinstance(ov_v, bool)
                            or not isinstance(ov_v, (int, float))
                            or not math.isfinite(float(ov_v))
                            or float(ov_v) <= 0.0
                        ):
                            raise ValueError(f"edge_overrides[{ov_k!r}] 必须是正有限数")
                else:
                    if (
                        isinstance(val, bool)
                        or not isinstance(val, (int, float))
                        or not math.isfinite(float(val))
                        or float(val) <= 0.0
                    ):
                        raise ValueError(f"link_bandwidth_profile.{key} 必须是正有限数")
