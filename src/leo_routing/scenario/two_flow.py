"""论文第 I-B 节与 E0/E5a 两流争用/共享最小检验场景（Gate 2）。

精确构造由流 A 与流 B 组成的最小并发拓扑：
- contention 模式：流 A 与流 B 首选路径在卫星 1 的同一输出终端 (1, 0) 上
  发生异向指向竞争；各自拥有端口完全不冲突的备路（额外建链耗时分别为 δ 与 d）。
- share 模式：流 B 的首选路径直接复用流 A 的首选物理边 (1, 0; 2, 0)，
  在仍有并发槽位余量时共用同一次 PAT。
支持单次注入（repeat_interval_s=None，用于 E0/E5a 精确解析校验）与周期性
流对到达（repeat_interval_s > 0，用于连续多步 MAPPO 训练与调试）。
"""

from __future__ import annotations

import math

from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.models import Edge, Flow


class TwoFlowGeometry:
    """两流最小可检验几何提供器，完全兼容 RoutingEnv 与 BTRDR 候选生成器。"""

    def __init__(
        self,
        *,
        mode: str = "contention",
        primary_pat_s: float = 2.0,
        delta_s: float = 2.0,
        backup_d_s: float | None = 5.0,
        horizon_s: float = 100.0,
    ):
        if mode not in ("contention", "share"):
            raise ValueError("two_flow 场景 mode 必须是 contention 或 share")
        if primary_pat_s < 0 or delta_s <= 0:
            raise ValueError("primary_pat_s 必须非负，delta_s 必须为正")
        if backup_d_s is not None and backup_d_s <= 0:
            raise ValueError("backup_d_s 若给定则必须为正")
        self.mode = mode
        self.horizon_s = float(horizon_s)
        self.nodes = tuple(range(7))
        self.ground_nodes = frozenset()
        self.node_names = {i: f"SAT-{i}" for i in self.nodes}

        # 定义流 A（0 -> 2）与流 B（3 -> 4）的端口绑定物理边及对应建链耗时
        e_a_in = Edge(0, 0, 1, 1)
        e_a_prim = Edge(1, 0, 2, 0)  # 关键端口 (1, 0)
        e_a_bak1 = Edge(0, 1, 5, 0)
        e_a_bak2 = Edge(2, 1, 5, 1)

        e_b_in = Edge(1, 2, 3, 0)
        self._pat_map: dict[Edge, float] = {
            e_a_in: 0.0,
            e_a_prim: float(primary_pat_s),
            e_a_bak1: 0.0,
            e_a_bak2: float(primary_pat_s + delta_s),
            e_b_in: 0.0,
        }
        if mode == "contention":
            e_b_prim = Edge(1, 0, 4, 0)  # 与 e_a_prim 争用同一终端 (1, 0)
            self._pat_map[e_b_prim] = float(primary_pat_s)
        else:
            e_b_tail = Edge(2, 2, 4, 0)  # 经共享边 (1,0; 2,0) 后转至 4
            self._pat_map[e_b_tail] = 0.0

        if backup_d_s is not None:
            e_b_bak1 = Edge(3, 1, 6, 0)
            e_b_bak2 = Edge(4, 1, 6, 1)
            self._pat_map[e_b_bak1] = 0.0
            self._pat_map[e_b_bak2] = float(primary_pat_s + backup_d_s)

        self.edges = tuple(sorted(self._pat_map))
        self.traffic_pairs = [
            {"source_node": 0, "destination_node": 2},
            {"source_node": 3, "destination_node": 4},
        ]

    def available(self, edge: Edge, time: float) -> bool:
        return edge in self._pat_map and time < self.horizon_s

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        if not self.available(edge, time):
            return 0.0
        return min(horizon, max(0.0, self.horizon_s - time))

    def distance(self, edge: Edge, time: float) -> float:
        return 300_000.0

    def next_event(self, time: float) -> float:
        return max(time + 1.0, self.horizon_s) if time < self.horizon_s else time + 10.0

    def phase(self, time: float) -> float:
        return 0.0

    def pat_duration(self, edge: Edge, default: float) -> float:
        return self._pat_map[edge]

    def angular_rate_rad_s(self, edge: Edge, time: float) -> float:
        return 0.0


class RepeatingTwoFlowTraffic:
    """按固定间隔生成配对 (流 A, 流 B) 并发请求的外生业务发生器。"""

    def __init__(
        self,
        *,
        flow_a_data: float,
        flow_b_data: float = 2.0,
        rate_bps: float = 1.0,
        repeat_interval_s: float | None = 15.0,
    ):
        self.flow_a_data = float(flow_a_data)
        self.flow_b_data = float(flow_b_data)
        self.rate_bps = float(rate_bps)
        self.repeat_interval_s = repeat_interval_s
        self._next_id = 0
        self._emitted_slots: set[int] = set()

    def reset(self, seed: int | None = None) -> None:
        self._next_id = 0
        self._emitted_slots.clear()

    def arrivals(self, start: float, end: float) -> list[Flow]:
        if end <= start:
            return []
        result: list[Flow] = []
        if self.repeat_interval_s is None:
            slots = [0] if start <= 0.0 < end else []
        else:
            step = self.repeat_interval_s
            first_slot = max(0, math.ceil((start - 1e-12) / step))
            last_slot = math.floor((end - 1e-12) / step)
            slots = list(range(first_slot, last_slot + 1))

        for slot in slots:
            if slot in self._emitted_slots:
                continue
            self._emitted_slots.add(slot)
            t = 0.0 if self.repeat_interval_s is None else slot * self.repeat_interval_s
            if not (start <= t < end):
                continue
            fid_a = self._next_id
            fid_b = self._next_id + 1
            self._next_id += 2
            result.append(Flow(fid_a, 0, 2, t, self.flow_a_data, self.flow_a_data, self.rate_bps))
            result.append(Flow(fid_b, 3, 4, t, self.flow_b_data, self.flow_b_data, self.rate_bps))
        return result


def make_two_flow_contention_scenario(seed: int = 7, parameters: dict | None = None):
    """构造两流异向竞争 / 同边共享验收场景，返回与小星座场景兼容的四元组。"""
    params = dict(parameters or {})
    params.pop("kind", None)
    allowed = {
        "mode",
        "primary_pat_s",
        "delta_s",
        "hold_q_s",
        "backup_d_s",
        "horizon_s",
        "channel_slots",
        "repeat_interval_s",
        "flow_b_data",
    }
    if set(params) - allowed:
        raise ValueError(f"未知 two_flow 场景参数：{sorted(set(params) - allowed)}")

    mode = params.get("mode", "contention")
    primary_pat_s = float(params.get("primary_pat_s", 2.0))
    delta_s = float(params.get("delta_s", 2.0))
    hold_q_s = float(params.get("hold_q_s", 6.0))
    backup_d_s = params.get("backup_d_s", 5.0)
    backup_d_s = float(backup_d_s) if backup_d_s is not None else None
    horizon_s = float(params.get("horizon_s", 1000.0))
    channel_slots = int(params.get("channel_slots", 4))
    repeat_interval_s = params.get("repeat_interval_s", 15.0)
    repeat_interval_s = float(repeat_interval_s) if repeat_interval_s is not None else None
    flow_b_data = float(params.get("flow_b_data", 2.0))

    # 流 A 占用端口总时长 q ≈ primary_pat_s + flow_a_data / 1.0
    flow_a_data = max(0.5, hold_q_s - primary_pat_s) if hold_q_s > primary_pat_s else max(0.5, hold_q_s)

    geometry = TwoFlowGeometry(
        mode=mode,
        primary_pat_s=primary_pat_s,
        delta_s=delta_s,
        backup_d_s=backup_d_s,
        horizon_s=horizon_s,
    )
    traffic = RepeatingTwoFlowTraffic(
        flow_a_data=flow_a_data,
        flow_b_data=flow_b_data,
        rate_bps=1.0,
        repeat_interval_s=repeat_interval_s,
    )
    env_config = EnvConfig(
        delta_t=1.0,
        pat_duration=primary_pat_s,
        lookahead=30.0,
        max_paths=8,
        max_hops=6,
        switch_protocol="make_before_break",
        allow_rejection=False,
        event_driven=True,
        channel_slots=channel_slots,
        relay_processing_s=0.0,
        weights=CostWeights(
            waiting=1.0,
            interruption=2.0,
            latency=0.0,
            rejection=0.0,
            switch=0.0,
            pat_start=0.0,
            invalid=0.0,
        ),
    )
    resolved = {
        "kind": "two_flow",
        "mode": mode,
        "primary_pat_s": primary_pat_s,
        "delta_s": delta_s,
        "hold_q_s": hold_q_s,
        "backup_d_s": backup_d_s,
        "horizon_s": horizon_s,
        "channel_slots": channel_slots,
        "repeat_interval_s": repeat_interval_s,
        "flow_b_data": flow_b_data,
    }
    return env_config, geometry, traffic, resolved
