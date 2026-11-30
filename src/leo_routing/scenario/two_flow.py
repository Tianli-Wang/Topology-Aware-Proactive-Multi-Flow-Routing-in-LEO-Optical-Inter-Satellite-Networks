"""论文第 I-B 节与 E0/E5a 两流争用/共享最小检验场景（Gate 2）。

精确构造由流 A 与流 B 组成的最小并发拓扑：
- contention 模式：流 A 与流 B 首选路径在卫星 1 的同一输出终端 (1, 0) 上
  发生异向指向竞争；各自拥有端口完全不冲突的备路（额外建链耗时分别为 δ 与 d）。
- share 模式：流 B 的首选路径直接复用流 A 的首选物理边 (1, 0; 2, 0)，
  在仍有并发槽位余量时共用同一次 PAT。
- handover_contention 模式：对应第 I-B 节主动切换设定。流 A 先在零建链耗时
  且端口不冲突的旧路 (0, 2; 2, 2) 上服务，并在旧路将于可控时刻失效前与新到达的
  流 B 在输出终端 (1, 0) 上发生异向竞争。
支持单次注入（repeat_interval_s=None，用于 E0/E5a 精确解析校验）与周期性
流对到达（repeat_interval_s > 0，用于连续多步 MAPPO 训练与调试）。默认几何视野
horizon_s=None（永久稳态可用），避免连续训练越过固定时刻后拓扑永久关闭。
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
        horizon_s: float | None = None,
        old_link_lifetime_s: float = 4.0,
        handover_lead_s: float = 1.0,
        repeat_interval_s: float | None = None,
    ):
        if mode not in ("contention", "share", "handover_contention"):
            raise ValueError("two_flow 场景 mode 必须是 contention、share 或 handover_contention")
        if primary_pat_s < 0 or delta_s <= 0:
            raise ValueError("primary_pat_s 必须非负，delta_s 必须为正")
        if backup_d_s is not None and backup_d_s <= 0:
            raise ValueError("backup_d_s 若给定则必须为正")
        if horizon_s is not None and math.isfinite(horizon_s):
            if horizon_s <= 0:
                raise ValueError("有限 horizon_s 必须为正")
            self.horizon_s: float | None = float(horizon_s)
        else:
            # 无限几何视野：常驻边在全部物理时间上保持稳态可用，适配连续 rollout 训练。
            self.horizon_s = None
        if old_link_lifetime_s <= 0 or handover_lead_s < 0:
            raise ValueError("old_link_lifetime_s 必须为正，handover_lead_s 必须非负")
        if repeat_interval_s is not None and repeat_interval_s <= 0:
            raise ValueError("repeat_interval_s 若给定则必须为正")

        self.mode = mode
        self.old_link_lifetime_s = float(old_link_lifetime_s)
        self.handover_lead_s = float(handover_lead_s)
        self.repeat_interval_s = float(repeat_interval_s) if repeat_interval_s is not None else None
        self._old_window_s = self.handover_lead_s + self.old_link_lifetime_s
        if (
            self.mode == "handover_contention"
            and self.repeat_interval_s is not None
            and self._old_window_s >= self.repeat_interval_s
        ):
            raise ValueError("周期模式下 handover_lead_s + old_link_lifetime_s 必须严格小于 repeat_interval_s")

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
        self._old_edge: Edge | None = None
        if mode in ("contention", "handover_contention"):
            e_b_prim = Edge(1, 0, 4, 0)  # 与 e_a_prim 争用同一终端 (1, 0)
            self._pat_map[e_b_prim] = float(primary_pat_s)
        else:
            e_b_tail = Edge(2, 2, 4, 0)  # 经共享边 (1,0; 2,0) 后转至 4
            self._pat_map[e_b_tail] = 0.0

        if mode == "handover_contention":
            # 与其它候选路径端口完全正交的旧服务直连边，用于承载第 I-B 节的在服旧路。
            self._old_edge = Edge(0, 2, 2, 2)
            self._pat_map[self._old_edge] = 0.0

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

    def _old_edge_remaining(self, time: float) -> float:
        """返回 handover_contention 模式下旧路在当前时刻的剩余几何可用时长。"""
        if time < -1e-12:
            return 0.0
        if self.repeat_interval_s is None:
            return max(0.0, self._old_window_s - time) if time < self._old_window_s - 1e-12 else 0.0
        step = self.repeat_interval_s
        slot = max(0, math.floor(time / step + 1e-12))
        local_t = time - slot * step
        if -1e-12 <= local_t < self._old_window_s - 1e-12:
            return max(0.0, self._old_window_s - local_t)
        return 0.0

    def available(self, edge: Edge, time: float) -> bool:
        if edge not in self._pat_map:
            return False
        if self.horizon_s is not None and time >= self.horizon_s - 1e-12:
            return False
        if self._old_edge is not None and edge == self._old_edge:
            return self._old_edge_remaining(time) > 0.0
        return True

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        if not self.available(edge, time):
            return 0.0
        rem = horizon
        if self.horizon_s is not None:
            rem = min(rem, max(0.0, self.horizon_s - time))
        if self._old_edge is not None and edge == self._old_edge:
            rem = min(rem, self._old_edge_remaining(time))
        return max(0.0, rem)

    def distance(self, edge: Edge, time: float) -> float:
        return 300_000.0

    def next_event(self, time: float) -> float:
        candidates = [time + 10.0]
        if self.horizon_s is not None and self.horizon_s > time + 1e-12:
            candidates.append(self.horizon_s)
        if self._old_edge is not None:
            if self.repeat_interval_s is None:
                if self._old_window_s > time + 1e-12:
                    candidates.append(self._old_window_s)
            else:
                step = self.repeat_interval_s
                slot = max(0, math.floor(time / step + 1e-12))
                for k in (slot, slot + 1):
                    off_t = k * step + self._old_window_s
                    on_t = k * step
                    if off_t > time + 1e-12:
                        candidates.append(off_t)
                    if on_t > time + 1e-12:
                        candidates.append(on_t)
        return min(candidates)

    def phase(self, time: float) -> float:
        return 0.0

    def pat_duration(self, edge: Edge, default: float) -> float:
        return self._pat_map[edge]

    def angular_rate_rad_s(self, edge: Edge, time: float) -> float:
        return 0.0


class RepeatingTwoFlowTraffic:
    """按固定间隔生成配对 (流 A, 流 B) 并发或错峰请求的外生业务发生器。"""

    def __init__(
        self,
        *,
        flow_a_data: float,
        flow_b_data: float = 2.0,
        rate_bps: float = 1.0,
        repeat_interval_s: float | None = 15.0,
        flow_b_delay_s: float = 0.0,
    ):
        if flow_b_delay_s < 0:
            raise ValueError("flow_b_delay_s 必须非负")
        self.flow_a_data = float(flow_a_data)
        self.flow_b_data = float(flow_b_data)
        self.rate_bps = float(rate_bps)
        self.repeat_interval_s = repeat_interval_s
        self.flow_b_delay_s = float(flow_b_delay_s)
        self._next_id = 0
        self._emitted_a_slots: set[int] = set()
        self._emitted_b_slots: set[int] = set()

    def reset(self, seed: int | None = None) -> None:
        self._next_id = 0
        self._emitted_a_slots.clear()
        self._emitted_b_slots.clear()

    def _slots_in_range(self, start: float, end: float, offset: float = 0.0) -> list[int]:
        if self.repeat_interval_s is None:
            return [0] if start <= offset < end else []
        step = self.repeat_interval_s
        first_slot = max(0, math.ceil((start - offset - 1e-12) / step))
        last_slot = math.floor((end - offset - 1e-12) / step)
        return list(range(first_slot, last_slot + 1))

    def arrivals(self, start: float, end: float) -> list[Flow]:
        if end <= start:
            return []
        result: list[Flow] = []
        if self.flow_b_delay_s == 0.0:
            # 同刻到达：保持成对连续分配编号 (fid_a, fid_b) = (2*k, 2*k+1)。
            for slot in self._slots_in_range(start, end):
                if slot in self._emitted_a_slots:
                    continue
                t = 0.0 if self.repeat_interval_s is None else slot * self.repeat_interval_s
                if not (start <= t < end):
                    continue
                self._emitted_a_slots.add(slot)
                self._emitted_b_slots.add(slot)
                fid_a = self._next_id
                fid_b = self._next_id + 1
                self._next_id += 2
                result.append(Flow(fid_a, 0, 2, t, self.flow_a_data, self.flow_a_data, self.rate_bps))
                result.append(Flow(fid_b, 3, 4, t, self.flow_b_data, self.flow_b_data, self.rate_bps))
            return result

        # 错峰到达（用于主动切换场景）：分别检查流 A 与延后到达流 B 是否落入 [start, end)。
        events: list[tuple[float, int, int, float]] = []
        for slot in self._slots_in_range(start, end, 0.0):
            if slot in self._emitted_a_slots:
                continue
            t_a = 0.0 if self.repeat_interval_s is None else slot * self.repeat_interval_s
            if start <= t_a < end:
                self._emitted_a_slots.add(slot)
                events.append((t_a, 0, 2, self.flow_a_data))
        for slot in self._slots_in_range(start, end, self.flow_b_delay_s):
            if slot in self._emitted_b_slots:
                continue
            t_b = (0.0 if self.repeat_interval_s is None else slot * self.repeat_interval_s) + self.flow_b_delay_s
            if start <= t_b < end:
                self._emitted_b_slots.add(slot)
                events.append((t_b, 3, 4, self.flow_b_data))
        events.sort(key=lambda item: (item[0], item[1]))
        for t, src, dst, data in events:
            fid = self._next_id
            self._next_id += 1
            result.append(Flow(fid, src, dst, t, data, data, self.rate_bps))
        return result


def make_two_flow_contention_scenario(seed: int = 7, parameters: dict | None = None):
    """构造两流异向竞争 / 同边共享 / 主动切换验收场景，返回与小星座场景兼容的四元组。"""
    params = dict(parameters or {})
    params.pop("kind", None)
    # 兼容从 checkpoint / resolved.json 往返重建场景：先拆出派生诊断字段，待重算后做一致性核验。
    derived_interruption = params.pop("handover_interruption_s", None)
    derived_effective_q = params.pop("effective_hold_q_s", None)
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
        "old_link_lifetime_s",
        "handover_lead_s",
    }
    if set(params) - allowed:
        raise ValueError(f"未知 two_flow 场景参数：{sorted(set(params) - allowed)}")

    mode = params.get("mode", "contention")
    if mode != "handover_contention" and (
        derived_interruption is not None or derived_effective_q is not None
    ):
        raise ValueError("仅 handover_contention 模式允许包含 handover_interruption_s / effective_hold_q_s")
    primary_pat_s = float(params.get("primary_pat_s", 2.0))
    delta_s = float(params.get("delta_s", 2.0))
    hold_q_s = float(params.get("hold_q_s", 6.0))
    backup_d_s = params.get("backup_d_s", 5.0)
    backup_d_s = float(backup_d_s) if backup_d_s is not None else None
    raw_horizon = params.get("horizon_s", None)
    horizon_s = float(raw_horizon) if raw_horizon is not None else None
    channel_slots = int(params.get("channel_slots", 4))
    repeat_interval_s = params.get("repeat_interval_s", 15.0)
    repeat_interval_s = float(repeat_interval_s) if repeat_interval_s is not None else None
    flow_b_data = float(params.get("flow_b_data", 2.0))
    old_link_lifetime_s = float(params.get("old_link_lifetime_s", 4.0))
    handover_lead_s = float(params.get("handover_lead_s", 1.0))

    if hold_q_s <= primary_pat_s:
        raise ValueError("hold_q_s 必须严格大于 primary_pat_s，以确保 A 切入新主路后仍有正剩余数据")

    if mode == "handover_contention":
        # 保持流 A 总业务量仅由 handover_lead_s 与 hold_q_s 决定，不随旧路寿命缩放：
        # t=0 接入零建链旧路，t=handover_lead_s 时 B 到达且 A 剩余需传数据精确为 hold_q_s；
        # 若 old_link_lifetime_s >= primary_pat_s 则为无缝 MBB 切换，关键端口实占精确等于 hold_q_s；
        # 若 old_link_lifetime_s < primary_pat_s 则存在 handover_interruption_s 秒断链空窗，
        # 因新主路端口从 B 到达时刻起已被预留，实际端口持有时间为 effective_hold_q_s = hold_q_s + handover_interruption_s。
        flow_a_data = handover_lead_s + hold_q_s
        flow_b_delay_s = handover_lead_s
        handover_interruption_s = max(0.0, primary_pat_s - old_link_lifetime_s)
        effective_hold_q_s = hold_q_s + handover_interruption_s
        if derived_interruption is not None:
            val = float(derived_interruption)
            if not math.isfinite(val) or abs(val - handover_interruption_s) > 1e-9:
                raise ValueError(
                    f"handover_interruption_s ({derived_interruption}) 与场景参数重算值 ({handover_interruption_s}) 不一致"
                )
        if derived_effective_q is not None:
            val = float(derived_effective_q)
            if not math.isfinite(val) or abs(val - effective_hold_q_s) > 1e-9:
                raise ValueError(
                    f"effective_hold_q_s ({derived_effective_q}) 与场景参数重算值 ({effective_hold_q_s}) 不一致"
                )
    else:
        # 严格校验并反解数据量：流 A 占用端口 (1, 0) 总时长 q = primary_pat_s + flow_a_data / 1.0。
        flow_a_data = hold_q_s - primary_pat_s
        flow_b_delay_s = 0.0
        handover_interruption_s = 0.0
        effective_hold_q_s = hold_q_s

    geometry = TwoFlowGeometry(
        mode=mode,
        primary_pat_s=primary_pat_s,
        delta_s=delta_s,
        backup_d_s=backup_d_s,
        horizon_s=horizon_s,
        old_link_lifetime_s=old_link_lifetime_s,
        handover_lead_s=handover_lead_s,
        repeat_interval_s=repeat_interval_s,
    )
    traffic = RepeatingTwoFlowTraffic(
        flow_a_data=flow_a_data,
        flow_b_data=flow_b_data,
        rate_bps=1.0,
        repeat_interval_s=repeat_interval_s,
        flow_b_delay_s=flow_b_delay_s,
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
    if mode == "handover_contention":
        resolved["old_link_lifetime_s"] = old_link_lifetime_s
        resolved["handover_lead_s"] = handover_lead_s
        resolved["handover_interruption_s"] = handover_interruption_s
        resolved["effective_hold_q_s"] = effective_hold_q_s
    return env_config, geometry, traffic, resolved
