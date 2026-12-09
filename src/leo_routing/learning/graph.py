"""将同一决策快照转换为论文 v12 四层结构化异构拓扑信息图。

显式构建业务流、候选绑定路径、物理边与激光终端四类实体张量及其关联索引；
仅读取当前状态与（开启前瞻时的）可预测星历窗口，不读取未来业务到达。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch

from leo_routing.core.candidates import path_readiness_features
from leo_routing.core.models import Action, LinkStatus, Snapshot


HETERO_FLOW_DIM = 15
"""异构图业务流节点特征维度 `x_f`（共 15 维）。

- `[0]` 剩余待传数据比例 `remaining_data / total_data`
- `[1]` 标称速率缩放对数 `log1p(rate) / 20.0`
- `[2]` 理想剩余传输时长对数 `log1p(remaining_data / rate)`
- `[3]` 已在网逗留时长对数 `log1p(time - arrival_time)`
- `[4]` 初次等待状态标志（当前无 `service_path` 且未曾服务，0/1）
- `[5]` 在传服务状态标志（当前存在 `service_path`，0/1）
- `[6]` 中断等待状态标志（当前无 `service_path` 但曾服务，0/1）
- `[7]` 存在在建目标路径标志（`target_path is not None`，0/1）
- `[8]` 源节点当前可用物理边占比 `avail_edges / total_edges`
- `[9]` 宿节点当前可用物理边占比 `avail_edges / total_edges`
- `[10]` 在服路径 `service_path` 最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；无 `service_path` 或关闭 `use_lookahead` 时为 `0.0`）
- `[11]` 在建目标路径 `target_path` 最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；无 `target_path` 或关闭 `use_lookahead` 时为 `0.0`）
- `[12]` 在建目标路径 `target_path` 可见窗口内联合就绪概率（无 `target_path` 或关闭 `use_lookahead` 时为 `0.0`）
- `[13]` 在建目标路径 `target_path` 窗口内全跳成功条件下的期望就绪时长对数 `log1p(expected_ready_s)`（无 `target_path` 时为 `0.0`）
- `[14]` 在建目标路径 `target_path` 窗口内全跳成功条件下的就绪时长 P90 分位数对数 `log1p(p90_ready_s)`（无 `target_path` 时为 `0.0`）
"""

HETERO_PATH_DIM = 14
"""异构图候选路径节点特征维度 `x_{fP}`（共 14 维）。

- `[0]` 路径跳数归一化 `hops / 10.0`
- `[1]` 路径总物理距离归一化 `dist_sum / 1e7`（单位 `10^7 m`）
- `[2]` 端到端总时延（传播时延 + 逐跳 OEO 中继处理时延，单位 `s`）
- `[3]` 路径中 `ACTIVE` 状态链路占比
- `[4]` 路径中 `PAT` 状态链路占比
- `[5]` 路径中 `OFF` 状态链路占比
- `[6]` 路径瓶颈边最小剩余并发槽位占比
- `[7]` 可见窗口内整条路径联合就绪概率（关闭 `use_lookahead` 时为 `0.0`）
- `[8]` 窗口内全跳成功条件下的期望就绪时长对数 `log1p(expected_ready_s)`
- `[9]` 窗口内全跳成功条件下的就绪时长 P90 分位数对数 `log1p(p90_ready_s)`
- `[10]` 路径瓶颈最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；关闭 `use_lookahead` 时为 `0.0`）
- `[11]` 整条路径是否已全部处于 `ACTIVE` 状态（即刻可传，0/1）
- `[12]` 是否与当前 `service_path` 共享至少一条物理边（0/1）
- `[13]` 是否与当前 `target_path` 共享至少一条物理边（0/1）
"""

HETERO_EDGE_DIM = 14
"""异构图物理边节点特征维度 `x_e`（共 14 维）。

- `[0]` `OFF` 状态独热标志（0/1）
- `[1]` `PAT` 状态独热标志（0/1）
- `[2]` `ACTIVE` 状态独热标志（0/1）
- `[3]` `PAT` 已耗时对数 `log1p(elapsed)`（非 `PAT` 状态时为 `0.0`）
- `[4]` 剩余 `PAT` 时长按 `horizon` 归一化（截断至 `10.0`）
- `[5]` 一轮扫描捕获成功概率（无 FOU 描述符时默认为 `1.0`）
- `[6]` 物理边空间距离归一化 `distance_m / 1e7`（单位 `10^7 m`）
- `[7]` 视线相对角速度对数 `log1p(omega * 1000.0)`
- `[8]` 在传服务流占用槽位占比 `active_slots / channel_slots`
- `[9]` 计入预留的总占用槽位占比 `occupied_slots / channel_slots`
- `[10]` 剩余可用并发槽位占比 `max(0, channel_slots - occupied_slots) / channel_slots`
- `[11]` 未来连续可见寿命按 `horizon` 归一化（截断至 `1.0`；关闭 `use_lookahead` 时为 `0.0`）
- `[12]` 当前时刻几何可用标志（0/1）
- `[13]` 星地链路（GSL）标志（任一端点为地面站时为 `1.0`）
"""

HETERO_TERMINAL_DIM = 5
"""异构图激光终端节点特征维度 `x_t`（共 5 维）。

- `[0]` 终端是否被非 `OFF`（`PAT`/`ACTIVE`）链路占用（0/1）
- `[1]` 所属节点是否为地面站（0/1）
- `[2]` 是否为卫星对地星地链路（GSL）专用终端（存在地面站时卫星 4 号终端，0/1）
- `[3]` 终端槽位编号周期正弦编码 `sin(2π * k / 8)`
- `[4]` 终端槽位编号周期余弦编码 `cos(2π * k / 8)`
"""

HETERO_PATH_EDGE_DIM = 4
"""异构图路径—物理边关联边特征维度 `x_{fP,e}`（共 4 维）。

- `[0]` 该边在路径中的起始相对位置 `hop_pos / hops`
- `[1]` 该边在路径中的结束相对位置 `(hop_pos + 1) / hops`
- `[2]` 单跳权重倒数 `1.0 / hops`
- `[3]` 是否为路径首跳或尾跳的端跳标志（0/1）
"""

HETERO_GLOBAL_DIM = 10
"""异构图全局上下文与拥塞规模特征维度（共 10 维）。

- `[0]` 主周期相位正弦编码 `sin(2π * phase)`
- `[1]` 主周期相位余弦编码 `cos(2π * phase)`
- `[2]` 预测窗口时长对数 `log1p(horizon)`
- `[3]` 第 1 外生相位正弦编码（缺省相位为 `0.0`）
- `[4]` 第 1 外生相位余弦编码
- `[5]` 第 2 外生相位正弦编码（缺省相位为 `0.0`）
- `[6]` 第 2 外生相位余弦编码
- `[7]` 在网活跃流总数对数 `log1p(|F_n|)`
- `[8]` 初次等待流数量对数 `log1p(W(t_n))`
- `[9]` 中断等待流数量对数 `log1p(O(t_n))`
"""


@dataclass
class HeteroGraphInput:
    """对齐论文 v12 第 IV-B–D 节的四层结构化异构图输入。

    显式分离流、候选绑定路径、物理边与激光终端四类实体张量，以及
    “路径—物理边”、“流—物理边去重需求”、“物理边—终端”结构化索引，
    供 R3 双通路消息传递与 R2 无关系注意力编码器直接消费。
    """

    flow_features: torch.Tensor
    """业务流节点特征矩阵 `x_f`，形状 `(N_flow, 15)`。

    - `[0]` 剩余待传数据比例 `remaining_data / total_data`
    - `[1]` 标称速率缩放对数 `log1p(rate) / 20.0`
    - `[2]` 理想剩余传输时长对数 `log1p(remaining_data / rate)`
    - `[3]` 已在网逗留时长对数 `log1p(time - arrival_time)`
    - `[4]` 初次等待状态标志（当前无 `service_path` 且未曾服务，0/1）
    - `[5]` 在传服务状态标志（当前存在 `service_path`，0/1）
    - `[6]` 中断等待状态标志（当前无 `service_path` 但曾服务，0/1）
    - `[7]` 存在在建目标路径标志（`target_path is not None`，0/1）
    - `[8]` 源节点当前可用物理边占比 `avail_edges / total_edges`
    - `[9]` 宿节点当前可用物理边占比 `avail_edges / total_edges`
    - `[10]` 在服路径 `service_path` 最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；无 `service_path` 或关闭 `use_lookahead` 时为 `0.0`）
    - `[11]` 在建目标路径 `target_path` 最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；无 `target_path` 或关闭 `use_lookahead` 时为 `0.0`）
    - `[12]` 在建目标路径 `target_path` 可见窗口内联合就绪概率（无 `target_path` 或关闭 `use_lookahead` 时为 `0.0`）
    - `[13]` 在建目标路径 `target_path` 窗口内全跳成功条件下的期望就绪时长对数 `log1p(expected_ready_s)`（无 `target_path` 时为 `0.0`）
    - `[14]` 在建目标路径 `target_path` 窗口内全跳成功条件下的就绪时长 P90 分位数对数 `log1p(p90_ready_s)`（无 `target_path` 时为 `0.0`）
    """
    path_features: torch.Tensor
    """候选绑定路径节点特征矩阵 `x_{fP}`，形状 `(N_path, 14)`。

    - `[0]` 路径跳数归一化 `hops / 10.0`
    - `[1]` 路径总物理距离归一化 `dist_sum / 1e7`（单位 `10^7 m`）
    - `[2]` 端到端总时延（传播时延 + 逐跳 OEO 中继处理时延，单位 `s`）
    - `[3]` 路径中 `ACTIVE` 状态链路占比
    - `[4]` 路径中 `PAT` 状态链路占比
    - `[5]` 路径中 `OFF` 状态链路占比
    - `[6]` 路径瓶颈边最小剩余并发槽位占比
    - `[7]` 可见窗口内整条路径联合就绪概率（关闭 `use_lookahead` 时为 `0.0`）
    - `[8]` 窗口内全跳成功条件下的期望就绪时长对数 `log1p(expected_ready_s)`
    - `[9]` 窗口内全跳成功条件下的就绪时长 P90 分位数对数 `log1p(p90_ready_s)`
    - `[10]` 路径瓶颈最短剩余几何寿命按 `horizon` 归一化（截断至 `1.0`；关闭 `use_lookahead` 时为 `0.0`）
    - `[11]` 整条路径是否已全部处于 `ACTIVE` 状态（即刻可传，0/1）
    - `[12]` 是否与当前 `service_path` 共享至少一条物理边（0/1）
    - `[13]` 是否与当前 `target_path` 共享至少一条物理边（0/1）
    """
    edge_features: torch.Tensor
    """物理边节点特征矩阵 `x_e`，形状 `(N_edge, 14)`。

    - `[0]` `OFF` 状态独热标志（0/1）
    - `[1]` `PAT` 状态独热标志（0/1）
    - `[2]` `ACTIVE` 状态独热标志（0/1）
    - `[3]` `PAT` 已耗时对数 `log1p(elapsed)`（非 `PAT` 状态时为 `0.0`）
    - `[4]` 剩余 `PAT` 时长按 `horizon` 归一化（截断至 `10.0`）
    - `[5]` 一轮扫描捕获成功概率（无 FOU 描述符时默认为 `1.0`）
    - `[6]` 物理边空间距离归一化 `distance_m / 1e7`（单位 `10^7 m`）
    - `[7]` 视线相对角速度对数 `log1p(omega * 1000.0)`
    - `[8]` 在传服务流占用槽位占比 `active_slots / channel_slots`
    - `[9]` 计入预留的总占用槽位占比 `occupied_slots / channel_slots`
    - `[10]` 剩余可用并发槽位占比 `max(0, channel_slots - occupied_slots) / channel_slots`
    - `[11]` 未来连续可见寿命按 `horizon` 归一化（截断至 `1.0`；关闭 `use_lookahead` 时为 `0.0`）
    - `[12]` 当前时刻几何可用标志（0/1）
    - `[13]` 星地链路（GSL）标志（任一端点为地面站时为 `1.0`）
    """
    terminal_features: torch.Tensor
    """激光终端节点特征矩阵 `x_t`，形状 `(N_term, 5)`。

    - `[0]` 终端是否被非 `OFF`（`PAT`/`ACTIVE`）链路占用（0/1）
    - `[1]` 所属节点是否为地面站（0/1）
    - `[2]` 是否为卫星对地星地链路（GSL）专用终端（存在地面站时卫星 4 号终端，0/1）
    - `[3]` 终端槽位编号周期正弦编码 `sin(2π * k / 8)`
    - `[4]` 终端槽位编号周期余弦编码 `cos(2π * k / 8)`
    """
    global_features: torch.Tensor
    """全局上下文与拥塞规模特征向量，形状 `(10,)`。

    - `[0]` 主周期相位正弦编码 `sin(2π * phase)`
    - `[1]` 主周期相位余弦编码 `cos(2π * phase)`
    - `[2]` 预测窗口时长对数 `log1p(horizon)`
    - `[3]` 第 1 外生相位正弦编码（缺省相位为 `0.0`）
    - `[4]` 第 1 外生相位余弦编码
    - `[5]` 第 2 外生相位正弦编码（缺省相位为 `0.0`）
    - `[6]` 第 2 外生相位余弦编码
    - `[7]` 在网活跃流总数对数 `log1p(|F_n|)`
    - `[8]` 初次等待流数量对数 `log1p(W(t_n))`
    - `[9]` 中断等待流数量对数 `log1p(O(t_n))`
    """
    flow_ids: tuple[int, ...]
    """按流节点顺序排列的原始流 ID 元组，长度 `N_flow`。"""
    actions: tuple[tuple[Action, ...], ...]
    """每条流的可选动作列表（`KEEP`、[可选 `CANCEL`]、`ROUTE(path)...`）。"""
    path_owner_flow: torch.Tensor
    """候选路径所属流索引，形状 `(N_path,)`，取值范围 `[0, N_flow)`。"""
    path_action_slot: torch.Tensor
    """候选路径在所属流 `actions` 中的动作槽位索引，形状 `(N_path,)`。"""
    pe_path_idx: torch.Tensor
    """路径—物理边关联表的路径节点索引，形状 `(N_pe,)`。"""
    pe_edge_idx: torch.Tensor
    """路径—物理边关联表的物理边节点索引，形状 `(N_pe,)`。"""
    pe_demand_idx: torch.Tensor
    """路径—物理边关联表对应的去重 `(flow, edge)` 需求索引，形状 `(N_pe,)`。"""
    pe_features: torch.Tensor
    """路径—物理边关联特征矩阵 `x_{fP,e}`，形状 `(N_pe, 4)`。

    - `[0]` 该边在路径中的起始相对位置 `hop_pos / hops`
    - `[1]` 该边在路径中的结束相对位置 `(hop_pos + 1) / hops`
    - `[2]` 单跳权重倒数 `1.0 / hops`
    - `[3]` 是否为路径首跳或尾跳的端跳标志（0/1）
    """
    demand_flow_idx: torch.Tensor
    """去重 `(flow, edge)` 需求表的流索引，形状 `(N_demand,)`。"""
    demand_edge_idx: torch.Tensor
    """去重 `(flow, edge)` 需求表的物理边索引，形状 `(N_demand,)`。"""
    edge_terminal_idx: torch.Tensor
    """物理边两端的激光终端索引对 `[t0, t1]`，形状 `(N_edge, 2)`。"""
    flow_counts: tuple[int, int, int]
    """拥塞规模三元组 `(在网总流数, 初次等待流数, 中断等待流数)`。"""
    has_cancel: tuple[bool, ...]
    """各流当前是否具备 `CANCEL` 动作槽位的布尔标志元组，长度 `N_flow`。"""
    port_competitor_counts: torch.Tensor | None = None
    """可选静态缓存：每个 `(flow, edge)` 需求的独立异向端口竞争流数 `n^port`，形状 `(N_demand, 1)`。"""
    ft_inv_idx: torch.Tensor | None = None
    """可选静态缓存：按需求两端 `(t0, t1)` 存储的 `(flow, terminal)` 稀疏组逆索引，形状 `(N_demand, 2)`。"""
    num_ft_groups: int | None = None
    """可选静态缓存：唯一 `(flow, terminal)` 稀疏分组总数，与 `ft_inv_idx` 配对使用。"""
    is_local_actor_graph: bool = False
    """标记当前异构图是否已按目标流裁剪为 R3 数学等价局部依赖子图，避免下游重复提取。"""


def compute_endpoint_avail_ratios(snapshot: Snapshot) -> dict[int, float]:
    """为当前快照的全部活跃流源/宿节点一次性预计算可用物理边比例。

    在轮内逐流顺序决策期间，几何可用集合 snapshot.available 保持恒定，
    因此每轮首部计算一次即可被本轮全部流复用，避免千星场景下每流重扫全网万边。
    """
    active_endpoints = {
        n for f in snapshot.flows.values() for n in (f.source, f.destination)
    }
    if not active_endpoints:
        return {}
    node_total: dict[int, int] = {}
    node_avail: dict[int, int] = {}
    for e in snapshot.links:
        if e.i in active_endpoints or e.j in active_endpoints:
            avail = bool(snapshot.available.get(e, False))
            for n in (e.i, e.j):
                if n in active_endpoints:
                    node_total[n] = node_total.get(n, 0) + 1
                    if avail:
                        node_avail[n] = node_avail.get(n, 0) + 1
    return {
        n: node_avail.get(n, 0) / max(1, node_total.get(n, 1))
        for n in active_endpoints
    }


# 路径特征和单跳 CDF 共用调用方传入的轮内缓存。独立键避免与路径签名冲突。
_CDF_EVALUATORS = object()


def _cached_path_readiness(
    snapshot: Snapshot,
    path: tuple,
    *,
    use_lookahead: bool,
    readiness_cache: dict | None,
) -> dict[str, float]:
    """在同一决策快照时刻内，按路径与逐跳 PAT 状态缓存 FOU-PAT 就绪特征，避免重复数值积分。"""
    if readiness_cache is None or not path:
        return path_readiness_features(snapshot, path, use_lookahead=use_lookahead)
    state_sig = tuple(
        (
            st.status,
            snapshot.pat_elapsed_s.get(e, 0.0) if st.status == LinkStatus.PAT else 0.0,
            (
                st.remaining_pat
                if (st.status == LinkStatus.PAT and snapshot.pat_descriptors.get(e) is None)
                else 0.0
            ),
        )
        for e in path
        for st in (snapshot.links[e],)
    )
    key = (snapshot.time, snapshot.horizon, use_lookahead, path, state_sig)
    cached = readiness_cache.get(key)
    if cached is None:
        cached = path_readiness_features(
            snapshot,
            path,
            use_lookahead=use_lookahead,
            cdf_evaluators=readiness_cache.setdefault(_CDF_EVALUATORS, {}),
        )
        readiness_cache[key] = cached
    return cached


class RoundGraphCache:
    """同一决策事件内复用特征行和轮首关联表，每个事件单独创建。"""

    def __init__(self, snapshot: Snapshot):
        self.edge_rows = {}
        self.flow_rows = {}
        self.path_rows = {}
        self.paths_by_edge = defaultdict(set)
        self.targets_by_edge = defaultdict(set)
        self.base = None
        self.base_edges = ()
        self.acted = set()
        # 增量张量缓存：在首次构建轮首图后保留不可变基线映射与工作张量，仅重算受影响脏行
        self.base_edge_to_idx: dict = {}
        self.base_terminals: tuple = ()
        self.base_term_to_idx: dict = {}
        self.base_flow_to_idx: dict[int, int] = {}
        self.base_path_keys: list[tuple[int, tuple]] = []
        self.base_path_to_idx: dict[tuple[int, tuple], int] = {}
        self.base_ep_ratios: dict[int, float] | None = None
        self.base_allow_cancel: bool = True
        self.base_use_lookahead: bool = True
        self.base_compact_edges: bool = False
        self.cur_flow_features: torch.Tensor | None = None
        self.cur_path_features: torch.Tensor | None = None
        self.cur_edge_features: torch.Tensor | None = None
        self.cur_terminal_features: torch.Tensor | None = None
        self.cur_has_cancel: list[bool] = []
        self.cur_actions: list[tuple[Action, ...]] = []
        self.dirty_flows: set[int] = set()
        self.dirty_edges: set = set()
        self.dirty_paths: set[tuple[int, tuple]] = set()
        self.dirty_terminals: set[tuple[int, int]] = set()
        self.topology_overflow: bool = False
        self._pending_mask: torch.Tensor | None = None
        self._demand_terminals: torch.Tensor | None = None
        for fid, flow in snapshot.flows.items():
            for edge in flow.target_path or ():
                self.targets_by_edge[edge].add(fid)

    def advance(self, before: Snapshot, after: Snapshot, fid: int):
        """轮内预演只改动该流新旧引用上的资源，其他流的路径行可直接复用。"""
        self.acted.add(fid)
        f_idx = self.base_flow_to_idx.get(fid)
        if f_idx is not None and self._pending_mask is not None:
            self._pending_mask[f_idx] = False
        old, new = before.flows[fid], after.flows[fid]
        if before is after:
            return
        self.flow_rows.pop(fid, None)
        self.dirty_flows.add(fid)
        for edge in new.target_path or ():
            self.targets_by_edge[edge].add(fid)
        edges = set(old.service_path or ()).union(old.target_path or (),
                                                 new.service_path or (), new.target_path or ())
        for edge in edges:
            if (before.links[edge] == after.links[edge]
                    and before.occupied_slots.get(edge) == after.occupied_slots.get(edge)
                    and before.active_slots.get(edge) == after.active_slots.get(edge)):
                continue
            self.edge_rows.pop(edge, None)
            if self.base is not None:
                if edge not in self.base_edge_to_idx:
                    self.topology_overflow = True
                else:
                    self.dirty_edges.add(edge)
                    self.dirty_terminals.update(edge.endpoints)
            for key in self.paths_by_edge[edge]:
                self.path_rows.pop(key, None)
                if self.base is not None:
                    self.dirty_paths.add(key)
            for owner in self.targets_by_edge[edge]:
                self.flow_rows.pop(owner, None)
                if self.base is not None:
                    self.dirty_flows.add(owner)

    def relations(self, edge_to_idx):
        """从轮首图筛去已决策流的候选关联，再映射到当前紧凑图的连续编号。"""
        base = self.base
        pending = torch.tensor([fid not in self.acted for fid in base.flow_ids], dtype=torch.bool)
        paths = pending[base.path_owner_flow]
        demands = pending[base.demand_flow_idx]
        hops = paths[base.pe_path_idx]
        edge_map = torch.tensor([edge_to_idx.get(e, -1) for e in self.base_edges], dtype=torch.long)
        return dict(
            path_owner_flow=base.path_owner_flow[paths],
            path_action_slot=base.path_action_slot[paths],
            pe_path_idx=(paths.long().cumsum(0) - 1)[base.pe_path_idx[hops]],
            pe_edge_idx=edge_map[base.pe_edge_idx[hops]],
            pe_demand_idx=(demands.long().cumsum(0) - 1)[base.pe_demand_idx[hops]],
            pe_features=base.pe_features[hops],
            demand_flow_idx=base.demand_flow_idx[demands],
            demand_edge_idx=edge_map[base.demand_edge_idx[demands]],
        )

    def _sync_dirty(
        self,
        snapshot: Snapshot,
        *,
        use_lookahead: bool,
        allow_cancel: bool,
        compact_edges: bool,
        endpoint_avail_ratios: dict[int, float] | None,
        readiness_cache: dict | None,
    ) -> None:
        """同步并仅克隆重算本步前产生变化的终端、物理边、业务流与候选路径特征行。"""
        if not (self.dirty_terminals or self.dirty_edges or self.dirty_flows or self.dirty_paths):
            return
        base = self.base
        horizon = max(snapshot.horizon, 1e-6)
        channel_slots = snapshot.channel_slots if snapshot.channel_slots is not None else 4
        slot_denom = max(channel_slots, 1)

        # 1) 仅当存在脏终端时扫描在占终端并更新终端占用标志位（第 0 列）
        if self.dirty_terminals:
            if len(snapshot.links) > 500 and (compact_edges or self.base_compact_edges):
                # 优先直接复用快照内增量物理终端反查表 O(1) 判定，避免遍历全网 occupied_slots
                if snapshot.occupied_terminals is not None:
                    occ_terms = snapshot.occupied_terminals
                else:
                    occ_terms = {
                        t
                        for e in snapshot.occupied_slots
                        if e in snapshot.links and snapshot.links[e].status != LinkStatus.OFF
                        for t in e.endpoints
                    }
            else:
                occ_terms = {
                    t
                    for e, st in snapshot.links.items()
                    if st.status != LinkStatus.OFF
                    for t in e.endpoints
                }
            new_term = self.cur_terminal_features.clone()
            for t in self.dirty_terminals:
                t_idx = self.base_term_to_idx.get(t)
                if t_idx is not None:
                    new_term[t_idx, 0] = 1.0 if t in occ_terms else 0.0
            self.cur_terminal_features = new_term
            self.dirty_terminals.clear()

        # 2) 仅重算脏物理边行
        if self.dirty_edges:
            new_edge = self.cur_edge_features.clone()
            for e in self.dirty_edges:
                e_idx = self.base_edge_to_idx.get(e)
                if e_idx is None:
                    continue
                state = snapshot.links[e]
                avail = bool(snapshot.available.get(e, False))
                used = snapshot.occupied_slots.get(e, 0)
                srv = snapshot.active_slots.get(e, 0)
                desc = snapshot.pat_descriptors.get(e)
                elapsed = snapshot.pat_elapsed_s.get(e, 0.0) if state.status == LinkStatus.PAT else 0.0
                omega = max(0.0, snapshot.angular_rate_rad_s.get(e, 0.0))
                lifetime = snapshot.future_lifetime.get(e, 0.0) if use_lookahead else 0.0
                row = [
                    float(state.status == LinkStatus.OFF),
                    float(state.status == LinkStatus.PAT),
                    float(state.status == LinkStatus.ACTIVE),
                    math.log1p(elapsed),
                    min(state.remaining_pat / horizon, 10.0),
                    desc.scan_success_prob if desc is not None else 1.0,
                    snapshot.distance_m.get(e, 0.0) / 1e7,
                    math.log1p(omega * 1000.0),
                    srv / slot_denom,
                    used / slot_denom,
                    max(0, channel_slots - used) / slot_denom,
                    min(lifetime / horizon, 1.0),
                    float(avail),
                    float(e.i in snapshot.ground_nodes or e.j in snapshot.ground_nodes),
                ]
                self.edge_rows[e] = row
                new_edge[e_idx] = torch.tensor(row, dtype=torch.float32)
            self.cur_edge_features = new_edge
            self.dirty_edges.clear()

        # 3) 仅重算脏业务流特征行与动作列表
        if self.dirty_flows:
            new_flow = self.cur_flow_features.clone()
            for fid in self.dirty_flows:
                f_idx = self.base_flow_to_idx.get(fid)
                if f_idx is None:
                    continue
                flow = snapshot.flows[fid]
                if endpoint_avail_ratios is not None:
                    src_ratio = endpoint_avail_ratios.get(flow.source, 0.0)
                    dst_ratio = endpoint_avail_ratios.get(flow.destination, 0.0)
                elif self.base_ep_ratios is not None:
                    src_ratio = self.base_ep_ratios.get(flow.source, 0.0)
                    dst_ratio = self.base_ep_ratios.get(flow.destination, 0.0)
                else:
                    src_ratio = float(self.cur_flow_features[f_idx, 8])
                    dst_ratio = float(self.cur_flow_features[f_idx, 9])
                if flow.service_path and use_lookahead:
                    srv_min_life = min(snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path)
                    srv_life_norm = min(srv_min_life / horizon, 1.0)
                else:
                    srv_life_norm = 0.0
                if flow.target_path:
                    tar_readiness = _cached_path_readiness(
                        snapshot,
                        flow.target_path,
                        use_lookahead=use_lookahead,
                        readiness_cache=readiness_cache,
                    )
                    tar_life_norm = min(tar_readiness["min_lifetime_s"] / horizon, 1.0)
                    tar_ready_prob = tar_readiness["ready_prob"]
                    tar_exp_ready_log = math.log1p(tar_readiness["expected_ready_s"])
                    tar_p90_ready_log = math.log1p(tar_readiness["p90_ready_s"])
                else:
                    tar_life_norm = 0.0
                    tar_ready_prob = 0.0
                    tar_exp_ready_log = 0.0
                    tar_p90_ready_log = 0.0
                row = [
                    flow.remaining_data / flow.total_data,
                    math.log1p(flow.rate) / 20.0,
                    math.log1p(max(flow.remaining_data / flow.rate, 0.0)),
                    math.log1p(max(snapshot.time - flow.arrival_time, 0.0)),
                    float(flow.service_path is None and not flow.ever_served),
                    float(flow.service_path is not None),
                    float(flow.service_path is None and flow.ever_served),
                    float(flow.target_path is not None),
                    src_ratio,
                    dst_ratio,
                    srv_life_norm,
                    tar_life_norm,
                    tar_ready_prob,
                    tar_exp_ready_log,
                    tar_p90_ready_log,
                ]
                self.flow_rows[fid] = row
                new_flow[f_idx] = torch.tensor(row, dtype=torch.float32)

                can_cancel = bool(allow_cancel and flow.target_path is not None)
                self.cur_has_cancel[f_idx] = can_cancel
                opts: list[Action] = [Action.keep()]
                if can_cancel:
                    opts.append(Action.cancel())
                if fid not in self.acted:
                    opts.extend(a for a in base.actions[f_idx] if a.path)
                self.cur_actions[f_idx] = tuple(opts)
            self.cur_flow_features = new_flow
            self.dirty_flows.clear()

        # 4) 仅重算未决流的脏候选路径特征行
        if self.dirty_paths:
            pending_dirty = [
                (fid, path) for (fid, path) in self.dirty_paths if fid not in self.acted
            ]
            if pending_dirty:
                new_path = self.cur_path_features.clone()
                for key in pending_dirty:
                    p_idx = self.base_path_to_idx.get(key)
                    if p_idx is None:
                        continue
                    fid, path = key
                    flow = snapshot.flows[fid]
                    srv_set = set(flow.service_path or ())
                    tar_set = set(flow.target_path or ())
                    hops = len(path)
                    denom = max(hops, 1)
                    dist_sum = sum(snapshot.distance_m.get(e, 0.0) for e in path)
                    lat_s = dist_sum / snapshot.light_speed + hops * snapshot.relay_processing_s
                    readiness = _cached_path_readiness(
                        snapshot,
                        path,
                        use_lookahead=use_lookahead,
                        readiness_cache=readiness_cache,
                    )
                    min_rem_cap = min(
                        max(0, channel_slots - snapshot.occupied_slots.get(e, 0)) / slot_denom
                        for e in path
                    )
                    row = [
                        hops / 10.0,
                        dist_sum / 1e7,
                        lat_s,
                        sum(snapshot.links[e].status == LinkStatus.ACTIVE for e in path) / denom,
                        sum(snapshot.links[e].status == LinkStatus.PAT for e in path) / denom,
                        sum(snapshot.links[e].status == LinkStatus.OFF for e in path) / denom,
                        min_rem_cap,
                        readiness["ready_prob"],
                        math.log1p(readiness["expected_ready_s"]),
                        math.log1p(readiness["p90_ready_s"]),
                        min(readiness["min_lifetime_s"] / horizon, 1.0),
                        float(all(snapshot.links[e].status == LinkStatus.ACTIVE for e in path)),
                        float(any(e in srv_set for e in path)),
                        float(any(e in tar_set for e in path)),
                    ]
                    self.path_rows[key] = row
                    new_path[p_idx] = torch.tensor(row, dtype=torch.float32)
                self.cur_path_features = new_path
            self.dirty_paths.clear()

    def build_substep_graph(
        self,
        snapshot: Snapshot,
        *,
        allow_cancel: bool = True,
        use_lookahead: bool = True,
        compact_edges: bool = False,
        endpoint_avail_ratios: dict[int, float] | None = None,
        readiness_cache: dict | None = None,
    ) -> HeteroGraphInput:
        """按轮内脏标记增量更新特征张量，并以纯张量切片组装当前子步异构图。

        在千星并发下，绝大多数流选路为 KEEP（零脏行）或仅改动少量物理边与路径，
        本方法跳过全图边收集、排序与逐跳循环，并仅对有脏行的张量执行 clone 后覆写，
        保证已写入先前 FlowSample 的特征张量严格不可变。
        """
        if (
            self.base is None
            or self.topology_overflow
            or allow_cancel != self.base_allow_cancel
            or use_lookahead != self.base_use_lookahead
        ):
            return build_hetero_graph(
                snapshot,
                allow_cancel=allow_cancel,
                use_lookahead=use_lookahead,
                compact_edges=compact_edges,
                endpoint_avail_ratios=endpoint_avail_ratios,
                readiness_cache=readiness_cache,
                round_cache=self,
            )

        base = self.base
        self._sync_dirty(
            snapshot,
            use_lookahead=use_lookahead,
            allow_cancel=allow_cancel,
            compact_edges=compact_edges,
            endpoint_avail_ratios=endpoint_avail_ratios,
            readiness_cache=readiness_cache,
        )

        # 纯张量切片移除已决策流的候选路径与需求关联，直接复用基础物理边和终端张量
        pending = (
            self._pending_mask
            if self._pending_mask is not None
            else torch.tensor([fid not in self.acted for fid in base.flow_ids], dtype=torch.bool)
        )
        paths_mask = pending[base.path_owner_flow]
        demands_mask = pending[base.demand_flow_idx]
        hops_mask = paths_mask[base.pe_path_idx]
        return HeteroGraphInput(
            flow_features=self.cur_flow_features,
            path_features=self.cur_path_features[paths_mask],
            edge_features=self.cur_edge_features,
            terminal_features=self.cur_terminal_features,
            global_features=base.global_features,
            flow_ids=base.flow_ids,
            actions=tuple(self.cur_actions),
            path_owner_flow=base.path_owner_flow[paths_mask],
            path_action_slot=base.path_action_slot[paths_mask],
            pe_path_idx=(paths_mask.long().cumsum(0) - 1)[base.pe_path_idx[hops_mask]],
            pe_edge_idx=base.pe_edge_idx[hops_mask],
            pe_demand_idx=(demands_mask.long().cumsum(0) - 1)[base.pe_demand_idx[hops_mask]],
            pe_features=base.pe_features[hops_mask],
            demand_flow_idx=base.demand_flow_idx[demands_mask],
            demand_edge_idx=base.demand_edge_idx[demands_mask],
            edge_terminal_idx=base.edge_terminal_idx,
            flow_counts=base.flow_counts,
            has_cancel=tuple(self.cur_has_cancel),
        )

    def build_local_substep_graph(
        self,
        snapshot: Snapshot,
        flow_index: int,
        *,
        allow_cancel: bool = True,
        use_lookahead: bool = True,
        compact_edges: bool = False,
        endpoint_avail_ratios: dict[int, float] | None = None,
        readiness_cache: dict | None = None,
    ) -> tuple[HeteroGraphInput, int]:
        """一步完成“未决流过滤 + 指定流 R3 局部子图直出”，跳过全图中间切片与二次提取。

        适用于确定性评估、随机训练采样、行为克隆采集与反事实采样。
        """
        if (
            self.base is None
            or self.topology_overflow
            or allow_cancel != self.base_allow_cancel
            or use_lookahead != self.base_use_lookahead
        ):
            return (
                self.build_substep_graph(
                    snapshot,
                    allow_cancel=allow_cancel,
                    use_lookahead=use_lookahead,
                    compact_edges=compact_edges,
                    endpoint_avail_ratios=endpoint_avail_ratios,
                    readiness_cache=readiness_cache,
                ),
                flow_index,
            )

        base = self.base
        self._sync_dirty(
            snapshot,
            use_lookahead=use_lookahead,
            allow_cancel=allow_cancel,
            compact_edges=compact_edges,
            endpoint_avail_ratios=endpoint_avail_ratios,
            readiness_cache=readiness_cache,
        )

        pending = (
            self._pending_mask
            if self._pending_mask is not None
            else torch.tensor([fid not in self.acted for fid in base.flow_ids], dtype=torch.bool)
        )
        d_flow = base.demand_flow_idx
        d_edge = base.demand_edge_idx
        edge_terms = base.edge_terminal_idx
        dev = d_flow.device
        num_flows = self.cur_flow_features.shape[0]
        num_edges = self.cur_edge_features.shape[0]
        num_terms = self.cur_terminal_features.shape[0]

        d_pending = pending[d_flow]
        own_d = d_pending & (d_flow == flow_index)
        p_pending = pending[base.path_owner_flow]
        if not bool(own_d.any()) and not bool((p_pending & (base.path_owner_flow == flow_index)).any()):
            local_graph = HeteroGraphInput(
                # 独立拷贝单行特征，避免跨进程打包时引用整张轮首张量底层 storage
                flow_features=self.cur_flow_features[flow_index : flow_index + 1].clone(),
                path_features=self.cur_path_features.new_zeros((0, self.cur_path_features.shape[1])),
                edge_features=self.cur_edge_features.new_zeros((0, self.cur_edge_features.shape[1])),
                terminal_features=self.cur_terminal_features.new_zeros((0, self.cur_terminal_features.shape[1])),
                global_features=base.global_features,
                flow_ids=(base.flow_ids[flow_index],),
                actions=(self.cur_actions[flow_index],),
                path_owner_flow=base.path_owner_flow.new_zeros((0,)),
                path_action_slot=base.path_action_slot.new_zeros((0,)),
                pe_path_idx=base.pe_path_idx.new_zeros((0,)),
                pe_edge_idx=base.pe_edge_idx.new_zeros((0,)),
                pe_demand_idx=base.pe_demand_idx.new_zeros((0,)),
                pe_features=base.pe_features.new_zeros((0, base.pe_features.shape[1])),
                demand_flow_idx=d_flow.new_zeros((0,)),
                demand_edge_idx=d_edge.new_zeros((0,)),
                edge_terminal_idx=edge_terms.new_zeros((0, 2)),
                flow_counts=base.flow_counts,
                has_cancel=(self.cur_has_cancel[flow_index],),
                is_local_actor_graph=True,
            )
            return local_graph, 0

        own_edges = d_edge[own_d]
        own_edge_mask = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
        own_edge_mask[own_edges] = True
        shares_resource = own_edge_mask[d_edge]
        if num_terms > 0:
            # 轮内需求两端的终端编号固定，后续流只需重新判断端口冲突与未决状态。
            if self._demand_terminals is None:
                self._demand_terminals = edge_terms.index_select(0, d_edge)
            own_term_mask = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
            own_term_mask[self._demand_terminals[own_d].flatten()] = True
            term0, term1 = self._demand_terminals.unbind(1)
            shares_resource |= own_term_mask[term0] | own_term_mask[term1]
        keep_d = d_pending & shares_resource
        demand_ids = keep_d.nonzero().flatten()
        local_d_flows = d_flow.index_select(0, demand_ids)
        local_d_edges = d_edge.index_select(0, demand_ids)

        keep_f = torch.zeros((num_flows,), dtype=torch.bool, device=dev)
        keep_f[flow_index] = True
        keep_f[local_d_flows] = True
        keep_p = p_pending & keep_f[base.path_owner_flow]
        hop_ids = keep_d[base.pe_demand_idx].nonzero().flatten()
        keep_e = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
        keep_e[local_d_edges] = True
        edge_ids = keep_e.nonzero().flatten()
        local_edge_terms = edge_terms.index_select(0, edge_ids)
        keep_t = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
        if num_terms > 0:
            keep_t[local_edge_terms.flatten()] = True

        # 一个实体集合只压缩一次索引，特征和关系切片都复用它，并保持原图的稳定顺序。
        flow_ids = keep_f.nonzero().flatten()
        path_ids = keep_p.nonzero().flatten()
        term_ids = keep_t.nonzero().flatten()
        f_map = keep_f.long().cumsum(0) - 1
        p_map = keep_p.long().cumsum(0) - 1
        e_map = keep_e.long().cumsum(0) - 1
        d_map = keep_d.long().cumsum(0) - 1
        t_map = keep_t.long().cumsum(0) - 1

        kept_f_indices = flow_ids.tolist()
        local_graph = HeteroGraphInput(
            flow_features=self.cur_flow_features.index_select(0, flow_ids),
            path_features=self.cur_path_features.index_select(0, path_ids),
            edge_features=self.cur_edge_features.index_select(0, edge_ids),
            terminal_features=self.cur_terminal_features.index_select(0, term_ids),
            global_features=base.global_features,
            flow_ids=tuple(base.flow_ids[i] for i in kept_f_indices),
            actions=tuple(self.cur_actions[i] for i in kept_f_indices),
            path_owner_flow=f_map.index_select(0, base.path_owner_flow.index_select(0, path_ids)),
            path_action_slot=base.path_action_slot.index_select(0, path_ids),
            pe_path_idx=p_map.index_select(0, base.pe_path_idx.index_select(0, hop_ids)),
            pe_edge_idx=e_map.index_select(0, base.pe_edge_idx.index_select(0, hop_ids)),
            pe_demand_idx=d_map.index_select(0, base.pe_demand_idx.index_select(0, hop_ids)),
            pe_features=base.pe_features.index_select(0, hop_ids),
            demand_flow_idx=f_map.index_select(0, local_d_flows),
            demand_edge_idx=e_map.index_select(0, local_d_edges),
            edge_terminal_idx=t_map[local_edge_terms],
            flow_counts=base.flow_counts,
            has_cancel=tuple(self.cur_has_cancel[i] for i in kept_f_indices),
            is_local_actor_graph=True,
        )
        return local_graph, int(f_map[flow_index])


def build_hetero_graph(
    snapshot: Snapshot,
    *,
    allow_cancel: bool = True,
    use_lookahead: bool = True,
    compact_edges: bool = False,
    endpoint_avail_ratios: dict[int, float] | None = None,
    readiness_cache: dict | None = None,
    round_cache: RoundGraphCache | None = None,
) -> HeteroGraphInput:
    """将当前快照构建为支持式(29)–(30)双通路消息传递的异构拓扑信息图。

    各特征张量维度总览：
    - `terminal_features (N_term, 5)`：
      `[0]` 非 OFF 占用标志、`[1]` 地面站标志、`[2]` 卫星 GSL 4 号终端标志、`[3..4]` 终端槽位 `k/8` 正余弦编码
    - `edge_features (N_edge, 14)`：
      `[0..2]` OFF/PAT/ACTIVE 独热、`[3]` `log1p(PAT已耗时)`、`[4]` 剩余 `PAT/horizon`、`[5]` 一轮捕获概率、`[6]` 距离`/1e7`、`[7]` `log1p(角速度*1000)`、`[8]` 在传槽位比、`[9]` 总占用槽位比、`[10]` 剩余槽位比、`[11]` 剩余寿命`/horizon`、`[12]` 几何可用标志、`[13]` 星地链路 GSL 标志
    - `flow_features (N_flow, 15)`：
      `[0]` 剩余数据比、`[1]` `log1p(速率)/20`、`[2]` `log1p(理想剩余传输时长)`、`[3]` `log1p(在网逗留时长)`、`[4..6]` 初次等待/在传/中断等待标志、`[7]` 存在 `target_path`、`[8]` 源点可用边比、`[9]` 宿点可用边比、`[10]` 在服路径剩余寿命`/horizon`、`[11]` 在建路径剩余寿命`/horizon`、`[12]` 在建路径联合就绪概率、`[13]` `log1p(在建路径期望就绪时长)`、`[14]` `log1p(在建路径P90就绪时长)`
    - `path_features (N_path, 14)`：
      `[0]` 跳数`/10`、`[1]` 总距离`/1e7`、`[2]` 端到端总时延、`[3..5]` ACTIVE/PAT/OFF 占比、`[6]` 瓶颈剩余槽位比、`[7]` 联合就绪概率、`[8]` `log1p(期望就绪时长)`、`[9]` `log1p(P90就绪时长)`、`[10]` 瓶颈寿命`/horizon`、`[11]` 全路 ACTIVE 标志、`[12]` 与 `service_path` 重叠、`[13]` 与 `target_path` 重叠
    - `pe_features (N_pe, 4)`：
      `[0]` 起始相对位置 `hop_pos/hops`、`[1]` 结束相对位置 `(hop_pos+1)/hops`、`[2]` 单跳权重 `1/hops`、`[3]` 首尾端跳标志
    - `global_features (10,)`：
      `[0..1]` 主周期 `sin/cos`、`[2]` `log1p(horizon)`、`[3..6]` 前 2 个外生相位 `sin/cos`、`[7]` `log1p(总流数)`、`[8]` `log1p(初次等待流数)`、`[9]` `log1p(中断等待流数)`
    """
    horizon = max(snapshot.horizon, 1e-6)
    channel_slots = snapshot.channel_slots if snapshot.channel_slots is not None else 4
    slot_denom = max(channel_slots, 1)

    # 1. 构建终端硬件节点及其物理状态特征 x_t
    # 当千星巨型图启用 compact_edges 时，仅提取活跃边/占用边/候选边涉及的局部资源子图，
    # 保证与全图 Actor 前向消息传递数学严格等价的同时将图规模压降 2 个数量级。
    occupied_terminals: set[tuple[int, int]] = set()
    node_total_edges: dict[int, int] = {}
    node_avail_edges: dict[int, int] = {}
    if compact_edges:
        # 大图（>500 边）直接按 occupied_slots 定位在占物理边，严格达到 O(|E_compact|) 复杂度；
        # 较小的单元测试快照仍扫描 snapshot.links 兼容未显式填充 occupied_slots 的合成用例。
        if len(snapshot.links) > 500:
            relevant_edges = {
                e
                for e in snapshot.occupied_slots
                if e in snapshot.links and snapshot.links[e].status != LinkStatus.OFF
            }
            if snapshot.occupied_terminals is not None:
                occupied_terminals = snapshot.occupied_terminals  # type: ignore[assignment]
            else:
                for e in relevant_edges:
                    occupied_terminals.update(e.endpoints)
        else:
            relevant_edges = {
                e
                for e, st in snapshot.links.items()
                if st.status != LinkStatus.OFF or snapshot.occupied_slots.get(e, 0) > 0
            }
            for e, st in snapshot.links.items():
                if st.status != LinkStatus.OFF:
                    occupied_terminals.update(e.endpoints)

        for f in snapshot.flows.values():
            if f.service_path:
                relevant_edges.update(f.service_path)
            if f.target_path:
                relevant_edges.update(f.target_path)
        for paths in snapshot.candidates.values():
            for p in paths:
                if p:
                    relevant_edges.update(p)

        ep_ratios = (
            endpoint_avail_ratios
            if endpoint_avail_ratios is not None
            else compute_endpoint_avail_ratios(snapshot)
        )
        sorted_links = sorted(
            (e, snapshot.links[e]) for e in relevant_edges if e in snapshot.links
        )
    else:
        ep_ratios = None
        for edge, state in snapshot.links.items():
            if state.status != LinkStatus.OFF:
                occupied_terminals.update(edge.endpoints)
        sorted_links = sorted(snapshot.links.items())

    sorted_terminals = sorted({t for e, _ in sorted_links for t in e.endpoints})
    terminal_to_idx = {t: idx for idx, t in enumerate(sorted_terminals)}
    term_rows = [
        [
            float(t in occupied_terminals),
            float(t[0] in snapshot.ground_nodes),
            float(bool(snapshot.ground_nodes) and t[0] not in snapshot.ground_nodes and t[1] == 4),
            math.sin(2.0 * math.pi * (t[1] / 8.0)),
            math.cos(2.0 * math.pi * (t[1] / 8.0)),
        ]
        for t in sorted_terminals
    ]
    terminal_features = (
        torch.tensor(term_rows, dtype=torch.float32)
        if term_rows
        else torch.zeros((0, HETERO_TERMINAL_DIM), dtype=torch.float32)
    )

    # 2. 构建物理边节点特征 x_e 与 边—终端 绑定索引
    edge_to_idx = {e: idx for idx, (e, _) in enumerate(sorted_links)}
    edge_rows: list[list[float]] = []
    edge_term_rows: list[list[int]] = []
    for e, state in sorted_links:
        avail = bool(snapshot.available.get(e, False))
        if not compact_edges:
            for n in (e.i, e.j):
                node_total_edges[n] = node_total_edges.get(n, 0) + 1
                if avail:
                    node_avail_edges[n] = node_avail_edges.get(n, 0) + 1
        row = round_cache.edge_rows.get(e) if round_cache is not None else None
        if row is None:
            used = snapshot.occupied_slots.get(e, 0)
            srv = snapshot.active_slots.get(e, 0)
            desc = snapshot.pat_descriptors.get(e)
            elapsed = snapshot.pat_elapsed_s.get(e, 0.0) if state.status == LinkStatus.PAT else 0.0
            omega = max(0.0, snapshot.angular_rate_rad_s.get(e, 0.0))
            lifetime = snapshot.future_lifetime.get(e, 0.0) if use_lookahead else 0.0
            row = [
                float(state.status == LinkStatus.OFF),
                float(state.status == LinkStatus.PAT),
                float(state.status == LinkStatus.ACTIVE),
                math.log1p(elapsed),
                min(state.remaining_pat / horizon, 10.0),
                desc.scan_success_prob if desc is not None else 1.0,
                snapshot.distance_m.get(e, 0.0) / 1e7,
                math.log1p(omega * 1000.0),
                srv / slot_denom,
                used / slot_denom,
                max(0, channel_slots - used) / slot_denom,
                min(lifetime / horizon, 1.0),
                float(avail),
                float(e.i in snapshot.ground_nodes or e.j in snapshot.ground_nodes),
            ]
            if round_cache is not None:
                round_cache.edge_rows[e] = row
        edge_rows.append(row)
        t0, t1 = e.endpoints
        edge_term_rows.append([terminal_to_idx[t0], terminal_to_idx[t1]])

    edge_features = (
        torch.tensor(edge_rows, dtype=torch.float32)
        if edge_rows
        else torch.zeros((0, HETERO_EDGE_DIM), dtype=torch.float32)
    )
    edge_terminal_idx = (
        torch.tensor(edge_term_rows, dtype=torch.long)
        if edge_term_rows
        else torch.zeros((0, 2), dtype=torch.long)
    )

    # 3. 构建业务流节点 x_f、候选路径节点 x_{fP} 与去重 (flow, edge) 需求对
    flow_ids: list[int] = []
    flow_rows: list[list[float]] = []
    action_lists: list[tuple[Action, ...]] = []
    has_cancel_list: list[bool] = []
    path_rows: list[list[float]] = []
    path_owner_flow: list[int] = []
    path_action_slot: list[int] = []
    pe_path_idx: list[int] = []
    pe_edge_idx: list[int] = []
    pe_demand_idx: list[int] = []
    pe_feat_rows: list[list[float]] = []
    demand_map: dict[tuple[int, int], int] = {}
    demand_flow_idx: list[int] = []
    demand_edge_idx: list[int] = []
    path_keys: list[tuple[int, tuple]] = []

    for f_idx, (fid, flow) in enumerate(sorted(snapshot.flows.items())):
        flow_ids.append(fid)
        row = round_cache.flow_rows.get(fid) if round_cache is not None else None
        if row is None:
            if ep_ratios is not None:
                src_ratio = ep_ratios.get(flow.source, 0.0)
                dst_ratio = ep_ratios.get(flow.destination, 0.0)
            else:
                src_ratio = node_avail_edges.get(flow.source, 0) / max(1, node_total_edges.get(flow.source, 1))
                dst_ratio = node_avail_edges.get(flow.destination, 0) / max(1, node_total_edges.get(flow.destination, 1))
            if flow.service_path and use_lookahead:
                srv_min_life = min(snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path)
                srv_life_norm = min(srv_min_life / horizon, 1.0)
            else:
                srv_life_norm = 0.0
            if flow.target_path:
                tar_readiness = _cached_path_readiness(
                    snapshot,
                    flow.target_path,
                    use_lookahead=use_lookahead,
                    readiness_cache=readiness_cache,
                )
                tar_life_norm = min(tar_readiness["min_lifetime_s"] / horizon, 1.0)
                tar_ready_prob = tar_readiness["ready_prob"]
                tar_exp_ready_log = math.log1p(tar_readiness["expected_ready_s"])
                tar_p90_ready_log = math.log1p(tar_readiness["p90_ready_s"])
            else:
                tar_life_norm = 0.0
                tar_ready_prob = 0.0
                tar_exp_ready_log = 0.0
                tar_p90_ready_log = 0.0
            row = [
                flow.remaining_data / flow.total_data,
                math.log1p(flow.rate) / 20.0,
                math.log1p(max(flow.remaining_data / flow.rate, 0.0)),
                math.log1p(max(snapshot.time - flow.arrival_time, 0.0)),
                float(flow.service_path is None and not flow.ever_served),
                float(flow.service_path is not None),
                float(flow.service_path is None and flow.ever_served),
                float(flow.target_path is not None),
                src_ratio,
                dst_ratio,
                srv_life_norm,
                tar_life_norm,
                tar_ready_prob,
                tar_exp_ready_log,
                tar_p90_ready_log,
            ]
            if round_cache is not None:
                round_cache.flow_rows[fid] = row
        flow_rows.append(row)
        options: list[Action] = [Action.keep()]
        can_cancel = bool(allow_cancel and flow.target_path is not None)
        has_cancel_list.append(can_cancel)
        if can_cancel:
            options.append(Action.cancel())

        if round_cache is not None and round_cache.base is not None:
            # 预演只改变已行动流的服务/目标路径；其他流的候选顺序和几何可见性固定。
            original = round_cache.base.actions[f_idx]
            valid_paths = () if fid in round_cache.acted else (a.path for a in original if a.path)
        else:
            unique_paths = dict.fromkeys(snapshot.candidates.get(fid, []))
            valid_paths = [
                p for p in unique_paths
                if p and all(snapshot.available.get(e, False) for e in p)
                and (p != flow.target_path and (p != flow.service_path or flow.target_path is not None))
            ]
        srv_set = set(flow.service_path or ())
        tar_set = set(flow.target_path or ())

        for path in valid_paths:
            slot = len(options)
            options.append(Action.route(path))
            p_idx = len(path_rows)
            path_owner_flow.append(f_idx)
            path_action_slot.append(slot)
            hops = len(path)
            denom = max(hops, 1)
            key = (fid, path)
            row = round_cache.path_rows.get(key) if round_cache is not None else None
            if row is None:
                dist_sum = sum(snapshot.distance_m.get(e, 0.0) for e in path)
                lat_s = dist_sum / snapshot.light_speed + hops * snapshot.relay_processing_s
                readiness = _cached_path_readiness(
                    snapshot,
                    path,
                    use_lookahead=use_lookahead,
                    readiness_cache=readiness_cache,
                )
                min_rem_cap = min(
                    max(0, channel_slots - snapshot.occupied_slots.get(e, 0)) / slot_denom
                    for e in path
                )
                row = [
                    hops / 10.0,
                    dist_sum / 1e7,
                    lat_s,
                    sum(snapshot.links[e].status == LinkStatus.ACTIVE for e in path) / denom,
                    sum(snapshot.links[e].status == LinkStatus.PAT for e in path) / denom,
                    sum(snapshot.links[e].status == LinkStatus.OFF for e in path) / denom,
                    min_rem_cap,
                    readiness["ready_prob"],
                    math.log1p(readiness["expected_ready_s"]),
                    math.log1p(readiness["p90_ready_s"]),
                    min(readiness["min_lifetime_s"] / horizon, 1.0),
                    float(all(snapshot.links[e].status == LinkStatus.ACTIVE for e in path)),
                    float(any(e in srv_set for e in path)),
                    float(any(e in tar_set for e in path)),
                ]
                if round_cache is not None:
                    round_cache.path_rows[key] = row
                    if round_cache.base is None:
                        for edge in path:
                            round_cache.paths_by_edge[edge].add(key)
            path_rows.append(row)
            if round_cache is not None and round_cache.base is None:
                path_keys.append(key)
            # 候选路径只会随已决策流退出，余下路径的逐跳关系沿用轮首表。
            if round_cache is not None and round_cache.base is not None:
                continue
            for hop_pos, e in enumerate(path):
                e_idx = edge_to_idx[e]
                key = (f_idx, e_idx)
                d_idx = demand_map.get(key)
                if d_idx is None:
                    d_idx = len(demand_flow_idx)
                    demand_map[key] = d_idx
                    demand_flow_idx.append(f_idx)
                    demand_edge_idx.append(e_idx)
                pe_path_idx.append(p_idx)
                pe_edge_idx.append(e_idx)
                pe_demand_idx.append(d_idx)
                pe_feat_rows.append([
                    hop_pos / denom,
                    (hop_pos + 1) / denom,
                    1.0 / denom,
                    float(hop_pos == 0 or hop_pos == hops - 1),
                ])

        action_lists.append(tuple(options))

    waiting = sum(f.service_path is None and not f.ever_served for f in snapshot.flows.values())
    interrupted = sum(f.service_path is None and f.ever_served for f in snapshot.flows.values())
    ph0 = snapshot.exogenous_phases[0] if len(snapshot.exogenous_phases) > 0 else 0.0
    ph1 = snapshot.exogenous_phases[1] if len(snapshot.exogenous_phases) > 1 else 0.0
    global_features = torch.tensor([
        math.sin(2.0 * math.pi * snapshot.phase),
        math.cos(2.0 * math.pi * snapshot.phase),
        math.log1p(horizon),
        math.sin(2.0 * math.pi * ph0),
        math.cos(2.0 * math.pi * ph0),
        math.sin(2.0 * math.pi * ph1),
        math.cos(2.0 * math.pi * ph1),
        math.log1p(len(flow_ids)),
        math.log1p(waiting),
        math.log1p(interrupted),
    ], dtype=torch.float32)

    if round_cache is not None and round_cache.base is not None:
        relations = round_cache.relations(edge_to_idx)
    else:
        relations = dict(
            path_owner_flow=torch.tensor(path_owner_flow, dtype=torch.long),
            path_action_slot=torch.tensor(path_action_slot, dtype=torch.long),
            pe_path_idx=torch.tensor(pe_path_idx, dtype=torch.long),
            pe_edge_idx=torch.tensor(pe_edge_idx, dtype=torch.long),
            pe_demand_idx=torch.tensor(pe_demand_idx, dtype=torch.long),
            pe_features=(
                torch.tensor(pe_feat_rows, dtype=torch.float32)
                if pe_feat_rows else torch.zeros((0, HETERO_PATH_EDGE_DIM), dtype=torch.float32)
            ),
            demand_flow_idx=torch.tensor(demand_flow_idx, dtype=torch.long),
            demand_edge_idx=torch.tensor(demand_edge_idx, dtype=torch.long),
        )
    graph = HeteroGraphInput(
        flow_features=(
            torch.tensor(flow_rows, dtype=torch.float32)
            if flow_rows else torch.zeros((0, HETERO_FLOW_DIM), dtype=torch.float32)
        ),
        path_features=(
            torch.tensor(path_rows, dtype=torch.float32)
            if path_rows else torch.zeros((0, HETERO_PATH_DIM), dtype=torch.float32)
        ),
        edge_features=edge_features,
        terminal_features=terminal_features,
        global_features=global_features,
        flow_ids=tuple(flow_ids),
        actions=tuple(action_lists),
        **relations,
        edge_terminal_idx=edge_terminal_idx,
        flow_counts=(len(flow_ids), waiting, interrupted),
        has_cancel=tuple(has_cancel_list),
    )
    if round_cache is not None and round_cache.base is None:
        round_cache.base = graph
        round_cache.base_edges = tuple(edge_to_idx)
        round_cache.base_edge_to_idx = dict(edge_to_idx)
        round_cache.base_terminals = tuple(sorted_terminals)
        round_cache.base_term_to_idx = dict(terminal_to_idx)
        round_cache.base_flow_to_idx = {fid: idx for idx, fid in enumerate(flow_ids)}
        round_cache.base_path_keys = path_keys
        round_cache.base_path_to_idx = {k: idx for idx, k in enumerate(path_keys)}
        round_cache.base_ep_ratios = ep_ratios
        round_cache.base_allow_cancel = allow_cancel
        round_cache.base_use_lookahead = use_lookahead
        round_cache.base_compact_edges = compact_edges
        round_cache.cur_flow_features = graph.flow_features
        round_cache.cur_path_features = graph.path_features
        round_cache.cur_edge_features = graph.edge_features
        round_cache.cur_terminal_features = graph.terminal_features
        round_cache.cur_has_cancel = list(graph.has_cancel)
        round_cache.cur_actions = list(graph.actions)
        round_cache._pending_mask = torch.tensor(
            [fid not in round_cache.acted for fid in flow_ids], dtype=torch.bool
        )
    return graph
