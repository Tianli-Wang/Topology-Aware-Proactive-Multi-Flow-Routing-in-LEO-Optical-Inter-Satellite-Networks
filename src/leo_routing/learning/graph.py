"""将同一决策快照转换为论文 v12 四层结构化异构拓扑信息图。

显式构建业务流、候选绑定路径、物理边与激光终端四类实体张量及其关联索引；
仅读取当前状态与（开启前瞻时的）可预测星历窗口，不读取未来业务到达。

P0-1 可观测性升级（在保留全部旧列下标与 1-hop 局部子图加速的前提下）：
1. 补齐物理边冷启动建链成本、多轮总成功概率，以及满槽/全持有者的因果预计释放时间；
2. 补齐激光终端预计清空时间与占用边槽位比例；
3. 补齐在服/在建/已行动流对物理边与终端的持有需求与释放时间（入图 `demand` 关系与 `demand_features`）；
4. 仅让物理可行（未被端口或槽位锁死）的候选路径参与流内相对代价计算与 `demand`/`pe` 消息广播，
   消除非法死路对邻居竞争感知的虚假噪声污染。
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from dataclasses import dataclass
import math
import os

import torch

from leo_routing.core.candidates import expected_reservation_s, path_readiness_features
from leo_routing.core.models import Action, Edge, Flow, LinkStatus, Path, Snapshot

try:
    from leo_routing.learning import graph_fast as _graph_fast
except ImportError:  # pragma: no cover - 无本地编译器时回退纯 Python / PyTorch 路径
    _graph_fast = None


def has_cpp_graph() -> bool:
    """返回当前运行时是否已加载 C++17 异构图切片与整轮构图加速扩展。"""
    return _graph_fast is not None


def _buf_to_tensor(buf: bytearray, rows: int, cols: int | None, dtype: torch.dtype) -> torch.Tensor:
    """将 C++ 返回的连续可写 bytearray 零拷贝封装为给定形状与 dtype 的 CPU 张量。"""
    if rows == 0:
        if cols is None:
            return torch.zeros((0,), dtype=dtype)
        return torch.zeros((0, cols), dtype=dtype)
    t = torch.frombuffer(buf, dtype=dtype)
    if cols is None:
        return t
    return t.view(rows, cols)


LEGACY_HETERO_FLOW_DIM_V1 = 10
LEGACY_HETERO_FLOW_DIM_V2 = 15
HETERO_FLOW_DIM = 20
"""异构图业务流节点特征维度 `x_f`（共 20 维；前 15 维与旧版兼容）。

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
- `[15]` 当前未决流物理可行候选路径数量占比 `|F_f| / 8.0`（已行动流或无可行候选时为 `0.0`）
- `[16]` 当前未决流最优可行候选期望就绪时长对数 `log1p(min_{P in F_f} E[ready_P])`（无可行候选或已行动流时为 `0.0`）
- `[17]` 当前流自身在服/在建资源的最大因果预计释放时长对数 `log1p(max(srv_hold_s, tar_hold_s))`
- `[18]` 当前未决流受阻候选路径的最早因果解锁等待时长对数 `log1p(min_blocked_wait_s)`（无受阻候选、已行动流或 `legacy_observability=True` 时为 `0.0`）
- `[19]` 当前未决流“等待受阻候选解锁后再路由”相对“立即走当前最优可行候选”的最大局部代价优势对数 `log1p(best_wait_advantage_s)`（无受阻候选、无可行候选、已行动流或 `legacy_observability=True` 时为 `0.0`）
"""

LEGACY_HETERO_PATH_DIM = 14
HETERO_PATH_DIM = 18
"""异构图候选路径节点特征维度 `x_{fP}`（共 18 维；前 14 维与旧版兼容）。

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
- `[14]` 当前物理可行性标志 `is_feasible`（0/1，严格对齐 `RoutingEnv` 槽位与终端互斥掩码）
- `[15]` 相对同流最优可行路径的流内边际代价差对数 `log1p(delta_cost_s)`（不可行时为 `0.0`）
- `[16]` 失去本路径后的局部绕行机会成本对数 `log1p(alt_regret_s)`（唯一可行时取受困等待代价代理，不可行时为 `0.0`）
- `[17]` 是否为该流当前唯一物理可行候选路径 `is_sole_feasible`（0/1）
"""

LEGACY_HETERO_EDGE_DIM = 14
HETERO_EDGE_DIM = 18
"""异构图物理边节点特征维度 `x_e`（共 18 维；前 14 维与旧版兼容）。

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
- `[14]` 当前状态建链期望时长对数 `log1p(hop_expected_setup_s)`（含 `OFF` 边冷启动名义/FOU 期望）
- `[15]` 重试预算内最终捕获成功概率 `hop_total_success_prob`（`ACTIVE` 为 `1.0`，`PAT` 条件于已耗时）
- `[16]` 满槽状态下最早槽位预计释放等待时长对数 `log1p(next_slot_release_s)`（未满槽或无持有流时为 `0.0`）
- `[17]` 该边所有当前持有流预计全部清空的时长对数 `log1p(all_holders_clear_s)`
"""

LEGACY_HETERO_TERMINAL_DIM = 5
HETERO_TERMINAL_DIM = 7
"""异构图激光终端节点特征维度 `x_t`（共 7 维；前 5 维与旧版兼容）。

- `[0]` 终端是否被非 `OFF`（`PAT`/`ACTIVE`）链路占用（0/1）
- `[1]` 所属节点是否为地面站（0/1）
- `[2]` 是否为卫星对地星地链路（GSL）专用终端（存在地面站时卫星 4 号终端，0/1）
- `[3]` 终端槽位编号周期正弦编码 `sin(2π * k / 8)`
- `[4]` 终端槽位编号周期余弦编码 `cos(2π * k / 8)`
- `[5]` 若终端当前被占，其占用边全部持有流预计清空时长对数 `log1p(term_clear_s)`（空闲时为 `0.0`）
- `[6]` 若终端当前被占，其占用边的并发槽位占用比 `occupied_slots / channel_slots`（空闲时为 `0.0`）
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

HETERO_DEMAND_DIM = 6
"""异构图 `(flow, edge)` 需求边特征维度 `x_d`（共 6 维）。

- `[0]` 该流当前服务路径 `service_path` 是否持有该物理边（0/1）
- `[1]` 该流当前在建目标路径 `target_path` 是否持有该物理边（0/1）
- `[2]` 该流当前是否存在至少一条物理可行候选路径经过该物理边（0/1）
- `[3]` 该流在该边上的因果预计持有释放时长对数 `log1p(flow_edge_hold_s)`（未持有时为 `0.0`）
- `[4]` 该流若被迫避开该边时的局部绕行代价增量对数 `log1p(edge_avoid_regret_s)`（无可行候选经由该边时为 `0.0`）
- `[5]` 该边是否为该流当前所有物理可行候选路径的必经瓶颈边（0/1）
"""


@dataclass
class HeteroGraphInput:
    """对齐论文 v12 第 IV-B–D 节的四层结构化异构图输入。

    显式分离流、候选绑定路径、物理边与激光终端四类实体张量，以及
    “路径—物理边”、“流—物理边去重需求”、“物理边—终端”结构化索引，
    供 R3 双通路消息传递与 R2 无关系注意力编码器直接消费。
    """

    flow_features: torch.Tensor
    """业务流节点特征矩阵 `x_f`，形状 `(N_flow, 20)`。"""
    path_features: torch.Tensor
    """候选绑定路径节点特征矩阵 `x_{fP}`，形状 `(N_path, 18)`。"""
    edge_features: torch.Tensor
    """物理边节点特征矩阵 `x_e`，形状 `(N_edge, 18)`。"""
    terminal_features: torch.Tensor
    """激光终端节点特征矩阵 `x_t`，形状 `(N_term, 7)`。"""
    global_features: torch.Tensor
    """全局上下文与拥塞规模特征向量，形状 `(10,)`。"""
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
    """路径—物理边关联特征矩阵 `x_{fP,e}`，形状 `(N_pe, 4)`。"""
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
    demand_features: torch.Tensor | None = None
    """去重 `(flow, edge)` 需求关系特征矩阵 `x_d`，形状 `(N_demand, 6)`（历史合成测试可缺省为 `None`）。"""
    legacy_observability: bool = False
    """对照组兼容标志：为 `True` 时将 P0-1 新增列置零并退回仅未决候选建图。"""
    critic_bw_flow_features: torch.Tensor | None = None
    """可选 Critic 专属流级真实瓶颈带宽特征 `(N_flow, 4)`（纯 PyTorch 读出，不影响 C++17 编码器）。"""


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


# 路径特征、单跳 CDF 与持有预约时长缓存共用调用方传入的轮内字典；使用独立哨兵键防止冲突。
_CDF_EVALUATORS = object()
_EDGE_CDF_CACHE = object()
_RES_CACHE = object()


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
            edge_cdf_cache=readiness_cache.setdefault(_EDGE_CDF_CACHE, {}),
        )
        readiness_cache[key] = cached
    return cached


def _resolve_occupancy(snapshot: Snapshot) -> tuple[dict[Edge, int], dict[tuple[int, int], Edge]]:
    """O(1) 解析当前快照的物理边槽位占用与激光终端反查表，兼容未预填字段的合成快照。"""
    if snapshot.occupied_slots:
        occ_slots = snapshot.occupied_slots
        if snapshot.occupied_terminals is not None:
            term_index = snapshot.occupied_terminals
        else:
            term_index = {
                t: e
                for e, cnt in occ_slots.items()
                if cnt > 0
                for t in e.endpoints
            }
        return occ_slots, term_index
    if snapshot.occupied_terminals is not None:
        return snapshot.occupied_slots, snapshot.occupied_terminals

    # 合成测试快照可能未填 occupied_slots / occupied_terminals，此时按流引用与非 OFF 链路还原
    occ_slots_local: dict[Edge, int] = {}
    for f in snapshot.flows.values():
        held = set(f.service_path or ()).union(f.target_path or ())
        for e in held:
            occ_slots_local[e] = occ_slots_local.get(e, 0) + 1
    term_index_local: dict[tuple[int, int], Edge] = {
        t: e for e, cnt in occ_slots_local.items() if cnt > 0 for t in e.endpoints
    }
    if len(snapshot.links) <= 500:
        for e, st in snapshot.links.items():
            if st.status != LinkStatus.OFF:
                if e not in occ_slots_local:
                    occ_slots_local[e] = 1
                for t in e.endpoints:
                    term_index_local.setdefault(t, e)
    return occ_slots_local, term_index_local


def _is_snapshot_route_feasible(
    snapshot: Snapshot,
    flow: Flow,
    path: Path,
    occupied_slots: dict[Edge, int],
    term_index: dict[tuple[int, int], Edge],
) -> bool:
    """严格对齐 `RoutingEnv.can_preview_actions`，仅凭纯快照判断单条 ROUTE 路径的物理可行性。"""
    if not path:
        return False
    node = flow.source
    seen = {node}
    ground_nodes = snapshot.ground_nodes
    avail_map = snapshot.available
    for edge in path:
        if not avail_map.get(edge, False):
            return False
        if node == edge.i:
            node = edge.j
        elif node == edge.j:
            node = edge.i
        else:
            return False
        if node in seen:
            return False
        if node in ground_nodes and node != flow.destination:
            return False
        seen.add(node)
    if node != flow.destination:
        return False

    if path == flow.target_path or (path == flow.service_path and flow.target_path is None):
        return True

    mbb = snapshot.switch_protocol == "make_before_break"
    channel_slots = snapshot.channel_slots
    service_path = flow.service_path
    target_path = flow.target_path
    old_edges = set((service_path or ()) + (target_path or ()))
    service_set = set(service_path) if (mbb and service_path) else ()
    has_removable = (not mbb and bool(old_edges)) or (target_path is not None)

    added_terms: set[tuple[int, int]] = set()
    for edge in path:
        if edge in old_edges:
            continue
        if channel_slots is not None and occupied_slots.get(edge, 0) >= channel_slots:
            return False
        t0 = (edge.i, edge.k)
        t1 = (edge.j, edge.m)
        if t0 in added_terms or t1 in added_terms:
            return False
        added_terms.add(t0)
        added_terms.add(t1)
        for t in (t0, t1):
            owner = term_index.get(t)
            if owner is not None and owner != edge:
                if (
                    not has_removable
                    or owner not in old_edges
                    or owner in service_set
                    or owner in path
                    or occupied_slots.get(owner, 0) > 1
                ):
                    return False
    return True


def _path_unblock_wait_s(
    snapshot: Snapshot,
    flow: Flow,
    path: Path,
    occupied_slots: dict[Edge, int],
    term_index: dict[tuple[int, int], Edge],
    edge_holds: dict[Edge, list[float]],
) -> float | None:
    """估计受他流槽位或激光终端占用而当前不可行的候选路径，因果解锁所需的等待时长。

    若路径因几何断连、环路、地面站中转或自身新占用终端互撞而结构无效（等待无法解锁），返回 `None`。
    仅基于因果可观测的 `edge_holds` 计算等待上/下界，严禁越权读取未启用的未来信息。
    """
    if not path:
        return None
    node = flow.source
    seen = {node}
    ground_nodes = snapshot.ground_nodes
    avail_map = snapshot.available
    for edge in path:
        if not avail_map.get(edge, False):
            return None
        if node == edge.i:
            node = edge.j
        elif node == edge.j:
            node = edge.i
        else:
            return None
        if node in seen:
            return None
        if node in ground_nodes and node != flow.destination:
            return None
        seen.add(node)
    if node != flow.destination:
        return None

    if path == flow.target_path or (path == flow.service_path and flow.target_path is None):
        return 0.0

    mbb = snapshot.switch_protocol == "make_before_break"
    channel_slots = snapshot.channel_slots
    service_path = flow.service_path
    target_path = flow.target_path
    old_edges = set((service_path or ()) + (target_path or ()))
    service_set = set(service_path) if (mbb and service_path) else ()
    has_removable = (not mbb and bool(old_edges)) or (target_path is not None)

    added_terms: set[tuple[int, int]] = set()
    max_wait_s = 0.0
    for edge in path:
        if edge in old_edges:
            continue
        t0 = (edge.i, edge.k)
        t1 = (edge.j, edge.m)
        if t0 in added_terms or t1 in added_terms:
            return None
        added_terms.add(t0)
        added_terms.add(t1)
        # 满槽物理边需等待最早一个持有流释放
        if channel_slots is not None and occupied_slots.get(edge, 0) >= channel_slots:
            rels = edge_holds.get(edge)
            slot_wait = min(rels) if rels else 0.0
            if slot_wait > max_wait_s:
                max_wait_s = slot_wait
        # 冲突终端需等待冲突占用边上的全部持有流清空
        for t in (t0, t1):
            owner = term_index.get(t)
            if owner is not None and owner != edge:
                if (
                    not has_removable
                    or owner not in old_edges
                    or owner in service_set
                    or owner in path
                    or occupied_slots.get(owner, 0) > 1
                ):
                    rels_owner = edge_holds.get(owner)
                    term_wait = max(rels_owner) if rels_owner else 0.0
                    if term_wait > max_wait_s:
                        max_wait_s = term_wait
    return float(max_wait_s)


def _flow_held_releases(
    snapshot: Snapshot,
    flow: Flow,
    *,
    use_lookahead: bool,
    readiness_cache: dict | None,
) -> tuple[float, float]:
    """估计当前流 `service_path` 与 `target_path` 各自持有的因果释放时长 `(srv_hold_s, tar_hold_s)`。

    严格遵守因果边界：不读取未来随机到流与真实 PAT 倒计时；关闭 `use_lookahead` 时
    也不访问 `snapshot.future_lifetime`。
    """
    horizon = max(float(snapshot.horizon), 1e-6)
    rem_tx_s = max(0.0, flow.remaining_data / max(flow.rate, 1e-6))

    if flow.target_path:
        if readiness_cache is not None:
            res_map = readiness_cache.setdefault(_RES_CACHE, {})
            tar_sig = tuple(
                (
                    st.status,
                    snapshot.pat_elapsed_s.get(e, 0.0) if st.status == LinkStatus.PAT else 0.0,
                    (
                        st.remaining_pat
                        if (st.status == LinkStatus.PAT and snapshot.pat_descriptors.get(e) is None)
                        else 0.0
                    ),
                )
                for e in flow.target_path
                for st in (snapshot.links[e],)
            )
            res_key = (snapshot.time, horizon, use_lookahead, flow.target_path, rem_tx_s, tar_sig)
            tar_hold_s = res_map.get(res_key)
            if tar_hold_s is None:
                tar_hold_s = expected_reservation_s(
                    snapshot,
                    flow.target_path,
                    rem_tx_s,
                    horizon,
                    use_lookahead=use_lookahead,
                    edge_cdf_cache=readiness_cache.setdefault(_EDGE_CDF_CACHE, {}),
                )
                res_map[res_key] = tar_hold_s
        else:
            tar_hold_s = expected_reservation_s(
                snapshot, flow.target_path, rem_tx_s, horizon, use_lookahead=use_lookahead
            )
    else:
        tar_hold_s = 0.0

    if flow.service_path:
        if use_lookahead:
            srv_life = min(
                (snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path),
                default=0.0,
            )
            srv_window = max(0.0, min(rem_tx_s, horizon, srv_life))
        else:
            srv_window = max(0.0, min(rem_tx_s, horizon))
        if flow.target_path and snapshot.switch_protocol == "make_before_break":
            tar_r = _cached_path_readiness(
                snapshot,
                flow.target_path,
                use_lookahead=use_lookahead,
                readiness_cache=readiness_cache,
            )
            exp_ready = float(tar_r["expected_ready_s"])
            if use_lookahead:
                p_ok = float(tar_r["ready_prob"])
                srv_hold_s = p_ok * min(srv_window, exp_ready) + (1.0 - p_ok) * srv_window
            else:
                srv_hold_s = min(srv_window, exp_ready)
        else:
            srv_hold_s = srv_window
    else:
        srv_hold_s = 0.0

    return srv_hold_s, tar_hold_s


def _edge_pat_setup_and_prob(snapshot: Snapshot, edge: Edge, state) -> tuple[float, float]:
    """计算物理边在当前状态下的期望建链时长（含 OFF 边冷启动）与预算内最终捕获成功概率。"""
    if state.status == LinkStatus.ACTIVE:
        return 0.0, 1.0
    desc = snapshot.pat_descriptors.get(edge)
    if state.status == LinkStatus.PAT:
        if desc is not None:
            elapsed = snapshot.pat_elapsed_s.get(edge, 0.0)
            prob, succ = desc.conditional_rem_cdf(elapsed).success_before(math.inf)
            return (float(succ.mean()) if succ is not None else 0.0), float(prob)
        return max(0.0, float(state.remaining_pat)), 1.0
    # OFF 状态：使用冷启动名义期望与多轮总捕获概率
    if desc is not None:
        return max(0.0, float(desc.nominal_mean_s())), float(desc.success_probability())
    return max(0.0, float(snapshot.pat_duration_s.get(edge, 0.0))), 1.0


def _compute_all_edge_holder_releases(
    snapshot: Snapshot,
    *,
    use_lookahead: bool,
    readiness_cache: dict | None,
) -> tuple[dict[Edge, list[float]], dict[int, tuple[float, float]]]:
    """汇总每条物理边当前所有持有流（在服/在建）的预计释放时间及每流的 `(srv_hold_s, tar_hold_s)`。"""
    edge_holds: dict[Edge, list[float]] = defaultdict(list)
    flow_holds: dict[int, tuple[float, float]] = {}
    for fid, flow in snapshot.flows.items():
        srv_hold, tar_hold = _flow_held_releases(
            snapshot, flow, use_lookahead=use_lookahead, readiness_cache=readiness_cache
        )
        flow_holds[fid] = (srv_hold, tar_hold)
        srv_set = set(flow.service_path or ())
        tar_set = set(flow.target_path or ())
        for e in srv_set | tar_set:
            h_fe = max(srv_hold if e in srv_set else 0.0, tar_hold if e in tar_set else 0.0)
            edge_holds[e].append(h_fe)
    return edge_holds, flow_holds


def _build_edge_feature_row(
    snapshot: Snapshot,
    edge: Edge,
    state,
    *,
    horizon: float,
    channel_slots: int | None,
    slot_denom: int,
    use_lookahead: bool,
    legacy_observability: bool,
    edge_holds: dict[Edge, list[float]],
) -> list[float]:
    """构造单条物理边的 18 维特征行。"""
    avail = bool(snapshot.available.get(edge, False))
    used = snapshot.occupied_slots.get(edge, 0)
    srv = snapshot.active_slots.get(edge, 0)
    desc = snapshot.pat_descriptors.get(edge)
    elapsed = snapshot.pat_elapsed_s.get(edge, 0.0) if state.status == LinkStatus.PAT else 0.0
    omega = max(0.0, snapshot.angular_rate_rad_s.get(edge, 0.0))
    lifetime = snapshot.future_lifetime.get(edge, 0.0) if use_lookahead else 0.0
    if legacy_observability:
        setup_log = 0.0
        succ_prob = 0.0
        next_rel_log = 0.0
        all_clr_log = 0.0
    else:
        exp_setup_s, total_succ = _edge_pat_setup_and_prob(snapshot, edge, state)
        setup_log = math.log1p(exp_setup_s)
        succ_prob = total_succ
        rels = edge_holds.get(edge)
        if rels:
            all_clr_log = math.log1p(max(rels))
            is_full = channel_slots is not None and used >= channel_slots
            next_rel_log = math.log1p(min(rels)) if is_full else 0.0
        else:
            all_clr_log = 0.0
            next_rel_log = 0.0
    return [
        float(state.status == LinkStatus.OFF),
        float(state.status == LinkStatus.PAT),
        float(state.status == LinkStatus.ACTIVE),
        math.log1p(elapsed),
        min(state.remaining_pat / horizon, 10.0),
        desc.scan_success_prob if desc is not None else 1.0,
        snapshot.distance_m.get(edge, 0.0) / 1e7,
        math.log1p(omega * 1000.0),
        srv / slot_denom,
        used / slot_denom,
        max(0, (channel_slots if channel_slots is not None else 4) - used) / slot_denom,
        min(lifetime / horizon, 1.0),
        float(avail),
        float(edge.i in snapshot.ground_nodes or edge.j in snapshot.ground_nodes),
        setup_log,
        succ_prob,
        next_rel_log,
        all_clr_log,
    ]


def _build_terminal_row(
    snapshot: Snapshot,
    term: tuple[int, int],
    *,
    is_occupied: bool,
    term_edge: Edge | None,
    occupied_slots: dict[Edge, int],
    slot_denom: int,
    legacy_observability: bool,
    edge_holds: dict[Edge, list[float]],
) -> list[float]:
    """构造单个激光终端节点的 7 维特征行。"""
    if legacy_observability or term_edge is None:
        term_clr_log = 0.0
        term_ratio = 0.0
    else:
        rels = edge_holds.get(term_edge)
        term_clr_log = math.log1p(max(rels)) if rels else 0.0
        term_ratio = min(occupied_slots.get(term_edge, 0) / slot_denom, 1.0)
    return [
        float(is_occupied),
        float(term[0] in snapshot.ground_nodes),
        float(bool(snapshot.ground_nodes) and term[0] not in snapshot.ground_nodes and term[1] == 4),
        math.sin(2.0 * math.pi * (term[1] / 8.0)),
        math.cos(2.0 * math.pi * (term[1] / 8.0)),
        term_clr_log,
        term_ratio,
    ]


def _compute_flow_path_and_demand_stats(
    snapshot: Snapshot,
    flow: Flow,
    valid_paths: tuple[Path, ...] | list[Path],
    *,
    use_lookahead: bool,
    legacy_observability: bool,
    occupied_slots: dict[Edge, int],
    term_index: dict[tuple[int, int], Edge],
    edge_holds: dict[Edge, list[float]],
    srv_hold_s: float,
    tar_hold_s: float,
    readiness_cache: dict | None,
) -> tuple[list[list[float]], list[bool], int, float, float, float, dict[Edge, tuple[float, float]]]:
    """为单条业务流计算全部候选路径特征（18 维）、可行性标志、受阻等待摘要及流内需求边绕行机会成本。

    返回：
    - `path_rows`: 每条 `valid_paths` 对应的 18 维特征列表
    - `feas_flags`: 每条路径当前是否物理可行
    - `n_feas`: 可行候选总数 `|F_f|`
    - `min_feas_ready_log`: 可行候选中最小 `expected_ready_s` 的 `log1p`
    - `min_blocked_wait_log`: 可等待解锁的受阻候选中最小解锁等待时长的 `log1p`
    - `wait_adv_log`: 等待最优受阻候选解锁相对立即走最优可行候选的最大局部代价优势 `log1p`
    - `cand_edge_regrets`: 仅对出现在至少一条可行候选中的边 `e` 映射 `(avoid_regret_s, is_critical)`
    """
    horizon = max(float(snapshot.horizon), 1e-6)
    channel_slots = snapshot.channel_slots if snapshot.channel_slots is not None else 4
    slot_denom = max(channel_slots, 1)
    srv_set = set(flow.service_path or ())
    tar_set = set(flow.target_path or ())
    rem_tx_s = max(0.0, flow.remaining_data / max(flow.rate, 1e-6))
    # 无可替代备路时的受困等待尺度代理（不依赖 future_lifetime，保证 E5b 因果隔离）
    stranded_s = min(horizon, max(float(snapshot.delta_t), rem_tx_s))

    base_rows: list[list[float]] = []
    feas_flags: list[bool] = []
    local_costs: list[float] = []
    ready_means: list[float] = []

    for path in valid_paths:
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
        base_rows.append([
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
        ])
        if legacy_observability:
            feas_flags.append(True)
            local_costs.append(0.0)
            ready_means.append(readiness["expected_ready_s"])
        else:
            is_feas = _is_snapshot_route_feasible(snapshot, flow, path, occupied_slots, term_index)
            feas_flags.append(is_feas)
            risk_pen = -math.log(max(readiness["ready_prob"], 1e-3)) if use_lookahead else 0.0
            local_costs.append(readiness["expected_ready_s"] + lat_s + risk_pen)
            ready_means.append(readiness["expected_ready_s"])

    if legacy_observability:
        path_rows = [r + [0.0, 0.0, 0.0, 0.0] for r in base_rows]
        return path_rows, feas_flags, 0, 0.0, 0.0, 0.0, {}

    feas_indices = [idx for idx, ok in enumerate(feas_flags) if ok]
    n_feas = len(feas_indices)
    if n_feas > 0:
        min_feas_cost = min(local_costs[i] for i in feas_indices)
        min_feas_ready_log = math.log1p(min(ready_means[i] for i in feas_indices))
    else:
        min_feas_cost = 0.0
        min_feas_ready_log = 0.0

    # 为每条可行路径计算流内边际代价差 delta_cost_s 与失去本路径的绕行代价增量 alt_regret_s
    path_rows = []
    for idx, base in enumerate(base_rows):
        if not feas_flags[idx]:
            path_rows.append(base + [0.0, 0.0, 0.0, 0.0])
            continue
        c_k = local_costs[idx]
        delta_log = math.log1p(max(0.0, c_k - min_feas_cost))
        if n_feas == 1:
            regret_log = math.log1p(stranded_s)
            sole = 1.0
        else:
            other_best = min(local_costs[j] for j in feas_indices if j != idx)
            regret_log = math.log1p(max(0.0, other_best - c_k))
            sole = 0.0
        path_rows.append(base + [1.0, delta_log, regret_log, sole])

    # 为出现在至少一条可行候选中的边计算“避开该边”的绕行机会成本与必经标志
    cand_edge_regrets: dict[Edge, tuple[float, float]] = {}
    if n_feas > 0:
        feas_edge_sets = [set(valid_paths[i]) for i in feas_indices]
        all_feas_edges = set().union(*feas_edge_sets)
        for edge in all_feas_edges:
            with_e_costs = [
                local_costs[i] for i, eset in zip(feas_indices, feas_edge_sets) if edge in eset
            ]
            without_e_costs = [
                local_costs[i] for i, eset in zip(feas_indices, feas_edge_sets) if edge not in eset
            ]
            best_with = min(with_e_costs)
            if without_e_costs:
                best_without = min(without_e_costs)
                cand_edge_regrets[edge] = (max(0.0, best_without - best_with), 0.0)
            else:
                cand_edge_regrets[edge] = (stranded_s, 1.0)

    # 统计当前因他流占用而受阻候选路径的因果解锁等待与等待收益（供不相交备路与 KEEP 决策参考）
    blocked_waits: list[float] = []
    blocked_totals: list[float] = []
    for idx, is_f in enumerate(feas_flags):
        if is_f:
            continue
        wait_s = _path_unblock_wait_s(
            snapshot, flow, valid_paths[idx], occupied_slots, term_index, edge_holds
        )
        if wait_s is not None:
            blocked_waits.append(wait_s)
            blocked_totals.append(wait_s + local_costs[idx])
    if blocked_waits:
        min_blocked_wait_log = math.log1p(min(blocked_waits))
        if n_feas > 0:
            wait_adv_log = math.log1p(max(0.0, min_feas_cost - min(blocked_totals)))
        else:
            wait_adv_log = 0.0
    else:
        min_blocked_wait_log = 0.0
        wait_adv_log = 0.0

    del srv_hold_s, tar_hold_s
    return (
        path_rows,
        feas_flags,
        n_feas,
        min_feas_ready_log,
        min_blocked_wait_log,
        wait_adv_log,
        cand_edge_regrets,
    )


def _build_flow_feature_row(
    snapshot: Snapshot,
    flow: Flow,
    *,
    src_ratio: float,
    dst_ratio: float,
    use_lookahead: bool,
    legacy_observability: bool,
    n_feas: int,
    min_feas_ready_log: float,
    min_blocked_wait_log: float,
    wait_adv_log: float,
    srv_hold_s: float,
    tar_hold_s: float,
    readiness_cache: dict | None,
) -> list[float]:
    """构造单条业务流的 20 维特征行。"""
    horizon = max(float(snapshot.horizon), 1e-6)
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
    if legacy_observability:
        feas_ratio = 0.0
        best_ready_log = 0.0
        hold_max_log = 0.0
        blocked_wait_log = 0.0
        wait_adv_feat = 0.0
    else:
        feas_ratio = n_feas / 8.0
        best_ready_log = min_feas_ready_log
        hold_max_log = math.log1p(max(srv_hold_s, tar_hold_s))
        blocked_wait_log = min_blocked_wait_log
        wait_adv_feat = wait_adv_log
    return [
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
        feas_ratio,
        best_ready_log,
        hold_max_log,
        blocked_wait_log,
        wait_adv_feat,
    ]


def _build_demand_feature_row(
    edge: Edge,
    flow: Flow,
    *,
    srv_hold_s: float,
    tar_hold_s: float,
    cand_edge_regrets: dict[Edge, tuple[float, float]],
    legacy_observability: bool,
) -> list[float]:
    """构造单个 `(flow, edge)` 需求边的 6 维关系特征行。"""
    if legacy_observability:
        return [0.0] * HETERO_DEMAND_DIM
    is_srv = edge in (flow.service_path or ())
    is_tar = edge in (flow.target_path or ())
    reg = cand_edge_regrets.get(edge)
    has_cand = reg is not None
    hold_s = max(srv_hold_s if is_srv else 0.0, tar_hold_s if is_tar else 0.0)
    avoid_reg_log = math.log1p(reg[0]) if reg is not None else 0.0
    is_crit = reg[1] if reg is not None else 0.0
    return [
        float(is_srv),
        float(is_tar),
        float(has_cand),
        math.log1p(hold_s),
        avoid_reg_log,
        is_crit,
    ]


class RoundGraphCache:
    """同一决策事件内复用特征行与主关系索引表，增量同步脏边/脏终端/受影响未决流。"""

    def __init__(self, snapshot: Snapshot):
        self.edge_rows: dict = {}
        self.flow_rows: dict = {}
        self.path_rows: dict = {}
        self.paths_by_edge = defaultdict(set)
        self.targets_by_edge = defaultdict(set)
        # 候选路径对边与终端的反向索引，用于轮内占用变化时精确定位受影响未决流
        self.flows_by_cand_edge: dict[Edge, set[int]] = defaultdict(set)
        self.flows_by_cand_term: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.holders_by_edge: dict[Edge, set[int]] = defaultdict(set)
        self.base: HeteroGraphInput | None = None
        self.base_edges: tuple = ()
        self.acted: set[int] = set()

        # 增量张量缓存：保留不可变主表映射与工作张量，仅重算受影响脏行
        self.base_edge_to_idx: dict = {}
        self.base_terminals: tuple = ()
        self.base_term_to_idx: dict = {}
        self.base_flow_to_idx: dict[int, int] = {}
        self.base_path_keys: list[tuple[int, Path]] = []
        self.base_path_to_idx: dict[tuple[int, Path], int] = {}
        self.base_flow_path_range: list[tuple[int, int]] = []
        self.base_flow_valid_paths: list[tuple[Path, ...]] = []
        self.base_ep_ratios: dict[int, float] | None = None
        self.base_allow_cancel: bool = True
        self.base_use_lookahead: bool = True
        self.base_compact_edges: bool = False
        self.base_legacy_observability: bool = False

        # 主关系全集表（覆盖轮首全部持有需求与所有合法候选需求，轮内无需动态扩容）
        self.master_demand_flow_idx: torch.Tensor | None = None
        self.master_demand_edge_idx: torch.Tensor | None = None
        self.master_demand_key_to_idx: dict[tuple[int, int], int] = {}
        self.master_flow_demand_indices: list[list[int]] = []
        self.master_pe_path_idx: torch.Tensor | None = None
        self.master_pe_edge_idx: torch.Tensor | None = None
        self.master_pe_demand_idx: torch.Tensor | None = None
        self.master_pe_features: torch.Tensor | None = None

        self.cur_flow_features: torch.Tensor | None = None
        self.cur_path_features: torch.Tensor | None = None
        self.cur_edge_features: torch.Tensor | None = None
        self.cur_terminal_features: torch.Tensor | None = None
        self.cur_demand_features: torch.Tensor | None = None
        self.cur_has_cancel: list[bool] = []
        self.cur_actions: list[tuple[Action, ...]] = []

        self._pending_mask: torch.Tensor | None = None
        self._path_feasible_mask: torch.Tensor | None = None
        self._active_demand_mask: torch.Tensor | None = None
        self._active_pe_mask: torch.Tensor | None = None
        self._demand_terminals: torch.Tensor | None = None

        self.dirty_flows: set[int] = set()
        self.dirty_cand_flows: set[int] = set()
        self.dirty_edges: set = set()
        self.dirty_terminals: set[tuple[int, int]] = set()
        self.topology_overflow: bool = False

        # 增量流持有释放时间缓存、写时复制（COW）标记及主边整型列表，减少轮内冗余重算与全张量 clone
        self.flow_holds: dict[int, tuple[float, float]] = {}
        self._cow_cloned: set[str] = set()
        self._master_demand_edge_idx_list: list[int] = []

        for fid, flow in snapshot.flows.items():
            for edge in set(flow.service_path or ()).union(flow.target_path or ()):
                self.holders_by_edge[edge].add(fid)
            for edge in flow.target_path or ():
                self.targets_by_edge[edge].add(fid)

    def advance(self, before: Snapshot, after: Snapshot, fid: int) -> None:
        """轮内预演推进后，登记已行动流与受资源变更影响的边/终端/未决流。"""
        self.acted.add(fid)
        f_idx = self.base_flow_to_idx.get(fid)
        if f_idx is not None and self._pending_mask is not None:
            self._pending_mask[f_idx] = False
        # 无论是否选用 KEEP，该流都已决策（撤去未决候选池并刷新特征与需求活跃掩码）
        self.flow_rows.pop(fid, None)
        self.dirty_flows.add(fid)
        self.dirty_cand_flows.add(fid)

        if before is after:
            return

        old, new = before.flows[fid], after.flows[fid]
        old_held = set(old.service_path or ()).union(old.target_path or ())
        new_held = set(new.service_path or ()).union(new.target_path or ())
        for edge in old_held - new_held:
            self.holders_by_edge[edge].discard(fid)
        for edge in new_held - old_held:
            self.holders_by_edge[edge].add(fid)
        for edge in old.target_path or ():
            if edge not in (new.target_path or ()):
                self.targets_by_edge[edge].discard(fid)
        for edge in new.target_path or ():
            self.targets_by_edge[edge].add(fid)

        edges = old_held | new_held
        for edge in edges:
            self.edge_rows.pop(edge, None)
            if self.base is not None:
                if edge not in self.base_edge_to_idx:
                    self.topology_overflow = True
                else:
                    self.dirty_edges.add(edge)
                    self.dirty_terminals.update(edge.endpoints)
                    # 受影响物理边及其两端终端上的已有候选与持有流都可能改变释放时间或可行性（含 MBB 新建 target_path 改变 service_path 预计释放时长的情况）
                    for cand_fid in self.flows_by_cand_edge.get(edge, ()):
                        if cand_fid not in self.acted:
                            self.dirty_cand_flows.add(cand_fid)
                    for t in edge.endpoints:
                        for cand_fid in self.flows_by_cand_term.get(t, ()):
                            if cand_fid not in self.acted:
                                self.dirty_cand_flows.add(cand_fid)
            for key in self.paths_by_edge.get(edge, ()):
                self.path_rows.pop(key, None)
            for owner in self.targets_by_edge.get(edge, ()):
                self.flow_rows.pop(owner, None)
                if self.base is not None:
                    self.dirty_flows.add(owner)

    def relations(self, edge_to_idx: dict) -> dict:
        """同步脏状态并按目标图的 `edge_to_idx` 映射返回当前活跃关联索引与需求特征。"""
        base = self.base
        assert base is not None
        assert self.master_demand_flow_idx is not None
        assert self.master_demand_edge_idx is not None
        assert self.master_pe_path_idx is not None
        assert self.master_pe_edge_idx is not None
        assert self.master_pe_demand_idx is not None
        assert self.master_pe_features is not None
        assert self._pending_mask is not None
        assert self._active_demand_mask is not None
        assert self._active_pe_mask is not None
        assert self.cur_demand_features is not None

        pending = self._pending_mask
        paths_mask = pending[base.path_owner_flow]
        active_d = self._active_demand_mask
        active_pe = self._active_pe_mask
        edge_map = torch.tensor(
            [edge_to_idx.get(e, -1) for e in self.base_edges], dtype=torch.long
        )
        p_remap = paths_mask.long().cumsum(0) - 1
        d_remap = active_d.long().cumsum(0) - 1
        return dict(
            path_owner_flow=base.path_owner_flow[paths_mask],
            path_action_slot=base.path_action_slot[paths_mask],
            pe_path_idx=p_remap[self.master_pe_path_idx[active_pe]],
            pe_edge_idx=edge_map[self.master_pe_edge_idx[active_pe]],
            pe_demand_idx=d_remap[self.master_pe_demand_idx[active_pe]],
            pe_features=self.master_pe_features[active_pe],
            demand_flow_idx=self.master_demand_flow_idx[active_d],
            demand_edge_idx=edge_map[self.master_demand_edge_idx[active_d]],
            demand_features=self.cur_demand_features[active_d],
        )

    def _ensure_writable(self, kind: str, attr: str) -> torch.Tensor:
        """按写时复制策略在首次修改前克隆张量，并在本轮后续子步中就地复用，避免反复 clone。"""
        tensor = getattr(self, attr)
        if kind not in self._cow_cloned:
            tensor = tensor.clone()
            setattr(self, attr, tensor)
            self._cow_cloned.add(kind)
        return tensor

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
        """同步并仅重算本步前产生变化的终端、物理边、业务流、候选路径与需求特征行。"""
        if not (
            self.dirty_terminals
            or self.dirty_edges
            or self.dirty_flows
            or self.dirty_cand_flows
        ):
            return
        assert self.base is not None
        assert self.cur_edge_features is not None
        assert self.cur_terminal_features is not None
        assert self.cur_flow_features is not None
        assert self.cur_path_features is not None
        assert self.cur_demand_features is not None
        assert self._path_feasible_mask is not None
        assert self._active_demand_mask is not None
        assert self._active_pe_mask is not None
        assert self.master_pe_path_idx is not None
        assert self.master_demand_edge_idx is not None

        def _row_np(t: torch.Tensor):
            return t.numpy() if (t.device.type == "cpu" and t.dtype == torch.float32) else None

        def _assign_row(t: torch.Tensor, np_view, idx: int, row: list[float]) -> None:
            if np_view is not None:
                np_view[idx] = row
            else:
                t[idx] = torch.tensor(row, dtype=t.dtype, device=t.device)

        base = self.base
        legacy_obs = self.base_legacy_observability
        horizon = max(float(snapshot.horizon), 1e-6)
        channel_slots = snapshot.channel_slots
        slot_denom = max(channel_slots if channel_slots is not None else 4, 1)
        occ_slots, term_index = _resolve_occupancy(snapshot)

        # 若有脏边或脏流（且非纯 legacy 模式），仅重算 dirty_flows / 缺失流的持有释放时间并原地复用未变流
        affected_flows = self.dirty_flows | self.dirty_cand_flows
        for e in self.dirty_edges:
            affected_flows.update(self.holders_by_edge.get(e, ()))

        flow_holds_cache = self.flow_holds
        edge_holds_cache: dict[Edge, list[float]] = {}
        if not legacy_obs:
            # 1) 定位所有脏边及受阻候选涉及的满槽/占端边，增量刷新其持有流释放时间
            need_edge_holds: set[Edge] = set(self.dirty_edges)
            for t in self.dirty_terminals:
                occ_e = term_index.get(t)
                if occ_e is not None:
                    need_edge_holds.add(occ_e)
            for f_id in (self.dirty_flows | self.dirty_cand_flows):
                if f_id in self.acted:
                    continue
                f_idx = self.base_flow_to_idx.get(f_id)
                if f_idx is None:
                    continue
                for path in self.base_flow_valid_paths[f_idx]:
                    for e in path:
                        if channel_slots is not None and occ_slots.get(e, 0) >= channel_slots:
                            need_edge_holds.add(e)
                        for t in e.endpoints:
                            occ_e = term_index.get(t)
                            if occ_e is not None and occ_e != e:
                                need_edge_holds.add(occ_e)
            flows_to_eval = set(affected_flows)
            for e in need_edge_holds:
                flows_to_eval.update(self.holders_by_edge.get(e, ()))
            for f_id in flows_to_eval:
                if f_id in self.dirty_flows or f_id not in flow_holds_cache:
                    fl = snapshot.flows.get(f_id)
                    if fl is None:
                        continue
                    flow_holds_cache[f_id] = _flow_held_releases(
                        snapshot, fl, use_lookahead=use_lookahead, readiness_cache=readiness_cache
                    )
            for e in need_edge_holds:
                rels: list[float] = []
                for h_fid in self.holders_by_edge.get(e, ()):
                    fl = snapshot.flows.get(h_fid)
                    if fl is None:
                        continue
                    sh, th = flow_holds_cache[h_fid]
                    in_s = fl.service_path is not None and e in fl.service_path
                    in_t = fl.target_path is not None and e in fl.target_path
                    rels.append(max(sh if in_s else 0.0, th if in_t else 0.0))
                edge_holds_cache[e] = rels

        # 2) 更新脏终端行（COW 后原地写入 numpy 缓冲，消除反复 clone 与 torch.tensor 开销）
        if self.dirty_terminals:
            new_term = self._ensure_writable("term", "cur_terminal_features")
            new_term_np = _row_np(new_term)
            if legacy_obs:
                if len(snapshot.links) > 500 and (compact_edges or self.base_compact_edges):
                    occ_terms = set(term_index)
                else:
                    occ_terms = {
                        t
                        for e, st in snapshot.links.items()
                        if st.status != LinkStatus.OFF
                        for t in e.endpoints
                    }
                for t in self.dirty_terminals:
                    t_idx = self.base_term_to_idx.get(t)
                    if t_idx is not None:
                        new_term[t_idx, 0] = 1.0 if t in occ_terms else 0.0
            else:
                for t in self.dirty_terminals:
                    t_idx = self.base_term_to_idx.get(t)
                    if t_idx is None:
                        continue
                    occ_e = term_index.get(t)
                    row = _build_terminal_row(
                        snapshot,
                        t,
                        is_occupied=(occ_e is not None),
                        term_edge=occ_e,
                        occupied_slots=occ_slots,
                        slot_denom=slot_denom,
                        legacy_observability=False,
                        edge_holds=edge_holds_cache,
                    )
                    _assign_row(new_term, new_term_np, t_idx, row)
            self.dirty_terminals.clear()

        # 3) 更新脏物理边行
        if self.dirty_edges:
            new_edge = self._ensure_writable("edge", "cur_edge_features")
            new_edge_np = _row_np(new_edge)
            for e in self.dirty_edges:
                e_idx = self.base_edge_to_idx.get(e)
                if e_idx is None:
                    continue
                row = _build_edge_feature_row(
                    snapshot,
                    e,
                    snapshot.links[e],
                    horizon=horizon,
                    channel_slots=channel_slots,
                    slot_denom=slot_denom,
                    use_lookahead=use_lookahead,
                    legacy_observability=legacy_obs,
                    edge_holds=edge_holds_cache,
                )
                self.edge_rows[e] = row
                _assign_row(new_edge, new_edge_np, e_idx, row)
            self.dirty_edges.clear()

        # 4) 更新脏流、候选路径行、可行性掩码与需求边特征/掩码
        flows_to_update = self.dirty_flows | self.dirty_cand_flows
        if flows_to_update:
            new_flow = self._ensure_writable("flow", "cur_flow_features")
            new_demand_feat = self._ensure_writable("demand", "cur_demand_features")
            new_active_d = self._ensure_writable("active_d", "_active_demand_mask")
            new_flow_np = _row_np(new_flow)
            new_dem_np = _row_np(new_demand_feat)
            new_path = None
            new_path_np = None
            new_path_feas = None
            path_dirty_touched = False

            for fid in flows_to_update:
                f_idx = self.base_flow_to_idx.get(fid)
                if f_idx is None:
                    continue
                flow = snapshot.flows[fid]
                is_acted = fid in self.acted
                valid_paths = () if is_acted else self.base_flow_valid_paths[f_idx]
                sh, th = flow_holds_cache.get(fid, (0.0, 0.0))
                if not legacy_obs and fid not in flow_holds_cache:
                    sh, th = _flow_held_releases(
                        snapshot, flow, use_lookahead=use_lookahead, readiness_cache=readiness_cache
                    )
                    flow_holds_cache[fid] = (sh, th)

                if valid_paths:
                    if new_path is None:
                        new_path = self._ensure_writable("path", "cur_path_features")
                        new_path_np = _row_np(new_path)
                        new_path_feas = self._ensure_writable("path_feas", "_path_feasible_mask")
                    assert new_path_feas is not None
                    (
                        p_rows,
                        feas_flags,
                        n_feas,
                        min_ready_log,
                        min_blocked_wait_log,
                        wait_adv_log,
                        cand_regrets,
                    ) = _compute_flow_path_and_demand_stats(
                        snapshot,
                        flow,
                        valid_paths,
                        use_lookahead=use_lookahead,
                        legacy_observability=legacy_obs,
                        occupied_slots=occ_slots,
                        term_index=term_index,
                        edge_holds=edge_holds_cache,
                        srv_hold_s=sh,
                        tar_hold_s=th,
                        readiness_cache=readiness_cache,
                    )
                    p_start, p_end = self.base_flow_path_range[f_idx]
                    for local_k, (p_row, is_f) in enumerate(zip(p_rows, feas_flags)):
                        p_idx = p_start + local_k
                        key = (fid, valid_paths[local_k])
                        self.path_rows[key] = p_row
                        _assign_row(new_path, new_path_np, p_idx, p_row)
                        new_path_feas[p_idx] = bool(is_f)
                    path_dirty_touched = True
                else:
                    n_feas = 0
                    min_ready_log = 0.0
                    min_blocked_wait_log = 0.0
                    wait_adv_log = 0.0
                    cand_regrets = {}

                if endpoint_avail_ratios is not None:
                    src_ratio = endpoint_avail_ratios.get(flow.source, 0.0)
                    dst_ratio = endpoint_avail_ratios.get(flow.destination, 0.0)
                elif self.base_ep_ratios is not None:
                    src_ratio = self.base_ep_ratios.get(flow.source, 0.0)
                    dst_ratio = self.base_ep_ratios.get(flow.destination, 0.0)
                else:
                    src_ratio = float(new_flow[f_idx, 8])
                    dst_ratio = float(new_flow[f_idx, 9])

                f_row = _build_flow_feature_row(
                    snapshot,
                    flow,
                    src_ratio=src_ratio,
                    dst_ratio=dst_ratio,
                    use_lookahead=use_lookahead,
                    legacy_observability=legacy_obs,
                    n_feas=n_feas,
                    min_feas_ready_log=min_ready_log,
                    min_blocked_wait_log=min_blocked_wait_log,
                    wait_adv_log=wait_adv_log,
                    srv_hold_s=sh,
                    tar_hold_s=th,
                    readiness_cache=readiness_cache,
                )
                self.flow_rows[fid] = f_row
                _assign_row(new_flow, new_flow_np, f_idx, f_row)

                can_cancel = bool(allow_cancel and flow.target_path is not None)
                self.cur_has_cancel[f_idx] = can_cancel
                opts: list[Action] = [Action.keep()]
                if can_cancel:
                    opts.append(Action.cancel())
                if not is_acted:
                    opts.extend(a for a in base.actions[f_idx] if a.path)
                self.cur_actions[f_idx] = tuple(opts)

                held_edges = (
                    set()
                    if legacy_obs
                    else set(flow.service_path or ()).union(flow.target_path or ())
                )
                for d_idx in self.master_flow_demand_indices[f_idx]:
                    e_idx = self._master_demand_edge_idx_list[d_idx]
                    e = self.base_edges[e_idx]
                    is_active = (
                        (e in held_edges)
                        or (e in cand_regrets)
                        or (legacy_obs and not is_acted and any(e in p for p in valid_paths))
                    )
                    new_active_d[d_idx] = is_active
                    if is_active:
                        d_row = _build_demand_feature_row(
                            e,
                            flow,
                            srv_hold_s=sh,
                            tar_hold_s=th,
                            cand_edge_regrets=cand_regrets,
                            legacy_observability=legacy_obs,
                        )
                        _assign_row(new_demand_feat, new_dem_np, d_idx, d_row)

            pending = self._pending_mask
            cur_feas = new_path_feas if path_dirty_touched else self._path_feasible_mask
            assert pending is not None and cur_feas is not None
            path_active = pending[base.path_owner_flow] & (
                torch.ones_like(cur_feas) if legacy_obs else cur_feas
            )
            self._active_pe_mask = path_active[self.master_pe_path_idx]
            self.dirty_flows.clear()
            self.dirty_cand_flows.clear()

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
                legacy_observability=self.base_legacy_observability,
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

        assert self._pending_mask is not None
        assert self._active_demand_mask is not None
        assert self._active_pe_mask is not None
        assert self.master_pe_path_idx is not None
        assert self.master_pe_edge_idx is not None
        assert self.master_pe_demand_idx is not None
        assert self.master_pe_features is not None
        assert self.master_demand_flow_idx is not None
        assert self.master_demand_edge_idx is not None
        assert self.cur_demand_features is not None

        pending = self._pending_mask
        paths_mask = pending[base.path_owner_flow]
        active_d = self._active_demand_mask
        active_pe = self._active_pe_mask
        p_remap = paths_mask.long().cumsum(0) - 1
        d_remap = active_d.long().cumsum(0) - 1
        # 以下三个张量以零拷贝引用形式返回给调用方，下一次 _sync_dirty 修改前必须重新触发 COW
        self._cow_cloned.difference_update({"flow", "edge", "term"})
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
            pe_path_idx=p_remap[self.master_pe_path_idx[active_pe]],
            pe_edge_idx=self.master_pe_edge_idx[active_pe],
            pe_demand_idx=d_remap[self.master_pe_demand_idx[active_pe]],
            pe_features=self.master_pe_features[active_pe],
            demand_flow_idx=self.master_demand_flow_idx[active_d],
            demand_edge_idx=self.master_demand_edge_idx[active_d],
            edge_terminal_idx=base.edge_terminal_idx,
            flow_counts=base.flow_counts,
            has_cancel=tuple(self.cur_has_cancel),
            demand_features=self.cur_demand_features[active_d],
            legacy_observability=self.base_legacy_observability,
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
        同时保留其他流（含在服流、在建流与轮内已行动流）对焦点流竞争资源的持有需求消息。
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

        assert self._pending_mask is not None
        assert self._active_demand_mask is not None
        assert self._active_pe_mask is not None
        assert self.master_demand_flow_idx is not None
        assert self.master_demand_edge_idx is not None
        assert self.master_pe_path_idx is not None
        assert self.master_pe_edge_idx is not None
        assert self.master_pe_demand_idx is not None
        assert self.master_pe_features is not None
        assert self.cur_demand_features is not None

        if (
            _graph_fast is not None
            and os.environ.get("LEO_DISABLE_CPP_GRAPH") != "1"
            and self.cur_flow_features.device.type == "cpu"
        ):
            # 将只读特征与索引张量转为零拷贝连续 numpy 视图供 C++17 PEP 3118 缓冲接口直接读取
            xf = self.cur_flow_features.contiguous()
            xp = self.cur_path_features.contiguous()
            xe = self.cur_edge_features.contiguous()
            xt = self.cur_terminal_features.contiguous()
            xd = self.cur_demand_features.contiguous()
            po = base.path_owner_flow.contiguous()
            ps = base.path_action_slot.contiguous()
            pep = self.master_pe_path_idx.contiguous()
            pee = self.master_pe_edge_idx.contiguous()
            ped = self.master_pe_demand_idx.contiguous()
            pef = self.master_pe_features.contiguous()
            df = self.master_demand_flow_idx.contiguous()
            de = self.master_demand_edge_idx.contiguous()
            et = base.edge_terminal_idx.contiguous()
            pm = self._pending_mask.view(torch.uint8).contiguous()
            ad = self._active_demand_mask.view(torch.uint8).contiguous()
            ape = self._active_pe_mask.view(torch.uint8).contiguous()

            cpp_out = _graph_fast.slice_local_substep_cpp(
                int(flow_index),
                xf.numpy(), xp.numpy(), xe.numpy(), xt.numpy(), xd.numpy(),
                po.numpy(), ps.numpy(), pep.numpy(), pee.numpy(), ped.numpy(), pef.numpy(),
                df.numpy(), de.numpy(), et.numpy(), pm.numpy(), ad.numpy(), ape.numpy(),
            )
            if len(cpp_out) == 1:
                only_idx = cpp_out[0]
                local_graph = HeteroGraphInput(
                    flow_features=xf[only_idx : only_idx + 1].clone(),
                    path_features=xp.new_zeros((0, xp.shape[1])),
                    edge_features=xe.new_zeros((0, xe.shape[1])),
                    terminal_features=xt.new_zeros((0, xt.shape[1])),
                    global_features=base.global_features,
                    flow_ids=(base.flow_ids[only_idx],),
                    actions=(self.cur_actions[only_idx],),
                    path_owner_flow=po.new_zeros((0,)),
                    path_action_slot=ps.new_zeros((0,)),
                    pe_path_idx=pep.new_zeros((0,)),
                    pe_edge_idx=pee.new_zeros((0,)),
                    pe_demand_idx=ped.new_zeros((0,)),
                    pe_features=pef.new_zeros((0, pef.shape[1])),
                    demand_flow_idx=df.new_zeros((0,)),
                    demand_edge_idx=de.new_zeros((0,)),
                    edge_terminal_idx=et.new_zeros((0, 2)),
                    flow_counts=base.flow_counts,
                    has_cancel=(self.cur_has_cancel[only_idx],),
                    is_local_actor_graph=True,
                    demand_features=xd.new_zeros((0, HETERO_DEMAND_DIM)),
                    legacy_observability=self.base_legacy_observability,
                )
                return local_graph, 0

            (
                local_flow_idx,
                ba_xf, ba_xp, ba_xe, ba_xt, ba_xd,
                ba_po, ba_ps, ba_pep, ba_pee, ba_ped, ba_pef,
                ba_df, ba_de, ba_et, kept_f_indices,
                (nF, nP, nE, nT, nD, nM),
            ) = cpp_out
            local_graph = HeteroGraphInput(
                flow_features=_buf_to_tensor(ba_xf, nF, HETERO_FLOW_DIM, torch.float32),
                path_features=_buf_to_tensor(ba_xp, nP, HETERO_PATH_DIM, torch.float32),
                edge_features=_buf_to_tensor(ba_xe, nE, HETERO_EDGE_DIM, torch.float32),
                terminal_features=_buf_to_tensor(ba_xt, nT, HETERO_TERMINAL_DIM, torch.float32),
                global_features=base.global_features,
                flow_ids=tuple(base.flow_ids[i] for i in kept_f_indices),
                actions=tuple(self.cur_actions[i] for i in kept_f_indices),
                path_owner_flow=_buf_to_tensor(ba_po, nP, None, torch.long),
                path_action_slot=_buf_to_tensor(ba_ps, nP, None, torch.long),
                pe_path_idx=_buf_to_tensor(ba_pep, nM, None, torch.long),
                pe_edge_idx=_buf_to_tensor(ba_pee, nM, None, torch.long),
                pe_demand_idx=_buf_to_tensor(ba_ped, nM, None, torch.long),
                pe_features=_buf_to_tensor(ba_pef, nM, HETERO_PATH_EDGE_DIM, torch.float32),
                demand_flow_idx=_buf_to_tensor(ba_df, nD, None, torch.long),
                demand_edge_idx=_buf_to_tensor(ba_de, nD, None, torch.long),
                edge_terminal_idx=_buf_to_tensor(ba_et, nE, 2, torch.long),
                flow_counts=base.flow_counts,
                has_cancel=tuple(self.cur_has_cancel[i] for i in kept_f_indices),
                is_local_actor_graph=True,
                demand_features=_buf_to_tensor(ba_xd, nD, HETERO_DEMAND_DIM, torch.float32),
                legacy_observability=self.base_legacy_observability,
            )
            if os.environ.get("LEO_EXPERIMENT_DIRECT_ACTOR_BUFFERS") == "1":
                # 试验路径把切片输出的缓冲区直接交给 CPU Actor，避免将同一内存再次包装成 NumPy 视图。
                # 样本仍保留上面构建的张量，供 PPO 后续反传。该临时属性由 Actor 读取后立即释放。
                local_graph._direct_actor_buffers = (
                    (ba_xf, "f"), (ba_xp, "f"), (ba_xe, "f"), (ba_xt, "f"),
                    (ba_po, "q"), (ba_pep, "q"), (ba_pee, "q"), (ba_ped, "q"),
                    (ba_pef, "f"), (ba_df, "q"), (ba_de, "q"), (ba_et, "q"), (ba_xd, "f"),
                )
            return local_graph, int(local_flow_idx)

        pending = self._pending_mask
        d_active = self._active_demand_mask
        d_flow = self.master_demand_flow_idx
        d_edge = self.master_demand_edge_idx
        edge_terms = base.edge_terminal_idx
        dev = d_flow.device
        num_flows = self.cur_flow_features.shape[0]
        num_edges = self.cur_edge_features.shape[0]
        num_terms = self.cur_terminal_features.shape[0]

        own_d = d_active & (d_flow == flow_index)
        p_pending = pending[base.path_owner_flow]
        if not bool(own_d.any()) and not bool((p_pending & (base.path_owner_flow == flow_index)).any()):
            local_graph = HeteroGraphInput(
                flow_features=self.cur_flow_features[flow_index : flow_index + 1].clone(),
                path_features=self.cur_path_features.new_zeros((0, self.cur_path_features.shape[1])),
                edge_features=self.cur_edge_features.new_zeros((0, self.cur_edge_features.shape[1])),
                terminal_features=self.cur_terminal_features.new_zeros((0, self.cur_terminal_features.shape[1])),
                global_features=base.global_features,
                flow_ids=(base.flow_ids[flow_index],),
                actions=(self.cur_actions[flow_index],),
                path_owner_flow=base.path_owner_flow.new_zeros((0,)),
                path_action_slot=base.path_action_slot.new_zeros((0,)),
                pe_path_idx=self.master_pe_path_idx.new_zeros((0,)),
                pe_edge_idx=self.master_pe_edge_idx.new_zeros((0,)),
                pe_demand_idx=self.master_pe_demand_idx.new_zeros((0,)),
                pe_features=self.master_pe_features.new_zeros((0, self.master_pe_features.shape[1])),
                demand_flow_idx=d_flow.new_zeros((0,)),
                demand_edge_idx=d_edge.new_zeros((0,)),
                edge_terminal_idx=edge_terms.new_zeros((0, 2)),
                flow_counts=base.flow_counts,
                has_cancel=(self.cur_has_cancel[flow_index],),
                is_local_actor_graph=True,
                demand_features=self.cur_demand_features.new_zeros((0, HETERO_DEMAND_DIM)),
                legacy_observability=self.base_legacy_observability,
            )
            return local_graph, 0

        own_edges = d_edge[own_d]
        own_edge_mask = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
        own_edge_mask[own_edges] = True
        shares_resource = own_edge_mask[d_edge]
        if num_terms > 0 and own_edges.numel() > 0:
            if self._demand_terminals is None:
                self._demand_terminals = edge_terms.index_select(0, d_edge)
            own_term_mask = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
            own_term_mask[self._demand_terminals[own_d].flatten()] = True
            term0, term1 = self._demand_terminals.unbind(1)
            shares_resource |= own_term_mask[term0] | own_term_mask[term1]
        keep_d = d_active & shares_resource
        demand_ids = keep_d.nonzero().flatten()
        local_d_flows = d_flow.index_select(0, demand_ids)
        local_d_edges = d_edge.index_select(0, demand_ids)

        keep_f = torch.zeros((num_flows,), dtype=torch.bool, device=dev)
        keep_f[flow_index] = True
        keep_f[local_d_flows] = True
        keep_p = p_pending & keep_f[base.path_owner_flow]
        keep_pe = self._active_pe_mask & keep_d[self.master_pe_demand_idx]
        hop_ids = keep_pe.nonzero().flatten()
        keep_e = torch.zeros((num_edges,), dtype=torch.bool, device=dev)
        keep_e[local_d_edges] = True
        edge_ids = keep_e.nonzero().flatten()
        local_edge_terms = edge_terms.index_select(0, edge_ids)
        keep_t = torch.zeros((num_terms,), dtype=torch.bool, device=dev)
        if num_terms > 0 and edge_ids.numel() > 0:
            keep_t[local_edge_terms.flatten()] = True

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
            pe_path_idx=p_map.index_select(0, self.master_pe_path_idx.index_select(0, hop_ids)),
            pe_edge_idx=e_map.index_select(0, self.master_pe_edge_idx.index_select(0, hop_ids)),
            pe_demand_idx=d_map.index_select(0, self.master_pe_demand_idx.index_select(0, hop_ids)),
            pe_features=self.master_pe_features.index_select(0, hop_ids),
            demand_flow_idx=f_map.index_select(0, local_d_flows),
            demand_edge_idx=e_map.index_select(0, local_d_edges),
            edge_terminal_idx=t_map[local_edge_terms],
            flow_counts=base.flow_counts,
            has_cancel=tuple(self.cur_has_cancel[i] for i in kept_f_indices),
            is_local_actor_graph=True,
            demand_features=self.cur_demand_features.index_select(0, demand_ids),
            legacy_observability=self.base_legacy_observability,
        )
        return local_graph, int(f_map[flow_index])


def _try_build_round_graph_cpp(
    snapshot: Snapshot,
    *,
    allow_cancel: bool,
    use_lookahead: bool,
    compact_edges: bool,
    endpoint_avail_ratios: dict[int, float] | None,
    round_cache: RoundGraphCache | None,
    eff_legacy: bool,
    horizon: float,
    channel_slots: int | None,
    occ_slots: dict[Edge, int],
    term_index: dict[tuple[int, int], Edge],
    occupied_terminals: set[tuple[int, int]],
    sorted_links: list[tuple[Edge, object]],
    ep_ratios: dict[int, float] | None,
) -> HeteroGraphInput | None:
    """使用 C++17 整数索引化内核构建整轮异构图（以及首轮主缓存表）；遇异常边界时返回 None 安全回退。"""
    if (
        _graph_fast is None
        or os.environ.get("LEO_DISABLE_CPP_GRAPH") == "1"
        or eff_legacy
        or (round_cache is not None and round_cache.base is not None)
    ):
        return None
    if snapshot.flows and occ_slots is not snapshot.occupied_slots:
        # 合成快照未预填 occupied_slots/occupied_terminals 时回退纯 Python 以保持历史测试语义一致
        return None
    if not occupied_terminals and term_index:
        occupied_terminals = set(term_index)

    sorted_terminals = sorted({t for e, _ in sorted_links for t in e.endpoints})
    terminal_to_idx = {t: idx for idx, t in enumerate(sorted_terminals)}
    edge_to_idx = {e: idx for idx, (e, _) in enumerate(sorted_links)}

    sorted_flows = sorted(snapshot.flows.items())
    # 校验相关持有/候选/占用边均存在索引及合法距离，确保 C++ 侧零异常处理
    for e, state in sorted_links:
        if state.status == LinkStatus.OFF and e not in snapshot.pat_descriptors:
            pat_d = snapshot.pat_duration_s.get(e)
            if pat_d is None or not math.isfinite(pat_d) or pat_d < 0:
                return None

    node_total_edges: dict[int, int] = {}
    node_avail_edges: dict[int, int] = {}
    avail_map = snapshot.available
    dist_map = snapshot.distance_m
    omega_map = snapshot.angular_rate_rad_s
    life_map = snapshot.future_lifetime
    desc_map = snapshot.pat_descriptors
    elap_map = snapshot.pat_elapsed_s
    pdur_map = snapshot.pat_duration_s
    occ_map = snapshot.occupied_slots
    act_map = snapshot.active_slots
    gnd_nodes = snapshot.ground_nodes

    ei_arr = array("i")
    ej_arr = array("i")
    et0_arr = array("i")
    et1_arr = array("i")
    st_arr = array("i")
    av_arr = bytearray()
    occ_arr = array("i")
    act_arr = array("i")
    gsl_arr = bytearray()
    hdesc_arr = bytearray()
    msc_arr = array("i")
    dist_arr = array("d")
    omg_arr = array("d")
    life_arr = array("d")
    rpat_arr = array("d")
    elap_arr = array("d")
    pdur_arr = array("d")
    scp_arr = array("d")
    scfs_arr = array("d")

    max_node = 0
    for n in gnd_nodes:
        if n > max_node:
            max_node = n

    for e, state in sorted_links:
        avail = bool(avail_map.get(e, False))
        if not compact_edges:
            for n in (e.i, e.j):
                node_total_edges[n] = node_total_edges.get(n, 0) + 1
                if avail:
                    node_avail_edges[n] = node_avail_edges.get(n, 0) + 1
        t0, t1 = e.endpoints
        ei_arr.append(e.i)
        ej_arr.append(e.j)
        if e.j > max_node:
            max_node = e.j
        et0_arr.append(terminal_to_idx[t0])
        et1_arr.append(terminal_to_idx[t1])
        st_code = 2 if state.status == LinkStatus.ACTIVE else (1 if state.status == LinkStatus.PAT else 0)
        st_arr.append(st_code)
        av_arr.append(1 if avail else 0)
        occ_arr.append(int(occ_map.get(e, 0)))
        act_arr.append(int(act_map.get(e, 0)))
        gsl_arr.append(1 if (e.i in gnd_nodes or e.j in gnd_nodes) else 0)
        desc = desc_map.get(e)
        if desc is not None:
            hdesc_arr.append(1)
            msc_arr.append(int(desc.max_scans))
            scp_arr.append(float(desc.scan_success_prob))
            scfs_arr.append(float(desc.scan_fail_s))
        else:
            hdesc_arr.append(0)
            msc_arr.append(0)
            scp_arr.append(1.0)
            scfs_arr.append(1.0)
        dist_arr.append(float(dist_map.get(e, 0.0)))
        omg_arr.append(max(0.0, float(omega_map.get(e, 0.0))))
        life_arr.append(float(life_map.get(e, 0.0)) if use_lookahead else 0.0)
        rpat_arr.append(float(state.remaining_pat))
        elap_arr.append(float(elap_map.get(e, 0.0)) if st_code == 1 else 0.0)
        pdur_arr.append(float(pdur_map.get(e, 0.0)))

    t_node_arr = array("i")
    t_slot_arr = array("i")
    t_occ_arr = bytearray()
    t_owner_arr = array("i")
    for t in sorted_terminals:
        t_node_arr.append(t[0])
        t_slot_arr.append(t[1])
        if t[0] > max_node:
            max_node = t[0]
        t_occ_arr.append(1 if t in occupied_terminals else 0)
        own_e = term_index.get(t)
        if own_e is not None:
            oe_idx = edge_to_idx.get(own_e)
            if oe_idx is None:
                return None
            t_owner_arr.append(oe_idx)
        else:
            t_owner_arr.append(-1)

    is_cache_init = round_cache is not None and round_cache.base is None
    acted_set = round_cache.acted if round_cache is not None else ()
    flow_ids: list[int] = []
    action_lists: list[tuple[Action, ...]] = []
    has_cancel_list: list[bool] = []
    flow_valid_paths: list[tuple[Path, ...]] = []
    flow_path_ranges: list[tuple[int, int]] = []

    f_src_arr = array("i")
    f_dst_arr = array("i")
    f_ever_arr = bytearray()
    f_acted_arr = bytearray()
    f_rem_arr = array("d")
    f_tot_arr = array("d")
    f_rate_arr = array("d")
    f_arr_arr = array("d")
    f_sr_arr = array("d")
    f_dr_arr = array("d")

    srv_off = array("i", [0])
    srv_e = array("i")
    tar_off = array("i", [0])
    tar_e = array("i")
    fp_off = array("i", [0])
    pe_off = array("i", [0])
    pe_ids = array("i")
    cand_map = snapshot.candidates

    for fid, flow in sorted_flows:
        flow_ids.append(fid)
        if flow.source > max_node:
            max_node = flow.source
        if flow.destination > max_node:
            max_node = flow.destination
        f_src_arr.append(flow.source)
        f_dst_arr.append(flow.destination)
        f_ever_arr.append(1 if flow.ever_served else 0)
        f_acted_arr.append(1 if fid in acted_set else 0)
        f_rem_arr.append(float(flow.remaining_data))
        f_tot_arr.append(float(flow.total_data))
        f_rate_arr.append(float(flow.rate))
        f_arr_arr.append(float(flow.arrival_time))
        if ep_ratios is not None:
            f_sr_arr.append(float(ep_ratios.get(flow.source, 0.0)))
            f_dr_arr.append(float(ep_ratios.get(flow.destination, 0.0)))
        else:
            f_sr_arr.append(
                node_avail_edges.get(flow.source, 0) / max(1, node_total_edges.get(flow.source, 1))
            )
            f_dr_arr.append(
                node_avail_edges.get(flow.destination, 0) / max(1, node_total_edges.get(flow.destination, 1))
            )

        if flow.service_path:
            for e in flow.service_path:
                ei = edge_to_idx.get(e)
                if ei is None:
                    return None
                srv_e.append(ei)
        srv_off.append(len(srv_e))

        if flow.target_path:
            for e in flow.target_path:
                ei = edge_to_idx.get(e)
                if ei is None:
                    return None
                tar_e.append(ei)
        tar_off.append(len(tar_e))

        options: list[Action] = [Action.keep()]
        can_cancel = bool(allow_cancel and flow.target_path is not None)
        has_cancel_list.append(can_cancel)
        if can_cancel:
            options.append(Action.cancel())

        unique_paths = dict.fromkeys(cand_map.get(fid, []))
        valid_paths = tuple(
            p for p in unique_paths
            if p and all(avail_map.get(e, False) for e in p)
            and (p != flow.target_path and (p != flow.service_path or flow.target_path is not None))
        )
        flow_valid_paths.append(valid_paths)
        p_start = fp_off[-1]
        for path in valid_paths:
            options.append(Action.route(path))
            for e in path:
                ei = edge_to_idx.get(e)
                if ei is None:
                    return None
                pe_ids.append(ei)
            pe_off.append(len(pe_ids))
            if is_cache_init:
                for edge in path:
                    round_cache.flows_by_cand_edge[edge].add(fid)
                    for t in edge.endpoints:
                        round_cache.flows_by_cand_term[t].add(fid)
        fp_off.append(len(pe_off) - 1)
        flow_path_ranges.append((p_start, fp_off[-1]))
        action_lists.append(tuple(options))

    is_gnd_node = bytearray(max_node + 1)
    for n in gnd_nodes:
        is_gnd_node[n] = 1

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

    cpp_res = _graph_fast.build_round_graph_cpp(
        float(snapshot.time),
        float(horizon),
        float(snapshot.delta_t),
        float(snapshot.light_speed),
        float(snapshot.relay_processing_s),
        -1 if channel_slots is None else int(channel_slots),
        snapshot.switch_protocol == "make_before_break",
        bool(use_lookahead),
        bool(is_cache_init),
        bool(gnd_nodes),
        ei_arr, ej_arr, et0_arr, et1_arr, st_arr, av_arr, occ_arr, act_arr,
        gsl_arr, hdesc_arr, msc_arr, dist_arr, omg_arr, life_arr,
        rpat_arr, elap_arr, pdur_arr, scp_arr, scfs_arr,
        t_node_arr, t_slot_arr, t_occ_arr, t_owner_arr, is_gnd_node,
        f_src_arr, f_dst_arr, f_ever_arr, f_acted_arr,
        f_rem_arr, f_tot_arr, f_rate_arr, f_arr_arr, f_sr_arr, f_dr_arr,
        srv_off, srv_e, tar_off, tar_e, fp_off, pe_off, pe_ids,
    )
    (
        ba_term, ba_edge, ba_et, ba_flow, ba_path, ba_pof, ba_pas, ba_pfeas, ba_fholds,
        ba_adf, ba_ade, ba_adfeat, ba_apep, ba_apee, ba_aped, ba_apef,
        master_tup,
        (nAD, nAPE, nMD, nMPE, nP, nT),
    ) = cpp_res

    nE = len(sorted_links)
    nF = len(flow_ids)
    graph = HeteroGraphInput(
        flow_features=_buf_to_tensor(ba_flow, nF, HETERO_FLOW_DIM, torch.float32),
        path_features=_buf_to_tensor(ba_path, nP, HETERO_PATH_DIM, torch.float32),
        edge_features=_buf_to_tensor(ba_edge, nE, HETERO_EDGE_DIM, torch.float32),
        terminal_features=_buf_to_tensor(ba_term, nT, HETERO_TERMINAL_DIM, torch.float32),
        global_features=global_features,
        flow_ids=tuple(flow_ids),
        actions=tuple(action_lists),
        path_owner_flow=_buf_to_tensor(ba_pof, nP, None, torch.long),
        path_action_slot=_buf_to_tensor(ba_pas, nP, None, torch.long),
        pe_path_idx=_buf_to_tensor(ba_apep, nAPE, None, torch.long),
        pe_edge_idx=_buf_to_tensor(ba_apee, nAPE, None, torch.long),
        pe_demand_idx=_buf_to_tensor(ba_aped, nAPE, None, torch.long),
        pe_features=_buf_to_tensor(ba_apef, nAPE, HETERO_PATH_EDGE_DIM, torch.float32),
        demand_flow_idx=_buf_to_tensor(ba_adf, nAD, None, torch.long),
        demand_edge_idx=_buf_to_tensor(ba_ade, nAD, None, torch.long),
        edge_terminal_idx=_buf_to_tensor(ba_et, nE, 2, torch.long),
        flow_counts=(nF, waiting, interrupted),
        has_cancel=tuple(has_cancel_list),
        demand_features=_buf_to_tensor(ba_adfeat, nAD, HETERO_DEMAND_DIM, torch.float32),
        legacy_observability=eff_legacy,
    )

    if is_cache_init:
        assert round_cache is not None and master_tup is not None
        (
            ba_mdf, ba_mde, ba_mdfeat, ba_mactd,
            ba_mpep, ba_mpee, ba_mped, ba_mpef, ba_mactpe, ba_mfdoff,
        ) = master_tup
        round_cache.base = graph
        round_cache.base_edges = tuple(edge_to_idx)
        round_cache.base_edge_to_idx = dict(edge_to_idx)
        round_cache.base_terminals = tuple(sorted_terminals)
        round_cache.base_term_to_idx = dict(terminal_to_idx)
        round_cache.base_flow_to_idx = {fid: idx for idx, fid in enumerate(flow_ids)}
        round_cache.base_flow_path_range = flow_path_ranges
        round_cache.base_flow_valid_paths = flow_valid_paths
        round_cache.base_ep_ratios = ep_ratios
        round_cache.base_allow_cancel = allow_cancel
        round_cache.base_use_lookahead = use_lookahead
        round_cache.base_compact_edges = compact_edges
        round_cache.base_legacy_observability = eff_legacy

        round_cache.master_demand_flow_idx = _buf_to_tensor(ba_mdf, nMD, None, torch.long)
        master_de_t = _buf_to_tensor(ba_mde, nMD, None, torch.long)
        round_cache.master_demand_edge_idx = master_de_t
        round_cache._master_demand_edge_idx_list = master_de_t.tolist()
        fd_off_mv = memoryview(ba_mfdoff).cast("i")
        round_cache.master_flow_demand_indices = [
            list(range(fd_off_mv[idx], fd_off_mv[idx + 1])) for idx in range(nF)
        ]
        round_cache.master_pe_path_idx = _buf_to_tensor(ba_mpep, nMPE, None, torch.long)
        round_cache.master_pe_edge_idx = _buf_to_tensor(ba_mpee, nMPE, None, torch.long)
        round_cache.master_pe_demand_idx = _buf_to_tensor(ba_mped, nMPE, None, torch.long)
        round_cache.master_pe_features = _buf_to_tensor(ba_mpef, nMPE, HETERO_PATH_EDGE_DIM, torch.float32)

        round_cache.cur_flow_features = graph.flow_features
        round_cache.cur_path_features = graph.path_features
        round_cache.cur_edge_features = graph.edge_features
        round_cache.cur_terminal_features = graph.terminal_features
        round_cache.cur_demand_features = _buf_to_tensor(ba_mdfeat, nMD, HETERO_DEMAND_DIM, torch.float32)
        round_cache.cur_has_cancel = list(graph.has_cancel)
        round_cache.cur_actions = list(graph.actions)
        fh_mv = memoryview(ba_fholds).cast("d")
        round_cache.flow_holds = {
            flow_ids[idx]: (fh_mv[2 * idx], fh_mv[2 * idx + 1]) for idx in range(nF)
        }
        round_cache._cow_cloned.clear()
        round_cache._pending_mask = torch.tensor(
            [fid not in round_cache.acted for fid in flow_ids], dtype=torch.bool
        )
        round_cache._path_feasible_mask = _buf_to_tensor(ba_pfeas, nP, None, torch.bool)
        round_cache._active_demand_mask = _buf_to_tensor(ba_mactd, nMD, None, torch.bool)
        round_cache._active_pe_mask = _buf_to_tensor(ba_mactpe, nMPE, None, torch.bool)
    return graph


def build_hetero_graph(
    snapshot: Snapshot,
    *,
    allow_cancel: bool = True,
    use_lookahead: bool = True,
    compact_edges: bool = False,
    endpoint_avail_ratios: dict[int, float] | None = None,
    readiness_cache: dict | None = None,
    round_cache: RoundGraphCache | None = None,
    legacy_observability: bool = False,
) -> HeteroGraphInput:
    """将当前快照构建为支持式(29)–(30)双通路消息传递的异构拓扑信息图。"""
    horizon = max(float(snapshot.horizon), 1e-6)
    channel_slots = snapshot.channel_slots
    slot_denom = max(channel_slots if channel_slots is not None else 4, 1)
    occ_slots, term_index = _resolve_occupancy(snapshot)

    if round_cache is not None and round_cache.base is not None:
        eff_legacy = round_cache.base_legacy_observability
    else:
        eff_legacy = legacy_observability

    # 1. 构建终端硬件节点及其物理状态特征 x_t 与物理边持有释放缓存
    occupied_terminals: set[tuple[int, int]] = set()
    node_total_edges: dict[int, int] = {}
    node_avail_edges: dict[int, int] = {}
    if compact_edges:
        if len(snapshot.links) > 500:
            relevant_edges = {
                e
                for e in snapshot.occupied_slots
                if e in snapshot.links and snapshot.links[e].status != LinkStatus.OFF
            }
            if snapshot.occupied_terminals is not None:
                occupied_terminals = set(snapshot.occupied_terminals)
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

    # 非 legacy 首轮/独立建图优先走 C++17 整数索引化内核（精确对齐下行 Python 参考实现）
    if not eff_legacy and (round_cache is None or round_cache.base is None):
        cpp_graph = _try_build_round_graph_cpp(
            snapshot,
            allow_cancel=allow_cancel,
            use_lookahead=use_lookahead,
            compact_edges=compact_edges,
            endpoint_avail_ratios=endpoint_avail_ratios,
            round_cache=round_cache,
            eff_legacy=eff_legacy,
            horizon=horizon,
            channel_slots=channel_slots,
            occ_slots=occ_slots,
            term_index=term_index,
            occupied_terminals=occupied_terminals,
            sorted_links=sorted_links,
            ep_ratios=ep_ratios,
        )
        if cpp_graph is not None:
            return cpp_graph

    if eff_legacy:
        edge_holds_all: dict[Edge, list[float]] = {}
        flow_holds_all: dict[int, tuple[float, float]] = {}
    else:
        edge_holds_all, flow_holds_all = _compute_all_edge_holder_releases(
            snapshot, use_lookahead=use_lookahead, readiness_cache=readiness_cache
        )
        # 确保被持有边占用但未列入 occupied_terminals 的终端在合成快照下也能被标出
        if not occupied_terminals and term_index:
            occupied_terminals = set(term_index)

    sorted_terminals = sorted({t for e, _ in sorted_links for t in e.endpoints})
    terminal_to_idx = {t: idx for idx, t in enumerate(sorted_terminals)}
    term_rows = [
        _build_terminal_row(
            snapshot,
            t,
            is_occupied=(t in occupied_terminals),
            term_edge=term_index.get(t),
            occupied_slots=occ_slots,
            slot_denom=slot_denom,
            legacy_observability=eff_legacy,
            edge_holds=edge_holds_all,
        )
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
            row = _build_edge_feature_row(
                snapshot,
                e,
                state,
                horizon=horizon,
                channel_slots=channel_slots,
                slot_denom=slot_denom,
                use_lookahead=use_lookahead,
                legacy_observability=eff_legacy,
                edge_holds=edge_holds_all,
            )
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

    # 若走 RoundGraphCache 二次构建路径，同步脏行后直接映射主表输出
    if round_cache is not None and round_cache.base is not None:
        round_cache._sync_dirty(
            snapshot,
            use_lookahead=use_lookahead,
            allow_cancel=allow_cancel,
            compact_edges=compact_edges,
            endpoint_avail_ratios=ep_ratios,
            readiness_cache=readiness_cache,
        )

    # 3. 构建业务流节点 x_f、候选路径节点 x_{fP} 与去重 (flow, edge) 需求对
    flow_ids: list[int] = []
    flow_rows: list[list[float]] = []
    action_lists: list[tuple[Action, ...]] = []
    has_cancel_list: list[bool] = []
    path_rows: list[list[float]] = []
    path_owner_flow: list[int] = []
    path_action_slot: list[int] = []
    path_feasible_flags: list[bool] = []
    flow_path_ranges: list[tuple[int, int]] = []
    flow_valid_paths: list[tuple[Path, ...]] = []

    # 构建当前活跃表与（构建轮首缓存时的）全集主表
    pe_path_idx: list[int] = []
    pe_edge_idx: list[int] = []
    pe_demand_idx: list[int] = []
    pe_feat_rows: list[list[float]] = []
    demand_flow_idx: list[int] = []
    demand_edge_idx: list[int] = []
    demand_feat_rows: list[list[float]] = []

    master_pe_path_idx: list[int] = []
    master_pe_edge_idx: list[int] = []
    master_pe_demand_idx: list[int] = []
    master_pe_feat_rows: list[list[float]] = []
    master_demand_flow_idx: list[int] = []
    master_demand_edge_idx: list[int] = []
    master_demand_feat_rows: list[list[float]] = []
    master_demand_key_to_idx: dict[tuple[int, int], int] = {}
    master_flow_demand_indices: list[list[int]] = []
    master_active_d: list[bool] = []
    master_active_pe: list[bool] = []

    path_keys: list[tuple[int, Path]] = []
    is_cache_init = round_cache is not None and round_cache.base is None

    for f_idx, (fid, flow) in enumerate(sorted(snapshot.flows.items())):
        flow_ids.append(fid)
        options: list[Action] = [Action.keep()]
        can_cancel = bool(allow_cancel and flow.target_path is not None)
        has_cancel_list.append(can_cancel)
        if can_cancel:
            options.append(Action.cancel())

        if round_cache is not None and round_cache.base is not None:
            original = round_cache.base.actions[f_idx]
            valid_paths = () if fid in round_cache.acted else tuple(a.path for a in original if a.path)
        else:
            unique_paths = dict.fromkeys(snapshot.candidates.get(fid, []))
            valid_paths = tuple(
                p for p in unique_paths
                if p and all(snapshot.available.get(e, False) for e in p)
                and (p != flow.target_path and (p != flow.service_path or flow.target_path is not None))
            )
        flow_valid_paths.append(valid_paths)

        sh, th = flow_holds_all.get(fid, (0.0, 0.0))
        if ep_ratios is not None:
            src_ratio = ep_ratios.get(flow.source, 0.0)
            dst_ratio = ep_ratios.get(flow.destination, 0.0)
        else:
            src_ratio = node_avail_edges.get(flow.source, 0) / max(1, node_total_edges.get(flow.source, 1))
            dst_ratio = node_avail_edges.get(flow.destination, 0) / max(1, node_total_edges.get(flow.destination, 1))

        # 计算该流全部候选路径特征、可行性、受阻等待摘要与绕行机会成本
        (
            p_rows_f,
            feas_flags_f,
            n_feas_f,
            min_ready_log_f,
            min_blocked_wait_log_f,
            wait_adv_log_f,
            cand_regrets_f,
        ) = _compute_flow_path_and_demand_stats(
            snapshot,
            flow,
            valid_paths,
            use_lookahead=use_lookahead,
            legacy_observability=eff_legacy,
            occupied_slots=occ_slots,
            term_index=term_index,
            edge_holds=edge_holds_all,
            srv_hold_s=sh,
            tar_hold_s=th,
            readiness_cache=readiness_cache,
        )

        f_row = round_cache.flow_rows.get(fid) if round_cache is not None else None
        if f_row is None:
            f_row = _build_flow_feature_row(
                snapshot,
                flow,
                src_ratio=src_ratio,
                dst_ratio=dst_ratio,
                use_lookahead=use_lookahead,
                legacy_observability=eff_legacy,
                n_feas=n_feas_f,
                min_feas_ready_log=min_ready_log_f,
                min_blocked_wait_log=min_blocked_wait_log_f,
                wait_adv_log=wait_adv_log_f,
                srv_hold_s=sh,
                tar_hold_s=th,
                readiness_cache=readiness_cache,
            )
            if round_cache is not None:
                round_cache.flow_rows[fid] = f_row
        flow_rows.append(f_row)

        p_start = len(path_rows)
        for local_k, path in enumerate(valid_paths):
            slot = len(options)
            options.append(Action.route(path))
            p_idx = len(path_rows)
            path_owner_flow.append(f_idx)
            path_action_slot.append(slot)
            is_f = feas_flags_f[local_k]
            path_feasible_flags.append(is_f)
            key = (fid, path)
            p_row = round_cache.path_rows.get(key) if round_cache is not None else None
            if p_row is None:
                p_row = p_rows_f[local_k]
                if round_cache is not None:
                    round_cache.path_rows[key] = p_row
            if is_cache_init:
                for edge in path:
                    round_cache.paths_by_edge[edge].add(key)
                    round_cache.flows_by_cand_edge[edge].add(fid)
                    for t in edge.endpoints:
                        round_cache.flows_by_cand_term[t].add(fid)
            path_rows.append(p_row)
            if is_cache_init:
                path_keys.append(key)
        flow_path_ranges.append((p_start, len(path_rows)))
        action_lists.append(tuple(options))

        if round_cache is not None and round_cache.base is not None:
            continue

        # 按固定 (f_idx, e_idx) 规范顺序收集本流的全部持有边与候选边，保证从头构建与增量切片顺序严格一致
        held_edges = set() if eff_legacy else set(flow.service_path or ()).union(flow.target_path or ())
        cand_edges_all = {e for path in valid_paths for e in path}
        all_flow_edges = sorted(held_edges | cand_edges_all, key=lambda e: edge_to_idx[e])

        f_master_d: list[int] = []
        edge_to_active_d_idx: dict[int, int] = {}
        edge_to_master_d_idx: dict[int, int] = {}
        for e in all_flow_edges:
            e_idx = edge_to_idx[e]
            is_active = (
                (e in held_edges)
                or (e in cand_regrets_f)
                or (eff_legacy and e in cand_edges_all)
            )
            d_row = _build_demand_feature_row(
                e,
                flow,
                srv_hold_s=sh,
                tar_hold_s=th,
                cand_edge_regrets=cand_regrets_f,
                legacy_observability=eff_legacy,
            )
            if is_cache_init:
                md_idx = len(master_demand_flow_idx)
                master_demand_flow_idx.append(f_idx)
                master_demand_edge_idx.append(e_idx)
                master_demand_feat_rows.append(d_row)
                master_demand_key_to_idx[(f_idx, e_idx)] = md_idx
                f_master_d.append(md_idx)
                master_active_d.append(is_active)
                edge_to_master_d_idx[e_idx] = md_idx
            if is_active:
                ad_idx = len(demand_flow_idx)
                demand_flow_idx.append(f_idx)
                demand_edge_idx.append(e_idx)
                demand_feat_rows.append(d_row)
                edge_to_active_d_idx[e_idx] = ad_idx
        if is_cache_init:
            master_flow_demand_indices.append(f_master_d)

        # 构建路径—物理边关联表（活跃表仅含可行候选，主表含轮首所有有效候选）
        for local_k, path in enumerate(valid_paths):
            p_idx = p_start + local_k
            is_f = feas_flags_f[local_k]
            hops = len(path)
            denom = max(hops, 1)
            for hop_pos, e in enumerate(path):
                e_idx = edge_to_idx[e]
                pe_f = [
                    hop_pos / denom,
                    (hop_pos + 1) / denom,
                    1.0 / denom,
                    float(hop_pos == 0 or hop_pos == hops - 1),
                ]
                if is_cache_init:
                    master_pe_path_idx.append(p_idx)
                    master_pe_edge_idx.append(e_idx)
                    master_pe_demand_idx.append(edge_to_master_d_idx[e_idx])
                    master_pe_feat_rows.append(pe_f)
                    master_active_pe.append(True if eff_legacy else is_f)
                if eff_legacy or is_f:
                    pe_path_idx.append(p_idx)
                    pe_edge_idx.append(e_idx)
                    pe_demand_idx.append(edge_to_active_d_idx[e_idx])
                    pe_feat_rows.append(pe_f)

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
            demand_features=(
                torch.tensor(demand_feat_rows, dtype=torch.float32)
                if demand_feat_rows else torch.zeros((0, HETERO_DEMAND_DIM), dtype=torch.float32)
            ),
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
        legacy_observability=eff_legacy,
    )

    if is_cache_init:
        assert round_cache is not None
        round_cache.base = graph
        round_cache.base_edges = tuple(edge_to_idx)
        round_cache.base_edge_to_idx = dict(edge_to_idx)
        round_cache.base_terminals = tuple(sorted_terminals)
        round_cache.base_term_to_idx = dict(terminal_to_idx)
        round_cache.base_flow_to_idx = {fid: idx for idx, fid in enumerate(flow_ids)}
        round_cache.base_path_keys = path_keys
        round_cache.base_path_to_idx = {k: idx for idx, k in enumerate(path_keys)}
        round_cache.base_flow_path_range = flow_path_ranges
        round_cache.base_flow_valid_paths = flow_valid_paths
        round_cache.base_ep_ratios = ep_ratios
        round_cache.base_allow_cancel = allow_cancel
        round_cache.base_use_lookahead = use_lookahead
        round_cache.base_compact_edges = compact_edges
        round_cache.base_legacy_observability = eff_legacy

        round_cache.master_demand_flow_idx = torch.tensor(master_demand_flow_idx, dtype=torch.long)
        round_cache.master_demand_edge_idx = torch.tensor(master_demand_edge_idx, dtype=torch.long)
        round_cache._master_demand_edge_idx_list = list(master_demand_edge_idx)
        round_cache.master_demand_key_to_idx = master_demand_key_to_idx
        round_cache.master_flow_demand_indices = master_flow_demand_indices
        round_cache.master_pe_path_idx = torch.tensor(master_pe_path_idx, dtype=torch.long)
        round_cache.master_pe_edge_idx = torch.tensor(master_pe_edge_idx, dtype=torch.long)
        round_cache.master_pe_demand_idx = torch.tensor(master_pe_demand_idx, dtype=torch.long)
        round_cache.master_pe_features = (
            torch.tensor(master_pe_feat_rows, dtype=torch.float32)
            if master_pe_feat_rows
            else torch.zeros((0, HETERO_PATH_EDGE_DIM), dtype=torch.float32)
        )

        round_cache.cur_flow_features = graph.flow_features
        round_cache.cur_path_features = graph.path_features
        round_cache.cur_edge_features = graph.edge_features
        round_cache.cur_terminal_features = graph.terminal_features
        round_cache.cur_demand_features = (
            torch.tensor(master_demand_feat_rows, dtype=torch.float32)
            if master_demand_feat_rows
            else torch.zeros((0, HETERO_DEMAND_DIM), dtype=torch.float32)
        )
        round_cache.cur_has_cancel = list(graph.has_cancel)
        round_cache.cur_actions = list(graph.actions)
        round_cache.flow_holds = dict(flow_holds_all)
        round_cache._cow_cloned.clear()
        round_cache._pending_mask = torch.tensor(
            [fid not in round_cache.acted for fid in flow_ids], dtype=torch.bool
        )
        round_cache._path_feasible_mask = torch.tensor(path_feasible_flags, dtype=torch.bool)
        round_cache._active_demand_mask = torch.tensor(master_active_d, dtype=torch.bool)
        round_cache._active_pe_mask = torch.tensor(master_active_pe, dtype=torch.bool)
    return graph
