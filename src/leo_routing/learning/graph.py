"""将同一决策快照转换为流—动作路径—物理链路—终端关系图。

本模块只读取当前状态与可预测几何，不读取未来实际业务到达。
为先验证学习闭环，所有 Actor 共享完整图；这尚不是通信受限的局部
执行实现。后续可在此处加入每条流的可见子图与消息传播范围约束。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from leo_routing.core.candidates import path_readiness_features
from leo_routing.core.models import Action, LinkStatus, Snapshot


FEATURE_DIM = 20
"""同构/统一注意力图节点特征总维度（共 20 维）。

- `[0..4]` 节点类型独热编码（`0` 全局、`1` 流、`2` 动作、`3` 链路、`4` 终端）
- `[5..14]` 各节点类型的物理特征槽位（不足部分补 `0.0`）：
  - 全局(`0`)：`[5..6]` 主周期 `sin/cos`、`[7]` `log1p(horizon)`、`[8]` `log1p(流数)`、`[9]` `log1p(链路数)`、`[10..13]` 前 2 个外生相位 `sin/cos`
  - 流(`1`)：`[5]` `log1p(剩余数据)/20`、`[6]` `log1p(速率)/20`、`[7]` `log1p(已等待时长)`、`[8]` `log1p(理想剩余传输时长)`、`[9]` `ever_served`、`[10]` 存在 `service_path`、`[11]` 存在 `target_path`
  - 动作(`2`)：`[5]` `is_keep`、`[6]` `is_reject`、`[7]` 含路径动作标志、`[8]` 跳数`/10`、`[9]` `ACTIVE` 占比、`[10]` `PAT` 占比、`[11]` 最大剩余 `PAT/horizon`、`[12]` 最小剩余寿命`/horizon`、`[13]` 总距离`/1e7`、`[14]` `is_cancel`
  - 链路(`3`)：`[5..7]` `OFF/PAT/ACTIVE` 独热、`[8]` 剩余 `PAT/horizon`（截断至 10）、`[9]` 可用标志、`[10]` 剩余寿命`/horizon`、`[11]` 距离`/1e7`、`[12]` 含地面站标志、`[13]` `log1p(已占槽位)`、`[14]` `log1p(剩余槽位)`
  - 终端(`4`)：`[5]` 被非 `OFF` 链路占用、`[6]` 属于地面站、`[7]` 卫星 GSL 专用 4 号终端
- `[15..19]` 预留补零位（固定为 `0.0`）
"""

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
- `[13]` 在建目标路径 `target_path` 条件期望联合就绪时长对数 `log1p(expected_ready_s)`（无 `target_path` 时为 `0.0`）
- `[14]` 在建目标路径 `target_path` 条件联合就绪时长 P90 分位数对数 `log1p(p90_ready_s)`（无 `target_path` 时为 `0.0`）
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
- `[8]` 条件期望联合就绪时长对数 `log1p(expected_ready_s)`
- `[9]` 条件联合就绪时长 P90 分位数对数 `log1p(p90_ready_s)`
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
class GraphInput:
    """一个时刻的变长图及动作索引；不使用固定最大流数进行填充。"""

    features: torch.Tensor
    """节点特征矩阵，形状 `(N_nodes, 20)`。

    - `[0..4]` 节点类型独热编码（全局/流/动作/链路/终端）
    - `[5..14]` 各类型对应的物理属性槽位（详见 `FEATURE_DIM`）
    - `[15..19]` 预留补零位
    """
    edge_index: torch.Tensor
    """双向消息传递边索引，形状 `(2, E_arcs)`。"""
    flow_ids: tuple[int, ...]
    """按节点顺序排列的活跃流 ID 元组。"""
    flow_nodes: tuple[int, ...]
    """各活跃流对应的图节点索引元组。"""
    action_nodes: tuple[tuple[int, ...], ...]
    """各流可选动作对应的图节点索引嵌套元组。"""
    actions: tuple[tuple[Action, ...], ...]
    """与 `action_nodes` 对齐的原始 `Action` 动作对象。"""
    flow_counts: tuple[int, int, int]
    """拥塞规模三元组 `(在网总流数, 初次等待流数, 中断等待流数)`。"""


def build_graph(snapshot: Snapshot, allow_rejection: bool = True, *, allow_cancel: bool = False) -> GraphInput:
    """构图并绑定每个分类动作对应的原始请求。

    五种节点类型采用 one-hot 编码：全局相位、流、动作、链路、终端。
    对很大的数据量和持续时间用 log1p 压缩；几何寿命与 PAT 剩余时间
    按预测窗口归一化。索引仅用于连边，不将流 ID 当作可学习特征。够呢
    Z洒水大叔大婶的阿萨德阿萨德阿萨按时打算打算打死打伤大师的阿萨德大师阿萨德大师阿萨德咱仨实打实的的阿萨德阿萨德
    KEEP 始终存在，因此任何流的分类分布都至少含一个有效动作。

    节点特征 `features` 布局（共 `FEATURE_DIM = 20` 维）：
    - `[0..4]` 类型独热：`0` 全局、`1` 流、`2` 动作、`3` 链路、`4` 终端
    - `[5..14]` 物理特征槽位（不同类型含义不同，未用位补 `0.0`，详见 `FEATURE_DIM`）
    - `[15..19]` 预留补零位
    """
    values: list[list[float]] = []
    arcs: set[tuple[int, int]] = set()
    horizon = max(snapshot.horizon, 1e-6)

    def node(kind: int, numbers: list[float]) -> int:
        row = [0.0] * FEATURE_DIM
        row[kind] = 1.0
        row[5 : 5 + len(numbers)] = numbers
        values.append(row)
        return len(values) - 1

    def connect(left: int, right: int) -> None:
        # 关系边双向传播：路径请求影响资源，资源状态也影响路径选择。
        if left != right:
            arcs.add((left, right))
            arcs.add((right, left))

    node(0, [math.sin(2 * math.pi * snapshot.phase),
             math.cos(2 * math.pi * snapshot.phase), math.log1p(horizon),
             math.log1p(len(snapshot.flows)), math.log1p(len(snapshot.links))]
         + [v for phase in snapshot.exogenous_phases[:2]
            for v in (math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase))])
    terminal_nodes: dict[tuple[int, int], int] = {}
    occupied: set[tuple[int, int]] = set()
    for edge, state in snapshot.links.items():
        if state.status != LinkStatus.OFF:
            occupied.update(edge.endpoints)
    for terminal in sorted({t for e in snapshot.links for t in e.endpoints}):
        terminal_nodes[terminal] = node(4, [float(terminal in occupied),
                                           float(terminal[0] in snapshot.ground_nodes),
                                           float(bool(snapshot.ground_nodes) and terminal[0] not in snapshot.ground_nodes and terminal[1] == 4)])

    link_nodes = {}
    for edge, state in sorted(snapshot.links.items()):
        link_nodes[edge] = node(3, [
            float(state.status == LinkStatus.OFF),
            float(state.status == LinkStatus.PAT),
            float(state.status == LinkStatus.ACTIVE),
            min(state.remaining_pat / horizon, 10.0),
            float(snapshot.available.get(edge, False)),
            min(snapshot.future_lifetime.get(edge, 0.0) / horizon, 1.0),
            snapshot.distance_m.get(edge, 0.0) / 1e7,
            float(edge.i in snapshot.ground_nodes or edge.j in snapshot.ground_nodes),
            math.log1p(snapshot.occupied_slots.get(edge, 0)) if allow_cancel else 0.0,
            math.log1p(max(0, snapshot.channel_slots - snapshot.occupied_slots.get(edge, 0)))
            if allow_cancel and snapshot.channel_slots is not None else 0.0,
        ])
        for terminal in edge.endpoints:
            connect(link_nodes[edge], terminal_nodes[terminal])

    flow_ids, flow_nodes, action_nodes, action_lists = [], [], [], []
    for flow_id, flow in sorted(snapshot.flows.items()):
        flow_node = node(1, [
            math.log1p(max(flow.remaining_data, 0.0)) / 20.0,
            math.log1p(flow.rate) / 20.0,
            math.log1p(max(snapshot.time - flow.arrival_time, 0.0)),
            math.log1p(max(flow.remaining_data / flow.rate, 0.0)),
            float(flow.ever_served), float(flow.service_path is not None),
            float(flow.target_path is not None),
        ])
        options = [Action.keep()]
        if allow_rejection:
            options.append(Action.reject())
        if allow_cancel and flow.target_path is not None:
            options.append(Action.cancel())
        # 候选集本身是几何可行性 mask；联合终端冲突由执行层仲裁。
        unique_paths = dict.fromkeys(snapshot.candidates.get(flow_id, []))
        paths = [p for p in unique_paths
                 if p and all(snapshot.available.get(e, False) for e in p)
                 and (not allow_cancel or (p != flow.target_path
                      and (p != flow.service_path or flow.target_path is not None)))]
        options.extend(Action.route(path) for path in paths)
        indices = []
        for option_index, option in enumerate(options):
            is_keep = option_index == 0
            is_reject = allow_rejection and option_index == 1
            # KEEP 节点关联当前及尚未完成的目标资源，避免将其编码为空路径。
            resources = tuple(dict.fromkeys(
                (flow.service_path or ()) + (flow.target_path or ())
            )) if is_keep else (option.path or ())
            states = [snapshot.links[e] for e in resources]
            count = max(len(resources), 1)
            action_node = node(2, [
                float(is_keep), float(is_reject), float(option.path is not None),
                len(resources) / 10.0,
                sum(s.status == LinkStatus.ACTIVE for s in states) / count,
                sum(s.status == LinkStatus.PAT for s in states) / count,
                max((s.remaining_pat / horizon for s in states), default=0.0),
                min((snapshot.future_lifetime.get(e, 0.0) / horizon
                     for e in resources), default=0.0),
                sum(snapshot.distance_m.get(e, 0.0) for e in resources) / 1e7,
                float(option == Action.cancel()),
            ])
            connect(flow_node, action_node)
            for resource in resources:
                connect(action_node, link_nodes[resource])
            indices.append(action_node)
        # 源宿身份通过与源宿终端的关系表达，不依赖任意卫星编号的数值大小。
        for terminal, terminal_node in terminal_nodes.items():
            if terminal[0] in (flow.source, flow.destination):
                connect(flow_node, terminal_node)
        flow_ids.append(flow_id)
        flow_nodes.append(flow_node)
        action_nodes.append(tuple(indices))
        action_lists.append(tuple(options))

    # 全局节点提供相位，并使空流时仍能输出网络差分价值。
    for index in range(1, len(values)):
        connect(0, index)
    ordered_arcs = sorted(arcs)
    edge_index = (torch.tensor(ordered_arcs, dtype=torch.long).T.contiguous()
                  if ordered_arcs else torch.empty((2, 0), dtype=torch.long))
    # 直接从会话状态提取规模信息，Critic 无需依赖节点特征的列位置。
    waiting = sum(flow.service_path is None and not flow.ever_served for flow in snapshot.flows.values())
    interrupted = sum(flow.service_path is None and flow.ever_served for flow in snapshot.flows.values())
    return GraphInput(torch.tensor(values, dtype=torch.float32), edge_index,
                      tuple(flow_ids), tuple(flow_nodes), tuple(action_nodes),
                      tuple(action_lists), (len(flow_ids), waiting, interrupted))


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
    - `[13]` 在建目标路径 `target_path` 条件期望联合就绪时长对数 `log1p(expected_ready_s)`（无 `target_path` 时为 `0.0`）
    - `[14]` 在建目标路径 `target_path` 条件联合就绪时长 P90 分位数对数 `log1p(p90_ready_s)`（无 `target_path` 时为 `0.0`）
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
    - `[8]` 条件期望联合就绪时长对数 `log1p(expected_ready_s)`
    - `[9]` 条件联合就绪时长 P90 分位数对数 `log1p(p90_ready_s)`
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


def build_hetero_graph(
    snapshot: Snapshot,
    *,
    allow_cancel: bool = True,
    use_lookahead: bool = True,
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
    occupied_terminals: set[tuple[int, int]] = set()
    for edge, state in snapshot.links.items():
        if state.status != LinkStatus.OFF:
            occupied_terminals.update(edge.endpoints)
    sorted_terminals = sorted({t for e in snapshot.links for t in e.endpoints})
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
    sorted_links = sorted(snapshot.links.items())
    edge_to_idx = {e: idx for idx, (e, _) in enumerate(sorted_links)}
    edge_rows: list[list[float]] = []
    edge_term_rows: list[list[int]] = []
    node_total_edges: dict[int, int] = {}
    node_avail_edges: dict[int, int] = {}
    for e, state in sorted_links:
        avail = bool(snapshot.available.get(e, False))
        for n in (e.i, e.j):
            node_total_edges[n] = node_total_edges.get(n, 0) + 1
            if avail:
                node_avail_edges[n] = node_avail_edges.get(n, 0) + 1
        used = snapshot.occupied_slots.get(e, 0)
        srv = snapshot.active_slots.get(e, 0)
        desc = snapshot.pat_descriptors.get(e)
        elapsed = snapshot.pat_elapsed_s.get(e, 0.0) if state.status == LinkStatus.PAT else 0.0
        omega = max(0.0, snapshot.angular_rate_rad_s.get(e, 0.0))
        lifetime = snapshot.future_lifetime.get(e, 0.0) if use_lookahead else 0.0
        edge_rows.append([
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
        ])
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

    for f_idx, (fid, flow) in enumerate(sorted(snapshot.flows.items())):
        flow_ids.append(fid)
        src_ratio = node_avail_edges.get(flow.source, 0) / max(1, node_total_edges.get(flow.source, 1))
        dst_ratio = node_avail_edges.get(flow.destination, 0) / max(1, node_total_edges.get(flow.destination, 1))
        if flow.service_path and use_lookahead:
            srv_min_life = min(snapshot.future_lifetime.get(e, 0.0) for e in flow.service_path)
            srv_life_norm = min(srv_min_life / horizon, 1.0)
        else:
            srv_life_norm = 0.0
        if flow.target_path:
            tar_readiness = path_readiness_features(snapshot, flow.target_path, use_lookahead=use_lookahead)
            tar_life_norm = min(tar_readiness["min_lifetime_s"] / horizon, 1.0)
            tar_ready_prob = tar_readiness["ready_prob"]
            tar_exp_ready_log = math.log1p(tar_readiness["expected_ready_s"])
            tar_p90_ready_log = math.log1p(tar_readiness["p90_ready_s"])
        else:
            tar_life_norm = 0.0
            tar_ready_prob = 0.0
            tar_exp_ready_log = 0.0
            tar_p90_ready_log = 0.0
        flow_rows.append([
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
        ])
        options: list[Action] = [Action.keep()]
        can_cancel = bool(allow_cancel and flow.target_path is not None)
        has_cancel_list.append(can_cancel)
        if can_cancel:
            options.append(Action.cancel())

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
            dist_sum = sum(snapshot.distance_m.get(e, 0.0) for e in path)
            lat_s = dist_sum / snapshot.light_speed + hops * snapshot.relay_processing_s
            readiness = path_readiness_features(snapshot, path, use_lookahead=use_lookahead)
            min_rem_cap = min(
                max(0, channel_slots - snapshot.occupied_slots.get(e, 0)) / slot_denom
                for e in path
            )
            path_rows.append([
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

    return HeteroGraphInput(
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
        edge_terminal_idx=edge_terminal_idx,
        flow_counts=(len(flow_ids), waiting, interrupted),
        has_cancel=tuple(has_cancel_list),
    )
