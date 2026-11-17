"""将同一决策快照转换为流—动作路径—物理链路—终端关系图。

本模块只读取当前状态与可预测几何，不读取未来实际业务到达。
为先验证学习闭环，所有 Actor 共享完整图；这尚不是通信受限的局部
执行实现。后续可在此处加入每条流的可见子图与消息传播范围约束。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from leo_routing.core.models import Action, LinkStatus, Snapshot


FEATURE_DIM = 20


@dataclass
class GraphInput:
    """一个时刻的变长图及动作索引；不使用固定最大流数进行填充。"""

    features: torch.Tensor
    edge_index: torch.Tensor
    flow_ids: tuple[int, ...]
    flow_nodes: tuple[int, ...]
    action_nodes: tuple[tuple[int, ...], ...]
    actions: tuple[tuple[Action, ...], ...]


def build_graph(snapshot: Snapshot, allow_rejection: bool = True) -> GraphInput:
    """构图并绑定每个分类动作对应的原始请求。

    五种节点类型采用 one-hot 编码：全局相位、流、动作、链路、终端。
    对很大的数据量和持续时间用 log1p 压缩；几何寿命与 PAT 剩余时间
    按预测窗口归一化。索引仅用于连边，不将流 ID 当作可学习特征。
    KEEP 始终存在，因此任何流的分类分布都至少含一个有效动作。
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
        # 候选集本身是几何可行性 mask；联合终端冲突由执行层仲裁。
        unique_paths = dict.fromkeys(snapshot.candidates.get(flow_id, []))
        paths = [p for p in unique_paths
                 if p and all(snapshot.available.get(e, False) for e in p)]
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
                float(is_keep), float(is_reject), float(not is_keep and not is_reject),
                len(resources) / 10.0,
                sum(s.status == LinkStatus.ACTIVE for s in states) / count,
                sum(s.status == LinkStatus.PAT for s in states) / count,
                max((s.remaining_pat / horizon for s in states), default=0.0),
                min((snapshot.future_lifetime.get(e, 0.0) / horizon
                     for e in resources), default=0.0),
                sum(snapshot.distance_m.get(e, 0.0) for e in resources) / 1e7,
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
    return GraphInput(torch.tensor(values, dtype=torch.float32), edge_index,
                      tuple(flow_ids), tuple(flow_nodes), tuple(action_nodes),
                      tuple(action_lists))
