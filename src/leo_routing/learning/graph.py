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
HETERO_FLOW_DIM = 10
HETERO_PATH_DIM = 14
HETERO_EDGE_DIM = 14
HETERO_TERMINAL_DIM = 5
HETERO_PATH_EDGE_DIM = 4
HETERO_GLOBAL_DIM = 10


@dataclass
class GraphInput:
    """一个时刻的变长图及动作索引；不使用固定最大流数进行填充。"""

    features: torch.Tensor
    edge_index: torch.Tensor
    flow_ids: tuple[int, ...]
    flow_nodes: tuple[int, ...]
    action_nodes: tuple[tuple[int, ...], ...]
    actions: tuple[tuple[Action, ...], ...]
    flow_counts: tuple[int, int, int]


def build_graph(snapshot: Snapshot, allow_rejection: bool = True, *, allow_cancel: bool = False) -> GraphInput:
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
    path_features: torch.Tensor
    edge_features: torch.Tensor
    terminal_features: torch.Tensor
    global_features: torch.Tensor
    flow_ids: tuple[int, ...]
    actions: tuple[tuple[Action, ...], ...]
    path_owner_flow: torch.Tensor
    path_action_slot: torch.Tensor
    pe_path_idx: torch.Tensor
    pe_edge_idx: torch.Tensor
    pe_demand_idx: torch.Tensor
    pe_features: torch.Tensor
    demand_flow_idx: torch.Tensor
    demand_edge_idx: torch.Tensor
    edge_terminal_idx: torch.Tensor
    flow_counts: tuple[int, int, int]
    has_cancel: tuple[bool, ...]


def build_hetero_graph(
    snapshot: Snapshot,
    *,
    allow_cancel: bool = True,
    use_lookahead: bool = True,
) -> HeteroGraphInput:
    """将当前快照构建为支持式(29)–(30)双通路消息传递的异构拓扑信息图。"""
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
