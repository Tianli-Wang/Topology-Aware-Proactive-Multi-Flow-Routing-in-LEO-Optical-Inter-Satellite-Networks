"""三维回放记录器。只读访问决策快照和物理积分区间，不参与动作或事件调度。"""

import json


def edge_key(edge):
    """同一对节点间的不同终端不能合并，键顺序与路径四元组一致。"""
    return (edge.i, edge.k, edge.j, edge.m)


class ResourceReplay:
    """记录每个物理事件间隔的左端状态，以免漏掉两次决策之间已经结束的短 PAT。"""

    def __init__(self, stream):
        self.stream = stream
        self.known = {}
        self.blocked = {}
        self.decision_time = None

    def baseline(self, snapshot, fid, paths, feasible):
        """基线提供过滤前和过滤后的候选列表。"""
        self.observe(snapshot, fid, paths, bool(feasible))

    def learned(self, snapshot, fid, options, valid, chosen, probabilities):
        """学习策略的保持和取消动作均无路径，不视作可用路由。"""
        self.observe(snapshot, fid, [a.path for a in options if a.path],
                     any(a.path and ok for a, ok in zip(options, valid)))

    def observe(self, snapshot, fid, paths, feasible):
        """只标注无服务、无在建路径且所有候选都有资源冲突的流。

        每条候选保留首个确定的冲突证据，标注占用端口的实际边或已满的边。
        证据对应轮到该流决策时的资源，后续动作可能改变占用，不能据此归因给单个流。
        """
        if self.decision_time != snapshot.time:
            self.blocked.clear()
            self.decision_time = snapshot.time
        flow = snapshot.flows[fid]
        if feasible or not paths or flow.service_path or flow.target_path:
            return
        slots = snapshot.occupied_slots
        terms = snapshot.occupied_terminals
        if terms is None:
            terms = {t: e for e, count in slots.items() if count for t in e.endpoints}
        evidence = set()
        for path in paths:
            for edge in path:
                if snapshot.channel_slots and slots.get(edge, 0) >= snapshot.channel_slots:
                    evidence.add((edge_key(edge), 'full'))
                    break
                holder = next((terms[t] for t in edge.endpoints
                               if t in terms and terms[t] != edge), None)
                if holder is not None:
                    evidence.add((edge_key(holder), 'port'))
                    break
            else:
                return
        self.blocked[fid] = sorted(evidence)

    def capture(self, env, duration):
        """按真实服务路径取瓶颈速率。带宽是单信道上限，每条物理边首次出现时写一次。"""
        flows, added, pat = [], [], []
        for f in env.flows.values():
            service, target = f.service_path or (), f.target_path or ()
            flows.append(dict(id=f.id, source_node=f.source, destination_node=f.destination,
                              service_path=[edge_key(e) for e in service],
                              target_path=[edge_key(e) for e in target],
                              bps=env.path_effective_rate(f, service) if service else 0))
            for edge in (*service, *target):
                if edge not in self.known:
                    self.known[edge] = env.edge_bandwidth(edge)
                    added.append([edge_key(edge), self.known[edge]])
        # 仅读取正在捕获的链路。以区间末端剩余量校验在线倒计时，无需假定固定 PAT 时长。
        for edge in sorted(env._occupied):
            link = env.links[edge]
            if link.status.value == 'PAT':
                pat.append([edge_key(edge), env._pat_started[edge], env.time + link.remaining_pat])
        row = dict(time=env.time, flows=flows, added=added, slots=env.channel_slots,
                   pat=pat, decision=self.decision_time, blocked=self.blocked)
        self.stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
