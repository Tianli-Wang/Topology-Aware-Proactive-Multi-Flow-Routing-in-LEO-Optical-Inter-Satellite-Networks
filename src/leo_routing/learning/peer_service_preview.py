"""从可观测星历、PAT 和剩余数据量估计局部让路代价。"""

from leo_routing.core.candidates import expected_reservation_s, path_readiness_features
from leo_routing.core.models import Action


def terminal_peers(work, later, legal_paths, direct_peers):
    """保留同边流，并加入候选路使用相同物理端口的未决流，顺位沿用本轮。"""
    terminals = {
        endpoint for path in legal_paths for edge in path for endpoint in edge.endpoints
    }
    direct = set(direct_peers)
    return [
        b
        for b in later
        if b in direct
        or (
            not (work.flows[b].service_path or work.flows[b].target_path)
            and any(
                endpoint in terminals
                for path in work.candidates.get(b, ())
                for edge in path
                for endpoint in edge.endpoints
            )
        )
    ]


def service_window(ready, lifetime, remaining, horizon):
    """返回当前路的初次服务时刻、预计释放时刻，以及窗口内需重路由的标志。"""
    if ready >= min(lifetime, horizon):
        return min(ready, horizon), min(lifetime, horizon), False
    completion = ready + remaining
    return (
        ready,
        min(completion, lifetime, horizon),
        lifetime < min(completion, horizon),
    )


def preview_cost(env, work, fid, peers, action, *, horizon=60.0):
    """按两种动作顺序试排 A/B；各用当前候选估计首次接入与首次失路。"""
    # 星历寿命达到观测上限属于右删失，不能将该时刻当作真实断链。
    horizon = min(horizon, work.horizon)
    projected = work
    pending = []
    detail = {}
    weights = env.config.weights

    def place(flow_id, t, forced=None):
        nonlocal projected
        flow = work.flows[flow_id]
        paths = work.candidates.get(flow_id, ())
        for path in (forced,) if forced else paths:
            nxt = env.preview_action(projected, flow_id, Action.route(path))
            if nxt is None:
                continue
            lifetime = min(work.future_lifetime[e] for e in path)
            ready = t + path_readiness_features(projected, path)["expected_ready_s"]
            start_tx, end, breaks = service_window(
                ready, lifetime, flow.remaining_data / flow.rate, horizon
            )
            if start_tx >= end:
                continue
            shortage = 0.0
            if breaks:
                # 失路后的局部代理：在当前已知仍可见的备路中估计重新 PAT。
                # 读不到失效后才新出现的候选，用一次心跳与本候选的名义 PAT
                # 作为回退；该估计既不预测新到业务，也不模拟多次失路。
                backups = []
                for alt in paths:
                    if alt == path:
                        continue
                    setup = max(work.pat_duration_s[e] for e in alt)
                    if min(work.future_lifetime[e] for e in alt) > end + setup:
                        backups.append(setup)
                fallback = max(work.pat_duration_s[e] for e in path)
                shortage = min(
                    horizon - end, work.delta_t + min(backups, default=fallback)
                )
            # 记录当前路径可连续服务的时间，以及传完前是否会失效。
            detail[flow_id] = dict(
                wait=start_tx,
                interruption=shortage,
                usable_s=lifetime - ready,
                breaks=breaks,
            )
            # 预约释放还包含失败和截止分支，独立于成功条件下的服务窗口。
            held = expected_reservation_s(projected, path, flow.remaining_data / flow.rate,
                                          max(0.0, min(lifetime, horizon) - t))
            pending.append((t + held, flow_id))
            projected = nxt
            return True
        return False

    # 局部预约按物理时序释放；较早的重试不能看到较晚释放的槽位。
    first_tick = work.delta_t - work.time % work.delta_t
    queue = [fid, *peers] if action.path is not None else list(peers)
    t = 0.0
    wait_for_focal = action.path is None
    while queue or wait_for_focal:
        for end, b in pending:
            if end <= t:
                projected = env.preview_action(projected, b, Action.cancel())
                assert projected is not None
        pending = [(end, b) for end, b in pending if end > t]
        if wait_for_focal and t >= first_tick:
            queue.append(fid)
            wait_for_focal = False
        queue = [
            b
            for b in queue
            if not place(b, t, action.path if b == fid and t == 0 else None)
        ]
        events = [end for end, _ in pending if end < horizon]
        if wait_for_focal:
            events.append(first_tick)
        if not events:
            break
        t = min(events)
    for b in queue:
        detail[b] = dict(wait=horizon, interruption=0.0, usable_s=0.0, breaks=False)
    cost = sum(
        weights.waiting * d["wait"] + weights.interruption * d["interruption"]
        for d in detail.values()
    )
    return cost, detail
