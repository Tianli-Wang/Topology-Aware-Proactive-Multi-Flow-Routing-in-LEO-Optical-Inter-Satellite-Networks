"""回放一条无计算延迟的配对轨迹，按真实物理积分区间记录中断。"""

import argparse
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
import random

import torch

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.models import Action, ActionKind, LinkStatus
from leo_routing.core.progress import make_progress
from leo_routing.learning.parallel import _record_arrivals_for_fingerprint
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.parallel import build_env_from_raw, load_any_policy


# 大象流标称速率阈值（1.5 Mbps 以上，用于区分场景 B 的大象流 `2.0 Mbps` 与老鼠流 `0.8 Mbps`）
ELEPHANT_RATE_THRESHOLD_BPS = 1.5e6


def _effective_rate(env, flow, path) -> float:
    """读取流在给定路径上的真实瓶颈受限速率；均质环境回落为流标称速率。"""
    if env is not None:
        fn = getattr(env, "path_effective_rate", None)
        if fn is not None:
            return float(fn(flow, path))
    return float(flow.rate)


def _classify_flow_tier(flow) -> str:
    """按标称发送速率区分大象流与老鼠流。"""
    return "elephant" if float(flow.rate) >= ELEPHANT_RATE_THRESHOLD_BPS else "mice"


class InterruptionTrace:
    """同步追踪服务中断、新业务初始等待与阻塞资源持有者，避免把相关信号误判为因果。"""

    def __init__(self, env=None):
        self.env = env
        self.previous_service = {}
        self.decisions = {}
        self.open = {}
        self.episodes = []
        self.last_service = {}
        # 初始等待阶段（未曾获服的流）的在场与历史分段统计
        self.waiting_open = {}
        self.waiting_episodes = []
        # 全周期在服带宽降速与 MBB 先建后拆额外占边积分（单位：流秒或边秒）
        self.service_bw = Counter()

    def observe_baseline(self, snapshot, fid, paths, feasible):
        # 基线只借用候选统计逻辑，最终动作由调用方在整轮决策后回填。
        valid = {p for p, _ in feasible}
        self.observe_decision(snapshot, fid, [Action.keep()] + [Action.route(p) for p in paths],
                              [True] + [p in valid for p in paths], 0, None)
        self.decisions[fid]["best_ready_rank"] = None

    def _attribute_blocker_holder(self, snapshot, fid, paths, slots, terms) -> tuple[str, dict[str, int]]:
        """定位阻断全部候选路径的物理边，并统计这些边上真正的资源持有者类别。"""
        blocking_edges = set()
        for path in paths:
            for edge in path:
                for term in edge.endpoints:
                    holder = terms.get(term)
                    if holder is not None and holder != edge:
                        blocking_edges.add(holder)
                if snapshot.channel_slots is not None and slots.get(edge, 0) >= snapshot.channel_slots:
                    blocking_edges.add(edge)

        counts = {
            "proactive_backup": 0,
            "access_target": 0,
            "elephant_throttled_service": 0,
            "service_other": 0,
        }
        if not blocking_edges:
            return "unattributed", counts

        for g_id, g_flow in snapshot.flows.items():
            if g_id == fid:
                continue
            g_srv = set(g_flow.service_path or ())
            g_tar = set(g_flow.target_path or ())
            if not (g_srv & blocking_edges) and not (g_tar & blocking_edges):
                continue
            if g_flow.service_path is not None and g_flow.target_path is not None:
                # 既有在服路又有目标路，且阻塞边位于新目标专属段上 -> 典型主动预切换备路占槽/抢终端
                if (g_tar - g_srv) & blocking_edges:
                    counts["proactive_backup"] += 1
            elif g_flow.service_path is None and g_flow.target_path is not None:
                if g_tar & blocking_edges:
                    counts["access_target"] += 1

            if g_srv & blocking_edges:
                eff_rate = _effective_rate(self.env, g_flow, g_flow.service_path)
                if float(g_flow.rate) >= ELEPHANT_RATE_THRESHOLD_BPS and eff_rate < 0.99 * float(g_flow.rate):
                    counts["elephant_throttled_service"] += 1
                else:
                    counts["service_other"] += 1

        has_pro = counts["proactive_backup"] > 0
        has_acc = counts["access_target"] > 0
        has_ele_th = counts["elephant_throttled_service"] > 0
        has_srv_oth = counts["service_other"] > 0
        has_any_srv = has_ele_th or has_srv_oth

        if has_pro and not has_acc and not has_any_srv:
            label = "proactive_backup_only"
        elif has_pro:
            label = "proactive_backup_mixed"
        elif has_ele_th:
            label = "elephant_throttled_service"
        elif has_acc and not has_any_srv:
            label = "access_target_only"
        elif has_acc:
            label = "access_target_mixed"
        elif has_srv_oth:
            label = "normal_service_only"
        else:
            label = "unattributed"
        return label, counts

    def observe_decision(self, snapshot, fid, options, valid, chosen, probabilities):
        # 立即可服务候选须全链路 ACTIVE；掩码反映该流获得决策权时的资源。
        ready = [
            i for i, action in enumerate(options)
            if action.path and all(snapshot.available.get(edge) and
                                   snapshot.links[edge].status == LinkStatus.ACTIVE
                                   for edge in action.path)
        ]
        legal_ready = [i for i in ready if valid[i]]
        ranked = sorted((i for i, ok in enumerate(valid) if ok),
                        key=lambda i: (-probabilities[i], i) if probabilities is not None else (0, i))
        # 只分析无在服路且无在建目标的流，此时无需扣除自身旧路径的槽位。
        # 以“所有候选均受阻”为证据，避免个别路径端口冲突掩盖可行绕路。
        flow = snapshot.flows[fid]
        paths = [a.path for a in options if a.path]
        blocker = "all_routes_masked"
        blocker_holder = "unattributed"
        blocker_holder_counts = {
            "proactive_backup": 0,
            "access_target": 0,
            "elephant_throttled_service": 0,
            "service_other": 0,
        }
        if (paths and not flow.service_path and not flow.target_path
                and not any(a.path and ok for a, ok in zip(options, valid))):
            slots = snapshot.occupied_slots
            terms = snapshot.occupied_terminals
            if terms is None:
                terms = {t: e for e, n in slots.items() if n for t in e.endpoints}
            port = [any(terms.get(t) not in (None, e) for e in p for t in e.endpoints)
                    for p in paths]
            full = [any(snapshot.channel_slots is not None and
                        slots.get(e, 0) >= snapshot.channel_slots for e in p) for p in paths]
            if all(port) and all(full):
                blocker = "all_port_and_capacity_blocked"
            elif all(port):
                blocker = "all_port_blocked"
            elif all(full):
                blocker = "all_capacity_blocked"
            elif all(a or b for a, b in zip(port, full)):
                blocker = "mixed_resource_blocked"
            blocker_holder, blocker_holder_counts = self._attribute_blocker_holder(
                snapshot, fid, paths, slots, terms
            )
        self.decisions[fid] = {
            "blocker": blocker,
            "blocker_holder": blocker_holder,
            "blocker_holder_counts": blocker_holder_counts,
            "time": snapshot.time,
            "action": options[chosen].kind.value,
            "changes_service": options[chosen].kind == ActionKind.ROUTE
                               and options[chosen].path != snapshot.flows[fid].service_path,
            "ready_count": len(ready),
            "routes": sum(bool(a.path) for a in options),
            "legal_routes": sum(bool(a.path) and ok for a, ok in zip(options, valid)),
            "ready_legal": len(legal_ready),
            "best_ready_rank": min((ranked.index(i) + 1 for i in legal_ready), default=None),
        }

    @staticmethod
    def _classify_unserved_state(decision, start_s: float, target_in_pat: bool) -> str:
        """分类未在传流（初始等待或中断待恢复）在当前物理积分区间内的受阻状态。"""
        if target_in_pat:
            return "target_pat"
        if not decision or decision["time"] < start_s:
            return "no_actor_data"
        if decision["ready_legal"] > 0:
            return "ready_legal_alternative"
        if decision["ready_count"] > 0:
            return "ready_but_masked"
        if not decision["routes"]:
            return "no_candidate"
        if not decision["legal_routes"]:
            return decision["blocker"]
        return "no_ready_candidate"

    def integrate(self, env, duration):
        """与环境积分器同口径同步记录：在服带宽状态、初始接入等待分段以及中断恢复分段。"""
        if self.env is None:
            self.env = env
        for fid, flow in env.flows.items():
            decision = self.decisions.get(fid)
            target_in_pat = any(env.links[e].status == LinkStatus.PAT for e in (flow.target_path or ()))
            if flow.service_path:
                self.previous_service[fid] = flow.service_path
                eff_rate = _effective_rate(env, flow, flow.service_path)
                tier = _classify_flow_tier(flow)
                throttled = eff_rate < 0.99 * float(flow.rate)
                self.service_bw[f"{tier}_{'throttled' if throttled else 'full'}_s"] += duration
                # 统计先建后拆（MBB）主动预切换期间新目标相对旧在服路额外锁定的边秒
                if flow.target_path:
                    extra_edges = len(set(flow.target_path) - set(flow.service_path))
                    self.service_bw["mbb_proactive_flow_s"] += duration
                    self.service_bw["mbb_proactive_extra_edge_s"] += duration * extra_edges
                # 保存中断前最后在服段的信息，不使用故障后新选的目标推断故障前的备路状态。
                self.last_service[fid] = {
                    "pending": bool(flow.target_path),
                    "rate": eff_rate,
                    "hops": len(flow.service_path),
                }
                if fid in self.open:
                    self.open.pop(fid)["censored"] = False
                if fid in self.waiting_open:
                    self.waiting_open.pop(fid)["censored"] = False
            elif flow.ever_served:
                if fid not in self.open:
                    previous = self.previous_service.get(fid, ())
                    geometry_lost = any(not env.geometry.available(edge, env.time) for edge in previous)
                    switch_with_pat = (decision and decision["time"] == env.time
                                       and decision["changes_service"] and target_in_pat)
                    cause = ("geometry_loss" if geometry_lost else
                             "route_change_with_pending_pat" if switch_with_pat else "unresolved")
                    row = {"flow": fid, "start_s": env.time, "duration_s": 0.0,
                           "onset": cause, "seconds_by_recovery_state": Counter(),
                           "seconds_by_holder": Counter(),
                           "decision_at_onset": decision, "censored": True,
                           "prior_service": self.last_service.get(fid),
                           "remaining_data": flow.remaining_data, "rate": flow.rate,
                           "flow_class": _classify_flow_tier(flow)}
                    self.open[fid] = row
                    self.episodes.append(row)
                row = self.open[fid]
                row["duration_s"] += duration
                recovery = self._classify_unserved_state(decision, row["start_s"], target_in_pat)
                row["seconds_by_recovery_state"][recovery] += duration
                if (not target_in_pat and decision and decision["time"] >= row["start_s"]
                        and not decision["legal_routes"] and decision["routes"]):
                    holder_tag = decision.get("blocker_holder", "unattributed")
                else:
                    holder_tag = recovery
                row["seconds_by_holder"][holder_tag] += duration
            else:
                # 首次接入等待阶段（未曾获服的流），口径与 env.waiting_seconds 严格一致
                if fid not in self.waiting_open:
                    row = {
                        "flow": fid,
                        "arrival_s": flow.arrival_time,
                        "start_s": env.time,
                        "duration_s": 0.0,
                        "seconds_by_wait_state": Counter(),
                        "seconds_by_holder": Counter(),
                        "censored": True,
                        "total_data": flow.total_data,
                        "rate": flow.rate,
                        "flow_class": _classify_flow_tier(flow),
                    }
                    self.waiting_open[fid] = row
                    self.waiting_episodes.append(row)
                row = self.waiting_open[fid]
                row["duration_s"] += duration
                w_state = self._classify_unserved_state(decision, row["start_s"], target_in_pat)
                row["seconds_by_wait_state"][w_state] += duration
                if (not target_in_pat and decision and decision["time"] >= row["start_s"]
                        and not decision["legal_routes"] and decision["routes"]):
                    holder_tag = decision.get("blocker_holder", "unattributed")
                else:
                    holder_tag = w_state
                row["seconds_by_holder"][holder_tag] += duration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="留空时使用 BTRDR-Rand")
    parser.add_argument("--bw", action="store_true", help="使用 BTRDR-BW")
    parser.add_argument("--traffic-seed", type=int, required=True)
    parser.add_argument("--order-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quiet-progress", action="store_true", help="仅内部并发调度时关闭内层进度条避免乱行")
    args = parser.parse_args(argv)
    if args.bw and args.checkpoint:
        parser.error("不能同时指定基线和模型")
    _ensure_cpp_backend(True)
    random.seed(args.traffic_seed)
    torch.manual_seed(args.traffic_seed)
    torch.set_num_threads(1)
    env = build_env_from_raw(args.traffic_seed, _load_raw_config(args.config))
    trace = InterruptionTrace(env=env)
    env.integration_observer = trace.integrate
    if args.checkpoint:
        policy = load_any_policy(args.checkpoint, order_seed=args.order_seed, device="cpu")
        policy.decision_observer = trace.observe_decision
    else:
        policy = BTRDRRandPolicy(order_seed=args.order_seed, use_lookahead=True,
                                 max_paths=env.config.max_paths, bw_greedy=args.bw)
        policy.candidate_observer = trace.observe_baseline
    snap = env.observe()
    observed = {}
    _record_arrivals_for_fingerprint(snap, observed)
    with make_progress(total=600, desc="逐流归因追踪", unit="s", enabled=not args.quiet_progress) as bar:
        for _ in range(7200):
            if env.time >= 600.0 - 1e-9:
                break
            before = env.time
            order, actions = policy.decide(env, snap)
            if not args.checkpoint:
                for fid, act in actions.items():
                    trace.decisions[fid].update(action=act.kind.value, changes_service=(
                        act.kind == ActionKind.ROUTE and act.path != snap.flows[fid].service_path))
            snap = env.step(actions, order=order, until=600.0).snapshot
            _record_arrivals_for_fingerprint(snap, observed)
            bar.update(env.time - before)
    arrivals = sorted(observed.values(), key=lambda r: (r[3], r[0]))
    digest = hashlib.sha256(json.dumps(arrivals, separators=(",", ":")).encode()).hexdigest()
    # 终点恰好恢复或刚完成接入的流没有下一段正长度服务积分，需按终点物理状态校正。
    for fid, episode in trace.open.items():
        if fid in env.flows and env.flows[fid].service_path:
            episode["censored"] = False
    for fid, episode in trace.waiting_open.items():
        if fid not in env.flows or env.flows[fid].ever_served:
            episode["censored"] = False
    summary = env.summary()
    if summary["invalid"] or not math.isclose(env.time, 600.0, abs_tol=1e-9):
        raise RuntimeError("逐流追踪未跑满 600 s")
    if not math.isclose(sum(row["duration_s"] for row in trace.episodes),
                        summary["interruption_flow_seconds"], abs_tol=1e-8):
        raise RuntimeError("追踪的中断流秒与环境积分不一致")
    if not math.isclose(sum(row["duration_s"] for row in trace.waiting_episodes),
                        summary["waiting_flow_seconds"], abs_tol=1e-8):
        raise RuntimeError("追踪的初始等待流秒与环境积分不一致")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(summary=summary, episodes=trace.episodes,
                       waiting_episodes=trace.waiting_episodes,
                       service_bw=dict(trace.service_bw),
                       traffic_seed=args.traffic_seed,
                       pat_seed=env.pat_seed, order_seed=args.order_seed, arrivals_sha256=digest,
                       cost_per_s=env.total_cost / env.time,
                       config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                       checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
                       if args.checkpoint else None,
                       method="Hetero-MAPPO" if args.checkpoint else
                       ("BTRDR-BW" if args.bw else "BTRDR-Rand")), stream, ensure_ascii=False)


if __name__ == "__main__":
    main()
