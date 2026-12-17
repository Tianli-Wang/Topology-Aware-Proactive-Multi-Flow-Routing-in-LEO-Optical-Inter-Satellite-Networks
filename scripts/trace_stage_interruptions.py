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


class InterruptionTrace:
    """将起因与恢复受阻期间的观察分开记录，避免把相关信号等同于因果。"""

    def __init__(self):
        self.previous_service = {}
        self.decisions = {}
        self.open = {}
        self.episodes = []
        self.last_service = {}

    def observe_baseline(self, snapshot, fid, paths, feasible):
        # 基线只借用候选统计逻辑，最终动作由调用方在整轮决策后回填。
        valid = {p for p, _ in feasible}
        self.observe_decision(snapshot, fid, [Action.keep()] + [Action.route(p) for p in paths],
                              [True] + [p in valid for p in paths], 0, None)
        self.decisions[fid]["best_ready_rank"] = None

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
        # 只分析中断且没有在建目标的流，此时无需扣除自身旧路径的槽位。
        # 以“所有候选均受阻”为证据，避免个别路径端口冲突掩盖可行绕路。
        flow = snapshot.flows[fid]
        paths = [a.path for a in options if a.path]
        blocker = "all_routes_masked"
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
        self.decisions[fid] = {
            "blocker": blocker,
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

    def integrate(self, env, duration):
        # 只统计 ever_served 且当前没在传输的流，与环境的 interruption 积分完全同口径。
        for fid, flow in env.flows.items():
            if flow.service_path:
                self.previous_service[fid] = flow.service_path
                # 保存中断前最后在服段的信息，不使用故障后新选的目标推断故障前的备路状态。
                self.last_service[fid] = {
                    "pending": bool(flow.target_path),
                    "rate": env.path_effective_rate(flow, flow.service_path),
                    "hops": len(flow.service_path),
                }
                if fid in self.open:
                    self.open.pop(fid)["censored"] = False
            elif flow.ever_served:
                decision = self.decisions.get(fid)
                target_in_pat = any(env.links[e].status == LinkStatus.PAT for e in (flow.target_path or ()))
                if fid not in self.open:
                    previous = self.previous_service.get(fid, ())
                    geometry_lost = any(not env.geometry.available(edge, env.time) for edge in previous)
                    switch_with_pat = (decision and decision["time"] == env.time
                                       and decision["changes_service"] and target_in_pat)
                    cause = ("geometry_loss" if geometry_lost else
                             "route_change_with_pending_pat" if switch_with_pat else "unresolved")
                    row = {"flow": fid, "start_s": env.time, "duration_s": 0.0,
                           "onset": cause, "seconds_by_recovery_state": Counter(),
                           "decision_at_onset": decision, "censored": True,
                           "prior_service": self.last_service.get(fid),
                           "remaining_data": flow.remaining_data, "rate": flow.rate}
                    self.open[fid] = row
                    self.episodes.append(row)
                row = self.open[fid]
                row["duration_s"] += duration
                if target_in_pat:
                    recovery = "target_pat"
                elif not decision or decision["time"] < row["start_s"]:
                    recovery = "no_actor_data"
                elif decision["ready_legal"] > 0:
                    recovery = "ready_legal_alternative"
                elif decision["ready_count"] > 0:
                    recovery = "ready_but_masked"
                elif not decision["routes"]:
                    recovery = "no_candidate"
                elif not decision["legal_routes"]:
                    recovery = decision["blocker"]
                else:
                    recovery = "no_ready_candidate"
                row["seconds_by_recovery_state"][recovery] += duration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="留空时使用 BTRDR-Rand")
    parser.add_argument("--bw", action="store_true", help="使用 BTRDR-BW")
    parser.add_argument("--traffic-seed", type=int, required=True)
    parser.add_argument("--order-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.bw and args.checkpoint:
        parser.error("不能同时指定基线和模型")
    _ensure_cpp_backend(True)
    random.seed(args.traffic_seed)
    torch.manual_seed(args.traffic_seed)
    torch.set_num_threads(1)
    env = build_env_from_raw(args.traffic_seed, _load_raw_config(args.config))
    trace = InterruptionTrace()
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
    with make_progress(total=600, desc="中断追踪", unit="s") as bar:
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
    # 终点恰好恢复的流没有下一段正长度服务积分，需按终点物理状态校正。
    for fid, episode in trace.open.items():
        if fid in env.flows and env.flows[fid].service_path:
            episode["censored"] = False
    summary = env.summary()
    if summary["invalid"] or not math.isclose(env.time, 600.0, abs_tol=1e-9):
        raise RuntimeError("中断追踪未跑满 600 s")
    if not math.isclose(sum(row["duration_s"] for row in trace.episodes),
                        summary["interruption_flow_seconds"], abs_tol=1e-8):
        raise RuntimeError("追踪的中断流秒与环境积分不一致")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(summary=summary, episodes=trace.episodes, traffic_seed=args.traffic_seed,
                       pat_seed=env.pat_seed, order_seed=args.order_seed, arrivals_sha256=digest,
                       cost_per_s=env.total_cost / env.time,
                       config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                       checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
                       if args.checkpoint else None,
                       method="Hetero-MAPPO" if args.checkpoint else
                       ("BTRDR-BW" if args.bw else "BTRDR-Rand")), stream, ensure_ascii=False)


if __name__ == "__main__":
    main()
