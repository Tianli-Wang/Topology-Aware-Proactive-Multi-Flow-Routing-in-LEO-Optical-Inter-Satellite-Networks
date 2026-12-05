"""回放一条无计算延迟的配对轨迹，按真实物理积分区间记录中断。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import torch

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.models import ActionKind, LinkStatus
from leo_routing.experiment.phase3 import _ensure_cpp_backend, _load_raw_config
from leo_routing.learning.parallel import build_env_from_raw, load_any_policy


class InterruptionTrace:
    """将起因与恢复受阻期间的观察分开记录，避免把相关信号等同于因果。"""

    def __init__(self):
        self.previous_service = {}
        self.decisions = {}
        self.open = {}
        self.episodes = []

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
        self.decisions[fid] = {
            "time": snapshot.time,
            "action": options[chosen].kind.value,
            "changes_service": options[chosen].kind == ActionKind.ROUTE
                               and options[chosen].path != snapshot.flows[fid].service_path,
            "ready_count": len(ready),
            "ready_legal": len(legal_ready),
            "best_ready_rank": min((ranked.index(i) + 1 for i in legal_ready), default=None),
        }

    def integrate(self, env, duration):
        # 只统计 ever_served 且当前没在传输的流，与环境的 interruption 积分完全同口径。
        for fid, flow in env.flows.items():
            if flow.service_path:
                self.previous_service[fid] = flow.service_path
                self.open.pop(fid, None)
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
                           "decision_at_onset": decision}
                    self.open[fid] = row
                    self.episodes.append(row)
                row = self.open[fid]
                row["duration_s"] += duration
                if target_in_pat:
                    recovery = "target_pat"
                elif not decision:
                    recovery = "no_actor_data"
                elif decision["ready_legal"] > 0:
                    recovery = "ready_legal_alternative"
                elif decision["ready_count"] > 0:
                    recovery = "ready_but_masked"
                else:
                    recovery = "no_ready_candidate"
                row["seconds_by_recovery_state"][recovery] += duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="留空时使用 BTRDR-Rand")
    parser.add_argument("--traffic-seed", type=int, required=True)
    parser.add_argument("--order-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
        policy = BTRDRRandPolicy(order_seed=args.order_seed, use_lookahead=True, max_paths=env.config.max_paths)
    snap = env.observe()
    for _ in range(7200):
        if env.time >= 600.0 - 1e-9:
            break
        order, actions = policy.decide(env, snap)
        snap = env.step(actions, order=order, until=600.0).snapshot
    summary = env.summary()
    if not math.isclose(env.time, 600.0, abs_tol=1e-9):
        raise RuntimeError("中断追踪未跑满 600 s")
    if not math.isclose(sum(row["duration_s"] for row in trace.episodes),
                        summary["interruption_flow_seconds"], abs_tol=1e-8):
        raise RuntimeError("追踪的中断流秒与环境积分不一致")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"summary": summary, "episodes": trace.episodes}, stream, ensure_ascii=False)


if __name__ == "__main__":
    main()
