"""批量记录 600 秒基线事件、端口交互机会及反事实状态样本。"""

import argparse
import csv
import json
import multiprocessing as mp
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import counterfactual_replay as cf
from leo_routing.core.models import Action, LinkStatus
from leo_routing.learning.peer_residual import shared_peers
from leo_routing.learning.peer_service_preview import terminal_peers


def workload(raw, profile, output):
    """改变 OD 覆盖与到达率时，单独归一化每个 OD 权重；流大小分布始终沿用配置。"""
    if profile == "heavy":
        return raw
    scenario = raw["scenario"]
    with Path(scenario["traffic_pairs_file"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lambda_total = sum(float(r["arrival_rate_per_second"]) for r in rows)
    if profile.startswith("od12"):
        rows = rows[::3]
        assert len(rows) == 12
    target = lambda_total * (2.0 if profile.endswith("high") else 1.0)
    mass = sum(float(r["arrival_rate_per_second"]) for r in rows)
    for row in rows:
        row["arrival_rate_per_second"] = (
            target / len(rows)
            if profile == "od36_uniform_high"
            else float(row["arrival_rate_per_second"]) / mass * target
        )
    # 写入每个任务的输出，确保回放可以读到确切 OD 分布。
    path = output / "traffic.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return {
        **raw,
        "scenario": {
            **scenario,
            "traffic_pairs_file": str(path.resolve()),
            "traffic_scale": 1.0,
        },
    }


def scan(raw, spec, seed, sample):
    cf._configure_worker_threads()
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    counts = Counter()
    arrivals, releases = [], []
    reservoir = defaultdict(list)
    rng = random.Random(seed)
    add, settle = env.add_flow, env._settle

    def record_add(flow):
        add(flow)
        arrivals.append((env.time, flow.id))

    def record_settle():
        before = {i: (f.service_path, f.target_path) for i, f in env.flows.items()}
        settling = [e for e in env._occupied if env.links[e].status == LinkStatus.PAT]
        changed = settle()
        for e in settling:
            if env.links[e].status == LinkStatus.ACTIVE:
                counts["pat_ready_edge"] += 1
                releases.append((env.time, "pat_ready", frozenset(e.endpoints)))
        for i, (service, target) in before.items():
            f = env.flows.get(i)
            if f is None:
                kind = "complete"
            elif service and not f.service_path:
                kind = "loss"
            elif service and service != f.service_path:
                kind = "handover"
            else:
                continue
            if service:
                releases.append(
                    (env.time, kind, frozenset(t for e in service for t in e.endpoints))
                )
        return changed

    env.add_flow = record_add
    env._settle = record_settle
    arrival_ports = {}
    try:
        snap = env.observe()
        while env.time < 600 - 1e-9:
            w = cf.prepare_snapshot_with_candidates(env, snap)
            order = cf.stateless_order(sorted(w.flows), env.time, 17)
            acts = {}
            counts["rounds"] += 1
            counts["sum_active_flows_at_rounds"] += len(order)
            counts["peak_flows"] = max(counts["peak_flows"], len(order))
            for idx, fid in enumerate(order):
                options = w.candidates.get(fid, ())
                if fid not in arrival_ports and options:
                    arrival_ports[fid] = frozenset(
                        t for p in options for e in p for t in e.endpoints
                    )
                valid = [
                    p
                    for p in options
                    if env.can_preview_action(w, fid, Action.route(p))
                ]
                base = cf.btrdr_action_for_flow(env, w, fid, valid)
                acts[fid] = base
                f = w.flows[fid]
                counts["flow_decisions"] += 1
                if valid and not f.target_path:
                    counts["route_or_wait"] += 1
                    direct = shared_peers(w, fid, order[idx + 1 :])
                    expanded = (
                        terminal_peers(w, order[idx + 1 :], valid, direct)
                        if not f.service_path
                        else []
                    )
                    edge_use = {e for p in valid for e in p}
                    last = {
                        e
                        for e in edge_use
                        if w.occupied_slots.get(e, 0) == w.channel_slots - 1
                    }
                    sharing = {
                        e for b in direct for p in w.candidates.get(b, ()) for e in p
                    } & edge_use
                    kind = (
                        "proactive"
                        if f.service_path
                        else (
                            "recovery"
                            if f.ever_served
                            else (
                                "last_slot"
                                if sharing & last
                                else (
                                    "same_edge"
                                    if sharing
                                    else "same_port" if expanded else "control"
                                )
                            )
                        )
                    )
                    counts[kind] += 1
                    if sample and env.time >= 60 and env.time < 480:
                        # 将稀有机制与普通对照分别做蓄水池抽样，保存总体计数供重加权。
                        hist = reservoir[kind]
                        rec = dict(
                            seed=seed,
                            time=env.time,
                            flow_id=fid,
                            order_seed=17,
                            btrdr_action=cf.action_label(base, valid),
                            category=kind,
                        )
                        n = counts["sample_" + kind] = counts["sample_" + kind] + 1
                        pick = rng.randrange(n) if len(hist) >= 2 else len(hist)
                        if len(hist) < 2:
                            hist.append(rec)
                        elif pick < 2:
                            hist[pick] = rec
                if base != Action.keep():
                    nxt = env.preview_action(w, fid, base)
                    assert nxt is not None
                    w = replace(
                        nxt,
                        candidates={
                            k: v for k, v in nxt.candidates.items() if k != fid
                        },
                    )
            snap = env.step(acts, order=order, until=600).snapshot
        # 固定物理时间窗：按新流首次能生成的候选端口统计资源重叠。
        for t, fid in arrivals:
            if not 1 <= t <= 599:
                continue
            counts["arrival_window_denominator"] += 1
            hit, local = set(), set()
            ports = arrival_ports.get(fid, frozenset())
            for u, kind, released in releases:
                if abs(u - t) <= 1:
                    hit.add(kind)
                    if released & ports:
                        local.add(kind)
            counts.update("arrival_near_" + k for k in hit)
            counts.update("arrival_same_port_near_" + k for k in local)
        assert env.totals["invalid"] == 0 and env.time == 600
        return dict(
            seed=seed,
            counts=counts,
            environment=env.summary(),
            states=[r for rows in reservoir.values() for r in rows],
        )
    finally:
        env.geometry.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--profile",
        choices=(
            "heavy",
            "od12_low",
            "od12_high",
            "od36_low",
            "od36_high",
            "od36_uniform_high",
        ),
        default="heavy",
    )
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=401)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    raw = workload(
        cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json")),
        args.profile,
        args.output,
    )
    (args.output / "config.json").write_text(json.dumps(raw, indent=2))
    cf._ensure_cpp_backend(True)
    with (
        cf.SharedWalkerGeometryTable(raw, enabled=True) as shared,
        ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        jobs = [
            pool.submit(scan, raw, shared.spec, seed, args.profile == "heavy")
            for seed in range(args.first_seed, args.first_seed + args.seeds)
        ]
        for n, job in enumerate(as_completed(jobs), 1):
            row = job.result()
            (args.output / f"seed_{row['seed']}.json").write_text(json.dumps(row))
            print(
                f"[{n}/{len(jobs)}] 600 秒事件轨迹已完成，种子 {row['seed']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
