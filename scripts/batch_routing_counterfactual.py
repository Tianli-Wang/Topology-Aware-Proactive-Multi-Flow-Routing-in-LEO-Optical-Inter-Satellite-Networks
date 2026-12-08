"""七项批量验证的配对回放：扩池、顺位、联合动作、首轮候选刷新与独立未来。"""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

import counterfactual_replay as cf
from cf_multifuture import future_env, run_group
from leo_routing.core.candidates import path_readiness_features
from leo_routing.core.models import Action
from leo_routing.learning.peer_residual import shared_peers
from leo_routing.learning.peer_service_preview import terminal_peers


def joint_round(env, work, order, idx, prefix, forced):
    """保持焦点前的真实预约，按要求依次提交后序流；不合法的联合组合直接舍弃。"""
    actions = dict(prefix)
    for fid in order[idx:]:
        if fid in forced:
            a = forced[fid]
        else:
            valid = [
                p
                for p in work.candidates.get(fid, ())
                if env.can_preview_action(work, fid, Action.route(p))
            ]
            a = cf.btrdr_action_for_flow(env, work, fid, valid)
        actions[fid] = a
        if a != Action.keep():
            nxt = env.preview_action(work, fid, a)
            if nxt is None:
                return None
            work = replace(
                nxt, candidates={k: v for k, v in nxt.candidates.items() if k != fid}
            )
    return actions


def inspect(env, w, order, idx, prefix, fid, options, rec, copies):
    base = rec["btrdr_action"]
    original = list(options)
    trials = {k: (order, a, None, ()) for k, a in options.items()}
    wide = cf.btrdr_candidate_snapshot(
        w,
        processing_s=env.config.relay_processing_s,
        max_paths=16,
        use_lookahead=True,
        max_hops=env.config.max_hops,
    )
    extra = [
        p
        for p in wide.candidates.get(fid, ())
        if Action.route(p) not in options.values()
        and env.can_preview_action(w, fid, Action.route(p))
    ]
    later = order[idx + 1 :]
    direct = shared_peers(w, fid, later)
    routes = [a.path for a in options.values() if a.path]
    peers = (
        terminal_peers(w, later, routes, direct)
        if not w.flows[fid].service_path
        else []
    )
    ports = {
        t
        for b in peers
        for p in w.candidates.get(b, ())[:1]
        for e in p
        for t in e.endpoints
    }
    if extra:

        def ready(p):
            return path_readiness_features(w, p)["expected_ready_s"]

        criteria = {
            "low_pat": lambda p: ready(p),
            "long_life": lambda p: ready(p) - min(w.future_lifetime[e] for e in p),
            "low_conflict": lambda p: len({t for e in p for t in e.endpoints} & ports),
        }
        selected = set()
        for group, key in criteria.items():
            path = min(extra, key=key)
            if path not in selected:
                selected.add(path)
                trials["extra_" + group] = (order, Action.route(path), None, ())
    expanded = list(trials)

    # 刷新消融只对基线和 KEEP，冻结 A/B 首个后续决策的候选并仍用真实掩码。
    if base != "KEEP" and peers:
        local = (fid, peers[0])
        for k in (base, "KEEP"):
            trials["stale_" + k] = (order, options[k], None, local)
        alt_order = (*order[:idx], peers[0], fid, *(f for f in later if f != peers[0]))
        reverse = joint_round(env, w, alt_order, idx, prefix, {})
        trials["reverse_btrdr"] = (alt_order, options[base], reverse, ())
        # 控制组与联合动作共享顺位；后序第一条冲突流也是唯一被联合枚举的流。
        if copies.start < 8 or rec["category"] in (
            "last_slot",
            "same_port",
            "same_edge",
        ):
            peer = peers[0]
            a_choices = [Action.keep(), *map(Action.route, routes[:2])]
            b_choices = [
                Action.keep(),
                *map(Action.route, w.candidates.get(peer, ())[:2]),
            ]
            for (i, a), (j, b) in product(enumerate(a_choices), enumerate(b_choices)):
                initial = joint_round(env, w, order, idx, prefix, {fid: a, peer: b})
                if initial is not None:
                    trials[f"joint_{i}_{j}"] = (order, a, initial, ())
    # 仅分层竞争类别做联合收益的交叉验证，所有复制的动作集合保持一致。
    trials = {
        k: v
        for k, v in trials.items()
        if not k.startswith("joint_")
        or rec["category"] in ("last_slot", "same_port", "same_edge")
    }
    result = []
    for rep in copies:
        fork, digest = future_env(
            env, 40_000_000_000 + rec["seed"] * 100000 + rec["state_idx"] * 100 + rep
        )
        totals = {}
        refresh = {}
        memo = {}
        for key, (seq, action, table, stale) in trials.items():

            def see(e, s):
                new = cf.prepare_snapshot_with_candidates(e, s)
                focal_before = set(w.candidates.get(fid, ()))
                focal_after = set(new.candidates.get(fid, ()))
                refresh[key] = dict(
                    dt=e.time - w.time,
                    focal_exists=fid in new.flows,
                    focal_new_paths=len(focal_after - focal_before),
                    focal_removed_paths=len(focal_before - focal_after),
                )

            sig = (
                seq,
                tuple(sorted(table.items())) if table is not None else action,
                stale,
            )
            trace = rep == 0 and key in (base, "KEEP")
            if sig not in memo or trace:
                memo[sig] = cf.run_counterfactual_branch(
                    fork,
                    w,
                    seq,
                    idx,
                    prefix,
                    fid,
                    action,
                    order_seed=17,
                    h3_s=120,
                    initial_actions=table,
                    stale_first_fids=stale,
                    first_refresh=see if trace else None,
                )
            totals[key] = memo[sig]
        gains = {
            k: [totals[base][f"c_{h}"] - v[f"c_{h}"] for h in (30, 60, 120)]
            for k, v in totals.items()
        }
        result.append(
            dict(rep=rep, arrival_digest=digest, gains=gains, first_refresh=refresh)
        )
    return dict(original=original, expanded=expanded, copies=result)


def score(results):
    """只用前 8 份选动作，再以独立的后 8 份报告 30/60/120 秒收益。"""
    sample = sorted((c for r in results for c in r["copies"]), key=lambda c: c["rep"])
    assert len(sample) == len({r["arrival_digest"] for r in sample}) == 16
    keys = sample[0]["gains"]
    assert all(set(r["gains"]) == set(keys) for r in sample)
    families = {
        "original": results[0]["original"],
        "expanded": results[0]["expanded"],
        "joint": [k for k in keys if k.startswith("joint_")],
    }
    families["joint"] = families["original"] + families["joint"]
    summary = {}
    for name, options in families.items():
        best = max(options, key=lambda k: mean(c["gains"][k][1] for c in sample[:8]))
        summary[name] = dict(
            choice=best,
            gain=[mean(c["gains"][best][h] for c in sample[8:]) for h in range(3)],
        )
    return dict(summary=summary, copies=sample)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=96)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pending = set(range(401, 421))
    # 数据生产与回放相互独立登记；只有完整的 600 秒记录才会被读取。
    while any(not (args.trajectory / f"seed_{s}.json").is_file() for s in pending):
        status = Path("outputs/studio_jobs/seven-v1-trajectory-heavy/status.json")
        if status.is_file():
            state = json.loads(status.read_text()).get("status")
            if state in ("FAILED", "CANCELLED", "STOPPED"):
                raise RuntimeError(f"基线轨迹任务退出，状态 {state}")
        time.sleep(15)
    (args.output / "protocol.json").write_text(
        json.dumps(
            dict(
                seeds=sorted(pending),
                fit_reps=list(range(8)),
                test_reps=list(range(8, 16)),
                horizons=[30, 60, 120],
                baseline="BTRDR",
                candidate_budget=16,
            ),
            indent=2,
        )
    )
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    records = []
    for seed in sorted(pending):
        row = json.loads((args.trajectory / f"seed_{seed}.json").read_text())
        weights = row["counts"]
        for i, r in enumerate(row["states"]):
            records.append(
                dict(
                    r,
                    state_idx=i,
                    category_population=weights["sample_" + r["category"]],
                )
            )
    (args.output / "states.json").write_text(json.dumps(records))
    cf._ensure_cpp_backend(True)
    with (
        cf.SharedWalkerGeometryTable(raw, enabled=True) as shared,
        ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        jobs = {
            pool.submit(run_group, raw, shared.spec, r, range(rep, rep + 4), inspect): i
            for i, r in enumerate(records)
            for rep in (0, 4, 8, 12)
        }
        results = {}
        for n, j in enumerate(as_completed(jobs), 1):
            i = jobs[j]
            chunks = results.setdefault(i, [])
            chunks.append(j.result())
            if len(chunks) == 4:
                (args.output / f"state_{i:04}.json").write_text(
                    json.dumps(score(chunks))
                )
                del results[i]
            print(f"[{n}/{len(jobs)}] 独立未来分片完成，状态 {i}", flush=True)


if __name__ == "__main__":
    main()
