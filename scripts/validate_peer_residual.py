"""同边残差 Actor 的独立验证：先拟合受控反事实，再固定参数进入留出场景。"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch
import counterfactual_replay as cf
from cf_multifuture import future_env
from cf_same_edge_slots import fixture, outcome, snap_with_routes
from leo_routing.core.models import Action
from leo_routing.learning.peer_residual import PeerActor, features, shared_peers


def toy(actors, train, preview_wait):
    # 独立测试同时移动 A 占槽时长、A 绕路代价和 B 备路代价，含 B 无备路的边界。
    grid = (
        ((4.0, 12.0), (1.0, 4.0), (1.0, 5.0, None))
        if train
        else ((3.0, 8.0, 16.0), (2.0, 3.0), (0.5, 3.0, 7.0, None))
    )
    if preview_wait and not train:
        # 修正 KEEP 后使用另一组占槽时间、绕路代价与备路代价进行检验。
        grid = ((3.5, 9.0, 17.0), (1.5, 3.5), (0.75, 3.5, 8.0, None))
    reports = []
    batches = {i: [] for i in actors}
    own_batches = {i: [] for i in actors}
    names = ["reuse", "detour", "wait"]
    for occupied, hold, extra, backup in product((2, 3), *grid):
        kw = dict(hold=hold, detour_extra=extra)
        env, routes = fixture(occupied, backup, **kw)
        w = snap_with_routes(env, routes)
        acts = [*map(Action.route, routes[0]), Action.keep()]
        base = cf.btrdr_action_for_flow(env, w, 0, list(routes[0]))
        g = cf.build_hetero_graph(w, allow_cancel=True, use_lookahead=True)
        x = features(env, w, 0, [1], acts, preview_wait=preview_wait)
        # 严格消融：去掉后序流，连 KEEP 的自身接入预测也不能看到 B 占槽。
        own_x = features(env, w, 0, [], acts, preview_wait=preview_wait)
        costs = np.array([outcome(occupied, backup, n, **kw)["cost"] for n in names])
        for i, actor in actors.items():
            l = actor.logits(g, 0, acts, base)
            if train:
                batches[i].append((x, l, costs))
                own_batches[i].append((own_x, l, costs))
            else:
                picks = actor.choices(x, l, preview_wait=preview_wait)
                picks["no_peer"] = int((l + own_x @ actor.own_weights).argmax())
                reports.append(
                    dict(
                        init=i,
                        occupied=occupied,
                        hold=hold,
                        extra=extra,
                        backup=backup,
                        cost=costs.tolist(),
                        choices=picks,
                    )
                )
    if train:
        for i, a in actors.items():
            a.fit(own_batches[i])
            a.own_weights = a.weights.copy()
            a.fit(batches[i])
    return reports


def heavy(raw, spec, seed, weights, preview_wait, audit=None):
    """每个独立业务种子预设四个采样时刻，向后取首个具备同边交互机会的新流。"""
    cf._configure_worker_threads()
    a = PeerActor(7)
    a.weights = np.asarray(weights)
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    rows = []
    thresholds = (90, 150, 210, 270)
    try:
        snap = env.observe()
        while env.time < 350 and len(rows) < len(thresholds):
            w = cf.prepare_snapshot_with_candidates(env, snap)
            order = cf.stateless_order(sorted(w.flows), env.time, 17)
            prefix = {}
            for idx, fid in enumerate(order):
                legal = [
                    p
                    for p in w.candidates.get(fid, ())
                    if env.can_preview_action(w, fid, Action.route(p))
                ]
                base = cf.btrdr_action_for_flow(env, w, fid, legal)
                if (
                    len(rows) < len(thresholds)
                    and env.time >= thresholds[len(rows)]
                    and legal
                ):
                    peers = shared_peers(w, fid, order[idx + 1 :])
                    if peers:
                        acts = list(
                            dict.fromkeys(
                                [base, Action.keep(), *map(Action.route, legal)]
                            )
                        )
                        x = features(
                            env, w, fid, peers, acts, preview_wait=preview_wait
                        )
                        g = cf.build_hetero_graph(
                            w, allow_cancel=True, use_lookahead=True
                        )
                        logits = a.logits(g, fid, acts, base)
                        picks = a.choices(x, logits, preview_wait=preview_wait)
                        picks["btrdr"] = 0
                        if audit is not None:
                            rows.append(
                                audit(
                                    env,
                                    w,
                                    order,
                                    idx,
                                    prefix,
                                    fid,
                                    peers,
                                    acts,
                                    legal,
                                    x,
                                    logits,
                                    picks,
                                    seed,
                                    len(rows),
                                )
                            )
                        else:
                            copies = []
                            for rep in range(4):
                                # 同一复制内所有方法面对完全相同的外生业务与 PAT 盐值。
                                fork, _ = future_env(
                                    env,
                                    20000000000 + seed * 1000 + len(rows) * 10 + rep,
                                )
                                vals = {
                                    k: cf.run_counterfactual_branch(
                                        fork,
                                        w,
                                        order,
                                        idx,
                                        prefix,
                                        fid,
                                        acts[k],
                                        order_seed=17,
                                    )["c_60"]
                                    for k in set(picks.values())
                                }
                                copies.append(
                                    {m: vals[0] - vals[k] for m, k in picks.items()}
                                )
                            rows.append(
                                dict(
                                    time=env.time,
                                    fid=fid,
                                    peers=peers,
                                    features=x.tolist(),
                                    choices=picks,
                                    old_logits=logits.tolist(),
                                    actions=[cf.action_label(t, legal) for t in acts],
                                    copies=copies,
                                )
                            )
                        print(
                            f"seed={seed} state={len(rows)} time={env.time:.2f}",
                            flush=True,
                        )
                prefix[fid] = base
                if base != Action.keep():
                    w = env.preview_action(w, fid, base)
                    w = replace(
                        w,
                        candidates={k: v for k, v in w.candidates.items() if k != fid},
                    )
            snap = env.step(prefix, order=order, until=350.0).snapshot
        return rows
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--preview-wait", action="store_true", help="预览让路后的本流接入代价"
    )
    p.add_argument("--toy-only", action="store_true", help="只验证受控场景和去消息消融")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    actors = {i: PeerActor(i) for i in (7, 19, 43)}
    toy(actors, True, args.preview_wait)
    report = toy(actors, False, args.preview_wait)
    (args.output / "toy.json").write_text(json.dumps(report))
    weights = {i: a.weights.tolist() for i, a in actors.items()}
    (args.output / "weights.json").write_text(json.dumps(weights))
    if args.toy_only:
        print("[1/1] 受控干预和去消息消融完成", flush=True)
        return
    print("[1/7] 受控干预验证完成", flush=True)
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    cf._ensure_cpp_backend(True)
    with (
        cf.SharedWalkerGeometryTable(raw, enabled=True) as table,
        ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as pool,
    ):
        first = 311 if args.preview_wait else 301
        jobs = {
            pool.submit(heavy, raw, table.spec, s, weights[7], args.preview_wait): s
            for s in range(first, first + 6)
        }
        for n, j in enumerate(as_completed(jobs), 2):
            (args.output / f"heavy_{jobs[j]}.json").write_text(json.dumps(j.result()))
            print(f"[{n}/7] 留出业务种子 {jobs[j]} 完成", flush=True)


if __name__ == "__main__":
    main()
