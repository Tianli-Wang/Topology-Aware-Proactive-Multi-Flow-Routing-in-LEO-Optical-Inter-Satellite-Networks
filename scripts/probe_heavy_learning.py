"""重建第一阶段独立复测确认的高代价状态，跟踪各轮策略与竞争信息敏感性。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from statistics import mean

import torch
from probe_heavy_stage1 import EventOrder, ORDER_SEED, cf, competition, load_policy

POL = {}
ROOT = Path("outputs/heavy-p01-1212")


def initialize(full=True):
    """只加载冻结快照。BC 和后续各轮共享相同的环境、评价成本与候选规则。"""
    cf._configure_worker_threads()
    cf._ensure_cpp_backend(True)
    paths = {"bc": Path("outputs/p1_heavy_64w_formal_1210/heavy_10s_eqw/after_bc.pt")}
    for mode in ("ref", "slow"):
        for seed in (7, 17):
            folder = ROOT / f"hp01b-1212-g5-s{seed}-{mode}"
            key = f"{mode}{seed}"
            paths[key] = folder / "checkpoint.pt"
            if full:
                for u in (10, 20):
                    paths[f"{key}_{u}"] = folder / f"update-{u:04d}.pt"
    for k, p in paths.items():
        POL[k] = load_policy(p, device="cpu")
        POL[k].model.eval()
        assert POL[k].btrdr_residual_prior == 0.
    saved = json.loads((folder/"config.json").read_text())
    raw = {k: saved[k] for k in ("scenario", "environment", "training", "baselines") if k in saved}
    raw["environment"]["weights"] = cf._eval_weights()
    return raw


def execute(args, work, tasks, full=True):
    """共享星历表，逐片写出结果，进度格式与 Studio 的分片计数一致。"""
    raw = initialize(full)
    rows = []
    with cf.SharedWalkerGeometryTable(raw, enabled=True) as shared, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("fork")
    ) as pool:
        jobs = [pool.submit(work, raw, shared.spec, args.output.parent, *t) for t in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            row = job.result()
            key = row["id"]
            args.output.with_name(key+".json").write_text(json.dumps(row, allow_nan=False))
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {key}", flush=True)
    args.output.write_text(json.dumps(rows, allow_nan=False))


@torch.no_grad()
def score(w, fid, pair, env):
    """同时保留全动作概率、最优动作编号和路径对数概率差，避免概率舍入掩盖排序。"""
    g = cf.build_hetero_graph(w, allow_cancel=True, use_lookahead=True, compact_edges=True)
    idx = g.flow_ids.index(fid)
    opts = g.actions[idx]
    a, b = [opts.index(x) for x in pair]
    mask = torch.tensor(env.can_preview_actions(w, fid, opts), dtype=torch.bool)
    assert mask[a] and mask[b]
    out = {}
    for key, pol in POL.items():
        dist = pol.model.masked_distribution(g, idx, mask)
        j = int(dist.probs.argmax())
        out[key] = [float(dist.logits[b]-dist.logits[a]), float(dist.probs[a]),
                    float(dist.probs[b]), 0 if j == a else 1 if j == b else -1, opts[j].kind.value]
    return out


def recover(raw, spec, directory, src, seed, targets):
    """按来源重新执行至指定事件。只有时间、流、路径、前缀顺位及旧分数吻合才接受。"""
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    policy = POL.get(src)
    if policy:
        policy.order_rng = EventOrder(env)
    found = []
    key = f"{src}-{seed}"
    try:
        snap = env.observe()
        while len(found) < len(targets):
            target = targets[len(found)]
            assert env.time <= target["time"] + 1e-7, (key, env.time, target["time"])
            order = cf.stateless_order(sorted(snap.flows), env.time, ORDER_SEED)
            at = abs(env.time-target["time"]) < 1e-7
            if policy:
                actual, actions = policy.decide(env, snap)
                assert tuple(actual) == tuple(order)
                if not at:
                    snap = env.step(actions, order=order, until=320.).snapshot
                    continue
            w = cf.prepare_snapshot_with_candidates(env, snap)
            initial = w.candidates
            prefix = {}
            for idx, fid in enumerate(order):
                primary, nxt = cf._fast_btrdr_flow_step(env, w, fid)
                chosen = actions[fid] if policy else primary
                if at and fid == target["flow"]:
                    alt, peers, _ = competition(env, w, fid, order[idx+1:], primary)
                    pair = (primary, alt)
                    assert idx == target["index"] and list(map(str, pair)) == target["choices"]
                    assert (pair.index(chosen) if chosen in pair else -1) == target["actual"]
                    scores = score(w, fid, pair, env)
                    err = max(abs(scores[n][0]-v) for n, v in target["scores"].items() if n in POL)
                    assert err < .001, (key, err)
                    # 仅撤去竞争者的未选候选，保留已占资源和当前流的合法动作。
                    # 这是输入敏感性干预，不把干预后的分数当作新的反事实成本。
                    cut = replace(w, candidates={i:p for i,p in w.candidates.items() if i not in peers})
                    muted = score(cut, fid, pair, env)
                    packet = cf.pack_counterfactual_state(env, set(env.geometry.edges), initial,
                                                          order, idx, prefix, fid)
                    label = f"{key}-{fid}-{idx}-{len(found)}"
                    with (directory/(label+".pkl")).open("wb") as file:
                        pickle.dump((packet, pair), file)
                    found.append(dict(label=label, gain=target["gain"], time=env.time, err=err,
                                      kind=target["kind"], scores=scores, muted=muted))
                    if not policy:
                        prefix[fid] = chosen
                        w = nxt
                        continue
                    break
                prefix[fid] = chosen
                if policy:
                    nxt = env.preview_action(w, fid, chosen)
                    w = replace(nxt, candidates={i:p for i,p in nxt.candidates.items() if i != fid})
                else:
                    w = nxt
            if len(found) < len(targets):
                snap = env.step(actions if policy else prefix, order=order, until=320.).snapshot
        return dict(id=key, rows=found)
    finally:
        if policy:
            policy.order_rng = None
        if hasattr(env.geometry, "close"):
            env.geometry.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    data = json.loads(Path("outputs/studio_jobs/heavy-stage1-1213/result.json").read_text())
    tasks = []
    for traj in data["results"]:
        keep = []
        for row in traj["rows"]:
            if row["extra"]:
                gain = mean(x["gains"]["60"] for x in row["extra"])
                if abs(gain) >= 20 and gain * row["gains"]["60"] > 0:
                    keep.append(dict(row, gain=gain))
        if keep:
            tasks.append((traj["source"], traj["seed"], keep))
    assert sum(len(t[2]) for t in tasks) == 46
    execute(parser.parse_args(), recover, tasks)
