"""Heavy 新接入、恢复与切换竞争的配对盲测；另行拟合打分，不更新冻结策略或 PPO。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import torch

import counterfactual_replay as cf
from leo_routing.core.models import Action
from leo_routing.learning.peer_residual import features as peer_features
from leo_routing.learning.trainer import load_policy


ORDER_SEED = 17
FIT_SEEDS = tuple(range(601, 613))
TEST_SEEDS = tuple(range(621, 633))
MODELS = ()


def competition(env, w, fid, later, primary):
    """要求 B 至少一条前 3 候选事前合法、占用后非法、改走另一条合法路后仍合法。"""
    f = w.flows[fid]
    if f.target_path or not primary.path:
        return None
    before = set(primary.path)
    ports = {t for e in before for t in e.endpoints}
    blocked = env.preview_action(w, fid, primary)
    assert blocked is not None
    peers = []
    for b in later:
        g = w.flows[b]
        if g.target_path or (g.service_path and min(w.future_lifetime[e] for e in g.service_path) > 5.):
            continue
        paths = [p for p in w.candidates.get(b, ())[:3]
                 if any(t in ports for e in p for t in e.endpoints)
                 and env.can_preview_action(w, b, Action.route(p))
                 and not env.can_preview_action(blocked, b, Action.route(p))]
        peers.extend((b, path) for path in paths)
    if not peers:
        return None
    for path in w.candidates[fid]:
        alt = Action.route(path)
        if alt == primary:
            continue
        preview = env.preview_action(w, fid, alt)
        if preview is None:
            continue
        protected = [(b, p) for b, p in peers if env.can_preview_action(preview, b, Action.route(p))]
        if protected:
            last = any(w.occupied_slots.get(e, 0) == w.channel_slots - 1
                       for _, p in protected for e in before.intersection(p))
            return alt, list(dict.fromkeys(b for b, _ in protected))[:4], "last_slot" if last else "port_or_route"
    return None


def frozen_scores(w, fid, primary, alt, env):
    """在完全同一候选集和物理掩码下取出两个动作的冻结 Actor 相对分数。"""
    graph = cf.build_hetero_graph(w, allow_cancel=True, use_lookahead=True, compact_edges=True)
    idx = graph.flow_ids.index(fid)
    actions = graph.actions[idx]
    pair = [actions.index(a) for a in (primary, alt)]
    mask = torch.tensor(env.can_preview_actions(w, fid, actions), dtype=torch.bool)
    assert all(mask[k] for k in pair)
    result = []
    with torch.inference_mode():
        for policy in MODELS:
            assert policy.btrdr_residual_prior == 0.
            logits = policy.model.masked_distribution(graph, idx, mask).logits
            result.append(float(logits[pair[1]] - logits[pair[0]]))
    return result


def case(env, work, order, idx, prefix, fid, primary, alt, peers, category, seed, futures, count):
    # 只在候选上试占，不推进仿真；物理规则和回归共用这些可观测信息。
    x = peer_features(env, work, fid, peers, [primary, alt])
    arow, brow = x.tolist()
    own_delta = arow[0]-brow[0]
    b_delta = arow[1]-brow[1]
    row = dict(seed=seed, time=env.time, flow=fid, peers=peers, category=category,
               competing_flows=len(order), own=own_delta, physical_rule=own_delta+b_delta,
               pair_features=[own_delta,b_delta,arow[2]-brow[2],arow[3]-brow[3],
                              math.log1p(len(order)),len(peers),int(category=="last_slot")],
               frozen=frozen_scores(work, fid, primary, alt, env), futures=[])
    for j in range(futures):
        future_seed = 28_000_000_000+seed*10000+count*100+j
        fork, digest = cf.resample_future_env(env, future_seed)
        branches = [cf.run_counterfactual_branch(
            fork, work, order, idx, prefix, fid, action, order_seed=ORDER_SEED
        ) for action in (primary, alt)]
        gains = [branches[0][f"c_{h}"]-branches[1][f"c_{h}"] for h in (30, 60)]
        row["futures"].append(dict(seed=future_seed, arrivals_sha256=digest, gains=gains,
                                   occupy=branches[0], yield_=branches[1]))
    assert len({r["arrivals_sha256"] for r in row["futures"]}) == futures
    row["gain"] = mean(x["gains"][1] for x in row["futures"])
    return row


def scan(args):
    raw, spec, seed, quota, futures, stop = args
    cf._configure_worker_threads()
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    assert (env.sample_pat is not None or env._fou_model is not None) and env.channel_slots == 4
    rows = []
    after = 35.
    round_count = 0
    try:
        snap = env.observe()
        while env.time < stop and len(rows) < quota:
            w = cf.prepare_snapshot_with_candidates(env, snap)
            order = cf.stateless_order(sorted(w.flows), env.time, ORDER_SEED)
            prefix = {}
            round_count += 1
            for idx, fid in enumerate(order):
                primary, nxt = cf._fast_btrdr_flow_step(env, w, fid)
                if env.time >= after and len(rows) < quota:
                    hit = competition(env,w,fid,order[idx+1:],primary)
                    if hit:
                        alt, peers, category = hit
                        rows.append(case(env,w,order,idx,prefix,fid,primary,alt,peers,
                                         category,seed,futures,len(rows)))
                        after = env.time+15.
                prefix[fid] = primary
                w = nxt
            snap = env.step(prefix, order=order, until=stop).snapshot
        return dict(seed=seed, rounds=round_count, until=env.time, rows=rows)
    finally:
        if hasattr(env.geometry,"close"):
            env.geometry.close()


def fit(rows, xfun):
    """只从拟合流量种子计算标准化和岭回归，按种子等权。"""
    seeds = [r["seed"] for r in rows]
    w = np.array([1./seeds.count(s) for s in seeds]); w /= w.sum()
    x = np.array([xfun(r) for r in rows]); y = np.array([r["gain"] for r in rows])
    u = np.average(x, axis=0, weights=w)
    z = np.sqrt(np.average((x-u)**2, axis=0, weights=w)).clip(1e-6)
    x = (x-u)/z
    center = w@y
    c = np.linalg.solve(x.T@(w[:,None]*x)+.1*np.eye(x.shape[1]), x.T@(w*(y-center)))
    return lambda r: float(((np.array(xfun(r))-u)/z)@c+center)


def summarize(rows, scorers):
    """依原约定用 60 秒成本真值。近零区间不计算方向准确率，但代价完整保留。"""
    eps = 1.
    out = {}
    for name, score in scorers.items():
        pos = neg = hits_pos = hits_neg = 0
        by_seed = {}
        for r in rows:
            d = r["gain"]
            s = score(r)
            r.setdefault("scores",{})[name] = s
            take = s > 0
            pos += d > eps
            neg += d < -eps
            hits_pos += d > eps and take
            hits_neg += d < -eps and not take
            by_seed.setdefault(r["seed"],[]).append(d if take else 0.)
        saves = [mean(v) for v in by_seed.values()]
        out[name] = dict(yield_correct=[hits_pos,pos], occupy_correct=[hits_neg,neg],
                         balanced_accuracy=(hits_pos/pos+hits_neg/neg)/2 if pos and neg else None,
                         near_zero=len(rows)-pos-neg,
                         saving_vs_occupy_seed_equal=mean(saves),
                         test_seed_positive=sum(s>0 for s in saves), per_seed_saving=dict(zip(by_seed,saves)),
                         mean_regret=mean(max(0.,r["gain"])-(r["gain"] if r["scores"][name]>0 else 0.)
                                          for r in rows))
    return out


def main():
    global MODELS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pilot", action="store_true")
    args=p.parse_args()
    # 复用 GPU5 slow 的实际 Heavy 配置；只在本次独立环境副本使用正式评估成本。
    saved=json.loads((args.run[0]/"config.json").read_text(encoding="utf-8")); raw={k:saved[k] for k in ("scenario","environment","training","baselines") if k in saved}
    raw["environment"]["weights"]=cf._eval_weights()
    cf._ensure_cpp_backend(True)
    MODELS=tuple(load_policy(r/"checkpoint.pt",device="cpu") for r in args.run)
    for m in MODELS: m.model.eval()
    fit_seeds, test_seeds = ((593,), (594,)) if args.pilot else (FIT_SEEDS, TEST_SEEDS)
    seeds=fit_seeds+test_seeds
    report={"fit_seeds":fit_seeds,"test_seeds":test_seeds,"seed_results":{}}
    with cf.SharedWalkerGeometryTable(raw,enabled=True) as shared, ProcessPoolExecutor(
        max_workers=args.workers,mp_context=mp.get_context("fork")
    ) as pool:
        futures=[pool.submit(scan,(raw,shared.spec,s,1 if args.pilot else 2,1 if args.pilot else 3,
                                   190. if args.pilot else 320.)) for s in seeds]
        for i, f in enumerate(as_completed(futures),1):
            result=f.result()
            report["seed_results"][result["seed"]]=result
            args.output.with_name("partial.json").write_text(json.dumps(report,ensure_ascii=False))
            print(f"[{i}/{len(seeds)}] seed {result['seed']}：{len(result['rows'])} 状态，"
                  f"扫描至 {result['until']:.2f}s",flush=True)
    fit_rows=[r for s in fit_seeds for r in report["seed_results"][s]["rows"]]
    test_rows=[r for s in test_seeds for r in report["seed_results"][s]["rows"]]
    if fit_rows and test_rows:
        scorer={"always_occupy":lambda r:0.,"own_only":lambda r:r["own"],
                "physical_rule":lambda r:r["physical_rule"],
                "own_ridge":fit(fit_rows, lambda r:[r["own"]]),
                "paired_ridge":fit(fit_rows, lambda r:r["pair_features"])}
        for i, run in enumerate(args.run):
            scorer["frozen_"+run.name]=lambda r,i=i:r["frozen"][i]
        report["metrics"]=summarize(test_rows,scorer)
        print(json.dumps(report["metrics"],ensure_ascii=False),flush=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
