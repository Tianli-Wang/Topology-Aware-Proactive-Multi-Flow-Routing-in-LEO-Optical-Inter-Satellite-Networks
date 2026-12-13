"""第一阶段 Heavy 争用回放。六种轨迹来源共用业务种子，冻结模型，不训练。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import probe_p01_heavy_credit as probe
from probe_p01_heavy_credit import cf, competition, frozen_scores, load_policy, ORDER_SEED

NAMES = ("slow7", "slow17", "ref7", "ref17", "bc", "btrdr")


class EventOrder:
    """让正式策略与 BTRDR 共用按物理时刻生成的出手顺序，避免分支事件数改变后续随机流。"""

    def __init__(self, env):
        self.env = env

    def sample(self, ids, n):
        assert n == len(ids)
        return cf.stateless_order(sorted(ids), self.env.time, ORDER_SEED)


def replay(env, w, order, idx, prefix, fid, pair, seed, count, pilot):
    """前三次用于主统计。高代价样本的独立复测另存，避免选择性增加样本改变主标签。"""
    def one(j, extend):
        future = 39000000000 + seed * 10000 + count * 100 + j
        fork, digest = cf.resample_future_env(env, future)
        branches = []
        for act in pair:
            # 保留旧协议的 30、60 秒边界。10 秒另起同源副本，避免人为增加决策事件。
            args = (fork, w, order, idx, prefix, fid, act)
            values = cf.run_counterfactual_branch(*args, order_seed=ORDER_SEED,
                                                   h3_s=120 if extend else None)
            if not extend:
                short = cf.run_counterfactual_branch(*args, order_seed=ORDER_SEED,
                                                       h1_s=10, h2_s=10)
                values["c_10"] = short["c_30"]
            branches.append(values)
        return dict(seed=future, digest=digest, occupy=branches[0], detour=branches[1],
                    gains={h: branches[0][f"c_{h}"] - branches[1][f"c_{h}"]
                           for h in ((30, 60, 120) if extend else (10, 30, 60))})

    trials = [one(j, False) for j in range(1 if pilot else 3)]
    gains = {h: mean(t["gains"][h] for t in trials) for h in (10, 30, 60)}
    extra = []
    if pilot or abs(gains[60]) >= 20:
        extra = [one(j, True) for j in range(3, 4 if pilot else 8)]
    assert len({t["digest"] for t in trials + extra}) == len(trials + extra)
    return dict(trials=trials, extra=extra, gains=gains)


def scan(raw, spec, seed, source, pilot):
    """使用正式策略观察器取得真实出手前快照。首个动作之后统一按 BTRDR 继续。"""
    cf._configure_worker_threads()
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    assert env.channel_slots == 4 and (env.sample_pat or env._fou_model)
    model = None if source == "btrdr" else probe.MODELS[NAMES.index(source)]
    if model:
        model.order_rng = EventOrder(env)
    rows, after, rounds, decisions, hits = [], 35., 0, 0, 0
    # 正式组即使已攒够两个回放，也跑满同一时域，才能比较各来源遇到争用的频率。
    stop = 320.
    try:
        snap = env.observe()
        while env.time < stop - 1e-9 and not (pilot and rows):
            order = cf.stateless_order(sorted(snap.flows), env.time, ORDER_SEED)
            prefix = {}
            selected = []

            def inspect(w, fid, chosen):
                nonlocal decisions, hits
                idx = len(prefix)
                assert order[idx] == fid
                if env.time >= 35:
                    decisions += 1
                    primary, _ = cf._fast_btrdr_flow_step(env, w, fid)
                    hit = competition(env, w, fid, order[idx+1:], primary)
                    if hit:
                        hits += 1
                        if len(rows) < 2 and env.time >= after and not selected:
                            # 在推进真实环境前立即完成打分和回放，防止后序动作修改前缀。
                            alt, peers, category = hit
                            f = w.flows[fid]
                            kind = "switch" if f.service_path else "recover" if f.ever_served else "new"
                            pair = (primary, alt)
                            scores = dict(zip(NAMES[:-1], frozen_scores(w, fid, *pair, env)))
                            scores["btrdr"] = 0.
                            row = dict(time=env.time, flow=fid, peers=peers, category=category,
                                       kind=kind, scores=scores, index=idx, choices=list(map(str, pair)),
                                       actual=pair.index(chosen) if chosen in pair else -1)
                            print(f"{source} seed={seed} t={env.time:.2f} {kind} {category}", flush=True)
                            row.update(replay(env, w, order, idx, prefix, fid, pair, seed, len(rows), pilot))
                            selected.append(row)
                prefix[fid] = chosen

            if model:
                model.decision_observer = lambda w, fid, opts, valid, i, probs: inspect(w, fid, opts[i])
                actual_order, actions = model.decide(env, snap)
                assert tuple(actual_order) == tuple(order) and actions == prefix
            else:
                w = cf.prepare_snapshot_with_candidates(env, snap)
                for fid in order:
                    act, nxt = cf._fast_btrdr_flow_step(env, w, fid)
                    inspect(w, fid, act)
                    w = nxt
            if selected:
                rows.extend(selected)
                after = env.time + 15
            rounds += 1
            snap = env.step(prefix, order=order, until=stop).snapshot
        return dict(source=source, seed=seed, rounds=rounds, until=env.time,
                    decisions=decisions, hits=hits, rows=rows)
    finally:
        if model:
            model.decision_observer = None
            model.order_rng = None
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def summarize(rows, name):
    """只比较占用与绕路两动作。真实策略选第三动作时另记，不能视作真实闭环损失。"""
    g = np.array([r["gains"][60] for r in rows])
    d = np.array([r["scores"][name] for r in rows])
    loss = np.maximum(g, 0.) - (d > 0) * g
    k = int(np.ceil(len(rows) * .05))
    # 概率数值饱和时即使原始分数不同也无法计算相关系数。
    prob = 1/(1+np.exp(-np.clip(d, -80, 80)))
    return dict(n=len(rows), mean=float(loss.mean()), p90=float(np.percentile(loss, 90)),
                p95=float(np.percentile(loss, 95)), worst=float(loss.max()),
                top5_share=float(np.sort(loss)[-k:].sum()/loss.sum()) if loss.sum() else None,
                corr=float(np.corrcoef(g, prob)[0, 1]) if np.ptp(g) and np.ptp(prob) else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    root = Path("outputs/heavy-p01-1212")
    runs = [root / f"hp01b-1212-g5-s{s}-{m}" for m in ("slow", "ref") for s in (7, 17)]
    saved = json.loads((runs[0]/"config.json").read_text())
    raw = {k: saved[k] for k in ("scenario", "environment", "training", "baselines") if k in saved}
    raw["environment"]["weights"] = cf._eval_weights()
    cf._ensure_cpp_backend(True)
    cf._configure_worker_threads()
    paths = [r/"checkpoint.pt" for r in runs] + [
        Path("outputs/p1_heavy_64w_formal_1210/heavy_10s_eqw/after_bc.pt")]
    probe.MODELS = tuple(load_policy(r, device="cpu") for r in paths)
    for policy in probe.MODELS:
        policy.model.eval()
    # 预检种子与正式样本完全分开。每个分片一完成就写盘，便于检查覆盖及中途恢复。
    seeds = [790] if args.pilot else range(801, 851)
    results = []
    with cf.SharedWalkerGeometryTable(raw, enabled=True) as shared, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("fork")
    ) as pool:
        jobs = [pool.submit(scan, raw, shared.spec, s, src, args.pilot) for s in seeds for src in NAMES]
        for i, job in enumerate(as_completed(jobs), 1):
            item = job.result()
            key = f"{item['source']}-{item['seed']}"
            args.output.with_name(key+".json").write_text(json.dumps(item, allow_nan=False))
            results.append(item)
            print(f"[{i}/{len(jobs)}] {key} 采集 {len(item['rows'])} 例", flush=True)
    metrics = {}
    for src in NAMES:
        rows = [r for x in results if x["source"] == src for r in x["rows"]]
        if not rows:
            raise RuntimeError(f"{src} 未检出争用")
        metrics[src] = {name: summarize(rows, name) for name in NAMES}
    args.output.write_text(json.dumps(dict(metrics=metrics, results=results), allow_nan=False))


if __name__ == "__main__":
    main()
