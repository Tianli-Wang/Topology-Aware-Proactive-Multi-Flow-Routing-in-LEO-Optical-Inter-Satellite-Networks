"""在固定的真实决策前缀后复制独立未来，对同一批候选动作做配对的选取和检验。"""
import argparse
import copy
import csv
import hashlib
import json
import multiprocessing as mp
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch
import counterfactual_replay as cf
from leo_routing.core.models import Action, ActionKind
from leo_routing.scenario.traffic import PoissonTraffic


def key(row):
    return int(row["seed"]), float(row["time"]), int(row["flow_id"])


def sample_states(root, extend=None):
    """按场景与旧标签/模型偏离分层；保存总体层大小，以便还原 1532 状态的权重。"""
    source = root / "counterfactual_heavy_v6"
    records = [json.loads(line) for line in (source / "replay_records.jsonl").read_text().splitlines()]
    graphs = torch.load(source / "cf_dataset.pt", weights_only=False, map_location="cpu")
    slots = {(s["seed"], s["time"], s["graph"].flow_ids[s["flow_index"]]):
             {a["slot"]: a["label"] for a in s["eval_actions"]} for s in graphs}
    strata = defaultdict(list)
    policies = {}
    for init in (7, 19, 43):
        with (root / f"cf_frozen_dual_init{init}" / "predictions.csv").open() as stream:
            policies[init] = {key(r): slots[key(r)][int(r["slot"])] for r in csv.DictReader(stream)}
    for rec in records:
        rec["models"] = {i: p[key(rec)] for i, p in policies.items()}
        strong = any(min(a["delta_c30"], a["delta_c60"]) > 2 for a in rec["actions"].values())
        group = "model_deviates" if any(a != rec["btrdr_action"] for a in rec["models"].values()) else (
            "strong" if strong else "other")
        strata[rec["category"], group].append(rec)
    rng = random.Random(20261208 if extend else 20261207)
    # 在原样本以外再按层等概率抽取，合并后重算原总体权重。
    previous = {key(r) for r in json.loads((extend/"states.json").read_text())} if extend else set()
    result = []
    for (cat, group), rows in sorted(strata.items()):
        retained = [r for r in rows if key(r) in previous]
        remaining = [r for r in rows if key(r) not in previous]
        picks = retained + rng.sample(remaining, min(2, len(remaining)))
        for r in picks:
            result.append(dict(r, stratum=group, weight=len(rows)/len(picks)))
    return result


def future_env(env, seed):
    """保留已到达业务和已启动 PAT 的隐状态，只重抽尚未到达及尚未启动的随机事件。"""
    fork = cf.clone_env_for_counterfactual(env)
    old = env.traffic
    if not isinstance(old, PoissonTraffic) or any(f.arrival_time <= env.time for f in env._arrivals):
        raise ValueError("业务提供器或预取队列不符合本验证的条件")
    # 齐次 Poisson 到达无记忆，各源宿从此刻起独立重抽首个到达。
    # 队列中预读、尚未暴露给策略的任务撤回；业务编号从真实历史末尾续接。
    traffic = PoissonTraffic(old.rates, old.data_range, old.rate, seed)
    traffic._queue = [(t + env.time, a, b) for t, a, b in traffic._queue]
    traffic._next_id = old._next_id - len(env._arrivals)
    assert not env._seen_ids or traffic._next_id > max(env._seen_ids)
    fork.traffic = traffic
    fork._arrivals.clear()
    fork._read_arrivals(env.time, max(env.time, old._last_end))
    # 新尝试使用独立盐值，进行中的 PAT 剩余时间和既定结果均由克隆保留。
    fork._seed = fork.pat_seed = seed + 1000000007
    probe = copy.deepcopy(fork.traffic).arrivals(max(env.time, old._last_end), env.time + 60)
    arrivals = [(f.id, f.arrival_time, f.source, f.destination, f.remaining_data)
                for f in [*fork._arrivals, *probe]]
    return fork, hashlib.sha256(repr(arrivals).encode()).hexdigest()


def run_group(raw, spec, rec, indices, inspect=None):
    """沿原始 BTRDR 顺序重建焦点状态，先核对旧标签，再在各复制内共享外生未来。"""
    cf._configure_worker_threads()
    env = cf.build_env_from_raw(rec["seed"], raw, shared_table_spec=spec)
    order_seed = rec["order_seed"]
    try:
        snap = env.observe()
        while env.time <= rec["time"] + 1e-9:
            work = cf.prepare_snapshot_with_candidates(env, snap)
            order = cf.stateless_order(sorted(work.flows), env.time, order_seed)
            prefix = {}
            for idx, fid in enumerate(order):
                valid = [p for p in work.candidates.get(fid, ())
                         if env.can_preview_action(work, fid, Action.route(p))]
                base = cf.btrdr_action_for_flow(env, work, fid, valid)
                if env.time == rec["time"] and fid == rec["flow_id"]:
                    options = {cf.action_label(a, valid): a for a in [base, Action.keep(), *map(Action.route, valid)]}
                    assert cf.action_label(base, valid) == rec["btrdr_action"]
                    # 案例模式复用相同的轨迹前缀，保证追踪针对同一个决策点。
                    if inspect is not None:
                        return inspect(env, work, order, idx, prefix, fid, options, rec, indices)
                    def replay(start):
                        return {lbl: cf.run_counterfactual_branch(start, work, order, idx, prefix, fid,
                                                                  options[lbl], order_seed=order_seed)
                                for lbl in rec["actions"]}
                    if 0 in indices:
                        original = replay(env)
                        for lbl, item in original.items():
                            for metric in ("c_30", "c_60"):
                                if abs(item[metric] - rec["actions"][lbl][metric]) > 1e-6:
                                    raise ValueError("重建的物理前缀与原始回放不一致")
                    result = []
                    for rep in indices:
                        # 使用稳定的状态编号和复制编号派生独立种子，两组未来无重叠。
                        salt = 10000000000 + rec["seed"]*1000000 + rec["state_idx"]*100 + rep
                        fork, digest = future_env(env, salt)
                        branches = replay(fork)
                        ref = branches[rec["btrdr_action"]]["c_60"]
                        result.append(dict(rep=rep, future=salt, arrivals_sha256=digest,
                                           gains={a: ref-b["c_60"] for a,b in branches.items()}))
                    return result
                prefix[fid] = base
                if base.kind != ActionKind.KEEP:
                    nxt = env.preview_action(work, fid, base)
                    if nxt is not None:
                        work = replace(nxt, candidates={k:v for k,v in nxt.candidates.items() if k != fid})
            snap = env.step(prefix, order=order, until=rec["time"]+1).snapshot
        raise ValueError("原始轨迹中未找到指定决策状态")
    finally:
        if hasattr(env.geometry, "close"):
            env.geometry.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--extend", type=Path, help="复用同协议首轮回放并补抽新状态")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cf._ensure_cpp_backend(True)
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    states = sample_states(Path("outputs"), args.extend)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"states.json").write_text(json.dumps(states))
    results = defaultdict(list)
    if args.extend:
        old_states = json.loads((args.extend/"states.json").read_text())
        old_rows = json.loads((args.extend/"paired_futures.json").read_text())
        cached = {key(old_states[row["state"]]):row["copies"] for row in old_rows}
        for i, rec in enumerate(states):
            if key(rec) in cached:
                results[i] = cached[key(rec)]
    with cf.SharedWalkerGeometryTable(raw, enabled=True) as table, ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
        jobs = {pool.submit(run_group, raw, table.spec, rec, range(start, start+4)): i
                for i,rec in enumerate(states) if i not in results for start in range(0,16,4)}
        for n, task in enumerate(as_completed(jobs), 1):
            results[jobs[task]].extend(task.result())
            print(f"[{n}/{len(jobs)}] 完成多未来配对回放", flush=True)
    report = []
    for i, rec in enumerate(states):
        copies = sorted(results[i], key=lambda r:r["rep"])
        assert len({r["arrivals_sha256"] for r in copies}) == 16
        base = rec["btrdr_action"]
        # 收益相同时优先保持基线；选动作只读取前 8 次，报告只读取后 8 次。
        actions = [base, *(a for a in rec["actions"] if a != base)]
        best = max(actions, key=lambda a:mean(r["gains"][a] for r in copies[:8]))
        report.append(dict(state=i, selected=best, copies=copies))
    (args.output/"paired_futures.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
