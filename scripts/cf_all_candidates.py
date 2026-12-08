"""比较前三条合法路与候选池全部合法动作的独立未来收益。"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
import counterfactual_replay as cf
from cf_multifuture import future_env, run_group
from cf_multifuture_summary import estimate


def replay_more(env, snap, order, idx, prefix, fid, options, rec, indices):
    """固定前缀与未来，重放新候选，同时重放基线和一条旧候选作为一致性检查。"""
    old = list(rec["actions"])
    base = rec["btrdr_action"]
    assert snap.flows[fid].target_path is None
    assert len(options) == rec["num_valid_cands"] + 1
    anchors = [base, next(a for a in old if a!=base)]
    extras = sorted(options.keys()-set(old))
    rows = []
    for rep in indices:
        fork, sig = future_env(env, 10_000_000_000+rec["seed"]*1_000_000+rec["state_idx"]*100+rep)
        history = rec["copies"][rep]
        assert sig == history["arrivals_sha256"]
        costs = {a:cf.run_counterfactual_branch(fork,snap,order,idx,prefix,fid,options[a],
                                                  order_seed=rec["order_seed"])["c_60"]
                 for a in anchors+extras}
        assert abs(costs[base]-costs[anchors[1]]-history["gains"][anchors[1]])<1e-6
        rows.append((rep,{a:costs[base]-costs[a] for a in extras}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=96)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    prior=Path("outputs/heavy_cf_extended_states_v2")
    states=json.loads((prior/"states.json").read_text())
    reports=json.loads((prior/"paired_futures.json").read_text())
    raw=cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    with cf.SharedWalkerGeometryTable(raw,enabled=True) as table, ProcessPoolExecutor(
            max_workers=args.workers,mp_context=mp.get_context("fork")) as pool:
        jobs={}
        for i,(rec,r) in enumerate(zip(states,reports,strict=True)):
            rec["copies"]=r["copies"]
            if rec["num_valid_cands"]+1>len(rec["actions"]):
                for first in range(0,16,2):
                    jobs[pool.submit(run_group,raw,table.spec,rec,[first,first+1],replay_more)]=i
        for n,job in enumerate(as_completed(jobs),1):
            for rep,extras in job.result():
                states[jobs[job]]["copies"][rep]["gains"].update(extras)
            print(f"[{n}/{len(jobs)}] 全池新增候选回放完成",flush=True)
    units={k:[] for k in ("old","all","paired","hindsight_extra")}
    rows=[]
    for rec,report in zip(states,reports,strict=True):
        copies=rec["copies"]
        actions=list(copies[0]["gains"])
        assert all(len(x["gains"])==rec["num_valid_cands"]+1 for x in copies)
        # 保持原方案的打平规则：基线优先，其余按合法候选顺位。
        base=rec["btrdr_action"]
        ranking=[base,*[a for a in rec["actions"] if a!=base],*[a for a in actions if a not in rec["actions"]]]
        best=max(ranking,key=lambda a:mean(x["gains"][a] for x in copies[:8]))
        old=report["selected"]; a=[x["gains"][best] for x in copies[8:]]
        b=[x["gains"][old] for x in copies[8:]]
        gap=[v-w for v,w in zip(a,b)]
        ceiling=[max(x["gains"].values())-max(x["gains"][k] for k in rec["actions"]) for x in copies[8:]]
        for k,values in zip(units,[b,a,gap,ceiling]):units[k].append((rec,values))
        rows.append(dict(seed=rec["seed"],time=rec["time"],fid=rec["flow_id"],category=rec["category"],
                         old=old,full=best,extra=best not in rec["actions"],gap=mean(gap),copies=copies))
    (args.output/"states.json").write_text(json.dumps(rows))
    (args.output/"summary.json").write_text(json.dumps({k:estimate(v) for k,v in units.items()},indent=2))


if __name__=="__main__":
    main()
