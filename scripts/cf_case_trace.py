"""复核两个已发现案例的备选路、同轮竞争和各流等待变化。"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import counterfactual_replay as cf
from cf_multifuture import future_env, run_group


def path_ids(path):
    return [[e.i,e.k,e.j,e.m] for e in path or ()]


def investigate(env, snap, order, idx, prefix, fid, options, rec, reps):
    """同一未来仅更改焦点流当前动作，后续决策固定采用同一 BTRDR 规则。"""
    rep, = reps
    fork,digest = future_env(env,10_000_000_000+rec["seed"]*1_000_000+rec["state_idx"]*100+rep)
    initial = set(snap.flows)
    primary = rec["btrdr_action"]
    alt = "KEEP" if fid==318 else "CAND_1"
    features, branches, follow = {}, {}, {}
    for label in (primary,alt):
        act = options[label]
        path = act.path or ()
        features[label] = dict(path=path_ids(path), links=[dict(edge=path_ids([e])[0],
            status=snap.links[e].status.value, slots=snap.occupied_slots.get(e,0),
            lifetime=snap.future_lifetime[e], nominal_pat=snap.pat_duration_s.get(e)) for e in path])
        batch = cf.finish_round_with_btrdr(fork,snap,order,idx,prefix,fid,act)
        follow[label] = {j:(a.kind.value,path_ids(a.path)) for j,a in batch.items()}
        waiting, interruption = Counter(), Counter()
        trace = []
        def observer(e,dt):
            # 用环境自身物理积分的开区间记录等待/中断；只有在服路径可持续交付。
            for j,flow in e.flows.items():
                if not flow.service_path:
                    (interruption if flow.ever_served else waiting)[j] += dt
            fl = e.flows.get(fid)
            status = (path_ids(fl.service_path),path_ids(fl.target_path)) if fl else (None,None)
            if not trace or trace[-1][1]!=status:
                trace.append((e.time,status))
        result=cf.run_counterfactual_branch(fork,snap,order,idx,prefix,fid,act,
                    order_seed=rec["order_seed"],observer=observer)
        assert abs(sum(waiting.values())-result["wait_60"])<1e-5
        assert abs(sum(interruption.values())-result["int_60"])<1e-5
        branches[label]=dict(totals=result,waiting=waiting,interruption=interruption,focus_trace=trace)
    changed = {j:{a:follow[a][j] for a in follow} for j in order[idx+1:] if follow[primary][j]!=follow[alt][j]}
    own=snap.flows[fid]
    return dict(fid=fid,time=env.time,rep=rep,arrivals_sha256=digest,base=primary,alt=alt,
                old_path=path_ids(own.service_path),old_lifetime=min((snap.future_lifetime[e] for e in own.service_path or ()),default=None),
                demand_seconds=own.remaining_data/own.rate,features=features,initial=sorted(initial),
                changed_later_actions=changed,branches=branches)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prior=Path("outputs/heavy_cf_multifuture_8fit8test")
    states=json.loads((prior/"states.json").read_text())
    reports=json.loads((prior/"paired_futures.json").read_text())
    raw=cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    targets=[(i,r) for i,r in enumerate(states) if (r["seed"],r["flow_id"],round(r["time"],3)) in
             {(108,318,168.757),(108,404,235.0)}]
    assert len(targets)==2
    results=[]
    with cf.SharedWalkerGeometryTable(raw,enabled=True) as table, ProcessPoolExecutor(max_workers=16) as pool:
        jobs={pool.submit(run_group,raw,table.spec,r,[rep],investigate):(i,rep)
              for i,r in targets for rep in range(8,16)}
        for n,job in enumerate(as_completed(jobs),1):
            i,rep=jobs[job];row=job.result()
            prior_rep=reports[i]["copies"][rep];b=row["branches"]
            gain=b[row["base"]]["totals"]["c_60"]-b[row["alt"]]["totals"]["c_60"]
            assert row["arrivals_sha256"]==prior_rep["arrivals_sha256"] and abs(gain-prior_rep["gains"][row["alt"]])<1e-6
            results.append(row);print(f"[{n}/16] 候选配对追踪核验完成",flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"cases.json").write_text(json.dumps(sorted(results,key=lambda r:(r["fid"],r["rep"]))))


if __name__=="__main__":
    main()
