"""在真实 heavy 决策前缀上，仅改变后序流本轮能否使用已知争用链路。"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
from pathlib import Path

import torch
import counterfactual_replay as cf
from cf_multifuture import run_group,future_env
from cf_message_intervention import scores
from leo_routing.core.models import Action,Edge


def intervention(env,work,order,idx,prefix,fid,options,rec,indices):
    b,edge,alt=(294,Edge(1149,4,1592,1149),"KEEP") if fid==318 else (388,Edge(1105,4,1592,1105),"CAND_1")
    assert b in order[idx+1:]
    base=rec["btrdr_action"];result=[]
    # 重建与训练一致的轮首图与增量缓存。干预 B 候选时 A 的物理路径、掩码和已执行前缀均不变。
    for condition in ("original","remove_B_contested_routes"):
        start=cf.prepare_snapshot_with_candidates(env,env.observe())
        if condition!="original":
            remaining=tuple(p for p in start.candidates[b] if edge not in p)
            assert len(remaining)<len(start.candidates[b])
            start=replace(start,candidates={**start.candidates,b:remaining})
        ep=cf.compute_endpoint_avail_ratios(start);cache=cf.RoundGraphCache(start);readiness={}
        cache.base=cf.build_hetero_graph(start,allow_cancel=True,use_lookahead=True,compact_edges=True,
                        endpoint_avail_ratios=ep,readiness_cache=readiness,round_cache=cache)
        w=start
        for j,act in prefix.items():
            if act!=Action.keep():
                nxt=env.preview_action(w,j,act);cache.advance(w,nxt,j)
                w=replace(nxt,candidates={k:v for k,v in nxt.candidates.items() if k!=j})
        g,ix=cache.build_local_substep_graph(w,cache.base.flow_ids.index(fid),allow_cancel=True,use_lookahead=True,
                                              compact_edges=True,endpoint_avail_ratios=ep,readiness_cache=readiness)
        assert w.candidates[fid]==work.candidates[fid] and w.occupied_slots==work.occupied_slots
        pol=scores(env,w,fid,g,ix,options)
        if condition=="original":
            for init in (7,19,43):
                # 冻结结果原表在已回放动作上选取；这里比较同一集合并另报全池策略。
                prob=pol[f"{init}_full"]["p"]
                assert max(rec["actions"],key=prob.get)==rec["models"][str(init)]
        labels=sorted({p["choice"] for p in pol.values()}|{base,alt})
        for rep in indices:
            fork,digest=future_env(env,10_000_000_000+rec["seed"]*1_000_000+rec["state_idx"]*100+rep)
            outcome={label:cf.run_counterfactual_branch(fork,w,order,idx,prefix,fid,options[label],order_seed=17)
                     for label in labels}
            gains={a:outcome[base]["c_60"]-v["c_60"] for a,v in outcome.items()}
            if condition=="original":
                assert abs(gains[alt]-rec["copies"][rep]["gains"][alt])<1e-6
            result.append(dict(case=fid,peer=b,condition=condition,rep=rep,base=base,alt=alt,policies=pol,
                         peer_candidates=len(w.candidates[b]),gains=gains))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    d=Path("outputs/heavy_cf_extended_states_v2");states=json.loads((d/"states.json").read_text())
    reports=json.loads((d/"paired_futures.json").read_text())
    raw=cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    targets=[dict(s,copies=r["copies"]) for s,r in zip(states,reports) if
             (s["seed"],s["flow_id"],round(s["time"],3)) in {(108,318,168.757),(108,404,235.)}]
    assert len(targets)==2
    rows=[]
    with cf.SharedWalkerGeometryTable(raw,enabled=True) as table, ProcessPoolExecutor(max_workers=16) as pool:
        jobs=[pool.submit(run_group,raw,table.spec,s,[i],intervention) for s in targets for i in range(8,16)]
        for n,j in enumerate(as_completed(jobs),1):
            rows.extend(j.result());print(f"[{n}/16] 后序流干预已核对",flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"cases.json").write_text(json.dumps(sorted(rows,key=lambda r:(r["case"],r["condition"],r["rep"]))))


if __name__=="__main__":
    main()
