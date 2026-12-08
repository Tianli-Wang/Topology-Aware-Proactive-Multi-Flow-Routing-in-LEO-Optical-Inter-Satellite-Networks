"""用冻结的 heavy Actor 做成对信息干预；不更新权重，分别关闭两种消息通路。"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import counterfactual_replay as cf
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action
from leo_routing.experiment.gate2 import _EDGE_A_PRIM
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario


def scores(env, work, fid, graph, index, options, seed_dir=108):
    """保持参数、图、先验和掩码不变，只关闭指定消息，并记录有先验的部署分布。"""
    result = {}
    actions = graph.actions[index]
    names = {a:l for l,a in options.items()}
    valid = torch.tensor([a in names and env.can_preview_action(work,fid,a) for a in actions])
    routes=[p for p in work.candidates[fid] if env.can_preview_action(work,fid,Action.route(p))]
    ref = cf.btrdr_action_for_flow(env,work,fid,routes)
    for init in (7,19,43):
        path=Path(f"outputs/cf_frozen_dual_init{init}/checkpoints/heldout_{seed_dir}.pt")
        cp=torch.load(path,map_location="cpu",weights_only=True)
        for name in ("full","no_port","no_share"):
            model=build_actor_critic("r3_hetero",64,ablate_port=name=="no_port",ablate_share=name=="no_share")
            model.load_state_dict(cp["state"]);model.eval()
            with torch.inference_mode():
                probs=model.masked_distribution(graph,index,valid,_is_local=True,
                        prior_slot=actions.index(ref),prior_bonus=cp["config"]["btrdr_residual_prior"]).probs.tolist()
            mapped={names[a]:v for a,v,ok in zip(actions,probs,valid) if ok}
            result[f"{init}_{name}"]=dict(choice=max(mapped,key=mapped.get),p=mapped)
    result["btrdr"]=dict(choice=names[ref],p={names[ref]:1.0})
    return result


def initial(mode,d,shared):
    cfg,g,t,_=make_two_flow_contention_scenario(parameters=dict(mode=mode,backup_d_s=d,
                                  primary_pat_s=2.,delta_s=2.,hold_q_s=6.,repeat_interval_s=None))
    env=RoutingEnv(cfg,g,t)
    def candidates(s):
        w=cf.prepare_snapshot_with_candidates(env,s)
        # 共享场景存在经过 B 备路的长环绕路；固定 A 的两条标准二跳候选。
        if 0 in w.candidates:
            w=replace(w,candidates={**w.candidates,0:tuple(p for p in w.candidates[0] if len(p)==2)})
        if mode=="share" and not shared and 1 in w.candidates:
            # 只禁止 B 使用可共享边；A 的候选路径、几何和 PAT 成本保持不变。
            w=replace(w,candidates={**w.candidates,1:tuple(p for p in w.candidates[1] if _EDGE_A_PRIM not in p)})
        return w
    return env,candidates


def toy(mode,d,shared):
    env,prepare=initial(mode,d,shared);w=prepare(env.observe())
    paths=w.candidates[0]
    options={("primary" if _EDGE_A_PRIM in p else "detour"):Action.route(p) for p in paths}
    assert len(options)==len(paths)==2
    options["keep"]=Action.keep()
    g=cf.build_hetero_graph(w,allow_cancel=True,use_lookahead=True)
    policies=scores(env,w,0,g,g.flow_ids.index(0),options)
    outcomes={}
    for label,act in options.items():
        e,prep=initial(mode,d,shared);start=True;max_shared=0
        while e.flows and e.time<60:
            work=prep(e.observe());order=tuple(sorted(work.flows))
            acts={}
            for fid in order:
                routes=[p for p in work.candidates[fid] if e.can_preview_action(work,fid,Action.route(p))]
                choice=act if start and fid==0 else cf.btrdr_action_for_flow(e,work,fid,routes)
                acts[fid]=choice
                if choice!=Action.keep():
                    nxt=e.preview_action(work,fid,choice)
                    work=replace(nxt,candidates={k:v for k,v in nxt.candidates.items() if k!=fid})
            e.step(acts,order=order);start=False
            max_shared=max(max_shared,e._slot_counts().get(_EDGE_A_PRIM,0))
        assert not e.flows and not e.totals["invalid"]
        outcomes[label]=dict(cost=e.total_cost,wait=e.waiting_seconds,pat=e.totals["pat_starts"],
                         critical_pat=e.edge_pat_starts[_EDGE_A_PRIM],peak_critical_slots=max_shared)
    # 直接核对 A 物理输入，防止把 A 自己路变便宜误认为收到 B 的消息。
    focal=[(str(p),[w.pat_duration_s[e] for e in p],[w.distance_m[e] for e in p]) for p in paths]
    return dict(mode=mode,d=d,shared=shared,policies=policies,outcomes=outcomes,focal=focal)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    conditions=[("contention",d,False) for d in (1.,5.,None)]+[("share",5.,b) for b in (False,True)]
    rows=[]
    for n,(m,d,b) in enumerate(conditions,1):
        rows.append(toy(m,d,b));print(f"[{n}/5] 双流干预已完成",flush=True)
    assert all(r["focal"]==rows[0]["focal"] for r in rows[:3])
    assert rows[3]["focal"]==rows[4]["focal"]
    args.output.mkdir(parents=True,exist_ok=False);(args.output/"toy.json").write_text(json.dumps(rows))


if __name__=="__main__":
    main()
