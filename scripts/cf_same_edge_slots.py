"""同一条四槽物理边：复用建链与竞争最后一个槽位的冻结策略验证。"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch
import counterfactual_replay as cf
from cf_message_intervention import scores
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.experiment.gate2 import _EDGE_A_PRIM as SHARED
from leo_routing.scenario.traffic import ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario


def new_flow(fid, source, destination, time, demand):
    return Flow(fid, source, destination, time, demand, demand, 1.0)


def fixture(occupied, backup, *, hold=12., detour_extra=2.):
    """在相同几何中用真实路由动作建立背景占用。三个背景流总数与业务量恒定。"""
    cfg, geom, _, _ = make_two_flow_contention_scenario(parameters=dict(
        mode="share", channel_slots=4, primary_pat_s=2., delta_s=detour_extra,
        backup_d_s=backup, repeat_interval_s=None))
    # 另一对独立终端仅停放未占用焦点边的背景流，两条物理边在所有实验中都存在。
    parking = Edge(1, 9, 2, 9)
    geom._pat_map[parking] = 2.
    geom.edges = tuple(sorted(geom._pat_map))
    traffic = ScriptedTraffic([new_flow(i, 1, 2, 0., 100.) for i in (10, 11, 12)])
    env = RoutingEnv(cfg, geom, traffic)
    while env.time < 3.:
        acts = {i: Action.route((SHARED if i-10 < occupied else parking,)) if env.time==0
                else Action.keep() for i in sorted(env.flows)}
        env.step(acts, order=tuple(acts), until=3.)
    # 改变 A 的数据量可独立操纵最后一个槽的占用时长，保持两条路的 PAT 不变。
    env.add_flow(new_flow(0, 0, 2, 3., hold))
    env.add_flow(new_flow(1, 3, 4, 3., 2.))
    assert env._slot_counts()[SHARED] == occupied
    assert all(env.flows[i].service_path for i in (10, 11, 12))
    # A 的候选自始至终相同。B 的首选与 A 使用完全相同的边对象和两端终端。
    a = ((Edge(0,0,1,1), SHARED), (Edge(0,1,5,0), Edge(2,1,5,1)))
    b = [(Edge(1,2,3,0), SHARED, Edge(2,2,4,0))]
    if backup is not None:
        b.append((Edge(3,1,6,0), Edge(4,1,6,1)))
    return env, {0:a, 1:b}


def snap_with_routes(env, routes):
    # 背景流只继续传输；焦点流按同一顺序检查固定的物理候选。
    return replace(env.observe(), candidates={i:routes.get(i, ()) for i in env.flows})


def outcome(occupied, backup, forced, **parameters):
    env,routes = fixture(occupied, backup, **parameters)
    initial_pat = env.edge_pat_starts[SHARED]
    initial_total = env.totals["pat_starts"]
    waits = dict(env.flow_waiting_seconds)
    cost = env.total_cost
    first=True
    while (0 in env.flows or 1 in env.flows) and env.time<63:
        w=snap_with_routes(env,routes);order=tuple(sorted(w.flows));acts={}
        for i in order:
            legal=[p for p in w.candidates[i] if env.can_preview_action(w,i,Action.route(p))]
            act=Action.keep() if i>=10 else cf.btrdr_action_for_flow(env,w,i,legal)
            if i==0 and first:
                act={"reuse":Action.route(routes[0][0]),"detour":Action.route(routes[0][1]),"wait":Action.keep()}[forced]
            if i==1 and first:
                peer_shared=routes[1][0] in legal
                peer_action="wait" if act==Action.keep() else ("share" if act.path==routes[1][0] else "backup")
            acts[i]=act
            if act!=Action.keep():
                w=env.preview_action(w,i,act)
                assert w is not None
        env.step(acts,order=order,until=63.)
        if first:
            # 保留焦点两流首次决策后的实际占槽与新增 PAT 数。
            first_slots=env._slot_counts()[SHARED]; first=False
    assert not ({0,1}&env.flows.keys()) and not env.totals["invalid"]
    a_wait=env.flow_waiting_seconds[0]-waits.get(0,0)
    b_wait=env.flow_waiting_seconds[1]-waits.get(1,0)
    assert abs(env.total_cost-cost-a_wait-b_wait)<1e-8
    return dict(cost=env.total_cost-cost,a_wait=a_wait,b_wait=b_wait,peer_can_share=peer_shared,
                peer_action=peer_action,first_slots=first_slots,shared_pat=env.edge_pat_starts[SHARED]-initial_pat,
                all_pat=env.totals["pat_starts"]-initial_total)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];report=[]
    for occupied in (0,2,3):
        for backup in (1.,5.,None):
            env,routes=fixture(occupied,backup);w=snap_with_routes(env,routes)
            opts={"reuse":Action.route(routes[0][0]),"detour":Action.route(routes[0][1]),"wait":Action.keep()}
            g=cf.build_hetero_graph(w,allow_cancel=True,use_lookahead=True)
            policies=scores(env,w,0,g,g.flow_ids.index(0),opts)
            results={a:outcome(occupied,backup,a) for a in opts}
            assert results["reuse"]["peer_can_share"]==(occupied<3)
            assert results["reuse"]["shared_pat"]==(1 if occupied==0 else 0)
            report.append(dict(occupied=occupied,backup=backup,outcomes=results,policies=policies))
            for name,policy in policies.items():
                choice=policy["choice"]
                rows.append(dict(occupied=occupied,backup=backup,policy=name,choice=choice,
                                 p_reuse=policy["p"].get("reuse",0.),p_detour=policy["p"].get("detour",0.),
                                 chosen_cost=results[choice]["cost"],
                                 regret=results[choice]["cost"]-min(v["cost"] for v in results.values())))
            print(f"[{len(report)}/9] 同边占槽配对完成",flush=True)
    (args.output/"conditions.json").write_text(json.dumps(report,indent=2))
    with (args.output/"policies.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
