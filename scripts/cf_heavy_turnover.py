"""统计 heavy 基线中新流到达、旧流完成、失路与换路的物理时刻。"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import counterfactual_replay as cf
from leo_routing.core.models import Action, ActionKind


def measure(args):
    raw, spec, seed = args
    cf._configure_worker_threads()
    env = cf.build_env_from_raw(seed, raw, shared_table_spec=spec)
    arrivals, events = [], []
    add, settle = env.add_flow, env._settle

    def record_add(flow):
        add(flow)
        arrivals.append((flow.arrival_time, flow.id))

    def record_settle():
        # 在每个物理事件的落点比较服务路径，避免一轮内部多次变化在快照中互相抵消。
        before = {fid:(f.service_path,f.arrival_time) for fid,f in env.flows.items() if f.service_path}
        result = settle()
        for fid,(path, born) in before.items():
            flow = env.flows.get(fid)
            if flow is None:
                kind = "complete"
            elif flow.service_path is None:
                kind = "loss"
            elif path != flow.service_path:
                kind = "handover"
            else:
                continue
            events.append((env.time, fid, born, kind))
        return result

    env.add_flow = record_add
    env._settle = record_settle
    # 初始时刻可能已登记业务；heavy 的 Poisson 通常在零时刻没有到达。
    arrivals.extend((f.arrival_time,f.id) for f in env.flows.values())
    try:
        snap = env.observe()
        while env.time < 600-1e-9:
            work = cf.prepare_snapshot_with_candidates(env, snap)
            order = cf.stateless_order(sorted(work.flows),env.time,17)
            acts = {}
            for fid in order:
                valid = [p for p in work.candidates.get(fid,()) if env.can_preview_action(work,fid,Action.route(p))]
                act = cf.btrdr_action_for_flow(env,work,fid,valid)
                acts[fid] = act
                if act.kind != ActionKind.KEEP:
                    nxt = env.preview_action(work,fid,act)
                    work = replace(nxt,candidates={k:v for k,v in nxt.candidates.items() if k!=fid})
            snap = env.step(acts,order=order,until=600).snapshot
        counts = Counter(k for _,_,_,k in events)
        assert counts["complete"] == env.totals["completions"]
        assert len(arrivals) == len(env._seen_ids)
        # 分母为具有完整后续一秒观察窗的新流。只计此前已经到达的另一条流。
        totals = Counter()
        for t, fid in arrivals:
            if t > 599:
                continue
            totals["eligible"] += 1
            old = [(u,k) for u,j,born,k in events if j!=fid and born<t and -1e-9<=u-t<=1+1e-9]
            for label, hits in (("same",[k for u,k in old if abs(u-t)<=1e-9]),("within1",[k for _,k in old])):
                for k in set(hits):
                    totals[label+"_"+k] += 1
                totals[label+"_any"] += bool(hits)
        return dict(seed=seed,arrivals=len(arrivals),events=counts,per_arrival=totals)
    finally:
        env.geometry.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    raw=cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    assert raw["environment"]["switch_protocol"]=="make_before_break" and not raw["environment"]["allow_rejection"]
    rows=[]
    with cf.SharedWalkerGeometryTable(raw,enabled=True) as table, ProcessPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(measure,(raw,table.spec,seed)) for seed in range(101,109)]
        for n,job in enumerate(as_completed(jobs),1):
            rows.append(job.result());print(f"[{n}/8] 到达与旧路事件核对完成",flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"turnover.json").write_text(json.dumps(sorted(rows,key=lambda r:r["seed"]),indent=2))


if __name__=="__main__":
    main()
