"""场景 B 配对审计。只读原始 CSV 或已追踪的 JSON，不启动仿真。"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


def paired_rows(path, method):
    """校验每一局输入一致、足时且没有非法动作，防止将旧模型或截尾局混入。"""
    groups = {"btrdr_bw_greedy": {}, method: {}}
    if len(groups) != 2:
        raise ValueError("请指定学习模型列")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in groups:
                continue
            seed = int(row["seed"])
            group = groups[row["method"]]
            if seed in group or float(row["time_seconds"]) != 600 or int(row["invalid"]) or (
                row["hit_max_steps"].lower() != "false" or float(row["switch_cost"]) != 0
            ):
                raise ValueError(f"重复、截尾、带切换惩罚或非法记录 {seed}")
            group[seed] = row
    bw, model = groups.values()
    if set(model) != set(bw) or not model:
        raise ValueError("两组种子不完整")
    result = {}
    for seed, a in sorted(model.items()):
        b = bw[seed]
        keys = ("traffic_seed", "pat_seed", "order_seed", "actual_arrivals_sha256", "arrivals")
        if any(not a[k] or a[k] != b[k] for k in keys):
            raise ValueError(f"配对条件不同 {seed}")

        def diff(key):
            return float(a[key]) - float(b[key])

        # 加权中断和初始等待均以 600 秒为分母，保留原始流秒便于事件守恒校验。
        cost = diff("cost_per_physical_second")
        wait = diff("waiting_flow_seconds") / 600
        intr = diff("interruption_flow_seconds")
        # 每次错失对应流秒只是一种归一化，不能视为完整恢复时间样本。
        def burden(row):
            count = int(row["handover_missed_expiry"])
            return float(row["interruption_flow_seconds"])/count if count else None

        result[seed] = dict(model_per_miss=burden(a), bw_per_miss=burden(b),
                            model_misses=int(a["handover_missed_expiry"]),
                            bw_misses=int(b["handover_missed_expiry"]), delta=cost, wait=wait, interruption_s=intr,
                            latency=cost-wait-intr/300, switches=diff("switches"),
                            pat=diff("pat_starts"), missed=diff("handover_missed_expiry"),
                            completed=diff("completions"), bw=float(b["cost_per_physical_second"]),
                            arrivals=a["actual_arrivals_sha256"], pat_seed=a["pat_seed"],
                            order_seed=a["order_seed"], traffic_seed=a["traffic_seed"])
    return result


def matrix(runs):
    """按测试种子配对，训练模型不作为独立业务实现。拒绝跨批次对照漂移。"""
    ref = runs[0]
    if any(set(r) != set(range(1101, 1121)) for r in runs):
        raise ValueError("需要完整的 1101–1120")
    out = {}
    for seed, row in ref.items():
        if any(r[seed][k] != row[k] for r in runs
               for k in ("arrivals", "bw", "pat_seed", "order_seed", "traffic_seed")):
            raise ValueError(f"跨批次基线不一致 {seed}")
        ds = [r[seed]["delta"] for r in runs]
        out[seed] = dict(deltas=ds, mean=mean(ds), losses=sum(d > 0 for d in ds))
    return out


def screen(old, new):
    """在同批未参与微调的场景上筛选候选。仅供初筛，不作统计非劣证明。"""
    if not old or set(old) != set(new) or set(old).intersection(range(4001, 5000)) or (
        set(old).intersection(range(1101, 1121))
    ):
        raise ValueError("请使用独立的配对验证集")
    for seed in old:
        if any(old[seed][k] != new[seed][k] for k in
               ("arrivals", "pat_seed", "order_seed", "traffic_seed", "bw")):
            raise ValueError("模型与原版没有正确配对")
    # 相对同一个基线的差值再次相减，就得到候选相对原模型的实际开销变化。
    changes = {k: mean(new[s][k]-old[s][k] for s in old) for k in
               ("delta", "interruption_s", "switches", "pat", "completed")}
    passed = (changes["delta"] <= 0 and mean(r["delta"] for r in new.values()) < 0
              and changes["interruption_s"] <= 0 and changes["completed"] >= 0
              and changes["switches"] < 0 and changes["pat"] < 0
              and max(r["delta"] for r in new.values()) <= max(r["delta"] for r in old.values()))
    return dict(n=len(old), changes=changes, passed=passed)


def summarize_waiting(waiting_episodes):
    """统计新业务初始接入等待阶段的分状态、持有者归因及 P95/P99/max 分位数（严守流秒守恒）。"""
    flows, states, holders, classes = Counter(), Counter(), Counter(), Counter()
    closed = []
    for e in waiting_episodes:
        duration = e["duration_s"]
        if duration < 0 or not math.isclose(sum(e["seconds_by_wait_state"].values()), duration):
            raise ValueError("初始等待状态分解不守恒")
        if not math.isclose(sum(e["seconds_by_holder"].values()), duration):
            raise ValueError("初始等待持有者归因分解不守恒")
        flows[e["flow"]] += duration
        states.update(e["seconds_by_wait_state"])
        holders.update(e["seconds_by_holder"])
        classes[e.get("flow_class", "unknown")] += duration
        if not e["censored"]:
            closed.append(duration)
    closed.sort()
    return dict(
        count=len(waiting_episodes),
        censored=len(waiting_episodes) - len(closed),
        observed_s=sum(flows.values()),
        mean_observed_s=sum(flows.values()) / max(1, len(waiting_episodes)),
        admitted_mean_s=mean(closed) if closed else None,
        admitted_quantiles_s=[
            closed[math.ceil(q * len(closed)) - 1] if closed else None for q in (0.95, 0.99, 1.0)
        ],
        states_s=states,
        holders_s=holders,
        classes_s=classes,
        flows_s=flows,
    )


def summarize(episodes):
    """统计观察窗内流秒。右删失段参与成本核算，但不冒充完整恢复样本。"""
    flows, states, holders, causes = Counter(), Counter(), Counter(), Counter()
    closed = []
    for e in episodes:
        duration = e["duration_s"]
        if duration <= 0 or not math.isclose(sum(e["seconds_by_recovery_state"].values()), duration):
            raise ValueError("中断状态分解不守恒")
        if "seconds_by_holder" in e and not math.isclose(sum(e["seconds_by_holder"].values()), duration):
            raise ValueError("中断持有者归因分解不守恒")
        flows[e["flow"]] += duration
        states.update(e["seconds_by_recovery_state"])
        if "seconds_by_holder" in e:
            holders.update(e["seconds_by_holder"])
        causes[e["onset"]] += duration
        if not e["censored"]:
            closed.append(duration)
    closed.sort()
    return dict(count=len(episodes), censored=len(episodes)-len(closed),
                observed_s=sum(flows.values()), affected=len(flows),
                mean_observed_s=sum(flows.values()) / max(1, len(episodes)),
                recovered_mean_s=mean(closed) if closed else None,
                recovered_quantiles_s=[closed[math.ceil(q*len(closed))-1] if closed else None
                                       for q in (.95, .99, 1)],
                states_s=states, holders_s=holders, causes_s=causes, flows_s=flows)


def compare(a, b):
    """次数与每段观测时长使用对称分解，交叉项各分一半；如有初始等待与在服带宽积分则一并对比。"""
    if a["method"] != "Hetero-MAPPO" or b["method"] != "BTRDR-BW" or any(
        a[k] != b[k] for k in ("traffic_seed", "order_seed", "pat_seed", "arrivals_sha256", "config_sha256")
    ):
        raise ValueError("追踪结果未配对")
    x, y = [summarize(t["episodes"]) for t in (a, b)]
    for t, summary in ((a, x), (b, y)):
        if not math.isclose(summary["observed_s"], t["summary"]["interruption_flow_seconds"], abs_tol=1e-7):
            raise ValueError("逐流累计与环境不一致")
    def delta(key, src_a=x, src_b=y):
        d = Counter(src_a[key])
        d.subtract(src_b[key])
        return d
    n, m = x["count"], y["count"]
    u, v = x["mean_observed_s"], y["mean_observed_s"]
    # 某侧无事件时无法估计平均时长变化，全部观察差额归入事件出现项。
    if not n or not m:
        u = v = u or v
    out = dict(
        model=x, baseline=y, count_effect_s=(n-m)*(u+v)/2,
        duration_effect_s=(u-v)*(n+m)/2, state_delta_s=delta("states_s"),
        holder_delta_s=delta("holders_s"),
        onset_delta_s=delta("causes_s"),
        top_excess_s=[p for p in delta("flows_s").most_common(10) if p[1] > 0],
    )
    if "waiting_episodes" in a and "waiting_episodes" in b:
        wx, wy = [summarize_waiting(t["waiting_episodes"]) for t in (a, b)]
        for t, wsum in ((a, wx), (b, wy)):
            if not math.isclose(wsum["observed_s"], t["summary"]["waiting_flow_seconds"], abs_tol=1e-7):
                raise ValueError("初始等待逐流累计与环境不一致")
        out["waiting"] = dict(
            model=wx,
            baseline=wy,
            wait_delta_s=wx["observed_s"] - wy["observed_s"],
            state_delta_s=delta("states_s", wx, wy),
            holder_delta_s=delta("holders_s", wx, wy),
            class_delta_s=delta("classes_s", wx, wy),
            top_excess_wait_s=[p for p in delta("flows_s", wx, wy).most_common(10) if p[1] > 0],
        )
    if "service_bw" in a and "service_bw" in b:
        sb_a, sb_b = Counter(a["service_bw"]), Counter(b["service_bw"])
        sb_diff = sb_a.copy()
        sb_diff.subtract(sb_b)
        out["service_bw"] = dict(model=dict(sb_a), baseline=dict(sb_b), delta=dict(sb_diff))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--runs", nargs=2, action="append", metavar=("CSV", "METHOD"))
    choice.add_argument("--traces", nargs=2, type=Path, metavar=("MODEL", "BW"))
    choice.add_argument("--screen", nargs=3, metavar=("CSV", "PARENT", "CANDIDATE"))
    args = parser.parse_args()
    if args.screen:
        path, old, new = args.screen
        report = screen(paired_rows(path, old), paired_rows(path, new))
    elif args.runs:
        data = [paired_rows(*r) for r in args.runs]
        report = dict(matrix=matrix(data), models=data)
    else:
        report = compare(*(json.loads(p.read_text(encoding="utf8")) for p in args.traces))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
