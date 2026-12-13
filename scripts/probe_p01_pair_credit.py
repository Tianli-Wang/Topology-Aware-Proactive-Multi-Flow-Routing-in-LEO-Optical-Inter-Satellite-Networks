"""扩展最后一槽配对回放并留出整组场景；只拟合独立小打分器，不修改 MAPPO。"""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from cf_same_edge_slots import SHARED, fixture, outcome, snap_with_routes
from leo_routing.core.models import Action, LinkStatus
from leo_routing.learning.trainer import load_policy
from probe_p01_last_slot import probe_actor


# 以 (占用量、A 任务量、A 绕路条件) 为组；同组全部 B 备路只进入同一分区。
SPLIT = {
    "fit": ((2, 3), (5., 10., 16.), (1., 3., 6.), (0.5, 2.0, 4., 8., None)),
    "holdout": ((2, 3), (4., 7., 13., 20.), (1.5, 2.5, 4.5), (1., 3., 6., 10., None)),
}


def observable_features(env, state, paths):
    """只从出手前快照取量；估算时间不是模拟器的反事实标签。"""
    def ready(path):
        waits = []
        for edge in path:
            link = state.links[edge]
            if link.status == LinkStatus.ACTIVE:
                waits.append(0.)
            elif link.status == LinkStatus.PAT:
                waits.append(link.remaining_pat)
            else:
                waits.append(state.pat_duration_s[edge])
        return max(waits, default=0.)

    a = state.flows[0]
    ar, ad = (ready(path) for path in paths[0])
    slot_seconds = a.remaining_data / a.rate + ar
    spare = state.channel_slots - state.occupied_slots.get(SHARED, 0)
    br = ready(paths[1][0])
    backup = [p for p in paths[1][1:] if env.can_preview_action(state, 1, Action.route(p))]
    has_backup = bool(backup)
    b_alt = min(map(ready, backup), default=0.)
    own_cost = ad - ar
    # 理想化近似：最后一槽被拿时，可等待释放或走 B 备路；不假定后续策略必会选更快者。
    b_wait = min(b_alt, slot_seconds) if has_backup else slot_seconds
    externality = max(0., b_wait - br) if spare == 1 else 0.
    active = float(spare == 1)
    own = [ar, ad, slot_seconds, active]
    full = own + [br, float(has_backup), b_alt, externality,
                  active * slot_seconds, active * b_alt, active * float(has_backup)]
    return own, full, externality - own_cost


def score_case(split, occupied, hold, extra, backup, models):
    env, paths = fixture(occupied, backup, hold=hold, detour_extra=extra)
    state = snap_with_routes(env, paths)
    opts = {"reuse": Action.route(paths[0][0]), "detour": Action.route(paths[0][1]),
            "wait": Action.keep()}
    assert all(env.can_preview_action(state, 0, action) for action in opts.values())
    own, full, formula = observable_features(env, state, paths)
    # 只干预 A 这一次动作；B 和后续所有决策在两支都沿用同一继续策略。
    routes = {name: outcome(occupied, backup, name, hold=hold, detour_extra=extra)
              for name in ("reuse", "detour")}
    diff = routes["reuse"]["cost"] - routes["detour"]["cost"]
    assert routes["reuse"]["peer_can_share"] == (occupied < 3)
    models_score = ({n: probe_actor(env, state, opts, m)["detour_vs_reuse_log_odds"]
                     for n, m in models.items()} if split == "holdout" else {})
    return dict(split=split, group=f"{occupied}/{hold}/{extra}", occupied=occupied,
                a_data=hold, a_detour_extra=extra, b_backup=backup, gain=diff,
                reuse=routes["reuse"], detour=routes["detour"], own=own, full=full,
                predictions={"physics_rule": formula, **models_score})


def fit(rows, feature):
    """拟合正值=绕路省团队成本；标准化和线性系数只由拟合组决定。"""
    x = np.array([r[feature] for r in rows])
    y = np.array([r["gain"] for r in rows])
    avg, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z = (x-avg)/scale
    coef = np.linalg.solve(z.T@z/len(z) + .05*np.eye(z.shape[1]), z.T@(y-y.mean())/len(z))
    return avg, scale, float(y.mean()), coef


def evaluate(rows, name):
    y = np.array([r["gain"] for r in rows])
    p = np.array([r["predictions"][name] for r in rows])
    eps = 1e-8
    pos, neg = y > eps, y < -eps
    assert pos.any() and neg.any()
    chosen = p > eps
    hit = chosen == pos
    flip = []
    for group in sorted({r["group"] for r in rows}):
        in_group = np.array([r["group"] == group for r in rows])
        if (pos & in_group).any() and (neg & in_group).any():
            flip.append(bool(hit[in_group & (pos | neg)].all()))
    return dict(n_yield=int(pos.sum()), n_keep=int(neg.sum()), ties=int((~(pos|neg)).sum()),
                yield_correct=int(hit[pos].sum()), keep_correct=int(hit[neg].sum()),
                balanced_accuracy=float((hit[pos].mean()+hit[neg].mean())/2),
                all_correct_flip_groups=f"{sum(flip)}/{len(flip)}",
                mean_regret=float(np.where(hit | ~(pos|neg), 0., np.abs(y)).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {f"frozen_{r.name}": load_policy(r/"checkpoint.pt", device="cpu") for r in args.run}
    for m in models.values():
        m.model.eval()
    cases = [(split, *vals) for split, axes in SPLIT.items() for vals in product(*axes)]
    rows = []
    for i, case in enumerate(cases, 1):
        rows.append(score_case(*case, models))
        if i % 10 == 0 or i == len(cases):
            print(f"[{i}/{len(cases)}] 反事实配对完成", flush=True)
    fit_rows = [r for r in rows if r["split"] == "fit"]
    blind_rows = [r for r in rows if r["split"] == "holdout"]
    assert {r["group"] for r in fit_rows}.isdisjoint({r["group"] for r in blind_rows})
    for name, feature in (("a_only_ridge", "own"), ("paired_ridge", "full")):
        mean, scale, ybar, coef = fit(fit_rows, feature)
        for r in blind_rows:
            r["predictions"][name] = float((np.array(r[feature])-mean)/scale @ coef+ybar)
    names = blind_rows[0]["predictions"]
    metrics = {n: evaluate(blind_rows, n) for n in names}
    last_slot = {n: evaluate([r for r in blind_rows if r["occupied"] == 3], n) for n in names}
    payload = dict(fit_cases=len(fit_rows), holdout_cases=len(blind_rows),
                   metrics=metrics, last_slot_metrics=last_slot, cases=rows)
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                           encoding="utf-8")
    with args.output.with_name("holdout_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["group", "occupied", "a_data", "a_detour_extra", "b_backup", "gain"]
        writer = csv.DictWriter(f, fieldnames=fields+list(names))
        writer.writeheader()
        for r in blind_rows:
            writer.writerow({**{k:r[k] for k in fields}, **r["predictions"]})
    print(json.dumps(dict(holdout=metrics, last_slot=last_slot), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
