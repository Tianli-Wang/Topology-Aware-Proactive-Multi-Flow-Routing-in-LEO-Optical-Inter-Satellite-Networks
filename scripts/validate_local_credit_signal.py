"""方案 1 离线信号信噪比对比验证：在同一批 10 秒随机策略轨迹上对比
原全网团队优势（team_raw / team_norm）、纯个人回报（self_only）、
方案 1 局域子团队优势（terminal_top3 / terminal_all）及 50/50 混合信号（blend_0.5）。

运行方式（在 asus-server 上通过 scripts/studio_simulation.py 登记）：
  python scripts/validate_local_credit_signal.py --workers 48 --output outputs/studio_jobs/<job>/result.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle
from statistics import mean, stdev
import sys

import numpy as np
import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.learning.local_credit import (
    compute_crossfitted_local_advantages,
    compute_local_neighbors,
    extract_flow_state_flags,
)
from leo_routing.learning.trainer import TrainConfig, collect_rollout, continuous_time_gae
from probe_heavy_learning import POL, cf, execute
from probe_heavy_signal import FirstOrder

SIGNALS = (
    "team_raw",
    "team_norm",
    "self_only",
    "local_top3",
    "local_all",
    "self_norm",
    "local_top3_norm",
    "local_all_norm",
    "blend_top3_0.5",
    "blend_all_0.5",
)


def _discounted_group_return(
    step_flow_rewards: list[dict[int, float]],
    durations: list[float],
    group: frozenset[int],
    decay_rate: float,
) -> float:
    """精确计算事件 0 时刻指定流集合 group 在当前 10 秒窗口内的指数折扣总回报。"""
    total = 0.0
    elapsed = 0.0
    for step_rew, dt in zip(step_flow_rewards, durations):
        disc = math.exp(-decay_rate * elapsed) if decay_rate > 0.0 else 1.0
        for fid in group:
            val = step_rew.get(fid)
            if val:
                total += disc * float(val)
        elapsed += max(0.0, float(dt))
    return total


def _group_preflop_features(
    group: frozenset[int],
    state_flags: dict[int, tuple[int, int, int, int]],
    durations: list[float],
    decay_rate: float,
) -> tuple[float, ...]:
    """提取事件 0 决策前仅依赖该流集合状态的 10 维基线特征。"""
    tau_0 = sum(max(0.0, float(dt)) for dt in durations)
    d_0 = (-math.expm1(-decay_rate * tau_0) / decay_rate) if decay_rate > 0.0 else tau_0
    n_wait = n_int = n_srv = n_pat = 0
    for fid in group:
        fl = state_flags.get(fid)
        if fl is not None:
            n_wait += fl[0]
            n_int += fl[1]
            n_srv += fl[2]
            n_pat += fl[3]
    return (
        1.0,
        float(len(group)),
        float(n_wait),
        float(n_int),
        float(n_srv),
        float(n_pat),
        d_0,
        float(n_wait) * d_0,
        float(n_int) * d_0,
        float(n_srv) * d_0,
    )


def branch(env, packet, pair, index, model, seed, cfg, decay_rate: float = 0.05):
    """沿用 probe_heavy_signal 完全相同的首轮干预与随机未来，仅同步读取逐流记账与邻域回报。"""
    # 在首轮决策前用只读快照提取三种邻域（不消耗任何 random/torch RNG）
    snap0 = env.observe()
    if cfg.btrdr_candidates:
        snap0 = btrdr_candidate_snapshot(
            snap0,
            processing_s=env.config.relay_processing_s,
            max_paths=env.config.max_paths,
            use_lookahead=cfg.use_lookahead,
            max_hops=env.config.max_hops,
        )
    target_fid = int(packet["fid"])
    state_flags0 = extract_flow_state_flags(snap0)
    nbrs_by_mode = {
        mode: compute_local_neighbors(snap0, mode=mode)[target_fid]
        for mode in ("self", "terminal_top3", "terminal_all")
    }
    total_flows0 = len(snap0.flows)

    fixed = dict(packet["prefix_actions"])
    fixed[target_fid] = pair[index]
    original = model.masked_distribution
    start = env.time
    rng = FirstOrder(seed)
    rng.first = packet["order"]
    logit = []
    first = True
    step = env.step

    def check(actions, *args, **kwargs):
        nonlocal first
        if first:
            assert all(actions[f] == a for f, a in fixed.items())
            first = False
        return step(actions, *args, **kwargs)

    def force(graph, i, mask, **kwargs):
        dist = original(graph, i, mask, **kwargs)
        fid = graph.flow_ids[i]
        if first and fid in fixed:
            opts = graph.actions[i]
            j = opts.index(fixed[fid])
            assert mask[j]
            if fid == target_fid:
                logit.append(float(dist.logits[opts.index(pair[1])] - dist.logits[opts.index(pair[0])]))
            dist.sample = lambda: torch.tensor(j)
        return dist

    # 启用 local_credit_weight=0.5 让 collect_rollout 触发 step_flow_rewards 记录（不消耗 RNG）
    cfg_rec = replace(cfg, local_credit_weight=0.5, local_credit_mode="terminal_top3")
    torch.manual_seed(seed)
    model.masked_distribution = force
    env.step = check
    try:
        batch = collect_rollout(env, model, cfg_rec.rollout_event_cap, cfg_rec, rng)
    finally:
        model.masked_distribution = original
        env.step = step
    assert len(logit) == 1 and not env.totals["invalid"]

    rewards, values, durations = [
        torch.tensor(z, dtype=torch.float32)
        for z in (batch.rewards, batch.values, batch.durations)
    ]
    adv, _ = continuous_time_gae(
        rewards, values, durations, batch.bootstrap_value,
        cfg.discount_rate, cfg.gae_lambda, gae_decay_rate=cfg.gae_decay_rate,
    )
    std = adv.std(unbiased=False)
    norm = (adv - adv.mean()) / (std + 1e-8) if std > 1e-8 else adv
    active = sum(int(s.mask.sum()) > 1 for s in batch.flow_samples[0])
    assert active and env.time > start

    # 计算并验证首步逐流折扣回报总和守恒
    step0_rew = batch.step_flow_rewards[0]
    assert abs(sum(step0_rew.values()) - float(batch.rewards[0])) < 1e-6

    ret_self = _discounted_group_return(batch.step_flow_rewards, batch.durations, nbrs_by_mode["self"], decay_rate)
    ret_top3 = _discounted_group_return(batch.step_flow_rewards, batch.durations, nbrs_by_mode["terminal_top3"], decay_rate)
    ret_all = _discounted_group_return(batch.step_flow_rewards, batch.durations, nbrs_by_mode["terminal_all"], decay_rate)

    feat_self = list(_group_preflop_features(nbrs_by_mode["self"], state_flags0, batch.durations, decay_rate))
    feat_top3 = list(_group_preflop_features(nbrs_by_mode["terminal_top3"], state_flags0, batch.durations, decay_rate))
    feat_all = list(_group_preflop_features(nbrs_by_mode["terminal_all"], state_flags0, batch.durations, decay_rate))

    tau_0 = sum(max(0.0, float(dt)) for dt in batch.durations)
    return dict(
        logit=logit[0],
        reward=float(rewards.sum()),
        team_raw=float(adv[0]),
        team_norm=float(norm[0]),
        self_only=float(ret_self),
        local_top3=float(ret_top3),
        local_all=float(ret_all),
        feat_self=feat_self,
        feat_top3=feat_top3,
        feat_all=feat_all,
        tau_0=float(tau_0),
        total_flows=int(total_flows0),
        nbr_sizes={m: len(g) for m, g in nbrs_by_mode.items()},
        active=active,
        seconds=env.time - start,
        steps=len(adv),
    )


def run(raw, spec, directory, folder, label, key, j, seq, decay_rate):
    with (folder / (label + ".pkl")).open("rb") as file:
        packet, pair = pickle.load(file)
    template = cf.build_env_from_raw(packet["seed"], raw, shared_table_spec=spec)
    cfg = TrainConfig(**dict(raw["training"], device="cpu", use_amp_bf16=False))
    try:
        env, _ = cf.restore_counterfactual_state(template, packet)
        seed = 49000000000 + 100 * seq + j
        fork, digest = cf.resample_future_env(env, seed)
        out = [
            branch(cf.clone_env_for_counterfactual(fork), packet, pair, i, POL[key].model, seed, cfg, decay_rate)
            for i in (0, 1)
        ]
        return dict(id=f"{label}-{key}-{j}", label=label, key=key, trial=j, digest=digest, branches=out)
    finally:
        if hasattr(template.geometry, "close"):
            template.geometry.close()


def _attach_crossfitted_normalized_signals(rows: list[dict]) -> None:
    """按模型与来源状态分组，使用留一状态交叉拟合计算标准化局域优势与 50/50 混合信号。"""
    for key in ("slow7", "slow17"):
        sub = [r for r in rows if r["key"] == key]
        labels = sorted({r["label"] for r in sub})
        for mode, ret_k, feat_k, norm_k in (
            ("self", "self_only", "feat_self", "self_norm"),
            ("top3", "local_top3", "feat_top3", "local_top3_norm"),
            ("all", "local_all", "feat_all", "local_all_norm"),
        ):
            per_r_rets, per_r_feats, per_r_hors, refs = [], [], [], []
            for lbl in labels:
                grp = [r for r in sub if r["label"] == lbl]
                rets, feats, hors = [], [], []
                for r in grp:
                    for b_idx in (0, 1):
                        b = r["branches"][b_idx]
                        rets.append(b[ret_k])
                        feats.append(b[feat_k])
                        hors.append(b["tau_0"])
                        refs.append(b)
                per_r_rets.append(rets)
                per_r_feats.append(feats)
                per_r_hors.append(hors)
            advs, _, _ = compute_crossfitted_local_advantages(
                per_r_rets, per_r_feats, per_r_hors, min_horizon_s=2.0, local_weight=0.5
            )
            for b, val in zip(refs, advs):
                b[norm_k] = float(val)
        for r in sub:
            for b in r["branches"]:
                b["blend_top3_0.5"] = 0.5 * b["team_norm"] + 0.5 * b["local_top3_norm"]
                b["blend_all_0.5"] = 0.5 * b["team_norm"] + 0.5 * b["local_all_norm"]


def summarize(rows: list[dict], key_path: Path, suffix_paths: tuple[Path, Path], old_signal_path: Path | None) -> dict:
    """统计复现精度、邻域压缩比，以及各信号在 BC 排错态与 RL 高损失子集上的信噪比。"""
    states = [x for t in json.loads(key_path.read_text(encoding="utf-8")) for x in t["rows"]]
    failed = [x for x in states if x["scores"]["bc"][0] * (1 if x["gain"] > 0 else -1) < 0]

    # 若存在历史 learn-signal-1213 结果，逐例比对 team_raw / team_norm 确保零 RNG 漂移
    max_repro_err = None
    if old_signal_path is not None and old_signal_path.exists():
        old_rows = json.loads(old_signal_path.read_text(encoding="utf-8"))
        old_map = {r["id"]: r for r in old_rows}
        errs = []
        for r in rows:
            o = old_map.get(r["id"])
            if o is not None:
                assert o["digest"] == r["digest"], f"digest 不一致：{r['id']}"
                for b_new, b_old in zip(r["branches"], o["branches"]):
                    errs.append(abs(b_new["team_raw"] - b_old["raw"]))
                    errs.append(abs(b_new["team_norm"] - b_old["norm"]))
        max_repro_err = max(errs) if errs else None

    # 载入 RL 续跑 5 次未来真值（与 report_heavy_learning.py 同口径）
    suffix_rows = []
    for sp in suffix_paths:
        if sp.exists():
            suffix_rows.extend(json.loads(sp.read_text(encoding="utf-8")))

    out: dict = {"max_repro_err_vs_learn_signal": max_repro_err, "models": {}}
    for key in ("slow7", "slow17"):
        sub = [r for r in rows if r["key"] == key]
        # 平均邻域流数与全网总流数
        total_flows_mean = mean(b["total_flows"] for r in sub for b in r["branches"])
        nbr_means = {
            m: mean(b["nbr_sizes"][m] for r in sub for b in r["branches"])
            for m in ("self", "terminal_top3", "terminal_all")
        }

        # 构造两个评估集合：1) 22 个 BC 排错态；2) RL 自续跑高损失二选一子集
        eval_sets: dict[str, list[tuple[str, int]]] = {
            "bc_failed_22": [(x["label"], 1 if x["gain"] > 0 else -1) for x in failed],
        }
        if suffix_rows:
            rl_high = []
            for x in failed:
                grp = [s for s in suffix_rows if s["label"] == x["label"] and s["key"] == key]
                if len(grp) == 5:
                    a, b = map(mean, zip(*(s["costs"] for s in grp)))
                    real = mean(s["actual"]["cost"] for s in grp)
                    if real - min(a, b) >= 20.0 and grp[0]["actual"]["actual"] != -1:
                        rl_high.append((x["label"], 1 if a > b else -1))
            eval_sets["rl_high_loss"] = rl_high

        model_report: dict = {
            "mean_total_flows": total_flows_mean,
            "mean_nbr_size": nbr_means,
            "subsets": {},
        }
        for set_name, items in eval_sets.items():
            sig_stats = {}
            for sig in SIGNALS:
                ok_mean = 0
                ok_all = 0
                ok_detour = 0
                n_detour = 0
                ok_occupy = 0
                n_occupy = 0
                snrs = []
                signed_means = []
                for lbl, direction in items:
                    trials = [r for r in sub if r["label"] == lbl]
                    assert len(trials) == 3
                    diffs = [direction * (t["branches"][1][sig] - t["branches"][0][sig]) for t in trials]
                    m_diff = mean(diffs)
                    sd_diff = stdev(diffs) if len(diffs) > 1 else 0.0
                    signed_means.append(m_diff)
                    if sd_diff > 1e-12:
                        snrs.append(m_diff / sd_diff)
                    if m_diff > 0:
                        ok_mean += 1
                    if min(diffs) > 0:
                        ok_all += 1
                    if direction > 0:
                        n_detour += 1
                        ok_detour += int(m_diff > 0)
                    else:
                        n_occupy += 1
                        ok_occupy += int(m_diff > 0)
                sig_stats[sig] = {
                    "n": len(items),
                    "support_mean": ok_mean,
                    "support_all3": ok_all,
                    "support_rate": ok_mean / len(items) if items else 0.0,
                    "all3_rate": ok_all / len(items) if items else 0.0,
                    "detour_correct": [ok_detour, n_detour],
                    "occupy_correct": [ok_occupy, n_occupy],
                    "mean_signed_snr": mean(snrs) if snrs else 0.0,
                    "mean_signed_diff": mean(signed_means) if signed_means else 0.0,
                }
            model_report["subsets"][set_name] = sig_stats
        out["models"][key] = model_report
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decay-rate", type=float, default=0.05)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    folder = Path("outputs/studio_jobs/learn-key-1213")
    if args.pilot:
        labels = sorted(p.stem for p in folder.glob("*.pkl"))[:2]
    else:
        labels = []
        data = json.loads(Path("outputs/studio_jobs/heavy-stage1-1213/result.json").read_text(encoding="utf-8"))
        for t in data["results"]:
            idx = 0
            for r in t["rows"]:
                if not r["extra"]:
                    continue
                gain = mean(x["gains"]["60"] for x in r["extra"])
                if abs(gain) >= 20 and gain * r["gains"]["60"] > 0:
                    labels.append(f"{t['source']}-{t['seed']}-{r['flow']}-{r['index']}-{idx}")
                    idx += 1
        labels.sort()
        assert len(set(labels)) == len(labels) == 46

    tasks = [
        (folder, label, key, j, seq, float(args.decay_rate))
        for j in (range(1) if args.pilot else range(3))
        for seq, label in enumerate(labels)
        for key in ("slow7", "slow17")
    ]
    execute(args, run, tasks, full=False)

    if not args.pilot:
        rows = json.loads(args.output.read_text(encoding="utf-8"))
        _attach_crossfitted_normalized_signals(rows)
        args.output.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
        summary = summarize(
            rows,
            folder / "result.json",
            (
                Path("outputs/studio_jobs/learn-suffix-1213/result.json"),
                Path("outputs/studio_jobs/learn-suffix2-1213/result.json"),
            ),
            Path("outputs/studio_jobs/learn-signal-1213/result.json"),
        )
        args.output.with_name("summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
