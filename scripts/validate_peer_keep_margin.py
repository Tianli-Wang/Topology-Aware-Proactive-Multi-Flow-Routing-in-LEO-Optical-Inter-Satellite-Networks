"""用已完成的开发集冻结 KEEP 收益阈值，再做独立 Heavy 配对回放。"""

import argparse
import json
import math
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from statistics import mean

import torch

import counterfactual_replay as cf
from cf_multifuture import future_env
from validate_peer_residual import heavy
from leo_routing.learning.peer_service_preview import preview_cost, terminal_peers


def keep_margin(x, choice):
    """预测总接入等待的改善量，正值支持偏离，单位为流秒。"""
    return float(sum(x[0][:2]) - sum(x[choice][:2]))


def gated(choice, label, margin, threshold):
    # 仅收紧主动 KEEP；绕路仍沿用冻结 Actor 的原选择。
    if choice and label == "KEEP" and margin <= threshold:
        return 0
    return choice


def calibrate(development):
    """相同状态、相同未来，仅重算挡下已有 KEEP 后的配对收益。"""
    files = sorted(development.glob("heavy_*.json"))
    assert [p.stem for p in files] == [f"heavy_{s}" for s in range(311, 317)]
    records = [json.loads(p.read_text()) for p in files]
    assert all(
        len(rows) == 4 and all(len(r["copies"]) == 4 for r in rows) for rows in records
    )

    def gain(r, threshold):
        k = r["choices"]["learned"]
        chosen = gated(k, r["actions"][k], keep_margin(r["features"], k), threshold)
        return mean(c["learned"] for c in r["copies"]) if chosen == k else 0.0

    # 预定有限网格，按业务种子等权取平均；并列时采用更保守的阈值。
    scores = {
        t: mean(mean(gain(r, t) for r in rows) for rows in records)
        for t in (0.0, 5.0, 10.0, 20.0, 30.0)
    }
    return max(scores, key=lambda t: (scores[t], t)), scores


def replay(ef, w, order, idx, prefix, fid, peers, act, *, port_peers=None):
    """按仿真积分时的服务状态，把等待和中断流秒归到互斥的三组。"""
    counts = Counter()
    groups = {fid: "focal", **{p: "peers" for p in peers}}
    group_names = ["focal", "peers", "other"]
    if port_peers is not None:
        groups.update({p: "port_peers" for p in port_peers if p not in groups})
        group_names.insert(2, "port_peers")

    def observe(env, duration):
        for f in env.flows.values():
            if not f.service_path:
                kind = "interruption" if f.ever_served else "waiting"
                counts[groups.get(f.id, "other"), kind] += duration

    result = cf.run_counterfactual_branch(
        ef, w, order, idx, prefix, fid, act, order_seed=17, observer=observe
    )
    out = {"total": result["c_60"]}
    wait = interruption = 0.0
    for group in group_names:
        a, b = counts[group, "waiting"], counts[group, "interruption"]
        out[f"{group}_waiting"] = a
        out[f"{group}_interruption"] = b
        wait += a
        interruption += b
    assert math.isclose(wait, result["wait_60"], abs_tol=1e-6)
    assert math.isclose(interruption, result["int_60"], abs_tol=1e-6)
    # 保留时延、切换等其余目标项的合计，避免把总成本误写成等待加中断。
    weights = ef.config.weights
    out["other_cost_terms"] = (
        result["c_60"] - weights.waiting * wait - weights.interruption * interruption
    )
    return out


def audit(
    threshold,
    env,
    w,
    order,
    idx,
    prefix,
    fid,
    peers,
    acts,
    legal,
    x,
    logits,
    picks,
    seed,
    state,
    service_window=False,
    port_preview=False,
):
    k = picks["learned"]
    labels = [cf.action_label(a, legal) for a in acts]
    margin = keep_margin(x, k)
    picks["gated"] = gated(k, labels[k], margin, threshold)
    window = {}
    port = {}
    expanded = (
        terminal_peers(w, order[idx + 1 :], legal, peers) if port_preview else None
    )
    if service_window:
        picks["window_wait"] = picks["window_joint"] = k
        if k and labels[k] == "KEEP":
            baseline, before = preview_cost(env, w, fid, peers, acts[0])
            proposal, after = preview_cost(env, w, fid, peers, acts[k])
            # 两个版本共享同一份预约与释放预览，只切换目标中是否含首次失路代价。
            wait_margin = sum(r["wait"] for r in before.values()) - sum(
                r["wait"] for r in after.values()
            )
            joint_margin = baseline - proposal
            picks["window_wait"] = gated(k, labels[k], wait_margin, 0.0)
            picks["window_joint"] = gated(k, labels[k], joint_margin, 0.0)
            window = dict(
                wait_margin=wait_margin,
                joint_margin=joint_margin,
                baseline=before,
                proposal=after,
            )
    if port_preview:
        picks["port_joint"] = picks["window_joint"]
        if window:
            # 比较两种预览时保持局部动态、代价权重和决策门相同，仅扩大纳入的流。
            if expanded == peers:
                port = window
            else:
                before_cost, before = preview_cost(env, w, fid, expanded, acts[0])
                after_cost, after = preview_cost(env, w, fid, expanded, acts[k])
                port = dict(
                    joint_margin=before_cost - after_cost,
                    baseline=before,
                    proposal=after,
                )
            picks["port_joint"] = gated(k, labels[k], port["joint_margin"], 0.0)
    paired = []
    for rep in range(4):
        # 所有动作共享一份重抽的未来，每个状态的四份未来互相独立。
        fork, digest = future_env(env, 30000000000 + 1000 * seed + 10 * state + rep)
        results = {
            j: replay(
                fork, w, order, idx, prefix, fid, peers, acts[j], port_peers=expanded
            )
            for j in sorted(set(picks.values()))
        }
        delta = {
            m: {key: results[0][key] - val for key, val in results[j].items()}
            for m, j in picks.items()
        }
        paired.append(dict(arrivals_sha256=digest, gains=delta))
    assert len({c["arrivals_sha256"] for c in paired}) == 4
    return dict(
        seed=seed,
        time=env.time,
        fid=fid,
        peers=peers,
        actions=labels,
        choices=picks,
        margin=margin,
        features=x.tolist(),
        window=window,
        port=port,
        expanded_peers=expanded,
        copies=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--service-window",
        action="store_true",
        help="对比寿命感知预约预览的等待目标和等待加中断目标",
    )
    parser.add_argument(
        "--port-preview",
        action="store_true",
        help="对比同边与同端口未决流，使用独立种子",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    threshold, scores = calibrate(args.development)
    weights = json.loads((args.development / "weights.json").read_text())["7"]
    service_window = args.service_window or args.port_preview
    first_seed = 361 if args.port_preview else 341 if service_window else 321
    seeds = list(range(first_seed, first_seed + 10))
    plan = dict(
        threshold=threshold,
        development_gains=scores,
        seeds=seeds,
        weights=weights,
        service_window=service_window,
        service_window_threshold=0.0 if service_window else None,
        port_preview=args.port_preview,
    )
    (args.output / "protocol.json").write_text(json.dumps(plan, indent=2))
    print(f"[1/11] 开发集阈值已冻结：{threshold:g} 流秒", flush=True)

    torch.set_num_threads(1)
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    cf._ensure_cpp_backend(True)
    with (
        cf.SharedWalkerGeometryTable(raw, enabled=True) as table,
        ProcessPoolExecutor(
            max_workers=len(seeds), mp_context=mp.get_context("fork")
        ) as pool,
    ):
        jobs = {
            pool.submit(
                heavy,
                raw,
                table.spec,
                s,
                weights,
                True,
                partial(
                    audit,
                    threshold,
                    service_window=service_window,
                    port_preview=args.port_preview,
                ),
            ): s
            for s in seeds
        }
        for n, job in enumerate(as_completed(jobs), 2):
            rows = job.result()
            assert len(rows) == 4, f"种子 {jobs[job]} 的采样窗口未取满"
            (args.output / f"heavy_{jobs[job]}.json").write_text(json.dumps(rows))
            print(f"[{n}/11] 完成独立业务种子 {jobs[job]}", flush=True)


if __name__ == "__main__":
    main()
