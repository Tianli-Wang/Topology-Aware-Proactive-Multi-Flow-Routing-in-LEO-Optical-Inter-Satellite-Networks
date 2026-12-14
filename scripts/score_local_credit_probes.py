"""阶段二小规模在线对比只读评分脚本：
1. 在 learn-key-1213（22 个 BC 排错态）与 p0c-main-1214（34 个盲测竞争态）上评估 bc / team_15 / local_15；
2. 汇总 local-s1-eval-1214 的 10 种子 600 秒闭环指标。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import pickle
from statistics import mean, median

import torch

import counterfactual_replay as cf
from leo_routing.learning import batching
from leo_routing.learning.trainer import load_policy


def _pair_loss(gain: float, margin: float) -> float:
    return max(0.0, gain) - (gain if margin > 0.0 else 0.0)


@torch.no_grad()
def score_learn_key(models: dict[str, object], raw: dict, key_dir: Path) -> dict:
    """在 learn-key-1213 重建的 46 个状态（重点统计 22 个 BC 排错态）上评分。"""
    states = [x for t in json.loads((key_dir / "result.json").read_text(encoding="utf-8")) for x in t["rows"]]
    failed = [x for x in states if x["scores"]["bc"][0] * (1 if x["gain"] > 0 else -1) < 0]
    assert len(failed) == 22

    # 按业务种子分组，只构造一次环境模板并共享星历表
    rows_out: dict[str, list[dict]] = {name: [] for name in models}
    bc_errs_policy: list[float] = []
    bc_errs_btrdr: list[float] = []
    with cf.SharedWalkerGeometryTable(raw, enabled=True) as shared:
        template_cache: dict[int, object] = {}
        try:
            for item in failed:
                label = item["label"]
                with (key_dir / f"{label}.pkl").open("rb") as stream:
                    packet, pair = pickle.load(stream)
                seed = int(packet["seed"])
                if seed not in template_cache:
                    template_cache[seed] = cf.build_env_from_raw(seed, raw, shared_table_spec=shared.spec)
                env, _ = cf.restore_counterfactual_state(template_cache[seed], packet)
                # 严格对齐 sample_round / probe_heavy_learning.recover：无论前序流是否 KEEP，均撤去其已决候选
                work = replace(env.observe(), candidates=dict(packet["round_start_candidates"]))
                for prev_fid in packet["order"][: packet["idx"]]:
                    act = packet["prefix_actions"][prev_fid]
                    nxt = env.preview_action(work, prev_fid, act)
                    assert nxt is not None
                    work = replace(nxt, candidates={k: v for k, v in nxt.candidates.items() if k != prev_fid})
                graph = cf.build_hetero_graph(work, allow_cancel=True, use_lookahead=True, compact_edges=True)
                idx = graph.flow_ids.index(int(packet["fid"]))
                opts = graph.actions[idx]
                a, b = opts.index(pair[0]), opts.index(pair[1])
                mask = torch.tensor(env.can_preview_actions(work, int(packet["fid"]), opts), dtype=torch.bool)
                assert mask[a] and mask[b]
                gain = float(item["gain"])
                for name, pol in models.items():
                    dist = pol.model.masked_distribution(graph, idx, mask)
                    margin = float(dist.logits[b] - dist.logits[a])
                    if name == "bc":
                        ref_margin = float(item["scores"]["bc"][0])
                        diff = abs(margin - ref_margin)
                        if label.startswith("btrdr-"):
                            assert diff < 0.05 and (margin > 0.0) == (ref_margin > 0.0), (label, margin, ref_margin)
                            bc_errs_btrdr.append(diff)
                        else:
                            assert diff < 1e-3, (label, margin, ref_margin)
                            bc_errs_policy.append(diff)
                    best = int(dist.probs.argmax())
                    preferred_slot = b if gain > 0 else a
                    rows_out[name].append(
                        {
                            "label": label,
                            "gain": gain,
                            "margin": margin,
                            "correct": (margin * (1.0 if gain > 0 else -1.0)) > 0.0,
                            "preferred_prob": float(dist.probs[preferred_slot]),
                            "third_action": best not in (a, b),
                            "loss": _pair_loss(gain, margin),
                        }
                    )
        finally:
            for env_t in template_cache.values():
                if hasattr(env_t.geometry, "close"):
                    env_t.geometry.close()

    summary = {
        "max_bc_err_policy": max(bc_errs_policy) if bc_errs_policy else 0.0,
        "max_bc_err_btrdr": max(bc_errs_btrdr) if bc_errs_btrdr else 0.0,
    }
    for name, items in rows_out.items():
        summary[name] = {
            "n": len(items),
            "correct": sum(1 for x in items if x["correct"]),
            "below_1pct": sum(1 for x in items if x["preferred_prob"] < 0.01),
            "third_action": sum(1 for x in items if x["third_action"]),
            "median_preferred_prob": median(x["preferred_prob"] for x in items),
            "mean_loss": mean(x["loss"] for x in items),
        }
    return summary


@torch.no_grad()
def score_p0c_blind(models: dict[str, object], capture_dir: Path, update_dir: Path) -> dict:
    """在 p0c-main-1214 34 个盲测竞争态上评估相对排名与损失。"""
    updates = json.loads((update_dir / "result.json").read_text(encoding="utf-8"))
    capture_map = {
        x["id"]: x
        for x in json.loads((capture_dir / "result.json").read_text(encoding="utf-8"))
        if x.get("hit")
    }
    by_key = {}
    for u in updates:
        if u["arm"] == "team":
            by_key[u["key"]] = {"test": u["test"], "gains": {tag: mean(u["gains"][tag]) for tag in u["test"]}}
    assert set(by_key) == {"slow7", "slow17"}

    rows_by_group: dict[str, dict[str, list[dict]]] = {
        grp: {name: [] for name in models} for grp in ("slow7", "slow17", "all34")
    }
    for key in ("slow7", "slow17"):
        for tag in by_key[key]["test"]:
            item = capture_map[tag]
            a, b = item["hit"]["slots"]
            gain = float(by_key[key]["gains"][tag])
            with (capture_dir / f"{tag}.samples").open("rb") as stream:
                records, _ = pickle.load(stream)
            sample = next(
                samples[idx]
                for e, samples, idx in records
                if idx is not None and e == item["hit"]["event"]
            )
            chunk, = batching._prepare_actor_chunks_cpu([sample], chunk_size=1)
            for name, pol in models.items():
                logits, _, masks = batching._forward_actor_chunk_masked_logits(pol.model, chunk)
                assert masks[0, a] and masks[0, b]
                lp = logits[0].log_softmax(0)
                probs = lp.exp()
                margin = float(lp[b] - lp[a])
                best = int(lp.argmax())
                preferred_slot = b if gain > 0 else a
                rec = {
                    "tag": tag,
                    "gain": gain,
                    "margin": margin,
                    "correct": (margin * (1.0 if gain > 0 else -1.0)) > 0.0,
                    "preferred_prob": float(probs[preferred_slot]),
                    "third_action": best not in (a, b),
                    "loss": _pair_loss(gain, margin),
                }
                rows_by_group[key][name].append(rec)
                rows_by_group["all34"][name].append(rec)

    summary = {}
    for grp, grp_dict in rows_by_group.items():
        summary[grp] = {}
        bc_correct = {r["tag"]: r["correct"] for r in grp_dict["bc"]}
        for name, items in grp_dict.items():
            summary[grp][name] = {
                "n": len(items),
                "correct": sum(1 for x in items if x["correct"]),
                "flipped_vs_bc": sum(1 for x in items if x["correct"] and not bc_correct[x["tag"]]),
                "broken_vs_bc": sum(1 for x in items if not x["correct"] and bc_correct[x["tag"]]),
                "below_1pct": sum(1 for x in items if x["preferred_prob"] < 0.01),
                "third_action": sum(1 for x in items if x["third_action"]),
                "median_preferred_prob": median(x["preferred_prob"] for x in items),
                "mean_loss": mean(x["loss"] for x in items),
            }
    return summary


def summarize_eval_csv(csv_path: Path) -> dict:
    """读取 10 种子 600 秒闭环评估表，计算均值及 local_15 vs team_15 配对差。"""
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_method: dict[str, list[dict]] = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)

    # 校验所有种子到时与到达指纹一致、零非法动作
    seeds = sorted({int(r["seed"]) for r in rows})
    for s in seeds:
        grp = [r for r in rows if int(r["seed"]) == s]
        assert len({r["actual_arrivals_sha256"] for r in grp}) == 1
        assert all(int(r["invalid"]) == 0 and float(r["time_seconds"]) >= 599.999 for r in grp)

    out = {"seeds": seeds, "methods": {}, "paired_local_minus_team": {}}
    for m, grp in by_method.items():
        out["methods"][m] = {
            "n": len(grp),
            "cost_per_s": mean(float(r["cost_per_physical_second"]) for r in grp),
            "completion_rate": mean(float(r["completion_rate"]) for r in grp),
            "waiting_s": mean(float(r["waiting_flow_seconds"]) for r in grp),
            "interruption_s": mean(float(r["interruption_flow_seconds"]) for r in grp),
            "switches": mean(float(r["switches"]) for r in grp),
            "pat_starts": mean(float(r["pat_starts"]) for r in grp),
        }

    if "team_15" in by_method and "local_15" in by_method:
        t_map = {int(r["seed"]): float(r["cost_per_physical_second"]) for r in by_method["team_15"]}
        l_map = {int(r["seed"]): float(r["cost_per_physical_second"]) for r in by_method["local_15"]}
        diffs = {s: l_map[s] - t_map[s] for s in seeds}
        out["paired_local_minus_team"] = {
            "mean_diff": mean(diffs.values()),
            "wins": sum(1 for d in diffs.values() if d < 0),
            "by_seed": diffs,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--team", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cf._configure_worker_threads()
    cf._ensure_cpp_backend(True)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    raw["environment"]["weights"] = cf._eval_weights()

    models = {}
    for name, path in (("bc", args.bc), ("team_15", args.team), ("local_15", args.local)):
        pol = load_policy(path, device="cpu")
        pol.model.eval()
        models[name] = pol

    print("[1/3] 评分 learn-key-1213 (22 BC failed)...", flush=True)
    key_summary = score_learn_key(models, raw, Path("outputs/studio_jobs/learn-key-1213"))
    print("[2/3] 评分 p0c-main-1214 (34 blind)...", flush=True)
    blind_summary = score_p0c_blind(
        models,
        Path("outputs/studio_jobs/p0c-main-1214"),
        Path("outputs/studio_jobs/p0c-main-update-1214"),
    )
    print("[3/3] 汇总 local-s1-eval-1214 (10 seeds x 600s)...", flush=True)
    eval_summary = summarize_eval_csv(args.eval_csv)

    report = {
        "eval_600s": eval_summary,
        "learn_key_bc_failed_22": key_summary,
        "p0c_blind_34": blind_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
