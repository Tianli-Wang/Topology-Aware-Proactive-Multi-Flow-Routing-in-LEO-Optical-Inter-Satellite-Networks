"""纯 RL v3 双轨精炼统一验证与 20 种子双口径盲测评估脚本。

全部闭环评估严格使用纯净物理权重（pat_start = 0.0）：
- 表 A（统一低切换掩码口径，switch=0.0, pat_start=0.0, safe_keep=10.0）：
  同台比较 btrdr_rand、bc_masked、base_50_masked、t1_v2_s17_160、t1_v3_s7、t1_v3_s17；
- 表 B（统一温和切换代价口径，switch=0.5, exempt=10.0, pat_start=0.0，无强制掩码覆写）：
  同台比较 btrdr_rand、bc_raw、base_50_raw、t1_v3_s17、t2_v2_hier_80(启用两阶段分层解码)、t2_v3_hier；
- 同时在 learn-key-1213 22 个 BC 排错竞争态上评分。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle
from statistics import mean, median, stdev
import sys

import torch

import counterfactual_replay as cf
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.experiment.phase3 import evaluate_methods_parallel, write_eval_outputs
from leo_routing.learning.graph import build_hetero_graph, has_cpp_graph
from leo_routing.learning.hetero_model import has_cpp_r3_actor
from leo_routing.learning.peer_opp import PEER_OPP_DIM, compute_peer_opp_features
from leo_routing.learning.trainer import _select_action_index, load_policy


def _load_clean_eval_raw(
    config_path: Path,
    *,
    switch_weight: float = 0.0,
    exempt_proactive_s: float | None = None,
) -> dict:
    """加载配置文件并恢复纯净评估权重（pat_start 恒为 0.0）。"""
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    raw.pop("num_workers", None)
    weights = cf._eval_weights()
    weights["switch"] = float(switch_weight)
    env_cfg = raw.setdefault("environment", {})
    env_cfg["weights"] = weights
    if exempt_proactive_s is not None:
        env_cfg["switch_shaping_exempt_proactive_s"] = float(exempt_proactive_s)
    else:
        env_cfg.pop("switch_shaping_exempt_proactive_s", None)
    return raw


def _ckpt_path(run_dir: Path, step: int, final_step: int) -> Path:
    return run_dir / ("checkpoint.pt" if step == final_step else f"update-{step:04d}.pt")


def _summary_by_method(summary_rows) -> dict[str, dict]:
    if isinstance(summary_rows, dict):
        return dict(summary_rows)
    return {str(row["method"]): dict(row) for row in summary_rows}


def _verify_eval_integrity(rep: dict, until_s: float) -> None:
    """严校验并行闭环评估：到达指纹严格配对、0 非法动作、全部运行足时完成。"""
    if not rep.get("paired_arrivals_verified", False):
        raise RuntimeError("并行闭环评估配对到达指纹校验失败！")
    if int(rep.get("total_invalid", 0)) != 0:
        raise RuntimeError(f"评估存在非法物理动作：{rep.get('total_invalid')}")
    for r in rep.get("runs", ()):
        if float(r["time_seconds"]) + 1e-6 < until_s:
            raise RuntimeError(
                f"评估运行提前中断：method={r['method']} seed={r['seed']} t={r['time_seconds']}"
            )


def _select_arm_ckpts(
    arm_dir: Path | None,
    arm_prefix: str,
    steps: tuple[int, ...],
) -> tuple[dict[str, dict], dict[str, str], list[str], str] | None:
    if arm_dir is None:
        return None
    final_step = max(steps)
    final_p = _ckpt_path(arm_dir, final_step, final_step)
    if not final_p.exists():
        raise FileNotFoundError(f"缺少必选末轮检查点：{final_p}")
    methods: dict[str, dict] = {}
    paths: dict[str, str] = {}
    tags: list[str] = []
    for st in steps:
        p = _ckpt_path(arm_dir, st, final_step)
        if not p.exists():
            raise FileNotFoundError(f"缺少阶段检查点：{p}")
        tag = f"{arm_prefix}_{st}"
        methods[tag] = {"kind": "checkpoint", "path": str(p)}
        paths[tag] = str(p)
        tags.append(tag)
    return methods, paths, tags, str(final_p)


def run_val_stage(args) -> dict:
    """阶段一：在独立验证种子 301–305 上为轨道 1 v3 与轨道 2 v3 挑选最优检查点。"""
    t1_steps = tuple(args.t1_checkpoints)
    t2_steps = tuple(args.t2_checkpoints)

    raw_a = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_a: dict[str, dict] = {}
    paths_a: dict[str, str] = {}
    t1_arms: dict[str, tuple[list[str], str]] = {}

    for arm_prefix, arm_dir in (("t1_v3_s7", args.t1_s7_dir), ("t1_v3_s17", args.t1_s17_dir)):
        spec = _select_arm_ckpts(arm_dir, arm_prefix, t1_steps)
        if spec is None:
            continue
        m_dict, p_dict, tags, final_p = spec
        methods_a.update(m_dict)
        paths_a.update(p_dict)
        t1_arms[arm_prefix] = (tags, final_p)

    best_by_arm: dict[str, dict] = {}
    val_summary_a: list[dict] = []
    if methods_a:
        print(f"[1/2] 轨道 1 v3 验证集挑点 ({list(methods_a)})...", flush=True)
        rep_a = evaluate_methods_parallel(
            raw_a,
            methods_a,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_a, float(args.until))
        write_eval_outputs(rep_a, args.output_dir / "val_eval_track1")
        val_summary_a = rep_a["summary"]
        smap_a = _summary_by_method(val_summary_a)
        for arm_prefix, (tags, final_p) in t1_arms.items():
            best_tag = min(tags, key=lambda t: float(smap_a[t]["cost_per_physical_second_mean"]))
            best_by_arm[arm_prefix] = {
                "regime": "low_switch_masked",
                "best_tag": best_tag,
                "best_path": paths_a[best_tag],
                "best_val_cost": float(smap_a[best_tag]["cost_per_physical_second_mean"]),
                "final_path": final_p,
                "all_tags": tags,
            }

    val_summary_b: list[dict] = []
    t2_spec = _select_arm_ckpts(args.t2_hier_dir, "t2_v3_hier", t2_steps)
    if t2_spec is not None:
        methods_b, paths_b, tags_b, final_p_b = t2_spec
        raw_b = _load_clean_eval_raw(
            args.config, switch_weight=float(args.switch_weight), exempt_proactive_s=10.0
        )
        print(
            f"[2/2] 轨道 2 v3 验证集挑点 ({list(methods_b)}, sw={args.switch_weight}, 两阶段分层解码)...",
            flush=True,
        )
        rep_b = evaluate_methods_parallel(
            raw_b,
            methods_b,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_b, float(args.until))
        write_eval_outputs(rep_b, args.output_dir / "val_eval_track2")
        val_summary_b = rep_b["summary"]
        smap_b = _summary_by_method(val_summary_b)
        best_tag_b = min(tags_b, key=lambda t: float(smap_b[t]["cost_per_physical_second_mean"]))
        best_by_arm["t2_v3_hier"] = {
            "regime": f"gentle_switch_{args.switch_weight}_two_stage_decode",
            "best_tag": best_tag_b,
            "best_path": paths_b[best_tag_b],
            "best_val_cost": float(smap_b[best_tag_b]["cost_per_physical_second_mean"]),
            "final_path": final_p_b,
            "all_tags": tags_b,
        }

    sel = {
        "val_seeds": list(args.val_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "switch_weight_table_b": float(args.switch_weight),
        "bc_path": str(args.bc),
        "base_path": str(args.base_ckpt),
        "t1_v2_best_path": str(args.t1_v2_best) if args.t1_v2_best else None,
        "t2_v2_best_path": str(args.t2_v2_best) if args.t2_v2_best else None,
        "best_by_arm": best_by_arm,
        "val_summary_track1": val_summary_a,
        "val_summary_track2": val_summary_b,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "val_selection.json").write_text(
        json.dumps(sel, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(sel, ensure_ascii=False, indent=2), flush=True)
    return sel


def _paired_stats(runs: list[dict], method_a: str, method_b: str) -> dict:
    """计算 method_a - method_b 在相同 (seed, order_seed) 下的配对统计量。"""
    map_a = {(int(r["seed"]), int(r["order_seed"])): r for r in runs if r["method"] == method_a}
    map_b = {(int(r["seed"]), int(r["order_seed"])): r for r in runs if r["method"] == method_b}
    keys = sorted(set(map_a) & set(map_b))
    if not keys:
        return {}
    diffs = [
        float(map_a[k]["cost_per_physical_second"]) - float(map_b[k]["cost_per_physical_second"])
        for k in keys
    ]
    qos_diffs = [
        float(map_a[k].get("qos_cost_per_physical_second", map_a[k]["cost_per_physical_second"]))
        - float(map_b[k].get("qos_cost_per_physical_second", map_b[k]["cost_per_physical_second"]))
        for k in keys
    ]
    n = len(diffs)
    mu = mean(diffs)
    sd = stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_stat = (mu / se) if se > 1e-12 else 0.0
    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": mu,
        "median_diff": median(diffs),
        "std_diff": sd,
        "se_diff": se,
        "t_stat": t_stat,
        "mean_qos_diff": mean(qos_diffs),
        "wins_a": sum(1 for d in diffs if d < 0.0),
        "losses_a": sum(1 for d in diffs if d > 0.0),
        "ties": sum(1 for d in diffs if d == 0.0),
    }


def _pair_loss(gain: float, margin: float) -> float:
    return max(0.0, gain) - (gain if margin > 0.0 else 0.0)


@torch.no_grad()
def score_learn_key_v3(models: dict[str, object], raw: dict, key_dir: Path) -> dict:
    """在 learn-key-1213 22 个 BC 排错竞争态上评分，兼容两阶段分层贪心与全系列模型。"""
    result_file = key_dir / "result.json"
    if not result_file.exists():
        return {"skipped": True, "reason": f"missing {result_file}"}
    states = [x for t in json.loads(result_file.read_text(encoding="utf-8")) for x in t["rows"]]
    failed = [x for x in states if x["scores"]["bc"][0] * (1 if x["gain"] > 0 else -1) < 0]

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
                work = replace(env.observe(), candidates=dict(packet["round_start_candidates"]))
                for prev_fid in packet["order"][: packet["idx"]]:
                    act = packet["prefix_actions"][prev_fid]
                    nxt = env.preview_action(work, prev_fid, act)
                    assert nxt is not None
                    work = replace(
                        nxt, candidates={k: v for k, v in nxt.candidates.items() if k != prev_fid}
                    )
                fid = int(packet["fid"])
                graph = build_hetero_graph(work, allow_cancel=True, use_lookahead=True, compact_edges=True)
                idx = graph.flow_ids.index(fid)
                opts = graph.actions[idx]
                a, b = opts.index(pair[0]), opts.index(pair[1])
                valid_flags = env.can_preview_actions(work, fid, opts)
                mask = torch.tensor(valid_flags, dtype=torch.bool)
                assert mask[a] and mask[b]
                gain = float(item["gain"])

                for name, pol in models.items():
                    need_peer = (
                        getattr(pol.model, "enable_peer_opp_head", False)
                        or getattr(pol.model, "enable_hierarchical_head", False)
                    )
                    if need_peer:
                        in_dim = (
                            int(pol.model.actor_peer_head.in_dim)
                            if getattr(pol.model, "actor_peer_head", None) is not None
                            else PEER_OPP_DIM
                        )
                        peer_opp = compute_peer_opp_features(
                            env,
                            work,
                            fid,
                            opts,
                            valid_flags,
                            use_lookahead=True,
                            proactive_trigger_s=pol.btrdr_proactive_trigger_s,
                            expiring_trigger_s=getattr(pol, "peer_expiring_trigger_s", 10.0),
                            out_dim=in_dim,
                        )
                        dist = pol.model.masked_distribution(
                            graph, idx, mask, peer_opp_features=peer_opp
                        )
                    else:
                        dist = pol.model.masked_distribution(graph, idx, mask)
                    margin = float(dist.logits[b] - dist.logits[a])
                    if name == "bc":
                        ref_margin = float(item["scores"]["bc"][0])
                        diff = abs(margin - ref_margin)
                        if label.startswith("btrdr-"):
                            assert diff < 0.05 and (margin > 0.0) == (ref_margin > 0.0), (
                                label,
                                margin,
                                ref_margin,
                            )
                            bc_errs_btrdr.append(diff)
                        else:
                            assert diff < 1e-3, (label, margin, ref_margin)
                            bc_errs_policy.append(diff)
                    best = int(
                        _select_action_index(
                            dist,
                            deterministic=True,
                            enable_hierarchical_head=bool(
                                getattr(pol.model, "enable_hierarchical_head", False)
                            ),
                            has_cancel=bool(graph.has_cancel[idx]),
                        )
                    )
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

    summary: dict[str, object] = {
        "n_states": len(failed),
        "max_bc_err_policy": max(bc_errs_policy) if bc_errs_policy else None,
        "max_bc_err_btrdr": max(bc_errs_btrdr) if bc_errs_btrdr else None,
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


def run_test_stage(args) -> dict:
    """阶段二：在 20 盲测种子 (1101–1120) 上运行双口径主对照 + 22 竞争态评分。"""
    sel = json.loads(args.val_selection.read_text(encoding="utf-8"))
    best_by_arm = sel["best_by_arm"]
    bc_path = str(sel["bc_path"])
    base_path = str(sel["base_path"])
    t1_v2_best = sel.get("t1_v2_best_path")
    t2_v2_best = sel.get("t2_v2_best_path")
    switch_w = float(sel.get("switch_weight_table_b", args.switch_weight))

    probe_paths: dict[str, str] = {"bc": bc_path, "base_50": base_path}
    if t1_v2_best:
        probe_paths["t1_v2_s17_160"] = str(t1_v2_best)
    if t2_v2_best:
        probe_paths["t2_v2_hier_80"] = str(t2_v2_best)
    for arm_key, info in best_by_arm.items():
        probe_paths[f"{arm_key}_best"] = str(info["best_path"])
        if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
            probe_paths[f"{arm_key}_final"] = str(info["final_path"])

    # ==================== 表 A：统一低切换掩码口径 (safe_keep=10s, switch=0.0, pat_start=0.0) ====================
    raw_a = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_a: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": int(args.order_seeds[0])},
        "bc_masked": {"kind": "checkpoint", "path": bc_path, "safe_keep_min_life_s": 10.0},
        "base_50_masked": {"kind": "checkpoint", "path": base_path, "safe_keep_min_life_s": 10.0},
    }
    if t1_v2_best:
        methods_a["t1_v2_s17_160"] = {
            "kind": "checkpoint",
            "path": str(t1_v2_best),
            "safe_keep_min_life_s": 10.0,
        }
    for arm_key in ("t1_v3_s7", "t1_v3_s17"):
        if arm_key in best_by_arm:
            info = best_by_arm[arm_key]
            methods_a[f"{arm_key}_best"] = {
                "kind": "checkpoint",
                "path": str(info["best_path"]),
                "safe_keep_min_life_s": 10.0,
            }
            if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
                methods_a[f"{arm_key}_final"] = {
                    "kind": "checkpoint",
                    "path": str(info["final_path"]),
                    "safe_keep_min_life_s": 10.0,
                }

    print(f"[1/3] 表 A 统一低切换口径 20 种子盲测 ({list(methods_a)})...", flush=True)
    rep_a = evaluate_methods_parallel(
        raw_a,
        methods_a,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep_a, float(args.until))
    write_eval_outputs(rep_a, args.output_dir / "table_a_lowsw")

    paired_a: dict[str, dict] = {}
    for target in ("t1_v3_s7_best", "t1_v3_s17_best", "t1_v3_s17_final"):
        if target in methods_a:
            for ref in ("btrdr_rand", "bc_masked", "base_50_masked", "t1_v2_s17_160", "t1_v3_s7_best"):
                if ref in methods_a and ref != target:
                    paired_a[f"{target}_vs_{ref}"] = _paired_stats(rep_a["runs"], target, ref)

    # ==================== 表 B：统一温和切换代价口径 (switch=0.5, exempt=10s, pat_start=0.0) ====================
    raw_b = _load_clean_eval_raw(args.config, switch_weight=switch_w, exempt_proactive_s=10.0)
    methods_b: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": int(args.order_seeds[0])},
        "bc_raw": {"kind": "checkpoint", "path": bc_path},
        "base_50_raw": {"kind": "checkpoint", "path": base_path},
    }
    if "t1_v3_s17" in best_by_arm:
        methods_b["t1_v3_s17_best"] = {
            "kind": "checkpoint",
            "path": str(best_by_arm["t1_v3_s17"]["best_path"]),
        }
    if t2_v2_best:
        methods_b["t2_v2_hier_80"] = {"kind": "checkpoint", "path": str(t2_v2_best)}
    if "t2_v3_hier" in best_by_arm:
        info_b = best_by_arm["t2_v3_hier"]
        methods_b["t2_v3_hier_best"] = {"kind": "checkpoint", "path": str(info_b["best_path"])}
        if Path(str(info_b["final_path"])).resolve() != Path(str(info_b["best_path"])).resolve():
            methods_b["t2_v3_hier_final"] = {"kind": "checkpoint", "path": str(info_b["final_path"])}

    print(
        f"[2/3] 表 B 统一温和切换代价口径 (sw={switch_w}, 两阶段分层解码) 20 种子盲测 ({list(methods_b)})...",
        flush=True,
    )
    rep_b = evaluate_methods_parallel(
        raw_b,
        methods_b,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep_b, float(args.until))
    write_eval_outputs(rep_b, args.output_dir / "table_b_gentle_sw")

    paired_b: dict[str, dict] = {}
    for target in ("t2_v3_hier_best", "t2_v3_hier_final", "t2_v2_hier_80", "t1_v3_s17_best"):
        if target in methods_b:
            for ref in ("btrdr_rand", "bc_raw", "base_50_raw", "t1_v3_s17_best", "t2_v2_hier_80"):
                if ref in methods_b and ref != target:
                    paired_b[f"{target}_vs_{ref}"] = _paired_stats(rep_b["runs"], target, ref)

    # ==================== 22 个 BC 排错竞争态评分 ====================
    print("[3/3] 在 learn-key-1213 (22 个 BC 排错竞争态) 上评分各检查点...", flush=True)
    raw_probe = deepcopy(raw_a)
    probe_models = {name: load_policy(p, device="cpu") for name, p in probe_paths.items()}
    for pol in probe_models.values():
        pol.model.eval()
    learn_key_summary = score_learn_key_v3(
        probe_models, raw_probe, Path("outputs/studio_jobs/learn-key-1213")
    )

    report = {
        "val_selection": best_by_arm,
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "table_a_low_switch": {
            "paired_arrivals_verified": rep_a["paired_arrivals_verified"],
            "total_invalid": rep_a["total_invalid"],
            "summary": rep_a["summary"],
            "paired_comparisons": paired_a,
        },
        "table_b_gentle_switch": {
            "switch_weight": switch_w,
            "exempt_proactive_s": 10.0,
            "paired_arrivals_verified": rep_b["paired_arrivals_verified"],
            "total_invalid": rep_b["total_invalid"],
            "summary": rep_b["summary"],
            "paired_comparisons": paired_b,
        },
        "learn_key_bc_failed_22": learn_key_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "purerl_v3_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="纯 RL v3 双轨精炼统一验证与盲测评估")
    parser.add_argument("--stage", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--switch-weight", type=float, default=0.5)
    # val 参数
    parser.add_argument("--bc", type=Path, default=None)
    parser.add_argument("--base-ckpt", type=Path, default=None)
    parser.add_argument("--t1-v2-best", type=Path, default=None)
    parser.add_argument("--t2-v2-best", type=Path, default=None)
    parser.add_argument("--t1-s7-dir", type=Path, default=None)
    parser.add_argument("--t1-s17-dir", type=Path, default=None)
    parser.add_argument("--t2-hier-dir", type=Path, default=None)
    parser.add_argument("--t1-checkpoints", type=int, nargs="+", default=[120, 160, 200])
    parser.add_argument("--t2-checkpoints", type=int, nargs="+", default=[80, 120, 160])
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    # test 参数
    parser.add_argument("--val-selection", type=Path, default=None)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(1101, 1121)))
    args = parser.parse_args(argv)

    cf._configure_worker_threads()
    cf._ensure_cpp_backend(True)
    cpp_flags = {
        "btrdr": has_cpp_btrdr(),
        "pat": has_cpp_pat(),
        "graph": has_cpp_graph(),
        "r3_actor": has_cpp_r3_actor(),
    }
    print(f"[cpp_backends] {json.dumps(cpp_flags)}", flush=True)
    if not all(cpp_flags.values()):
        raise RuntimeError(f"C++17 扩展未完全加载：{cpp_flags}")

    if args.stage == "val":
        if not (args.bc and args.base_ckpt):
            parser.error("--stage val 需要 --bc 和 --base-ckpt")
        run_val_stage(args)
    else:
        if args.val_selection is None:
            args.val_selection = args.output_dir / "val_selection.json"
        run_test_stage(args)


if __name__ == "__main__":
    main(sys.argv[1:])
