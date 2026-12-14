"""纯 RL 验证集挑点与盲测 600 秒闭环 + 22 竞争态翻转联合评估脚本。

1. `--stage val`：在独立验证种子（301–305）600 秒闭环上对 BC、base_50 以及全部已完成阶段检查点
   的纯 RL 实验臂（b1_gnn / b2_peer / b0_bias / b2_s17）挑出各自最优检查点，保存 val_selection.json；
2. `--stage test`：在盲测种子（1101–1120，20 种子）上对各臂最优与末轮检查点运行配对 600 秒闭环对照，
   并在 learn-key-1213 22 个 BC 排错竞争态上评估竞争决策翻转率与偏好概率。
"""

from __future__ import annotations

import argparse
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
from leo_routing.learning.peer_opp import compute_peer_opp_features
from leo_routing.learning.trainer import load_policy


def _load_clean_eval_raw(config_path: Path) -> dict:
    """加载配置文件并恢复纯净评估成本权重，同时剥离非标准顶层键。"""
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    raw.pop("num_workers", None)
    raw.setdefault("environment", {})["weights"] = cf._eval_weights()
    return raw


def _ckpt_path(run_dir: Path, step: int, final_step: int) -> Path:
    return run_dir / ("checkpoint.pt" if step == final_step else f"update-{step:04d}.pt")


def _summary_by_method(summary_rows) -> dict[str, dict]:
    """将 evaluate_methods_parallel 返回的 summary 列表转为按方法名索引的字典。"""
    if isinstance(summary_rows, dict):
        return dict(summary_rows)
    return {str(row["method"]): dict(row) for row in summary_rows}


def _merge_eval_reports(base_rep: dict, new_rep: dict, method_order: list[str]) -> dict:
    """合并复用报告与增量验证结果，并严格校验所有方法在每个种子上的到达指纹完全一致。"""
    new_methods = {str(r["method"]) for r in new_rep.get("summary", ())}
    merged_runs = [r for r in base_rep.get("runs", ()) if str(r["method"]) not in new_methods]
    merged_runs.extend(new_rep.get("runs", ()))

    merged_traj = [
        r for r in base_rep.get("trajectory_means", ()) if str(r["method"]) not in new_methods
    ]
    merged_traj.extend(new_rep.get("trajectory_means", ()))

    summary_map = _summary_by_method(base_rep.get("summary", ()))
    summary_map.update(_summary_by_method(new_rep.get("summary", ())))
    merged_summary = [summary_map[m] for m in method_order if m in summary_map]

    # 按 (seed, order_seed) 校验所有方法的到达流 SHA256 与方法完整度，防止混用不同配置的旧报告
    shas_by_key: dict[tuple[int, int], set[str]] = {}
    methods_by_key: dict[tuple[int, int], set[str]] = {}
    for r in merged_runs:
        key = (int(r["seed"]), int(r["order_seed"]))
        shas_by_key.setdefault(key, set()).add(str(r.get("actual_arrivals_sha256", "")))
        methods_by_key.setdefault(key, set()).add(str(r["method"]))

    paired_ok = (
        bool(shas_by_key)
        and all(len(v) == 1 and "" not in v for v in shas_by_key.values())
        and all(len(mset) == len(method_order) for mset in methods_by_key.values())
    )
    total_invalid = sum(int(r.get("invalid", 0)) for r in merged_runs)
    return {
        "paired_arrivals_verified": paired_ok,
        "strict_until_sha_match": bool(
            base_rep.get("strict_until_sha_match", False)
            and new_rep.get("strict_until_sha_match", False)
        ),
        "complete_paired_verified": paired_ok,
        "complete_seeds": list(new_rep.get("complete_seeds") or base_rep.get("complete_seeds", ())),
        "truncated_seeds": list(
            new_rep.get("truncated_seeds") or base_rep.get("truncated_seeds", ())
        ),
        "needs_rerun_seeds": list(
            new_rep.get("needs_rerun_seeds") or base_rep.get("needs_rerun_seeds", ())
        ),
        "total_invalid": total_invalid,
        "runs": merged_runs,
        "trajectory_means": merged_traj,
        "summary": merged_summary,
    }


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


def run_val_stage(args) -> dict:
    """阶段一：独立验证集 600 秒闭环挑选各实验臂最优检查点。"""
    raw = _load_clean_eval_raw(args.config)
    base_ckpts = tuple(args.base_checkpoints)
    purerl_ckpts = tuple(args.purerl_checkpoints)

    arm_specs: list[tuple[str, Path, tuple[int, ...], int, bool]] = [
        ("base", args.base_dir, base_ckpts, max(base_ckpts), True),
        ("b1_gnn", args.b1_dir, purerl_ckpts, max(purerl_ckpts), True),
        ("b2_peer", args.b2_dir, purerl_ckpts, max(purerl_ckpts), True),
    ]
    if args.b0_dir is not None:
        arm_specs.append(("b0_bias", args.b0_dir, purerl_ckpts, max(purerl_ckpts), False))
    if args.b2_s17_dir is not None:
        arm_specs.append(("b2_s17", args.b2_s17_dir, purerl_ckpts, max(purerl_ckpts), False))

    print("[1/2] 汇总检查点并在验证集 (301-305) 上运行 600 秒闭环评估...", flush=True)
    methods: dict[str, dict] = {"bc": {"kind": "checkpoint", "path": str(args.bc)}}
    path_lookup: dict[str, str] = {"bc": str(args.bc)}
    arm_tags: dict[str, list[str]] = {}
    arm_final_paths: dict[str, str] = {}

    for arm_name, arm_dir, ckpts, final_st, required in arm_specs:
        final_p = _ckpt_path(arm_dir, final_st, final_st)
        if not final_p.exists():
            if required:
                raise FileNotFoundError(f"缺少必选实验臂末轮检查点：{final_p}")
            print(f"[val_skip] 可选实验臂 {arm_name} 尚未完成，暂跳过：{final_p}", flush=True)
            continue
        tags: list[str] = []
        for st in ckpts:
            p = _ckpt_path(arm_dir, st, final_st)
            if not p.exists():
                if required:
                    raise FileNotFoundError(f"缺少阶段检查点：{p}")
                continue
            tag = f"{arm_name}_{st}"
            methods[tag] = {"kind": "checkpoint", "path": str(p)}
            path_lookup[tag] = str(p)
            tags.append(tag)
        if tags:
            arm_tags[arm_name] = tags
            arm_final_paths[arm_name] = str(final_p)

    if args.reuse_val_report is not None:
        reused = json.loads(args.reuse_val_report.read_text(encoding="utf-8"))
        _verify_eval_integrity(reused, float(args.until))
        reused_summary = _summary_by_method(reused.get("summary", ()))
        missing_methods = {k: v for k, v in methods.items() if k not in reused_summary}
        if missing_methods:
            print(
                f"[reuse_val] 复用已有 {len(reused_summary)} 个方法报告，仅补跑缺失方法 {list(missing_methods)}...",
                flush=True,
            )
            new_rep = evaluate_methods_parallel(
                raw,
                missing_methods,
                args.val_seeds,
                until_s=float(args.until),
                max_steps=int(args.max_steps),
                order_seeds=list(args.order_seeds),
                num_workers=int(args.workers),
                compute_delay_mode="none",
                show_progress=True,
            )
            _verify_eval_integrity(new_rep, float(args.until))
            rep = _merge_eval_reports(reused, new_rep, list(methods.keys()))
        else:
            print(f"[reuse_val] 全部 {len(methods)} 个方法均已在复用报告中完成。", flush=True)
            rep = reused
    else:
        rep = evaluate_methods_parallel(
            raw,
            methods,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
    _verify_eval_integrity(rep, float(args.until))
    write_eval_outputs(rep, args.output_dir / "val_eval")

    summary_map = _summary_by_method(rep["summary"])
    best_by_arm: dict[str, dict] = {}
    for arm_name, tags in arm_tags.items():
        best_tag = min(tags, key=lambda t: float(summary_map[t]["cost_per_physical_second_mean"]))
        best_by_arm[arm_name] = {
            "best_tag": best_tag,
            "best_path": path_lookup[best_tag],
            "best_val_cost": float(summary_map[best_tag]["cost_per_physical_second_mean"]),
            "final_path": arm_final_paths[arm_name],
            "all_tags": tags,
        }

    sel = {
        "val_seeds": list(args.val_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "bc_path": str(args.bc),
        "best_by_arm": best_by_arm,
        "val_summary": rep["summary"],
    }
    print("[2/2] 写入验证集挑点结果 val_selection.json...", flush=True)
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
        "wins_a": sum(1 for d in diffs if d < 0.0),
        "losses_a": sum(1 for d in diffs if d > 0.0),
        "ties": sum(1 for d in diffs if d == 0.0),
    }


def _pair_loss(gain: float, margin: float) -> float:
    return max(0.0, gain) - (gain if margin > 0.0 else 0.0)


@torch.no_grad()
def score_learn_key_with_peer(models: dict[str, object], raw: dict, key_dir: Path) -> dict:
    """在 learn-key-1213 22 个 BC 排错竞争态上评分，为启用同伴头的模型实时注入完整特征。"""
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
                    if getattr(pol.model, "enable_peer_opp_head", False):
                        peer_opp = compute_peer_opp_features(
                            env,
                            work,
                            fid,
                            opts,
                            valid_flags,
                            use_lookahead=True,
                            proactive_trigger_s=pol.btrdr_proactive_trigger_s,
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

    summary: dict[str, object] = {
        "n_states": len(failed),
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


def run_test_stage(args) -> dict:
    """阶段二：盲测 20 种子 600 秒闭环对照与 22 竞争态翻转评分。"""
    sel = json.loads(args.val_selection.read_text(encoding="utf-8-sig"))
    raw = _load_clean_eval_raw(args.config)
    best_by_arm = sel["best_by_arm"]

    print("[1/3] 运行盲测集 (1101-1120) 600 秒闭环主对照...", flush=True)
    methods: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True},
        "bc": {"kind": "checkpoint", "path": str(sel["bc_path"])},
    }
    probe_paths: dict[str, str] = {"bc": str(sel["bc_path"])}

    for arm_name, info in best_by_arm.items():
        best_p = str(info["best_path"])
        final_p = str(info["final_path"])
        methods[f"{arm_name}_best"] = {"kind": "checkpoint", "path": best_p}
        probe_paths[f"{arm_name}_best"] = best_p
        if Path(final_p).resolve() != Path(best_p).resolve():
            methods[f"{arm_name}_final"] = {"kind": "checkpoint", "path": final_p}
            probe_paths[f"{arm_name}_final"] = final_p

    rep = evaluate_methods_parallel(
        raw,
        methods,
        args.test_seeds,
        until_s=float(args.until),
        max_steps=int(args.max_steps),
        order_seeds=list(args.order_seeds),
        num_workers=int(args.workers),
        compute_delay_mode="none",
        show_progress=True,
    )
    _verify_eval_integrity(rep, float(args.until))
    write_eval_outputs(rep, args.output_dir / "test_eval")

    runs = rep["runs"]
    paired: dict[str, dict] = {}
    for target in ("b1_gnn_best", "b2_peer_best", "b0_bias_best", "b2_s17_best"):
        if target in methods:
            for ref in ("btrdr_rand", "bc", "base_best"):
                if ref in methods:
                    paired[f"{target}_vs_{ref}"] = _paired_stats(runs, target, ref)
    if "b2_peer_best" in methods and "b1_gnn_best" in methods:
        paired["b2_peer_best_vs_b1_gnn_best"] = _paired_stats(runs, "b2_peer_best", "b1_gnn_best")

    print("[2/3] 在 learn-key-1213 (22 个 BC 排错竞争态) 上评分各检查点...", flush=True)
    probe_models = {name: load_policy(p, device="cpu") for name, p in probe_paths.items()}
    for pol in probe_models.values():
        pol.model.eval()
    learn_key_summary = score_learn_key_with_peer(
        probe_models, raw, Path("outputs/studio_jobs/learn-key-1213")
    )

    print("[3/3] 汇总写入最终评测报告 purerl_ab_report.json...", flush=True)
    report = {
        "val_selection": best_by_arm,
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "paired_arrivals_verified": rep["paired_arrivals_verified"],
        "total_invalid": rep["total_invalid"],
        "test_summary": rep["summary"],
        "paired_comparisons": paired,
        "learn_key_bc_failed_22": learn_key_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "purerl_ab_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="纯 RL 验证集挑点与盲测联合评估")
    parser.add_argument("--stage", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    # val 参数
    parser.add_argument("--bc", type=Path, default=None)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--b1-dir", type=Path, default=None)
    parser.add_argument("--b2-dir", type=Path, default=None)
    parser.add_argument("--b0-dir", type=Path, default=None)
    parser.add_argument("--b2-s17-dir", type=Path, default=None)
    parser.add_argument("--base-checkpoints", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    parser.add_argument(
        "--purerl-checkpoints", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60, 70, 80]
    )
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    parser.add_argument(
        "--reuse-val-report",
        type=Path,
        default=None,
        help="复用已有 main_perf_report.json，仅补跑缺失方法后合并（节省重复慢仿真耗时）",
    )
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
        if not (args.bc and args.base_dir and args.b1_dir and args.b2_dir):
            parser.error("--stage val 需要 --bc, --base-dir, --b1-dir, --b2-dir")
        run_val_stage(args)
    else:
        if args.val_selection is None:
            args.val_selection = args.output_dir / "val_selection.json"
        run_test_stage(args)


if __name__ == "__main__":
    main(sys.argv[1:])
