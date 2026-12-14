"""Track A 验证集挑点与盲测 600 秒闭环 + 22 竞争态翻转联合评估脚本。

支持两个严谨解耦阶段：
1. `--stage val`：在独立验证种子（默认 301–305）600 秒闭环上对比两臂多个阶段检查点，
   按验证集平均团队成本选出 `base_best` 与 `tracka_best` 并持久化至 `val_selection.json`；
2. `--stage test`：读取 `val_selection.json`，在盲测种子（默认 1101–1120，20 种子）上
   运行 `btrdr_rand / bc / base_best / base_50 / tracka_best / tracka_50` 600 秒闭环对照，
   统计配对均值/中位数/标准差/胜率与 t 检验，同时在 `learn-key-1213` 22 个 BC 排错态上
   计算竞争决策翻转率与偏好概率分布。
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
    """加载配置文件并恢复纯净评估成本权重（关闭训练期 shaping），同时剥离多余顶层键。"""
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    raw.pop("num_workers", None)
    raw.setdefault("environment", {})["weights"] = cf._eval_weights()
    return raw


def _ckpt_path(run_dir: Path, step: int, final_step: int = 50) -> Path:
    return run_dir / ("checkpoint.pt" if step == final_step else f"update-{step:04d}.pt")


def _summary_by_method(summary_rows) -> dict[str, dict]:
    """将 evaluate_methods_parallel 返回的 summary 列表转为按方法名索引的字典。"""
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


def run_val_stage(args) -> dict:
    """阶段一：独立验证集 600 秒闭环挑选两臂最优检查点。"""
    raw = _load_clean_eval_raw(args.config)
    ckpts = tuple(args.checkpoints)
    final_step = max(ckpts)

    print("[1/2] 组织验证集检查点并运行 600 秒闭环评估...", flush=True)
    methods: dict[str, dict] = {"bc": {"kind": "checkpoint", "path": str(args.bc)}}
    path_lookup: dict[str, str] = {"bc": str(args.bc)}
    for arm_name, arm_dir in (("base", args.base_dir), ("tracka", args.tracka_dir)):
        for st in ckpts:
            p = _ckpt_path(arm_dir, st, final_step=final_step)
            if not p.exists():
                raise FileNotFoundError(f"缺少阶段检查点：{p}")
            tag = f"{arm_name}_{st}"
            methods[tag] = {"kind": "checkpoint", "path": str(p)}
            path_lookup[tag] = str(p)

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
    base_best = min(
        (f"base_{st}" for st in ckpts),
        key=lambda tag: float(summary_map[tag]["cost_per_physical_second_mean"]),
    )
    tracka_best = min(
        (f"tracka_{st}" for st in ckpts),
        key=lambda tag: float(summary_map[tag]["cost_per_physical_second_mean"]),
    )
    sel = {
        "val_seeds": list(args.val_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "bc_path": str(args.bc),
        "base_dir": str(args.base_dir),
        "tracka_dir": str(args.tracka_dir),
        "checkpoints": list(ckpts),
        "base_best_tag": base_best,
        "base_best_path": path_lookup[base_best],
        "base_best_val_cost": float(summary_map[base_best]["cost_per_physical_second_mean"]),
        "tracka_best_tag": tracka_best,
        "tracka_best_path": path_lookup[tracka_best],
        "tracka_best_val_cost": float(summary_map[tracka_best]["cost_per_physical_second_mean"]),
        "val_summary": rep["summary"],
    }
    print("[2/2] 写入验证集挑点结果 val_selection.json...", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sel_path = args.output_dir / "val_selection.json"
    sel_path.write_text(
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
    wins_a = sum(1 for d in diffs if d < 0.0)
    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": mu,
        "median_diff": median(diffs),
        "std_diff": sd,
        "se_diff": se,
        "t_stat": t_stat,
        "wins_a": wins_a,
        "losses_a": sum(1 for d in diffs if d > 0.0),
        "ties": sum(1 for d in diffs if d == 0.0),
        "by_pair": {
            f"{k[0]}_{k[1]}": {
                "a": float(map_a[k]["cost_per_physical_second"]),
                "b": float(map_b[k]["cost_per_physical_second"]),
                "diff": float(map_a[k]["cost_per_physical_second"])
                - float(map_b[k]["cost_per_physical_second"]),
            }
            for k in keys
        },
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
                # 严格按顺序撤去前序已决流候选，还原 sample_round 决策快照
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

                # 按不同模型开关分别准备特征；BC 组额外做严格数值对齐检查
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
    """阶段二：盲测 20 种子 600 秒闭环评估与 22 态竞争翻转评分。"""
    sel = json.loads(args.val_selection.read_text(encoding="utf-8-sig"))
    raw = _load_clean_eval_raw(args.config)
    ckpts = tuple(sel["checkpoints"])
    final_step = max(ckpts)
    base_dir = Path(sel["base_dir"])
    tracka_dir = Path(sel["tracka_dir"])

    print("[1/3] 运行盲测集 600 秒闭环主对照...", flush=True)
    methods: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True},
        "bc": {"kind": "checkpoint", "path": str(sel["bc_path"])},
        "base_best": {"kind": "checkpoint", "path": str(sel["base_best_path"])},
        "tracka_best": {"kind": "checkpoint", "path": str(sel["tracka_best_path"])},
    }
    base_50_path = str(_ckpt_path(base_dir, final_step, final_step=final_step))
    tracka_50_path = str(_ckpt_path(tracka_dir, final_step, final_step=final_step))
    if Path(base_50_path).resolve() != Path(sel["base_best_path"]).resolve():
        methods["base_50"] = {"kind": "checkpoint", "path": base_50_path}
    if Path(tracka_50_path).resolve() != Path(sel["tracka_best_path"]).resolve():
        methods["tracka_50"] = {"kind": "checkpoint", "path": tracka_50_path}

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
    paired = {
        "tracka_best_vs_base_best": _paired_stats(runs, "tracka_best", "base_best"),
        "tracka_best_vs_bc": _paired_stats(runs, "tracka_best", "bc"),
        "tracka_best_vs_btrdr_rand": _paired_stats(runs, "tracka_best", "btrdr_rand"),
        "base_best_vs_bc": _paired_stats(runs, "base_best", "bc"),
    }
    if "tracka_50" in methods and "base_50" in methods:
        paired["tracka_50_vs_base_50"] = _paired_stats(runs, "tracka_50", "base_50")

    print("[2/3] 在 learn-key-1213 (22 个 BC 排错竞争态) 上评分全阶段检查点...", flush=True)
    probe_models = {"bc": load_policy(sel["bc_path"], device="cpu")}
    for arm_name, arm_dir in (("base", base_dir), ("tracka", tracka_dir)):
        for st in ckpts:
            probe_models[f"{arm_name}_{st}"] = load_policy(
                _ckpt_path(arm_dir, st, final_step=final_step), device="cpu"
            )
    for pol in probe_models.values():
        pol.model.eval()
    learn_key_summary = score_learn_key_with_peer(
        probe_models, raw, Path("outputs/studio_jobs/learn-key-1213")
    )

    print("[3/3] 汇总写入最终 A/B 评测报告 test_ab_report.json...", flush=True)
    report = {
        "val_selection": {
            "base_best_tag": sel["base_best_tag"],
            "base_best_val_cost": sel["base_best_val_cost"],
            "tracka_best_tag": sel["tracka_best_tag"],
            "tracka_best_val_cost": sel["tracka_best_val_cost"],
        },
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "paired_arrivals_verified": rep["paired_arrivals_verified"],
        "total_invalid": rep["total_invalid"],
        "test_summary": rep["summary"],
        "paired_comparisons": paired,
        "learn_key_bc_failed_22": learn_key_summary,
        "p0c_blind_34_note": "p0c-main-1214 仅保存脱离完整快照的 FlowSample，未对其做全零伪特征推理",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "test_ab_report.json"
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Track A 验证集挑点与盲测 A/B 评估")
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
    parser.add_argument("--tracka-dir", type=Path, default=None)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[10, 20, 30, 40, 50])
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
        if not (args.bc and args.base_dir and args.tracka_dir):
            parser.error("--stage val 需要 --bc, --base-dir, --tracka-dir")
        run_val_stage(args)
    else:
        if args.val_selection is None:
            args.val_selection = args.output_dir / "val_selection.json"
        run_test_stage(args)


if __name__ == "__main__":
    main(sys.argv[1:])
