"""纯 RL v4 同伴信息消融统一验证挑点与 20 种子双表盲测脚本。

在完全同构的配置与纯净物理权重（pat_start=0.0）下，对比三档同伴感知能力：
- 轨道 1（表 A 低切换掩码口径，safe_keep=10s, switch=0.0）：
  btrdr_rand vs t1_v3_full_s7 / t1_v4_full_s7 / t1_v4_full_s17（完整多流协同）
  vs abl_t1_noph_best（仅关闭顶层 8 维同伴头） vs abl_t1_nopeer_best（彻底屏蔽全部同伴信息）；
- 轨道 2（表 B 温和切换代价口径，switch=0.5, exempt=10s，无强制掩码覆写）：
  btrdr_rand vs t2_v3_full_s7 / t2_v4_full_s7 / t2_v4_full_s17（完整多流协同）
  vs abl_t2_noph_best（仅关闭顶层 8 维同伴头） vs abl_t2_nopeer_best（彻底屏蔽全部同伴信息）；
- 同时在 learn-key-1213 22 个 BC 排错竞争态上评分全部消融模型与完整模型。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from eval_purerl_v3 import (
    _load_clean_eval_raw,
    _paired_stats,
    _select_arm_ckpts,
    _summary_by_method,
    _verify_eval_integrity,
    score_learn_key_v3,
)
from eval_purerl_v4 import _decomposed_list, _print_decomposed_table
import counterfactual_replay as cf
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.experiment.phase3 import evaluate_methods_parallel, write_eval_outputs
from leo_routing.learning.graph import has_cpp_graph
from leo_routing.learning.hetero_model import has_cpp_r3_actor
from leo_routing.learning.trainer import load_policy


def run_ablation_eval(args) -> dict:
    """执行消融检查点 5 种子挑点 + 双轨 20 种子盲测 + 22 竞争态评分。"""
    t1_steps = tuple(args.t1_checkpoints)
    t2_steps = tuple(args.t2_checkpoints)

    # ==================== 1. 验证集挑点 (种子 301-305) ====================
    raw_a = _load_clean_eval_raw(args.config, switch_weight=0.0, exempt_proactive_s=None)
    methods_val_a: dict[str, dict] = {}
    paths_val_a: dict[str, str] = {}
    t1_arms: dict[str, tuple[list[str], str]] = {}
    for arm_prefix, arm_dir in (
        ("abl_t1_noph", args.abl_t1_noph_dir),
        ("abl_t1_nopeer", args.abl_t1_nopeer_dir),
    ):
        spec = _select_arm_ckpts(arm_dir, arm_prefix, t1_steps)
        if spec is None:
            continue
        m_dict, p_dict, tags, final_p = spec
        methods_val_a.update(m_dict)
        paths_val_a.update(p_dict)
        t1_arms[arm_prefix] = (tags, final_p)

    best_by_arm: dict[str, dict] = {}
    val_sum_a: list[dict] = []
    if methods_val_a:
        print(f"[1/4] 轨道 1 消融验证集挑点 ({list(methods_val_a)})...", flush=True)
        rep_va = evaluate_methods_parallel(
            raw_a,
            methods_val_a,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_va, float(args.until))
        write_eval_outputs(rep_va, args.output_dir / "val_abl_track1")
        val_sum_a = rep_va["summary"]
        smap_va = _summary_by_method(val_sum_a)
        for arm_prefix, (tags, final_p) in t1_arms.items():
            best_tag = min(tags, key=lambda t: float(smap_va[t]["cost_per_physical_second_mean"]))
            best_by_arm[arm_prefix] = {
                "regime": "low_switch_masked",
                "best_tag": best_tag,
                "best_path": paths_val_a[best_tag],
                "best_val_cost": float(smap_va[best_tag]["cost_per_physical_second_mean"]),
                "final_path": final_p,
                "all_tags": tags,
            }

    raw_b = _load_clean_eval_raw(
        args.config, switch_weight=float(args.switch_weight), exempt_proactive_s=10.0
    )
    methods_val_b: dict[str, dict] = {}
    paths_val_b: dict[str, str] = {}
    t2_arms: dict[str, tuple[list[str], str]] = {}
    for arm_prefix, arm_dir in (
        ("abl_t2_noph", args.abl_t2_noph_dir),
        ("abl_t2_nopeer", args.abl_t2_nopeer_dir),
    ):
        spec = _select_arm_ckpts(arm_dir, arm_prefix, t2_steps)
        if spec is None:
            continue
        m_dict, p_dict, tags, final_p = spec
        methods_val_b.update(m_dict)
        paths_val_b.update(p_dict)
        t2_arms[arm_prefix] = (tags, final_p)

    val_sum_b: list[dict] = []
    if methods_val_b:
        print(f"[2/4] 轨道 2 消融验证集挑点 ({list(methods_val_b)})...", flush=True)
        rep_vb = evaluate_methods_parallel(
            raw_b,
            methods_val_b,
            args.val_seeds,
            until_s=float(args.until),
            max_steps=int(args.max_steps),
            order_seeds=list(args.order_seeds),
            num_workers=int(args.workers),
            compute_delay_mode="none",
            show_progress=True,
        )
        _verify_eval_integrity(rep_vb, float(args.until))
        write_eval_outputs(rep_vb, args.output_dir / "val_abl_track2")
        val_sum_b = rep_vb["summary"]
        smap_vb = _summary_by_method(val_sum_b)
        for arm_prefix, (tags, final_p) in t2_arms.items():
            best_tag = min(tags, key=lambda t: float(smap_vb[t]["cost_per_physical_second_mean"]))
            best_by_arm[arm_prefix] = {
                "regime": f"gentle_switch_{args.switch_weight}_two_stage_decode",
                "best_tag": best_tag,
                "best_path": paths_val_b[best_tag],
                "best_val_cost": float(smap_vb[best_tag]["cost_per_physical_second_mean"]),
                "final_path": final_p,
                "all_tags": tags,
            }

    # 从已有 v4 验证挑点中读取完整对照模型路径（如未传参则回退默认路径）
    v4_best: dict[str, dict] = {}
    if args.v4_val_selection is not None and args.v4_val_selection.exists():
        v4_best = json.loads(args.v4_val_selection.read_text(encoding="utf-8")).get("best_by_arm", {})

    order_seed = int(args.order_seeds[0])
    probe_paths: dict[str, str] = {}

    # ==================== 2. 轨道 1 三档消融 20 种子盲测 ====================
    methods_a: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": order_seed},
    }
    if args.t1_v3_full_s7 is not None and args.t1_v3_full_s7.exists():
        methods_a["t1_v3_full_s7"] = {
            "kind": "checkpoint",
            "path": str(args.t1_v3_full_s7),
            "safe_keep_min_life_s": 10.0,
        }
        probe_paths["t1_v3_full_s7"] = str(args.t1_v3_full_s7)
    for k in ("t1_v4_s7", "t1_v4_s17"):
        if k in v4_best:
            p_full = str(v4_best[k]["best_path"])
            methods_a[f"{k}_full"] = {
                "kind": "checkpoint",
                "path": p_full,
                "safe_keep_min_life_s": 10.0,
            }
            probe_paths[f"{k}_full"] = p_full
    for abl_k in ("abl_t1_noph", "abl_t1_nopeer"):
        if abl_k in best_by_arm:
            info = best_by_arm[abl_k]
            methods_a[f"{abl_k}_best"] = {
                "kind": "checkpoint",
                "path": str(info["best_path"]),
                "safe_keep_min_life_s": 10.0,
            }
            probe_paths[f"{abl_k}_best"] = str(info["best_path"])
            if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
                methods_a[f"{abl_k}_final"] = {
                    "kind": "checkpoint",
                    "path": str(info["final_path"]),
                    "safe_keep_min_life_s": 10.0,
                }
                probe_paths[f"{abl_k}_final"] = str(info["final_path"])

    print(f"[3/4] 轨道 1 同伴消融 20 种子盲测 ({list(methods_a)})...", flush=True)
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
    write_eval_outputs(rep_a, args.output_dir / "test_abl_track1")

    paired_a: dict[str, dict] = {}
    for target in ("t1_v4_s7_full", "t1_v4_s17_full", "t1_v3_full_s7", "abl_t1_noph_best"):
        if target in methods_a:
            for ref in ("abl_t1_noph_best", "abl_t1_nopeer_best", "btrdr_rand"):
                if ref in methods_a and ref != target:
                    paired_a[f"{target}_vs_{ref}"] = _paired_stats(rep_a["runs"], target, ref)

    dec_a = _decomposed_list(rep_a["summary"], until_s=float(args.until))
    _print_decomposed_table("轨道 1 同伴感知三档消融 20 种子盲测 (sw=0.0, 10s掩码)", dec_a)

    # ==================== 3. 轨道 2 三档消融 20 种子盲测 ====================
    methods_b: dict[str, dict] = {
        "btrdr_rand": {"kind": "btrdr_rand", "order_seed": order_seed},
    }
    if args.t2_v3_full_s7 is not None and args.t2_v3_full_s7.exists():
        methods_b["t2_v3_full_s7"] = {"kind": "checkpoint", "path": str(args.t2_v3_full_s7)}
        probe_paths["t2_v3_full_s7"] = str(args.t2_v3_full_s7)
    for k in ("t2_v4_hier_s7", "t2_v4_hier_s17"):
        if k in v4_best:
            p_full = str(v4_best[k]["best_path"])
            methods_b[f"{k}_full"] = {"kind": "checkpoint", "path": p_full}
            probe_paths[f"{k}_full"] = p_full
    for abl_k in ("abl_t2_noph", "abl_t2_nopeer"):
        if abl_k in best_by_arm:
            info = best_by_arm[abl_k]
            methods_b[f"{abl_k}_best"] = {"kind": "checkpoint", "path": str(info["best_path"])}
            probe_paths[f"{abl_k}_best"] = str(info["best_path"])
            if Path(str(info["final_path"])).resolve() != Path(str(info["best_path"])).resolve():
                methods_b[f"{abl_k}_final"] = {"kind": "checkpoint", "path": str(info["final_path"])}
                probe_paths[f"{abl_k}_final"] = str(info["final_path"])

    print(f"[4/4] 轨道 2 同伴消融 20 种子盲测 (sw={args.switch_weight}, {list(methods_b)})...", flush=True)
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
    write_eval_outputs(rep_b, args.output_dir / "test_abl_track2")

    paired_b: dict[str, dict] = {}
    for target in ("t2_v4_hier_s7_full", "t2_v4_hier_s17_full", "t2_v3_full_s7", "abl_t2_noph_best"):
        if target in methods_b:
            for ref in ("abl_t2_noph_best", "abl_t2_nopeer_best", "btrdr_rand"):
                if ref in methods_b and ref != target:
                    paired_b[f"{target}_vs_{ref}"] = _paired_stats(rep_b["runs"], target, ref)

    dec_b = _decomposed_list(rep_b["summary"], until_s=float(args.until))
    _print_decomposed_table("轨道 2 无硬掩码同伴感知三档消融 20 种子盲测 (sw=0.5, 10s豁免)", dec_b)

    # ==================== 4. 22 个竞争态评分 ====================
    raw_probe = deepcopy(raw_a)
    if args.bc is not None and args.bc.exists():
        probe_paths["bc"] = str(args.bc)
    probe_models = {name: load_policy(p, device="cpu") for name, p in probe_paths.items()}
    for pol in probe_models.values():
        pol.model.eval()
    learn_key_summary = score_learn_key_v3(
        probe_models, raw_probe, Path("outputs/studio_jobs/learn-key-1213")
    )

    report = {
        "val_selection": best_by_arm,
        "val_summary_track1": val_sum_a,
        "val_summary_track2": val_sum_b,
        "test_seeds": list(args.test_seeds),
        "order_seeds": list(args.order_seeds),
        "until_s": float(args.until),
        "ablation_track1_low_switch": {
            "paired_arrivals_verified": rep_a["paired_arrivals_verified"],
            "total_invalid": rep_a["total_invalid"],
            "summary": rep_a["summary"],
            "decomposed": dec_a,
            "paired_comparisons": paired_a,
        },
        "ablation_track2_gentle_switch": {
            "switch_weight": float(args.switch_weight),
            "exempt_proactive_s": 10.0,
            "paired_arrivals_verified": rep_b["paired_arrivals_verified"],
            "total_invalid": rep_b["total_invalid"],
            "summary": rep_b["summary"],
            "decomposed": dec_b,
            "paired_comparisons": paired_b,
        },
        "learn_key_bc_failed_22": learn_key_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "peer_ablation_report.json"
    out_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\n[ablation_eval] 已写入：{out_file}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="纯 RL 同伴信息消融统一挑点与 20 种子双轨盲测")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--until", type=float, default=600.0)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--switch-weight", type=float, default=0.5)
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(1101, 1121)))
    parser.add_argument("--t1-checkpoints", type=int, nargs="+", default=[120, 160, 200])
    parser.add_argument("--t2-checkpoints", type=int, nargs="+", default=[80, 120, 160])
    parser.add_argument("--abl-t1-noph-dir", type=Path, required=True)
    parser.add_argument("--abl-t1-nopeer-dir", type=Path, required=True)
    parser.add_argument("--abl-t2-noph-dir", type=Path, required=True)
    parser.add_argument("--abl-t2-nopeer-dir", type=Path, required=True)
    parser.add_argument("--v4-val-selection", type=Path, default=None)
    parser.add_argument("--t1-v3-full-s7", type=Path, default=None)
    parser.add_argument("--t2-v3-full-s7", type=Path, default=None)
    parser.add_argument("--bc", type=Path, default=None)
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

    run_ablation_eval(args)


if __name__ == "__main__":
    main(sys.argv[1:])
