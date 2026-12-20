"""第三组场景 B 单列消融评估，只在远端独立快照的根目录由 Studio 调用。

验证依赖三个训练任务。验证完成后写入不可覆盖的冻结文件，测试从磁盘
重新检查验证指标、所有检查点、源码摘要和同一批到达指纹后再加载入选策略。
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import time

from eval_hetbw_upgrade import check_pairing, read_csv, source_hash
from eval_purerl_v3 import _ckpt_path, _load_clean_eval_raw, _verify_eval_integrity
from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs
from leo_routing.learning.trainer import load_policy

TRAIN = (7, 17, 27)
UPDATES = (80, 120, 160, 200)
VAL = tuple(range(301, 306))
TEST = tuple(range(2101, 2121))
CONFIG = Path("configs/v12_phase3_mega_hotspot_hetbw.json")


def select(rows):
    """保持原协议。每个模型在五条验证轨迹上的平均完整费用最低者入选，同分取较早轮次。"""
    costs = {}
    for r in rows:
        key = (r["method"], int(r["seed"]))
        value = float(r["cost_per_physical_second"])
        if key in costs or not math.isfinite(value):
            raise ValueError(f"重复或非有限验证记录 {key}")
        costs[key] = value
    expected = {(f"wait_s{s}_{u}", t) for s in TRAIN for u in UPDATES for t in VAL}
    if set(costs) != expected:
        raise ValueError("验证集必须完整包含 3 个训练种子、4 个轮次和 5 条轨迹")
    means = {f"wait_s{s}_{u}": fmean(costs[f"wait_s{s}_{u}", t] for t in VAL)
             for s in TRAIN for u in UPDATES}
    chosen = {str(s): min(UPDATES, key=lambda u: means[f"wait_s{s}_{u}"]) for s in TRAIN}
    return {"chosen": chosen, "means": means}


def wait_training(jobs, pattern):
    """Studio 的外层依赖只能指定一张卡。其余训练卡也必须成功才允许评估。"""
    while True:
        states = [json.loads((jobs / pattern.format(seed=s) / "status.json").read_text())["status"]
                  for s in TRAIN]
        if states == ["COMPLETED"] * 3:
            return
        if any(x not in ("COMPLETED", "RUNNING", "QUEUED") for x in states):
            raise RuntimeError(f"训练未全部成功，停止评估 {states}")
        print("等待其余训练卡完成", states, flush=True)
        time.sleep(15)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("validation", "test"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--training-jobs", required=True, help="训练卡名称，种子处保留 {seed}")
    parser.add_argument("--workers", type=int, default=60)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    root = out.parent
    validation = args.stage == "validation"
    if out.name != args.stage or out.exists():
        raise ValueError("输出阶段不一致或目录已存在，拒绝覆盖")
    wait_training(root.parent / "studio_jobs", args.training_jobs)

    # 加载实际保存的模型检查开关，不能只看配置文件。旧模型的参数形状完全相同。
    files = {(s, u): _ckpt_path(root / f"train_s{s}", u, 200) for s in TRAIN for u in UPDATES}
    hashes = {}
    for (s, u), file in files.items():
        model = load_policy(file, deterministic=True, order_seed=17, device="cpu").model
        if not (model.ablate_peer_wait and model.peer_opp_dim == 13 and model.enable_peer_opp_head
                and not model.ablate_peer_opp_peer_cols and not model.ablate_port and not model.ablate_share
                and model.actor_hier_route_bias.numel() == 6 and model.enable_critic_bw_head):
            raise ValueError(f"消融开关、门控或图通道错误 {file}")
        hashes[f"s{s}_{u}"] = digest(file)
    signature = {"models": hashes, "source": source_hash(CONFIG), "runner": digest(Path(__file__))}
    val_csv = root / "validation/main_perf_runs.csv"
    val_ref = args.reference_root / "eval_w5_3seed/val_eval_t2/main_perf_runs.csv"
    freeze = root / "validation/frozen.json"

    def freeze_record():
        # 冻结前与测试前各自检查一次，两个进程不共享内存中的选择结果。
        rows = read_csv(val_csv)
        check_pairing(rows, val_ref, VAL)
        return {**select(rows), **signature, "validation": digest(val_csv)}

    if validation:
        seeds = VAL
        paths = {f"wait_s{s}_{u}": p for (s, u), p in files.items()}
        reference = val_ref
    else:
        frozen = json.loads(freeze.read_text())
        if frozen != freeze_record():
            raise ValueError("验证数据、检查点或源码在冻结后有变")
        seeds = TEST
        paths = {f"wait_s{s}": files[s, frozen["chosen"][str(s)]] for s in TRAIN}
        reference = args.reference_root / "eval_w5_unseen/unseen_eval/main_perf_runs.csv"

    methods = {k: {"kind": "checkpoint", "path": str(p), "deterministic": True, "order_seed": 17}
               for k, p in paths.items()}
    raw = _load_clean_eval_raw(CONFIG, switch_weight=0.25 if validation else 0.0,
                               exempt_proactive_s=10.0 if validation else None)
    protocol = {**signature, "stage": args.stage, "seeds": seeds, "methods": methods,
                "environment": raw["environment"], "horizon": 600, "max_steps": 60000}
    out.mkdir()
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"[0/60] 场景 B · 单列消融 {args.stage}", flush=True)
    report = evaluate_methods_parallel(
        raw, methods, list(seeds), until_s=600.0, max_steps=60000, order_seeds=[17],
        num_workers=args.workers, compute_delay_mode="none", show_progress=True,
        on_run_complete=lambda n, total: print(f"[{n}/{total}] 场景 B · {args.stage}", flush=True),
    )
    write_eval_outputs(report, out)
    _verify_eval_integrity(report, 600.0)
    runs = report["runs"]
    check_pairing(runs, reference, seeds)
    keys = {(r["method"], int(r["seed"])) for r in runs}
    if (keys != {(k, t) for k in paths for t in seeds} or len(runs) != 60
            or not report["complete_paired_verified"]):
        raise ValueError("检查点与业务轨迹没有完整配对")
    if validation:
        with freeze.open("x") as fd:
            json.dump(freeze_record(), fd, indent=2, allow_nan=False)
    elif any(float(r["switch_cost"]) != 0.0 for r in runs):
        raise ValueError("测试阶段仍在计入切换费")
    print("[60/60] 轨迹、时长、合法性及配对检查通过", flush=True)


if __name__ == "__main__":
    main()
