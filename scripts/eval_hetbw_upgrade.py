"""场景 B 第一组补充实验。用两张相互依赖的 Studio 任务卡依次验证、测试。

脚本只运行带宽贪心规则，不加载学习策略，不重跑原基线。第一阶段看不到
测试指标。第二阶段复核验证集、配置和程序摘要后只运行一个已冻结门槛。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from eval_purerl_v3 import _load_clean_eval_raw, _verify_eval_integrity
from leo_routing.core.candidates import has_cpp_btrdr, has_cpp_pat
from leo_routing.learning.parallel import evaluate_methods_parallel, write_eval_outputs


# 门槛、顺位、种子及权重在验证前固定。内部运行键标识参数，不另造对外算法名称。
THRESHOLDS = (0, 2, 5, 10)
VALIDATION = tuple(range(301, 306))
TEST = tuple(range(2101, 2121))
ORDER = 17
HORIZON = 600.0
COST = "cost_per_physical_second"


def method_key(seconds: int) -> str:
    """相同门槛在两个阶段使用相同的内部键，便于从结果文件恢复实验设计。"""
    return f"btrdr_bw_greedy_t{seconds}"


def choose_threshold(rows: list[dict]) -> dict:
    """按五个完整验证成本的均值选点，完全同分时优先更保守的较高门槛。"""
    scores = {}
    expected = {(method_key(t), s) for t in THRESHOLDS for s in VALIDATION}
    actual = {(r["method"], int(r["seed"])) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("验证必须是四个门槛与五个种子的完整笛卡尔积，不允许缺行或重复")
    for t in THRESHOLDS:
        values = [float(r[COST]) for r in rows if r["method"] == method_key(t)]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("验证成本中存在非有限值")
        scores[str(t)] = fmean(values)
    best = min(THRESHOLDS, key=lambda t: (scores[str(t)], -t))
    return {"threshold_s": best, "mean_validation_cost": scores}


def read_csv(path: Path) -> list[dict]:
    """兼容统一评估器在 CSV 开头写入的 UTF-8 字节顺序标记。"""
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check_pairing(rows: list[dict], reference: Path, seeds: tuple[int, ...]) -> None:
    """对照同阶段已归档的实际到达序列、业务种子、捕获种子和顺位。

    不要求不同方法具有相同的采集事件数或随机结果。决策本身会改变何时
    触发捕获，外生到达一致也不意味着实际消耗的随机数顺序完全一致。
    """
    def key(r):
        return (r["actual_arrivals_sha256"], int(r["traffic_seed"]), int(r["pat_seed"]),
                int(r["order_seed"]), int(r["arrivals"]))

    original = {}
    for r in read_csv(reference):
        seed = int(r["seed"])
        if seed in seeds and int(r["order_seed"]) == ORDER:
            if original.setdefault(seed, key(r)) != key(r):
                raise ValueError(f"原始参考记录在种子 {seed} 上不一致")
    if set(original) != set(seeds) or {int(r["seed"]) for r in rows} != set(seeds):
        raise ValueError("对照记录或补充记录中缺失预定种子")
    for row in rows:
        seed = int(row["seed"])
        if original[seed] != key(row) or len(row["actual_arrivals_sha256"]) != 64:
            raise ValueError(f"种子 {seed} 的到达指纹或随机种子未与原记录匹配")
        if (str(row["hit_max_steps"]).lower() != "false" or int(row["invalid"]) != 0
                or abs(float(row["time_seconds"]) - HORIZON) > 1e-7
                or not math.isfinite(float(row[COST]))):
            raise ValueError(f"种子 {seed} 存在截断、非法动作、无效成本或时长异常")


def source_hash(config: Path) -> str:
    """冻结两个阶段共同使用的仿真源码、原生扩展、入口及场景数据。

    只读当前快照，不依赖远端主仓的 Git 状态。相对路径与内容共同进入摘要，
    避免验证和测试之间无意中替换配置或换用不同版本的扩展。
    """
    files = [config, Path("configs/ground_stations_global.csv"), Path("configs/traffic_pairs_hot36.csv")]
    files += list(Path("scripts").glob("*.py"))
    files += [p for p in Path("src/leo_routing").rglob("*") if p.suffix in {".py", ".so", ".pyd"}]
    digest = hashlib.sha256()
    for p in sorted(files):
        digest.update(p.as_posix().encode())
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def freeze_record(val: Path, signature: str, reference: Path) -> dict:
    """从落盘的逐轨迹 CSV 构造冻结记录，便于在第二张卡上独立复核。"""
    path = val / "main_perf_runs.csv"
    rows = read_csv(path)
    check_pairing(rows, reference, VALIDATION)
    return {**choose_threshold(rows), "source_sha256": signature,
            "validation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "order_seed": ORDER, "validation_seeds": list(VALIDATION), "horizon": HORIZON}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["validation", "test"])
    parser.add_argument("--config", type=Path, default=Path("configs/v12_phase3_mega_hotspot_hetbw.json"))
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if not (has_cpp_btrdr() and has_cpp_pat()):
        raise RuntimeError("须使用原有 C++ 搜索与捕获扩展")
    if not 1 <= args.workers <= 20:
        raise ValueError("工作进程数须在 1 至 20 之间")
    validate = args.stage == "validation"
    out = args.output_dir
    val = out.parent / "validation"
    if out.name != args.stage:
        raise ValueError("任务输出目录末级须与阶段名一致")
    val_ref = args.reference_root / "eval_w5_3seed/val_eval_t2/main_perf_runs.csv"
    signature = source_hash(args.config)
    freeze = val / "frozen.json"
    if validate:
        thresholds, seeds, ref = THRESHOLDS, VALIDATION, val_ref
    else:
        # 测试前先从验证逐行记录重算选点并比对摘要。不得从命令行指定门槛，
        # 也不得在读取测试结果后再从四个门槛中挑选表现最好的一组。
        frozen = json.loads(freeze.read_text(encoding="utf-8"))
        if frozen != freeze_record(val, signature, val_ref):
            raise ValueError("冻结记录与当前程序或原始验证数据不符")
        thresholds, seeds = (frozen["threshold_s"],), TEST
        ref = args.reference_root / "eval_w5_unseen/unseen_eval/main_perf_runs.csv"
    if not ref.is_file():
        raise FileNotFoundError(ref)
    out.mkdir(parents=True, exist_ok=False)
    raw = _load_clean_eval_raw(
        args.config, switch_weight=0.25 if validate else 0.0,
        exempt_proactive_s=10.0 if validate else None,
    )
    # 所有组保持相同候选上限和旧的临期预切分支。额外动作指纹用于追溯；
    # 不把它作为方法间配对条件，亦不计入决策计时。
    methods = {method_key(t): {"kind": "btrdr_rand", "order_seed": ORDER,
                               "use_lookahead": True, "proactive_trigger_s": 5.0,
                               "bw_greedy": True, "upgrade_min_saving_s": t,
                               "action_digest": True} for t in thresholds}
    protocol = {"stage": args.stage, "seeds": seeds, "methods": methods,
                "environment": raw["environment"], "horizon": HORIZON,
                "source_sha256": signature, "max_steps": 60000}
    (out / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    total = len(methods) * len(seeds)
    print(f"[0/{total}] 场景 B  BTRDR-BW  {args.stage}  门槛 {thresholds} 秒", flush=True)
    report = evaluate_methods_parallel(
        raw, methods, list(seeds), until_s=HORIZON, max_steps=protocol["max_steps"],
        order_seeds=[ORDER], num_workers=args.workers, compute_delay_mode="none",
        show_progress=True,
        on_run_complete=lambda n, k: print(f"[{n}/{k}] 场景 B  BTRDR-BW  {args.stage}", flush=True),
    )
    write_eval_outputs(report, out)
    _verify_eval_integrity(report, HORIZON)
    rows = report["runs"]
    if len(rows) != total or not report["complete_paired_verified"]:
        raise ValueError("轨迹未完整配对，禁止据此继续选点")
    check_pairing(rows, ref, seeds)
    if not validate and any(float(r["switch_cost"]) != 0.0 for r in rows):
        raise ValueError("测试阶段仍包含切换费")
    if validate:
        record = freeze_record(out, signature, val_ref)
        with freeze.open("x", encoding="utf-8") as fd:
            json.dump(record, fd, indent=2, allow_nan=False)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    print(f"[{total}/{total}] 配对指纹、时长、合法性检查通过", flush=True)


if __name__ == "__main__":
    main()
