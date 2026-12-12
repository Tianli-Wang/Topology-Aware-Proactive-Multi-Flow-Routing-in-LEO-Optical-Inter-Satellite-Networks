"""汇总同一初始检查点下的 Heavy 流水线计时，区分冷启动、预热和连续策略更新。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def load_run(folder):
    """只读取已结束的训练，防止把缺失末轮的流水线与完整基线混比。"""
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    training = cfg["training"]
    rows = [json.loads(line) for line in
            (folder / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["update"] for row in rows] != list(range(1, training["updates"] + 1)):
        raise ValueError(f"{folder} 更新序号不完整")
    budget = cfg["num_workers"] * training["rollout_physical_seconds"]
    for index, row in enumerate(rows):
        if (row["total_invalid"] or row["rollout_cap_hit_ratio"]
                or not math.isclose(row["batch_total_physical_s"], budget, abs_tol=1e-6)
                or not math.isfinite(row["loss"])):
            raise ValueError(f"{folder} 第 {index + 1} 批存在无效动作、截断、预算偏差或损失异常")
        if row["is_stale_policy"] != (index > 0 and training["async_rollout_overlap"]):
            raise ValueError(f"{folder} 的异步标记与配置不一致")
    # 允许改变并发数与单环境窗口，但须把这类结果视为联合方案，不能归因给单一变量。
    protocol = {**cfg, "training": dict(training)}
    protocol.pop("num_workers")
    for key in ("async_rollout_overlap", "rollout_physical_seconds", "shared_window_increment_s",
                "dynamic_worker_min_ratio", "dynamic_worker_max_ratio"):
        protocol["training"].pop(key, None)
    return (protocol, budget), rows


def summarize(rows):
    """采样计时只用暴露在更新之外的部分，禁止重复加上已经被训练覆盖的时段。"""
    times = [r["rollout_collect_s"] + r["ppo_update_s"] for r in rows]
    return {
        "updates": len(rows),
        "seconds": mean(times),
        "exposed_collect_s": mean(r["rollout_collect_s"] for r in rows),
        "ppo_s": mean(r["ppo_update_s"] for r in rows),
        "active_per_update": mean(r["active_flows"] for r in rows),
        "active_per_second": sum(r["active_flows"] for r in rows) / sum(times),
        "max_init_kl": max(r["stale_init_kl"] for r in rows),
        "max_init_clip_fraction": max(r["stale_init_clip_fraction"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    reference = None
    for folder in args.runs:
        protocol, rows = load_run(folder)
        if reference is not None and reference != protocol:
            raise ValueError("除并行度、窗口和异步开关外的配置或物理预算不一致")
        reference = protocol
        # 首轮 Actor 更新与前一轮仅训练 Critic 的更新重叠，单列跨过该边界后的连续批次。
        actor = [r for r in rows if r["actor_updated"]]
        steady = [r for prev, r in zip(rows, rows[1:]) if prev["actor_updated"] and r["actor_updated"]]
        for stage, group in (("全部", rows), ("策略更新", actor), ("连续策略更新", steady)):
            if group:
                print(folder.name, stage, json.dumps(summarize(group), allow_nan=False))


if __name__ == "__main__":
    main()
