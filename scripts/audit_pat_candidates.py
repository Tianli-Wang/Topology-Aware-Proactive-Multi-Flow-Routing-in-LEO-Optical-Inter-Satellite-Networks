"""在旧策略访问的同一批快照上比较 PAT 修正前后的候选；不训练策略。"""

import argparse
from collections import Counter
import json
import random
from statistics import mean
from pathlib import Path
import subprocess
from types import ModuleType

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.cli import _make_environment
from leo_routing.core.candidates import btrdr_candidate_snapshot, path_readiness_features, expected_reservation_s, setup_seconds
from leo_routing.core.models import LinkStatus
from leo_routing.core.progress import make_progress


def sampled_hold_mean(snap, path, tx, rng):
    """独立采样剩余成败事件，检验单次占用的解析均值；不改变环境的 PAT 随机流。"""
    window = min(snap.horizon, *(snap.future_lifetime[e] for e in path))
    samples = []
    for _ in range(128):
        ready, abort = 0.0, float("inf")
        for edge in path:
            link = snap.links[edge]
            if link.status == LinkStatus.ACTIVE:
                continue
            desc = snap.pat_descriptors.get(edge)
            if desc is None:
                ready = max(ready, setup_seconds(snap, edge))
                continue
            age = snap.pat_elapsed_s.get(edge, 0.0) if link.status == LinkStatus.PAT else 0.0
            # 从已知“尚未停止”的条件分布抽样；不读取仿真器实际抽到的成败标签。
            cdf = desc.conditional_rem_cdf(age)
            u = rng.random()
            if u < cdf.point_prob:
                abort = min(abort, cdf.point_rem)
            else:
                ready = max(ready, cdf.quantile(u - cdf.point_prob))
        samples.append(min(window, abort) if abort < float("inf") else min(window, ready + tx))
    return mean(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 42])
    args = parser.parse_args()
    # 固定基线提交，旧候选实现仅使用仍兼容的停止时间 API；关闭编译帧以避免两版共享预计算代价。
    rev = "271416579e9e5f0900fdbf59ac44486929290923"
    source = subprocess.check_output(["git", "show", rev + ":src/leo_routing/core/candidates.py"])
    legacy = ModuleType("legacy_candidates")
    exec(compile(source, "<baseline>", "exec"), legacy.__dict__)
    time_model = ModuleType("time_only_candidates")
    old_expr = b"desc.conditional_rem_cdf(age).mean()"
    assert source.count(old_expr) == 2
    time_source = source.replace(old_expr, b"(desc.conditional_rem_cdf(age).success_before(math.inf)[1] or ConditionalRemCDF.deterministic(0)).mean()")
    exec(compile(time_source, "<time-only>", "exec"), time_model.__dict__)
    config = json.loads(Path("configs/v12_rl_small.json").read_text(encoding="utf-8"))
    for seed in args.seeds:
        env = _make_environment(seed, config)
        policy = BTRDRRandPolicy()
        counts = Counter()
        delta = old_error = new_error = 0.0
        rng = random.Random(20000 + seed)
        for _ in make_progress(range(args.steps), desc=f"PAT seed {seed}"):
            snap = env.observe()
            options = dict(max_paths=8, max_hops=env.config.max_hops,
                           processing_s=env.config.relay_processing_s, use_cpp=False)
            old = legacy.btrdr_candidate_snapshot(snap, **options)
            new = btrdr_candidate_snapshot(snap, **options)
            # 在保持旧单轮成功罚项时仅替换剩余 setup；旧代码对在建边直接读取 scan_success_prob。
            intermediate = time_model.btrdr_candidate_snapshot(snap, **options)
            for fid, before in old.candidates.items():
                after = new.candidates[fid]
                if not before and not after:
                    counts["empty"] += 1
                    continue
                if before:
                    path = before[0]
                    flow = snap.flows[fid]
                    tx = flow.remaining_data / flow.rate
                    reference = sampled_hold_mean(snap, path, tx, rng)
                    old_error += abs(legacy.path_readiness_features(snap, path)["expected_ready_s"] + tx - reference)
                    new_error += abs(expected_reservation_s(snap, path, tx, snap.horizon) - reference)
                    counts["release_cases"] += 1
                mid = intermediate.candidates[fid]
                counts["time_only_top1"] += before[:1] != mid[:1]
                counts["time_only_set"] += set(before) != set(mid)
                counts["nonempty"] += 1
                counts["top1"] += before[:1] != after[:1]
                counts["top8_set"] += set(before) != set(after)
                counts["ordered"] += before != after
                # 固定旧路径集合，单独测量就绪均值输入变化，避免混入候选替换效应。
                for path in before:
                    d = path_readiness_features(snap, path)["expected_ready_s"] - legacy.path_readiness_features(snap, path)["expected_ready_s"]
                    counts["paths"] += 1
                    delta += abs(d)
            order, actions = policy.select_ordered(env, old)
            env.step(actions, order=order)
        print(json.dumps(dict(seed=seed, steps=args.steps, counts=dict(counts),
                              mean_abs_ready_delta_s=delta/max(1, counts["paths"]),
                              old_hold_mae_s=old_error/max(1, counts["release_cases"]),
                              new_hold_mae_s=new_error/max(1, counts["release_cases"]))), flush=True)


if __name__ == "__main__":
    main()
