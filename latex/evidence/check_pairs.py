"""复算场景 B 的冻结模型结果，仅分析归档记录，不运行仿真。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# 同一流量轨迹在不同训练种子、顺位下重复使用。先检查完整性，再聚合，
# 避免缺失记录被均值运算静默忽略，也避免把重复观测当成独立样本。
data = pd.read_csv(Path(__file__).with_name("scenario_b.csv"))
cost = "cost_per_physical_second"
assert len(data) == 1780 and np.isfinite(data[cost]).all()
assert not data.duplicated(["suite", "method", "seed", "order_seed"]).any()
assert data.time_seconds.eq(600).all() and data.invalid.eq(0).all()
assert not data.hit_max_steps.any()
assert data.actual_arrivals_sha256.str.len().eq(64).all()
assert data.groupby(["suite", "seed"]).actual_arrivals_sha256.nunique().eq(1).all()
val = data.suite.eq("val_eval_t2")
assert data.loc[~val, "switch_cost"].eq(0).all()
# 检查验证、开发和留出三组名义流量指纹互不重复。压力工况有意复用轨迹。
nominal_rows = data[data.suite.isin(["val_eval_t2", "test_eval_clean", "unseen_eval"])]
assert nominal_rows.actual_arrivals_sha256.nunique() == 45
scores = data[val].groupby("method")[cost].mean()
assert set(data[val].seed) == set(range(301, 306))
assert data[val].groupby("method").size().eq(5).all()
print(scores.groupby(scores.index.str.rsplit("_", n=1).str[0]).idxmin())

# 每个名义测试集分别校正三项主要比较。单通道比较仅报告探索性区间。
primary = ["btrdr_bw_greedy", "wopeer", "wopeeropp"]
for suite, rows in data[~val].groupby("suite"):
    nominal = suite in ("test_eval_clean", "unseen_eval")
    first = 1101 if suite == "test_eval_clean" else 2101
    orders = [17, 29, 43] if suite == "order_multi" else [17]
    wide = rows.pivot(index=["seed", "order_seed"], columns="method", values=cost)
    assert wide.index.equals(pd.MultiIndex.from_product([range(first, first + (20 if nominal else 10)), orders]))
    assert not wide.isna().any().any()
    models = ["hetero", "wopeer"] + (["wopeeropp", "woshare", "woport"] if nominal else [])
    for model in models:
        wide[model] = wide[[f"{model}_s{s}" for s in (7, 17, 27)]].mean(axis=1)
    # 先保留各顺位的描述性胜数，推断时按流量种子平均顺位。
    refs = primary + ["woshare", "woport"] if nominal else primary[:2]
    print(suite, "mean", wide.hetero.mean(), "wins", wide[refs].gt(wide.hetero, axis=0).sum().tolist())
    paired = wide.groupby(level="seed").mean()
    tests = {}
    for ref in refs:
        diff = paired.hetero - paired[ref]
        ci = stats.ttest_1samp(diff, 0).confidence_interval()
        print(ref, "mean, reduction %, difference, CI, wins",
              np.round([paired[ref].mean(), -100 * diff.mean() / paired[ref].mean(),
                        diff.mean(), ci.low, ci.high, (diff < 0).sum()], 5))
        if nominal and ref in primary:
            tests[ref] = stats.ttest_1samp(diff, 0).pvalue
    # Holm 降序乘数并做累积最大值，使校正后的概率随原始概率单调递增。
    maximum = 0
    for i, ref in enumerate(sorted(tests, key=tests.get)):
        maximum = max(maximum, (len(tests) - i) * tests[ref])
        print(ref, "Holm", min(1, maximum))
    if nominal:
        metrics = rows.groupby(rows.method.str.replace(r"_s\d+$", "", regex=True))[
            ["switches", "isl_starts", "mean_step_wall_ms", "p90_step_wall_ms",
             "completion_rate", "waiting_flow_seconds", "interruption_flow_seconds"]
        ].mean()
        print(metrics.round(4).to_string())
        # 固定服务轨迹，对所有换路请求或星间捕获单独计价。两种阈值不能同时使用。
        saved = (paired.btrdr_bw_greedy - paired.hetero).mean() * 600
        extra = metrics.loc["hetero"] - metrics.loc["btrdr_bw_greedy"]
        print("Break-even", saved / extra[["switches", "isl_starts"]])
        for seed in (7, 17, 27):
            delta = paired[f"hetero_s{seed}"] - paired.btrdr_bw_greedy
            print("Seed", seed, "losses or ties", delta[delta >= 0].to_dict())
