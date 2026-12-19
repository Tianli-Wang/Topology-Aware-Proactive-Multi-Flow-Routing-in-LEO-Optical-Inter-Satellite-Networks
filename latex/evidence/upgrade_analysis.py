"""复核场景 B 的第一组追加对照。仅处理已归档的表格，不启动仿真或加载网络。

从 latex/ 或仓库根目录执行均可。先完整核验冻结协议，之后才读取测试表。
独立样本单位是外生业务轨迹。对学习策略先在每条轨迹内平均三个训练种子，
差分一律使用未舍入值。测试只报告冻结的一个门槛，留一检查不改变选择。
"""

import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from reviewer import BASE, BW, HORIZON, TRAIN_SEEDS, UPGRADE, load_data, paired

DIRECTORY = BASE / "upgrade"
THRESHOLDS = (0, 2, 5, 10)
STAGES = {"validation": range(301, 306), "test": range(2101, 2121)}
# 原始字节来自远端，含 UTF-8 BOM 及原始换行。Git 在此子目录禁用 CSV 行尾转换。
RAW_HASH = {
    "validation": "1ae09791ca26a9cd69b3a5e5432d641fdd3e56b8050024d5102212925457c7af",
    "test": "afbea106a34a1672bcf9d085f4df0d6dcdae74433444091aa5ca1afea5417e20",
}
SOURCE_HASH = "37518558a6f6aea2d172035141896995e2b5220a1595aabf668ca347039f52c2"


def read_record(name):
    return json.loads((DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))


def verify_stage(stage, thresholds, original):
    """检查阶段、种子、计费和实际到达。历史压缩表仅保留实际到达指纹和顺位。

    原始业务种子、捕获种子、到达总数已在远端入口逐一比对。此处另外检查
    新表内的一致性、双阶段均无截断、成本恒等式及原始文件摘要。
    """
    validation = stage == "validation"
    protocol = read_record(f"{stage}_protocol")
    assert protocol["source_sha256"] == SOURCE_HASH and protocol["stage"] == stage
    assert protocol["seeds"] == list(STAGES[stage]) and protocol["horizon"] == HORIZON
    assert protocol["max_steps"] == 60000
    methods = {f"{BW}_t{t}": t for t in thresholds}
    assert set(protocol["methods"]) == set(methods)
    for key, t in methods.items():
        assert protocol["methods"][key] == {
            "kind": "btrdr_rand", "order_seed": 17, "use_lookahead": True,
            "proactive_trigger_s": 5, "bw_greedy": True, "upgrade_min_saving_s": t,
            "action_digest": True,
        }
    env = protocol["environment"].copy()
    assert env.pop("weights") == {
        "waiting": 1, "interruption": 2, "latency": 0.1, "rejection": 0,
        "switch": 0.25 if validation else 0, "pat_start": 0, "invalid": 0,
    }
    if validation:
        assert env.pop("switch_shaping_exempt_proactive_s") == 10
    assert env["switch_protocol"] == "make_before_break" and env["pat_mode"] == "fou"

    path = DIRECTORY / f"{stage}.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RAW_HASH[stage]
    frame = pd.read_csv(path)
    assert len(frame) == 20 and not frame.isna().any().any()
    assert set(zip(frame.method, frame.seed)) == set(product(methods, STAGES[stage]))
    assert not frame.duplicated(["method", "seed"]).any()
    assert frame.seed.equals(frame.traffic_seed) and frame.order_seed.eq(17).all()
    assert frame.time_seconds.eq(HORIZON).all() and frame.compute_delay_total_s.eq(0).all()
    assert not frame.hit_max_steps.any() and frame.invalid.eq(0).all()
    assert frame.steps.between(1, protocol["max_steps"] - 1).all()
    assert frame.actions_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert frame.arrivals.eq(frame.completions + frame.unfinished).all()
    assert frame.pat_starts.eq(frame.isl_starts + frame.gsl_starts).all()
    assert frame.early_upgrade_requests.between(1, frame.switches).all()
    assert frame.early_upgrade_gain_sum_s.gt(frame.method.map(methods) * frame.early_upgrade_requests).all()
    np.testing.assert_allclose(frame.completion_rate, frame.completions / frame.arrivals, rtol=1e-12)
    np.testing.assert_allclose(frame.cost_per_physical_second * HORIZON, frame.total_cost, rtol=1e-12)
    np.testing.assert_allclose(frame.qos_cost_per_physical_second * HORIZON + frame.switch_cost,
                               frame.total_cost, rtol=1e-12)
    if validation:
        assert (frame.switch_cost * 4).mod(1).eq(0).all()
        assert (frame.switch_cost * 4).between(0, frame.switches).all()
    else:
        assert frame.switch_cost.eq(0).all()

    # 配对依据是实际的外生到达顺序，策略不同导致的物理事件数量差异不影响配对。
    ref = original[original.suite == ("val_eval_t2" if validation else "unseen_eval")]
    assert ref.order_seed.eq(17).all() and ref.groupby("seed").actual_arrivals_sha256.nunique().eq(1).all()
    assert frame.groupby("seed")[["pat_seed", "arrivals", "actual_arrivals_sha256"]].nunique().eq(1).all().all()
    pd.testing.assert_series_equal(frame.groupby("seed").actual_arrivals_sha256.first(),
                                   ref.groupby("seed").actual_arrivals_sha256.first())
    print(stage, len(frame), "complete runs, step range", frame.steps.min(), frame.steps.max())
    return frame, env


def verify_studio():
    """按开始执行的时戳检查前置依赖。Studio 返回的总耗时在该批次含排队。"""
    val, test = read_record("studio")
    assert test["wait_job"] == val["job"] and val["wait_job"] is None
    assert val["finished"] <= test["execution_started"]
    for card, tag in ((val, "val"), (test, "test")):
        assert card["job"] == f"hetbw-b-upgrade-{tag}-1219-r1"
        assert card["status"] == "COMPLETED" and card["completed"] == card["total"] == 20
        assert card["started"] <= card["execution_started"] < card["finished"]
        duration = card["finished"] - card["execution_started"]
        print(card["job"], "20/20, execution seconds", round(duration, 2))


def verify_freeze():
    """重新按五条含切换费的验证成本选择一次，完全同分取较大的保守门槛。"""
    old = pd.read_csv(BASE / "scenario_b.csv")
    val, env = verify_stage("validation", THRESHOLDS, old)
    frozen = read_record("frozen")
    assert frozen["source_sha256"] == SOURCE_HASH and frozen["validation_sha256"] == RAW_HASH["validation"]
    assert frozen["order_seed"] == 17 and frozen["validation_seeds"] == list(STAGES["validation"])
    assert frozen["horizon"] == HORIZON
    wide = val.pivot(index="seed", columns="method", values="cost_per_physical_second")
    wide.columns = [int(name.rsplit("_t", 1)[1]) for name in wide.columns]

    def choose(scores):
        return min(THRESHOLDS, key=lambda t: (scores[t], -t))

    assert set(frozen["mean_validation_cost"]) == {str(t) for t in THRESHOLDS}
    for t in THRESHOLDS:
        np.testing.assert_allclose(wide[t].mean(), frozen["mean_validation_cost"][str(t)], rtol=1e-13)
    chosen = choose(wide.mean())
    assert chosen == frozen["threshold_s"] and UPGRADE == f"{BW}_t{chosen}"
    loo = {s: choose(wide.drop(s).mean()) for s in wide.index}
    print("Validation means", wide.mean().sort_index().round(6).to_dict(), "frozen", chosen)
    print("Omitted validation seed -> threshold", loo)
    assert loo == {301: 2, 302: 2, 303: 2, 304: 10, 305: 10}
    test, test_env = verify_stage("test", [chosen], old)
    assert test_env == env
    return test.set_index("seed").sort_index()


def summarize(test):
    """对照规则的升级效果与主方法相对升级规则的剩余差距分别计算。"""
    rows, table = load_data()
    old, early, full = [table.loc[name] for name in (BW, UPGRADE, "hetero")]
    assert test.index.equals(full.index) and test.index.equals(early.index)
    np.testing.assert_allclose(test.cost_per_physical_second, early.J)
    change, delta = early - old, full - early
    assert change.J.lt(0).all()
    print("Early minus original, paired mean / CI / lower-cost count", paired(change.J))
    print("Reduction vs original (%), fraction of original mean gap closed (%)",
          -100 * change.J.mean() / old.J.mean(), 100 * change.J.mean() / (full.J - old.J).mean())
    # 式 (56) 的相应样本量是总积分差与改写总次数之比，不能取逐条比值的平均。
    gain = -HORIZON * change.J
    requests = test.early_upgrade_requests
    loo = (gain.sum() - gain) / (requests.sum() - requests)
    print("Total overrides, switches, incremental switches per trace", requests.sum(), test.switches.sum(),
          change.switches.mean())
    print("Integrated gain per override, leave-one-out range", gain.sum() / requests.sum(), loo.min(), loo.max())
    print("Hetero-MAPPO minus early, paired means, 95% intervals and strictly negative counts")
    for metric in delta:
        print(metric, np.round(paired(delta[metric]), 6))
    relative = -100 * delta.J.mean() / early.J.mean()
    ttest = stats.ttest_rel(full.J, early.J)
    count = int(delta.J.lt(0).sum())
    assert count == 15 and not delta.J.eq(0).any()
    print("Reduction (%), t, p, two-sided sign-test p", relative, ttest.statistic, ttest.pvalue,
          stats.binomtest(count, len(delta)).pvalue)
    loo = (delta.J.sum() - delta.J) / (len(delta) - 1)
    print("Median, leave-one-out mean range", delta.J.median(), loo.min(), loo.max())
    print("Losses", list(delta.index[delta.J > 0]), "extremes and components")
    print(delta.loc[[delta.J.idxmin(), delta.J.idxmax()], ["J", "W", "I", "D"]].round(6).to_string())
    wide = rows.pivot(index="seed", columns="method", values="J")
    for seed in TRAIN_SEEDS:
        print("Policy seed", seed, paired(wide[f"hetero_s{seed}"] - early.J))

    # 事件重计价只使用固定轨迹，两个轴截距分别对应另一种事件免费的情形。
    # 时延分量已含 0.1 的权重。固定等待和中断的系数，只调整时延一项。
    # 由于新对照下该项平均增加，权重超过此截距时，两种策略的均值次序反转。
    assert delta.D.mean() > 0 and delta.D.gt(0).sum() == 19
    delay_tie = -0.1 * (delta.W.mean() + delta.I.mean()) / delta.D.mean()
    np.testing.assert_allclose((delta.W + delta.I + delay_tie * delta.D / 0.1).mean(), 0, atol=1e-12)
    print("Delay-weight intercept with both event charges zero", delay_tie)
    for key in ("switches", "isl_starts"):
        assert delta[key].gt(0).all()
        print(key, "mean increase (%), intercept", 100 * delta[key].mean() / early[key].mean(),
              -HORIZON * delta.J.mean() / delta[key].mean())
    print("Batch timings, mean and mean of per-run p90 (ms)")
    for name in ("hetero", BW, UPGRADE):
        print(name, rows.loc[rows.family == name, ["mean_step_wall_ms", "p90_step_wall_ms"]].mean().to_list())


if __name__ == "__main__":
    verify_studio()
    summarize(verify_freeze())
