"""第三组单列消融的离线复算，按原定训练种子与业务轨迹逐条配对。

不调用环境和模型。主比较是完整模型减去仅将第 1 列置零后重新训练的模型。
按轨迹平均三个训练种子，置信区间只表示固定这三对模型时的业务轨迹不确定性。
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "peer_wait"
TRAIN = (7, 17, 27)
STEPS = (80, 120, 160, 200)


def metadata(name):
    return json.loads((BASE / f"{name}.json").read_text(encoding="utf-8-sig"))


def verify(stage, archive, frozen):
    """逐阶段独立核验数据和收费口径，确认验证阶段看不到测试轨迹。"""
    val = stage == "validation"
    protocol = metadata(stage + "_protocol")
    data = pd.read_csv(BASE / f"{stage}.csv")
    seeds = list(range(301, 306) if val else range(2101, 2121))
    assert protocol["seeds"] == seeds and protocol["stage"] == stage
    for k in ("source", "runner", "models"):
        assert protocol[k] == frozen[k]
    weights = protocol["environment"]["weights"]
    assert [weights[k] for k in ("waiting", "interruption", "latency", "switch", "pat_start")] == [
        1, 2, 0.1, 0.25 if val else 0, 0]
    if val:
        assert protocol["environment"]["switch_shaping_exempt_proactive_s"] == 10
    assert len(data) == 60 and not data.duplicated(["method", "seed"]).any()
    assert set(data.method) == set(protocol["methods"])
    assert all(v["order_seed"] == 17 and v["deterministic"] for v in protocol["methods"].values())
    assert data.order_seed.eq(17).all() and data.time_seconds.eq(600).all()
    assert data.invalid.eq(0).all() and not data.hit_max_steps.any()
    assert data.steps.max() < protocol["max_steps"] and data.compute_delay_total_s.eq(0).all()
    np.testing.assert_allclose(data.total_cost, data.qos_cost_per_physical_second * 600 + data.switch_cost)
    np.testing.assert_allclose(data.total_cost, data.cost_per_physical_second * 600)
    assert data.seed.eq(data.traffic_seed).all()
    assert data.groupby("seed")[["actual_arrivals_sha256", "arrivals", "pat_seed"]].nunique().eq(1).all().all()
    if not val:
        assert data.switch_cost.eq(0).all()
    ref = archive.loc[archive.suite.eq("val_eval_t2" if val else "unseen_eval")]
    assert ref.groupby("seed").actual_arrivals_sha256.nunique().eq(1).all()
    pd.testing.assert_series_equal(data.groupby("seed").actual_arrivals_sha256.first(),
                                   ref.groupby("seed").actual_arrivals_sha256.first())
    assert set(data.seed) == set(seeds)
    print(stage, len(data), "runs, steps", data.steps.min(), data.steps.max())
    return data


def summarize(delta):
    """只对 20 个外生业务种子计算配对区间，胜场按严格小于零统计。"""
    assert len(delta) == 20 and np.isfinite(delta).all()
    half = stats.t.ppf(0.975, 19) * delta.sem()
    return [delta.mean(), delta.mean() - half, delta.mean() + half, int(delta.lt(0).sum())]


def main():
    # 训练卡的 completed 是通用进度计数，真实轮数以日志内连续的 update 为准。
    cards = metadata("studio")
    assert len(cards) == 5 and all(r["status"] == "COMPLETED" for r in cards)
    checks = metadata("train_audit")
    for seed in TRAIN:
        audit = checks[str(seed)]
        assert audit["updates"] == 200 and audit["workers"] == 64 and audit["invalid"] == 0
        assert not audit["settings_differences"]
        assert audit["training_differences"] == {"ablate_peer_wait": True}
    frozen = metadata("frozen")
    assert hashlib.sha256((BASE / "validation.csv").read_bytes()).hexdigest() == frozen["validation"]
    archive = pd.read_csv(ROOT / "scenario_b.csv")
    val = verify("validation", archive, frozen)
    means = val.groupby("method").cost_per_physical_second.mean()
    assert set(means.index) == {f"wait_s{s}_{u}" for s in TRAIN for u in STEPS}
    for name, cost in means.items():
        np.testing.assert_allclose(cost, frozen["means"][name], rtol=1e-12)
    print("Validation by seed, costs at updates", STEPS)
    for s in TRAIN:
        scores = {u: means[f"wait_s{s}_{u}"] for u in STEPS}
        best = min(scores, key=scores.get)
        assert best == frozen["chosen"][str(s)]
        print(s, np.round(list(scores.values()), 6), "chosen", best)
    test = verify("test", archive, frozen)
    assert set(test.method) == {f"wait_s{s}" for s in TRAIN}
    for s in TRAIN:
        u = frozen["chosen"][str(s)]
        path = Path(metadata("test_protocol")["methods"][f"wait_s{s}"]["path"])
        assert path.parent.name == f"train_s{s}"
        assert path.name == ("checkpoint.pt" if u == 200 else f"update-{u:04d}.pt")

    full = archive.loc[archive.suite.eq("unseen_eval") & archive.method.isin([f"hetero_s{s}" for s in TRAIN])]
    assert len(full) == 60 and not full.duplicated(["method", "seed"]).any()
    data = pd.concat([full, test], ignore_index=True)
    assert data.invalid.eq(0).all() and not data.hit_max_steps.any() and data.switch_cost.eq(0).all()
    assert data.time_seconds.eq(600).all() and data.order_seed.eq(17).all()
    data["J"] = data.cost_per_physical_second
    data["W"] = data.waiting_flow_seconds / 600
    data["I"] = data.interruption_flow_seconds / 300
    data["D"] = data.J - data.W - data.I
    # 用独立统计的在传流秒和平均时延复算时延项，避免把时延成本当作平均时延。
    tx = data.delivered_bits / data.mean_effective_rate_bps
    np.testing.assert_allclose(data.D, 10 * tx * data.mean_end_to_end_seconds / 600, rtol=1e-9)
    data["completion_pct"] = 100 * data.completion_rate
    data["Mbps"] = data.delivered_bits / 6e8
    data["delay_ms"] = 1000 * data.mean_end_to_end_seconds
    data["family"] = data.method.str.split("_s").str[0]
    cols = ["J", "W", "I", "D", "completion_pct", "Mbps", "delay_ms", "switches", "isl_starts",
            "pat_starts", "mean_step_wall_ms", "p90_step_wall_ms"]
    assert data.groupby(["family", "seed"]).size().eq(3).all()
    table = data.groupby(["family", "seed"])[cols].mean()
    a, b = table.loc["hetero"], table.loc["wait"]
    diff = a - b
    print("metric, full, masked, full-minus-masked, lower, upper, negative count")
    for col in cols:
        print(col, np.round([a[col].mean(), b[col].mean(), *summarize(diff[col])], 6))
    print("Reduction (%)", -100 * diff.J.mean() / b.J.mean(), stats.ttest_rel(a.J, b.J))
    print("Median, leave-one-trace-out range", diff.J.median(),
          ((diff.J.sum() - diff.J) / 19).agg(["min", "max"]).to_dict())
    wide = data.pivot(index="seed", columns="method", values="J")
    print("Sign test", stats.binomtest(int(diff.J.lt(0).sum()), int(diff.J.ne(0).sum())).pvalue)
    print("Waiting plus interruption share", (diff.W.mean() + diff.I.mean()) / diff.J.mean())
    print("Switch and ISL changes (%)", 100 * (a.switches.mean() / b.switches.mean() - 1),
          100 * (a.isl_starts.mean() / b.isl_starts.mean() - 1))
    seed_means = []
    for s in TRAIN:
        d = wide[f"hetero_s{s}"] - wide[f"wait_s{s}"]
        seed_means.append(d.mean())
        print("Train seed", s, np.round([wide[f"hetero_s{s}"].mean(), wide[f"wait_s{s}"].mean(),
                                       *summarize(d)], 5), "excluding this seed", ((3 * diff.J - d) / 2).mean())
    # 另按训练编号计算三个配对均差，仅用于观察重新训练的不确定性。
    # 此处固定 20 条业务轨迹，不把种子区间与逐轨迹区间当成同一个估计对象。
    print("Across three training seeds, descriptive interval",
          stats.ttest_1samp(seed_means, 0).confidence_interval())
    print("Per-trace cost differences", diff.J.round(4).to_dict())


if __name__ == "__main__":
    main()
