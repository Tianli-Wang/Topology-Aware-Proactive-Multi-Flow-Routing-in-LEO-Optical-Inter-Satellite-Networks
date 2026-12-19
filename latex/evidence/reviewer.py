"""复核 IEEE 英文稿中的留出结果、训练种子敏感性和固定轨迹重计价。

只读归档 CSV。所有差值先按同一业务到达轨迹配对，学习策略先在轨迹内
平均训练种子。本脚本从不加载仿真环境、运行策略、筛选检查点或拟合价格。
"""

import json
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
BW = "btrdr_bw_greedy"
# 只把冻结后的测试数据拼入留出表。四个阈值的验证记录不能进入配对统计。
UPGRADE = "btrdr_bw_greedy_t2"
TRAINED = ("hetero", "wopeer", "wopeeropp", "woshare", "woport")
TRAIN_SEEDS = (7, 17, 27)
RULES = ("reactive_sp", "btrdr_reactive", "btrdr_rand", BW)
HORIZON = 600
METRICS = ["J", "W", "I", "D", "complete", "Mbit_s", "ms", "switches", "isl_starts",
           "tx_time", "unfinished", "mice_mean_completion_seconds", "elephant_mean_completion_seconds",
           "proactive_timely_ready_rate", "pat_starts"]


def load_data():
    """确认原四个规则、补充的一组设置和 5×3 个冻结策略覆盖同一批 20 条轨迹。"""
    raw = pd.read_csv(BASE / "scenario_b.csv")
    rows = raw.loc[raw.suite.eq("unseen_eval")].copy()
    extra = pd.read_csv(BASE / "upgrade" / "test.csv")
    assert set(extra.method) == {UPGRADE} and UPGRADE not in set(rows.method)
    # 将与旧数据同名的原始列对齐，保持旧 CSV 不变。新增计数由 upgrade_analysis 复核。
    rows = pd.concat([rows, extra.assign(suite="upgrade")[rows.columns]], ignore_index=True)
    expected = {UPGRADE, *RULES} | {f"{name}_s{s}" for name in TRAINED for s in TRAIN_SEEDS}
    assert set(rows.method) == expected and set(rows.seed) == set(range(2101, 2121))
    assert len(rows) == 20 * len(expected) and not rows.duplicated(["seed", "method"]).any()
    assert rows.order_seed.eq(17).all() and rows.time_seconds.eq(HORIZON).all()
    assert rows.invalid.eq(0).all() and not rows.hit_max_steps.any()
    assert rows.switch_cost.eq(0).all()
    assert rows.actual_arrivals_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert rows.groupby("seed").actual_arrivals_sha256.nunique().eq(1).all()
    assert rows.actual_arrivals_sha256.nunique() == 20

    # 名义留出集没有附加重配费。按式 (14)–(15) 的权重反推累计时延项，
    # 与按传输时间加权的平均时延（毫秒）分列。完成率改用百分点表示差值。
    rows["J"] = rows.cost_per_physical_second
    rows["W"] = rows.waiting_flow_seconds / HORIZON
    rows["I"] = 2 * rows.interruption_flow_seconds / HORIZON
    rows["D"] = rows.J - rows.W - rows.I
    rows["complete"] = rows.completion_rate * 100
    rows["Mbit_s"] = rows.delivered_bits / HORIZON / 1e6
    rows["ms"] = rows.mean_end_to_end_seconds * 1e3
    # 从两套统计量独立恢复传输流秒并交叉核验。不能先把不同轨迹的比值取平均
    # 再反推传输总时长。每条流在每个物理瞬间恰属于等待、中断、在传之一。
    rows["tx_time"] = rows.delivered_bits / rows.mean_effective_rate_bps
    tx_from_delay = HORIZON * rows.D * 0.010 / (0.1 * rows.mean_end_to_end_seconds)
    np.testing.assert_allclose(rows.tx_time, tx_from_delay, rtol=1e-10, atol=1e-7)
    rows["unfinished"] = (rows.waiting_flow_seconds + rows.interruption_flow_seconds
                          + rows.tx_time) / HORIZON
    assert np.isfinite(rows[METRICS]).all().all() and rows.D.ge(0).all()
    rows["family"] = rows.method.str.replace(r"_s\d+$", "", regex=True)
    return rows, rows.groupby(["family", "seed"])[METRICS].mean().sort_index()


def paired(delta):
    """只在不同到达轨迹之间估计标准误，返回未校正双侧 95% 区间与严格胜数。"""
    assert len(delta) == 20 and np.isfinite(delta).all()
    half = stats.t.ppf(0.975, len(delta) - 1) * delta.sem()
    return delta.mean(), delta.mean() - half, delta.mean() + half, int(delta.lt(0).sum())


def summarize(rows, table):
    """输出全体对照的均值、差值及不含早期曾退化的种子 7 的事后敏感性分析。"""
    full = table.loc["hetero"]
    print("Trace means, paired difference (full - reference), marginal 95% CI, wins")
    for ref in (*RULES, UPGRADE, "wopeeropp", "wopeer", "woshare", "woport", "hetero"):
        other = table.loc[ref]
        print(ref, " ".join(f"{x:.5f}" for x in other.mean()),
              np.round(paired(full.J - other.J), 5), "SD", round(other.J.std(), 4))
    # 每条轨迹事后挑一条整体表现最好的规则，给出仅限“整条轨迹选一个规则”的
    # 乐观参照。它不能在同一条轨迹的不同决策中切换规则，更不是全局最优调度。
    heuristic = table.J.unstack("family")[list(RULES)]
    best = heuristic.min(axis=1)
    print("Best of the original four rules in hindsight", heuristic.idxmin(axis=1).value_counts().to_dict(),
          best.mean(), (best - full.J).min(), (best - full.J).mean())
    print("Per-component paired differences vs BTRDR-BW")
    delta = full - table.loc[BW]
    for metric in METRICS:
        print(metric, np.round(paired(delta[metric]), 6))
    assert (delta[["W", "I", "D"]].mean() < 0).all()
    print("Strict improvement in all three components by trace",
          (delta[["W", "I", "D"]] < 0).all(axis=1).sum())
    print("Traces with increased aggregate delay", list(delta.index[delta.D > 0]))

    # 对应编号用于描述同一训练协议下的差异。不把 3×20 或交叉比较的 9 组
    # 当成独立样本。交叉配对取均值的极值，也可检验结果是否依赖配对方法。
    wide = rows.pivot(index="seed", columns="method", values="J")
    for ref in (BW, UPGRADE, "wopeer", "wopeeropp", "woshare", "woport"):
        contrasts = {}
        for s in TRAIN_SEEDS:
            second = ref if ref in (BW, UPGRADE) else f"{ref}_s{s}"
            contrasts[s] = wide[f"hetero_s{s}"] - wide[second]
            print(ref, s, np.round(paired(contrasts[s]), 6))
        print(ref, "without 7", np.round(paired((contrasts[17] + contrasts[27]) / 2), 6))
        if ref not in (BW, UPGRADE):
            gaps = [(wide[f"{ref}_s{i}"] - wide[f"hetero_s{j}"]).mean()
                    for i in TRAIN_SEEDS for j in TRAIN_SEEDS]
            print(ref, "range of nine cost savings", np.round([min(gaps), max(gaps)], 6))
    # 无分布形状假设的敏感性检查。三项主比较各自作双侧精确符号检验。
    # 单独完整校正与正文的配对 t 检验分开，平局从符号检验分母中去掉。
    for ref in (BW, "wopeer", "wopeeropp"):
        d = full.J - table.loc[ref].J
        test = stats.binomtest(int((d < 0).sum()), n=int((d != 0).sum()))
        print(ref, "two-sided sign test, Bonferroni", min(1.0, 3 * test.pvalue))


def check_manuscript(rows, table):
    """将主稿中表 VI、表 VII 的每个数字及成本分解、重计价公式 与归档重新计算的值逐项比较。

    允许的误差完全由正文各个数值的显示位数决定。例如表中 3 位小数允许
    半个末位的舍入误差。将 LaTeX 行按行名配对，防止删行、重复或错贴列。
    """
    tex = (BASE.parent / "sections" / "results.tex").read_text(encoding="utf-8")
    names = {
        "Reactive-SP": "reactive_sp", "BTRDR-Reactive": "btrdr_reactive",
        "BTRDR-Rand": "btrdr_rand", "BTRDR-BW": BW, r"BTRDR-BW$^\dagger$": UPGRADE, r"\ours{}": "hetero",
        "w/o Peer": "wopeer", "w/o PeerOpp": "wopeeropp",
        "No sharing messages": "woshare", "No conflict messages": "woport",
    }
    wide = rows.pivot(index="seed", columns="method", values="J")
    full = table.loc["hetero"]
    checked = 0

    def compare(label, raw, calculated):
        nonlocal checked
        values = re.findall(r"[+-]?\d+(?:\.\d+)?", raw)
        assert len(values) == len(calculated), (label, values, calculated)
        for number, expected in zip(values, calculated):
            digits = len(number.partition(".")[2])
            tolerance = 0.5 * 10 ** (-digits) + 1e-10
            assert abs(float(number) - expected) <= tolerance, (label, number, expected)
            checked += 1

    for key in ("held", "stats"):
        block = tex.split(r"\label{tab:" + key + "}", 1)[1].split(r"\bottomrule", 1)[0]
        expected_rows = set(names.values()) if key == "held" else {BW, UPGRADE, *TRAINED[1:]}
        seen = set()
        for line in block.splitlines():
            label, sep, raw = line.partition(" & ")
            if not sep or label not in names:
                continue
            name = names[label]
            assert name not in seen
            seen.add(name)
            if key == "held":
                other = table.loc[name]
                # 成本四列、完成率、吞吐量、平均时延、切换次数、星间启动次数。
                values = list(other[METRICS[:9]].mean())
                if name != "hetero":
                    values.extend(paired(full.J - other.J))
            else:
                values = []
                for seed in TRAIN_SEEDS:
                    ref = name if name in (BW, UPGRADE) else f"{name}_s{seed}"
                    diff = wide[f"hetero_s{seed}"] - wide[ref]
                    values.extend([diff.mean(), int((diff < 0).sum())])
            compare((key, name), raw, values)
        assert seen == expected_rows, (key, seen ^ expected_rows)

    # 分解式的三个分量用下括号标注。先去掉括号再解析符号，防止负号丢失。
    decomposition = tex.split(r"\label{eq:delta}", 1)[0].rsplit(r"\begin{equation}", 1)[1]
    decomposition = decomposition.replace(r"\underbrace{", "")
    mean = (full - table.loc[UPGRADE]).mean()
    compare("delta", decomposition, [mean.W, mean.I, mean.D, mean.J])
    prices = tex.split(r"\label{eq:prices}", 1)[0].rsplit(r"\begin{equation}", 1)[1]
    compare("prices", prices, [mean.J, mean.switches, mean.isl_starts, HORIZON])
    print("Verified manuscript numbers in Tables VI-VII and cost/price equations:", checked)


def inspect_residuals():
    """逐段检查固定输入下的评分响应，避免仅凭图上少量采样点断言单调。

    以 t = log(1 + 额外等待秒数) 为自变量。LeakyReLU 隐层每个神经元在
    这条直线上至多过零一次。收集全部折点后，残差在每个开区间内严格为
    仿射函数，可求得其斜率、根和与参考路径的相对赔率，不需要重新拟合。
    """
    models = json.loads((BASE / "heads.json").read_text(encoding="utf-8"))
    for seed in TRAIN_SEEDS:
        model = models[f"full_s{seed}"]
        w, u, v = [np.asarray(model[k]) for k in
                   ("linear.weight", "mlp.0.weight", "mlp.2.weight")]
        assert w.shape == (1, 13) and u.shape == (16, 13) and v.shape == (1, 16)

        def score(features):
            # 同一检查点，基础特征只开启第 8 维的满速比值，不引入图网络。
            hidden = u @ features
            return (w @ features + v @ np.maximum(hidden, 0.1 * hidden)).item()

        baseline = np.eye(13)[8]
        for column in (1, 0):
            start = baseline.copy()
            if column == 1:
                start[2], start[4] = 0.5, 1.0  # 同伴两条可行路径中一条受阻
            else:
                start[7] = np.log(2.0)  # 若释放原资源，可帮助一名同伴

            def difference(t):
                return score(start + t * np.eye(13)[column]) - score(baseline)

            # 同时检查每个分段的解析斜率与相邻端点差商，零权重不参与求根。
            direction = u[:, column]
            use = direction != 0
            knots = -(u @ start)[use] / direction[use]
            limit = np.log1p(8.0)
            t = np.unique(np.r_[0, knots[(knots > 0) & (knots < limit)], limit])
            y = np.array([difference(x) for x in t])
            slopes = []
            roots = []
            for i, (a, b) in enumerate(zip(t, t[1:])):
                midpoint = u @ start + (a + b) * 0.5 * direction
                slope = w[0, column] + (v @ (direction * np.where(midpoint > 0, 1, 0.1))).item()
                assert slope < 0, "该检查点在此构造输入下不再严格递减，请同步修改正文。"
                slopes.append(slope)
                if y[i] >= 0 >= y[i + 1]:
                    roots.append(np.expm1(a - y[i] / slope))
            np.testing.assert_allclose(slopes, np.diff(y) / np.diff(t), atol=1e-10)
            print("Training seed, feature, segments, slope range, roots (s), scores at 0/1/4/8 s",
                  seed, column, len(slopes), np.round([min(slopes), max(slopes)], 6),
                  np.round(roots, 6), np.round([difference(np.log1p(d)) for d in (0, 1, 4, 8)], 6))


def plot_pairs(rows):
    """对同一组三个训练策略，在两种规则设置下画配对成本差。每条业务轨迹只算一次均值。"""
    wide = rows.pivot(index="seed", columns="method", values="J")
    trained = wide[[f"hetero_s{k}" for k in TRAIN_SEEDS]].to_numpy()
    # 左右面板使用相同的横坐标和纵坐标，避免独立缩放夸大收益变化。
    x = np.arange(1, 21)
    assert np.array_equal(wide.index, x + 2100)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65}):
        fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.57), sharey=True)
        for ax, ref, title in zip(axes, (BW, UPGRADE),
                                  ("(a)  5-s expiry trigger", "(b)  Early upgrades allowed")):
            diff = trained - wide[ref].to_numpy()[:, None]
            assert diff.shape == (20, 3) and diff.min() > -25 and diff.max() < 15
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dbe1e5", linewidth=0.4)
            ax.axhline(0, color="#374957", lw=0.8)
            ax.vlines(x, diff.min(axis=1), diff.max(axis=1), color="#98a8b3", lw=0.95)
            # 轻微横移单个种子的符号，保留方形、三角和圆形以兼顾灰度打印。
            for i, (marker, color) in enumerate(zip(("o", "^", "s"), ("#206290", "#b24a19", "#22755c"))):
                ax.scatter(x + 0.16 * (i - 1), diff[:, i], s=10.5, marker=marker, edgecolors=color,
                           facecolors="white", linewidths=0.78, label=f"Seed {TRAIN_SEEDS[i]}", zorder=3)
            ax.scatter(x, diff.mean(axis=1), s=12.5, marker="D", color="#151e26", linewidths=0.23,
                       edgecolors="white", label="Mean", zorder=4)
            ax.set(xlim=(0.3, 20.7), ylim=(-25, 15), xticks=[1, 4, 8, 12, 16, 20],
                   xticklabels=["2101", "2104", "2108", "2112", "2116", "2120"],
                   yticks=[-20, -10, 0, 10], xlabel="Traffic seed")
            ax.set_title(title, fontsize=8.5, pad=5)
            ax.tick_params(width=0.6, length=2.3, labelsize=7.3)
        axes[0].set_ylabel("Cost difference per second")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
                   handlelength=1.0, handletextpad=0.3, columnspacing=1.65)
        fig.subplots_adjust(left=0.092, right=0.976, top=0.765, bottom=0.19, wspace=0.10)
        fig.savefig(BASE.parent / "figures" / "upgrade_pairs.pdf",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def repricing(table):
    """图中每条直线对应一个固定轨迹的成本相等边界，保留均值和逐条约束的区别。"""
    for ref in (BW, UPGRADE, "wopeer", "wopeeropp", "woport", "woshare"):
        delta = table.loc["hetero"] - table.loc[ref]
        print(ref, "changes J/switches/starts", delta[["J", "switches", "isl_starts"]].mean().to_list(),
              "strictly lower on all three", (delta[["J", "switches", "isl_starts"]] < 0).all(axis=1).sum())
    delta = table.loc["hetero"] - table.loc[BW]
    savings = -HORIZON * delta.J.to_numpy()
    switches = delta.switches.to_numpy()
    starts = delta.isl_starts.to_numpy()
    # 若新数据中某个增量变号，不能继续沿用“直线下方更优”的解释。
    assert np.all(savings > 0) and np.all(switches > 0) and np.all(starts > 0)
    for label, events in (("switch", switches), ("start", starts)):
        print(label, "intercepts: ratio of sums, minimum trace ratio",
              savings.sum() / events.sum(), np.min(savings / events))

    # 加入每个横轴截距，保证填色恰好停在首条轨迹的零点。各轨迹的下包络
    # 是全胜条件的边界。平均成本边界取总节省除以总增量，不能对截距取均值。
    xmax = 1.12 * savings.sum() / switches.sum()
    ymax = 1.25 * savings.sum() / starts.sum()
    x = np.unique(np.r_[np.linspace(0, xmax, 1201), savings / switches])
    lines = (savings[:, None] - switches[:, None] * x) / starts[:, None]
    mean = (savings.sum() - switches.sum() * x) / starts.sum()
    # 新设置有五条轨迹在零计价下已落后，且两类事件增量处处为正。
    # 因此只画它的均值线，逐条曲线和包络仅对应原规则。
    extra = table.loc["hetero"] - table.loc[UPGRADE]
    assert extra.switches.gt(0).all() and extra.isl_starts.gt(0).all() and extra.J.gt(0).sum() == 5
    new_mean = (-HORIZON * extra.J.mean() - x * extra.switches.mean()) / extra.isl_starts.mean()
    lower = lines.min(axis=0)
    assert np.all(lower <= mean + 1e-9)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65}):
        fig, ax = plt.subplots(figsize=(3.45, 2.32))
        ax.fill_between(x, 0, np.maximum(lower, 0), color="#f8e4d6", zorder=0)
        grey = ax.plot(x, lines.T, color="#a2b2bc", lw=0.55, zorder=1)[0]
        navy, = ax.plot(x, mean, color="#164969", lw=1.8, zorder=2)
        rust, = ax.plot(x, lower, "--", color="#a23f19", lw=1.5, zorder=3)
        early, = ax.plot(x, new_mean, "-.", color="#006a54", lw=1.7, zorder=4)
        ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel="Charge per switch request",
               ylabel="Charge per ISL start", xticks=np.arange(0, 41, 10), yticks=np.arange(0, 31, 5))
        ax.tick_params(width=0.6, length=2.8)
        ax.legend([grey, navy, rust, early], ["Original, one trace", "Original, mean",
                                            "Original, all traces", "Early upgrades, mean"],
                  loc="upper right", framealpha=0.97, edgecolor="none", fontsize=7, handlelength=2.1)
        fig.tight_layout(pad=0.35)
        # 关闭 PDF 自动时间戳，重复复算时不因生成日期变化形成虚假的二进制差异。
        fig.savefig(BASE.parent / "figures" / "held_prices.pdf",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    records, means = load_data()
    summarize(records, means)
    check_manuscript(records, means)
    inspect_residuals()
    plot_pairs(records)
    repricing(means)
