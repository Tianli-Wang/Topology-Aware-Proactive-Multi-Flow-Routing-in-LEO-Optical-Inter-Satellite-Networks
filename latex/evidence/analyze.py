"""从逐轨迹记录复算正文数字和矢量图。只做离线统计，不启动仿真。"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
FIG = ROOT.parent / "figures"
FIG.mkdir(exist_ok=True)
data = pd.read_csv(ROOT / "episodes.csv")
# 以业务轨迹为配对单元。不能把同一轨迹的两个训练种子当成独立的两次实验。
assert (data.time_seconds == 600).all() and (data.invalid == 0).all()
assert not data.hit_max_steps.any() and (data.order_seed == 17).all()
assert data.actual_arrivals_sha256.notna().all()
assert (data.groupby(["scenario", "seed"]).actual_arrivals_sha256.nunique() == 1).all()
assert (data.groupby(["scenario", "seed"]).arrivals.nunique() == 1).all()
assert np.allclose(data.completion_rate, data.completions / data.arrivals)
assert np.allclose(data.proactive_timely_ready_rate, data.handover_timely_ready /
                   (data.handover_timely_ready + data.handover_missed_expiry))
assert (data.pat_starts == data.isl_starts + data.gsl_starts).all()

# 分项都是每物理秒的成本。延迟项由无塑形总成本扣除等待和加权中断得到。
data["J"] = data.cost_per_physical_second
data["W"] = data.waiting_flow_seconds / data.time_seconds
data["I"] = 2 * data.interruption_flow_seconds / data.time_seconds
data["L"] = data.J - data.W - data.I
data["C"] = 100 * data.completion_rate
data["H"] = 100 * data.proactive_timely_ready_rate
data["D"] = data.mean_end_to_end_seconds * 1000
data["R"] = data.mean_effective_rate_bps / 1e6
data["G"] = data.delivered_bits / data.time_seconds / 1e6
cols = "J W I L C H D R G switches pat_starts isl_starts mean_step_wall_ms".split()
M, P, BW, RAND = "Hetero-MAPPO", "w/o Peer", "BTRDR-BW", "BTRDR-Rand"


def runs(scene, method, train=None, batch=None):
    """先检查每个训练版本的轨迹是否完整，再逐轨迹取训练种子均值。"""
    sub = data[(data.scenario == scene) & (data.method == method)]
    if train is not None:
        sub = sub[sub.training_seed == str(train)]
    if batch is not None:
        sub = sub[sub.A_batch == str(batch)]
    for _, frame in sub.groupby(["training_seed", "A_batch"]):
        assert sorted(frame.seed) == list(range(1101, 1121))
    if scene == "B" and method in (M, P) and train is None:
        assert set(sub.training_seed) == {"7", "17"} and len(sub) == 40
    x = sub.groupby("seed")[cols].mean()
    assert len(x) == 20
    return x


def pair(label, a, b):
    """双侧配对 t 检验及边际区间；另报符号检验以检查胜负方向。"""
    d = a.J - b.J
    t, p = stats.ttest_1samp(d, 0)
    lo, hi = stats.t.interval(.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    wins = int((d < 0).sum())
    sign = stats.binomtest(wins, int((d != 0).sum())).pvalue
    print(f"{label}: diff={d.mean():.4f} median={d.median():.3f} CI [{lo:.3f},{hi:.3f}] "
          f"t={t:.3f} p={p:.6g} wins={wins} sign={sign:.4f}")
    # 逐个去掉一条轨迹，评估极端结果是否主导配对均值。
    loo = (d.sum() - d) / (len(d) - 1)
    print(f"Leave one out [{loo.min():.3f},{loo.max():.3f}]")
    return p


for key, frame in data.groupby(["scenario", "method", "training_seed", "A_batch"]):
    print(key, *[f"{v:.3f}" for v in frame[cols].mean()], f"SD={frame.J.std():.3f}")
# 按原始评测口径先统计每条轨迹中已经完成的两类业务，再对轨迹和训练种子等权平均。
for name in (M, P, BW):
    times = data[(data.scenario == "B") & (data.method == name)]
    print(name, times[["mice_mean_completion_seconds", "elephant_mean_completion_seconds"]].mean())
for name in (M, P):
    x = runs("B", name)
    print(name, x.mean().round(4).to_dict(), "SD", x.J.std())
full, peer, bw, rand = [runs("B", name) for name in (M, P, BW, RAND)]
for seed in (7, 17):
    trial = runs("B", M, seed)
    pair(f"B {seed} vs BW", trial, bw)
    pair(f"B {seed} vs ablation", trial, runs("B", P, seed))
# 论文聚焦两组比较，按 Holm 顺序校正。后续其他对照仅作描述性分析。
pvals = np.array([pair("B vs BW", full, bw), pair("B vs ablation", full, peer)])
order = np.argsort(pvals)
print("Holm", np.maximum.accumulate(pvals[order] * [2, 1])[np.argsort(order)])
pair("B vs Rand", full, rand)
pair("B ablation vs BW", peer, bw)
for name in ("w/o PeerOpp", P, RAND):
    pair("A matched vs " + name, runs("A", M, 7, 2), runs("A", name))
pair("A earlier vs Rand", runs("A", M, 7, 1), runs("A", RAND))
pair("A mean vs Rand", runs("A", M, batch=2), runs("A", RAND))
print("A mean", runs("A", M, batch=2).mean().round(4).to_dict())
print("B minus BW", (full - bw).mean().round(5).to_dict())

# 两幅图均直接从同一组原始记录构建，保持统一字号和可嵌入字体。
mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55})
blue, rust, gray = "#125475", "#a94721", "#52616e"
fig, axes = plt.subplots(1, 2, figsize=(7.06, 2.34), sharey=True)
for ax, name, ref in zip(axes, [BW, P], [bw, peer]):
    # 横坐标按原始业务种子排列，线段连接同一业务轨迹的两个训练结果。
    x = np.arange(1, 21)
    d7 = runs("B", M, 7).J - (ref if name == BW else runs("B", name, 7)).J
    d17 = runs("B", M, 17).J - (ref if name == BW else runs("B", name, 17)).J
    ax.axhline(0, color="#192f40", lw=.8)
    ax.vlines(x, d7, d17, color="#919ca6", lw=.8)
    ax.scatter(x, d7, s=13, color=blue, label="Seed 7", zorder=3)
    ax.scatter(x, d17, s=17, edgecolors=rust, facecolors="white", marker="^", label="Seed 17", zorder=3)
    ax.scatter(x, (d7+d17)/2, s=10, color="black", marker="D", label="Mean", zorder=4)
    ax.set(xticks=[1,5,10,15,20], xlabel="Traffic seed minus 1100", xlim=(.2,20.8))
    ax.set_title("Hetero-MAPPO minus " + name, fontsize=8.5)
    ax.grid(axis="y", color="#dde2e5", lw=.4)
axes[0].set_ylabel("Paired cost difference (/s)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.subplots_adjust(left=.093, right=.991, bottom=.22, top=.76, wspace=.11)
fig.savefig(FIG / "paired.pdf", metadata={"CreationDate": None})
plt.close(fig)

# 固定轨迹重计价，绝不将额外代价当作重新训练后观测到的性能。
fig, ax = plt.subplots(figsize=(3.46, 2.17))
for name, ref, color, style in [(BW, bw, blue, "-"), (P, peer, rust, "--")]:
    gap, ds, di = (full - ref).mean()[["J","switches","isl_starts"]]
    print("Price", name, gap, ds, di, -600*gap/ds, -600*gap/di)
    price = np.linspace(0, -600*gap/ds, 200)
    ax.plot(price, (-600*gap-price*ds)/di, style, color=color, label="vs. " + name, lw=1.5)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.set_xlabel("Cost per switch")
ax.set_ylabel("Cost per ISL start")
ax.legend(frameon=False, loc="upper right")
ax.grid(color="#d6dfe4", lw=.45)
fig.tight_layout(pad=.45)
fig.savefig(FIG / "prices.pdf", metadata={"CreationDate": None})
plt.close(fig)
