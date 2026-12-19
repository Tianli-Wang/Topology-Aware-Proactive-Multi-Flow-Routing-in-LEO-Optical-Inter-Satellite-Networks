"""生成学习曲线和参数敏感性图，保留旧版归因图函数供历史核查。

所有输入均来自已提交至 latex/evidence/ 的静态聚合记录，完全离线可复现。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT.parent / "figures"
FIG.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
})

BLUE, RUST, GREEN, GRAY, AMBER = "#125475", "#a94721", "#2a7f62", "#52616e", "#b57b1b"


def _rolling_mean(arr_2d: np.ndarray, window: int = 10) -> np.ndarray:
    """用整周期滑动窗口消除每 10 轮环境重置引起的周期性锯齿。"""
    n_seeds, n_steps = arr_2d.shape
    out = np.empty((n_seeds, n_steps), dtype=float)
    csum = np.cumsum(np.pad(arr_2d, ((0, 0), (1, 0)), constant_values=0.0), axis=1)
    for t in range(n_steps):
        lo = max(0, t - window + 1)
        out[:, t] = (csum[:, t + 1] - csum[:, lo]) / float(t + 1 - lo)
    return out


def plot_learning_curves() -> None:
    """绘制训练期 200 轮收敛轨迹（10 轮窗口平滑成本与 Critic 解释方差）。"""
    lc = json.loads((ROOT / "learning_curves.json").read_text(encoding="utf-8"))
    x = np.asarray(lc["updates"], dtype=int)
    styles = [
        ("Hetero-MAPPO", BLUE, "-", 3),
        ("w/o Peer", GREEN, "--", 2),
        ("w/o PeerOpp", RUST, "-.", 2),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.06, 2.30))
    for gname, color, ls, zo in styles:
        raw = _rolling_mean(np.asarray(lc["series"][gname]["raw_cost_per_s"]), window=10)
        ev = _rolling_mean(np.asarray(lc["series"][gname]["explained_variance"]), window=10)
        for ax, mat in zip(axes, [raw, ev]):
            mu = mat.mean(axis=0)
            ax.fill_between(x, mat.min(axis=0), mat.max(axis=0), color=color, alpha=0.14, zorder=zo - 1)
            ax.plot(x, mu, color=color, ls=ls, lw=1.5, label=gname, zorder=zo)

    axes[0].set(
        xlabel="Training update",
        ylabel="10-update avg. rollout cost (/s)",
        xlim=(1, 200),
        ylim=(27, 52),
        xticks=[1, 40, 80, 120, 160, 200],
    )
    axes[0].set_title("Rollout service cost trajectory (3 seeds)", fontsize=8.5)
    axes[0].grid(color="#dde2e5", lw=0.45)

    axes[1].set(
        xlabel="Training update",
        ylabel="Critic explained variance",
        xlim=(1, 200),
        ylim=(0.0, 1.02),
        xticks=[1, 40, 80, 120, 160, 200],
    )
    axes[1].set_title("Value-function fit across reset cycles", fontsize=8.5)
    axes[1].axhline(0.9, color=GRAY, lw=0.6, ls=":")
    axes[1].grid(color="#dde2e5", lw=0.45)

    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.55, w_pad=1.3)
    fig.savefig(FIG / "learning.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_attribution() -> None:
    """绘制 P0 阻塞流秒来源拆解与 P1 反事实切换净收益分组对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.06, 2.38))

    # 左图：P0 在三个代表轨迹（1102/1113/1108）上归因于降速在服大象流 vs 备用预留的等待流秒
    traces = ["1102 (loss)", "1113 (loss)", "1108 (heavy win)"]
    bw_ele = [11.924, 19.821, 23.981]
    hm_ele = [13.887, 20.583, 25.122]
    bw_mbb = [0.004, 0.060, 0.022]
    hm_mbb = [0.090, 0.062, 0.136]
    y = np.arange(len(traces))
    h = 0.32
    axes[0].barh(y - h / 2, bw_ele, height=h, color=GRAY, alpha=0.85, label="BTRDR-BW: throttled elephant")
    axes[0].barh(y + h / 2, hm_ele, height=h, color=BLUE, label="Hetero-MAPPO (s17): throttled elephant")
    axes[0].barh(y - h / 2, bw_mbb, left=bw_ele, height=h, color=AMBER, label="MBB proactive backup (<0.14k s)")
    axes[0].barh(y + h / 2, hm_mbb, left=hm_ele, height=h, color=AMBER)
    axes[0].set(yticks=y, yticklabels=traces, xlabel="Attributed blocking flow-seconds (x1000 s)", xlim=(0, 29))
    axes[0].invert_yaxis()
    axes[0].set_title("P0: >90% blocking sits on throttled large flows", fontsize=8.5)
    axes[0].grid(axis="x", color="#dde2e5", lw=0.45)
    axes[0].legend(frameon=False, loc="lower right", fontsize=6.6)

    # 右图：P1 60s 反事实动作净收益分组（对应 SCENARIO_B_P1.md 表三实测值）
    ctx_labels = [
        "Missed bw-upgrade\n(KEEP, n=9, 0% L-L)",
        "Taken bw-upgrade\n(ROUTE, n=15, 0% L-L)",
        "Expiring handover\n(ROUTE, n=60)",
        "Unthrottled peer relief\n(ROUTE, n=30)",
        "Non-exp. non-upgrade\n(ROUTE, n=47)",
    ]
    gains = [28.605, 12.534, 3.713, 2.340, -0.184]
    colors = [GREEN, BLUE, BLUE, BLUE, RUST]
    yc = np.arange(len(ctx_labels))
    axes[1].axvline(0, color="black", lw=0.6)
    axes[1].barh(yc, gains, height=0.56, color=colors)
    for idx, val in enumerate(gains):
        ha = "left" if val >= 0 else "right"
        dx = 0.5 if val >= 0 else -0.5
        axes[1].text(val + dx, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=7.2)
    axes[1].set(yticks=yc, yticklabels=ctx_labels, xlabel="60-s counterfactual team gain", xlim=(-6, 35))
    axes[1].invert_yaxis()
    axes[1].set_title("P1: Upgrade & peer-relief gains (3-future SNR=0.85)", fontsize=8.5)
    axes[1].grid(axis="x", color="#dde2e5", lw=0.45)

    fig.tight_layout(pad=0.55, w_pad=1.2)
    fig.savefig(FIG / "attribution.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_robustness() -> None:
    """直接读取逐次结果，按流量轨迹绘制配对差值及边际置信区间。"""
    import pandas as pd
    from scipy import stats

    data = pd.read_csv(ROOT / "scenario_b.csv")
    suites = {
        "load_0.7x": "Load ×0.7",
        "load_1.3x": "Load ×1.3",
        "pat_fast_0.5x": "Dwell ×0.5",
        "pat_slow_2.0x": "Dwell ×2",
        "order_multi": "Three orders",
        "delay_measured": "Measured time",
        "delay_per_flow_15ms": "5 + 15 ms/flow",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.38), sharey=True, sharex=True)
    for ax, ref, color in zip(axes, ["BTRDR-BW", "w/o Peer"], [BLUE, RUST]):
        for i, suite in enumerate(suites):
            # 每行包含同一流量、同一顺位的各方法成本，避免依赖源文件行序。
            wide = data[data.suite == suite].pivot(
                index=["seed", "order_seed"], columns="method", values="cost_per_physical_second"
            )
            assert not wide.isna().any().any()
            full = wide[["hetero_s7", "hetero_s17", "hetero_s27"]].mean(axis=1)
            other = (wide["btrdr_bw_greedy"] if ref == "BTRDR-BW"
                     else wide[["wopeer_s7", "wopeer_s17", "wopeer_s27"]].mean(axis=1))
            # 三个顺位共用流量种子，先取迹内均值，再以十条轨迹估计标准误。
            diff = (full - other).groupby(level="seed").mean()
            assert len(diff) == 10
            half = stats.t.ppf(0.975, 9) * stats.sem(diff)
            ax.errorbar(diff.mean(), i, xerr=half, fmt="o", ms=4, capsize=2.5,
                        color=color, lw=1.25)
        ax.axvline(0, color=GRAY, lw=0.85)
        ax.set(yticks=range(len(suites)), yticklabels=list(suites.values()),
               xlim=(-22, 1), ylim=(6.6, -0.6), xticks=[-20, -15, -10, -5, 0],
               xlabel="Paired cost difference (/s)")
        ax.set_title("Hetero-MAPPO minus " + ref, fontsize=8.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde2e5", lw=0.5)
    fig.tight_layout(pad=0.6, w_pad=1.2)
    fig.savefig(FIG / "robustness.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    # 早期四态模型的诊断图仅留作历史记录，本稿只使用六态结果。
    plot_learning_curves()
    plot_robustness()
    print("Generated learning.pdf, robustness.pdf")
