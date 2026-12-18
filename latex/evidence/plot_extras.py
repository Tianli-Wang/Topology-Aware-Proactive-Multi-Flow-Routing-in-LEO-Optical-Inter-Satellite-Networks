"""生成论文新增的三幅矢量分析图（学习曲线、P0/P1 归因拆解、未见种子与参数敏感性）。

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
        ylim=(30, 52),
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
    """绘制全新 20 未见种子、负载缩放、PAT 扫描缩放及多顺位压力测试三联图。"""
    rob = json.loads((ROOT / "robustness_summary.json").read_text(encoding="utf-8"))
    sens = rob["sensitivity"]
    unseen = rob["unseen_20"]

    fig, axes = plt.subplots(1, 3, figsize=(7.06, 2.35))
    methods = [
        ("Hetero-MAPPO", BLUE, "-o"),
        ("w/o Peer", GREEN, "--^"),
        ("BTRDR-BW", RUST, "-.s"),
        ("BTRDR-Rand", GRAY, ":d"),
    ]

    # Panel A: Traffic load scaling (0.7x, 1.0x unseen, 1.3x)
    x_load = [0.7, 1.0, 1.3]
    for name, color, fmt in methods:
        ys = [sens["load_0.7x"][name]["mean"], unseen[name]["mean"], sens["load_1.3x"][name]["mean"]]
        axes[0].plot(x_load, ys, fmt, color=color, lw=1.3, ms=3.5, label=name)
    axes[0].set(xticks=x_load, xticklabels=["0.7x", "1.0x*", "1.3x"], xlabel="Traffic load scale", ylabel="Mean service cost (/s)")
    axes[0].set_title("A) Load stress (2101-2110)", fontsize=8.3)
    axes[0].grid(color="#dde2e5", lw=0.45)

    # Panel B: FOU-PAT dwell scaling (0.5x, 1.0x unseen, 2.0x)
    x_pat = [0, 1, 2]
    for name, color, fmt in methods:
        ys = [sens["pat_fast_0.5x"][name]["mean"], unseen[name]["mean"], sens["pat_slow_2.0x"][name]["mean"]]
        axes[1].plot(x_pat, ys, fmt, color=color, lw=1.3, ms=3.5, label=name)
    axes[1].set(xticks=x_pat, xticklabels=["0.5x", "1.0x*", "2.0x"], xlabel="FOU-PAT dwell scale")
    axes[1].set_title("B) Acquisition speed (2101-2110)", fontsize=8.3)
    axes[1].grid(color="#dde2e5", lw=0.45)

    # Panel C: Unseen 20 seeds (2101-2120) 4 bars & Multi-order (30 pairs) 3 bars
    bar_labels = ["Unseen 20\n(2101-2120)", "Multi-order\n(17/29/43)"]
    w = 0.19
    u_bars = [
        (-1.5, BLUE, unseen["Hetero-MAPPO"]["mean"], None),
        (-0.5, GREEN, unseen["w/o Peer"]["mean"], None),
        (+0.5, AMBER, unseen["w/o PeerOpp"]["mean"], "w/o PeerOpp"),
        (+1.5, RUST, unseen["BTRDR-BW"]["mean"], None),
    ]
    for off, color, val, lbl in u_bars:
        px = 0.0 + off * w
        axes[2].bar([px], [val], width=w * 0.92, color=color, label=lbl)
        axes[2].text(px, val + 0.9, f"{val:.1f}", ha="center", va="bottom", fontsize=6.2)
    m_bars = [
        (-1.0, BLUE, sens["order_multi"]["Hetero-MAPPO"]["mean"]),
        (0.0, GREEN, sens["order_multi"]["w/o Peer"]["mean"]),
        (+1.0, RUST, sens["order_multi"]["BTRDR-BW"]["mean"]),
    ]
    for off, color, val in m_bars:
        px = 1.0 + off * w
        axes[2].bar([px], [val], width=w * 0.92, color=color)
        axes[2].text(px, val + 0.9, f"{val:.1f}", ha="center", va="bottom", fontsize=6.2)
    axes[2].set(xticks=[0.0, 1.0], xticklabels=bar_labels, ylim=(0, 72))
    axes[2].set_title("C) Unseen & order robustness", fontsize=8.3)
    axes[2].grid(axis="y", color="#dde2e5", lw=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    handles.extend(h2)
    labels.extend(l2)
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=7.4)
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.19, top=0.77, wspace=0.25)
    fig.savefig(FIG / "robustness.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    plot_learning_curves()
    plot_attribution()
    plot_robustness()
    print("Generated learning.pdf, attribution.pdf, robustness.pdf")
