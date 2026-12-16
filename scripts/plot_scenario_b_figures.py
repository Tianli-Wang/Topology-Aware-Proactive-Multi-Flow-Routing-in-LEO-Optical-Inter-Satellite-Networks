"""生成场景 B（局部热点突发走廊 + 异构瓶颈带宽 + 大小象混流）论文级高清图表。

严格遵循项目固定命名规范（`AGENTS.md`）与 `hetbw-b-w3-eval-1216`（20 盲测种子 `1101–1120`、600s 闭环）
及第 160 轮入选检查点权重实测数据，生成两张矢量 `.svg` 与 `300 dpi` `.png` 配图至 `docs/figures/`：
1. `scenario-b-cost-decomposition.{svg,png}`：7 种方法成本分项堆叠对比图（含总成本误差棒、及时率与显著性检验标注）；
2. `scenario-b-peer-ablation-weights.{svg,png}`：双联机理图——左图为 20 种子逐种子配对净收益柱图，
   右图为第 160 轮 12 维同伴机会成本线性权重剖析对照图（验证 `w/o Peer` 同伴列严格零泄漏）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# 统一配置清晰的中英文字体回退栈与学术排版样式
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "svg.fonttype": "path",
    }
)


def plot_cost_decomposition(out_dir: Path) -> None:
    """绘制场景 B 20 种子全量盲测成本分项堆叠对照图。"""
    # 数据严格取自 `eval_w3/hetbw_eval_report.json`（20 盲测种子 1101–1120，600s 闭环）
    methods = [
        "Reactive-SP",
        "BTRDR-Reactive",
        "BTRDR-Rand",
        "Hetero-MAPPO\n(Zero-Shot)",
        "w/o Peer",
        "BTRDR-BW",
        "Hetero-MAPPO",
    ]
    wait = np.array([23.649, 33.908, 33.963, 33.343, 29.105, 28.730, 26.610])
    intr2 = np.array([24.484, 14.128, 12.201, 9.645, 9.887, 10.073, 8.405])
    lat = np.array([22.351, 22.697, 22.968, 23.478, 22.374, 22.462, 22.869])
    # 报告口径总成本（与 `hetbw_eval_report.json` 保持一位都不差的精确一致）
    tot = np.array([70.484, 70.733, 69.132, 66.466, 61.365, 61.265, 57.883])
    std = np.array([9.075, 10.525, 9.937, 8.389, 9.211, 8.911, 8.477])
    timely = [0.0, 0.0, 60.7, 35.2, 49.6, 62.2, 70.3]
    comp = [84.53, 82.69, 82.95, 83.86, 84.71, 84.89, 85.66]

    x = np.arange(len(methods))
    width = 0.56

    fig, ax = plt.subplots(figsize=(12.0, 6.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    # 仅堆叠三项正交物理成本：传播转发底板 + 接入等待 + 2×断链中断
    c_lat = "#94A3B8"
    c_wait = "#2563EB"
    c_intr = "#EA580C"

    ax.bar(x, lat, width, label="光速与转发底板 $J_{\\rm lat}$ (s$^{-1}$)", color=c_lat, edgecolor="white", linewidth=0.8)
    ax.bar(
        x,
        wait,
        width,
        bottom=lat,
        label="排队接入等待 Wait (s$^{-1}$)",
        color=c_wait,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.bar(
        x,
        intr2,
        width,
        bottom=lat + wait,
        label="2×断链中断惩罚 2×Intr (s$^{-1}$)",
        color=c_intr,
        edgecolor="white",
        linewidth=0.8,
    )

    # 仅在最右侧主方法柱体四周绘制高亮外框，突显视觉焦点
    ax.bar(
        [x[-1]],
        [tot[-1]],
        width + 0.04,
        fill=False,
        edgecolor="#0F766E",
        linewidth=2.3,
        zorder=5,
    )

    # 绘制跨 20 个随机种子标准差误差棒
    ax.errorbar(
        x,
        tot,
        yerr=std,
        fmt="none",
        ecolor="#334155",
        elinewidth=1.1,
        capsize=4,
        alpha=0.65,
        zorder=4,
    )

    # 柱顶分层排布：下方为两行服务指标徽标，上方为加粗总成本，避免重叠
    for idx in range(len(methods)):
        is_best = idx == len(methods) - 1
        y_top = tot[idx] + std[idx] + 1.2
        ax.text(
            x[idx],
            y_top,
            f"Timely {timely[idx]:.1f}%\nComp {comp[idx]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            linespacing=1.15,
            color="#0F766E" if is_best else "#475569",
        )
        ax.text(
            x[idx],
            y_top + 6.4,
            f"{tot[idx]:.3f}",
            ha="center",
            va="bottom",
            fontsize=10.6 if is_best else 9.7,
            fontweight="bold" if is_best else "semibold",
            color="#0F766E" if is_best else "#0F172A",
        )

    # 在内部堆叠段标出各分项数值
    for idx in range(len(methods)):
        ax.text(x[idx], lat[idx] * 0.5, f"{lat[idx]:.1f}", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
        ax.text(x[idx], lat[idx] + wait[idx] * 0.5, f"{wait[idx]:.1f}", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        ax.text(x[idx], lat[idx] + wait[idx] + intr2[idx] * 0.5, f"{intr2[idx]:.1f}", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")

    # 显著性检验标注框（置于右上方高位空白区域，与柱顶保持充裕间距）
    summary_box = (
        "配对 t 检验（20 盲测种子 1101–1120）：\n"
        "• Hetero-MAPPO vs BTRDR-BW：  -3.382 /s (-5.52%, 18–2 胜, t = -5.03)\n"
        "• Hetero-MAPPO vs w/o Peer：  -3.482 /s (-5.67%, 17–3 胜, t = -4.38)\n"
        "• Hetero-MAPPO vs BTRDR-Rand：-11.249 /s (-16.27%, 20–0 胜, t = -11.47)"
    )
    ax.text(
        0.99,
        0.98,
        summary_box,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="white", edgecolor="#0F766E", linewidth=1.2, alpha=0.96),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9.5, fontweight="semibold")
    ax.set_ylabel("系统平均物理成本率 (s$^{-1}$, 越低越好)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(
        "场景 B（热点突发走廊 + 异构瓶颈带宽）20 种子盲测成本分项对比",
        fontsize=12.8,
        fontweight="bold",
        pad=32,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.9,
    )

    fig.tight_layout()
    fig.savefig(out_dir / "scenario-b-cost-decomposition.svg")
    fig.savefig(out_dir / "scenario-b-cost-decomposition.png", dpi=300)
    plt.close(fig)


def plot_peer_ablation_and_weights(out_dir: Path) -> None:
    """绘制双联图：20 种子逐种子配对成本差 + 第 160 轮 12 维线性权重剖析。"""
    # 20 种子逐种子总成本严格取自 `eval_w3/test_eval_clean/main_perf_runs.csv`
    seeds = np.arange(1101, 1121)
    bw = np.array(
        [
            67.210, 49.226, 70.270, 73.523, 48.624,
            66.427, 59.270, 83.691, 52.879, 51.625,
            58.954, 54.118, 66.088, 55.762, 62.299,
            65.445, 62.256, 65.904, 59.815, 51.916,
        ]
    )
    wopeer = np.array(
        [
            74.494, 49.436, 71.737, 73.828, 51.118,
            64.635, 55.451, 82.786, 60.490, 54.236,
            59.394, 49.546, 67.721, 50.988, 66.838,
            61.667, 60.998, 58.375, 57.244, 56.320,
        ]
    )
    full = np.array(
        [
            64.891, 50.109, 68.879, 69.638, 47.460,
            63.232, 53.980, 75.286, 52.225, 48.525,
            54.759, 43.165, 66.306, 53.568, 61.898,
            57.849, 56.542, 62.807, 56.537, 50.010,
        ]
    )

    diff_bw = full - bw          # 负值表示 Hetero-MAPPO 优于 BTRDR-BW
    diff_wopeer = full - wopeer  # 负值表示 Hetero-MAPPO 优于 w/o Peer

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # ---- 左子图：20 种子逐种子配对成本差 ----
    ax1.set_facecolor("#F8FAFC")
    y_pos = np.arange(len(seeds))
    h = 0.36
    ax1.barh(y_pos - h / 2, diff_bw, height=h, color="#0F766E", label="Hetero-MAPPO − BTRDR-BW (18胜2负)")
    ax1.barh(y_pos + h / 2, diff_wopeer, height=h, color="#2563EB", alpha=0.85, label="Hetero-MAPPO − w/o Peer (17胜3负)")
    ax1.axvline(0.0, color="#0F172A", linewidth=1.2)
    ax1.axvline(diff_bw.mean(), color="#0F766E", linestyle="--", linewidth=1.1, alpha=0.85)
    ax1.axvline(diff_wopeer.mean(), color="#2563EB", linestyle=":", linewidth=1.2, alpha=0.85)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([str(s) for s in seeds], fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-12.2, 5.6)
    ax1.set_xlabel("配对总成本差 ΔCost (s$^{-1}$, 负值表示 Hetero-MAPPO 更优)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("盲测随机种子 (1101–1120)", fontsize=9.8, fontweight="bold")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) 20 种子逐轨迹配对净降本分布", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax1.text(
        diff_bw.mean() - 0.25,
        1.1,
        f"均值 {diff_bw.mean():+.3f}\nvs w/o Peer {diff_wopeer.mean():+.3f}",
        ha="right",
        va="center",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
    )

    # ---- 右子图：第 160 轮 12 维同伴头线性权重剖析 ----
    ax2.set_facecolor("#F8FAFC")
    # 按“6 维跨流同伴列”与“6 维自身流带宽/时延列”分组展示，视觉直观区分零泄漏
    dim_labels = [
        "[7] 同伴解堵数 (peer_unblock)",
        "[1] 同伴期望增延 (peer_delay)",
        "[3] 同伴受困搁浅 (peer_stranded)",
        "[2] 同伴候选损失 (peer_lost)",
        "[11] 同伴带宽降级 (peer_bw)",
        "[4] 末余槽位/端口 (hits_last)",
        "[8] 自身带宽满足比 (bw_sat)",
        "[9] 自身传输增耗 (tx_time_pen)",
        "[0] 自身就绪增量 (own_delta)",
        "[5] 临期标志 (is_expiring)",
        "[10] 过配带宽浪费 (bw_overprov)",
        "[6] 临期紧迫度 (own_urgency)",
    ]
    w_full = np.array([+0.94, -0.32, -0.24, -0.17, -0.08, -0.06, +0.50, -1.24, -0.22, -0.38, +0.18, -0.10])
    w_wopeer = np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, +0.43, -1.57, -0.72, -0.00, +0.09, +0.16])

    idx_w = np.arange(len(dim_labels))
    ax2.axhspan(-0.5, 5.5, color="#FEF3C7", alpha=0.45, zorder=0)
    ax2.barh(idx_w - 0.18, w_full, height=0.34, color="#0F766E", label="Hetero-MAPPO (第160轮, mlp=8.33)")
    ax2.barh(idx_w + 0.18, w_wopeer, height=0.34, color="#94A3B8", edgecolor="#475569", linewidth=0.6, label="w/o Peer (第160轮, mlp=6.57)")
    ax2.axvline(0.0, color="#0F172A", linewidth=1.1)
    ax2.axhline(5.5, color="#B45309", linestyle="--", linewidth=1.0, alpha=0.8)

    # 直接标出前 6 维同伴列数值，突出 w/o Peer 全周期严格 0.00
    for i in range(len(dim_labels)):
        val_f = w_full[i]
        off = 0.04 if val_f >= 0 else -0.04
        ha = "left" if val_f >= 0 else "right"
        if i < 6:
            ax2.text(val_f + off, idx_w[i] - 0.18, f"{val_f:+.2f}", va="center", ha=ha, fontsize=7.6, color="#0F766E", fontweight="bold")
            ax2.text(0.04, idx_w[i] + 0.18, "0.00", va="center", ha="left", fontsize=7.4, color="#64748B")

    ax2.text(
        -1.52,
        0.15,
        "同伴协同 6 维：\nw/o Peer 严格 0.00 零泄漏",
        fontsize=7.9,
        color="#92400E",
        fontweight="bold",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor="#D97706", alpha=0.9),
    )

    ax2.set_yticks(idx_w)
    ax2.set_yticklabels(dim_labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(-1.75, 1.30)
    ax2.set_xlabel("同伴头线性层 (actor_peer_head.linear.weight) 权重值", fontsize=9.8, fontweight="bold")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) 第 160 轮入选检查点 12 维线性权重剖析", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "scenario-b-peer-ablation-weights.svg")
    fig.savefig(out_dir / "scenario-b-peer-ablation-weights.png", dpi=300)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cost_decomposition(out_dir)
    plot_peer_ablation_and_weights(out_dir)
    print(f"已导出场景 B 高清配图至：{out_dir}")


if __name__ == "__main__":
    main()
