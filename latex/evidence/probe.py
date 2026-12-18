"""检查验证集挑点，并用入选权重计算同伴打分头的固定输入响应。

这里不包含环境、候选生成、图网络或闭环重放。只取六个检查点中的小型
残差头，对构造的十三维输入做前向计算，不能据此推断整网动作或实际收益。
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
heads = json.loads((ROOT / "heads.json").read_text(encoding="utf-8"))
val = pd.read_csv(ROOT / "validation.csv")
assert len(val) in (80, 100, 120, 140, 180) and (val.time_seconds == 600).all() and (val.invalid == 0).all()
assert (val.groupby("seed").actual_arrivals_sha256.nunique() == 1).all()
for _, group in val.groupby(["method", "training_seed", "update"]):
    assert sorted(group.seed) == list(range(301, 306))
rank = val.pivot_table(index=["method", "training_seed"], columns="update",
                       values="cost_per_physical_second")
print(rank.round(3))
print("Best updates:", rank.idxmin(axis=1).to_dict())


def residual(name, delay=0., own=0., blocked=False, relief=False):
    """固定非临期、自身速率满足比为 1，其他特征按图注构造。

    第一组让一个同伴失去两条候选中的一条，幸存路造成的额外就绪时间为 delay。
    第二组令释放原资源可能解救一个同伴，所选路自身的额外就绪时间为 own。
    两组始终减去全速、无竞争、无额外等待的同一参考动作的打分。
    """
    h = heads[name]
    w, u, v = (np.asarray(h[key]) for key in
               ("linear.weight", "mlp.0.weight", "mlp.2.weight"))
    dim = w.shape[1]
    c = np.zeros(dim)
    c[0] = np.log1p(own)
    c[8] = 1.
    if blocked:
        c[1], c[2], c[4] = np.log1p(delay), .5, 1.
    if relief:
        c[7] = np.log(2.)
    if name.startswith("wopeer"):
        # 消融实际将这六列的输入置零，不能通过只查看线性层权重来推断非线性响应。
        c[[1, 2, 3, 4, 7, 11]] = 0.
    hidden = u @ c
    return (w @ c + v @ np.maximum(hidden, .1 * hidden)).item()


mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6})
fig, axes = plt.subplots(1, 2, figsize=(7.06, 2.33))
for panel, ax in enumerate(axes):
    x = np.linspace(0, 8, 161)
    for label, color, ls, marker in [("full_s7", "#125475", "-", "o"),
                                     ("full_s17", "#a94721", "--", "^"),
                                     ("full_s27", "#2a7f62", "-.", "s")]:
        base = residual(label)
        # 非临期动作不存在候选去均值；比较的是残差项改变，不叠加基础图打分。
        y = [(residual(label, delay=t, blocked=True) if panel == 0 else
              residual(label, own=t, relief=True)) - base for t in x]
        print(panel, label, np.round(np.array(y)[[0, 20, 40, 80, 160]], 3))
        ax.plot(x, y, color=color, ls=ls, marker=marker, markevery=40, ms=3,
                lw=1.4, label="Seed " + label.split("_s")[1])
    ax.set_xlim(-.15, 8.15)
    ax.set_xticks(range(0, 9, 2))
    ax.grid(color="#d6dfe4", lw=.45)
    ax.set_ylabel("Residual difference")
    ax.set_xlabel(["Extra peer delay (s)", "Extra own delay (s)"][panel])
    ax.set_title(["One of two peer paths lost", "One peer potentially unblocked"][panel],
                 fontsize=8.5)
    ax.axhline(0, color="black", lw=.55)
    ax.legend(frameon=False, loc=["lower left", "center right"][panel])
fig.tight_layout(pad=.55, w_pad=1.2)
fig.savefig(ROOT.parent / "figures" / "probe.pdf", metadata={"CreationDate": None})
