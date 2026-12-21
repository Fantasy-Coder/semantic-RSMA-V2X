# -*- coding: utf-8 -*-
"""fig_pmax_dense.py —— P_max 9 点加密主图（对齐 Zhao Fig.7 风格：4 条并驾齐驱曲线）。"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.8,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.8,
    "lines.markersize": 6.0,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")

C_BLUE = "#0055A4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_ORANGE = "#D35400"


def ieee_ax(ax):
    ax.tick_params(direction="in", top=True, right=True, length=3.8, width=0.8)
    ax.grid(True, linestyle=":", color="#999999", alpha=0.3)
    ax.set_axisbelow(True)


def main():
    with open(os.path.join(V2, "code", "results", "exp_pmax_dense", "summary.json"),
              encoding="utf-8") as f:
        d = json.load(f)
    recs = d["results"]
    P_DBM = d["config"]["P_MAX_DBM"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))

    # 4 条曲线（过载臂 8,4——主图）
    specs = [
        (8, 4, 0.25, "rsma", C_BLUE, "o", "-", r"RSMA ($\kappa=0.25, \bar{s}$=50M)"),
        (8, 4, 0.0, "rsma", C_GREEN, "^", "-", r"RSMA ($\kappa=0$, v1)"),
        (8, 4, 0.0, "sdma", C_RED, "D", "--", r"SDMA ($\kappa=0$, v1)"),
        (8, 4, 0.25, "sdma", C_ORANGE, "s", "--", r"SDMA ($\kappa=0.25, \bar{s}$=50M)"),
    ]
    for (K, M, kap, sch, color, marker, ls, lbl) in specs:
        xs, ys = [], []
        for pm in P_DBM:
            # 取 24-seed 均值
            vals = []
            for r in recs:
                if r["K"] != K or r["M"] != M or abs(r["kappa"] - kap) > 1e-5:
                    continue
                point = [p for p in r[sch] if p["p_max_dbm"] == pm]
                if point and point[0]["value"] is not None:
                    vals.append(point[0]["value"])
            if vals:
                xs.append(pm)
                ys.append(np.mean(vals))
        ax.plot(xs, ys, color=color, marker=marker, ls=ls, label=lbl, markersize=6)

    ax.set_xlabel(r"发射功率上限 $P_{\max}$ (dBm)", fontsize=11)
    ax.set_ylabel("总语义速率 (Mbps)", fontsize=11)
    ax.set_xticks(P_DBM)
    ax.set_xticklabels([f"{p:.0f}" if p == int(p) else f"{p:.1f}" for p in P_DBM])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.4)
    ieee_ax(ax)
    fig.subplots_adjust(top=0.82)
    fig.savefig(os.path.join(OUT, "fig_pmax_dense.png"), bbox_inches="tight", dpi=300)
    plt.close()

    # 核对打印
    print("Fig pmax-dense 核对 (24-seed mean):")
    for (K, M, kap, sch, _, _, _, lbl) in specs:
        line = f"  {lbl}: "
        for pm in P_DBM:
            vals = []
            for r in recs:
                if r["K"] != K or r["M"] != M or abs(r["kappa"] - kap) > 1e-5:
                    continue
                point = [p for p in r[sch] if p["p_max_dbm"] == pm]
                if point and point[0]["value"] is not None:
                    vals.append(point[0]["value"])
            line += f"{np.mean(vals):.0f} " if vals else "N/A "
        print(line)
    print(f"\nSaved -> {OUT}/fig_pmax_dense.png")


if __name__ == "__main__":
    main()
