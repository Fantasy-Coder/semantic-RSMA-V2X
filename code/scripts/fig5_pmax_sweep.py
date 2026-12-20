# -*- coding: utf-8 -*-
"""fig5_pmax_sweep.py —— Sum-rate vs P_max 曲线图（从 raw JSON 实时读取）。"""
from __future__ import annotations

import json
import os
import sys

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
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
C_BLUE = "#0055A4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"


def main():
    path = os.path.join(V2, "code", "results", "exp_pmax_sweep", "summary.json")
    if not os.path.exists(path):
        print("ERROR: summary.json not found — P_max sweep not finished yet")
        sys.exit(1)

    with open(path, encoding="utf-8") as f:
        d = json.load(f)

    P_DBM = d["config"]["P_MAX_DBM"]
    P_LIN = d["config"]["P_MAX_LIN"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax_idx, (K, M, title) in enumerate([(4, 8, "(4,8) 轻载"), (8, 4, "(8,4) 过载")]):
        ax = axes[ax_idx]
        for kap, color_r, color_s, label in [
            (0.0, C_BLUE, C_RED, "$\\kappa$=0 (v1)"),
            (0.5, C_GREEN, "#E67E22", "$\\kappa$=0.5, $\\bar{s}$=50M"),
        ]:
            xs_r, ys_r = [], []
            xs_s, ys_s = [], []
            for pw_dbm, pw_lin in zip(P_DBM, P_LIN):
                g = [r for r in d["results"] if abs(r["p_max_w"] - pw_lin) < 0.01
                     and r["K"] == K and r["M"] == M and r["kappa"] == kap]
                if not g:
                    continue
                R = np.array([r["rsma"] if r["rsma"] else np.nan for r in g])
                S = np.array([r["sdma"] if r["sdma"] else np.nan for r in g])
                xs_r.append(pw_dbm)
                ys_r.append(np.nanmean(R))
                xs_s.append(pw_dbm)
                ys_s.append(np.nanmean(S))
            ax.plot(xs_r, ys_r, "o-", color=color_r, label=f"RSMA {label}")
            ax.plot(xs_s, ys_s, "s--", color=color_s, label=f"SDMA {label}")

        ax.set_xlabel("发射功率上限 $P_{\\max}$ (dBm)", fontsize=10)
        ax.set_ylabel("总语义速率 (Mbps)", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=1, loc="upper left")
        ax.grid(alpha=0.25)

    fig.suptitle("图 5  Sum-rate vs $P_{\\max}$（$\\eta_{\\max}$=0.6，24 seeds）",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_pmax_sweep.png"), bbox_inches="tight")
    plt.close()

    # 核对打印
    print("Fig5 P_max sweep 核对:")
    for pw_dbm, pw_lin in zip(P_DBM, P_LIN):
        for (K, M) in [(4, 8), (8, 4)]:
            for kap in [0.0, 0.5]:
                g = [r for r in d["results"] if abs(r["p_max_w"] - pw_lin) < 0.01
                     and r["K"] == K and r["M"] == M and r["kappa"] == kap]
                if g:
                    R = np.array([r["rsma"] if r["rsma"] else np.nan for r in g])
                    S = np.array([r["sdma"] if r["sdma"] else np.nan for r in g])
                    both = np.isfinite(R) & np.isfinite(S)
                    if both.sum() > 0:
                        rs = (R[both] / S[both]).mean()
                        print(f"  P={pw_dbm}dBm ({K},{M}) k={kap}: "
                              f"R={np.nanmean(R):.0f} S={np.nanmean(S):.0f} "
                              f"R/S={rs:.3f} [{int(both.sum())} pairs]")
                    else:
                        print(f"  P={pw_dbm}dBm ({K},{M}) k={kap}: "
                              f"R[{int(np.isfinite(R).sum())}/24] "
                              f"S[{int(np.isfinite(S).sum())}/24]")


if __name__ == "__main__":
    main()
