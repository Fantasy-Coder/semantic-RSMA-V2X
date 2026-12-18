# -*- coding: utf-8 -*-
"""zhao_plot_hybrid.py —— 图 5-6：DDPG 与解析层混合策略（V2X highway-LOS）。"""
from __future__ import annotations

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

for f in ("Microsoft YaHei", "SimHei", "Arial"):
    if f in {x.name for x in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "zhao_hybrid_ddpg_los", "bench.csv"), encoding="utf-8-sig")))
    hy = {r["policy"]: r for r in rows}
    main_tab = list(csv.DictReader(open(os.path.join(RES, "los10_summary", "main_table.csv"), encoding="utf-8-sig")))
    mt = {r["policy"]: r for r in main_tab}

    labels = ["PSCom-RSMA+", "PSCom-NOMA", "DDPG+解析ρ,a", "DDPG+闭式a", "DDPG-24k"]
    vals = [float(mt["PSCom-RSMA+"]["sum_c_mean"]) / 1e8,
            float(mt["PSCom-NOMA"]["sum_c_mean"]) / 1e8,
            float(hy["DDPG+解析rho,a"]["sum_c_mean"]) / 1e8,
            float(hy["DDPG+闭式a"]["sum_c_mean"]) / 1e8,
            float(hy["DDPG"]["sum_c_mean"]) / 1e8]
    errs = [float(mt["PSCom-RSMA+"]["sum_c_seed_std"]) / 1e8,
            float(mt["PSCom-NOMA"]["sum_c_seed_std"]) / 1e8,
            float(hy["DDPG+解析rho,a"]["sum_c_ckpt_std"]) / 1e8,
            float(hy["DDPG+闭式a"]["sum_c_ckpt_std"]) / 1e8,
            float(hy["DDPG"]["sum_c_ckpt_std"]) / 1e8]
    colors = ["#c0504d", "#e58f1b", "#2e8b57", "#4e86b8", "#1f4e79"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(x, vals, yerr=errs, color=colors, capsize=3.5, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i] + 0.07, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("语义速率和 Σcₖ（×10⁸ bps）")
    ax.set_ylim(0, 4.35)
    ax.set_title("DDPG 与解析层的混合策略（K=8，v=50 km/h，4 ckpt × 4 seed）", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.annotate("DDPG→+解析ρ,a：2.510→3.498e8（+39.4%）\n= PSCom-RSMA+ 的 94.3%；c_min_ok=1.000",
                xy=(0.40, 0.16), xycoords="axes fraction", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f3f8f3", ec="#2e8b57", alpha=0.9))
    fig.tight_layout()
    p = os.path.join(OUT, "fig_hybrid.png")
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_hybrid.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("[fig]", p)


if __name__ == "__main__":
    main()
