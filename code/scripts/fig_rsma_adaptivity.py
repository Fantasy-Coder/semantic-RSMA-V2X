# -*- coding: utf-8 -*-
"""fig_rsma_adaptivity.py —— 图 5-9：RSMA 公共流功率对 QoS 压力的连续响应（口径修正版）。

数据：
  (a)(b) results/cmin_pc/cmin_pc_results.json —— c_min 5–50 Mbps 扫描
         (W-opt，p0=0.04 W，ρ=0.4，初值 0.3，16 状态)
  (c) results/csit_main_setting/csit_main_setting.json —— 主表同口径 CSIT 探针
         (p0=0.005 W，cmin=2e5，ρ 取主表 RSMA+ 的 ρ，初值≈0.998，12 状态)

旧版（2026-12-19 19:46）把 45.5%（重校准、ρ=0.4 探针在 α=0.5 的读数误当成 CSIT 效应）
画进面板，已撤；本版按修正后的数据重画。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

cmin = json.load(open(os.path.join(CODE, "results", "cmin_pc", "cmin_pc_results.json")))
csit = json.load(open(os.path.join(CODE, "results", "csit_main_setting", "csit_main_setting.json")))

cmin_x = [d["cmin_mbps"] for d in cmin]
pcs = [d["p_c"] * 100 for d in cmin]
sums = [d["sum_c_mbps"] for d in cmin]
feas = [d["feasible"] for d in cmin]

alpha = [d["alpha"] for d in csit]
csit_pc = [d["p_c_mean"] * 100 for d in csit]
n_valid = [d["n_valid"] for d in csit]
n_total = csit[0]["n_total"]

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)

# (a) p_c vs cmin
ax = axes[0]
ax.plot(cmin_x, pcs, "o-", color="#2196F3", linewidth=2.5, markersize=8, zorder=5)
for x, y, f in zip(cmin_x, pcs, feas):
    lab = f"{y:.1f}%"
    if f != f"{16}/{16}" and f != "16/16":
        lab += f"\n({f})"
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color="#1565C0")
ax.set_xlabel("QoS Lower Bound $c_{\\min}$ (Mbps)")
ax.set_ylabel("Common Stream Power Fraction $p_c$ (%)")
ax.set_title("(a) $p_c$ vs QoS Pressure ($c_{\\min}$ sweep)", fontweight="bold")
ax.set_ylim(20, 115)
ax.grid(alpha=0.2)

# (b) sum_c vs cmin
ax = axes[1]
ax.plot(cmin_x, sums, "s-", color="#FF5722", linewidth=2.5, markersize=8, zorder=5)
for x, y in zip(cmin_x, sums):
    ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color="#BF360C")
ax.set_xlabel("QoS Lower Bound $c_{\\min}$ (Mbps)")
ax.set_ylabel("$\\sum_k c_k$ (Mbps)")
ax.set_title("(b) Achievable Sum Rate under $c_{\\min}$ Sweep", fontweight="bold")
ax.set_ylim(0, 1000)
ax.grid(alpha=0.2)
ax.text(0.97, 0.95, "W-opt, $p_0$=0.04 W, $\\rho$=0.4\n16 states", transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color="#555")

# (c) p_c vs alpha (CSIT, main-table caliber)
ax = axes[2]
ax.plot(alpha, csit_pc, "D-", color="#4CAF50", linewidth=2.5, markersize=8, zorder=5)
for x, y, nv in zip(alpha, csit_pc, n_valid):
    ax.annotate(f"{y:.2f}%\n({nv}/{n_total})", (x, y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=7.5, color="#1B5E20")
ax.set_xlabel("CSIT Uncertainty $\\alpha$")
ax.set_ylabel("Common Stream Power Fraction $p_c$ (%)")
ax.set_title("(c) Imperfect-CSIT Probe (main-table caliber)", fontweight="bold")
ax.set_ylim(0, 8)
ax.grid(alpha=0.2)
ax.text(0.03, 0.97, "12 states; label = p_c (valid states)", transform=ax.transAxes,
        ha="left", va="top", fontsize=8, color="#555")

fig.suptitle("RSMA Common-Stream Power Responds to QoS Pressure (35%→96%), Not to CSIT Uncertainty (1.4%→4.6%)",
             fontsize=12, fontweight="bold", y=1.03)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_rsma_adaptivity.{ext}"))
    print(f"saved: fig_rsma_adaptivity.{ext}")
plt.close()
