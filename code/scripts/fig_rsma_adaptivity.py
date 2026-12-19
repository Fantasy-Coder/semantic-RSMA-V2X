# -*- coding: utf-8 -*-
"""fig_rsma_adaptivity.py —— RSMA 自适应性总结图（论文答辩核心视觉）。

展示 RSMA 在不同条件下的行为谱：
  求和速率 + 完美 CSI → p_c = 1.75%（退化为 SDMA）
  不完美 CSIT (α=0.5) → p_c = 45.5%（公共流自动发力）
  Max-Min 公平         → p_c = 49.0%（公共流服务公平）
  + RSMA/SDMA 增益随场景变化
"""
import json
import os
import sys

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
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

# ===== 数据 =====
scenarios = [
    "Sum Rate\nPerfect CSI",
    "Imperfect CSIT\nα=0.5",
    "Max-Min\nFairness",
]
pcs = [1.75, 45.5, 49.0]  # %
ratios = [1.147, 1.57, 1.63]

colors_pc = ["#7f7f7f", "#2196F3", "#4CAF50"]
colors_r = ["#7f7f7f", "#FF5722", "#FF5722"]

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)

# ---- Panel A: p_c ----
ax = axes[0]
bars = ax.bar(scenarios, pcs, color=colors_pc, edgecolor="black", linewidth=0.5, width=0.6)
for b, v in zip(bars, pcs):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5,
            f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)
ax.axhline(y=50, color="red", linestyle="--", alpha=0.5, linewidth=1)
ax.text(2.35, 51.5, "Mao [6] Fig.30b\n\">50%\"", fontsize=8, color="red", ha="right")
ax.set_ylabel("Common Stream Power Fraction $p_c$ (%)")
ax.set_title("(a) Common Stream Power Allocation", fontweight="bold")
ax.set_ylim(0, 60)
ax.grid(axis="y", alpha=0.2, color="gray")

# ---- Panel B: RSMA/SDMA ----
ax = axes[1]
bars = ax.bar(scenarios, ratios, color=colors_r, edgecolor="black", linewidth=0.5, width=0.6)
for b, v in zip(bars, ratios):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
            f"{v:.2f}×", ha="center", va="bottom", fontweight="bold", fontsize=11)
ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.7)
ax.text(2.35, 1.02, "SDMA baseline", fontsize=8, color="gray", ha="right")
ax.set_ylabel("RSMA / SDMA Rate Ratio")
ax.set_title("(b) RSMA Gain over SDMA", fontweight="bold")
ax.set_ylim(0, 1.8)
ax.grid(axis="y", alpha=0.2, color="gray")

# ---- Panel C: Adaptivity spectrum with c_min curve ----
ax = axes[2]
# c_min 压力扫描的 p_c 数据（code/results/cmin_pc/）
cmin_vals = [5, 10, 20, 30, 40]  # Mbps
cmin_pcs = [35.2, 48.6, 57.6, 81.7, 96.5]  # %

ax.plot(cmin_vals, cmin_pcs, color="#FF5722", linewidth=2.5, marker="o",
        markersize=7, label="$c_{\\min}$ sweep", zorder=4)
ax.fill_between(cmin_vals, 0, cmin_pcs, alpha=0.1, color="#FF5722")

# 三个关键场景点
ax.scatter([5], [35.2], c="#4CAF50", s=100, zorder=5, edgecolors="black", linewidth=0.8)
ax.annotate("CSIT α=0.5\np_c=45.5%", (5, 35.2), textcoords="offset points",
            xytext=(10, 15), fontsize=9, color="#2196F3")
ax.scatter([10], [48.6], c="#2196F3", s=100, zorder=5, edgecolors="black", linewidth=0.8)
ax.annotate("MaxMin\np_c=49.0%", (10, 48.6), textcoords="offset points",
            xytext=(10, 12), fontsize=9, color="#4CAF50")

# 标注端点
ax.annotate("Sum Rate\np_c=1.75%\n(→SDMA)", (3, 5), fontsize=9, color="#555",
            textcoords="offset points", xytext=(5, 5))
ax.annotate("→NOMA", (40, 96.5), fontsize=9, color="#555",
            textcoords="offset points", xytext=(-30, -15))

ax.set_xlabel("QoS Constraint $c_{\\min}$ (Mbps)")
ax.set_ylabel("$p_c$ (%)")
ax.set_title("(c) RSMA Continuous Adaptivity\n($c_{\\min}$ sweep: SDMA → NOMA spectrum)",
             fontweight="bold", fontsize=10)
ax.set_xlim(0, 45)
ax.set_ylim(0, 105)
ax.grid(alpha=0.2, color="gray")
ax.legend(loc="upper left", fontsize=8)

fig.suptitle("RSMA Adaptivity: Common Stream Power and Gain Change Continuously with Scenario",
             fontsize=13, fontweight="bold", y=1.02)

# 保存
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_rsma_adaptivity.{ext}"))
    print(f"saved: fig_rsma_adaptivity.{ext}")

plt.close()
print("done")
