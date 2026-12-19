# -*- coding: utf-8 -*-
"""fig_sem_bit_tradeoff.py —— 语义-比特共存的效率-公平权衡图。"""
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

# 数据（从 sem_bit_full_results.json）
data = json.load(open(os.path.join(CODE, "results", "sem_bit_full", "sem_bit_full_results.json")))

configs = []
for name in ["全语义 (8S+0B)", "混合 (7S+1B)", "混合 (6S+2B)"]:
    if name in data and data[name].get("n_states", 0) > 0:
        configs.append((name, data[name]))

if not configs:
    print("No data found")
    exit()

labels = [c[0] for c in configs]
sum_c = [c[1]["sum_c_mbps"] for c in configs]
s_r = [c[1]["s_r_mbps"] for c in configs]
s_se = [c[1]["s_se_bps_hz"] for c in configs]
jain = [c[1]["jain"] for c in configs]
rho_sem = [c[1]["rho_sem"] for c in configs]
p_comp = [c[1]["p_comp"] for c in configs]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
x = np.arange(len(labels))
width = 0.35

# Panel A: Throughput vs Config
ax = axes[0]
bars1 = ax.bar(x - width/2, sum_c, width, label="$\\Sigma c$ (raw)", color="#2196F3", alpha=0.8)
bars2 = ax.bar(x + width/2, s_r, width, label="$S$-$R$ (accuracy-weighted)", color="#FF9800", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=9)
ax.set_ylabel("Rate (Mbps)")
ax.set_title("(a) Throughput vs Config", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.2)
for b, v in zip(bars1, sum_c):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 5,
            f"{v:.0f}", ha="center", va="bottom", fontsize=9)

# Panel B: Jain Fairness
ax = axes[1]
colors_j = ["#f44336" if j < 0.4 else "#FF9800" if j < 0.6 else "#4CAF50" for j in jain]
bars = ax.bar(x, jain, 0.5, color=colors_j, edgecolor="black", linewidth=0.5)
ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
ax.text(len(labels)-0.5, 0.52, "moderate", fontsize=8, color="gray", ha="right")
ax.set_xticks(x)
ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=9)
ax.set_ylabel("Jain Fairness Index")
ax.set_title("(b) Fairness IMPROVES with Bit Users", fontweight="bold")
ax.set_ylim(0, 0.8)
ax.grid(axis="y", alpha=0.2)
for b, v in zip(bars, jain):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
            f"{v:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

# Panel C: Power Reallocation
ax = axes[2]
ax.bar(x, p_comp, 0.5, label="$p_{comp}$ (computation)", color="#9C27B0", alpha=0.7)
ax.bar(x, [1.0 - p for p in p_comp], 0.5, bottom=p_comp,
       label="$p_{tx}$ (transmission)", color="#4CAF50", alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=9)
ax.set_ylabel("Power (W)")
ax.set_title("(c) Power Reallocation", fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.1)
for i, (pc, rs) in enumerate(zip(p_comp, rho_sem)):
    ax.text(i, pc/2, f"ρ={rs:.2f}", ha="center", va="center", fontsize=10,
            color="white", fontweight="bold")

fig.suptitle("Semantic-Bit Coexistence: Efficiency-Fairness Trade-off Mediated by RSMA Common Stream",
             fontsize=12, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_sem_bit_tradeoff.{ext}"))
    print(f"saved: fig_sem_bit_tradeoff.{ext}")
plt.close()
