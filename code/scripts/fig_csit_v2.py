# -*- coding: utf-8 -*-
"""fig_csit_v2.py —— CSIT v2 实验结果图。"""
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

# 数据
data = json.load(open(os.path.join(CODE, "results", "csit_v2", "csit_v2_results.json")))
alphas = [d["alpha"] for d in data]
pcs = [d["p_c_mean"] * 100 for d in data]
pc_stds = [d["p_c_std"] * 100 for d in data]
rsma = [d["rsma_mbps"] for d in data]
sdma = [d["sdma_mbps"] for d in data]
ratios = [d["rsma_over_sdma"] for d in data]
n_valids = [d["n_valid"] for d in data]
n_totals = [d["n_total"] for d in data]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

# Panel A: p_c vs α
ax = axes[0]
ax.errorbar(alphas, pcs, yerr=pc_stds, fmt="o-", color="#2196F3", linewidth=2,
            markersize=8, capsize=4, label="$p_c$")
ax.axhline(y=50, color="red", linestyle="--", alpha=0.4, linewidth=1)
ax.text(0.75, 52, "Mao Fig.30b\n\">50%\"", fontsize=8, color="red")
ax.set_xlabel("CSIT Uncertainty $\\alpha$")
ax.set_ylabel("Common Stream Power $p_c$ (%)")
ax.set_title("(a) Common Stream Power vs CSIT Error", fontweight="bold")
ax.set_ylim(0, 65)
ax.grid(alpha=0.2)
ax.legend()

# Panel B: RSMA/SDMA vs α
ax = axes[1]
ax.plot(alphas, ratios, "s-", color="#FF5722", linewidth=2, markersize=8, label="RSMA/SDMA")
ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.7)
ax.set_xlabel("CSIT Uncertainty $\\alpha$")
ax.set_ylabel("RSMA / SDMA Rate Ratio")
ax.set_title("(b) RSMA Robustness Advantage", fontweight="bold")
ax.set_ylim(0, 2.0)
ax.grid(alpha=0.2)
ax.legend()

# Panel C: Valid states
ax = axes[2]
rates = [nv / nt * 100 for nv, nt in zip(n_valids, n_totals)]
bars = ax.bar(range(len(alphas)), rates, color=["#4CAF50" if r > 50 else "#FF9800" if r > 10 else "#f44336" for r in rates],
              edgecolor="black", linewidth=0.5)
ax.set_xticks(range(len(alphas)))
ax.set_xticklabels([f"{a:.1f}" for a in alphas])
ax.set_xlabel("CSIT Uncertainty $\\alpha$")
ax.set_ylabel("Valid States (%)")
ax.set_title("(c) Solver Feasibility Rate", fontweight="bold")
for b, r in zip(bars, rates):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2,
            f"{r:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(0, 115)
ax.grid(axis="y", alpha=0.2)

fig.suptitle("RSMA Robustness under Imperfect CSIT (Per-User Error Model, 24 States × 3 Seeds)",
             fontsize=12, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_csit_v2.{ext}"))
    print(f"saved: fig_csit_v2.{ext}")
plt.close()
