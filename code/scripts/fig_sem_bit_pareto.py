# -*- coding: utf-8 -*-
"""fig_sem_bit_pareto.py —— 语义-比特 Pareto 前沿图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "figs", "los")

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

data = json.load(open(os.path.join(CODE, "results", "sem_bit_pareto", "pareto_results.json")))

qos = [d["qos_bit_mbps"] for d in data]
sum_c = [d["sum_c_mbps"] for d in data]
s_r = [d["s_r_mbps"] for d in data]
jain = [d["jain"] for d in data]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)

# Panel A: Throughput vs QoS
ax = axes[0]
ax.plot(qos, sum_c, "o-", color="#2196F3", linewidth=2, markersize=8, label="$\\Sigma c$ (raw)")
ax.plot(qos, s_r, "s-", color="#FF9800", linewidth=2, markersize=8, label="$S$-$R$ (accuracy-weighted)")
ax.axvline(x=50, color="red", linestyle="--", alpha=0.5, linewidth=1)
ax.text(50.5, 400, "feasibility\nboundary", fontsize=8, color="red")
ax.set_xlabel("Bit User QoS $c_{\\min}^{bit}$ (Mbps)")
ax.set_ylabel("Rate (Mbps)")
ax.set_title("(a) Throughput vs Bit QoS", fontweight="bold")
ax.legend()
ax.grid(alpha=0.2)

# Panel B: Jain vs QoS (the key result)
ax = axes[1]
ax.plot(qos, jain, "D-", color="#4CAF50", linewidth=2.5, markersize=10)
ax.fill_between(qos, 0, jain, alpha=0.1, color="#4CAF50")

# 标注峰值
peak_idx = int(np.argmax(jain))
ax.annotate(f"Peak Jain = {jain[peak_idx]:.3f}\n(QoS = {qos[peak_idx]:.0f} Mbps)",
            (qos[peak_idx], jain[peak_idx]),
            textcoords="offset points", xytext=(-60, -30),
            fontsize=10, fontweight="bold", color="#2E7D32",
            arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.5))

# 标注不可行区
ax.axvspan(50, max(qos)+5, alpha=0.1, color="red")
ax.text(52, 0.4, "overloaded\n(system fails)", fontsize=9, color="red")

ax.set_xlabel("Bit User QoS $c_{\\min}^{bit}$ (Mbps)")
ax.set_ylabel("Jain Fairness Index")
ax.set_title("(b) Fairness Peaks at Optimal QoS", fontweight="bold")
ax.set_ylim(0, 1.0)
ax.grid(alpha=0.2)

fig.suptitle("Semantic-Bit Coexistence Pareto Frontier (6 Semantic + 2 Bit Users)",
             fontsize=13, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_sem_bit_pareto.{ext}"))
    print(f"saved: fig_sem_bit_pareto.{ext}")
plt.close()
