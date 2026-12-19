# -*- coding: utf-8 -*-
"""fig_per_user_rho.py —— 逐用户 ρ 剖面 vs SNR 的可视化。"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
OUT = os.path.join(CODE, "figs", "los")

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

# 数据（从鲁棒性实验中提取）
snr_db = np.array([14.5, 19.8, 21.9, 25.4, 33.6, 36.6, 40.2, 46.5])

# A_min=0.60 时的最优逐用户 ρ（从实验结果）
rho_per_user = np.array([0.55, 0.40, 0.40, 0.40, 0.30, 0.30, 0.25, 0.25])
rho_uniform = np.full(8, 0.55)  # A_min=0.60 时的均匀最优

# A(ρ, SNR) 在各用户的值
def A_steep(rho, snr):
    beta = 0.3 + 0.4 * np.exp(-snr / 15.0)
    a_max = 0.95 * (1 - 0.3 * np.exp(-snr / 10.0))
    return a_max * rho ** beta

acc_per_user = np.array([A_steep(r, s) for r, s in zip(rho_per_user, snr_db)])
acc_uniform = np.array([A_steep(r, s) for r, s in zip(rho_uniform, snr_db)])

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

# Panel A: ρ profile vs SNR
ax = axes[0]
ax.scatter(snr_db[:4], rho_per_user[:4], c="#f44336", s=100, zorder=5, label="Weak users", edgecolors="black")
ax.scatter(snr_db[4:], rho_per_user[4:], c="#4CAF50", s=100, zorder=5, label="Strong users", edgecolors="black")
ax.axhline(y=0.55, color="gray", linestyle="--", alpha=0.5, label="Uniform $\\rho$=0.55")
ax.set_xlabel("User SNR (dB)")
ax.set_ylabel("Optimal Compression Ratio $\\rho_k$")
ax.set_title("(a) Per-User $\\rho$ Follows SNR Gradient", fontweight="bold")
ax.legend()
ax.grid(alpha=0.2)
# 标注
for i, (s, r) in enumerate(zip(snr_db, rho_per_user)):
    ax.annotate(f"{r:.2f}", (s, r), textcoords="offset points", xytext=(0, 10),
                fontsize=9, ha="center")

# Panel B: Accuracy per user
ax = axes[1]
ax.scatter(snr_db[:4], acc_per_user[:4], c="#f44336", s=100, zorder=5, label="Per-user", edgecolors="black")
ax.scatter(snr_db[4:], acc_per_user[4:], c="#4CAF50", s=100, zorder=5, edgecolors="black")
ax.scatter(snr_db, acc_uniform, c="gray", s=60, marker="x", label="Uniform", alpha=0.7)
ax.axhline(y=0.60, color="blue", linestyle=":", alpha=0.7, label="$A_{\\min}=0.60$")
ax.set_xlabel("User SNR (dB)")
ax.set_ylabel("Task Accuracy $A(\\rho_k, \\mathrm{SNR}_k)$")
ax.set_title("(b) Accuracy: Per-User vs Uniform", fontweight="bold")
ax.legend()
ax.grid(alpha=0.2)

# Panel C: SNR span vs gain
ax = axes[2]
spans = [5, 10, 15, 20, 25, 30]
gains = [1.00, 1.25, 1.43, 1.44, 1.70, 1.82]
ax.plot(spans, gains, "o-", color="#2196F3", linewidth=2.5, markersize=10)
ax.fill_between(spans, 1.0, gains, alpha=0.1, color="#2196F3")
ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
ax.text(5.5, 1.03, "no benefit", fontsize=8, color="gray")
ax.annotate(f"1.82× at 30dB span", (30, 1.82), textcoords="offset points",
            xytext=(-80, -5), fontsize=10, fontweight="bold", color="#1565C0")
ax.set_xlabel("SNR Span (dB)")
ax.set_ylabel("Per-User / Uniform Gain")
ax.set_title("(c) Gain Increases with SNR Diversity", fontweight="bold")
ax.set_ylim(0.9, 2.0)
ax.grid(alpha=0.2)

fig.suptitle("Per-User Compression Optimization in SNR-Diverse V2X ($A_{\\min}=0.60$)",
             fontsize=13, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_per_user_rho.{ext}"))
    print(f"saved: fig_per_user_rho.{ext}")
plt.close()
