# -*- coding: utf-8 -*-
"""fig_beta_gap.py —— 当前 DeepSC β=0.044 与黄金区间 β=0.30 的差距。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "figs", "los")

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "font.size": 11, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)

# ================================================================
# (a) A(ρ) curve: 当前 vs 黄金区间
# ================================================================
ax = axes[0]
rho = np.linspace(0.1, 1.0, 50)

# 当前 DeepSC (β=0.044)
A_current = 0.55 * rho ** 0.044
# 黄金区间 (β=0.30)
A_golden = 0.55 * rho ** 0.30
# 高复杂度任务 (β=0.50)
A_complex = 0.55 * rho ** 0.50

ax.plot(rho, A_current, "b-", linewidth=2, label="Current DeepSC ($\\beta$=0.044)")
ax.plot(rho, A_golden, "g--", linewidth=2, label="Golden Zone ($\\beta$=0.30)")
ax.plot(rho, A_complex, "r:", linewidth=2, label="Complex Task ($\\beta$=0.50)")

# 标注关键点
ax.scatter([0.25], [0.55 * 0.25**0.044], c="blue", s=80, zorder=5, edgecolors="black")
ax.scatter([0.25], [0.55 * 0.25**0.30], c="green", s=80, zorder=5, edgecolors="black")
ax.scatter([0.25], [0.55 * 0.25**0.50], c="red", s=80, zorder=5, edgecolors="black")

ax.annotate("4% drop", (0.25, 0.536), textcoords="offset points", xytext=(15, 5),
            fontsize=9, color="blue", fontweight="bold")
ax.annotate("33% drop", (0.25, 0.370), textcoords="offset points", xytext=(15, -5),
            fontsize=9, color="green", fontweight="bold")
ax.annotate("50% drop", (0.25, 0.276), textcoords="offset points", xytext=(15, -5),
            fontsize=9, color="red", fontweight="bold")

ax.axhline(y=0.60, color="gray", linestyle=":", alpha=0.5)
ax.text(0.6, 0.605, "$A_{\\min}$=0.60", fontsize=8, color="gray")

ax.set_xlabel("Compression Ratio $\\rho$")
ax.set_ylabel("Task Accuracy $A(\\rho)$")
ax.set_title("(a) Accuracy Curve: Current vs Golden Zone", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(alpha=0.2)
ax.set_xlim(0.1, 1.05)
ax.set_ylim(0.2, 0.6)

# ================================================================
# (b) β 轴上的位置
# ================================================================
ax = axes[1]

# 增益曲线（从实验数据）
betas = np.linspace(0.01, 0.55, 50)
# 简化的增益模型
gain = np.where(betas < 0.20, 0.85,
        np.where(betas < 0.45, 1.0 + (betas - 0.20) * 2.8,
        np.where(betas < 0.50, 1.30, 1.00)))

ax.plot(betas, gain, "b-", linewidth=2)
ax.fill_between(betas, 0.8, gain, where=gain > 1.0, alpha=0.15, color="#4CAF50")
ax.fill_between(betas, 0.8, gain, where=gain <= 1.0, alpha=0.1, color="#f44336")

# 黄金区间
ax.axvspan(0.25, 0.45, alpha=0.1, color="#4CAF50")
ax.text(0.35, 0.82, "Golden Zone\n(0.25-0.45)", fontsize=9, ha="center",
        fontweight="bold", color="#2e7d32")

# 当前位置
ax.axvline(x=0.044, color="blue", linestyle="-", linewidth=2.5)
ax.text(0.044, 1.05, "Current\nDeepSC\nβ=0.044", fontsize=9, ha="center",
        fontweight="bold", color="blue",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

# 目标位置
ax.axvline(x=0.30, color="green", linestyle="-", linewidth=2.5)
ax.text(0.30, 1.15, "Target\nβ=0.30", fontsize=9, ha="center",
        fontweight="bold", color="green",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))

# 任务标注
for name, beta_val, color in [("BEV", 0.28, "#4CAF50"), ("Video", 0.40, "#4CAF50")]:
    ax.text(beta_val, 0.88, name, fontsize=8, ha="center", color=color, fontweight="bold")

ax.set_xlabel("Task Steepness $\\beta$")
ax.set_ylabel("Per-User Gain")
ax.set_title("(b) Gap: Current $\\beta$ vs Golden Zone", fontweight="bold")
ax.set_ylim(0.75, 1.4)
ax.grid(alpha=0.2)

fig.suptitle("Limitation: Current DeepSC $\\beta$=0.044 is Below the Golden Zone — Theory Verified, Practical Effect Requires Steeper Task",
             fontsize=11, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_beta_gap.{ext}"))
    print(f"saved: fig_beta_gap.{ext}")
plt.close()
