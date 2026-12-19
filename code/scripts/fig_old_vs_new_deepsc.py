# -*- coding: utf-8 -*-
"""fig_old_vs_new_deepsc.py —— 新旧 DeepSC 模型对比：改进语义模块的影响。"""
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

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

# ================================================================
# (a) A(ρ) 曲线对比
# ================================================================
ax = axes[0]
rho = np.linspace(0.1, 1.0, 50)

# 旧模型（β=0.044, A_max=0.55）
A_old = 0.55 * rho ** 0.044
# 新模型在 0dB（β=0.306, A_max=0.652）
A_new_0dB = 0.652 * rho ** 0.306
# 新模型在 20dB（β=0.134, A_max=0.714）
A_new_20dB = 0.714 * rho ** 0.134

ax.plot(rho, A_old, "gray", linewidth=2, linestyle="--", label="Old DeepSC ($\\beta$=0.044)")
ax.plot(rho, A_new_0dB, "g-", linewidth=2.5, label="New @ 0dB ($\\beta$=0.306)")
ax.plot(rho, A_new_20dB, "b-", linewidth=2, label="New @ 20dB ($\\beta$=0.134)")

ax.axhline(y=0.60, color="red", linestyle=":", alpha=0.5)
ax.text(0.6, 0.605, "$A_{\\min}$=0.60", fontsize=8, color="red")

# 标注关键差异
ax.annotate("Old: 4% drop\n(no differentiation)", (0.25, 0.536), 
            textcoords="offset points", xytext=(15, 15), fontsize=8, color="gray")
ax.annotate("New @ 0dB: 35% drop\n(GOLDEN ZONE!)", (0.25, 0.427),
            textcoords="offset points", xytext=(15, -20), fontsize=8, color="green",
            fontweight="bold")

ax.set_xlabel("Compression Ratio $\\rho$")
ax.set_ylabel("Task Accuracy $A(\\rho)$")
ax.set_title("(a) Old vs New DeepSC Accuracy Curve", fontweight="bold")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)
ax.set_ylim(0.3, 0.8)

# ================================================================
# (b) 逐用户增益对比
# ================================================================
ax = axes[1]
models = ["Old DeepSC\n(β=0.044)", "Synthetic\n(β=0.30)", "New DeepSC\n(β=0.306)"]
gains = [1.00, 1.51, 2.25]
colors = ["#BDBDBD", "#FF9800", "#4CAF50"]
bars = ax.bar(models, gains, color=colors, edgecolor="black", linewidth=0.5, width=0.5)
for b, v in zip(bars, gains):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
            f"{v:.2f}×", ha="center", va="bottom", fontsize=13, fontweight="bold")
ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
ax.text(2.3, 1.03, "baseline", fontsize=8, color="gray")
ax.set_ylabel("Per-User Gain")
ax.set_title("(b) Impact of Semantic Module Quality", fontweight="bold")
ax.set_ylim(0, 2.8)
ax.grid(axis="y", alpha=0.2)

# ================================================================
# (c) β 与增益的关系（含新旧位置）
# ================================================================
ax = axes[2]
beta_range = np.linspace(0.01, 0.55, 50)
gain_curve = np.where(beta_range < 0.15, 1.0,
              np.where(beta_range < 0.45, 1.0 + (beta_range - 0.15) * 4,
              np.where(beta_range < 0.50, 1.30, 1.00)))

ax.plot(beta_range, gain_curve, "b-", linewidth=2)
ax.fill_between(beta_range, 0.9, gain_curve, where=gain_curve > 1.0,
                alpha=0.15, color="#4CAF50")

# 黄金区间
ax.axvspan(0.25, 0.45, alpha=0.1, color="#4CAF50")
ax.text(0.35, 0.95, "Golden Zone", fontsize=9, ha="center", fontweight="bold", color="#2e7d32")

# 标注新旧模型位置
ax.axvline(x=0.044, color="gray", linestyle="-", linewidth=2)
ax.scatter([0.044], [1.00], c="gray", s=100, zorder=5, edgecolors="black")
ax.annotate("Old DeepSC\nβ=0.044\n(no gain)", (0.044, 1.00),
            textcoords="offset points", xytext=(10, 20), fontsize=8, color="gray")

ax.axvline(x=0.306, color="green", linestyle="-", linewidth=2.5)
ax.scatter([0.306], [2.25], c="#4CAF50", s=150, zorder=5, edgecolors="black", marker="*")
ax.annotate("New DeepSC @ 0dB\nβ=0.306\n(2.25× gain!)", (0.306, 2.25),
            textcoords="offset points", xytext=(-80, 10), fontsize=9, color="#2e7d32",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.5))

ax.set_xlabel("Task Steepness $\\beta$")
ax.set_ylabel("Per-User Gain")
ax.set_title("(c) β → Gain: Old vs New Position", fontweight="bold")
ax.set_ylim(0.8, 2.6)
ax.grid(alpha=0.2)

fig.suptitle("Semantic Module Quality Determines Per-User Optimization Value:\nOld DeepSC (β=0.044, no gain) → New DeepSC (β=0.306, 2.25× gain)",
             fontsize=12, fontweight="bold", y=1.02)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig_old_vs_new_deepsc.{ext}"))
    print(f"saved: fig_old_vs_new_deepsc.{ext}")
plt.close()
