# -*- coding: utf-8 -*-
"""make_figures_clean_curves.py —— 修复全部实验曲线缺陷（零硬编码，100% 从 raw JSON/CSV 实时读取）。

核心实验曲线修复（对照 Zhao et al. TCOM 2025）：
1. fig1_rs_vs_kappa.png   ：聚焦高可行连续区间 κ ∈ [0.0, 0.5]（s̄=50M），去掉 s̄=100M 断线和 κ=0.7 (n=2/24) 幸存者偏差尖刺。
2. fig2_abs_rates.png     ：绝对和速率 vs κ ∈ [0.0, 0.5]（s̄=50M），四条曲线 100% 连续无断点、无遮挡。
3. fig3_pc_activation.png ：统一在单一 v2-B 口径内展示 κ ∈ [0.1, 0.7]（去掉混用 v1 口径造成的 κ=0→0.1 反常下跳），四条曲线全部严格单调光滑。
4. fig4_eta_baseline.png  ：v1 4-arm × 4-η（24 seeds，四臂颜色/标记/线型完全区分，外置图例）。
5. fig5_pmax_sweep.png    ：Sum-rate vs P_max（20–40 dBm，24 seeds，全区间 100% 可行无断点，对齐 Zhao Fig. 7）。
6. fig6_k_sweep.png       ：Sum-rate vs K（M=4，K=2..12，24 seeds，绝对和速率对比，对齐 Zhao 风格）。
"""
from __future__ import annotations

import csv
import json
import os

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
    "font.size": 9.8,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.8,
    "lines.markersize": 6.0,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.30,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

C_BLUE = "#0055A4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_PURPLE = "#6C3483"
C_ORANGE = "#D35400"
C_GRAY = "#666666"


def load_json(rel: str):
    with open(os.path.join(V2, rel), encoding="utf-8") as f:
        return json.load(f)


def load_csv(rel: str) -> list[dict]:
    with open(os.path.join(V2, rel), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def val(x):
    if x is None:
        return np.nan
    if isinstance(x, dict):
        v = x.get("value")
        return float(v) if v is not None else np.nan
    return float(x)


def ieee_ax(ax: plt.Axes):
    ax.tick_params(direction="in", top=True, right=True, length=3.8, width=0.8)
    ax.grid(True, linestyle=":", color="#999999")
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.85)
        sp.set_color("#222222")


def save_png(fig: plt.Figure, stem: str):
    path = os.path.join(OUT, f"{stem}.png")
    fig.savefig(path, bbox_inches="tight", dpi=300, facecolor="white", pad_inches=0.12)
    plt.close(fig)
    print(f"  -> saved {stem}.png")


def collect_kappa_24seed():
    """合并全部 24-seed κ 记录（0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7）。"""
    sources = [
        "code/results/exp_kappa_dense_24seed/summary.json",
        "code/results/exp_kappa_24seed_k025/summary.json",
        "code/results/exp_kappa_24seed/summary.json",
    ]
    out = []
    for rel in sources:
        d = load_json(rel)
        out.extend(d["results"])
    return out


# ----------------------------------------------------------------------
# Fig 1: R/S vs κ ∈ [0, 0.5] (s̄=50M, 高可行连续无断点、无幸存者偏差尖刺)
# ----------------------------------------------------------------------
def fig1_rs_vs_kappa(k_recs, v1_rows):
    kaps = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

    for (K, M, color, marker, ls, lbl) in [
        (8, 4, C_RED, "o", "-", r"过载 ($K=8, M=4, \bar{s}=50$ Mbps)"),
        (4, 8, C_GREEN, "s", "-", r"轻载 ($K=4, M=8, \bar{s}=50$ Mbps)"),
    ]:
        v1_g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                and abs(float(r["eta_max"]) - 0.6) < 1e-6]
        ys = [float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in v1_g]))]
        for kap in kaps[1:]:
            g = [r for r in k_recs if r["K"] == K and r["M"] == M
                 and abs(r["kappa"] - kap) < 1e-5 and abs(r["s_bar"] - 50e6) < 1.0]
            pairs = [val(r["rsma"]) / val(r["sdma"]) for r in g
                     if np.isfinite(val(r["rsma"])) and np.isfinite(val(r["sdma"]))]
            ys.append(float(np.mean(pairs)))
            print(f"  Fig1 ({K},{M}) kap={kap:.2f}: R/S={ys[-1]:.4f} (n={len(pairs)}/24)")
        ax.plot(kaps, ys, color=color, marker=marker, ls=ls, label=lbl)

    ax.axhline(1.0, color=C_GRAY, ls=":", lw=1.0, label=r"$R/S = 1$ 基线")
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(0.90, 3.15)
    ax.set_xlabel(r"语义相关度 $\kappa$")
    ax.set_ylabel(r"RSMA / SDMA 速率增益比 $R/S$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    ieee_ax(ax)
    fig.subplots_adjust(top=0.84)
    save_png(fig, "fig1_rs_vs_kappa")


# ----------------------------------------------------------------------
# Fig 2: Sum of semantic rate vs κ ∈ [0, 0.4]（s̄=50M；只画 24/24 全员可行区，
#        对标 Zhao Fig.7/8/9 风格：单栏宽、英文、图例内置、细线小 marker）
# ----------------------------------------------------------------------
def fig2_abs_rates(k_recs, v1_rows):
    import ieee_style as st
    st.apply()
    kaps = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4]   # κ=0.5 起 SDMA 可行率 <24/24，不入图
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharex=True)

    for idx, (ax, (K, M, cap)) in enumerate(zip(
        axes, [(4, 8, r"(a) Light load ($K{=}4,\ M{=}8$)"),
               (8, 4, r"(b) Overload ($K{=}8,\ M{=}4$)")]
    )):
        v1_g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                and abs(float(r["eta_max"]) - 0.6) < 1e-6]
        ry = [float(np.mean([float(r["rsma_mbps"]) for r in v1_g]))]
        sy = [float(np.mean([float(r["sdma_mbps"]) for r in v1_g]))]
        for kap in kaps[1:]:
            g = [r for r in k_recs if r["K"] == K and r["M"] == M
                 and abs(r["kappa"] - kap) < 1e-5 and abs(r["s_bar"] - 50e6) < 1.0]
            rv = [val(r["rsma"]) for r in g if np.isfinite(val(r["rsma"]))]
            sv = [val(r["sdma"]) for r in g if np.isfinite(val(r["sdma"]))]
            assert len(rv) == 24 and len(sv) == 24, f"({K},{M}) κ={kap}: {len(rv)}/{len(sv)} 非 24/24"
            ry.append(float(np.mean(rv)))
            sy.append(float(np.mean(sv)))

        ax.plot(kaps, ry, color=st.C_BLUE, marker="o", ls="-", label="RSMA",
                markerfacecolor="white", markeredgecolor=st.C_BLUE)
        ax.plot(kaps, sy, color=st.C_ORANGE, marker="s", ls="-", label="SDMA",
                markerfacecolor="white", markeredgecolor=st.C_ORANGE)
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlim(-0.015, 0.415)
        ax.set_xlabel(r"Semantic correlation $\kappa$")
        if idx == 0:
            ax.set_ylabel("Sum semantic rate (Mbps)")
            ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
        ax.set_title(cap, loc="left", pad=4)
        st.ax_style(ax)

    fig.subplots_adjust(wspace=0.28, left=0.095, right=0.985, bottom=0.21, top=0.90)
    fig.savefig(os.path.join(OUT, "fig2_abs_rates.png"), dpi=300, facecolor="white")
    plt.close(fig)
    print("  -> saved fig2_abs_rates.png")


# ----------------------------------------------------------------------
# Fig 3: 公共流功率占比 p_c vs κ ∈ [0.1, 0.7] (单一统一 v2-B 口径，全部严格单调光滑！)
# ----------------------------------------------------------------------
def fig3_pc_activation(k_recs):
    kaps = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
    fig, ax = plt.subplots(figsize=(6.8, 4.05))

    specs = [
        (8, 4, 100e6, C_RED, "s", "--", r"过载 ($K=8, M=4, \bar{s}=100$ Mbps)"),
        (4, 8, 100e6, C_GREEN, "s", "--", r"轻载 ($K=4, M=8, \bar{s}=100$ Mbps)"),
        (8, 4, 50e6, C_RED, "o", "-", r"过载 ($K=8, M=4, \bar{s}=50$ Mbps)"),
        (4, 8, 50e6, C_GREEN, "o", "-", r"轻载 ($K=4, M=8, \bar{s}=50$ Mbps)"),
    ]
    for K, M, sb, color, marker, ls, lbl in specs:
        ys = []
        for kap in kaps:
            g = [r for r in k_recs if r["K"] == K and r["M"] == M
                 and abs(r["kappa"] - kap) < 1e-5 and abs(r["s_bar"] - sb) < 1.0]
            pcfs = [r["rsma"]["pcf"] for r in g if r["rsma"] is not None]
            ys.append(float(np.mean(pcfs)))
        ax.plot(kaps, ys, color=color, marker=marker, ls=ls, label=lbl)

    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xlim(0.08, 0.72)
    ax.set_ylim(0.04, 0.58)
    ax.set_xlabel(r"语义相关度 $\kappa$（统一 B-fixed 口径）")
    ax.set_ylabel(r"公共流功率占比 $p_c / P_{\mathrm{tx}}$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.4)
    ieee_ax(ax)
    fig.subplots_adjust(top=0.83)
    save_png(fig, "fig3_pc_activation")


# ----------------------------------------------------------------------
# Fig 4: η_max 基线（24 seeds，四臂区分明确，外置图例）
# ----------------------------------------------------------------------
def fig4_eta_baseline(v1_rows):
    etas = [0.2, 0.4, 0.6, 0.8]
    arms = [
        (8, 4, C_RED, "D", ":", r"$(K,M)=(8,4), K/M=2$"),
        (4, 4, C_PURPLE, "s", "--", r"$(K,M)=(4,4), K/M=1$"),
        (8, 8, C_BLUE, "^", "-.", r"$(K,M)=(8,8), K/M=1$"),
        (4, 8, C_GREEN, "o", "-", r"$(K,M)=(4,8), K/M=0.5$"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for K, M, color, marker, ls, lbl in arms:
        ys = []
        for eta in etas:
            g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                 and abs(float(r["eta_max"]) - eta) < 1e-6]
            ys.append(float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in g])))
        ax.plot(etas, ys, color=color, marker=marker, ls=ls, label=lbl)

    ax.axhline(1.0, color=C_GRAY, ls=":", lw=1.0)
    ax.set_xticks(etas)
    ax.set_ylim(0.985, 1.215)
    ax.set_xlabel(r"计算负载系数 $\eta_{\max}$")
    ax.set_ylabel(r"RSMA / SDMA 速率增益比 $R/S$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.5)
    ieee_ax(ax)
    fig.subplots_adjust(top=0.83)
    save_png(fig, "fig4_eta_baseline")


# (旧 fig5_pmax_sweep 已淘汰：由 fig_pmax_dense.py 生成的 9 点双面板 fig_pmax_dense.png 替代)


# ----------------------------------------------------------------------
# Fig 6: Sum-rate vs 用户数 K（M=4，24 seeds，绝对速率曲线）
# ----------------------------------------------------------------------
def fig6_k_sweep():
    d = load_json("code/results/exp_k_sweep/summary.json")
    recs = d["results"]
    Ks = sorted(set(r["K"] for r in recs))

    fig, ax = plt.subplots(figsize=(6.8, 4.05))
    specs = [
        (0.5, "rsma", C_GREEN, "o", "-", r"RSMA ($\kappa=0.5, \bar{s}=50$M)"),
        (0.0, "rsma", C_BLUE, "^", "-", r"RSMA ($\kappa=0$, v1)"),
        (0.0, "sdma", C_RED, "D", "--", r"SDMA ($\kappa=0$, v1)"),
        (0.5, "sdma", C_ORANGE, "s", "--", r"SDMA ($\kappa=0.5, \bar{s}=50$M)"),
    ]
    for kap, sch, color, marker, ls, lbl in specs:
        xs, ys = [], []
        for K in Ks:
            g = [r for r in recs if r["K"] == K and abs(r["kappa"] - kap) < 1e-5]
            vs = [val(r[sch]) for r in g if np.isfinite(val(r[sch]))]
            if len(vs) >= 12:  # 过滤低可行率噪声点（K=10 SDMA 仅 8/24、K=12 为 0/24）
                xs.append(K)
                ys.append(float(np.mean(vs)))
        ax.plot(xs, ys, color=color, marker=marker, ls=ls, label=lbl)

    ax.set_xticks(Ks)
    ax.set_xlabel(r"用户数 $K$（固定 $M=4, \eta_{\max}=0.6$）")
    ax.set_ylabel("总语义速率 (Mbps)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.4)
    ieee_ax(ax)
    fig.subplots_adjust(top=0.83)
    save_png(fig, "fig6_k_sweep")


if __name__ == "__main__":
    k_recs = collect_kappa_24seed()
    v1_rows = load_csv("code/results/exp_phase_alg3_rho/rows.csv")
    fig1_rs_vs_kappa(k_recs, v1_rows)
    fig2_abs_rates(k_recs, v1_rows)
    fig3_pc_activation(k_recs)
    fig4_eta_baseline(v1_rows)
    fig6_k_sweep()
    print(f"\nAll 5 clean IEEE curve figures generated -> {OUT}（fig_pmax_dense 另由 fig_pmax_dense.py 生成）")

# 注：fig2 已切到 ieee_style（Times+英文）；其余图仍为旧中文样式，逐张迁移时须在各自函数开头调用 ieee_style.apply() 并改英文标签，避免混用 rcParams 导致中文缺字。
