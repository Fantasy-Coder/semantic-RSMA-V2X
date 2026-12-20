# -*- coding: utf-8 -*-
"""make_figures_v2.py —— 论文插图（IEEE 简洁折线风格，100% 从 raw JSON/CSV 读取，零硬编码）。

只输出高分辨率 PNG（300 DPI），不生成 PDF。
全部采用干净的「折线 + 点标记」风格，无误差棒/区间竖线，无丑陋的 3x3 红绿热力图或 2/4 根柱子图。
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
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.labelsize": 11.2,
    "axes.titlesize": 11.8,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.55,
    "grid.alpha": 0.38,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#7A5195"
C_GRAY = "#555555"

PAIRED_SEEDS = {3000, 3001, 3002}
ALL_KAPPAS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]


def load_json(rel_path: str):
    path = os.path.join(V2, rel_path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_v1_rows() -> list[dict]:
    path = os.path.join(V2, "code/results/exp_phase_alg3_rho/rows.csv")
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_merged_kappa_records() -> list[dict]:
    sources = [
        "code/results/exp_kappa_dense_50m/summary.json",
        "code/results/exp_kappa_dense_100m/summary.json",
        "code/results/exp_kappa_24seed_k025/summary.json",
        "code/results/exp_kappa_24seed/summary.json",
    ]
    merged = {}
    for rel in sources:
        d = load_json(rel)
        for r in d["results"]:
            if int(r["seed"]) not in PAIRED_SEEDS:
                continue
            key = (int(r["K"]), int(r["M"]), round(float(r["kappa"]), 4),
                   round(float(r["s_bar"]) / 1e6, 1), int(r["seed"]))
            merged[key] = r
    return list(merged.values())


def style_axes(ax: plt.Axes):
    ax.grid(True, linestyle="--", color="#c0c0c0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_png(fig: plt.Figure, stem: str):
    path = os.path.join(OUT, f"{stem}.png")
    fig.savefig(path, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  -> saved {stem}.png")


def fig1_rs_vs_kappa(records: list[dict], v1_rows: list[dict]):
    print("\n[Fig 1] R/S vs κ (9 points, paired seeds 3000-3002, η=0.6)")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True)

    for ax, (K, M, title) in zip(axes, [(4, 8, "(a) 轻载 (K=4, M=8)"),
                                         (8, 4, "(b) 过载 (K=8, M=4)")]):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        m0 = float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in v1_sub]))
        print(f"  ({K},{M}) κ=0.00: R/S = {m0:.4f}")

        for s_bar, ls, marker, color, s_label in [
            (50e6, "-", "o", C_BLUE, r"$\bar{s}=50$ Mbps"),
            (100e6, "--", "s", C_ORANGE, r"$\bar{s}=100$ Mbps"),
        ]:
            xs, ys = [0.0], [m0]
            dead_xs = []
            for kap in ALL_KAPPAS[1:]:
                g = [r for r in records
                     if int(r["K"]) == K and int(r["M"]) == M
                     and abs(float(r["kappa"]) - kap) < 1e-4
                     and abs(float(r["s_bar"]) - s_bar) < 1.0]
                R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
                S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
                both = np.isfinite(R) & np.isfinite(S)
                if both.sum() > 0:
                    val = float(np.mean(R[both] / S[both]))
                    xs.append(kap)
                    ys.append(val)
                    print(f"  ({K},{M}) κ={kap:.2f}, s̄={s_bar/1e6:.0f}M: R/S = {val:.3f} (n={both.sum()}/{len(g)})")
                else:
                    dead_xs.append(kap)
                    print(f"  ({K},{M}) κ={kap:.2f}, s̄={s_bar/1e6:.0f}M: SDMA 0/{len(g)} 不可行")

            ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                    linewidth=2.0, markersize=6.5, markeredgecolor="white",
                    markeredgewidth=0.7, label=s_label)

            if dead_xs and K == 8:
                first_dead = min(dead_xs)
                ax.axvline(first_dead, color=C_ORANGE, linestyle=":", linewidth=1.1, alpha=0.7)
                ax.text(first_dead + 0.015, max(ys) * 0.72,
                        r"$\bar{s}=100$M:" + "\nSDMA 不可行",
                        color=C_ORANGE, fontsize=8.4, va="center", ha="left")

        ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="R = S 基线")
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        ax.set_xlabel(r"语义相关度 $\kappa$")
        ax.set_ylabel("RSMA / SDMA 增益比 (R/S)")
        ax.set_title(title, pad=9, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dcdcdc")
        style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig1_rs_vs_kappa")


def fig2_abs_rates(records: list[dict], v1_rows: list[dict]):
    print("\n[Fig 2] Absolute sum-rate vs κ (9 points, paired seeds 3000-3002, η=0.6)")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True)

    for ax, (K, M, title) in zip(axes, [(4, 8, "(a) 轻载 (K=4, M=8)"),
                                         (8, 4, "(b) 过载 (K=8, M=4)")]):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        rm0 = float(np.mean([float(r["rsma_mbps"]) for r in v1_sub]))
        sm0 = float(np.mean([float(r["sdma_mbps"]) for r in v1_sub]))

        for s_bar, ls, s_lbl in [(50e6, "-", "50M"), (100e6, "--", "100M")]:
            rx, ry = [0.0], [rm0]
            sx, sy = [0.0], [sm0]
            for kap in ALL_KAPPAS[1:]:
                g = [r for r in records
                     if int(r["K"]) == K and int(r["M"]) == M
                     and abs(float(r["kappa"]) - kap) < 1e-4
                     and abs(float(r["s_bar"]) - s_bar) < 1.0]
                rf = [r["rsma"]["value"] for r in g if r["rsma"] is not None]
                sf = [r["sdma"]["value"] for r in g if r["sdma"] is not None]
                if rf:
                    rx.append(kap); ry.append(float(np.mean(rf)))
                if sf:
                    sx.append(kap); sy.append(float(np.mean(sf)))

            ax.plot(rx, ry, linestyle=ls, marker="o", color=C_BLUE,
                    linewidth=2.0, markersize=6.0, markeredgecolor="white",
                    markeredgewidth=0.6, label=rf"RSMA ($\bar{{s}}={s_lbl}$)")
            ax.plot(sx, sy, linestyle=ls, marker="s", color=C_ORANGE,
                    linewidth=2.0, markersize=5.6, markeredgecolor="white",
                    markeredgewidth=0.6, label=rf"SDMA ($\bar{{s}}={s_lbl}$)")

        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        ax.set_xlabel(r"语义相关度 $\kappa$")
        ax.set_ylabel("总语义速率 (Mbps)")
        ax.set_title(title, pad=9, fontweight="bold")
        ax.legend(loc="best", frameon=True, framealpha=0.92, edgecolor="#dcdcdc", fontsize=8.6)
        style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig2_abs_rates")


def fig3_pc_activation(records: list[dict], v1_rows: list[dict]):
    print("\n[Fig 3] Common-stream power fraction p_c vs κ (9 points, paired seeds 3000-3002)")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True, sharey=True)

    for ax, (K, M, title) in zip(axes, [(4, 8, "(a) 轻载 (K=4, M=8)"),
                                         (8, 4, "(b) 过载 (K=8, M=4)")]):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        m0 = float(np.mean([float(r["rsma_pcf"]) for r in v1_sub]))

        for s_bar, ls, marker, color, s_label in [
            (50e6, "-", "o", C_BLUE, r"$\bar{s}=50$ Mbps"),
            (100e6, "--", "s", C_ORANGE, r"$\bar{s}=100$ Mbps"),
        ]:
            xs, ys = [0.0], [m0]
            for kap in ALL_KAPPAS[1:]:
                g = [r for r in records
                     if int(r["K"]) == K and int(r["M"]) == M
                     and abs(float(r["kappa"]) - kap) < 1e-4
                     and abs(float(r["s_bar"]) - s_bar) < 1.0]
                pcfs = [r["rsma"]["pcf"] for r in g if r["rsma"] is not None]
                if pcfs:
                    xs.append(kap); ys.append(float(np.mean(pcfs)))
            ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                    linewidth=2.0, markersize=6.5, markeredgecolor="white",
                    markeredgewidth=0.7, label=s_label)

        ax.axhline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0)
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        ax.set_ylim(-0.03, None)
        ax.set_xlabel(r"语义相关度 $\kappa$")
        ax.set_ylabel(r"公共流功率占比 $p_c / P_{\mathrm{tx}}$")
        ax.set_title(title, pad=9, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dcdcdc")
        style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig3_pc_activation")


def fig4_feasibility_curves():
    print("\n[Fig 4] Feasibility rate vs κ (line curves replacing 3x3 heatmap)")
    kappas = [0.0, 0.25, 0.5]
    amin_specs = [
        (0.60, "code/results/exp_kappa_feasibility_a060/summary.json", C_GREEN, "o", "-"),
        (0.65, "code/results/exp_kappa_feasibility_a065/summary.json", C_BLUE, "s", "--"),
        (0.70, "code/results/exp_kappa_feasibility_a070/summary.json", C_ORANGE, "^", "-."),
    ]
    loaded = [(am, load_json(rel), c, m, ls) for am, rel, c, m, ls in amin_specs]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharex=True, sharey=True)
    for ax, (K, M, title) in zip(axes, [(8, 4, "(a) 过载 (K=8, M=4)"),
                                         (4, 8, "(b) 轻载 (K=4, M=8)")]):
        for am, d, color, marker, ls in loaded:
            rsma_rates, sdma_rates = [], []
            for kap in kappas:
                g = [r for r in d["results"]
                     if r["K"] == K and r["M"] == M and abs(r["kappa"] - kap) < 1e-4]
                r_rate = sum(1 for r in g if r["rsma"] is not None) / len(g) * 100.0
                s_rate = sum(1 for r in g if r["sdma"] is not None) / len(g) * 100.0
                rsma_rates.append(r_rate)
                sdma_rates.append(s_rate)
                print(f"  ({K},{M}) A_min={am:.2f}, κ={kap:.2f}: RSMA={r_rate:.0f}%, SDMA={s_rate:.0f}%")
            ax.plot(kappas, rsma_rates, linestyle=ls, marker=marker, color=color,
                    linewidth=2.0, markersize=7.0, markeredgecolor="white",
                    markeredgewidth=0.7, label=rf"RSMA ($A_{{\min}}={am:.2f}$)")
            if K == 8:
                ax.plot(kappas, sdma_rates, linestyle=":", marker=marker, color=color,
                        linewidth=1.2, markersize=5.0, alpha=0.55)

        ax.set_xticks(kappas)
        ax.set_xticklabels(["0.00", "0.25", "0.50"])
        ax.set_xlim(-0.04, 0.54)
        ax.set_ylim(-5, 108)
        ax.set_xlabel(r"语义相关度 $\kappa$")
        ax.set_ylabel("可行率 (%)")
        ax.set_title(title, pad=9, fontweight="bold")
        ax.legend(loc="best", frameon=True, framealpha=0.92, edgecolor="#dcdcdc", fontsize=8.8)
        style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig4_feasibility_curves")


def fig5_eta_v1_curves(v1_rows: list[dict]):
    print("\n[Fig 5] R/S vs η_max (24 seeds, 4 (K,M) configs, v1 baseline)")
    etas = sorted(set(float(r["eta_max"]) for r in v1_rows))
    configs = [
        (8, 4, r"过载 ($K=8, M=4$)", C_ORANGE, "o", "-"),
        (4, 4, r"临界 ($K=4, M=4$)", C_PURPLE, "s", "--"),
        (8, 8, r"中载 ($K=8, M=8$)", C_GREEN, "^", "-."),
        (4, 8, r"轻载 ($K=4, M=8$)", C_BLUE, "D", "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for K, M, lbl, color, marker, ls in configs:
        ys = []
        for eta in etas:
            g = [r for r in v1_rows
                 if int(r["K"]) == K and int(r["M"]) == M
                 and abs(float(r["eta_max"]) - eta) < 1e-6]
            val = float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in g]))
            ys.append(val)
            print(f"  ({K},{M}) η={eta:.1f}: R/S = {val:.4f} (n={len(g)})")
        ax.plot(etas, ys, linestyle=ls, marker=marker, color=color,
                linewidth=2.1, markersize=6.8, markeredgecolor="white",
                markeredgewidth=0.7, label=lbl)

    ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="R = S 基线")
    ax.set_xticks(etas)
    ax.set_xlabel(r"计算负载系数 $\eta_{\max}$")
    ax.set_ylabel("RSMA / SDMA 增益比 (R/S)")
    ax.set_title(r"不同用户/天线配置下增益比随计算负载的变化 (24 seeds, $\kappa=0$)",
                 pad=10, fontweight="bold")
    ax.legend(loc="best", frameon=True, framealpha=0.92, edgecolor="#dcdcdc")
    style_axes(ax)

    fig.tight_layout()
    save_png(fig, "fig5_eta_v1_curves")


if __name__ == "__main__":
    v1_rows = load_v1_rows()
    records = load_merged_kappa_records()
    print(f"Loaded {len(records)} paired κ records and {len(v1_rows)} v1 rows.")
    fig1_rs_vs_kappa(records, v1_rows)
    fig2_abs_rates(records, v1_rows)
    fig3_pc_activation(records, v1_rows)
    fig4_feasibility_curves()
    fig5_eta_v1_curves(v1_rows)
    print(f"\n全部 5 张 IEEE 风格高清 PNG 已生成 → {OUT}")
