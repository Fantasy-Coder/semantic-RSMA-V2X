# -*- coding: utf-8 -*-
"""make_figures_v2.py —— 修正 fig1 遮挡/断点标注 与 fig4 重叠/无图例问题。"""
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
    "legend.fontsize": 8.9,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.55,
    "grid.alpha": 0.35,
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
    with open(os.path.join(V2, rel_path), encoding="utf-8") as f:
        return json.load(f)


def load_v1_rows() -> list[dict]:
    with open(os.path.join(V2, "code/results/exp_phase_alg3_rho/rows.csv"), encoding="utf-8-sig") as f:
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
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), sharex=True)

    for ax, (K, M, title) in zip(axes, [(4, 8, "(a) 轻载 (K=4, M=8)"),
                                         (8, 4, "(b) 过载 (K=8, M=4)")]):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        m0 = float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in v1_sub]))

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
                    xs.append(kap)
                    ys.append(float(np.mean(R[both] / S[both])))
                else:
                    dead_xs.append(kap)

            ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                    linewidth=2.0, markersize=6.5, markeredgecolor="white",
                    markeredgewidth=0.7, label=s_label, zorder=4)

            if dead_xs and K == 8:
                first_dead = min(dead_xs)
                # 浅橙色背景阴影清楚标示 SDMA 无可行解区间（不是画图断线）
                ax.axvspan(first_dead - 0.02, 0.74, color=C_ORANGE, alpha=0.06, zorder=1)
                ax.axvline(first_dead - 0.02, color=C_ORANGE, linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)
                ax.text(0.54, 4.95,
                        r"$\bar{s}=100$ Mbps 不可行区" + "\n" + r"(SDMA 0/3，无 $R/S$ 定义)",
                        color=C_ORANGE, fontsize=8.5, va="center", ha="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ORANGE, alpha=0.9, lw=0.8),
                        zorder=5)

        ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="R = S 基线", zorder=2)
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        if K == 8:
            ax.set_ylim(0.75, 6.2)
        ax.set_xlabel(r"语义相关度 $\kappa$")
        ax.set_ylabel("RSMA / SDMA 增益比 (R/S)")
        ax.set_title(title, pad=9, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#dcdcdc")
        style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig1_rs_vs_kappa")


def fig4_feasibility_curves():
    """彻底消除重叠和无图例虚线：
    (a) 过载：RSMA 三条重合 → 合并为 1 条清晰蓝线并注明；SDMA 三条独立虚线全部进图例。
    (b) 轻载：SDMA 三条重合 → 合并为 1 条清晰橙线并注明；RSMA 三条独立曲线全部进图例。
    """
    kappas = [0.0, 0.25, 0.5]
    amin_specs = [
        (0.60, "code/results/exp_kappa_feasibility_a060/summary.json", C_GREEN, "o", "-"),
        (0.65, "code/results/exp_kappa_feasibility_a065/summary.json", C_PURPLE, "s", "--"),
        (0.70, "code/results/exp_kappa_feasibility_a070/summary.json", C_ORANGE, "^", "-."),
    ]
    loaded = [(am, load_json(rel), c, m, ls) for am, rel, c, m, ls in amin_specs]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.15), sharex=True, sharey=True)

    # (a) 过载 (K=8, M=4)
    ax = axes[0]
    rsma_84 = []
    for am, d, color, marker, ls in loaded:
        r_vals, s_vals = [], []
        for kap in kappas:
            g = [r for r in d["results"] if r["K"] == 8 and r["M"] == 4 and abs(r["kappa"] - kap) < 1e-4]
            r_vals.append(sum(1 for r in g if r["rsma"] is not None) / len(g) * 100.0)
            s_vals.append(sum(1 for r in g if r["sdma"] is not None) / len(g) * 100.0)
        rsma_84.append(r_vals)
        ax.plot(kappas, s_vals, linestyle=ls, marker=marker, color=color,
                linewidth=1.9, markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.7, label=rf"SDMA ($A_{{\min}}={am:.2f}$)")
    # 若 RSMA 三档完全一致，只画 1 条干净主线
    assert all(rv == rsma_84[0] for rv in rsma_84)
    ax.plot(kappas, rsma_84[0], linestyle="-", marker="D", color=C_BLUE,
            linewidth=2.4, markersize=6.8, markeredgecolor="white",
            markeredgewidth=0.8, label=r"RSMA ($A_{\min}=0.60/0.65/0.70$ 重合)", zorder=5)
    ax.set_xticks(kappas)
    ax.set_xticklabels(["0.00", "0.25", "0.50"])
    ax.set_xlim(-0.04, 0.54)
    ax.set_ylim(-6, 110)
    ax.set_xlabel(r"语义相关度 $\kappa$")
    ax.set_ylabel("可行率 (%)")
    ax.set_title("(a) 过载 (K=8, M=4)  [4 seeds]", pad=9, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#dcdcdc")
    style_axes(ax)

    # (b) 轻载 (K=4, M=8)
    ax = axes[1]
    sdma_48 = []
    for am, d, color, marker, ls in loaded:
        r_vals, s_vals = [], []
        for kap in kappas:
            g = [r for r in d["results"] if r["K"] == 4 and r["M"] == 8 and abs(r["kappa"] - kap) < 1e-4]
            r_vals.append(sum(1 for r in g if r["rsma"] is not None) / len(g) * 100.0)
            s_vals.append(sum(1 for r in g if r["sdma"] is not None) / len(g) * 100.0)
        sdma_48.append(s_vals)
        ax.plot(kappas, r_vals, linestyle=ls, marker=marker, color=color,
                linewidth=1.9, markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.7, label=rf"RSMA ($A_{{\min}}={am:.2f}$)")
    assert all(sv == sdma_48[0] for sv in sdma_48)
    ax.plot(kappas, sdma_48[0], linestyle="-", marker="D", color=C_BLUE,
            linewidth=2.4, markersize=6.8, markeredgecolor="white",
            markeredgewidth=0.8, label=r"SDMA ($A_{\min}=0.60/0.65/0.70$ 重合)", zorder=5)
    ax.set_xticks(kappas)
    ax.set_xticklabels(["0.00", "0.25", "0.50"])
    ax.set_xlim(-0.04, 0.54)
    ax.set_xlabel(r"语义相关度 $\kappa$")
    ax.set_title("(b) 轻载 (K=4, M=8)  [4 seeds]", pad=9, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#dcdcdc")
    style_axes(ax)

    fig.tight_layout(w_pad=2.4)
    save_png(fig, "fig4_feasibility_curves")


if __name__ == "__main__":
    v1_rows = load_v1_rows()
    records = load_merged_kappa_records()
    fig1_rs_vs_kappa(records, v1_rows)
    fig4_feasibility_curves()
    print("Fixed fig1 and fig4 successfully!")
