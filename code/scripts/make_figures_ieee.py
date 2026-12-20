# -*- coding: utf-8 -*-
"""make_figures_ieee.py —— 严格按 IEEE Transactions 规范重绘全部 5 张 PNG 图。

规范要点：
- 四边框（top/right 保留），刻度线全部朝内（direction='in'）
- 细线（1.5–1.6 pt）、小而清晰的标记（5.5 pt）、克制色盲友好配色
- 图例统一置于子图上方（bbox_to_anchor 居中外置，frameon=False），零遮挡数据
- 去掉所有突兀的文字气泡/框标注（不可行区仅用极淡底纹示意，解释写入论文图注）
- 仅输出 300 DPI PNG，不生成 PDF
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
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.0,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.5,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.30,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# IEEE 克制学术配色
C_BLUE = "#0055A4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_PURPLE = "#6C3483"
C_GRAY = "#666666"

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


def ieee_axes(ax: plt.Axes):
    ax.tick_params(direction="in", top=True, right=True, length=3.5, width=0.75)
    ax.grid(True, linestyle=":", color="#999999")
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_color("#222222")


def save_png(fig: plt.Figure, stem: str):
    path = os.path.join(OUT, f"{stem}.png")
    fig.savefig(path, bbox_inches="tight", dpi=300, facecolor="white", pad_inches=0.12)
    plt.close(fig)
    print(f"  -> saved {stem}.png")


# ----------------------------------------------------------------------
# Fig 1: R/S vs κ（IEEE 四边框 + 顶部共享无遮挡图例 + 极淡不可行区底纹）
# ----------------------------------------------------------------------
def fig1_rs_vs_kappa(records: list[dict], v1_rows: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.65), sharex=True)
    handles, labels = [], []

    for idx, (ax, (K, M, cap)) in enumerate(zip(
        axes, [(4, 8, r"(a) 轻载 ($K=4, M=8$)"), (8, 4, r"(b) 过载 ($K=8, M=4$)")]
    )):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        m0 = float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in v1_sub]))

        for s_bar, ls, marker, color, s_label in [
            (50e6, "-", "o", C_BLUE, r"$\bar{s}=50$ Mbps"),
            (100e6, "--", "s", C_RED, r"$\bar{s}=100$ Mbps"),
        ]:
            xs, ys, dead = [0.0], [m0], []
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
                    dead.append(kap)

            ln, = ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                          markerfacecolor="white", markeredgewidth=1.3, label=s_label)
            if idx == 0:
                handles.append(ln); labels.append(s_label)

            if dead and K == 8:
                # 极淡灰色底纹标识无 SDMA 可行解区间，无杂乱文字框
                ax.axvspan(min(dead) - 0.025, 0.74, color="#eeeeee", alpha=0.85, zorder=0)
                ax.axvline(min(dead) - 0.025, color="#aaaaaa", linestyle="--", linewidth=0.8, zorder=1)

        ln0 = ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0, label=r"$R/S=1$ 基线")
        if idx == 0:
            handles.append(ln0); labels.append(r"$R/S=1$ 基线")

        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        if K == 4:
            ax.set_ylim(0.985, 1.155)
        else:
            ax.set_ylim(0.75, 6.15)
        ax.set_xlabel(r"语义相关度 $\kappa$" + "\n" + cap)
        if idx == 0:
            ax.set_ylabel(r"速率增益比 $R/S$")
        else:
            ax.set_ylabel(r"速率增益比 $R/S$")
        ieee_axes(ax)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=3, frameon=False)
    fig.subplots_adjust(wspace=0.25, top=0.88)
    save_png(fig, "fig1_rs_vs_kappa")


# ----------------------------------------------------------------------
# Fig 2: 绝对语义和速率 vs κ（顶部共享图例，零遮挡）
# ----------------------------------------------------------------------
def fig2_abs_rates(records: list[dict], v1_rows: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.65), sharex=True)
    handles, labels = [], []

    for idx, (ax, (K, M, cap)) in enumerate(zip(
        axes, [(4, 8, r"(a) 轻载 ($K=4, M=8$)"), (8, 4, r"(b) 过载 ($K=8, M=4$)")]
    )):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        rm0 = float(np.mean([float(r["rsma_mbps"]) for r in v1_sub]))
        sm0 = float(np.mean([float(r["sdma_mbps"]) for r in v1_sub]))

        for s_bar, ls, s_lbl in [(50e6, "-", "50"), (100e6, "--", "100")]:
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

            l1, = ax.plot(rx, ry, linestyle=ls, marker="o", color=C_BLUE,
                          markerfacecolor="white", markeredgewidth=1.2,
                          label=rf"RSMA ($\bar{{s}}={s_lbl}$ Mbps)")
            l2, = ax.plot(sx, sy, linestyle=ls, marker="s", color=C_RED,
                          markerfacecolor="white", markeredgewidth=1.2,
                          label=rf"SDMA ($\bar{{s}}={s_lbl}$ Mbps)")
            if idx == 0:
                handles.extend([l1, l2])
                labels.extend([l1.get_label(), l2.get_label()])

        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        ax.set_xlabel(r"语义相关度 $\kappa$" + "\n" + cap)
        ax.set_ylabel("总语义速率 (Mbps)")
        ieee_axes(ax)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=4, frameon=False, columnspacing=1.3)
    fig.subplots_adjust(wspace=0.26, top=0.88)
    save_png(fig, "fig2_abs_rates")


# ----------------------------------------------------------------------
# Fig 3: 公共流功率占比 p_c / P_tx vs κ（顶部共享图例，零遮挡）
# ----------------------------------------------------------------------
def fig3_pc_activation(records: list[dict], v1_rows: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.65), sharex=True, sharey=True)
    handles, labels = [], []

    for idx, (ax, (K, M, cap)) in enumerate(zip(
        axes, [(4, 8, r"(a) 轻载 ($K=4, M=8$)"), (8, 4, r"(b) 过载 ($K=8, M=4$)")]
    )):
        v1_sub = [r for r in v1_rows
                  if int(r["K"]) == K and int(r["M"]) == M
                  and abs(float(r["eta_max"]) - 0.6) < 1e-6
                  and int(r["seed"]) in PAIRED_SEEDS]
        m0 = float(np.mean([float(r["rsma_pcf"]) for r in v1_sub]))

        for s_bar, ls, marker, color, s_label in [
            (50e6, "-", "o", C_BLUE, r"$\bar{s}=50$ Mbps"),
            (100e6, "--", "s", C_RED, r"$\bar{s}=100$ Mbps"),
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
            ln, = ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                          markerfacecolor="white", markeredgewidth=1.3, label=s_label)
            if idx == 0:
                handles.append(ln); labels.append(s_label)

        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_xlim(-0.03, 0.74)
        ax.set_ylim(-0.02, 0.65)
        ax.set_xlabel(r"语义相关度 $\kappa$" + "\n" + cap)
        if idx == 0:
            ax.set_ylabel(r"公共流功率占比 $p_c / P_{\mathrm{tx}}$")
        ieee_axes(ax)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=2, frameon=False)
    fig.subplots_adjust(wspace=0.14, top=0.88)
    save_png(fig, "fig3_pc_activation")


# ----------------------------------------------------------------------
# Fig 4: 可行率 vs κ（图例置于各自上方，无遮挡、无重叠花斑线）
# ----------------------------------------------------------------------
def fig4_feasibility_curves():
    kappas = [0.0, 0.25, 0.5]
    amin_specs = [
        (0.60, "code/results/exp_kappa_feasibility_a060/summary.json", C_GREEN, "o", "-"),
        (0.65, "code/results/exp_kappa_feasibility_a065/summary.json", C_PURPLE, "s", "--"),
        (0.70, "code/results/exp_kappa_feasibility_a070/summary.json", C_RED, "^", "-."),
    ]
    loaded = [(am, load_json(rel), c, m, ls) for am, rel, c, m, ls in amin_specs]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=True, sharey=True)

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
                markerfacecolor="white", markeredgewidth=1.2, label=rf"SDMA ($A_{{\min}}={am:.2f}$)")
    ax.plot(kappas, rsma_84[0], linestyle="-", marker="D", color=C_BLUE,
            linewidth=2.0, markerfacecolor=C_BLUE, label="RSMA (三档重合)")
    ax.set_xticks(kappas); ax.set_xticklabels(["0.00", "0.25", "0.50"])
    ax.set_xlim(-0.04, 0.54); ax.set_ylim(-6, 108)
    ax.set_xlabel(r"语义相关度 $\kappa$" + "\n" + r"(a) 过载 ($K=8, M=4$)")
    ax.set_ylabel("可行率 (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.3)
    ieee_axes(ax)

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
                markerfacecolor="white", markeredgewidth=1.2, label=rf"RSMA ($A_{{\min}}={am:.2f}$)")
    ax.plot(kappas, sdma_48[0], linestyle="-", marker="D", color=C_BLUE,
            linewidth=2.0, markerfacecolor=C_BLUE, label="SDMA (三档重合)")
    ax.set_xticks(kappas); ax.set_xticklabels(["0.00", "0.25", "0.50"])
    ax.set_xlim(-0.04, 0.54)
    ax.set_xlabel(r"语义相关度 $\kappa$" + "\n" + r"(b) 轻载 ($K=4, M=8$)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.3)
    ieee_axes(ax)

    fig.subplots_adjust(wspace=0.14, top=0.82)
    save_png(fig, "fig4_feasibility_curves")


# ----------------------------------------------------------------------
# Fig 5: R/S vs η_max（24 seeds，顶部外置图例，零遮挡）
# ----------------------------------------------------------------------
def fig5_eta_v1_curves(v1_rows: list[dict]):
    etas = sorted(set(float(r["eta_max"]) for r in v1_rows))
    configs = [
        (8, 4, r"$K=8, M=4$ (过载)", C_RED, "o", "-"),
        (4, 4, r"$K=4, M=4$ (临界)", C_PURPLE, "s", "--"),
        (8, 8, r"$K=8, M=8$ (中载)", C_GREEN, "^", "-."),
        (4, 8, r"$K=4, M=8$ (轻载)", C_BLUE, "D", "-"),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for K, M, lbl, color, marker, ls in configs:
        ys = []
        for eta in etas:
            g = [r for r in v1_rows
                 if int(r["K"]) == K and int(r["M"]) == M
                 and abs(float(r["eta_max"]) - eta) < 1e-6]
            ys.append(float(np.mean([float(r["rsma_mbps"]) / float(r["sdma_mbps"]) for r in g])))
        ax.plot(etas, ys, linestyle=ls, marker=marker, color=color,
                markerfacecolor="white", markeredgewidth=1.25, label=lbl)

    ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax.set_xticks(etas)
    ax.set_ylim(0.985, 1.215)
    ax.set_xlabel(r"计算负载系数 $\eta_{\max}$")
    ax.set_ylabel(r"速率增益比 $R/S$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, frameon=False, columnspacing=1.6)
    ieee_axes(ax)
    fig.subplots_adjust(top=0.84)
    save_png(fig, "fig5_eta_v1_curves")


if __name__ == "__main__":
    v1_rows = load_v1_rows()
    records = load_merged_kappa_records()
    fig1_rs_vs_kappa(records, v1_rows)
    fig2_abs_rates(records, v1_rows)
    fig3_pc_activation(records, v1_rows)
    fig4_feasibility_curves()
    fig5_eta_v1_curves(v1_rows)
    print(f"All 5 IEEE-style PNG figures regenerated -> {OUT}")
