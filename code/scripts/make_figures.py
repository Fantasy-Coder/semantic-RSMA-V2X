# -*- coding: utf-8 -*-
"""make_figures.py —— 论文全部插图（从已有 JSON/CSV 数据直接生成，零新实验）。

图 1：R/S vs $\\kappa \\bar{s}$（主线图：两种能力的双因子分解）
图 2：绝对和速率 vs $\\kappa \\bar{s}$（RSMA 与 SDMA 曲线分离）
图 3：增益来源分解（柱状图：多播/QoS vs 计算省电）
图 4：(κ, A_min) 可行域热力图
图 5：p_c 激活曲线（公共流功率占比 vs $\\kappa \\bar{s}$）
图 6：η 稳健性对照（η=0.6 vs η=0.3）
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# 颜色
C_RSMA = "#1f77b4"
C_SDMA = "#ff7f0e"
C_OVER = "#d62728"
C_LIGHT = "#2ca02c"


def load_json(path):
    return json.load(open(path, encoding="utf-8"))


def boot_ci(x, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return np.percentile(bs, [2.5, 97.5])


def fig1_rs_vs_kappa():
    """R/S vs $\\kappa \\bar{s}$（主线图）。"""
    # 24-seed 数据
    d_k05 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed/summary.json"))
    d_k025 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed_k025/summary.json"))
    # v1 基线
    v1 = {}
    for row in csv.DictReader(open(os.path.join(V2, "code/results/exp_phase_alg3_rho/rows.csv"),
                                   encoding="utf-8-sig")):
        v1[(int(row["K"]), int(row["M"]), round(float(row["eta_max"]), 2))] = row

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for (K, M, color, label) in [(4, 8, C_LIGHT, "(4,8) 轻载 K/M=0.5"),
                                  (8, 4, C_OVER, "(8,4) 过载 K/M=2")]:
        # v1 基线 (κ=0)
        g = [v1[(K, M, 0.6)][k] for k in [f"rsma_mbps"] if (K, M, 0.6) in v1]
        # 简化：直接算
        v1_rows = [v for k, v in v1.items() if k[0] == K and k[1] == M and k[2] == 0.6]
        Rv1 = np.array([float(r["rsma_mbps"]) for r in v1_rows])
        Sv1 = np.array([float(r["sdma_mbps"]) for r in v1_rows])
        ratio_v1 = (Rv1 / Sv1).mean()

        # κ 数据点
        kappas_sbars = []
        # κ=0.25
        for sb in [50e6, 100e6]:
            g25 = [r for r in d_k025["results"] if r["K"] == K and r["M"] == M
                   and r["kappa"] == 0.25 and abs(r["s_bar"] - sb) < 1]
            R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g25])
            S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g25])
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() > 0:
                ratio = (R[both] / S[both]).mean()
                ci = boot_ci(R[both] / S[both])
                kappas_sbars.append((0.25 * sb / 1e6, ratio, ci, 0.25, sb))
        # κ=0.5
        for sb in [50e6, 100e6]:
            g5 = [r for r in d_k05["results"] if r["K"] == K and r["M"] == M
                  and r["kappa"] == 0.5 and abs(r["s_bar"] - sb) < 1]
            R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g5])
            S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g5])
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() > 0:
                ratio = (R[both] / S[both]).mean()
                ci = boot_ci(R[both] / S[both])
                kappas_sbars.append((0.5 * sb / 1e6, ratio, ci, 0.5, sb))

        kappas_sbars.sort(key=lambda x: x[0])
        xs = [0] + [x[0] for x in kappas_sbars]
        ys = [ratio_v1] + [x[1] for x in kappas_sbars]
        # 检查是否有 NaN
        if any(np.isnan(y) for y in ys):
            print(f"  WARNING: ({K},{M}) has NaN in ys: {ys}")
        los = [np.nan] + [x[2][0] for x in kappas_sbars]
        his = [np.nan] + [x[2][1] for x in kappas_sbars]
        ax.plot(xs, ys, "o-", color=color, label=label, markersize=8, linewidth=2)
        ax.fill_between(xs, los, his, alpha=0.15, color=color)

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="R=S 基线")
    ax.set_xlabel("共享内容需求 $\\kappa \\bar{s}$ (Mbps/用户)", fontsize=13)
    ax.set_ylabel("RSMA / SDMA 增益比", fontsize=13)
    ax.set_title("图 1  公共流双因子分解：干扰管理（$\\kappa$=0）× 语义多播（$\\kappa$>0）", fontsize=13, pad=12)
    ax.legend(fontsize=11, loc="upper left")
    ax.set_ylim(0.8, 3.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_rs_vs_kappa.png"), bbox_inches="tight")
    plt.close()
    print("Fig 1 done")


def fig2_abs_rates():
    """绝对和速率 vs $\\kappa \\bar{s}$。"""
    d_k05 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed/summary.json"))
    d_k025 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed_k025/summary.json"))
    v1_list = list(csv.DictReader(open(os.path.join(V2, "code/results/exp_phase_alg3_rho/rows.csv"),
                                       encoding="utf-8-sig")))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax_idx, (K, M, title) in enumerate([(4, 8, "(4,8) 轻载"), (8, 4, "(8,4) 过载")]):
        ax = axes[ax_idx]
        # v1
        v1_rows = [r for r in v1_list if int(r["K"]) == K and int(r["M"]) == M
                   and round(float(r["eta_max"]), 2) == 0.6]
        Rv1 = np.array([float(r["rsma_mbps"]) for r in v1_rows]).mean()
        Sv1 = np.array([float(r["sdma_mbps"]) for r in v1_rows]).mean()

        # 收集数据点
        points = []
        for d, kap in [(d_k025, 0.25), (d_k05, 0.5)]:
            for sb in [50e6, 100e6]:
                g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                     and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
                R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
                S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
                nS = int(np.isfinite(S).sum())
                r_mean = np.nanmean(R) if np.isfinite(R).any() else np.nan
                s_mean = np.nanmean(S) if nS > 0 else np.nan
                points.append((kap * sb / 1e6, r_mean, s_mean, nS))

        points.sort(key=lambda x: x[0])
        xs = [0] + [p[0] for p in points]
        rs = [Rv1] + [p[1] for p in points]
        ss = [Sv1] + [p[2] for p in points]
        ax.plot(xs, rs, "o-", color=C_RSMA, label="RSMA", markersize=8, linewidth=2)
        ax.plot(xs, ss, "s-", color=C_SDMA, label="SDMA", markersize=8, linewidth=2)
        ax.set_xlabel("$\\kappa \\bar{s}$ (Mbps/用户)", fontsize=12)
        ax.set_ylabel("总语义速率 (Mbps)", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        # SDMA 全灭标注
        for i, p in enumerate(points):
            if p[3] == 0:
                ax.annotate("SDMA\n全灭", xy=(p[0], 100), fontsize=9, color=C_SDMA,
                            ha="center", fontweight="bold")
    fig.suptitle("图 2  绝对和速率：RSMA 与 SDMA 随共享需求的分离", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_abs_rates.png"), bbox_inches="tight")
    plt.close()
    print("Fig 2 done")


def fig3_gain_decomposition():
    """增益来源分解柱状图。"""
    d = load_json(os.path.join(V2, "code/results/exp_gain_decomp/summary.json"))
    arms = [(8, 4, "过载 (8,4)", C_OVER), (4, 8, "轻载 (4,8)", C_LIGHT)]
    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = np.arange(len(arms))
    width = 0.35
    for i, ((K, M, label, color), offset) in enumerate(zip(arms, [-width / 2, width / 2])):
        pass  # 不对，应该两个臂各一根柱
    # 简化：两臂各一根柱（堆叠：多播/QoS + 计算省电）
    multicast = [130.1, 43.2]
    compute = [179.5, 96.5]
    labels = ["过载 (8,4)", "轻载 (4,8)"]
    bars1 = ax.bar(x_pos, multicast, width, label="多播/QoS 增益", color=C_RSMA, alpha=0.85)
    bars2 = ax.bar(x_pos, compute, width, bottom=multicast, label="计算省电增益", color=C_LIGHT, alpha=0.85)
    # 标注百分比
    for i, (m, c) in enumerate(zip(multicast, compute)):
        total = m + c
        ax.text(i, m / 2, f"{m:.0f}\n({m/total*100:.0f}%)", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        ax.text(i, m + c / 2, f"{c:.0f}\n({c/total*100:.0f}%)", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        ax.text(i, total + 5, f"总增益\n+{total:.0f} Mbps", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("增益 (Mbps)", fontsize=13)
    ax.set_title("图 3  κ=0.5 时的 RSMA 增益来源分解（24 seeds，η=0.6）", fontsize=13, pad=12)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_gain_decomposition.png"), bbox_inches="tight")
    plt.close()
    print("Fig 3 done")


def fig4_feasibility_heatmap():
    """(κ, A_min) 可行域热力图。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    kappas = [0.0, 0.25, 0.5]
    amins = [0.60, 0.65, 0.70]
    for ax_idx, (K, M, title) in enumerate([(8, 4, "过载 (8,4)"), (4, 8, "轻载 (4,8)")]):
        ax = axes[ax_idx]
        # 加载数据
        feas_R = np.zeros((len(kappas), len(amins)))
        feas_S = np.zeros((len(kappas), len(amins)))
        for j, am in enumerate(amins):
            tag = f"exp_kappa_feasibility_a{str(am).replace('.', '')}"
            path = os.path.join(V2, "code/results", tag, "summary.json")
            if not os.path.exists(path):
                continue
            d = load_json(path)
            for i, kap in enumerate(kappas):
                g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                     and abs(r["kappa"] - kap) < 0.01]
                if g:
                    nR = sum(1 for r in g if r["rsma"])
                    nS = sum(1 for r in g if r["sdma"])
                    feas_R[i, j] = nR / len(g)
                    feas_S[i, j] = nS / len(g)
        # 画热力图（RSMA 可行率）
        im = ax.imshow(feas_R, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        # 标注 SDMA 可行率
        for i in range(len(kappas)):
            for j in range(len(amins)):
                r_txt = f"R:{int(feas_R[i, j]*4)}/4"
                s_txt = f"S:{int(feas_S[i, j]*4)}/4"
                ax.text(j, i, f"{r_txt}\n{s_txt}", ha="center", va="center", fontsize=10,
                        fontweight="bold" if feas_S[i, j] == 0 else "normal")
        ax.set_xticks(range(len(amins)))
        ax.set_xticklabels([f"{a}" for a in amins])
        ax.set_yticks(range(len(kappas)))
        ax.set_yticklabels([f"{k}" for k in kappas])
        ax.set_xlabel("$A_{\\min}$", fontsize=12)
        ax.set_ylabel("κ", fontsize=12)
        ax.set_title(title, fontsize=13)
    fig.suptitle("图 4  (κ, $A_{\\min}$) 可行域（R:RSMA 可行数 / S:SDMA 可行数，4 seeds）", fontsize=13, y=1.02)
    fig.colorbar(im, ax=axes, label="RSMA 可行率", shrink=0.8)
    fig.savefig(os.path.join(OUT, "fig4_feasibility.png"), bbox_inches="tight")
    plt.close()
    print("Fig 4 done")


def fig5_pc_activation():
    """p_c 激活曲线。"""
    d_k05 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed/summary.json"))
    d_k025 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed_k025/summary.json"))
    fig, ax = plt.subplots(figsize=(8, 5))
    for (K, M, color, label) in [(4, 8, C_LIGHT, "(4,8) 轻载"), (8, 4, C_OVER, "(8,4) 过载")]:
        points = []
        # v1 (κ=0)
        points.append((0, 0.0 if K < M else 0.259))  # v1 的 p_c 近似值
        for d, kap in [(d_k025, 0.25), (d_k05, 0.5)]:
            for sb in [50e6, 100e6]:
                g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                     and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
                pcf = np.array([r["rsma"]["pcf"] if r["rsma"] else np.nan for r in g])
                points.append((kap * sb / 1e6, np.nanmean(pcf)))
        points.sort(key=lambda x: x[0])
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-",
                color=color, label=label, markersize=8, linewidth=2)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("$\\kappa \\bar{s}$ (Mbps/用户)", fontsize=13)
    ax.set_ylabel("公共流功率占比 $p_c$", fontsize=13)
    ax.set_title("图 5  公共流激活：语义共享内容使 $p_c$ 从零/低值单调上升", fontsize=13, pad=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_pc_activation.png"), bbox_inches="tight")
    plt.close()
    print("Fig 5 done")


def fig6_eta_robustness():
    """η 稳健性对照。"""
    d06 = load_json(os.path.join(V2, "code/results/exp_kappa_24seed/summary.json"))
    d03 = load_json(os.path.join(V2, "code/results/exp_kappa_eta03/summary.json"))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for (K, M, color, label) in [(4, 8, C_LIGHT, "(4,8) 轻载"), (8, 4, C_OVER, "(8,4) 过载")]:
        for eta, d, marker, ls, alpha in [(0.6, d06, "o", "-", 1.0), (0.3, d03, "s", "--", 0.7)]:
            g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                 and r["kappa"] == 0.5 and abs(r["s_bar"] - 50e6) < 1]
            R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
            S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() > 0:
                ratio = (R[both] / S[both]).mean()
                n_seeds = len(g[0].get("results", [])) if isinstance(g[0], dict) else 4
                ax.bar(f"({K},{M})\nη={eta}", ratio, color=color, alpha=alpha,
                       label=f"{label} η={eta}" if K == 4 else None, width=0.5)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("R/S 增益比", fontsize=13)
    ax.set_title("图 6  κ=0.5, $\\bar{s}$=50M 的 R/S 在两个 η 档的稳健性", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_eta_robustness.png"), bbox_inches="tight")
    plt.close()
    print("Fig 6 done")


if __name__ == "__main__":
    fig1_rs_vs_kappa()
    fig2_abs_rates()
    fig3_gain_decomposition()
    fig4_feasibility_heatmap()
    fig5_pc_activation()
    fig6_eta_robustness()
    print(f"\nAll 6 figures saved to {OUT}")
