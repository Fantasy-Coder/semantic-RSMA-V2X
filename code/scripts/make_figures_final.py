# -*- coding: utf-8 -*-
"""make_figures_final.py —— 最终版 IEEE 风格图（全部 9 个 κ 点 × 24 seeds）。

数据源合并：
- exp_phase_alg3_rho (κ=0, 24 seeds)
- exp_kappa_24seed_k025 (κ=0.25, 24 seeds)
- exp_kappa_24seed (κ=0.5, 24 seeds)
- exp_kappa_dense_24seed (κ∈{0.1,0.2,0.3,0.4,0.6,0.7}, 24 seeds)

图 1：R/S vs κ（9 点曲线，24-seed CI 带）
图 2：绝对和速率 vs κ（RSMA/SDMA 分离）
图 3：p_c 激活曲线
图 4：Sum-rate vs η_max（v1 4-arm 基线）
图 5：η 稳健性（κ=0.5 在 η=0.3/0.6 的 R/S）

硬性规范：
- 全部从 raw JSON 实时读取，零硬编码
- 字典 key 含 seed，不覆盖
- 文件路径用显式映射
- IEEE 风格：四边框/刻度朝内/STIX/图例外置/无气泡框
- 300 DPI PNG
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
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

C_BLUE = "#0055A4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_ORANGE = "#E67E22"


def load_json(rel_path):
    with open(os.path.join(V2, rel_path), encoding="utf-8") as f:
        return json.load(f)


def load_csv(rel_path):
    with open(os.path.join(V2, rel_path), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def boot_ci(x, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return np.percentile(bs, [2.5, 97.5])


def collect_all_kappa_data():
    """合并全部 κ 实验的 24-seed 配对数据。返回 {(K,M,sb): [(κ, R_array, S_array)]}。"""
    # 各数据源的 (κ, 路径)
    sources = {
        0.0: None,  # v1 从 rows.csv
        0.25: "code/results/exp_kappa_24seed_k025/summary.json",
        0.5: "code/results/exp_kappa_24seed/summary.json",
    }
    # dense
    dense = load_json("code/results/exp_kappa_dense_24seed/summary.json")
    for kap in set(r["kappa"] for r in dense["results"]):
        sources[kap] = "code/results/exp_kappa_dense_24seed/summary.json"

    # v1 rows
    v1_rows = load_csv("code/results/exp_phase_alg3_rho/rows.csv")

    # 收集数据
    all_data = {}  # (K, M, sb) -> {κ: (R_arr, S_arr)}
    for (K, M) in [(4, 8), (8, 4)]:
        for sb in [50e6, 100e6]:
            key = (K, M, sb)
            all_data[key] = {}
            # v1 (κ=0)
            v1_g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                    and round(float(r["eta_max"]), 2) == 0.6]
            R = np.array([float(r["rsma_mbps"]) for r in v1_g])
            S = np.array([float(r["sdma_mbps"]) for r in v1_g])
            all_data[key][0.0] = (R, S)
            # κ > 0
            for kap, path in sources.items():
                if kap == 0.0 or path is None:
                    continue
                d = load_json(path)
                g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                     and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
                if not g:
                    continue
                # 按 seed 建 map 避免覆盖
                by_seed = {}
                for r in g:
                    by_seed[r["seed"]] = r
                R = np.array([by_seed[s]["rsma"]["value"] if by_seed[s]["rsma"] else np.nan
                              for s in sorted(by_seed)])
                S = np.array([by_seed[s]["sdma"]["value"] if by_seed[s]["sdma"] else np.nan
                              for s in sorted(by_seed)])
                all_data[key][kap] = (R, S)
    return all_data


def fig1_rs_vs_kappa_9pt():
    """图 1：R/S vs κ，9 个点 × 24 seeds × 2 s̄ × 2 臂 = 4 条曲线。"""
    data = collect_all_kappa_data()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = {
        (4, 8, 50e6): (C_GREEN, "o", "-", "(4,8) $\\bar{s}$=50M"),
        (4, 8, 100e6): (C_GREEN, "s", "--", "(4,8) $\\bar{s}$=100M"),
        (8, 4, 50e6): (C_RED, "o", "-", "(8,4) $\\bar{s}$=50M"),
        (8, 4, 100e6): (C_RED, "s", "--", "(8,4) $\\bar{s}$=100M"),
    }
    for key, (color, marker, ls, label) in styles.items():
        kaps = sorted(data[key].keys())
        xs, ys, los, his = [], [], [], []
        for kap in kaps:
            R, S = data[key][kap]
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() == 0:
                continue
            ratios = R[both] / S[both]
            xs.append(kap)
            ys.append(ratios.mean())
            ci = boot_ci(ratios)
            los.append(ci[0])
            his.append(ci[1])
        ax.plot(xs, ys, marker=marker, ls=ls, color=color, label=label)
        ax.fill_between(xs, los, his, alpha=0.10, color=color)

    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.4)
    ax.set_xlabel("语义相关度 $\\kappa$", fontsize=11)
    ax.set_ylabel("RSMA / SDMA 增益比", fontsize=11)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8,
              bbox_to_anchor=(0.0, 1.0))  # 图例放图内左上（不遮挡数据）
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.03, 0.75)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_rs_vs_kappa.png"), bbox_inches="tight")
    plt.close()
    # 核对
    print("Fig1 核对 (9 点 R/S):")
    for key in [(4, 8, 50e6), (8, 4, 50e6)]:
        kaps = sorted(data[key].keys())
        line = f"  ({key[0]},{key[1]}) s̄={key[2]/1e6:.0f}M: "
        for kap in kaps:
            R, S = data[key][kap]
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() > 0:
                line += f"κ={kap}:{(R[both]/S[both]).mean():.3f} "
        print(line)


def fig2_abs_rates_9pt():
    """图 2：绝对和速率 vs κ。"""
    data = collect_all_kappa_data()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax_idx, (K, M, title) in enumerate([(4, 8, "(4,8) 轻载"), (8, 4, "(8,4) 过载")]):
        ax = axes[ax_idx]
        for sb, color_r, color_s, label in [(50e6, C_BLUE, C_ORANGE, "$\\bar{s}$=50M"),
                                              (100e6, C_BLUE, C_RED, "$\\bar{s}$=100M")]:
            key = (K, M, sb)
            kaps = sorted(data[key].keys())
            xs_r, ys_r = [], []
            xs_s, ys_s = [], []
            for kap in kaps:
                R, S = data[key][kap]
                xs_r.append(kap)
                ys_r.append(np.nanmean(R))
                xs_s.append(kap)
                ys_s.append(np.nanmean(S))
            ax.plot(xs_r, ys_r, "o-", color=color_r, label=f"RSMA {label}", markersize=5)
            ax.plot(xs_s, ys_s, "s--", color=color_s, label=f"SDMA {label}", markersize=5)
        ax.set_xlabel("$\\kappa$", fontsize=10)
        ax.set_ylabel("总语义速率 (Mbps)", fontsize=10)
        ax.set_title(title, fontsize=10, pad=25)  # pad 加大留出图例空间
        ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower center",
                  bbox_to_anchor=(0.5, 1.01))  # 图例底边钉在图框顶边（往上不压数据）
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_abs_rates.png"), bbox_inches="tight")
    plt.close()
    print("Fig2 done")


def fig3_pc_activation():
    """图 3：p_c vs κ。"""
    data = collect_all_kappa_data()
    v1_rows = load_csv("code/results/exp_phase_alg3_rho/rows.csv")  # 加载 v1 数据
    sources = [
        ("code/results/exp_kappa_24seed_k025/summary.json", 0.25),
        ("code/results/exp_kappa_24seed/summary.json", 0.5),
        ("code/results/exp_kappa_dense_24seed/summary.json", None),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for (K, M, color, label) in [(4, 8, C_GREEN, "(4,8) 轻载"), (8, 4, C_RED, "(8,4) 过载")]:
        for sb, marker, ls, sub in [(50e6, "o", "-", "$\\bar{s}$=50M"),
                                     (100e6, "s", "--", "$\\bar{s}$=100M")]:
            xs, ys = [], []
            for path, fixed_kap in sources:
                d = load_json(path)
                kaps = [fixed_kap] if fixed_kap else sorted(set(r["kappa"] for r in d["results"]))
                for kap in kaps:
                    if kap is None:
                        continue
                    g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                         and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
                    if not g:
                        continue
                    pcf = [r["rsma"]["pcf"] for r in g if r["rsma"]]
                    if pcf:
                        xs.append(kap)
                        ys.append(np.mean(pcf))
            # v1 的 p_c：从 rows.csv 的 rsma_pcf 列实时读（零硬编码）
            v1_g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                    and round(float(r["eta_max"]), 2) == 0.6]
            if v1_g:
                pc_vals = [float(r["rsma_pcf"]) for r in v1_g
                           if r.get("rsma_pcf") and r["rsma_pcf"] != ""]
                if pc_vals:
                    xs.insert(0, 0.0)
                    ys.insert(0, float(np.mean(pc_vals)))
            # 排序
            pairs = sorted(zip(xs, ys))
            ax.plot([p[0] for p in pairs], [p[1] for p in pairs],
                    marker=marker, ls=ls, color=color, label=f"{label} {sub}")
    ax.set_xlabel("$\\kappa$", fontsize=11)
    ax.set_ylabel("公共流功率占比 $p_c$", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0.5, 1.15))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_pc_activation.png"), bbox_inches="tight")
    plt.close()
    print("Fig3 done")


def fig4_eta_baseline():
    """图 4：v1 4-arm × 4-η 基线（唯一 IEEE 达标的图，从 rows.csv 直接读）。"""
    v1_rows = load_csv("code/results/exp_phase_alg3_rho/rows.csv")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    arms = [(4, 8, C_GREEN, "o", "-", "(4,8) K/M=0.5"),
            (4, 4, "#8E44AD", "s", "--", "(4,4) K/M=1"),
            (8, 8, C_BLUE, "^", "-.", "(8,8) K/M=1"),
            (8, 4, C_RED, "D", ":", "(8,4) K/M=2")]
    for (K, M, color, marker, ls, label) in arms:
        etas, ratios = [], []
        for eta in [0.2, 0.4, 0.6, 0.8]:
            g = [r for r in v1_rows if int(r["K"]) == K and int(r["M"]) == M
                 and round(float(r["eta_max"]), 2) == eta]
            if not g:
                continue
            R = np.array([float(r["rsma_mbps"]) for r in g])
            S = np.array([float(r["sdma_mbps"]) for r in g])
            etas.append(eta)
            ratios.append((R / S).mean())
        ax.plot(etas, ratios, marker=marker, ls=ls, color=color, label=label,
                markersize=5.5, linewidth=1.6)
    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.4)
    ax.set_xlabel("计算负载因子 $\\eta_{\\max}$", fontsize=11)
    ax.set_ylabel("RSMA / SDMA 增益比", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_eta_baseline.png"), bbox_inches="tight")
    plt.close()
    print("Fig4 done")


if __name__ == "__main__":
    fig1_rs_vs_kappa_9pt()
    fig2_abs_rates_9pt()
    fig3_pc_activation()
    fig4_eta_baseline()
    print(f"\nAll 4 figures saved to {OUT}")
