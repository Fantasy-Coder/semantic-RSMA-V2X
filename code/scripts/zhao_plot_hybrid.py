#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_hybrid.py —— 图 5-6：DDPG 与解析层混合策略（V2X-LOS，重校准定标点）。

数据（第二十批重校准，p0=0.04 W、c_min=1e7 bps）：
    * results/zhao_hybrid_recal/bench.csv —— DDPG / DDPG+闭式a / DDPG-A
      （重训 zhao_ddpg_recal_s0..3 的 4 ckpt × 4 评测 seed × 4 ep = 1920 步/线；
       ±seed = 4 seed 均值间 ddof=1 std（先对 ckpt 平均），ckpt std 见脚注）；
    * results/zhao_v2x_recal/main_summary.csv —— 主表参照线（表 5-1，同定标点、
      480 步直接评估）：NOMA-B / RSMA+ (ref) / RSMA (Alg.1) / SDMA / NonSem。

画法：3 条柱（DDPG → DDPG+闭式a → DDPG-A，按 Σc 升序）+ 5 条主表参照虚线
（右侧标注数值）；柱内白字数值；误差棒 = ±1 seed std（与表 5-2 的 ± 列一致）。
风格与 zhao_plot_los.py 一致（Arial + Microsoft YaHei、白底浅灰网格、300 dpi、
PDF 嵌入字体）；缺字零容忍。

复现（在 code/ 目录）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_hybrid.py
"""
from __future__ import annotations

import csv
import os
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

C_RSMA = "#B5475B"
C_RSMA02 = "#3F7FAE"
C_NOMA = "#D89B3C"
C_SDMA = "#16857C"
C_NONSEM = "#7F919B"
C_DDPG = "#1F6F8B"
C_DDPGA = "#2E8B57"
C_DDPGA_CLOSED = "#5B8FBE"
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 5.0,
    "axes.labelsize": 9.0,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.035,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": C_SPINE,
    "axes.linewidth": 0.7,
    "axes.labelcolor": C_INK,
    "text.color": C_INK,
    "xtick.color": "#48535C",
    "ytick.color": "#48535C",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": C_GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
})


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tidy(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.6, alpha=0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_SPINE)
        ax.spines[s].set_linewidth(0.7)
    ax.tick_params(length=2.8, width=0.7, pad=2.5, labelsize=8.3)


def pct_val(a, b):
    return (b / a - 1.0) * 100.0


def main():
    warnings.filterwarnings("error", message=".*Glyph.*")

    # ---- 混合三线（重校准重训，1920 步/线）----
    rows = read_csv(os.path.join(RES, "zhao_hybrid_recal", "bench.csv"))
    hy = {}
    for r in rows:
        assert abs(float(r["c_min_ok"]) - 1.0) < 1e-12, r["policy"]
        assert int(float(r["n_steps"])) == 1920, r["policy"]
        hy[r["policy"]] = {
            "mean": float(r["sum_c_mean"]) / 1e6,
            "seed_std": float(r["sum_c_seed_std"]) / 1e6,
            "ckpt_std": float(r["sum_c_ckpt_std"]) / 1e6,
            "reward": float(r["reward"]),
            "pc": float(r["p_c_frac_mean"]),
        }
    assert set(hy) == {"DDPG", "DDPG+闭式a", "DDPG+解析rho,a"}, sorted(hy)
    anchors = {"DDPG": (425.2, 5.8, 9.4), "DDPG+闭式a": (435.0, 10.4, 18.3),
               "DDPG+解析rho,a": (474.8, 7.2, 1.8)}
    for k, (m, ss, cs) in anchors.items():
        assert abs(hy[k]["mean"] - m) < 0.15, (k, hy[k]["mean"])
        assert abs(hy[k]["seed_std"] - ss) < 0.15, (k, hy[k]["seed_std"])
        assert abs(hy[k]["ckpt_std"] - cs) < 0.15, (k, hy[k]["ckpt_std"])

    # ---- 主表参照（480 步直接评估，同定标点）----
    mrows = read_csv(os.path.join(RES, "zhao_v2x_recal", "main_summary.csv"))
    main = {r["scheme"]: float(r["mean_mbps"]) for r in mrows}
    refs = [  # (显示名, 值, 颜色, 线型)
        ("PSCom-NOMA-B", main["PSCom-NOMA-B"], C_NOMA, (0, (4.2, 2.0))),
        ("PSCom-RSMA+ (ref)", main["PSCom-RSMA+ (ref)"], C_RSMA, (0, (4.2, 2.0))),
        ("PSCom-RSMA (Alg.1)", main["PSCom-RSMA (Alg.1)"], C_RSMA02, (0, (1.6, 1.9))),
        ("PSCom-SDMA", main["PSCom-SDMA"], C_SDMA, (0, (4.2, 2.0))),
        ("Non-semantic-RSMA", main["Non-semantic-RSMA"], C_NONSEM, (0, (4.2, 2.0))),
    ]
    anchors_main = {"PSCom-NOMA-B": 532.3, "PSCom-RSMA+ (ref)": 485.4,
                    "PSCom-RSMA (Alg.1)": 482.5, "PSCom-SDMA": 202.0,
                    "Non-semantic-RSMA": 148.4}
    for name, v, _, _ in refs:
        assert abs(v - anchors_main[name]) < 0.15, (name, v)

    d = hy["DDPG"]
    a = hy["DDPG+闭式a"]
    h = hy["DDPG+解析rho,a"]
    rsma_a1 = main["PSCom-RSMA (Alg.1)"]
    noma = main["PSCom-NOMA-B"]
    assert d["mean"] < a["mean"] < h["mean"] < rsma_a1 < noma

    bars = [  # (标签, 值, seed std, 颜色)
        ("DDPG\n（重校准重训，os5）", d["mean"], d["seed_std"], C_DDPG),
        ("DDPG+闭式a\n（a 换闭式最优）", a["mean"], a["seed_std"], C_DDPGA_CLOSED),
        ("DDPG-A\n（DDPG+解析 ρ,a）", h["mean"], h["seed_std"], C_DDPGA),
    ]
    x = np.arange(3)
    vals = np.array([b[1] for b in bars])
    errs = np.array([b[2] for b in bars])
    cols = [b[3] for b in bars]

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=300, layout="constrained")
    ax.bar(x, vals, width=0.62, color=cols, edgecolor="white", linewidth=0.8,
           zorder=2, alpha=0.97)
    for i in range(3):
        ax.errorbar(x[i], vals[i], yerr=errs[i], fmt="none", ecolor=C_INK,
                    elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=5)
        ax.text(x[i], vals[i] - 14.0, f"{vals[i]:.1f}", ha="center", va="top",
                fontsize=8.6, color="white", fontweight="bold", zorder=6)
    # 主表参照线（右侧标注；RSMA+ 与 Alg.1 仅差 2.8 Mbps，标签上下错开）
    for name, v, c, ls in refs:
        ax.axhline(v, color=c, ls=ls, lw=1.05, zorder=1.5, alpha=0.9)
    lx = 2.44
    ax.text(lx, refs[0][1] + 4.0, f"{refs[0][0]}  {refs[0][1]:.1f}", ha="left",
            va="bottom", fontsize=6.9, color=refs[0][2], fontweight="bold", zorder=10)
    ax.text(lx, refs[1][1] + 4.0, f"{refs[1][0]}  {refs[1][1]:.1f}", ha="left",
            va="bottom", fontsize=6.9, color=refs[1][2], fontweight="bold", zorder=10)
    ax.text(lx, refs[2][1] - 4.0, f"{refs[2][0]}  {refs[2][1]:.1f}", ha="left",
            va="top", fontsize=6.9, color=refs[2][2], fontweight="bold", zorder=10)
    ax.text(lx, refs[3][1] + 4.0, f"{refs[3][0]}  {refs[3][1]:.1f}", ha="left",
            va="bottom", fontsize=6.9, color=refs[3][2], zorder=10)
    ax.text(lx, refs[4][1] + 4.0, f"{refs[4][0]}  {refs[4][1]:.1f}", ha="left",
            va="bottom", fontsize=6.9, color=refs[4][2], zorder=10)

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=7.7, linespacing=1.3)
    ax.set_ylabel("语义速率和 Σc（Mbps）")
    ax.set_ylim(0.0, 730.0)
    ax.yaxis.set_major_locator(MultipleLocator(100.0))
    ax.set_xlim(-0.62, 3.62)
    tidy(ax, "y")

    # 右上注记（数据现算；置于 NOMA-B 参照线及其右侧标签之上）
    ax.text(0.985, 0.972,
            f"DDPG → +闭式a → DDPG-A：{d['mean']:.1f} → {a['mean']:.1f} → "
            f"{h['mean']:.1f} Mbps（+{pct_val(d['mean'], a['mean']):.1f}% / "
            f"+{pct_val(d['mean'], h['mean']):.1f}%）\n"
            f"DDPG-A = RSMA(Alg.1) {rsma_a1:.1f} 的 {h['mean'] / rsma_a1 * 100:.1f}%、"
            f"NOMA-B {noma:.1f} 的 {h['mean'] / noma * 100:.1f}%；c_min_ok = 1.000\n"
            f"误差棒 = ±1 seed std；ckpt std = {d['ckpt_std']:.1f} / "
            f"{a['ckpt_std']:.1f} / {h['ckpt_std']:.1f} Mbps；mean p_c ≈ {d['pc']:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
            color=C_INK, linespacing=1.45, zorder=30,
            bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.5",
                      facecolor="#F6F9FB", edgecolor="#D7E1E8", linewidth=0.7))

    fig.suptitle(
        "V2X highway-LOS · DDPG 与解析层混合策略（K=8，v=50 km/h；重校准定标 "
        "p0=0.04 W、c_min=1×10⁷ bps）\n"
        "3 条柱 = 4 ckpt × 4 seed × 4 ep = 1920 步/线；误差棒 = ±1 seed std；"
        "虚/点线 = 主表参照（480 步直接评估）",
        fontsize=9.15, fontweight="bold", x=0.5, linespacing=1.38,
    )
    fig.canvas.draw()      # 先以 fig.dpi=300 完成布局，再统一导出（宽度一致）
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_hybrid.{ext}"), format=ext,
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("[fig] fig_hybrid.png / .pdf", flush=True)
    print(f"  DDPG {d['mean']:.1f}±{d['seed_std']:.1f}(seed)/{d['ckpt_std']:.1f}(ckpt)  "
          f"+闭式a {a['mean']:.1f}±{a['seed_std']:.1f}/{a['ckpt_std']:.1f}  "
          f"DDPG-A {h['mean']:.1f}±{h['seed_std']:.1f}/{h['ckpt_std']:.1f} Mbps", flush=True)


if __name__ == "__main__":
    main()
