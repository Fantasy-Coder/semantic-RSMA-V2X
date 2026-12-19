#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_accuracy.py —— 图 5-8（新增）：A(ρ) 精度曲线 + 精度感知 RSMA 对比。

双面板（V2X highway-LOS，K=8；创新 1 的两块证据）：
  (a) DeepSC 实测 A(ρ)：3 个压缩档（ρ=1.0/0.5/0.25，词级 BLEU-1，SNR 0–20 dB
      平均；误差棒 = 跨 SNR 最小–最大）+ 幂律拟合 A(ρ)=α1·ρ^α2+α3（R²=0.931）；
      右轴 = 可变压缩信道编码器的符号维度 max(2, ⌈k_v·ρ⌉)（k_v=16：
      ρ=1→16 维、0.5→8、0.25→4）。
  (b) 精度感知 vs 基线的逐用户 ρ 剖面：基线（A≡1，Zhao 原模型）压缩无精度
      代价 → 最优 ρ 全贴下界 ρ_min=0.25（边界解）；实测 A(ρ) 加权后 QoS 下界
      被 1/A(ρ) 放大 → 最弱 γ0 用户放松至 0.4（内点混合）。

数据（只读）：
    results/sem_deepsc/accuracy_curve.json   —— 实测 A(ρ)、幂律拟合、细网格
    results/sem_rsma_fusion/fusion_results.json —— 精度感知 RSMA 24 状态结果
        （fusion 协议：20 点 p_c 网格 × 7 点 ρ 起点坐标搜索；基线 404.4、
         实测加权 198.1、假想 Zhang 型 317.1 Mbps；sample_rho 为代表状态剖面）

风格与 zhao_plot_los.py 一致（Arial + Microsoft YaHei、白底浅灰网格、300 dpi、
7.2 in 宽、PDF 嵌入字体）；缺字零容忍。

复现（在 code/ 目录）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_accuracy.py
"""
from __future__ import annotations

import json
import math
import os
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

C_FIT = "#3F7FAE"       # 幂律拟合线（钢蓝）
C_MEAS = "#B5475B"      # 实测点（莓红）
C_DIM = "#8C9DA8"       # 信道维度（右轴，灰）
C_BASE = "#9AA6B0"      # (b) 基线柱（灰蓝）
C_ACC = "#2E8B57"       # (b) 精度感知柱（绿）
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"
K_V = 16                # DeepSC 基准信道编码维度

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 9.0,
    "axes.titlesize": 8.95,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 4.5,
    "axes.labelsize": 8.8,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.05,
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


def tidy(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.6, alpha=0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_SPINE)
        ax.spines[s].set_linewidth(0.7)
    ax.tick_params(length=2.8, width=0.7, pad=2.5, labelsize=8.0)


def load_accuracy():
    with open(os.path.join(RES, "sem_deepsc", "accuracy_curve.json"),
              encoding="utf-8") as f:
        j = json.load(f)
    rho = np.array(j["measured"]["rho"], float)
    A = np.array(j["measured"]["A"], float)
    assert np.allclose(rho, [1.0, 0.5, 0.25]) and len(A) == 3
    assert np.all(np.diff(A) < 0)                     # ρ ↓ ⇒ A ↓
    assert abs(A[0] - 0.5043) < 1e-3 and abs(A[2] - 0.4632) < 1e-3
    snr_lo, snr_hi = [], []
    for r in rho:
        per = j["measured"]["per_rho"][f"{r:.3f}"]["per_snr_dB"]
        vals = np.array(list(per.values()), float)
        snr_lo.append(vals.min())
        snr_hi.append(vals.max())
    pl = j["fits"]["power_law"]
    a1, a2, a3 = pl["alpha1"], pl["alpha2"], pl["alpha3"]
    assert abs(a1 - 0.5074066) < 1e-4 and abs(a2 - 0.0605353) < 1e-4
    assert abs(pl["r2"] - 0.9315) < 1e-3 and abs(pl["rmse"] - 0.004538) < 1e-4
    # 与细网格核对（拟合式在 fit_grid 上逐点一致）
    g_rho = np.array(j["fit_grid"]["rho"], float)
    g_A = np.array(j["fit_grid"]["A"], float)
    assert np.allclose(a1 * g_rho ** a2 + a3, g_A, atol=1e-9)
    drop = (A[2] / A[0] - 1.0) * 100.0                # 4× 压缩的相对降幅
    assert abs(drop - (-8.2)) < 0.15, drop
    return {
        "rho": rho, "A": A, "snr_lo": np.array(snr_lo), "snr_hi": np.array(snr_hi),
        "alpha": (a1, a2, a3), "r2": pl["r2"], "rmse": pl["rmse"],
        "drop_pct": float(drop),
        "drop_0dB_pct": float((j["measured"]["per_rho"]["0.250"]["per_snr_dB"]["0"]
                               / j["measured"]["per_rho"]["1.000"]["per_snr_dB"]["0"]
                               - 1.0) * 100.0),
        "drop_20dB_pct": float((j["measured"]["per_rho"]["0.250"]["per_snr_dB"]["20"]
                                / j["measured"]["per_rho"]["1.000"]["per_snr_dB"]["20"]
                                - 1.0) * 100.0),
    }


def load_fusion():
    with open(os.path.join(RES, "sem_rsma_fusion", "fusion_results.json"),
              encoding="utf-8") as f:
        j = json.load(f)
    mea, hyp = j["measured"], j["hypothetical"]
    assert abs(mea["accuracy_aware_mbps"] - 198.14) < 0.02
    assert abs(mea["baseline_mbps"] - 404.40) < 0.02
    assert abs(hyp["accuracy_aware_mbps"] - 317.06) < 0.02
    assert abs(mea["rho_mean"] - 0.3258) < 1e-3 and abs(hyp["rho_mean"] - 0.30625) < 1e-3
    sr = np.array(mea["sample_rho"], float)
    assert len(sr) == 8 and set(sr) == {0.25, 0.4}
    assert np.array_equal(sr, np.array(hyp["sample_rho"]))
    assert abs(mea["rho_min_frac"] - 0.5677) < 1e-3
    assert abs(mea["acc_mean"] - 0.4731) < 1e-3
    return {
        "baseline_mbps": mea["baseline_mbps"],
        "mea_mbps": mea["accuracy_aware_mbps"], "mea_ratio": mea["ratio"],
        "hyp_mbps": hyp["accuracy_aware_mbps"], "hyp_ratio": hyp["ratio"],
        "rho_mean": mea["rho_mean"], "rho_min_frac": mea["rho_min_frac"],
        "acc_mean": mea["acc_mean"], "sample_rho": sr,
    }


def encode_dim(rho):
    return max(2, math.ceil(K_V * rho - 1e-12))


def draw_panel_a(ax, acc):
    a1, a2, a3 = acc["alpha"]
    # 幂律拟合曲线（左轴）
    grid = np.linspace(0.05, 1.0, 191)
    fit = a1 * grid ** a2 + a3
    ax.plot(grid, fit, color=C_FIT, lw=1.75, zorder=4, solid_capstyle="round",
            label=f"幂律拟合 A(ρ)={a1:.4f}·ρ^{a2:.4f}+{a3:.1e}（R²={acc['r2']:.3f}）")
    # 实测 3 点（误差棒 = 跨 SNR 最小–最大）
    ax.errorbar(acc["rho"], acc["A"],
                yerr=[acc["A"] - acc["snr_lo"], acc["snr_hi"] - acc["A"]],
                fmt="o", ms=6.4, mfc=C_MEAS, mec="white", mew=0.9,
                ecolor=C_MEAS, elinewidth=1.0, capsize=2.6, capthick=1.0,
                zorder=6, label="DeepSC 实测 A(ρ)（3 档；误差棒 = SNR 0–20 dB 范围）")
    for r, v in zip(acc["rho"], acc["A"]):
        ax.text(r + 0.014, v + 0.0022, f"{v:.3f}", ha="left", va="bottom",
                fontsize=7.0, color=C_MEAS, fontweight="bold", zorder=10)
    ax.set_xlim(0.03, 1.10)
    ax.set_xticks([0.1, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0.395, 0.555)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.set_xlabel("压缩比 ρ（ρ=1 不压缩；ρ=0.25 即 4 倍压缩）")
    ax.set_ylabel("词级准确率 A(ρ)（BLEU-1）")
    tidy(ax)
    # 右轴：信道符号维度（灰阶梯线 + 3 个实测档空心方）
    ax2 = ax.twinx()
    dg = np.linspace(0.05, 1.0, 381)
    dim = np.array([encode_dim(r) for r in dg], float)
    ax2.plot(dg, dim, color=C_DIM, lw=1.1, ls=(0, (3.2, 2.0)), drawstyle="steps-post",
             zorder=2.5, label="信道符号维度 max(2,⌈16ρ⌉)（右轴）")
    ax2.plot(acc["rho"], [encode_dim(r) for r in acc["rho"]], ls="none", marker="s",
             ms=4.6, mfc="white", mec=C_DIM, mew=1.1, zorder=5)
    for r, lab_dy in [(1.0, 0.9), (0.5, 0.9), (0.25, 0.9)]:
        ax2.text(r - 0.013, encode_dim(r) + lab_dy, f"{encode_dim(r)} 维",
                 ha="right", va="bottom", fontsize=6.5, color=C_MUTED, zorder=10)
    ax2.set_ylim(0, 18)
    ax2.set_yticks([0, 4, 8, 12, 16])
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(C_SPINE)
    ax2.spines["right"].set_linewidth(0.7)
    ax2.tick_params(length=2.8, width=0.7, pad=2.5, labelsize=8.0, colors="#48535C")
    ax2.set_ylabel("信道符号维度（维）", color="#48535C")
    ax2.grid(False)
    # 注记框（左上空白；两行短句，避免压到右轴刻度）
    ax.text(0.032, 0.968,
            f"4 倍压缩（ρ=1→0.25，{K_V}→{encode_dim(0.25)} 符号）："
            f"A 仅 {acc['drop_pct']:.1f}%\n"
            f"低 SNR 放大惩罚：0 dB {acc['drop_0dB_pct']:.1f}%、"
            f"20 dB {acc['drop_20dB_pct']:.1f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9, color=C_INK,
            linespacing=1.45, zorder=30,
            bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.5",
                      facecolor="#F6F9FB", edgecolor="#D7E1E8", linewidth=0.7))
    leg = ax.legend(loc="lower right", fontsize=6.4, handlelength=1.9,
                    labelspacing=0.30, borderaxespad=0.35, handletextpad=0.5)
    leg.set_zorder(20)
    ax.set_title("(a) DeepSC 实测 A(ρ) 曲线与幂律拟合", loc="left",
                 fontsize=8.95, fontweight="bold", pad=4.5)


def draw_panel_b(ax, fus):
    sr = fus["sample_rho"]
    ks = np.arange(1, 9)
    base = np.full(8, 0.25)
    bw = 0.36
    ax.bar(ks - bw / 2 - 0.012, base, width=bw, color=C_BASE, edgecolor="white",
           linewidth=0.65, zorder=3, label="基线（A≡1，Zhao）：ρ 全贴下界")
    ax.bar(ks + bw / 2 + 0.012, sr, width=bw, color=C_ACC, edgecolor="white",
           linewidth=0.65, zorder=3, label="精度感知（实测 A 加权）：弱用户放松")
    # 数值标签：基线一个示例 + 全部 0.40 档
    ax.text(1 - bw / 2 - 0.012, 0.257, "0.25", ha="center", va="bottom",
            fontsize=6.3, color=C_MUTED, zorder=6)
    for k, v in zip(ks, sr):
        if v > 0.25:
            ax.text(k + bw / 2 + 0.012, v + 0.007, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=6.3, color=C_ACC, fontweight="bold",
                    zorder=6)
    ax.axhline(0.25, color="#B7C0C8", lw=0.9, ls=(0, (2.4, 2.2)), zorder=1.5)
    ax.text(8.42, 0.238, "ρ_min = 0.25", ha="right", va="top", fontsize=6.8,
            color=C_MUTED, zorder=10)
    ax.set_xlim(0.35, 8.65)
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 0.55)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_xlabel("用户索引 k（K=8）")
    ax.set_ylabel("压缩比 ρk")
    tidy(ax)
    leg = ax.legend(loc="upper right", fontsize=6.4, handlelength=1.35,
                    labelspacing=0.30, borderaxespad=0.35, handletextpad=0.5)
    leg.set_zorder(20)
    ax.set_title("(b) 精度感知 vs 基线的逐用户 ρ 剖面", loc="left",
                 fontsize=8.95, fontweight="bold", pad=4.5)


def main():
    warnings.filterwarnings("error", message=".*Glyph.*")
    acc = load_accuracy()
    fus = load_fusion()
    print(f"[load] A(ρ) 实测 {np.round(acc['A'], 4).tolist()}；拟合 α="
          f"{np.round(acc['alpha'], 5).tolist()}，R²={acc['r2']:.3f}", flush=True)
    print(f"[load] fusion：基线 {fus['baseline_mbps']:.1f} → 实测加权 "
          f"{fus['mea_mbps']:.1f}（{fus['mea_ratio'] * 100:.1f}%）/ 假想 "
          f"{fus['hyp_mbps']:.1f} Mbps（{fus['hyp_ratio'] * 100:.1f}%）；"
          f"ρ 均值 {fus['rho_mean']:.3f}、贴下界 {fus['rho_min_frac'] * 100:.1f}%",
          flush=True)

    fig = plt.figure(figsize=(7.2, 4.5), dpi=300, layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    draw_panel_a(ax_a, acc)
    draw_panel_b(ax_b, fus)

    fig.suptitle(
        "创新 1：DeepSC 实测精度曲线 A(ρ) 与精度感知 RSMA 的 ρ 剖面"
        "（V2X highway-LOS，K=8）\n"
        "(a) 实测 A(ρ)：3 档（词级 BLEU-1，SNR 0–20 dB 平均；误差棒 = 跨 SNR 范围）"
        "+ 幂律拟合；右轴 = 信道维度 ⌈16ρ⌉\n"
        "(b) 逐用户 ρ：基线 A≡1 全贴下界 vs 实测 A 加权的内点混合"
        "（20 点 p_c 网格，24 状态）",
        fontsize=9.2, fontweight="bold", x=0.5, linespacing=1.38,
    )
    fig.supxlabel(
        "数据：sem_deepsc/accuracy_curve.json、sem_rsma_fusion/fusion_results.json；"
        "(b) 为代表状态（状态 0）的解，放松至 0.4 的 3 个用户均属 γ0 最弱档（34–41 dB）\n"
        f"基线 A≡1 压缩无精度代价 → ρ 全贴下界；Σc（24 状态均值）：基线 "
        f"{fus['baseline_mbps']:.1f} → 实测加权 {fus['mea_mbps']:.1f} Mbps"
        f"（{fus['mea_ratio'] * 100:.1f}%；假想 Zhang 型 {fus['hyp_mbps']:.1f}，"
        f"{fus['hyp_ratio'] * 100:.1f}%）；贴下界 66.7%→{fus['rho_min_frac'] * 100:.1f}%",
        fontsize=6.35, color=C_MUTED, x=0.5, linespacing=1.55,
    )
    fig.canvas.draw()      # 先以 fig.dpi=300 完成布局，再统一导出（宽度一致）
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"fig_accuracy.{ext}")
        fig.savefig(p, format=ext, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("[fig] fig_accuracy.png / .pdf", flush=True)


if __name__ == "__main__":
    main()
