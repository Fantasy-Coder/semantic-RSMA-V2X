# -*- coding: utf-8 -*-
"""zhao_plot_fig10.py —— 画 Zhao 原文 Fig.10 补做图（K=4、M=8 原设置，标量 MRT）。

输入（只读，不改）：
  results/zhao_fig10/fig10_share_scan.csv           均值曲线（16 条唯一静态信道）
  results/zhao_fig10/fig10_share_scan_per_channel.csv  单信道 ρ / Σc（面板 b 的代表信道）
输出：
  figs/los/fig_fig10.png / .pdf
面板：
  (a) Σc vs 计算功率占比 s=p_comp/Pmax（7 个 p0；固定份额扫描，顶点最优）
  (b) p0=0.05 W、seed=2000/ep=0 单信道的 ρ_k vs s（阶梯；断点 0.7/0.4/0.25 即 f 分段点）
"""
from __future__ import annotations

import csv
import logging
import os
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results", "zhao_fig10")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

C_INK = "#25313A"; C_MUTED = "#6B7785"; C_GRID = "#DDE3E8"; C_SPINE = "#6F7B86"
# p0 递增的连续色（从浅钢蓝 → 青绿 → 琥珀 → 莓红 → 深酒红）
P0_COLORS = {
    0.002: "#9BB6CC", 0.005: "#5B8FBE", 0.01: "#16857C", 0.02: "#5E8C3A",
    0.05: "#D89B3C", 0.10: "#B5475B", 0.20: "#7B324B",
}
P0_MARKERS = {
    0.002: "o", 0.005: "o", 0.01: "s", 0.02: "^", 0.05: "D", 0.10: "o", 0.20: "v",
}
USER_COLORS = ["#3F7FAE", "#D89B3C", "#B5475B", "#16857C"]

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 5.0,
    "axes.labelsize": 8.8,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.3,
    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.25,
    "lines.linewidth": 1.65,
    "lines.markersize": 4.2,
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
    "xtick.color": "#48535C", "ytick.color": "#48535C",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": C_GRID, "grid.linewidth": 0.6, "grid.alpha": 0.9,
})


class _GlyphError(logging.Handler):
    """mathtext 缺字是 logging 而非 warnings：这里升级为异常（缺字零容忍）。"""

    def emit(self, record):
        if "does not have a glyph" in record.getMessage():
            raise RuntimeError(record.getMessage())


logging.getLogger("matplotlib._mathtext").addHandler(_GlyphError())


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
    ax.tick_params(length=2.8, width=0.7, pad=2.5, labelsize=8.0)


def fmt_p0(p0):
    return f"{float(p0):g}"


def load():
    rows = read_csv(os.path.join(RES, "fig10_share_scan.csv"))
    per_ch = read_csv(os.path.join(RES, "fig10_share_scan_per_channel.csv"))
    return rows, per_ch


def plot_main(ax, rows):
    p0s = sorted(set(float(r["p0"]) for r in rows))
    handles = []
    for p0 in p0s:
        rs = sorted([r for r in rows if float(r["p0"]) == p0], key=lambda r: float(r["share_cap"]))
        x = np.array([float(r["share_cap"]) * 100.0 for r in rs])
        y = np.array([float(r["sum_c"]) / 1e8 for r in rs])
        c = P0_COLORS[p0]
        ax.plot(x, y, color=c, marker=P0_MARKERS[p0], ms=3.3, lw=1.65, mew=0.7,
                mfc="white", zorder=5 if p0 >= 0.05 else 4)
        handles.append(Line2D([], [], color=c, marker=P0_MARKERS[p0], ms=4.2, lw=1.65,
                              mfc="white", mew=0.7, label=f"p0 = {fmt_p0(p0)} W"))
    # 峰值标注
    for p0, xytext, ha in [(0.10, (66.5, 3.83), "left"), (0.20, (82.0, 1.52), "right")]:
        rs = [r for r in rows if float(r["p0"]) == p0]
        rp = max(rs, key=lambda r: float(r["sum_c"]))
        xp, yp = float(rp["share_cap"]) * 100.0, float(rp["sum_c"]) / 1e8
        ax.plot([xp], [yp], marker="*", ms=9.0, color=P0_COLORS[p0], mec="white", mew=0.6, zorder=9)
        ax.annotate(f"峰值 {xp:.0f}%\n{yp:.2f}×10⁸", xy=(xp, yp), xytext=xytext,
                    textcoords="data", ha=ha, va="center", fontsize=7.2,
                    color=P0_COLORS[p0], fontweight="bold",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=P0_COLORS[p0], alpha=0.8))
    ax.set_xlim(-1.0, 101.0)
    ax.set_ylim(0.45, 5.55)
    # 注意：matplotlib 的 mathtext 与中文混排会报缺字；沿用既有图的做法，全部用纯文本/Unicode。
    ax.set_xlabel("计算功率占比 p_comp/P_max（%）")
    ax.set_ylabel("Σc（×10⁸ bps）")
    ax.set_title("(a) PSCom-RSMA（标量 MRT）：Σc vs 计算功率占比", loc="left")
    tidy(ax)
    return handles


def plot_rho(ax, per_ch):
    p0, sd, ep = 0.05, 2000, 0
    rs = [r for r in per_ch if float(r["p0"]) == p0 and int(r["seed"]) == sd and int(r["episode"]) == ep]
    rs = sorted(rs, key=lambda r: float(r["share_cap"]))
    x = np.array([float(r["share_cap"]) * 100.0 for r in rs])
    for k in range(4):
        y = np.array([float(r[f"rho_k{k}"]) for r in rs])
        ax.step(x, y, where="post", color=USER_COLORS[k], lw=1.7,
                label=f"用户 {k + 1}（k={k}）")
    for lv in (0.25, 0.40, 0.70):
        ax.axhline(lv, color=C_MUTED, ls=(0, (3.2, 2.4)), lw=0.75, alpha=0.8, zorder=1)
        ax.text(62.6, lv, f"ρ={lv:.2f}", fontsize=6.9, color=C_MUTED, va="center", ha="left")
    # 断点对应占比（p0=.05: s = p0*(3*1+f(rho))：21.5/26.0/30.5%）
    for sv, lab in [(21.5, "21.5%"), (26.0, "26.0%"), (30.5, "30.5%")]:
        ax.axvline(sv, color=C_MUTED, ls=":", lw=0.7, alpha=0.7, zorder=0)
        ax.text(sv, 1.008, lab, fontsize=6.3, color=C_MUTED, ha="center", va="bottom",
                rotation=90)
    ax.set_xlim(19.2, 65.5)
    ax.set_ylim(0.17, 1.115)
    ax.set_yticks([0.25, 0.40, 0.70, 1.00])
    ax.set_xlabel("计算功率占比（%）")
    ax.set_ylabel("压缩比 ρ_k")
    ax.set_title("(b) ρ 的阶梯：逐用户压到 0.25 后再压下一个", loc="left")
    ax.text(0.018, 0.018, "p0 = 0.05 W；seed 2000 / ep 0；竖点线 = ρ 断点",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6, color=C_MUTED)
    tidy(ax, grid_axis=None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.215), ncol=2, fontsize=6.8,
              handlelength=1.4, labelspacing=0.25, columnspacing=1.0)
    return x


def main():
    warnings.filterwarnings("error", message=".*Glyph.*missing.*")
    rows, per_ch = load()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.42),
                                   gridspec_kw={"width_ratios": [1.42, 1.0]}, layout="constrained")
    handles = plot_main(ax1, rows)
    plot_rho(ax2, per_ch)
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7.1,
               handlelength=1.6, columnspacing=1.2, handletextpad=0.45)
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"fig_fig10.{ext}")
        fig.savefig(p, format=ext, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[fig_fig10] -> {os.path.join(OUT, 'fig_fig10.png')} / .pdf", flush=True)


if __name__ == "__main__":
    main()
