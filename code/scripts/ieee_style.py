# -*- coding: utf-8 -*-
"""ieee_style.py —— 统一的 IEEE TCOM 单栏图样式（对标 Zhao et al. 2025 Fig. 6–11）。

要点（与参考图逐项对齐）：
- 画布：单栏宽 3.45 in（单图）/ 7.0 in（双面板），高度 2.5–2.7 in → 字号/线宽比例与论文一致
- 字体：Times New Roman + STIX 数学字体（全英文标签），字号 7–8 pt
- 线条：lw 1.05，marker 3.4，实线为主、颜色区分，不用粗虚线
- 图例：坐标区内部、白底细黑框、字号 6.6 pt、紧凑行距（对标参考图左上角图例）
- 坐标轴：刻度朝内（四边），主刻度 2.6，细边框 0.6，无网格
- 配色：低饱和四色（蓝 / 橙 / 橄榄 / 紫）+ 中性灰（NonSem / 基线）
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 参考图配色（蓝 / 橙 / 橄榄黄 / 紫），另加灰作基线
C_BLUE = "#3C78A8"
C_ORANGE = "#E07B39"
C_OLIVE = "#9C9A22"
C_PURPLE = "#8E5BA6"
C_GRAY = "#7F7F7F"
C_RED = "#C0504D"
C_GREEN = "#5B8F3A"
C_BLACK = "#1A1A1A"


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 7.6,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.0,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.05,
        "lines.markersize": 3.4,
        "lines.markerfacecolor": "none",
        "lines.markeredgewidth": 0.9,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "axes.grid": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "white",
        "legend.edgecolor": "#333333",
        "legend.fancybox": False,
        "legend.borderpad": 0.32,
        "legend.labelspacing": 0.22,
        "legend.handlelength": 2.1,
        "legend.handletextpad": 0.55,
        "legend.borderaxespad": 0.5,
        "legend.columnspacing": 1.0,
    })


def ax_style(ax):
    """四边框 + 刻度朝内 + 细边框（其余由 rcParams 统一）。"""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color("#222222")
    ax.tick_params(which="both", direction="in", top=True, right=True)