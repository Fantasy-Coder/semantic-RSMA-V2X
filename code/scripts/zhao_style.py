# -*- coding: utf-8 -*-
"""zhao_style.py —— 复刻 Zhao et al. (IEEE TCOM 2025) 结果图的实测 MATLAB 风格。

数据来自对 Zhao 2025 原文 PDF 矢量层的逐栏准确实测(code/scripts/_zhao_layout_probe.py):
  - 曲线配色(按出现频次): #0072BD (蓝), #D95319 (橙), #EDB120 (黄), #7E2F8E (紫)
    —— 即 MATLAB R2014b+ 默认 colororder
  - 曲线线宽: 1.2 pt,实线(dashes=[] 0),无 CI 带 / 无误差棒 / 无阴影区
  - 画布: 单栏近正方形 2.75–2.76 x 1.87–2.03 in (宽高比 1.35–1.47),非宽扁横幅
  - 典型规格: Fig.7/8/9 为 4 条曲线、每条 9–10 个数据点(实心 marker);Fig.10 为 30 点
  - 字体: 图内文字为 Times 系(NimbusRomNo9L) 8 pt,图例/刻度 7–8 pt
  - 坐标轴: #262626, 0.3 pt;浅灰网格 #DFDFDF, 0.3 pt,实线
  - 结果图 y 轴一律为绝对 "Sum of semantic rate",一图只扫一个参数

本模块只提供样式,不含任何实验数值。
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Zhao 原文实测配色(MATLAB 默认顺序)
C_BLUE = "#0072BD"
C_ORANGE = "#D95319"
C_YELLOW = "#EDB120"
C_PURPLE = "#7E2F8E"
C_GREEN = "#77AC30"
C_DARK = "#262626"
C_GRID = "#DFDFDF"
C_GRAY = "#7F7F7F"

# 近正方形单栏画布: figsize=(3.2,2.4)+bbox tight -> 约 890x665 px (aspect 1.34),对齐 Zhao 2.75x2.0in/1.39
FIG_SQUARE = (3.2, 2.4)


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.0,
        "text.color": C_DARK,
        "axes.labelcolor": C_DARK,
        "axes.edgecolor": C_DARK,
        "xtick.color": C_DARK,
        "ytick.color": C_DARK,
        "axes.linewidth": 0.5,
        "patch.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "lines.markerfacecolor": "auto",
        "lines.markeredgewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "white",
        "legend.edgecolor": C_DARK,
        "legend.fancybox": False,
        "legend.borderpad": 0.28,
        "legend.labelspacing": 0.22,
        "legend.handlelength": 1.9,
        "legend.handletextpad": 0.45,
        "legend.borderaxespad": 0.35,
        "legend.columnspacing": 1.0,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def style_axes(ax):
    """四边框 + 刻度朝内 + #262626 轴色(MATLAB 默认 box on)。"""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C_DARK)
        sp.set_linewidth(0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True, colors=C_DARK)
    ax.set_axisbelow(True)
    ax.minorticks_off()
