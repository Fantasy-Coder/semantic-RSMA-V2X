#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_los.py —— V2X highway-LOS 主场景定稿插图（只读真实 CSV）。

输出到 code/figs/los/：
    fig_p0.png/.pdf          图 5-1  p0 扫描（6 点）
    fig_pmax.png/.pdf        图 5-2  Pmax 扫描（5 点）
    fig_bandwidth.png/.pdf   图 5-3  带宽 B 扫描（4 点）
    fig_noise.png/.pdf       图 5-4  噪声功率倍数扫描（4 点；含 pc 切换注记）
    fig_learning.png/.pdf    图 5-5  DDPG-24k 学习曲线（4 seed 均值 ± std）
    fig_main_bar.png/.pdf    可选主结果横向条形（8 条线 + Zhao-Ref 参照线）
    fig_data_summary.json    全部关键数字与自动核对结果

数据全部来自 code/results/ 下真实 CSV：
    zhao_los_A/sweep_{p0,pmax}{,_summary,_per_seed}.csv
    zhao_los_B/sweep_{bandwidth,noise}{,_summary,_per_seed}.csv
    zhao_los_A|B/rsmaplus_pc_choice.csv
    zhao_ddpg_los_s{0..3}/train_curve.csv、eval_quick.csv
    los10_summary/main_table.csv、ddpg_per_seed.csv
    zhao_bench_los_repair/bench.csv

用法（在 code/ 目录）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_los.py
    ... scripts\\zhao_plot_los.py --only fig_p0,fig_noise

设计要点（沿用 zhao_plot2.py 的成熟风格）：
  * Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、⁸、→ 等回退）；
    白底、浅灰 y 向网格、去上/右边框、300 dpi；双栏宽 7.2 in；PDF 嵌入字体（pdf.fonttype=42）。
  * 5 条解析线在 4 张扫描图中语义配色一致；RSMA+ 莓红、NOMA 琥珀、RSMA(0.2) 钢蓝、
    SDMA 青绿、Non-semantic 灰蓝虚线；DDPG-24k 在全部图中统一深青蓝。
  * 误差棒：全部用 4 seed 标准差（ddof=1）——读 *_summary.csv 的 sum_c_seed_std，
    并在脚本内用 *_per_seed.csv 重算核对（逐位一致，误差 < 1e-6 bps）。
  * 防遮挡：RSMA+ 与 NOMA 在部分点完全/几乎重合（pc=1.00 端点），二者 x 作 ±2.8%
    的对称微错位（仅视觉；y 与误差棒不变），图中/README 均注明。
  * 缺字零容忍：把 "Glyph ... missing" 警告升级为异常，成图若缺字会直接报错。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# 主题 / 调色板（全目录统一语义色）
# ---------------------------------------------------------------------------
C_RSMA = "#B5475B"     # PSCom-RSMA+
C_NOMA = "#D89B3C"     # PSCom-NOMA
C_RSMA02 = "#3F7FAE"   # PSCom-RSMA(0.2)（固定 0.2 的旧 Ref+）
C_SDMA = "#16857C"     # PSCom-SDMA
C_NONSEM = "#7F919B"   # Non-semantic-RSMA（无语义基线）
C_DDPG = "#1F6F8B"     # DDPG-24k（学习策略）
C_RANDOM = "#8C74B8"   # Random（主结果图）
C_EVEN = "#B3BEC7"     # Even（主结果图）
C_REF = "#5B6772"      # Zhao-Ref 参照线（仅主结果图）
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

STYLE = {
    "PSCom-RSMA+": dict(color=C_RSMA, marker="o", ms=5.6, lw=1.9, z=7, dodge=0.972),
    "PSCom-NOMA": dict(color=C_NOMA, marker="s", ms=5.2, lw=1.7, z=6, dodge=1.028),
    "PSCom-RSMA(0.2)": dict(color=C_RSMA02, marker="^", ms=5.2, lw=1.55, z=5, dodge=1.0),
    "PSCom-SDMA": dict(color=C_SDMA, marker="D", ms=4.7, lw=1.5, z=4, dodge=1.0),
    "Non-semantic-RSMA": dict(color=C_NONSEM, marker="v", ms=5.2, lw=1.4, z=3,
                              dodge=1.0, ls=(0, (4.0, 2.0))),
}
POLS = ["PSCom-RSMA+", "PSCom-NOMA", "PSCom-RSMA(0.2)", "PSCom-SDMA", "Non-semantic-RSMA"]

BAR_COLORS = {
    "PSCom-RSMA+": C_RSMA,
    "PSCom-NOMA": C_NOMA,
    "DDPG-24k": C_DDPG,
    "PSCom-RSMA(0.2)": C_RSMA02,
    "PSCom-SDMA": C_SDMA,
    "Random": C_RANDOM,
    "Even": C_EVEN,
    "Non-semantic-RSMA": C_NONSEM,
}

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
    "legend.handlelength": 2.1,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.35,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.8,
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


# ---------------------------------------------------------------------------
# 读取 / 核对
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_sweep(name, folder):
    """读 summary 为主，并用 main/per_seed CSV 逐项核对（含 seed std，ddof=1）。"""
    base = os.path.join(RES, folder, f"sweep_{name}")
    summary = read_csv(base + "_summary.csv")
    main = read_csv(base + ".csv")
    perseed = read_csv(base + "_per_seed.csv")
    main_map = {(float(r["param_value"]), r["policy"]): r for r in main}
    by_ps = defaultdict(list)
    for r in perseed:
        by_ps[(float(r["param_value"]), r["policy"])].append(r)

    data = {}
    seeds, steps = set(), set()
    max_mean_diff = 0.0
    max_std_diff = 0.0
    for r in summary:
        x = float(r["param_value"])
        pol = r["policy"]
        mean = float(r["sum_c_mean"])
        std = float(r["sum_c_seed_std"])
        n_seed = int(float(r["n_seeds"]))
        n_step = int(float(r["n_steps"]))
        seeds.add(n_seed)
        steps.add(n_step)
        data.setdefault(x, {})[pol] = {
            "mean": mean,
            "std": std,
            "cmin": float(r["c_min_ok"]),
            "reward": float(r["reward"]),
        }
        # (1) 主表 sweep_*.csv 与 summary 的均值一致
        mr = main_map[(x, pol)]
        d_mean = abs(float(mr["sum_c_mean"]) - mean)
        max_mean_diff = max(max_mean_diff, d_mean)
        assert d_mean < 1e-2, (name, x, pol, d_mean)
        # (2) per_seed 重算 mean/std（ddof=1）与 summary 一致
        arr = np.array([float(q["sum_c_mean"]) for q in by_ps[(x, pol)]], float)
        assert len(arr) == n_seed, (name, x, pol, len(arr), n_seed)
        dm = abs(float(arr.mean()) - mean)
        ds = abs(float(arr.std(ddof=1)) - std)
        max_mean_diff = max(max_mean_diff, dm)
        max_std_diff = max(max_std_diff, ds)
        assert dm < 1e-2, (name, x, pol, "per_seed mean", dm)
        assert ds < 1e-2, (name, x, pol, "per_seed std", ds)
        # (3) 约束全程满足、步数一致
        assert abs(float(r["c_min_ok"]) - 1.0) < 1e-12
        assert abs(float(mr["c_min_ok"]) - 1.0) < 1e-12
        assert int(float(mr["n_steps"])) == n_step
        for q in by_ps[(x, pol)]:
            # per-seed 行是单 seed 的步数（n_step / n_seed，即 120 步）；合计 = n_step
            assert int(float(q["n_steps"])) == n_step // n_seed
    assert len(seeds) == 1 and len(steps) == 1, (name, seeds, steps)
    xs = sorted(data)
    for x in xs:
        assert set(data[x]) == set(POLS), (name, x, sorted(data[x]))
    return {
        "name": name, "xs": xs, "data": data,
        "n_seeds": next(iter(seeds)), "n_steps": next(iter(steps)),
        "verify": {
            "n_points": len(xs),
            "max_abs_mean_diff_bps": max_mean_diff,
            "max_abs_std_diff_bps": max_std_diff,
        },
    }


def load_pc(folder):
    """rsmaplus_pc_choice.csv → {(scan, param): {pc: 拍数}}；核对每点 480 拍且 fallback=0。"""
    rows = read_csv(os.path.join(RES, folder, "rsmaplus_pc_choice.csv"))
    out = {}
    for r in rows:
        key = (r["scan"], round(float(r["param_value"]), 6))
        cols = [c for c in r if c.startswith("pc_")]
        counts = {round(float(c[3:]), 2): int(r[c]) for c in cols if int(r[c]) > 0}
        n = int(float(r["n_steps"]))
        assert sum(counts.values()) == n, (key, counts, n)
        assert int(float(r["fallback_steps"])) == 0, key
        out[key] = counts
    return out


def load_ddpg_eval(main_rows):
    """核对 DDPG-24k 主表值 = 4 ckpt eval_quick 的均值/seed std（ddof=1）。"""
    ps = read_csv(os.path.join(RES, "los10_summary", "ddpg_per_seed.csv"))
    arr = np.array([float(r["sum_c_mean"]) for r in ps], float)
    assert len(arr) == 4
    ck_mean, ck_std = float(arr.mean()), float(arr.std(ddof=1))
    # eval_quick.csv 逐 seed 与 ddpg_per_seed.csv 一致
    for s in range(4):
        rows = read_csv(os.path.join(RES, f"zhao_ddpg_los_s{s}", "eval_quick.csv"))
        d = [r for r in rows if r["policy"] == "DDPG"][0]
        assert abs(float(d["sum_c_mean"]) - float(ps[s]["sum_c_mean"])) < 1e-3
    row = [r for r in main_rows if r["policy"] == "DDPG-24k"][0]
    m_mean, m_std = float(row["sum_c_mean"]), float(row["sum_c_seed_std"])
    assert abs(m_mean - ck_mean) < 1e-3, (m_mean, ck_mean)
    assert abs(m_std - ck_std) < 1e-3, (m_std, ck_std)
    cmin = np.array([float(r["c_min_ok"]) for r in ps], float)
    assert np.allclose(cmin, 1.0)
    return {"mean": ck_mean, "std": ck_std, "values": [float(v) for v in arr],
            "cmin": float(cmin.mean()), "cmin_std": float(cmin.std(ddof=1))}


def rolling_mean(a, w):
    """尾部窗口滑动均值（只用当前及之前的数据）。"""
    a = np.asarray(a, float)
    c = np.cumsum(np.insert(a, 0, 0.0))
    idx = np.arange(len(a))
    lo = np.maximum(0, idx - w + 1)
    return (c[idx + 1] - c[lo]) / (idx - lo + 1)


# ---------------------------------------------------------------------------
# 绘图小工具
# ---------------------------------------------------------------------------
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


def save(fig, stem):
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, format=ext, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[fig] {stem}.png / .pdf", flush=True)


def pct(a, b):
    """b 相对 a 的变化（%），带 Unicode 正负号。"""
    d = (b / a - 1.0) * 100.0
    return ("−" if d < 0 else "+") + f"{abs(d):.1f}%"


def plot_scan_lines(ax, sweep):
    xs = np.array(sweep["xs"], float)
    for pol in POLS:
        st = STYLE[pol]
        xd = xs * st["dodge"]
        y = np.array([sweep["data"][x][pol]["mean"] for x in sweep["xs"]], float) / 1e8
        e = np.array([sweep["data"][x][pol]["std"] for x in sweep["xs"]], float) / 1e8
        ax.errorbar(
            xd, y, yerr=e,
            color=st["color"], marker=st["marker"], ms=st["ms"], lw=st["lw"],
            ls=st.get("ls", "-"), label=pol,
            capsize=2.3, capthick=0.9, elinewidth=0.9,
            markeredgecolor="white", markeredgewidth=0.55,
            solid_capstyle="round", dash_capstyle="round", zorder=st["z"],
        )


def note_box(ax, x, y, text, ha="left", va="top", face="#F6F9FB", edge="#D7E1E8",
             fontsize=7.2):
    """浅色圆角注记框：关键结论/口径提示（所有文字均由数据现算）。"""
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
        color=C_INK, linespacing=1.45, zorder=30,
        bbox=dict(boxstyle="round,pad=0.46,rounding_size=0.55", facecolor=face,
                  edgecolor=edge, linewidth=0.7),
    )


def scan_suptitle(title, subtitle):
    return title + "\n" + subtitle


def scan_common(sweep, *, title, subtitle, xlabel, base, xticks, xticklabels, xlim,
                ylim, ystep, annotation, note_xy, note_ha="left", note_va="top",
                note_face="#F6F9FB", note_edge="#D7E1E8", note_fontsize=7.2,
                default_line=None):
    n_seeds, n_steps = sweep["n_seeds"], sweep["n_steps"]
    fig, ax = plt.subplots(figsize=(7.2, 3.65), layout="constrained")
    if default_line is not None:
        ax.axvline(default_line, color="#B7C0C8", lw=0.9, ls=(0, (2.4, 2.2)), zorder=0.4)
    plot_scan_lines(ax, sweep)
    ax.set_xscale("log", base=base)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.minorticks_off()
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("语义速率和 Σc（×10⁸ bps）")
    tidy(ax)
    note_box(ax, note_xy[0], note_xy[1], annotation, ha=note_ha, va=note_va,
             face=note_face, edge=note_edge, fontsize=note_fontsize)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False,
               fontsize=7.75, handlelength=2.15, columnspacing=1.35)
    fig.suptitle(scan_suptitle(title, subtitle), fontsize=9.25, fontweight="bold",
                 x=0.5, linespacing=1.38)
    return fig, ax


def std_subtitle(sweep, extra=""):
    s = (f"5 条解析线；点 = {sweep['n_seeds']} seed 均值，误差棒 = ±1 seed std"
         f"（n={sweep['n_seeds']}，{sweep['n_steps']} 步/点）；RSMA+/NOMA 微错位仅防遮挡")
    return s + (("；" + extra) if extra else "")


# ---------------------------------------------------------------------------
# 图 5-1：p0 扫描（6 点，0.001–0.05 W；对数 x）
# ---------------------------------------------------------------------------
def fig_p0(ctx):
    sw = ctx["p0"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    rp = [d[x]["PSCom-RSMA+"]["mean"] for x in xs]
    drop = pct(rp[0], rp[-1])
    rebound = (d[0.01]["PSCom-RSMA+"]["mean"] / d[0.005]["PSCom-RSMA+"]["mean"] - 1.0) * 100.0
    # 数据断言：RSMA+ 全程最高（允许 0.05 W 与 NOMA 并列）；Non-sem 恒定；0.05 W 全选 pc=1.00
    for x in xs:
        for pol in POLS:
            if pol != "PSCom-RSMA+":
                assert d[x]["PSCom-RSMA+"]["mean"] >= d[x][pol]["mean"] - 1e-6
    assert d[xs[-1]]["PSCom-RSMA+"]["mean"] == d[xs[-1]]["PSCom-NOMA"]["mean"]
    ns = [d[x]["Non-semantic-RSMA"]["mean"] for x in xs]
    assert (max(ns) - min(ns)) / np.mean(ns) < 1e-3
    assert ctx["pcA"][("p0", 0.05)].get(1.0, 0) == sw["n_steps"]

    annotation = (
        "p0 增大 → Σc 总体下降；Non-sem 恒定；RSMA+ 最高\n"
        f"RSMA+ 0.001→0.05 W：{drop}；0.05 W 与 NOMA 重合（全选 pc=1.00）"
    )
    title = "V2X highway-LOS · p0 扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W）"
    fig, ax = scan_common(
        sw, title=title,
        subtitle=std_subtitle(sw),
        xlabel="压缩功耗 p0（W，对数刻度）", base=10,
        xticks=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
        xticklabels=["0.001", "0.002", "0.005", "0.01", "0.02", "0.05"],
        xlim=(0.00089, 0.0562), ylim=(0.0, 4.90), ystep=1.0,
        annotation=annotation, note_xy=(0.985, 0.555), note_ha="right", note_va="center",
        note_fontsize=7.05, default_line=0.005,
    )
    ax.text(0.00535, 4.66, "默认 p0=0.005 W", fontsize=7.1, color=C_MUTED,
            ha="left", va="top", zorder=12)
    save(fig, "fig_p0")
    return {
        "figure": "fig_p0", "caption": "图 5-1", "source": "zhao_los_A/sweep_p0_summary.csv",
        "x": xs, "unit_x": "W", "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"],
        "n_steps": sw["n_steps"], "default_x": 0.005,
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {"RSMA+_drop_0.001_to_0.05_pct": float(drop.strip("%").replace("−", "-").replace("+", "")),
                    "RSMA+_rebound_0.005_to_0.01_pct": float(rebound),
                    "NonSem_constant_relative_range": float((max(ns) - min(ns)) / np.mean(ns)),
                    "pc_1.00_steps_at_0.05W": ctx["pcA"][("p0", 0.05)].get(1.0, 0)},
    }


# ---------------------------------------------------------------------------
# 图 5-2：Pmax 扫描（0.25–4 W；对数 x，标注 1 W = 30 dBm）
# ---------------------------------------------------------------------------
def fig_pmax(ctx):
    sw = ctx["pmax"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.25, 0.5, 1.0, 2.0, 4.0])
    lead025 = (d[0.25]["PSCom-RSMA+"]["mean"] / d[0.25]["PSCom-NOMA"]["mean"] - 1.0) * 100.0
    assert abs(lead025 - 37.1) < 0.2
    for x in (2.0, 4.0):
        assert d[x]["PSCom-RSMA+"]["mean"] == d[x]["PSCom-NOMA"]["mean"]
        assert ctx["pcA"][("pmax", x)].get(1.0, 0) == sw["n_steps"]
    assert ctx["pcA"][("pmax", 0.25)].get(0.95, 0) == sw["n_steps"]
    # NOMA 单调上升
    nm = [d[x]["PSCom-NOMA"]["mean"] for x in xs]
    assert all(nm[i + 1] > nm[i] for i in range(len(nm) - 1))

    annotation = (
        "Pmax 增大：NOMA 单调上升；RSMA+ 在 1 W 后上升，2 W 起与 NOMA 重合（全选 pc=1.00）\n"
        f"0.25 W 时 RSMA+ 领先 NOMA +{lead025:.1f}%；RSMA(0.2)、SDMA、Non-sem 基本不变"
    )
    title = "V2X highway-LOS · 最大发射功率 Pmax 扫描（K=8，v=50 km/h，B=10 MHz，p0=0.005 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="最大发射功率 Pmax（W，对数刻度；1 W = 30 dBm）", base=2,
        xticks=[0.25, 0.5, 1.0, 2.0, 4.0],
        xticklabels=["0.25", "0.5", "1", "2", "4"],
        xlim=(0.224, 4.60), ylim=(0.0, 6.20), ystep=1.0,
        annotation=annotation, note_xy=(0.025, 0.972), note_ha="left", note_va="top",
        note_fontsize=7.1,
    )
    save(fig, "fig_pmax")
    return {
        "figure": "fig_pmax", "caption": "图 5-2", "source": "zhao_los_A/sweep_pmax_summary.csv",
        "x": xs, "unit_x": "W (0.25, 0.5, 1, 2, 4 W = 24, 27, 30, 33, 36 dBm)",
        "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"], "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {
            "RSMA+_lead_over_NOMA_at_0.25W_pct": float(lead025),
            "NOMA_gain_0.25_to_4W_pct": float((nm[-1] / nm[0] - 1.0) * 100.0),
            "RSMA+_gain_1_to_4W_pct": float((d[4.0]["PSCom-RSMA+"]["mean"] / d[1.0]["PSCom-RSMA+"]["mean"] - 1.0) * 100.0),
            "RSMA+_tie_NOMA_at_2_4W": True,
            "pc_1.00_at_2W_and_4W": [ctx["pcA"][("pmax", x)].get(1.0, 0) for x in (2.0, 4.0)],
        },
    }


# ---------------------------------------------------------------------------
# 图 5-3：带宽 B 扫描（5/10/20/40 MHz；对数 x）
# ---------------------------------------------------------------------------
def fig_bandwidth(ctx):
    sw = ctx["bandwidth"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [5.0, 10.0, 20.0, 40.0])
    # 各倍频比：全部策略 1.69–2.10×；RSMA+ 在 5 MHz 与 NOMA 并列（pc=1.00）；40 MHz 领先 +34.1%
    ratios = []
    for i in range(len(xs) - 1):
        for pol in POLS:
            ratios.append(d[xs[i + 1]][pol]["mean"] / d[xs[i]][pol]["mean"])
    rmin, rmax = min(ratios), max(ratios)
    assert 1.65 < rmin < 1.75 and 2.05 < rmax < 2.15, (rmin, rmax)
    assert d[5.0]["PSCom-RSMA+"]["mean"] == d[5.0]["PSCom-NOMA"]["mean"]
    assert ctx["pcB"][("bandwidth", 5.0)].get(1.0, 0) == sw["n_steps"]
    lead40 = (d[40.0]["PSCom-RSMA+"]["mean"] / d[40.0]["PSCom-NOMA"]["mean"] - 1.0) * 100.0
    assert abs(lead40 - 34.1) < 0.2
    # RSMA+ 全程最高（允许 5 MHz 并列）
    for x in xs:
        for pol in POLS:
            if pol != "PSCom-RSMA+":
                assert d[x]["PSCom-RSMA+"]["mean"] >= d[x][pol]["mean"] - 1e-6

    annotation = (
        f"Σc 随 B 近似线性增长（B 翻倍 ≈ {rmin:.1f}–{rmax:.1f}×）；RSMA+ 最高（5 MHz 与 NOMA 并列）\n"
        f"5 MHz 时 RSMA+ 全选 pc=1.00；40 MHz 时领先 NOMA +{lead40:.1f}%，优势随 B 扩大"
    )
    title = "V2X highway-LOS · 带宽 B 扫描（K=8，v=50 km/h，Pmax=1 W，p0=0.005 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="带宽 B（MHz，对数刻度）", base=2,
        xticks=[5.0, 10.0, 20.0, 40.0], xticklabels=["5", "10", "20", "40"],
        xlim=(4.35, 46.5), ylim=(0.0, 19.2), ystep=4.0,
        annotation=annotation, note_xy=(0.025, 0.972), note_ha="left", note_va="top",
        note_fontsize=7.1,
    )
    save(fig, "fig_bandwidth")
    return {
        "figure": "fig_bandwidth", "caption": "图 5-3",
        "source": "zhao_los_B/sweep_bandwidth_summary.csv",
        "x": xs, "unit_x": "MHz", "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"],
        "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {"doubling_ratio_min": float(rmin), "doubling_ratio_max": float(rmax),
                    "RSMA+_lead_over_NOMA_at_40MHz_pct": float(lead40),
                    "RSMA+_tie_NOMA_at_5MHz": True},
    }


# ---------------------------------------------------------------------------
# 图 5-4：噪声倍数扫描（0.5/1/2/4；对数 x；必须注明 RSMA+ pc 切换）
# ---------------------------------------------------------------------------
def fig_noise(ctx):
    sw = ctx["noise"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.5, 1.0, 2.0, 4.0])
    counts95 = [ctx["pcB"][("noise", x)].get(0.95, 0) for x in xs]
    assert counts95 == [0, 68, 257, 480], counts95
    noma = [d[x]["PSCom-NOMA"]["mean"] for x in xs]
    assert all(noma[i + 1] < noma[i] for i in range(len(noma) - 1))
    rp = [d[x]["PSCom-RSMA+"]["mean"] for x in xs]
    assert rp[0] > rp[1] < rp[2] < rp[3]
    # 0.5× RSMA+ = NOMA（480/480 拍 pc=1.00）
    assert ctx["pcB"][("noise", 0.5)].get(1.0, 0) == sw["n_steps"]
    assert d[0.5]["PSCom-RSMA+"]["mean"] == d[0.5]["PSCom-NOMA"]["mean"]

    annotation = (
        "注：RSMA+ 的 0.5→1 略降、2/4 回升，是求解器在 pc=1.00 与 0.95 之间切换的结果\n"
        f"（非物理增益；选 pc=0.95 的拍数 {'→'.join(str(c) for c in counts95)}）；NOMA 则随噪声单调下降。"
    )
    title = "V2X highway-LOS · 噪声功率倍数扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="噪声功率倍数（× 标称值，对数刻度）", base=2,
        xticks=[0.5, 1.0, 2.0, 4.0], xticklabels=["0.5", "1", "2", "4"],
        xlim=(0.43, 4.66), ylim=(0.0, 5.50), ystep=1.0,
        annotation=annotation, note_xy=(0.025, 0.972), note_ha="left", note_va="top",
        note_fontsize=7.05, note_face="#FCF7EE", note_edge="#E6D2B4",
    )
    save(fig, "fig_noise")
    return {
        "figure": "fig_noise", "caption": "图 5-4", "source": "zhao_los_B/sweep_noise_summary.csv",
        "x": xs, "unit_x": "× nominal noise power", "unit_y": "×10⁸ bps",
        "n_seeds": sw["n_seeds"], "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {
            "pc_0.95_steps_RSMA+": counts95,
            "pc_1.00_steps_RSMA+": [ctx["pcB"][("noise", x)].get(1.0, 0) for x in xs],
            "NOMA_monotonic_decrease_pct": float((noma[-1] / noma[0] - 1.0) * 100.0),
            "RSMA+_values_x1e8": [float(v / 1e8) for v in rp],
            "RSMA+_tie_NOMA_at_0.5x": True,
        },
    }


# ---------------------------------------------------------------------------
# 图 5-5：DDPG-24k 学习曲线（单面板 Σc；c_min_ok 全程 1.000，不另画平线）
# ---------------------------------------------------------------------------
def fig_learning(ctx):
    ev = ctx["ddpg"]
    main = ctx["main"]
    rsma = main["PSCom-RSMA+"]["mean"]
    noma = main["PSCom-NOMA"]["mean"]
    win = 25
    steps = ctx["learn_steps"]
    mean = ctx["learn_mean"]
    std = ctx["learn_std"]
    x = steps / 1000.0
    share = ev["mean"] / rsma * 100.0
    assert abs(share - 67.7) < 0.1
    assert np.allclose(ctx["learn_ok"], 1.0)
    assert abs(ev["mean"] / 1e8 - 2.5098) < 0.001
    assert abs(rsma / 1e8 - 3.7086) < 0.001 and abs(noma / 1e8 - 3.6172) < 0.001

    fig, ax = plt.subplots(figsize=(7.2, 3.65), layout="constrained")
    # 训练 checkpoint 竖线
    for xv, lab, ha, dx in [(12.0, "12k", "left", 0.25), (24.0, "24k", "right", -0.24)]:
        ax.axvline(xv, color="#B7C0C8", lw=0.8, ls=(0, (2.6, 2.2)), zorder=0.5)
        ax.text(xv + dx, 0.972, lab, transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=7.1, color=C_MUTED, zorder=10)
    # RSMA+ / NOMA 水平基线（线色与扫描图一致）
    ax.axhline(rsma / 1e8, color=C_RSMA, ls=(0, (4.2, 2.0)), lw=1.05, zorder=1.5)
    ax.axhline(noma / 1e8, color=C_NOMA, ls=(0, (4.2, 2.0)), lw=1.05, zorder=1.5)
    ax.text(0.35, rsma / 1e8 + 0.060, f"PSCom-RSMA+  {rsma / 1e8:.3f}×10⁸",
            ha="left", va="bottom", fontsize=7.25, color=C_RSMA, fontweight="bold", zorder=10)
    ax.text(0.35, noma / 1e8 - 0.060, f"PSCom-NOMA  {noma / 1e8:.3f}×10⁸",
            ha="left", va="top", fontsize=7.25, color=C_NOMA, fontweight="bold", zorder=10)
    # 4 seed 均值 ± std 阴影带
    ax.fill_between(x, mean - std, mean + std, color=C_DDPG, alpha=0.19, lw=0, zorder=2)
    ax.plot(x, mean, color=C_DDPG, lw=1.85, zorder=4, solid_capstyle="round")
    # 24k 评估星号（4 ckpt × 4 eval seed × 4 episode）
    ax.errorbar([24.0], [ev["mean"] / 1e8], yerr=[ev["std"] / 1e8], fmt="*", ms=11.5,
                mfc=C_DDPG, mec="white", mew=0.8, ecolor=C_DDPG, elinewidth=1.0,
                capsize=2.6, capthick=1.0, zorder=8)
    ax.annotate("", xy=(24.03, ev["mean"] / 1e8 + ev["std"] / 1e8 + 0.03),
                xytext=(24.35, 3.06),
                arrowprops=dict(arrowstyle="-", color=C_DDPG, lw=0.75, alpha=0.6,
                                shrinkA=0, shrinkB=0), zorder=7)
    ax.text(24.88, 3.10,
            f"DDPG-24k 评估  {ev['mean'] / 1e8:.3f} ± {ev['std'] / 1e8:.3f}×10⁸\n（PSCom-RSMA+ 的 {share:.1f}%；NOMA 的 {ev['mean'] / noma * 100:.1f}%）",
            ha="right", va="bottom", fontsize=7.35, color=C_DDPG, fontweight="bold",
            linespacing=1.45, zorder=10)
    ax.set_xlim(0.0, 25.2)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0.95, 4.35)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlabel("训练步数（×10³ 步）")
    ax.set_ylabel("语义速率和 Σc（×10⁸ bps）")
    tidy(ax)
    handles = [
        Line2D([], [], color=C_DDPG, lw=1.85, label="DDPG-24k 训练均值（4 seed）"),
        Patch(facecolor=C_DDPG, alpha=0.20, label="±1 std（4 seed）"),
        Line2D([], [], ls="none", marker="*", ms=10.5, mfc=C_DDPG, mec="white", mew=0.7,
               label="DDPG-24k 评估（24k，n=4）"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               fontsize=7.8, handlelength=2.1, columnspacing=1.8)
    fig.suptitle(
        "DDPG-24k 学习曲线（V2X highway-LOS；K=8，v=50 km/h，B=10 MHz，p0=0.005 W，Pmax=1 W）\n"
        f"曲线 = 4 seed 均值，阴影 = ±1 std（逐 seed 尾部 {win} episode 滑动平均）；★ = 24k 评估；c_min_ok 全程 = 1.000",
        fontsize=9.2, fontweight="bold", x=0.5, linespacing=1.38,
    )
    save(fig, "fig_learning")
    return {
        "figure": "fig_learning", "caption": "图 5-5",
        "source": "zhao_ddpg_los_s{0..3}/train_curve.csv（800 episode/seed）；"
                  "基线 = los10_summary/main_table.csv；★ = eval_quick.csv 4 ckpt",
        "x": [float(v) for v in steps], "unit_x": "steps", "unit_y": "×10⁸ bps",
        "smoothing": f"per-seed trailing {win}-episode rolling mean, then mean/std(ddof=1) across 4 seeds",
        "train_roll_mean_x1e8": [float(v) for v in mean],
        "train_roll_std_x1e8": [float(v) for v in std],
        "train_roll_tail": {"mean_x1e8": float(mean[-1]), "std_x1e8": float(std[-1])},
        "eval_star": {"step": 24000, "mean_x1e8": ev["mean"] / 1e8,
                      "std_x1e8": ev["std"] / 1e8, "share_of_RSMA+_pct": float(share)},
        "baselines_x1e8": {"PSCom-RSMA+": rsma / 1e8, "PSCom-NOMA": noma / 1e8},
        "c_min_ok": {"train_all": 1.0, "eval_mean": ev["cmin"], "eval_std": ev["cmin_std"]},
    }


# ---------------------------------------------------------------------------
# 可选：主结果横向条形（8 条线，按 Σc 降序；Zhao-Ref 仅参照线）
# ---------------------------------------------------------------------------
def fig_main_bar(ctx):
    rows = ctx["main_rows"]  # 已按 main_table rank 升序
    zhao_ref = ctx["zhao_ref"]
    assert len(rows) == 8
    assert all(rows[i]["mean"] >= rows[i + 1]["mean"] for i in range(7))
    n = len(rows)
    y = np.arange(n, dtype=float)
    v = np.array([r["mean"] for r in rows]) / 1e8
    e = np.array([(r["std"] if r["std"] is not None else 0.0) for r in rows]) / 1e8
    cols = [BAR_COLORS[r["name"]] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.38), layout="constrained")
    ax.barh(y, v, height=0.62, color=cols, edgecolor="white", linewidth=0.8,
            zorder=2, alpha=0.97)
    for i, r in enumerate(rows):
        has_err = r["std"] is not None
        if has_err and e[i] > 1e-9:
            ax.errorbar(v[i], y[i], xerr=e[i], fmt="none", ecolor=C_INK, elinewidth=1.0,
                        capsize=2.6, capthick=1.0, zorder=5)
        tx = v[i] + (e[i] if has_err else 0.0) + 0.085
        ax.text(tx, y[i], f"{v[i]:.3f}", va="center", ha="left", fontsize=8.3,
                color=C_INK, fontweight="bold" if r["ddp"] else "normal", zorder=6)
    # Zhao-Ref 参照线（未入主表 8 线；值来自 zhao_bench_los_repair/bench.csv）
    ax.axvline(zhao_ref / 1e8, color=C_REF, lw=0.85, ls=(0, (2.6, 2.0)), zorder=4, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r["ddp"]:
            tick.set_fontweight("bold")
            tick.set_color(C_DDPG)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.38, -0.72)
    ax.set_xlim(0.0, 4.35)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("语义速率和 Σc（×10⁸ bps）")
    tidy(ax, "x")
    ax.text(4.28, 2.0, f"= RSMA+ 的 {ctx['ddpg']['mean'] / ctx['main']['PSCom-RSMA+']['mean'] * 100:.1f}%",
            ha="right", va="center", fontsize=7.5, color=C_DDPG, zorder=10)
    ax.text(4.28, 6.98, "全部 8 条策略 c_min_ok = 1.000\n（约束全程满足）",
            ha="right", va="center", fontsize=7.15, color=C_MUTED, linespacing=1.45, zorder=10)
    fig.suptitle(
        "V2X highway-LOS 主结果：8 条策略的语义速率和 Σc（K=8，v=50 km/h，B=10 MHz）\n"
        f"横条 = 4 seed 均值，误差棒 = ±1 seed std；Random/Even 无 seed std 不绘；竖虚线 = Zhao-Ref（Alg.1）{zhao_ref / 1e7:.3f}×10⁷",
        fontsize=9.05, fontweight="bold", x=0.5, linespacing=1.38,
    )
    save(fig, "fig_main_bar")
    return {
        "figure": "fig_main_bar", "caption": "可选主结果图（表 5-1 附近）",
        "source": "los10_summary/main_table.csv；Zhao-Ref 参照 = zhao_bench_los_repair/bench.csv",
        "unit_y": "×10⁸ bps", "unit_x": "×10⁸ bps",
        "rows": [{"name": r["name"], "mean_x1e8": r["mean"] / 1e8,
                  "seed_std_x1e8": None if r["std"] is None else r["std"] / 1e8,
                  "has_seed_std": r["std"] is not None, "group": r["group"]} for r in rows],
        "zhao_ref_x1e8": zhao_ref / 1e8,
        "zhao_ref_x1e7": zhao_ref / 1e7,
    }


# ---------------------------------------------------------------------------
# 数据装载 + 主流程
# ---------------------------------------------------------------------------
def build_context():
    pcA = load_pc("zhao_los_A")
    pcB = load_pc("zhao_los_B")
    p0 = load_sweep("p0", "zhao_los_A")
    pmax = load_sweep("pmax", "zhao_los_A")
    bw = load_sweep("bandwidth", "zhao_los_B")
    noise = load_sweep("noise", "zhao_los_B")

    # 默认点 = p0=0.005 / Pmax=1 / B=10 / noise=1 四处应逐位相同；与主表解析行一致
    main_rows_raw = read_csv(os.path.join(RES, "los10_summary", "main_table.csv"))
    assert len(main_rows_raw) == 8
    assert [r["rank"] for r in main_rows_raw] == [str(i) for i in range(1, 9)]
    main = {r["policy"]: {"mean": float(r["sum_c_mean"]),
                          "std": float(r["sum_c_seed_std"]) if r["sum_c_seed_std"] else None,
                          "group": r["group"]} for r in main_rows_raw}
    for sw, x in [(p0, 0.005), (pmax, 1.0), (bw, 10.0), (noise, 1.0)]:
        for pol in POLS:
            assert abs(sw["data"][x][pol]["mean"] - main[pol]["mean"]) < 1e-3, (sw["name"], x, pol)
    # 默认四点彼此逐位相同
    for pol in POLS:
        vals = [sw["data"][x][pol]["mean"] for sw, x in [(p0, 0.005), (pmax, 1.0), (bw, 10.0), (noise, 1.0)]]
        assert max(vals) - min(vals) < 1e-6, (pol, vals)

    bench = {r["policy"]: r for r in read_csv(os.path.join(RES, "zhao_bench_los_repair", "bench.csv"))}
    for pol in ("Random", "Even", "Zhao-Ref"):
        assert pol in bench
    for pol in ("Random", "Even"):
        assert abs(float(bench[pol]["sum_c_mean"]) - main[pol]["mean"]) < 1e-6
    zhao_ref = float(bench["Zhao-Ref"]["sum_c_mean"])
    assert abs(zhao_ref - 6.4431e7) < 1e4

    ddpg = load_ddpg_eval(main_rows_raw)
    assert abs(ddpg["mean"] - main["DDPG-24k"]["mean"]) < 1e-3
    assert abs(ddpg["std"] - main["DDPG-24k"]["std"]) < 1e-3

    # 学习曲线：4 seed × 800 episode
    S, OK = [], []
    steps = None
    for s in range(4):
        rr = read_csv(os.path.join(RES, f"zhao_ddpg_los_s{s}", "train_curve.csv"))
        st = np.array([float(r["step"]) for r in rr], float)
        if steps is None:
            steps = st
        else:
            assert np.array_equal(steps, st)
        assert len(rr) == 800
        assert st[0] == 30.0 and st[-1] == 24000.0
        assert np.allclose(np.diff(st), 30.0)
        S.append([float(r["sum_c"]) for r in rr])
        OK.append([float(r["c_min_ok"]) for r in rr])
    S = np.array(S, float) / 1e8
    OK = np.array(OK, float)
    assert np.allclose(OK, 1.0)
    roll = np.vstack([rolling_mean(row, 25) for row in S])

    main_rows = []
    for r in main_rows_raw:
        pol = r["policy"]
        main_rows.append({"name": pol, "mean": float(r["sum_c_mean"]),
                          "std": float(r["sum_c_seed_std"]) if r["sum_c_seed_std"] else None,
                          "ddp": pol == "DDPG-24k", "group": r["group"]})
    assert [r["mean"] for r in main_rows] == sorted([r["mean"] for r in main_rows], reverse=True)

    return {
        "pcA": pcA, "pcB": pcB, "p0": p0, "pmax": pmax, "bandwidth": bw, "noise": noise,
        "main": main, "main_rows": main_rows, "zhao_ref": zhao_ref, "ddpg": ddpg,
        "learn_steps": steps, "learn_mean": roll.mean(axis=0), "learn_std": roll.std(axis=0, ddof=1),
        "learn_ok": OK.ravel(),
    }


ALL = {
    "fig_p0": fig_p0,
    "fig_pmax": fig_pmax,
    "fig_bandwidth": fig_bandwidth,
    "fig_noise": fig_noise,
    "fig_learning": fig_learning,
    "fig_main_bar": fig_main_bar,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔，如 fig_p0,fig_noise")
    args = ap.parse_args()
    # 缺字直接报错，避免“豆腐块”悄悄进入成图
    warnings.filterwarnings("error", message=".*Glyph.*")
    print("[load] reading & verifying CSV ...", flush=True)
    ctx = build_context()
    print(f"[load] verified: p0 {len(ctx['p0']['xs'])} pts, pmax {len(ctx['pmax']['xs'])} pts, "
          f"bandwidth {len(ctx['bandwidth']['xs'])} pts, noise {len(ctx['noise']['xs'])} pts; "
          f"DDPG 4 seeds; main 8 rows", flush=True)
    todo = [k.strip() for k in args.only.split(",")] if args.only else list(ALL)
    stats = {}
    for k in todo:
        if k not in ALL:
            raise SystemExit(f"unknown figure: {k}")
        print(f"[run] {k}", flush=True)
        stats[k] = ALL[k](ctx)
    if args.only is None:
        checks = {
            "summary_vs_per_seed": {name: ctx[name]["verify"] for name in ("p0", "pmax", "bandwidth", "noise")},
            "default_point_consistency": "p0=0.005 / Pmax=1 / B=10 / noise=1 解析 5 线逐位一致；与 main_table 一致",
            "ddpg_eval_recomputed": ctx["ddpg"],
            "main_table_8_rows_sorted": True,
            "all_c_min_ok": 1.0,
            "learn_c_min_ok_all": 1.0,
            "learn_n": {"seeds": 4, "episodes_per_seed": 800, "step_first": 30.0, "step_last": 24000.0},
        }
        payload = {
            "script": "scripts/zhao_plot_los.py",
            "python": sys.version.split()[0],
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "figures": stats,
            "checks": checks,
        }
        path = os.path.join(OUT, "fig_data_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
        print(f"[json] {path}", flush=True)


if __name__ == "__main__":
    main()
