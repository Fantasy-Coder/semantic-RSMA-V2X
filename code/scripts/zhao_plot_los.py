#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_los.py —— V2X highway-LOS 主场景定稿插图（基础修复后重画；只读真实 CSV）。

本版对应第十三批“基础复核与修复”后的重跑数据（B 轮修复）：
    * 动作编解码 logit clip ±3 → ±8；
    * RSMA+ 的 p_c 网格 13 点 → 24 点（含 0.99 / 0.995 / 0.998 / 0.999）；
    * DDPG out_scale=2 → 5 重训（zhao_ddpg_los_os5_s0..3，4 seed × 24k）。
旧 tag（zhao_los_A/B、zhao_ddpg_los_s*、zhao_hybrid_ddpg_los、los10_summary）
一律不再用于本目录旧图以外的读取。

输出到 code/figs/los/：
    fig_p0.png/.pdf          图 5-1  p0 扫描（6 点）
    fig_pmax.png/.pdf        图 5-2  Pmax 扫描（5 点）
    fig_bandwidth.png/.pdf   图 5-3  带宽 B 扫描（4 点）
    fig_noise.png/.pdf       图 5-4  噪声功率倍数扫描（4 点；修复后单调下降）
    fig_learning.png/.pdf    图 5-5  DDPG-24k（os5）学习曲线（4 seed 均值 ± std）
    fig_main_bar.png/.pdf    备用主结果横向条形（10 条线；Zhao-Ref 仅参照线）
    fig_data_summary.json    全部关键数字与自动核对结果

数据全部来自 code/results/ 下修复后 CSV：
    zhao_los2_A/sweep_{p0,pmax}{,_summary,_per_seed}.csv
    zhao_los2_B/sweep_{bandwidth,noise}{,_summary,_per_seed}.csv
    zhao_los2_A|B/rsmaplus_pc_choice.csv
    zhao_ddpg_los_os5_s{0..3}/train_curve.csv、eval_quick.csv
    zhao_ddpg_los_s{0..3}/train_curve.csv（仅作旧 os2 对照曲线）
    zhao_hybrid_ddpg_los_os5/bench.csv、zhao_hybrid_ddpg_los2/bench.csv
    zhao_bench_los2_repair/bench.csv（Random / Even / Zhao-Ref）

用法（在 code/ 目录）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_los.py
    ... scripts\\zhao_plot_los.py --only fig_p0,fig_noise

设计要点（沿用原 zhao_plot2.py / zhao_plot_los.py 的成熟风格）：
  * Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、⁸、→ 等回退）；
    白底、浅灰 y 向网格、去上/右边框、300 dpi；双栏宽 7.2 in；PDF 嵌入字体（pdf.fonttype=42）。
  * 5 条解析线在 4 张扫描图中语义配色一致；RSMA+ 莓红、NOMA 琥珀、RSMA(0.2) 钢蓝、
    SDMA 青绿、Non-semantic 灰蓝虚线；DDPG 统一深青蓝；DDPG-A 绿；DDPG+闭式a 中蓝。
  * 误差棒：解析五线 = 4 seed 标准差（ddof=1），读 *_summary.csv 的 sum_c_seed_std，
    并在脚本内用 *_per_seed.csv 重算核对；DDPG / 混合 = bench.csv 的 sum_c_ckpt_std
    （4 个 ckpt 各自 480 步 eval 均值的 std，ddof=1；与第十三批总表所报 ± 一致），
    并用 4 个 eval_quick.csv 核对均值与 ckpt std；bench 的 sum_c_seed_std 仅作脚注。
  * 修复后 RSMA+ 在所有扫描点严格高于 NOMA（不再有 pc=1.00 并列），因此不再使用
    x 微错位；all c_min_ok = 1.000。
  * 缺字零容忍：把 "Glyph ... missing" 警告升级为异常，成图若缺字会直接报错。
"""
from __future__ import annotations

import argparse
import csv
import json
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
C_RSMA = "#B5475B"      # PSCom-RSMA+
C_NOMA = "#D89B3C"      # PSCom-NOMA
C_RSMA02 = "#3F7FAE"    # PSCom-RSMA(0.2)
C_SDMA = "#16857C"      # PSCom-SDMA
C_NONSEM = "#7F919B"    # Non-semantic-RSMA
C_DDPG = "#1F6F8B"      # DDPG-24k（os5；学习策略）
C_DDPGA = "#2E8B57"     # DDPG-A（os5；DDPG + 解析 ρ,a）
C_DDPGA_CLOSED = "#5B8FBE"  # DDPG+闭式a（os5；中间混合变体）
C_DDPG_OLD = "#8C9DA8"  # 旧 os2 对照（浅灰蓝）
C_RANDOM = "#8C74B8"    # Random
C_EVEN = "#B3BEC7"      # Even
C_REF = "#5B6772"       # Zhao-Ref 参照线（仅主结果图）
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

STYLE = {
    "PSCom-RSMA+": dict(color=C_RSMA, marker="o", ms=5.6, lw=1.9, z=7),
    "PSCom-NOMA": dict(color=C_NOMA, marker="s", ms=5.2, lw=1.7, z=6),
    "PSCom-RSMA(0.2)": dict(color=C_RSMA02, marker="^", ms=5.2, lw=1.55, z=5),
    "PSCom-SDMA": dict(color=C_SDMA, marker="D", ms=4.7, lw=1.5, z=4),
    "Non-semantic-RSMA": dict(color=C_NONSEM, marker="v", ms=5.2, lw=1.4, z=3,
                              ls=(0, (4.0, 2.0))),
}
POLS = ["PSCom-RSMA+", "PSCom-NOMA", "PSCom-RSMA(0.2)", "PSCom-SDMA", "Non-semantic-RSMA"]

# 24 点 p_c 网格（rsmaplus_pc_choice.csv 的列）
PC_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
           0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0)

BAR_COLORS = {
    "PSCom-RSMA+": C_RSMA,
    "DDPG-A(os5)": C_DDPGA,
    "PSCom-NOMA": C_NOMA,
    "DDPG+闭式a(os5)": C_DDPGA_CLOSED,
    "DDPG(os5)": C_DDPG,
    "PSCom-RSMA(0.2)": C_RSMA02,
    "PSCom-SDMA": C_SDMA,
    "Random": C_RANDOM,
    "Even": C_EVEN,
    "Non-semantic-RSMA": C_NONSEM,
}
MAIN_ORDER = ["PSCom-RSMA+", "DDPG-A(os5)", "PSCom-NOMA", "DDPG+闭式a(os5)", "DDPG(os5)",
              "PSCom-RSMA(0.2)", "PSCom-SDMA", "Random", "Even", "Non-semantic-RSMA"]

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
        # (1) sweep_*.csv 与 summary 的均值一致
        mr = main_map[(x, pol)]
        d_mean = abs(float(mr["sum_c_mean"]) - mean)
        max_mean_diff = max(max_mean_diff, d_mean)
        assert d_mean < 1e-2, (name, x, pol, d_mean)
        # (2) per_seed 重算 mean/std（ddof=1）与 summary 一致
        arr = np.array([float(q["sum_c_mean"]) for q in by_ps[(x, pol)]], float)
        assert len(arr) == n_seed, (name, x, pol, len(arr), n_seed)
        assert sorted(int(float(q["seed"])) for q in by_ps[(x, pol)]) == [2000, 2001, 2002, 2003]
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
            assert abs(float(q["c_min_ok"]) - 1.0) < 1e-12
    assert len(seeds) == 1 and len(steps) == 1, (name, seeds, steps)
    assert next(iter(seeds)) == 4 and next(iter(steps)) == 480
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
    """rsmaplus_pc_choice.csv → {(scan, param): {pc: 拍数}}；核对 24 点网格、480 拍、fallback=0。"""
    rows = read_csv(os.path.join(RES, folder, "rsmaplus_pc_choice.csv"))
    out = {}
    for r in rows:
        key = (r["scan"], round(float(r["param_value"]), 6))
        cols = [c for c in r if c.startswith("pc_")]
        grid = tuple(sorted(round(float(c[3:]), 3) for c in cols))
        assert grid == PC_GRID, (folder, key, len(grid))
        assert abs(float(r["mean_feasible_pc"]) - 24.0) < 1e-12, (folder, key)
        counts = {round(float(c[3:]), 3): int(r[c]) for c in cols if int(r[c]) > 0}
        n = int(float(r["n_steps"]))
        assert n == 480 and sum(counts.values()) == n, (key, counts, n)
        assert int(float(r["fallback_steps"])) == 0, key
        # 修复后 RSMA+ 的最优 p_c 只落在网格高端 0.99–0.999，不再选 1.000 端点
        assert all(0.99 <= k <= 0.999 for k in counts), (folder, key, counts)
        assert counts.get(1.0, 0) == 0, (folder, key)
        out[key] = counts
    return out


def load_hybrid(tag):
    """读混合策略 bench.csv（DDPG / DDPG+闭式a / DDPG+解析rho,a）。"""
    rows = read_csv(os.path.join(RES, tag, "bench.csv"))
    out = {}
    for r in rows:
        assert abs(float(r["c_min_ok"]) - 1.0) < 1e-12, (tag, r["policy"])
        assert int(float(r["n_steps"])) == 1920, (tag, r["policy"])
        out[r["policy"]] = {
            "mean": float(r["sum_c_mean"]),
            "seed_std": float(r["sum_c_seed_std"]),
            "ckpt_std": float(r["sum_c_ckpt_std"]),
            "cmin": float(r["c_min_ok"]),
            "reward": float(r["reward"]),
            "pc_mean": float(r["p_c_frac_mean"]),
            "n_steps": int(float(r["n_steps"])),
        }
    assert set(out) == {"DDPG", "DDPG+闭式a", "DDPG+解析rho,a"}, (tag, sorted(out))
    return out


def load_ddpg_eval(hybrid, folder):
    """核对 DDPG-24k 主表值 = 4 ckpt eval_quick 的均值；误差棒统一用 bench 的 ckpt std。"""
    ck = []
    for s in range(4):
        rows = read_csv(os.path.join(RES, f"{folder}_s{s}", "eval_quick.csv"))
        d = [r for r in rows if r["policy"] == "DDPG"]
        assert len(d) == 1
        d = d[0]
        assert abs(float(d["c_min_ok_rate"]) - 1.0) < 1e-12
        ck.append(float(d["sum_c_mean"]))
    ck = np.array(ck, float)
    b = hybrid["DDPG"]
    assert abs(float(ck.mean()) - b["mean"]) < 1e-3, (ck.mean(), b["mean"])
    assert abs(float(ck.std(ddof=1)) - b["ckpt_std"]) < 1e-3, (ck.std(ddof=1), b["ckpt_std"])
    return {
        "mean": b["mean"], "std": b["ckpt_std"], "seed_std": b["seed_std"],
        "ckpt_std": b["ckpt_std"], "values": [float(v) for v in ck],
        "cmin": b["cmin"], "n_steps": b["n_steps"],
    }


def load_train(tag):
    """读 4 seed × 800 episode 训练曲线；返回 steps, sum_c(×1e8), c_min_ok。"""
    S, OK = [], []
    steps = None
    for s in range(4):
        rr = read_csv(os.path.join(RES, f"{tag}_s{s}", "train_curve.csv"))
        st = np.array([float(r["step"]) for r in rr], float)
        if steps is None:
            steps = st
        else:
            assert np.array_equal(steps, st), (tag, s)
        assert len(rr) == 800, (tag, s, len(rr))
        assert st[0] == 30.0 and st[-1] == 24000.0, (tag, s, st[0], st[-1])
        assert np.allclose(np.diff(st), 30.0), (tag, s)
        S.append([float(r["sum_c"]) for r in rr])
        OK.append([float(r["c_min_ok"]) for r in rr])
    S = np.array(S, float) / 1e8
    OK = np.array(OK, float)
    assert np.allclose(OK, 1.0), (tag, float(OK.min()))
    return steps, S, OK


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


def pct_val(a, b):
    """b 相对 a 的变化（%，带符号数值）。"""
    return (b / a - 1.0) * 100.0


def fmt_pct(v):
    """数值百分比 → 带 Unicode 正负号字符串。"""
    return ("−" if v < 0 else "+") + f"{abs(v):.1f}%"


def plot_scan_lines(ax, sweep):
    xs = np.array(sweep["xs"], float)
    for pol in POLS:
        st = STYLE[pol]
        y = np.array([sweep["data"][x][pol]["mean"] for x in sweep["xs"]], float) / 1e8
        e = np.array([sweep["data"][x][pol]["std"] for x in sweep["xs"]], float) / 1e8
        ax.errorbar(
            xs, y, yerr=e,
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


def scan_common(sweep, *, title, subtitle, xlabel, base, xticks, xticklabels, xlim,
                ylim, ystep, annotation, note_xy, note_ha="left", note_va="top",
                note_face="#F6F9FB", note_edge="#D7E1E8", note_fontsize=7.2,
                default_line=None):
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
    fig.suptitle(title + "\n" + subtitle, fontsize=9.25, fontweight="bold",
                 x=0.5, linespacing=1.38)
    return fig, ax


def std_subtitle(sweep, extra=""):
    s = (f"5 条解析线；点 = {sweep['n_seeds']} seed 均值，误差棒 = ±1 seed std"
         f"（n={sweep['n_seeds']}，{sweep['n_steps']} 步/点）；24 点 p_c 网格（含 0.99–0.999）")
    return s + (("；" + extra) if extra else "")


# ---------------------------------------------------------------------------
# 图 5-1：p0 扫描（6 点，0.001–0.05 W；对数 x）
# ---------------------------------------------------------------------------
def fig_p0(ctx):
    sw = ctx["p0"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    # 修复后：5 线均随 p0 单调不升（RSMA+/NOMA 严格降）；Non-sem 恒定
    for pol in POLS:
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] <= vals[i] + 1e-6 for i in range(len(vals) - 1)), (pol, vals)
    for pol in ("PSCom-RSMA+", "PSCom-NOMA"):
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)), (pol, vals)
    # RSMA+ 全程严格高于其余 4 线（修复后不再有并列）
    for x in xs:
        for pol in POLS[1:]:
            assert d[x]["PSCom-RSMA+"]["mean"] > d[x][pol]["mean"] + 1e5, (x, pol)
    ns = [d[x]["Non-semantic-RSMA"]["mean"] for x in xs]
    assert (max(ns) - min(ns)) / np.mean(ns) < 1e-3
    # p_c 只在 0.99–0.999 高端网格；p0=0.02 含 3/480 拍 0.995
    for x in xs:
        assert all(0.99 <= k <= 0.999 for k in ctx["pcA"][("p0", x)])
    assert ctx["pcA"][("p0", 0.02)].get(0.995, 0) == 3
    assert ctx["pcA"][("p0", 0.05)].get(1.0, 0) == 0

    rp = [d[x]["PSCom-RSMA+"]["mean"] for x in xs]
    noma = [d[x]["PSCom-NOMA"]["mean"] for x in xs]
    drop_rp = pct_val(rp[0], rp[-1])
    drop_noma = pct_val(noma[0], noma[-1])
    lead_def = (d[0.005]["PSCom-RSMA+"]["mean"] / d[0.005]["PSCom-NOMA"]["mean"] - 1.0) * 100.0
    lead_last = (d[0.05]["PSCom-RSMA+"]["mean"] / d[0.05]["PSCom-NOMA"]["mean"] - 1.0) * 100.0

    annotation = (
        f"p0 增大 → Σc 下降：RSMA+ {fmt_pct(drop_rp)}，NOMA {fmt_pct(drop_noma)}；Non-sem 恒定\n"
        f"RSMA+ 领先 NOMA +{lead_def:.1f}%（默认）→ +{lead_last:.1f}%（0.05 W）；p_c 集中 0.998–0.999"
    )
    title = "V2X highway-LOS · p0 扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W）"
    fig, ax = scan_common(
        sw, title=title,
        subtitle=std_subtitle(sw),
        xlabel="压缩功耗 p0（W，对数刻度）", base=10,
        xticks=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
        xticklabels=["0.001", "0.002", "0.005", "0.01", "0.02", "0.05"],
        xlim=(0.00089, 0.0562), ylim=(0.0, 7.0), ystep=1.0,
        annotation=annotation, note_xy=(0.985, 0.49), note_ha="right", note_va="center",
        note_fontsize=7.05, default_line=0.005,
    )
    ax.text(0.00535, 6.78, "默认 p0=0.005 W", fontsize=7.1, color=C_MUTED,
            ha="left", va="top", zorder=12)
    save(fig, "fig_p0")
    return {
        "figure": "fig_p0", "caption": "图 5-1", "source": "zhao_los2_A/sweep_p0_summary.csv",
        "x": xs, "unit_x": "W", "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"],
        "n_steps": sw["n_steps"], "default_x": 0.005,
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {
            "RSMA+_drop_0.001_to_0.05_pct": float(drop_rp),
            "NOMA_drop_0.001_to_0.05_pct": float(drop_noma),
            "RSMA+_lead_over_NOMA_default_pct": float(lead_def),
            "RSMA+_lead_over_NOMA_0.05W_pct": float(lead_last),
            "NonSem_constant_relative_range": float((max(ns) - min(ns)) / np.mean(ns)),
            "pc_choice_per_point": {str(x): {str(k): v for k, v in ctx["pcA"][("p0", x)].items()}
                                    for x in xs},
            "pc_1.00_steps_total": sum(ctx["pcA"][("p0", x)].get(1.0, 0) for x in xs),
        },
    }


# ---------------------------------------------------------------------------
# 图 5-2：Pmax 扫描（0.25–4 W；对数 x，标注 1 W = 30 dBm）
# ---------------------------------------------------------------------------
def fig_pmax(ctx):
    sw = ctx["pmax"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.25, 0.5, 1.0, 2.0, 4.0])
    rp = [d[x]["PSCom-RSMA+"]["mean"] for x in xs]
    nm = [d[x]["PSCom-NOMA"]["mean"] for x in xs]
    assert all(rp[i + 1] > rp[i] for i in range(len(rp) - 1))
    assert all(nm[i + 1] > nm[i] for i in range(len(nm) - 1))
    for x in xs:
        for pol in POLS[1:]:
            assert d[x]["PSCom-RSMA+"]["mean"] > d[x][pol]["mean"] + 1e5, (x, pol)
    # 其余三线基本不变（≤ +0.4%）
    for pol in ("PSCom-RSMA(0.2)", "PSCom-SDMA", "Non-semantic-RSMA"):
        chg = abs(pct_val(d[xs[0]][pol]["mean"], d[xs[-1]][pol]["mean"]))
        assert chg < 0.5, (pol, chg)
    # p_c 随 Pmax 增大向 0.999 移动；2、4 W 全选 0.999
    assert ctx["pcA"][("pmax", 2.0)].get(0.999, 0) == 480
    assert ctx["pcA"][("pmax", 4.0)].get(0.999, 0) == 480
    assert set(ctx["pcA"][("pmax", 0.25)]) == {0.99, 0.995}
    assert ctx["pcA"][("pmax", 0.25)].get(1.0, 0) == 0

    gain_rp = pct_val(rp[0], rp[-1])
    gain_nm = pct_val(nm[0], nm[-1])
    lead025 = (rp[0] / nm[0] - 1.0) * 100.0
    lead4 = (rp[-1] / nm[-1] - 1.0) * 100.0

    annotation = (
        f"Pmax ↑：RSMA+、NOMA 单调上升（{fmt_pct(gain_rp)} / {fmt_pct(gain_nm)}）；RSMA+ 全程最高\n"
        f"领先 NOMA +{lead025:.1f}%（0.25 W）→ +{lead4:.1f}%（4 W）；最优 p_c 由 0.990–0.995 升至 0.999"
    )
    title = "V2X highway-LOS · 最大发射功率 Pmax 扫描（K=8，v=50 km/h，B=10 MHz，p0=0.005 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="最大发射功率 Pmax（W，对数刻度；1 W = 30 dBm）", base=2,
        xticks=[0.25, 0.5, 1.0, 2.0, 4.0],
        xticklabels=["0.25", "0.5", "1", "2", "4"],
        xlim=(0.224, 4.60), ylim=(0.0, 7.65), ystep=1.0,
        annotation=annotation, note_xy=(0.025, 0.974), note_ha="left", note_va="top",
        note_fontsize=7.05,
    )
    save(fig, "fig_pmax")
    return {
        "figure": "fig_pmax", "caption": "图 5-2", "source": "zhao_los2_A/sweep_pmax_summary.csv",
        "x": xs, "unit_x": "W (0.25, 0.5, 1, 2, 4 W = 24, 27, 30, 33, 36 dBm)",
        "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"], "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {
            "RSMA+_gain_0.25_to_4W_pct": float(gain_rp),
            "NOMA_gain_0.25_to_4W_pct": float(gain_nm),
            "RSMA+_lead_over_NOMA_at_0.25W_pct": float(lead025),
            "RSMA+_lead_over_NOMA_at_4W_pct": float(lead4),
            "pc_choice_per_point": {str(x): {str(k): v for k, v in ctx["pcA"][("pmax", x)].items()}
                                    for x in xs},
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
    for pol in POLS:
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] > vals[i] for i in range(len(vals) - 1)), (pol, vals)
    for x in xs:
        for pol in POLS[1:]:
            assert d[x]["PSCom-RSMA+"]["mean"] > d[x][pol]["mean"] + 1e5, (x, pol)
    ratios = []
    for i in range(len(xs) - 1):
        for pol in POLS:
            ratios.append(d[xs[i + 1]][pol]["mean"] / d[xs[i]][pol]["mean"])
    rmin, rmax = min(ratios), max(ratios)
    assert 1.80 < rmin < 1.85 and 1.99 < rmax < 2.005, (rmin, rmax)
    rr_rp = d[40.0]["PSCom-RSMA+"]["mean"] / d[5.0]["PSCom-RSMA+"]["mean"]
    rr_noma = d[40.0]["PSCom-NOMA"]["mean"] / d[5.0]["PSCom-NOMA"]["mean"]
    rr_lin = [d[40.0][p]["mean"] / d[5.0][p]["mean"]
              for p in ("PSCom-RSMA(0.2)", "PSCom-SDMA", "Non-semantic-RSMA")]
    assert all(7.95 < v < 8.02 for v in rr_lin), rr_lin
    lead5 = (d[5.0]["PSCom-RSMA+"]["mean"] / d[5.0]["PSCom-NOMA"]["mean"] - 1.0) * 100.0
    lead40 = (d[40.0]["PSCom-RSMA+"]["mean"] / d[40.0]["PSCom-NOMA"]["mean"] - 1.0) * 100.0
    # p_c：5 MHz 全 0.999；40 MHz 转到 0.990–0.998
    assert ctx["pcB"][("bandwidth", 5.0)].get(0.999, 0) == 480
    assert set(ctx["pcB"][("bandwidth", 40.0)]) == {0.99, 0.995, 0.998}
    assert ctx["pcB"][("bandwidth", 40.0)].get(1.0, 0) == 0

    annotation = (
        f"Σc 随 B 增长：RSMA+ ×{rr_rp:.2f}（亚线性），NOMA ×{rr_noma:.2f}；其余三线 ≈×7.99\n"
        f"RSMA+ 全程最高：领先 NOMA +{lead5:.1f}%（5 MHz）→ +{lead40:.1f}%（40 MHz）；p_c 由 0.999 移至 0.990–0.998"
    )
    title = "V2X highway-LOS · 带宽 B 扫描（K=8，v=50 km/h，Pmax=1 W，p0=0.005 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="带宽 B（MHz，对数刻度）", base=2,
        xticks=[5.0, 10.0, 20.0, 40.0], xticklabels=["5", "10", "20", "40"],
        xlim=(4.35, 46.5), ylim=(0.0, 24.0), ystep=4.0,
        annotation=annotation, note_xy=(0.025, 0.972), note_ha="left", note_va="top",
        note_fontsize=7.05,
    )
    save(fig, "fig_bandwidth")
    return {
        "figure": "fig_bandwidth", "caption": "图 5-3",
        "source": "zhao_los2_B/sweep_bandwidth_summary.csv",
        "x": xs, "unit_x": "MHz", "unit_y": "×10⁸ bps", "n_seeds": sw["n_seeds"],
        "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {"doubling_ratio_min": float(rmin), "doubling_ratio_max": float(rmax),
                    "RSMA+_ratio_5_to_40": float(rr_rp), "NOMA_ratio_5_to_40": float(rr_noma),
                    "RSMA+_lead_over_NOMA_at_5MHz_pct": float(lead5),
                    "RSMA+_lead_over_NOMA_at_40MHz_pct": float(lead40),
                    "pc_choice_per_point": {str(x): {str(k): v for k, v in ctx["pcB"][("bandwidth", x)].items()}
                                            for x in xs}},
    }


# ---------------------------------------------------------------------------
# 图 5-4：噪声倍数扫描（0.5/1/2/4；对数 x；修复后单调下降）
# ---------------------------------------------------------------------------
def fig_noise(ctx):
    sw = ctx["noise"]
    d = sw["data"]
    xs = sw["xs"]
    assert np.allclose(xs, [0.5, 1.0, 2.0, 4.0])
    for pol in POLS:
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)), (pol, vals)
    for x in xs:
        for pol in POLS[1:]:
            assert d[x]["PSCom-RSMA+"]["mean"] > d[x][pol]["mean"] + 1e5, (x, pol)
    # p_c 随噪声平滑下移：0.999 → 0.998/0.999 → 0.995/0.998/0.999 → 0.990/0.995/0.998
    pc_sets = [set(ctx["pcB"][("noise", x)]) for x in xs]
    assert pc_sets == [{0.999}, {0.998, 0.999}, {0.995, 0.998, 0.999}, {0.99, 0.995, 0.998}], pc_sets
    pc_wmean = [sum(k * v for k, v in ctx["pcB"][("noise", x)].items()) / sw["n_steps"] for x in xs]
    assert all(pc_wmean[i + 1] < pc_wmean[i] for i in range(len(pc_wmean) - 1)), pc_wmean

    rp = [d[x]["PSCom-RSMA+"]["mean"] for x in xs]
    noma = [d[x]["PSCom-NOMA"]["mean"] for x in xs]
    drop_rp = pct_val(rp[0], rp[-1])
    drop_noma = pct_val(noma[0], noma[-1])
    lead05 = (rp[0] / noma[0] - 1.0) * 100.0
    lead4 = (rp[-1] / noma[-1] - 1.0) * 100.0
    flat = {p: pct_val(d[xs[0]][p]["mean"], d[xs[-1]][p]["mean"])
            for p in ("PSCom-RSMA(0.2)", "PSCom-SDMA", "Non-semantic-RSMA")}
    assert all(abs(v) < 0.5 for v in flat.values()), flat

    annotation = (
        f"噪声 ↑：RSMA+ {fmt_pct(drop_rp)}、NOMA {fmt_pct(drop_noma)}（均单调下降）；其余三线几乎不变\n"
        f"RSMA+ 全程最高（领先 NOMA +{lead05:.1f}%→+{lead4:.1f}%）；p_c 由 0.999 平滑下移至 0.990–0.998"
    )
    title = "V2X highway-LOS · 噪声功率倍数扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw),
        xlabel="噪声功率倍数（× 标称值，对数刻度）", base=2,
        xticks=[0.5, 1.0, 2.0, 4.0], xticklabels=["0.5", "1", "2", "4"],
        xlim=(0.43, 4.66), ylim=(0.0, 7.0), ystep=1.0,
        annotation=annotation, note_xy=(0.025, 0.555), note_ha="left", note_va="top",
        note_fontsize=7.05,
    )
    save(fig, "fig_noise")
    return {
        "figure": "fig_noise", "caption": "图 5-4", "source": "zhao_los2_B/sweep_noise_summary.csv",
        "x": xs, "unit_x": "× nominal noise power", "unit_y": "×10⁸ bps",
        "n_seeds": sw["n_seeds"], "n_steps": sw["n_steps"],
        "series": {p: {"mean": [d[x][p]["mean"] / 1e8 for x in xs],
                       "seed_std": [d[x][p]["std"] / 1e8 for x in xs]} for p in POLS},
        "derived": {
            "RSMA+_drop_0.5_to_4x_pct": float(drop_rp),
            "NOMA_drop_0.5_to_4x_pct": float(drop_noma),
            "RSMA+_monotonic_decrease": True,
            "NOMA_monotonic_decrease": True,
            "RSMA+_lead_over_NOMA_0.5x_pct": float(lead05),
            "RSMA+_lead_over_NOMA_4x_pct": float(lead4),
            "flat_lines_change_pct": {p: float(v) for p, v in flat.items()},
            "pc_choice_per_point": {str(x): {str(k): v for k, v in ctx["pcB"][("noise", x)].items()}
                                    for x in xs},
            "RSMA+_pc_weighted_mean_per_point": [float(v) for v in pc_wmean],
        },
    }


# ---------------------------------------------------------------------------
# 图 5-5：DDPG-24k（os5）学习曲线（单面板 Σc；c_min_ok 全程 1.000，不另画平线）
# ---------------------------------------------------------------------------
def fig_learning(ctx):
    ev = ctx["ddpg"]
    ev2 = ctx["ddpg2"]
    main = ctx["main"]
    rsma = main["PSCom-RSMA+"]["mean"]
    noma = main["PSCom-NOMA"]["mean"]
    win = 25
    steps = ctx["learn_steps"]
    mean = ctx["learn_mean"]
    std = ctx["learn_std"]
    mean2 = ctx["learn2_mean"]
    x = steps / 1000.0
    x2 = ctx["learn_steps"] / 1000.0
    share = ev["mean"] / rsma * 100.0
    share_n = ev["mean"] / noma * 100.0
    assert abs(share - 68.7) < 0.2, share
    assert abs(share_n - 86.0) < 0.2, share_n
    assert np.allclose(ctx["learn_ok"], 1.0)
    assert np.allclose(ctx["learn2_ok"], 1.0)
    assert abs(ev["mean"] / 1e8 - 4.16796) < 0.01
    assert abs(ev["std"] / 1e8 - 0.42954) < 0.005   # ckpt std
    assert abs(ev["seed_std"] / 1e8 - 0.14821) < 0.005
    assert abs(ev2["mean"] / 1e8 - 2.50980) < 0.01
    assert abs(ev2["std"] / 1e8 - 0.09964) < 0.005
    assert abs(rsma / 1e8 - 6.06979) < 0.01 and abs(noma / 1e8 - 4.84770) < 0.01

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
    # NOMA 标签放右侧：左侧 1.5–3.5k 处 os5 曲线会越过 4.85 基线，避免压字
    ax.text(15.0, noma / 1e8 + 0.065, f"PSCom-NOMA  {noma / 1e8:.3f}×10⁸",
            ha="left", va="bottom", fontsize=7.25, color=C_NOMA, fontweight="bold", zorder=10)

    # 旧 os2 对照：仅画 4 seed 均值（灰色虚线，无阴影带）
    ax.plot(x2, mean2, color=C_DDPG_OLD, lw=1.15, ls=(0, (3.4, 2.1)), zorder=2.4,
            label="DDPG(os2) 旧训练均值（对照）")
    # os5 4 seed 均值 ± std 阴影带
    ax.fill_between(x, mean - std, mean + std, color=C_DDPG, alpha=0.19, lw=0, zorder=2)
    ax.plot(x, mean, color=C_DDPG, lw=1.85, zorder=4, solid_capstyle="round")
    # 24k 评估星号（4 ckpt × 4 eval seed × 4 episode）
    ax.errorbar([24.0], [ev["mean"] / 1e8], yerr=[ev["std"] / 1e8], fmt="*", ms=11.5,
                mfc=C_DDPG, mec="white", mew=0.8, ecolor=C_DDPG, elinewidth=1.0,
                capsize=2.6, capthick=1.0, zorder=8)
    # 右上空白区（NOMA 基线以上、RSMA+ 基线以下）放评估摘要，避开 os5 阴影带
    ax.text(24.88, 5.12,
            f"★ DDPG-24k（os5）评估  {ev['mean'] / 1e8:.3f} ± {ev['std'] / 1e8:.3f}×10⁸（±1 ckpt std）\n"
            f"（PSCom-RSMA+ 的 {share:.1f}%；NOMA 的 {share_n:.1f}%）\n"
            f"旧 os2 评估 {ev2['mean'] / 1e8:.3f}×10⁸（+{pct_val(ev2['mean'], ev['mean']):.0f}%）",
            ha="right", va="bottom", fontsize=7.35, color=C_DDPG, fontweight="bold",
            linespacing=1.45, zorder=10)
    ax.set_xlim(0.0, 25.2)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0.95, 6.55)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlabel("训练步数（×10³ 步）")
    ax.set_ylabel("语义速率和 Σc（×10⁸ bps）")
    tidy(ax)
    handles = [
        Line2D([], [], color=C_DDPG, lw=1.85, label="DDPG-24k（os5）训练均值"),
        Patch(facecolor=C_DDPG, alpha=0.20, label="±1 std（4 seed）"),
        Line2D([], [], ls="none", marker="*", ms=10.5, mfc=C_DDPG, mec="white", mew=0.7,
               label="DDPG-24k（os5）评估 24k"),
        Line2D([], [], color=C_DDPG_OLD, lw=1.15, ls=(0, (3.4, 2.1)),
               label="DDPG(os2) 旧均值（对照）"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.3, handlelength=2.0, columnspacing=1.15)
    fig.suptitle(
        "DDPG-24k（os5）学习曲线（V2X highway-LOS；K=8，v=50 km/h，B=10 MHz，p0=0.005 W，Pmax=1 W）\n"
        f"os5 = out_scale=5 重训；4 seed 均值 ±1 std（逐 seed 尾部 {win} ep 滑动平均）；★ = 24k 评估；c_min_ok 全程 1.000",
        fontsize=9.2, fontweight="bold", x=0.5, linespacing=1.38,
    )
    save(fig, "fig_learning")
    return {
        "figure": "fig_learning", "caption": "图 5-5",
        "source": "zhao_ddpg_los_os5_s{0..3}/train_curve.csv（800 episode/seed）；"
                  "基线 = zhao_los2_A/sweep_p0_summary.csv 默认点；★ = eval_quick.csv 4 ckpt；"
                  "旧 os2 对照 = zhao_ddpg_los_s{0..3}/train_curve.csv",
        "x": [float(v) for v in steps], "unit_x": "steps", "unit_y": "×10⁸ bps",
        "smoothing": f"per-seed trailing {win}-episode rolling mean, then mean/std(ddof=1) across 4 seeds",
        "train_roll_mean_x1e8": [float(v) for v in mean],
        "train_roll_std_x1e8": [float(v) for v in std],
        "train_roll_tail": {"mean_x1e8": float(mean[-1]), "std_x1e8": float(std[-1])},
        "eval_star": {"step": 24000, "mean_x1e8": ev["mean"] / 1e8,
                      "std_x1e8": ev["std"] / 1e8, "std_kind": "ckpt_std",
                      "seed_std_x1e8": ev["seed_std"] / 1e8,
                      "share_of_RSMA+_pct": float(share),
                      "share_of_NOMA_pct": float(share_n),
                      "per_ckpt_mean_x1e8": [v / 1e8 for v in ev["values"]]},
        "baselines_x1e8": {"PSCom-RSMA+": rsma / 1e8, "PSCom-NOMA": noma / 1e8},
        "c_min_ok": {"train_all": 1.0, "eval_mean": ev["cmin"], "eval_std": 0.0},
        "old_os2": {"train_roll_tail_mean_x1e8": float(mean2[-1]),
                    "eval_mean_x1e8": ev2["mean"] / 1e8,
                    "eval_seed_std_x1e8": ev2["seed_std"] / 1e8,
                    "eval_ckpt_std_x1e8": ev2["ckpt_std"] / 1e8,
                    "gain_os5_vs_os2_pct": float(pct_val(ev2["mean"], ev["mean"]))},
    }


# ---------------------------------------------------------------------------
# 备用：主结果横向条形（10 条线，按 Σc 降序；Zhao-Ref 仅参照线）
# ---------------------------------------------------------------------------
def fig_main_bar(ctx):
    rows = ctx["main_rows"]  # 已按 Σc 降序
    zhao_ref = ctx["zhao_ref"]
    assert len(rows) == 10
    assert [r["name"] for r in rows] == MAIN_ORDER
    assert all(rows[i]["mean"] >= rows[i + 1]["mean"] for i in range(len(rows) - 1))
    n = len(rows)
    y = np.arange(n, dtype=float)
    v = np.array([r["mean"] for r in rows]) / 1e8
    e = np.array([(r["std"] if r["std"] is not None else 0.0) for r in rows]) / 1e8
    cols = [BAR_COLORS[r["name"]] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 5.05), layout="constrained")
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
    # Zhao-Ref 参照线（未入 10 条线；值来自 zhao_bench_los2_repair/bench.csv）
    ax.axvline(zhao_ref / 1e8, color=C_REF, lw=0.85, ls=(0, (2.6, 2.0)), zorder=4, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r["ddp"]:
            tick.set_fontweight("bold")
            tick.set_color(BAR_COLORS[r["name"]])
    ax.invert_yaxis()
    ax.set_ylim(n - 0.38, -0.72)
    ax.set_xlim(0.0, 7.25)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_xlabel("语义速率和 Σc（×10⁸ bps）")
    tidy(ax, "x")

    by_name = {r["name"]: r for r in rows}
    rsma = by_name["PSCom-RSMA+"]["mean"]
    noma = by_name["PSCom-NOMA"]["mean"]
    ddpg = by_name["DDPG(os5)"]["mean"]
    ddpg_a = by_name["DDPG-A(os5)"]["mean"]
    ax.text(7.16, 7.92, f"DDPG-A(os5) = RSMA+ 的 {ddpg_a / rsma * 100:.1f}%，NOMA 的 {ddpg_a / noma * 100:.1f}%",
            ha="right", va="center", fontsize=7.3, color=C_DDPGA, fontweight="bold", zorder=10)
    ax.text(7.16, 8.42, f"DDPG(os5) = RSMA+ 的 {ddpg / rsma * 100:.1f}%，NOMA 的 {ddpg / noma * 100:.1f}%",
            ha="right", va="center", fontsize=7.3, color=C_DDPG, fontweight="bold", zorder=10)
    ax.text(7.16, 9.03, "全部 10 条策略 c_min_ok = 1.000\n（约束全程满足）",
            ha="right", va="center", fontsize=7.05, color=C_MUTED, linespacing=1.45, zorder=10)
    fig.suptitle(
        "V2X highway-LOS 主结果：10 条策略的语义速率和 Σc（K=8，v=50 km/h，B=10 MHz）\n"
        f"横条 = 均值；误差棒：解析线 seed std，DDPG/混合 ckpt std；Random/Even 不绘；竖虚线 = Zhao-Ref（Alg.1）{zhao_ref / 1e7:.3f}×10⁷",
        fontsize=9.05, fontweight="bold", x=0.5, linespacing=1.38,
    )
    save(fig, "fig_main_bar")
    return {
        "figure": "fig_main_bar", "caption": "备用主结果图（正文不编号；表 5-1 附近）",
        "source": "zhao_los2_A/sweep_p0_summary.csv（解析 5 线默认点）；"
                  "zhao_hybrid_ddpg_los_os5/bench.csv（DDPG / 混合 3 线）；"
                  "zhao_bench_los2_repair/bench.csv（Random / Even / Zhao-Ref）",
        "unit_y": "×10⁸ bps", "unit_x": "×10⁸ bps",
        "rows": [{"name": r["name"], "mean_x1e8": r["mean"] / 1e8,
                  "std_x1e8": None if r["std"] is None else r["std"] / 1e8,
                  "std_kind": (None if r["std"] is None else
                               ("seed_std" if r["group"] == "analytic" else "ckpt_std")),
                  "has_err": r["std"] is not None, "group": r["group"]} for r in rows],
        "zhao_ref_x1e8": zhao_ref / 1e8,
        "zhao_ref_x1e7": zhao_ref / 1e7,
    }


# ---------------------------------------------------------------------------
# 数据装载 + 主流程
# ---------------------------------------------------------------------------
def build_context():
    pcA = load_pc("zhao_los2_A")
    pcB = load_pc("zhao_los2_B")
    p0 = load_sweep("p0", "zhao_los2_A")
    pmax = load_sweep("pmax", "zhao_los2_A")
    bw = load_sweep("bandwidth", "zhao_los2_B")
    noise = load_sweep("noise", "zhao_los2_B")

    # 默认点 = p0=0.005 / Pmax=1 / B=10 / noise=1 四处应逐位相同
    for pol in POLS:
        vals = [sw["data"][x][pol]["mean"] for sw, x in
                [(p0, 0.005), (pmax, 1.0), (bw, 10.0), (noise, 1.0)]]
        assert max(vals) - min(vals) < 1e-6, (pol, vals)

    main = {pol: {"mean": p0["data"][0.005][pol]["mean"],
                  "std": p0["data"][0.005][pol]["std"]} for pol in POLS}

    bench = {r["policy"]: r for r in read_csv(os.path.join(RES, "zhao_bench_los2_repair", "bench.csv"))}
    for pol in ("Random", "Even", "Zhao-Ref"):
        assert pol in bench
    zhao_ref = float(bench["Zhao-Ref"]["sum_c_mean"])
    random_mean = float(bench["Random"]["sum_c_mean"])
    even_mean = float(bench["Even"]["sum_c_mean"])
    assert abs(zhao_ref - 6.2155290818e7) < 1e3
    assert abs(random_mean - 1.3675939637e8) < 1e3
    assert abs(even_mean - 7.4413332041e7) < 1e3
    for pol in ("Random", "Even", "Zhao-Ref"):
        assert abs(float(bench[pol]["c_min_ok_rate"]) - 1.0) < 1e-12

    # 混合策略（os5 主 + os2 旧对照）
    hy5 = load_hybrid("zhao_hybrid_ddpg_los_os5")
    hy2 = load_hybrid("zhao_hybrid_ddpg_los2")
    ddpg = load_ddpg_eval(hy5, "zhao_ddpg_los_os5")
    ddpg2 = load_ddpg_eval(hy2, "zhao_ddpg_los")

    # 关键锚点：与第十三批总表一致（防止误读旧 tag）
    anchors = {
        "PSCom-RSMA+": 6.0697939949e8, "PSCom-NOMA": 4.8477028076e8,
        "PSCom-RSMA(0.2)": 2.4829869331e8, "PSCom-SDMA": 2.0838993102e8,
        "Non-semantic-RSMA": 7.0872314241e7,
    }
    for k, a in anchors.items():
        assert abs(main[k]["mean"] - a) < 1e4, k
    hy_anchors = {
        "DDPG": 4.1679585680e8, "DDPG+闭式a": 4.7494123756e8,
        "DDPG+解析rho,a": 5.4948245967e8,
    }
    for k, a in hy_anchors.items():
        assert abs(hy5[k]["mean"] - a) < 1e4, k
    assert abs(ddpg["mean"] - hy_anchors["DDPG"]) < 1e4
    assert abs(hy5["DDPG+解析rho,a"]["mean"] - 5.4948245967e8) < 1e4
    assert abs(hy5["DDPG"]["seed_std"] - 1.4821252244e7) < 1e3
    assert abs(hy5["DDPG+闭式a"]["seed_std"] - 9.3604398088e6) < 1e3
    assert abs(hy5["DDPG+解析rho,a"]["seed_std"] - 1.7012626458e6) < 1e3
    # 误差棒统一为 4 ckpt 的 std（各 ckpt 480 步 eval 均值，ddof=1）
    assert abs(hy5["DDPG"]["ckpt_std"] - 4.2954007760e7) < 1e3
    assert abs(hy5["DDPG+闭式a"]["ckpt_std"] - 3.0368743898e7) < 1e3
    assert abs(hy5["DDPG+解析rho,a"]["ckpt_std"] - 1.9163851106e7) < 1e3
    assert abs(hy2["DDPG"]["ckpt_std"] - 9.9642193742e6) < 1e3
    assert abs(hy2["DDPG+解析rho,a"]["ckpt_std"] - 7.1456914133e6) < 1e3
    assert abs(hy2["DDPG"]["mean"] - 2.5098041361e8) < 1e4
    assert abs(hy2["DDPG+闭式a"]["mean"] - 2.6812225321e8) < 1e4
    assert abs(hy2["DDPG+解析rho,a"]["mean"] - 3.9898264740e8) < 1e4

    # 10 条主结果线（按 Σc 严格降序）
    spec = {
        "PSCom-RSMA+": (main["PSCom-RSMA+"]["mean"], main["PSCom-RSMA+"]["std"], "analytic"),
        "DDPG-A(os5)": (hy5["DDPG+解析rho,a"]["mean"], hy5["DDPG+解析rho,a"]["ckpt_std"], "hybrid"),
        "PSCom-NOMA": (main["PSCom-NOMA"]["mean"], main["PSCom-NOMA"]["std"], "analytic"),
        "DDPG+闭式a(os5)": (hy5["DDPG+闭式a"]["mean"], hy5["DDPG+闭式a"]["ckpt_std"], "hybrid"),
        "DDPG(os5)": (hy5["DDPG"]["mean"], hy5["DDPG"]["ckpt_std"], "ddp"),
        "PSCom-RSMA(0.2)": (main["PSCom-RSMA(0.2)"]["mean"], main["PSCom-RSMA(0.2)"]["std"], "analytic"),
        "PSCom-SDMA": (main["PSCom-SDMA"]["mean"], main["PSCom-SDMA"]["std"], "analytic"),
        "Random": (random_mean, None, "baseline"),
        "Even": (even_mean, None, "baseline"),
        "Non-semantic-RSMA": (main["Non-semantic-RSMA"]["mean"], main["Non-semantic-RSMA"]["std"], "analytic"),
    }
    assert list(spec) == MAIN_ORDER
    main_rows = [{"name": nm, "mean": m, "std": s, "ddp": grp in ("ddp", "hybrid"), "group": grp}
                 for nm, (m, s, grp) in spec.items()]
    assert all(main_rows[i]["mean"] > main_rows[i + 1]["mean"] for i in range(9))

    # 学习曲线：os5 主（4 seed × 800 episode） + os2 对照
    steps, S5, OK5 = load_train("zhao_ddpg_los_os5")
    steps2, S2, OK2 = load_train("zhao_ddpg_los")
    assert np.array_equal(steps, steps2)
    win = 25
    roll5 = np.vstack([rolling_mean(row, win) for row in S5])
    roll2 = np.vstack([rolling_mean(row, win) for row in S2])
    assert abs(float(roll5.mean(axis=0)[-1]) - 4.162) < 0.01
    assert abs(float(roll2.mean(axis=0)[-1]) - 2.427) < 0.01

    return {
        "pcA": pcA, "pcB": pcB, "p0": p0, "pmax": pmax, "bandwidth": bw, "noise": noise,
        "main": main, "main_rows": main_rows, "zhao_ref": zhao_ref,
        "ddpg": ddpg, "ddpg2": ddpg2, "hybrid5": hy5, "hybrid2": hy2,
        "learn_steps": steps, "learn_mean": roll5.mean(axis=0),
        "learn_std": roll5.std(axis=0, ddof=1), "learn_ok": OK5.ravel(),
        "learn2_mean": roll2.mean(axis=0), "learn2_std": roll2.std(axis=0, ddof=1),
        "learn2_ok": OK2.ravel(),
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
          f"DDPG os5 4 seeds; main 10 rows", flush=True)
    todo = [k.strip() for k in args.only.split(",")] if args.only else list(ALL)
    stats = {}
    for k in todo:
        if k not in ALL:
            raise SystemExit(f"unknown figure: {k}")
        print(f"[run] {k}", flush=True)
        stats[k] = ALL[k](ctx)
    if args.only is None:
        h5, h2 = ctx["hybrid5"], ctx["hybrid2"]
        checks = {
            "summary_vs_per_seed": {name: ctx[name]["verify"] for name in ("p0", "pmax", "bandwidth", "noise")},
            "default_point_consistency": "p0=0.005 / Pmax=1 / B=10 / noise=1 解析 5 线逐位一致（最大差 <1e-6 bps）",
            "all_c_min_ok": 1.0,
            "main_rows_10_sorted": [{"name": r["name"], "mean": r["mean"],
                                     "std": r["std"],
                                     "std_kind": (None if r["std"] is None else
                                                  ("seed_std" if r["group"] == "analytic" else "ckpt_std"))}
                                    for r in ctx["main_rows"]],
            "zhao_ref": ctx["zhao_ref"],
            "hybrid_os5": h5,
            "hybrid_os2": h2,
            "ddpg_os5_eval": ctx["ddpg"],
            "ddpg_os2_eval": ctx["ddpg2"],
            "learn_n": {"seeds": 4, "episodes_per_seed": 800, "step_first": 30.0, "step_last": 24000.0,
                        "c_min_ok_all": 1.0},
            "learn_os5_rolling_tail": {"mean": float(ctx["learn_mean"][-1]),
                                       "std": float(ctx["learn_std"][-1])},
            "learn_os2_rolling_tail": {"mean": float(ctx["learn2_mean"][-1]),
                                       "std": float(ctx["learn2_std"][-1])},
            "pc_grid": {"n_points": len(PC_GRID), "values": list(PC_GRID),
                        "selected_min": 0.99, "selected_max": 0.999, "pc_1.00_steps_total": 0},
        }
        payload = {
            "script": "scripts/zhao_plot_los.py",
            "data_tags": ["zhao_los2_A", "zhao_los2_B", "zhao_ddpg_los_os5_s0..3",
                          "zhao_hybrid_ddpg_los_os5", "zhao_hybrid_ddpg_los2",
                          "zhao_bench_los2_repair", "zhao_ddpg_los_s0..3 (old comparison)"],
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
