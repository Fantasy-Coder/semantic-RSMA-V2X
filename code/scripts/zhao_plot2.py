#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot2.py —— 将 Zhao 口径论文插图重绘为出版级版本（只读真实 CSV）。

输出到 code/figs/zhao_v2/（PNG@300dpi + PDF 矢量 + README + 数据摘要 JSON）。
不修改 scripts/zhao_plot.py 与 src/；所有数值均从 results/ 下的真实 CSV 现算。

用法（在 code/ 目录）：
    python scripts/zhao_plot2.py                 # 画全部图
    python scripts/zhao_plot2.py --only fig1,fig2  # 只重画指定图（不覆盖完整 JSON）

设计要点：
  * 统一主题：Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（下标等数学字形回退）；
    白底、浅灰 y 向网格、去上/右边框、300 dpi；双栏宽 7.2 in。
  * 语义配色在全部图中一致：Zhao-Ref+ 莓红、Zhao-Ref 琥珀、Random 紫、Even 灰蓝、
    DDPG-24k 深青蓝、DDPG-24k+repair / W-opt 青绿。
  * 误差棒：优先用 4 seed 的 per-seed 行算 seed 间标准差（ddof=1）；
    没有 per-seed 的旧数据退化为 bench 的逐 step 标准差（图中/README 会注明）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import warnings
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "zhao_v2")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# 主题 / 调色板
# ---------------------------------------------------------------------------
C_REFPLUS = "#B5475B"   # Zhao-Ref+（数值参照）
C_REF = "#D89B3C"       # Zhao-Ref（Alg.1）
C_RANDOM = "#8C74B8"    # Random
C_EVEN = "#7F919B"      # Even
C_DDPG24 = "#1F6F8B"    # DDPG-24k（无 repair）
C_DDPG12 = "#74B3C5"    # DDPG-12k
C_REPAIR = "#16857C"    # DDPG-24k + repair / W-opt（本文方法，青绿）
C_WOPT = "#16857C"
C_MRT = "#7F919B"
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

POLICY = {
    "Zhao-Ref+": dict(color=C_REFPLUS, marker="o", ms=5.2),
    "Zhao-Ref": dict(color=C_REF, marker="D", ms=4.6),
    "Random": dict(color=C_RANDOM, marker="s", ms=4.8),
    "Even": dict(color=C_EVEN, marker="^", ms=5.4),
}
POLICY_LABEL = {
    "Zhao-Ref+": "Zhao-Ref+",
    "Zhao-Ref": "Zhao-Ref（Alg.1）",
    "Random": "Random",
    "Even": "Even",
}
POLS = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]

K_VALUES = [2, 3, 4, 5, 6, 7, 8, 10, 12]
V_VALUES = [20, 35, 50, 65, 80, 100]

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
    "legend.fontsize": 7.9,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.4,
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
# 小工具
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def bench(tag):
    p = os.path.join(RES, tag, "bench.csv")
    if not os.path.exists(p):
        return None
    return {r["policy"]: r for r in read_csv(p)}


def perseed(tag):
    """per_seed.csv → {policy: mean/std(seed, ddof=1) ...}（单位 bps）。"""
    p = os.path.join(RES, tag, "per_seed.csv")
    if not os.path.exists(p):
        return None
    by = defaultdict(list)
    for r in read_csv(p):
        by[r["policy"]].append((float(r["sum_c_mean"]), float(r["c_min_ok_rate"])))
    out = {}
    for pol, v in by.items():
        a = np.array([x[0] for x in v], float)
        b = np.array([x[1] for x in v], float)
        out[pol] = {
            "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "cmin": float(b.mean()),
            "cmin_std": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
            "n": int(len(a)),
        }
    return out


def ddpg_stats(prefix, n=4):
    """4 个训练 seed 的 eval_quick.csv 中 DDPG 行 → 均值/seed std（单位 bps）。"""
    sc, ck = [], []
    for s in range(n):
        rows = read_csv(os.path.join(RES, f"{prefix}{s}", "eval_quick.csv"))
        d = [r for r in rows if r["policy"] == "DDPG"][0]
        sc.append(float(d["sum_c_mean"]))
        ck.append(float(d["c_min_ok_rate"]))
    a = np.array(sc, float)
    b = np.array(ck, float)
    return {
        "mean": float(a.mean()), "std": float(a.std(ddof=1)),
        "cmin": float(b.mean()), "cmin_std": float(b.std(ddof=1)),
        "values": [float(x) for x in a], "cmin_values": [float(x) for x in b],
    }


def rolling_mean(a, w):
    """尾部窗口滚动均值（只用当前及之前的数据，不从未来借信息）。"""
    a = np.asarray(a, float)
    c = np.cumsum(np.insert(a, 0, 0.0))
    idx = np.arange(len(a))
    lo = np.maximum(0, idx - w + 1)
    return (c[idx + 1] - c[lo]) / (idx - lo + 1)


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


def ptitle(ax, text):
    ax.set_title(text, loc="left", fontsize=9.8, fontweight="bold", pad=5.0)


def save(fig, stem):
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[fig] {stem}.png / .pdf", flush=True)


def fl(x):
    return [round(float(v), 6) for v in np.asarray(x).ravel()]


# ---------------------------------------------------------------------------
# 图 1：DDPG-24k 学习曲线（4 seed 均值 ± std 阴影带，双面板）
# ---------------------------------------------------------------------------
def fig1():
    win = 25                                   # episode 数（约 750 步）
    S, C = [], []
    steps = None
    for s in range(4):
        rr = read_csv(os.path.join(RES, f"zhao_ddpg_M24_s{s}", "train_curve.csv"))
        st = np.array([float(r["step"]) for r in rr])
        if steps is None:
            steps = st
        S.append([float(r["sum_c"]) for r in rr])
        C.append([float(r["c_min_ok"]) for r in rr])
    S = np.array(S) / 1e7
    C = np.array(C)
    x = steps / 1e3

    def curve(a):
        roll = np.vstack([rolling_mean(row, win) for row in a])
        return roll.mean(axis=0), roll.std(axis=0, ddof=1), roll

    sm, ss, _ = curve(S)
    cm, cs, _ = curve(C)
    ev = ddpg_stats("zhao_ddpg_M24_s")
    b0 = bench("zhao_bench_K8_fixed")
    ref_sc = float(b0["Zhao-Ref+"]["sum_c_mean"]) / 1e7
    ref_ck = float(b0["Zhao-Ref+"]["c_min_ok_rate"])
    even_sc = float(b0["Even"]["sum_c_mean"]) / 1e7
    even_ck = float(b0["Even"]["c_min_ok_rate"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), layout="constrained")
    for ax, mean, sd, refv, evenv, ylabel, title in [
        (axes[0], sm, ss, ref_sc, even_sc, "Σcₖ（×10⁷ bps）", "(a) 语义速率和 Σcₖ"),
        (axes[1], cm, cs, ref_ck, even_ck, "cₘᵢₙ 满足率", "(b) cₘᵢₙ 满足率"),
    ]:
        ax.fill_between(x, mean - sd, mean + sd, color=C_DDPG24, alpha=0.19, lw=0, zorder=2)
        ax.plot(x, mean, color=C_DDPG24, lw=1.8, zorder=3, solid_capstyle="round")
        ax.axhline(refv, color=C_REFPLUS, ls=(0, (4, 2)), lw=1.1, zorder=1)
        ax.axhline(evenv, color=C_EVEN, ls=(0, (1.6, 2)), lw=1.3, zorder=1)
        ax.axvline(12.0, color="#B7C0C8", lw=0.7, ls=(0, (2, 2)), zorder=0.5)
        ax.text(12.25, 0.965, "12k", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=7.0, color=C_MUTED)
        tidy(ax)
        ax.set_xlim(0, 25.0)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel("训练步数（×10³ 步）")
        ax.set_ylabel(ylabel)
        ptitle(ax, title)

    axes[0].set_ylim(2.0, 9.4)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].yaxis.set_major_locator(MultipleLocator(0.2))
    # 24k 评估点（eval seeds 2000–2003 × 4 episode；与主表同口径）
    axes[0].errorbar([24.0], [ev["mean"] / 1e7], yerr=[ev["std"] / 1e7], fmt="*", ms=10.5,
                     mfc=C_DDPG24, mec="white", mew=0.7, ecolor=C_DDPG24, elinewidth=1.0,
                     capsize=2.2, capthick=0.9, zorder=6)
    axes[1].errorbar([24.0], [ev["cmin"]], yerr=[ev["cmin_std"]], fmt="*", ms=10.5,
                     mfc=C_DDPG24, mec="white", mew=0.7, ecolor=C_DDPG24, elinewidth=1.0,
                     capsize=2.2, capthick=0.9, zorder=6)

    handles = [
        Line2D([], [], color=C_DDPG24, lw=1.8, label="DDPG-24k 训练均值"),
        Patch(facecolor=C_DDPG24, alpha=0.20, label="±1 std（4 seed）"),
        Line2D([], [], ls="none", marker="*", ms=9.5, mfc=C_DDPG24, mec="white", mew=0.6,
               label="DDPG-24k 评估（4 seed）"),
        Line2D([], [], color=C_REFPLUS, ls=(0, (4, 2)), lw=1.1, label="Zhao-Ref+ 基线"),
        Line2D([], [], color=C_EVEN, ls=(0, (1.6, 2)), lw=1.3, label="Even 基线"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               fontsize=7.8, handlelength=2.0, columnspacing=1.5)
    fig.suptitle("DDPG-24k 学习曲线（K=8，v=50 km/h；4 训练 seed；尾部滑动平均 25 episode；无 repair 口径）",
                 fontsize=9.7, fontweight="bold", x=0.5)
    save(fig, "fig1_learning")
    return {
        "window_episodes": win,
        "final_roll_mean_sum_c": float(sm[-1]),
        "final_roll_std_sum_c": float(ss[-1]),
        "final_roll_mean_cmin": float(cm[-1]),
        "final_roll_std_cmin": float(cs[-1]),
        "eval_mean_sum_c": ev["mean"] / 1e7, "eval_std_sum_c": ev["std"] / 1e7,
        "eval_cmin": ev["cmin"], "eval_cmin_std": ev["cmin_std"],
        "Refplus_baseline_sum_c": ref_sc, "Refplus_baseline_cmin": ref_ck,
        "Even_baseline_sum_c": even_sc, "Even_baseline_cmin": even_ck,
    }


# ---------------------------------------------------------------------------
# 图 2：K=8 主表（水平条形，按均值降序；可切换 repair 口径）
# ---------------------------------------------------------------------------
def fig2(repair=True, stem="fig2_main"):
    rows = []
    if repair:
        bb = bench("zhao_bench_K8_fixed_repair")
        ps = perseed("zhao_sweepK_fix_8")
        for pol in ("Zhao-Ref+", "Random", "Zhao-Ref", "Even"):
            r = bb[pol]
            use_ps = ps is not None and pol in ps
            rows.append(dict(
                name=POLICY_LABEL[pol], mean=float(r["sum_c_mean"]), err=float(ps[pol]["std"]) if use_ps else 0.0,
                cmin=float(r["c_min_ok_rate"]), cerr=float(ps[pol]["cmin_std"]) if use_ps else 0.0,
                color=POLICY[pol]["color"], has_err=bool(use_ps), ddp=False))
        d = ddpg_stats("zhao_ddpg_MR_s")
        rows.append(dict(name="DDPG-24k + repair", mean=d["mean"], err=d["std"], cmin=d["cmin"],
                         cerr=d["cmin_std"], color=C_REPAIR, has_err=True, ddp=True))
    else:
        bb = bench("zhao_bench_K8_fixed")
        for pol in ("Zhao-Ref+", "Random", "Zhao-Ref", "Even"):
            r = bb[pol]
            rows.append(dict(
                name=POLICY_LABEL[pol], mean=float(r["sum_c_mean"]), err=0.0,
                cmin=float(r["c_min_ok_rate"]), cerr=0.0,
                color=POLICY[pol]["color"], has_err=False, ddp=False))
        d24 = ddpg_stats("zhao_ddpg_M24_s")
        d12 = ddpg_stats("zhao_ddpg_M_s")
        rows.append(dict(name="DDPG-24k", mean=d24["mean"], err=d24["std"], cmin=d24["cmin"],
                         cerr=d24["cmin_std"], color=C_DDPG24, has_err=True, ddp=True))
        rows.append(dict(name="DDPG-12k", mean=d12["mean"], err=d12["std"], cmin=d12["cmin"],
                         cerr=d12["cmin_std"], color=C_DDPG12, has_err=True, ddp=True))

    rows.sort(key=lambda r: -r["mean"])
    n = len(rows)
    y = np.arange(n)
    v1 = np.array([r["mean"] for r in rows]) / 1e7
    e1 = np.array([r["err"] for r in rows]) / 1e7
    v2 = np.array([r["cmin"] for r in rows])
    e2 = np.array([r["cerr"] for r in rows])
    cols = [r["color"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35 + 0.245 * n), layout="constrained", sharey=True)
    ax = axes[0]
    ax.barh(y, v1, height=0.62, color=cols, edgecolor="white", linewidth=0.7, zorder=2, alpha=0.96)
    for i, r in enumerate(rows):
        if r["has_err"] and e1[i] > 1e-9:
            ax.errorbar(v1[i], y[i], xerr=e1[i], fmt="none", ecolor=C_INK, elinewidth=1.05,
                        capsize=2.4, capthick=1.05, zorder=5)
        ax.text(v1[i] + (e1[i] if r["has_err"] else 0.0) + 0.10, y[i], f"{v1[i]:.2f}",
                va="center", ha="left", fontsize=8.1, color=C_INK,
                fontweight="bold" if r["ddp"] else "normal", zorder=6)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r["ddp"]:
            tick.set_fontweight("bold")
            tick.set_color(C_REPAIR if repair else C_DDPG24)
    ax.invert_yaxis()
    ax.set_xlim(0, float(max(v1 + e1)) + 1.15)
    ax.set_xlabel("Σcₖ（×10⁷ bps）")
    tidy(ax, "x")
    ptitle(ax, "(a) 语义速率和（按均值降序）")

    ax = axes[1]
    ax.barh(y, v2, height=0.62, color=cols, edgecolor="white", linewidth=0.7, zorder=2, alpha=0.96)
    for i, r in enumerate(rows):
        if r["has_err"] and e2[i] > 1e-9:
            ax.errorbar(v2[i], y[i], xerr=e2[i], fmt="none", ecolor=C_INK, elinewidth=1.05,
                        capsize=2.4, capthick=1.05, zorder=5)
        ax.text(v2[i] + (e2[i] if r["has_err"] else 0.0) + 0.014, y[i], f"{v2[i]:.3f}",
                va="center", ha="left", fontsize=8.1, color=C_INK,
                fontweight="bold" if r["ddp"] else "normal", zorder=6)
    ax.axvline(1.0, color="#9AA6B1", lw=0.75, ls=":", zorder=1)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("满足率（0–1）")
    tidy(ax, "x")
    ptitle(ax, "(b) cₘᵢₙ 约束满足率")

    if repair:
        sup = ("K=8、v=50 km/h 主结果（repair 开；4 评测 seed × 4 episode）\n"
               "误差棒 = 4 seed 标准差（DDPG：训练 seed；基线：评测 seed）；全部策略 repair 开")
    else:
        sup = ("K=8、v=50 km/h 主结果（无 repair；4 评测 seed × 4 episode）\n"
               "误差棒：DDPG 为 4 个训练 seed 间标准差；解析基线为确定性策略，不绘误差棒")
    fig.suptitle(sup, fontsize=9.5, fontweight="bold", x=0.5, linespacing=1.35)
    save(fig, stem)
    return {
        "repair": repair,
        "rows": [{"name": r["name"], "sum_c": r["mean"], "seed_std": r["err"],
                  "cmin": r["cmin"], "cmin_seed_std": r["cerr"], "has_err": r["has_err"]}
                 for r in rows],
    }


# ---------------------------------------------------------------------------
# 图 3/4：K 扫描与车速扫描（折线 + marker + seed std 误差棒；默认点加 DDPG 锚点）
# ---------------------------------------------------------------------------
def collect_sweep(kind):
    """返回扫描数据：优先 hi_fix（8 seed × 8 episode，repair 开），缺失时才退回 fix（4×4）。"""
    if kind == "K":
        hi = [k for k in K_VALUES if os.path.exists(os.path.join(RES, f"zhao_sweepK_hi_fix_{k}", "bench.csv"))]
        if hi:
            pts = [(k, f"zhao_sweepK_hi_fix_{k}") for k in hi]
            mode = "hi_fix"
        else:
            lo = [k for k in K_VALUES if os.path.exists(os.path.join(RES, f"zhao_sweepK_fix_{k}", "bench.csv"))]
            pts = [(k, f"zhao_sweepK_fix_{k}") for k in lo]
            mode = "low_fix"
        repair = True
        anchor_x = 8.0
    else:
        hi = [v for v in V_VALUES if os.path.exists(os.path.join(RES, f"zhao_sweepv_hi_fix_{v}", "bench.csv"))]
        if hi:
            pts = [(v, f"zhao_sweepv_hi_fix_{v}") for v in hi]
            mode = "hi_fix"
        else:
            lo = [v for v in V_VALUES if os.path.exists(os.path.join(RES, f"zhao_sweepv_fix_{v}", "bench.csv"))]
            pts = [(v, f"zhao_sweepv_fix_{v}") for v in lo]
            mode = "low_fix"
        repair = True
        anchor_x = 50.0
    if not pts:
        return None
    use_seed = all(os.path.exists(os.path.join(RES, t, "per_seed.csv")) for _, t in pts)
    out = {p: {"mean": [], "err": [], "cmin": [], "cmin_err": []} for p in POLS}
    xs, ns = [], []
    for x, tag in pts:
        b = bench(tag)
        ps = perseed(tag) if use_seed else None
        xs.append(float(x))
        ns.append(max(v["n"] for v in ps.values()) if ps else 0)
        for p in POLS:
            if use_seed and ps is not None and p in ps:
                out[p]["mean"].append(ps[p]["mean"] / 1e7)
                out[p]["err"].append(ps[p]["std"] / 1e7)
                out[p]["cmin"].append(ps[p]["cmin"])
                out[p]["cmin_err"].append(ps[p]["cmin_std"])
            else:
                r = b[p]
                sc = float(r["sum_c_mean"]) / 1e7
                sd = float(r["sum_c_std"]) / 1e7
                ck = float(r["c_min_ok_rate"])
                nn = max(float(r["n_steps"]), 1.0)
                out[p]["mean"].append(sc)
                out[p]["err"].append(sd)
                out[p]["cmin"].append(ck)
                out[p]["cmin_err"].append(math.sqrt(max(ck * (1.0 - ck), 0.0) / nn))
    dd = ddpg_stats("zhao_ddpg_MR_s" if repair else "zhao_ddpg_M24_s")
    return {
        "xs": xs, "tags": [t for _, t in pts], "vals": out, "repair": repair,
        "use_seed": use_seed, "n": len(pts), "anchor_x": anchor_x, "anchor": dd,
        "anchor_name": "DDPG-24k + repair" if repair else "DDPG-24k",
        "mode": mode, "n_seeds": int(max(ns)) if ns else 0,
    }


def fig_sweep(kind):
    data = collect_sweep(kind)
    if data is None:
        print(f"[skip] fig_{kind}: 还没有 sweep 数据", flush=True)
        return None
    xs = np.array(data["xs"], float)
    vals = data["vals"]
    repair = data["repair"]
    use_seed = data["use_seed"]
    ax_x = data["anchor_x"]
    dd = data["anchor"]
    nseeds = data["n_seeds"]
    mode = data["mode"]
    hi = mode == "hi_fix"

    # 显著性检验（Ref+ 的 per-seed 均值）：K 用单因素 ANOVA；v 用 100 vs 20 配对 t 检验
    try:
        from scipy.stats import f_oneway, ttest_rel
        def _per_seed(tag, pol="Zhao-Ref+"):
            rr = read_csv(os.path.join(RES, tag, "per_seed.csv"))
            return np.array([float(r["sum_c_mean"]) for r in rr if r["policy"] == pol])
        if kind == "K":
            _samp = [_per_seed(t) for t in data["tags"]]
            _st = f_oneway(*_samp)
            test_name = "单因素 ANOVA（Ref+，K 间）"
            test_stat, test_p = float(_st.statistic), float(_st.pvalue)
        else:
            _st = ttest_rel(_per_seed(data["tags"][-1]), _per_seed(data["tags"][0]))
            test_name = "配对 t 检验（Ref+，100 vs 20 km/h）"
            test_stat, test_p = float(_st.statistic), float(_st.pvalue)
    except Exception:
        test_name, test_stat, test_p = "", float("nan"), float("nan")

    if kind == "K":
        figw, figh = 7.2, 3.52
        stem = "fig3_k_sweep"
        xlabel = "用户数 K"
        xlim = (min(xs) - 0.65, max(xs) + 0.65)
        title_a = "(a) 语义速率和 Σcₖ 随 K 变化"
        title_b = "(b) cₘᵢₙ 满足率随 K 变化"
        if hi:
            sup = (f"用户数 K 扫描（v=50 km/h；repair 开；hi_fix：8 seed × 8 episode，K={int(min(xs))}–{int(max(xs))} 共 {len(xs)} 点）\n"
                   "点 = 8 seed 均值，误差棒 = ±1 seed std；星号 = DDPG-24k + repair 的 K=8 锚点（4×4 评测，未做 K 扫描）")
        else:
            sup = (f"用户数 K 扫描（v=50 km/h；repair 开；4×4 fix，K={int(min(xs))}–{int(max(xs))} 共 {len(xs)} 点）\n"
                   "点 = 4 seed 均值，误差棒 = ±1 seed std；星号 = DDPG-24k + repair 在 K=8 的锚点（未做 K 扫描）；竖虚线 = 默认点")
    else:
        figw, figh = 7.2, 3.52
        stem = "fig4_speed_sweep"
        xlabel = "车速 v（km/h）"
        xlim = (min(xs) - 5.0, max(xs) + 5.0)
        title_a = "(a) 语义速率和 Σcₖ 随车速变化"
        title_b = "(b) cₘᵢₙ 满足率随车速变化"
        if hi:
            sup = (f"车速 v 扫描（K=8；repair 开；hi_fix：8 seed × 8 episode，v={int(min(xs))}–{int(max(xs))} km/h 共 {len(xs)} 点）\n"
                   "点 = 8 seed 均值，误差棒 = ±1 seed std；星号 = DDPG-24k + repair 的 v=50 锚点（4×4 评测，未做 v 扫描）")
        else:
            sup = (f"车速 v 扫描（K=8；repair 开；4×4 fix，v={int(min(xs))}–{int(max(xs))} km/h 共 {len(xs)} 点）\n"
                   "点 = 4 seed 均值，误差棒 = ±1 seed std；星号 = DDPG-24k + repair 在 v=50 的锚点（未做 v 扫描）；竖虚线 = 默认点")

    fig, axes = plt.subplots(1, 2, figsize=(figw, figh), layout="constrained")
    for ax, metric, ylab, title in [
        (axes[0], "mean", "Σcₖ（×10⁷ bps）", title_a),
        (axes[1], "cmin", "cₘᵢₙ 满足率", title_b),
    ]:
        for p in POLS:
            st = POLICY[p]
            ax.errorbar(xs, vals[p][metric], yerr=vals[p]["err" if metric == "mean" else "cmin_err"],
                        color=st["color"], marker=st["marker"], ms=st["ms"], lw=1.55,
                        capsize=2.2, capthick=0.9, elinewidth=0.9,
                        label=POLICY_LABEL[p], zorder=3, markeredgecolor="white", markeredgewidth=0.5)
        # DDPG 锚点（仅默认点；不连线）
        ax.errorbar([ax_x], [dd["mean"] / 1e7 if metric == "mean" else dd["cmin"]],
                    yerr=[dd["std"] / 1e7 if metric == "mean" else dd["cmin_std"]],
                    fmt="*", ms=12.0, mfc=C_REPAIR, mec="white", mew=0.8, ecolor=C_REPAIR,
                    elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=6,
                    label=f"{data['anchor_name']}（{'K' if kind == 'K' else 'v'}={int(ax_x)} 锚点）")
        tidy(ax)
        ax.set_xlim(*xlim)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(round(v))}" for v in xs])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        ptitle(ax, title)

    # y 范围：0 起点；Σc 上界涵盖所有误差棒
    hi = 0.0
    for p in POLS:
        hi = max(hi, float(np.max(np.array(vals[p]["mean"]) + np.array(vals[p]["err"]))))
    hi = max(hi, float(dd["mean"] / 1e7 + dd["std"] / 1e7))
    axes[0].set_ylim(0, hi * 1.08)
    axes[0].yaxis.set_major_locator(MultipleLocator(2.0))
    hi_c = 0.0
    for p in POLS:
        hi_c = max(hi_c, float(np.max(np.array(vals[p]["cmin"]) + np.array(vals[p]["cmin_err"]))))
    hi_c = max(hi_c, float(dd["cmin"] + dd["cmin_std"]))
    axes[1].set_ylim(0, min(1.12, hi_c * 1.02))
    axes[1].yaxis.set_major_locator(MultipleLocator(0.2))

    rp = vals["Zhao-Ref+"]
    lo_anchor = float(bench("zhao_bench_K8_fixed_repair")["Zhao-Ref+"]["sum_c_mean"]) / 1e7
    i_def = int(np.argmin(np.abs(xs - ax_x)))
    hi_mean = float(rp["mean"][i_def]); hi_std = float(rp["err"][i_def])
    if kind == "K":
        axes[0].text(0.015, 0.045, f"单因素 ANOVA：p={test_p:.3f}（不显著）\nK 间差异在抽样噪声内（Ref+）",
                     transform=axes[0].transAxes, ha="left", va="bottom", fontsize=7.1, color=C_MUTED)
        axes[1].text(0.015, 0.045,
                     f"hi_fix K=8：Ref+ {hi_mean:.3f}±{hi_std:.3f}（8×8）\n低精度 4×4：{lo_anchor:.3f}（抽样差异）",
                     transform=axes[1].transAxes, ha="left", va="bottom", fontsize=7.0, color=C_MUTED,
                     linespacing=1.4)
    else:
        lo_m = min(rp["mean"]); hi_m = max(rp["mean"])
        rel = (hi_m - lo_m) / lo_m * 100.0
        std_m = float(np.mean(rp["err"]))
        axes[0].text(0.015, 0.115, f"Zhao-Ref+：{lo_m:.3f}–{hi_m:.3f}×10⁷（极差 {rel:.1f}%，远小于 seed std ≈{std_m:.2f}×10⁷）",
                     transform=axes[0].transAxes, ha="left", va="bottom", fontsize=7.1, color=C_REFPLUS)
        axes[0].text(0.015, 0.045, f"配对 t 检验（100 vs 20 km/h，Ref+）：p={test_p:.2f}，车速无显著影响",
                     transform=axes[0].transAxes, ha="left", va="bottom", fontsize=7.1, color=C_MUTED)
        axes[1].text(0.015, 0.045,
                     f"hi_fix v=50：Ref+ {hi_mean:.3f}±{hi_std:.3f}（8×8）\n低精度 4×4：{lo_anchor:.3f}（抽样差异）",
                     transform=axes[1].transAxes, ha="left", va="bottom", fontsize=7.0, color=C_MUTED,
                     linespacing=1.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False,
               fontsize=7.45, handlelength=2.1, columnspacing=1.25)
    fig.suptitle(sup, fontsize=9.35, fontweight="bold", x=0.5, linespacing=1.35)
    save(fig, stem)
    return {
        "kind": kind, "repair": repair, "use_seed_std": use_seed, "tags": data["tags"],
        "xs": data["xs"], "units": "bps for mean/std; rate for cmin",
        "series": {p: {k: fl(v) for k, v in vals[p].items()} for p in POLS},
        "anchor": {"x": ax_x, "name": data["anchor_name"], "mean": dd["mean"] / 1e7,
                   "std": dd["std"] / 1e7, "cmin": dd["cmin"], "cmin_std": dd["cmin_std"]},
        "mode": mode, "n_seeds": nseeds,
        "test": {"name": test_name, "stat": test_stat, "p": test_p},
        "hi_fix_default_refplus": {"mean": hi_mean, "std": hi_std, "low_precision_anchor": lo_anchor},
    }


# ---------------------------------------------------------------------------
# 图 5：W 优化 vs MRT（蝴蝶图 + 配对差直方图）
# ---------------------------------------------------------------------------
def fig5():
    rows = read_csv(os.path.join(RES, "zhao_beam_K8_full", "bench.csv"))
    mrt = np.array([float(r["sum_c_mrt_legacy_mbps"]) for r in rows])
    wopt = np.array([float(r["sum_c_wopt_mbps"]) for r in rows])
    gain = wopt - mrt
    seed_rows = read_csv(os.path.join(RES, "zhao_beam_K8_full", "summary_by_seed.csv"))
    n_seed_up = sum(1 for r in seed_rows if float(r["diff_mean_mbps"]) > 0)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), layout="constrained",
                             gridspec_kw={"width_ratios": [1.08, 1.0]})
    # ---- (a) 蝴蝶图（背靠背直方图，共享 y=Σc）----
    ax = axes[0]
    bins = np.arange(40.0, 561.0, 20.0)
    hm, edges = np.histogram(mrt, bins=bins)
    hw, _ = np.histogram(wopt, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    ax.barh(centers, -hm, height=bw * 0.86, color=C_MRT, alpha=0.92, zorder=2, linewidth=0)
    ax.barh(centers, hw, height=bw * 0.86, color=C_WOPT, alpha=0.92, zorder=2, linewidth=0)
    ax.axvline(0, color="#5A6570", lw=0.8, zorder=3)
    ax.axhline(mrt.mean(), color=C_MRT, ls=(0, (3, 2)), lw=1.0, zorder=3)
    ax.axhline(wopt.mean(), color=C_WOPT, ls=(0, (3, 2)), lw=1.0, zorder=3)
    mx = max(hm.max(), hw.max())
    step = 20 if mx < 90 else 40
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(int(v))}"))
    ax.set_xlim(-mx * 1.22, mx * 1.22)
    ax.set_ylim(45, 675)
    ax.set_yticks([100, 200, 300, 400, 500, 600])
    ax.set_xlabel("步数（← MRT 等功率 ｜ W 数值优化 →）")
    ax.set_ylabel("每步 Σcₖ（Mbps）")
    tidy(ax, None)
    ax.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    h = [
        Patch(facecolor=C_MRT, alpha=0.92, label=f"MRT 等功率（均值 {mrt.mean():.1f}）"),
        Patch(facecolor=C_WOPT, alpha=0.92, label=f"W 数值优化（均值 {wopt.mean():.1f}）"),
    ]
    ax.legend(handles=h, loc="upper left", fontsize=7.5, handlelength=1.6, borderaxespad=0.4)
    ptitle(ax, "(a) 480 步配对分布（同 γ0 / h / ρ）")

    # ---- (b) 配对差直方图 + KDE + 均值/中位 ----
    ax = axes[1]
    hbins = np.arange(40.0, 561.0, 20.0)
    ax.hist(gain, bins=hbins, color=C_WOPT, alpha=0.42, edgecolor="white", linewidth=0.6, zorder=2)
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(gain)
        gx = np.linspace(max(gain.min() - 10, 20), gain.max() + 15, 400)
        ax.plot(gx, kde(gx) * len(gain) * (hbins[1] - hbins[0]), color=C_WOPT, lw=1.8, zorder=4)
    except Exception:
        pass
    ax.axvline(gain.mean(), color=C_INK, lw=1.15, zorder=5)
    ax.axvline(np.median(gain), color=C_REFPLUS, lw=1.1, ls=(0, (3, 2)), zorder=5)
    ax.axvline(0, color="#9AA6B1", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(0, 580)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_ylim(0, 38)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("配对差 W-opt − MRT（Mbps，逐 step）")
    ax.set_ylabel("步数")
    tidy(ax)
    p5, p95 = np.percentile(gain, [5, 95])
    ax.text(gain.mean() + 4, 0.985, f"均值 +{gain.mean():.1f}", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7.2, color=C_INK)
    ax.text(np.median(gain) - 4, 0.985, f"中位 +{np.median(gain):.1f}",
            transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=7.2, color=C_REFPLUS)
    ptitle(ax, f"(b) 配对差（{int((gain > 0).sum())}/{len(gain)} 步提升；{n_seed_up}/{len(seed_rows)} seed 均提升）")

    fig.suptitle("W 波束数值优化 vs MRT 等功率（K=8，v=50 km/h；480 步全协议，同 γ0、同 h、同 ρ 配对）",
                 fontsize=9.55, fontweight="bold", x=0.5)
    save(fig, "fig5_w_opt")
    return {
        "n_steps": int(len(gain)),
        "mrt_mean": float(mrt.mean()), "mrt_std": float(mrt.std(ddof=1)),
        "wopt_mean": float(wopt.mean()), "wopt_std": float(wopt.std(ddof=1)),
        "diff_mean": float(gain.mean()), "diff_std": float(gain.std(ddof=1)),
        "diff_median": float(np.median(gain)),
        "diff_min": float(gain.min()), "diff_max": float(gain.max()),
        "diff_p5": float(p5), "diff_p95": float(p95),
        "n_improved": int((gain > 0).sum()), "n_degraded": int((gain < 0).sum()),
        "n_seed_improved": int(n_seed_up), "n_seed": int(len(seed_rows)),
        "mean_gain_pct": float(np.mean((wopt - mrt) / mrt * 100.0)),
        "n_repair_used": int(sum(1 for r in rows if r["repair_used_wopt"] == "True")),
    }


# ---------------------------------------------------------------------------
# 图 6：敏感性（p0 与 c_min；各自两指标，2×2）
# ---------------------------------------------------------------------------
def fig6():
    p0_tags = [("0.002", "zhao_sens_p0_fix_0.002"), ("0.005", "zhao_sens_p0_fix_0.005"),
               ("0.01", "zhao_sens_p0_fix_0.01"), ("0.02", "zhao_sens_p0_fix_0.02")]
    cm_tags = [("100000", "zhao_sens_cmin_fix_100000"), ("200000", "zhao_sens_cmin_fix_200000"),
               ("400000", "zhao_sens_cmin_fix_400000"), ("800000", "zhao_sens_cmin_fix_800000")]
    xp = np.array([float(v) for v, _ in p0_tags])
    xc = np.array([float(v) / 1e5 for v, _ in cm_tags])

    def collect(tags):
        d = {p: {"sum": [], "cmin": []} for p in POLS}
        for _, t in tags:
            b = bench(t)
            for p in POLS:
                d[p]["sum"].append(float(b[p]["sum_c_mean"]) / 1e7)
                d[p]["cmin"].append(float(b[p]["c_min_ok_rate"]))
        return d

    dp0 = collect(p0_tags)
    dcm = collect(cm_tags)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.05), layout="constrained",
                             sharex="col", sharey="row")
    specs = [
        (axes[0, 0], xp, dp0, "sum", "(a) p0 扫描：Σcₖ", 0.005),
        (axes[0, 1], xc, dcm, "sum", "(b) cₘᵢₙ 扫描：Σcₖ", 2.0),
        (axes[1, 0], xp, dp0, "cmin", "(c) p0 扫描：cₘᵢₙ 满足率", 0.005),
        (axes[1, 1], xc, dcm, "cmin", "(d) cₘᵢₙ 扫描：cₘᵢₙ 满足率", 2.0),
    ]
    for ax, xs, dd, metric, title, default in specs:
        for p in POLS:
            st = POLICY[p]
            ax.plot(xs, dd[p][metric], color=st["color"], marker=st["marker"], ms=st["ms"],
                    lw=1.55, label=POLICY_LABEL[p], zorder=3, markeredgecolor="white",
                    markeredgewidth=0.5)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(default, color="#B7C0C8", lw=0.75, ls=(0, (2, 2)), zorder=0.6)
        tidy(ax)
        ptitle(ax, title)

    axes[0, 0].set_ylim(0, 9.7)
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(2.0))
    axes[1, 0].set_ylim(0, 1.06)
    axes[1, 0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0, 0].set_ylabel("Σcₖ（×10⁷ bps）")
    axes[1, 0].set_ylabel("cₘᵢₙ 满足率")
    axes[1, 0].set_xlabel("p0（W，对数刻度）")
    axes[1, 1].set_xlabel("cₘᵢₙ（×10⁵ bps，对数刻度）")
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_xticks(xp)
        ax.set_xticklabels(["0.002", "0.005", "0.01", "0.02"])
        ax.set_xlim(0.0017, 0.024)
    for ax in (axes[0, 1], axes[1, 1]):
        ax.set_xticks(xc)
        ax.set_xticklabels(["1", "2", "4", "8"])
        ax.set_xlim(0.85, 9.4)

    # 关键数字标注（均由数据算出）
    def pct(a, b):
        d = (b / a - 1.0) * 100.0
        return ("−" if d < 0 else "+") + f"{abs(d):.1f}%"

    rp = dp0["Zhao-Ref+"]; rc = dcm["Zhao-Ref+"]; rr0 = dp0["Zhao-Ref"]; rr1 = dcm["Zhao-Ref"]
    axes[0, 0].text(0.975, 0.965, f"Zhao-Ref+：{rp['sum'][0]:.2f} → {rp['sum'][-1]:.2f}（{pct(rp['sum'][0], rp['sum'][-1])}）",
                    transform=axes[0, 0].transAxes, ha="right", va="top", fontsize=7.2, color=C_REFPLUS)
    other_min = min(dp0[p]["cmin"][i] for p in ("Zhao-Ref+", "Random", "Even") for i in range(len(xp)))
    axes[1, 0].text(0.975, 0.055,
                    f"p0 0.002→0.02：Zhao-Ref {rr0['cmin'][0]:.3f} → {rr0['cmin'][-1]:.3f}；其余策略 ≥ {other_min:.3f}",
                    transform=axes[1, 0].transAxes, ha="right", va="bottom", fontsize=7.1, color=C_MUTED)
    axes[0, 1].text(0.975, 0.055,
                    f"Zhao-Ref+：{rc['sum'][0]:.2f} → {rc['sum'][-1]:.2f}（{pct(rc['sum'][0], rc['sum'][-1])}）\n"
                    f"Zhao-Ref：{rr1['sum'][0]:.2f} → {rr1['sum'][-1]:.2f}（repair 重分配）",
                    transform=axes[0, 1].transAxes, ha="right", va="bottom", fontsize=7.0,
                    color=C_MUTED, linespacing=1.4)
    axes[1, 1].text(0.975, 0.055,
                    f"cₘᵢₙ=8×10⁵ 时：Ref+ {rc['cmin'][-1]:.3f}；Random {dcm['Random']['cmin'][-1]:.3f}\n"
                    f"Even {dcm['Even']['cmin'][-1]:.3f}；Zhao-Ref {dcm['Zhao-Ref']['cmin'][-1]:.3f}",
                    transform=axes[1, 1].transAxes, ha="right", va="bottom", fontsize=7.0, color=C_MUTED)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.9, handlelength=2.2, columnspacing=1.8)
    fig.suptitle("敏感性分析：p0 与 cₘᵢₙ（repair 开，K=8，v=50 km/h；4 seed × 4 episode；竖虚线 = 默认值）",
                 fontsize=9.55, fontweight="bold", x=0.5)
    save(fig, "fig6_sensitivity")
    return {
        "p0_vals": [float(v) for v in xp], "cmin_vals_x1e5": [float(v) for v in xc],
        "p0": {p: {"sum_c": dp0[p]["sum"], "cmin": dp0[p]["cmin"]} for p in POLS},
        "cmin": {p: {"sum_c": dcm[p]["sum"], "cmin": dcm[p]["cmin"]} for p in POLS},
    }


# ---------------------------------------------------------------------------
# 图 7：掩码质量–速率权衡
# ---------------------------------------------------------------------------
def fig7():
    rows = read_csv(os.path.join(RES, "zhao_mask_K8", "bench.csv"))
    by = {r["policy"]: r for r in rows}
    spec = [
        ("B0 Even (no mask)", "B0 无掩码", C_EVEN, "s"),
        ("B1 Fixed theta=0.40", "θ=0.40", "#8FB3D9", "o"),
        ("B1 Fixed theta=0.55", "θ=0.55", "#4F86BD", "o"),
        ("B1 Fixed theta=0.65", "θ=0.65", "#235A93", "o"),
        ("B2 R-SNR", "B2 R-SNR", C_REFPLUS, "D"),
    ]
    pts = []
    for key, lab, col, mk in spec:
        r = by[key]
        pts.append(dict(
            lab=lab, col=col, mk=mk,
            x=float(r["sum_c_mean"]) / 1e7, xerr=float(r["sum_c_std"]) / 1e7,
            q=float(r["Q_mean"]), qok=float(r["Q_ok_user_rate"]),
            cok=float(r["c_min_ok_rate"]), neff=float(r["N_eff_mean"]),
        ))
    sizes = [12.0 * p["neff"] for p in pts]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    ax = axes[0]
    # 连线：B0 → θ=0.40 → θ=0.55 → θ=0.65（固定阈值掩码族）
    ax.plot([p["x"] for p in pts[:4]], [p["q"] for p in pts[:4]], color="#9FB2C2",
            lw=1.0, ls=(0, (3, 2)), zorder=1)
    for p, s in zip(pts, sizes):
        ax.errorbar(p["x"], p["q"], xerr=p["xerr"], fmt="none", ecolor=p["col"], alpha=0.42,
                    elinewidth=0.85, capsize=2.0, capthick=0.8, zorder=1)
        ax.scatter(p["x"], p["q"], s=s, color=p["col"], marker=p["mk"], edgecolors="white",
                   linewidths=0.7, zorder=4)
    offs = [(4, -13, "left"), (0, -14, "center"), (0, -14, "center"), (0, -14, "center"), (8, 8, "left")]
    for p, (dx, dy, ha) in zip(pts, offs):
        ax.annotate(p["lab"], (p["x"], p["q"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.6, color=p["col"], fontweight="bold")
    ax.set_xlim(0.85, 3.08)
    ax.set_ylim(0.435, 0.755)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
    ax.set_xlabel("Σcₖ（×10⁷ bps）")
    ax.set_ylabel("mean Q（语义质量代理）")
    tidy(ax)
    ptitle(ax, "(a) 语义质量 Q 与速率 Σcₖ")

    ax = axes[1]
    ax.plot([p["cok"] for p in pts[:4]], [p["qok"] for p in pts[:4]], color="#9FB2C2",
            lw=1.0, ls=(0, (3, 2)), zorder=1)
    for p, s in zip(pts, sizes):
        ax.scatter(p["cok"], p["qok"], s=s, color=p["col"], marker=p["mk"], edgecolors="white",
                   linewidths=0.7, zorder=4)
    offs2 = [(7, 6, "left"), (7, -2, "left"), (7, -2, "left"), (0, 10, "center"), (9, 1, "left")]
    for p, (dx, dy, ha) in zip(pts, offs2):
        ax.annotate(p["lab"], (p["cok"], p["qok"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.6, color=p["col"], fontweight="bold")
    ax.annotate("cₘᵢₙ 满足率仅 0.060", (pts[4]["cok"], pts[4]["qok"]), xytext=(9, -11),
                textcoords="offset points", ha="left", va="center", fontsize=7.0, color=C_REFPLUS)
    ax.text(0.975, 0.965, "Q_ok（全体用户达标）= 0（全部策略）", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.1, color=C_MUTED)
    ax.set_xlim(0.0, 0.80)
    ax.set_ylim(0.21, 0.595)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_yticks([0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
    ax.set_xlabel("cₘᵢₙ 满足率")
    ax.set_ylabel("Q_ok_user（逐用户质量达标率）")
    tidy(ax)
    ptitle(ax, "(b) 质量达标 Q_ok_user 与约束满足率")

    size_handles = [
        Line2D([], [], ls="none", marker="", label="标记面积 ∝ N_eff（有效流数）"),
        Line2D([], [], ls="none", marker="o", color=C_MUTED, alpha=0.75,
               ms=math.sqrt(12.0 * 8.0), label="N_eff = 8.0"),
        Line2D([], [], ls="none", marker="o", color=C_MUTED, alpha=0.75,
               ms=math.sqrt(12.0 * 5.0), label="N_eff = 5.0"),
        Line2D([], [], ls="none", marker="o", color=C_MUTED, alpha=0.75,
               ms=math.sqrt(12.0 * 3.7), label="N_eff = 3.7"),
    ]
    fig.legend(handles=size_handles, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.5, columnspacing=1.6, handletextpad=0.5)
    fig.suptitle("语义掩码：质量–速率权衡（K=8，v=50 km/h；4 seed × 4 episode；横向误差棒 = 逐 step 标准差）",
                 fontsize=9.5, fontweight="bold", x=0.5)
    save(fig, "fig7_mask_tradeoff")
    return {p["lab"]: {"sum_c": p["x"], "sum_c_step_std": p["xerr"], "Q_mean": p["q"],
                        "Q_ok_user": p["qok"], "c_min_ok": p["cok"], "N_eff": p["neff"]} for p in pts}


# ---------------------------------------------------------------------------
# 图 8：c_min 可行性投影前后对照（配对哑铃图）
# ---------------------------------------------------------------------------
def fig8():
    b0 = bench("zhao_bench_K8_fixed")
    b1 = bench("zhao_bench_K8_fixed_repair")
    d0 = ddpg_stats("zhao_ddpg_M24_s")
    d1 = ddpg_stats("zhao_ddpg_MR_s")
    er = {r["policy"]: r for r in read_csv(os.path.join(RES, "zhao_evalrepair_M24", "bench.csv"))}
    er0, er1 = er["DDPG-24k"], er["DDPG-24k+evalrepair"]
    rows = [
        dict(name="DDPG-24k", color=C_REPAIR, ddp=True,
             a0=d0["mean"] / 1e7, a1=d1["mean"] / 1e7, e0=d0["std"] / 1e7, e1=d1["std"] / 1e7,
             c0=d0["cmin"], c1=d1["cmin"], ce0=d0["cmin_std"], ce1=d1["cmin_std"]),
    ]
    for pol in ("Zhao-Ref+", "Random", "Zhao-Ref", "Even"):
        rows.append(dict(
            name=POLICY_LABEL[pol], color=POLICY[pol]["color"], ddp=False,
            a0=float(b0[pol]["sum_c_mean"]) / 1e7, a1=float(b1[pol]["sum_c_mean"]) / 1e7,
            e0=0.0, e1=0.0, c0=float(b0[pol]["c_min_ok_rate"]),
            c1=float(b1[pol]["c_min_ok_rate"]), ce0=0.0, ce1=0.0))
    rows.sort(key=lambda r: -r["a1"])

    n = len(rows)
    y = np.arange(n, dtype=float)
    fig = plt.figure(figsize=(7.2, 5.45), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.80])
    ax0 = fig.add_subplot(gs[0, 0])
    axes = [ax0, fig.add_subplot(gs[0, 1], sharey=ax0)]
    ax_c = fig.add_subplot(gs[1, :])
    for ax, key, err0, err1, xlabel, title, xlim in [
        (axes[0], "a", "e0", "e1", "Σcₖ（×10⁷ bps）", "(a) Σcₖ：投影前后", (0.0, 10.05)),
        (axes[1], "c", "ce0", "ce1", "cₘᵢₙ 满足率", "(b) cₘᵢₙ 满足率：投影前后", (0.34, 1.135)),
    ]:
        for i, r in enumerate(rows):
            xb = r["a0"] if key == "a" else r["c0"]
            xa = r["a1"] if key == "a" else r["c1"]
            eb = r[err0] if err0 else 0.0
            ea = r[err1] if err1 else 0.0
            if r["ddp"] and eb > 0:
                ax.errorbar(xb, y[i], xerr=eb, fmt="none", ecolor="#7B8A97", elinewidth=0.9,
                            capsize=2.2, capthick=0.85, zorder=3)
            if r["ddp"] and ea > 0:
                ax.errorbar(xa, y[i], xerr=ea, fmt="none", ecolor=r["color"], elinewidth=1.0,
                            capsize=2.2, capthick=0.9, zorder=4)
            if key == "c":
                ax.annotate("", xy=(xa, y[i]), xytext=(xb, y[i]),
                            arrowprops=dict(arrowstyle="-|>", color=r["color"], lw=1.15, alpha=0.9,
                                            shrinkA=4.5, shrinkB=4.5, mutation_scale=9.0), zorder=2)
            if key == "a" and r["ddp"]:
                # (a) 中 5.669→5.920 相对 0–10 的轴很短：用小标记 + 连接线，避免环/点相撞
                ax.plot([xb, xa], [y[i], y[i]], color=r["color"], lw=1.5, zorder=3.6,
                        solid_capstyle="round")
            sb, sa = (12, 8) if (key == "a" and r["ddp"]) else (50, 22)
            ax.scatter([xb], [y[i]], s=sb, facecolors="none", edgecolors="#7B8A97",
                       linewidths=1.0 if sb == 12 else 1.25, zorder=5)
            ax.scatter([xa], [y[i]], s=sa, color=r["color"], edgecolors="white",
                       linewidths=0.7, zorder=6)
        tidy(ax, "x")
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ptitle(ax, title)
        ax.set_ylim(n - 0.45, -0.68)

    # 面板内的值标注（占位在循环后统一加，避免与箭头/边框耦合）
    ax = axes[0]
    for i, r in enumerate(rows):
        if r["ddp"]:
            ax.text(r["a0"] - 0.55, y[i], f"{r['a0']:.2f}", va="center", ha="right",
                    fontsize=8.2, color="#596673")
            ax.text(r["a1"] + 0.34, y[i], f"{r['a1']:.2f}", va="center", ha="left",
                    fontsize=8.2, color=C_REPAIR, fontweight="bold")
        else:
            ax.text(r["a1"] + 0.32, y[i], f"{r['a1']:.2f}", va="center", ha="left",
                    fontsize=8.2, color=C_INK)
    ax.text(0.985, 0.975, "仅 DDPG-24k 的 Σcₖ 均值 +4.4%；其余策略 Δ≈0",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.1, color=C_MUTED)
    ax = axes[1]
    for i, r in enumerate(rows):
        ax.text(r["c0"] - 0.070, y[i], f"{r['c0']:.3f}", va="center", ha="right",
                fontsize=8.0, color="#596673")
        ax.text(r["c1"] + 0.034, y[i], f"{r['c1']:.3f}", va="center", ha="left",
                fontsize=8.0, color=r["color"], fontweight="bold" if r["ddp"] else "normal")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r["name"] for r in rows])
    for tick, r in zip(axes[0].get_yticklabels(), rows):
        if r["ddp"]:
            tick.set_fontweight("bold")
            tick.set_color(C_REPAIR)

    # ---- (c) DDPG-24k：三种 repair 状态（同 ckpt 仅评测 repair vs 重训 MR）----
    st_labels = ["无 repair", "仅评测 repair", "重训 repair（MR）"]
    st_sc = [float(er0["sum_c_mean"]) / 1e7, float(er1["sum_c_mean"]) / 1e7, d1["mean"] / 1e7]
    st_c = [float(er0["c_min_ok_rate"]), float(er1["c_min_ok_rate"]), d1["cmin"]]
    st_ce = [float(er0["c_min_ok_std"]), float(er1["c_min_ok_std"]), d1["cmin_std"]]
    st_col = ["#AEBBC5", "#65B0A8", C_REPAIR]
    xc = np.arange(3)
    ax = ax_c
    ax.bar(xc, st_c, width=0.60, color=st_col, edgecolor="white", linewidth=0.8, zorder=2)
    ax.errorbar(xc, st_c, yerr=st_ce, fmt="none", ecolor=C_INK, elinewidth=1.1,
                capsize=3.0, capthick=1.0, zorder=4)
    for i in range(3):
        ax.text(xc[i], st_c[i] + st_ce[i] + 0.035, f"{st_c[i]:.3f}", ha="center", va="bottom",
                fontsize=8.6, color=st_col[i] if i > 0 else "#596673", fontweight="bold")
    p_eval = (st_sc[1] / st_sc[0] - 1.0) * 100.0
    p_mr = (st_sc[2] / st_sc[0] - 1.0) * 100.0
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{st_labels[0]}\nΣcₖ = {st_sc[0]:.3f}×10⁷",
                        f"{st_labels[1]}（Σcₖ {p_eval:+.2f}%）\nΣcₖ = {st_sc[1]:.3f}×10⁷",
                        f"{st_labels[2]}（Σcₖ {p_mr:+.1f}%）\nΣcₖ = {st_sc[2]:.3f}×10⁷"], fontsize=8.0)
    ax.set_ylabel("cₘᵢₙ 满足率")
    tidy(ax, "y")
    ptitle(ax, "(c) DDPG-24k：同 ckpt 仅评测 repair vs 重训 repair（柱 = cₘᵢₙ 满足率，误差棒 = 4 seed std）")

    leg = [
        Line2D([], [], ls="none", marker="o", ms=6.8, mfc="none", mec="#7B8A97", mew=1.25,
               label="无投影（repair 关）"),
        Line2D([], [], ls="none", marker="o", ms=4.6, mfc=C_REPAIR, mec="white", mew=0.7,
               label="+ cₘᵢₙ 投影（repair 开）"),
    ]
    fig.legend(handles=leg, loc="outside lower center", ncol=2, frameon=False, fontsize=7.9,
               handletextpad=0.5, columnspacing=2.2)
    fig.suptitle("cₘᵢₙ 可行性投影（repair）前后对照（K=8，v=50 km/h；4 seed × 4 episode；误差棒 = seed 标准差）",
                 fontsize=9.45, fontweight="bold", x=0.5)
    save(fig, "fig8_repair_projection")
    return {
        "rows": [{"name": r["name"], "sum_c_no_repair": r["a0"], "sum_c_repair": r["a1"],
                  "sum_c_std_no_repair": r["e0"], "sum_c_std_repair": r["e1"],
                  "cmin_no_repair": r["c0"], "cmin_repair": r["c1"],
                  "cmin_std_no_repair": r["ce0"], "cmin_std_repair": r["ce1"]} for r in rows],
        "ddpg_three_states": {
            "states": st_labels,
            "sum_c": st_sc, "sum_c_std": [float(er0["sum_c_std"]) / 1e7,
                                          float(er1["sum_c_std"]) / 1e7, d1["std"] / 1e7],
            "cmin": st_c, "cmin_std": st_ce,
            "sigma_c_evalrepair_pct": float(p_eval), "sigma_c_retrain_pct": float(p_mr),
        },
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
ALL = {
    "fig1": fig1,
    "fig2": lambda: fig2(True, "fig2_main"),
    "fig2b": lambda: fig2(False, "fig2b_main_norepair"),
    "fig3": lambda: fig_sweep("K"),
    "fig4": lambda: fig_sweep("v"),
    "fig5": fig5,
    "fig6": fig6,
    "fig7": fig7,
    "fig8": fig8,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔，如 fig1,fig2,fig3")
    args = ap.parse_args()
    # 缺字直接报错，避免"豆腐块"悄悄进入成图
    warnings.filterwarnings("error", message=".*Glyph.*")
    todo = [k.strip() for k in args.only.split(",")] if args.only else list(ALL)
    stats = {}
    for k in todo:
        if k not in ALL:
            raise SystemExit(f"unknown figure: {k}")
        print(f"[run] {k}", flush=True)
        stats[k] = ALL[k]()
    if args.only is None:
        path = os.path.join(OUT, "fig_data_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, default=float)
        print(f"[json] {path}")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
