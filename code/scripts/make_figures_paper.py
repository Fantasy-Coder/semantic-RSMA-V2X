# -*- coding: utf-8 -*-
"""
make_figures_paper.py —— 论文图集总生成器（v2 冻结数据 · 零硬编码 · 零捏造）。

设计原则（2026-12-21 最新审阅意见）：
  1. 每张图 = 一个独立 PNG、单面板；绝不把多个子图合并进同一文件。
  2. 两套图，目录隔离：
       paper/figures/main/          主图（给导师/论文正文）：复刻 Zhao 2025 MATLAB 风格
                                    （Times 系 8pt、#0072BD/#D95319/#EDB120/#7E2F8E、
                                      1.2pt 实线、6.4x2.05 in 宽扁画布、浅灰网格、
                                      无 CI 带、无阴影区、无空心点、无标注）；
                                    y 轴一律为绝对 Sum semantic rate（除两张 R/S 比值图外）；
                                    只画 24/24 全员可行且趋势平滑的窗口。
       paper/figures/exploratory/   探索性/全区间图：含 SDMA 可行性塌缩（空心 marker + n）、
                                    R/S 比值爆炸、100M 深层过载等完整而诚实的图景。
  3. 图上不画 95% CI 阴影带（Zhao 全文无 CI/误差棒/阴影）；CI 仅写入审计文件。
  4. 全部数值实时读自 raw JSON/CSV；每个画上图的点写入
     paper/figures/figure_data_audit.txt（图|曲线|x|n/N|mean|CI95|源）。

运行：
  cd E:\\Graduation_project\\mid-term-v2\\code
  ..\\envs\\rsma_sem\\python.exe scripts\\make_figures_paper.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))   # <repo>/code/scripts
CODE = os.path.dirname(HERE)                         # <repo>/code
V2 = os.path.dirname(CODE)                           # <repo>
FIG = os.path.join(V2, "paper", "figures")
MAIN = os.path.join(FIG, "main")
SUPP = os.path.join(FIG, "supplementary")
EXP = os.path.join(FIG, "exploratory")
for _d in (MAIN, SUPP, EXP):
    os.makedirs(_d, exist_ok=True)

sys.path.insert(0, HERE)
import zhao_style as zs          # noqa: E402  (must import before pyplot; sets Agg)
import matplotlib.pyplot as plt  # noqa: E402

KAPPA_SOURCES = [
    "code/results/exp_kappa_dense_24seed/summary.json",
    "code/results/exp_kappa_24seed_k025/summary.json",
    "code/results/exp_kappa_24seed/summary.json",
    "code/results/exp_kappa_fine_24seed/summary.json",
]
V1_ROWS_REL = "code/results/exp_phase_alg3_rho/rows.csv"
PMAX_REL = "code/results/exp_pmax_dense/summary.json"
KSWEEP_REL = "code/results/exp_k_sweep/summary.json"
KSWEEP_FINE_REL = "code/results/exp_k_sweep_fine_24seed/summary.json"
KSWEEP_K01_REL = "code/results/exp_k_sweep_kappa01_24seed/summary.json"

_AUDIT = []
_FAILED = []


# ============================================================ 基础工具
def load_json(rel):
    with open(os.path.join(V2, rel), encoding="utf-8") as f:
        return json.load(f)


def load_csv(rel):
    with open(os.path.join(V2, rel), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def val(x):
    """记录值 -> float；dict 取 value 键；None/缺失/损坏 -> nan。"""
    if x is None:
        return np.nan
    if isinstance(x, dict):
        x = x.get("value")
    if x is None:
        return np.nan
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def to_f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def stat_ci(vals):
    """(mean, lo, hi, n)：95% 置信区间（t 分布，scipy 缺席时写 nan）。"""
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    n = len(a)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = float(a.mean())
    if n < 2:
        return m, m, m, n
    try:
        from scipy.stats import t as _t
        tc = float(_t.ppf(0.975, n - 1))
        half = tc * float(a.std(ddof=1)) / float(np.sqrt(n))
    except Exception:
        half = np.nan
    return m, m - half, m + half, n


def _fmt(v):
    try:
        if v is None or not np.isfinite(v):
            return "nan"
        return "%.4f" % float(v)
    except Exception:
        return "nan"


def audit(fig, curve, x, n_ok, n_tot, m, lo, hi, src):
    _AUDIT.append("%s\t%s\tx=%s\tn=%d/%d\tmean=%s\tCI95=[%s,%s]\tsrc=%s"
                  % (fig, curve, x, n_ok, n_tot, _fmt(m), _fmt(lo), _fmt(hi), src))


def coarse_ticks(kaps):
    """κ 轴刻度取 0.1 整数倍（0.25 等加密点仍画，只是不做刻度标签）。"""
    return [k for k in kaps if abs(k * 10.0 - round(k * 10.0)) < 1e-6]


def save_fig(fig, subdir, stem):
    outdir = os.path.join(FIG, subdir)
    path = os.path.join(outdir, stem + ".png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("  -> %s/%s.png" % (subdir, stem))


def _new_fig(h=2.4):
    zs.apply()
    # Zhao 实测: 单栏近正方形 2.75 x 2.0 in 矢量框 (宽高比 1.35-1.47)
    # figsize=(3.2, 2.4) + bbox tight -> 约 2.88 x 2.22 in (aspect 1.30)
    return plt.subplots(figsize=(3.2, h))


def _main_plot(ax, xs, ys, color, marker, label=None, ms=4.0):
    ax.plot(xs, ys, color=color, lw=1.2, marker=marker, ms=ms,
            label=label, zorder=3)


def _expl_plot(ax, xs, ys, ns, color, marker, label=None, n_tot=24, annotate=True, ms=4.0):
    """探索性图：折线 + 全可行点实心 marker；部分可行点空心 + n 标注；n=0 断开。"""
    ys_plot = [float(y) if (y is not None and np.isfinite(y)) else np.nan for y in ys]
    ax.plot(xs, ys_plot, color=color, lw=1.2, label=label, zorder=2)
    for x, y, nn in zip(xs, ys, ns):
        if nn == 0 or y is None or not np.isfinite(y):
            continue
        if nn < n_tot:
            ax.plot([x], [y], marker=marker, ms=ms, color=color, ls="none",
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.15, zorder=4)
            if annotate:
                ax.annotate(str(int(nn)), (x, y), xytext=(0, 5.0),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=6.2, color=color, zorder=5)
        else:
            ax.plot([x], [y], marker=marker, ms=ms, color=color, ls="none",
                    zorder=4)


# ============================================================ 数据访问
def collect_kappa():
    out = []
    for rel in KAPPA_SOURCES:
        out.extend(load_json(rel)["results"])
    return out


def kappa_group(recs, K, M, kap, s_bar):
    g = []
    for r in recs:
        if r.get("K") != K or r.get("M") != M:
            continue
        if abs(float(r.get("kappa", -1.0)) - kap) > 1e-5:
            continue
        if abs(float(r.get("s_bar", 0.0)) - s_bar) > 1.0:
            continue
        g.append(r)
    return g


def kappa_grid(recs, s_bar):
    ks = sorted({float(r["kappa"]) for r in recs
                 if abs(float(r.get("s_bar", 0.0)) - s_bar) < 1.0})
    return [0.0] + ks


def v1_group(rows, K, M, eta=0.6):
    return [r for r in rows if int(r["K"]) == K and int(r["M"]) == M
            and abs(float(r["eta_max"]) - eta) < 1e-6]


def v1_eta_group(rows, K, M, eta):
    return [r for r in rows if int(r["K"]) == K and int(r["M"]) == M
            and abs(float(r["eta_max"]) - eta) < 1e-6]


def kappa_stats(recs, rows, K, M, kap, s_bar, sch):
    """返回 (mean, lo, hi, n_valid, n_total, group)。κ=0 取 v1 rows。"""
    if kap == 0.0:
        grp = v1_group(rows, K, M, eta=0.6)
        col = "rsma_mbps" if sch == "rsma" else "sdma_mbps"
        vals = [to_f(r[col]) for r in grp]
    else:
        grp = kappa_group(recs, K, M, kap, s_bar)
        vals = [val(r.get(sch)) for r in grp]
    m, lo, hi, n = stat_ci(vals)
    return m, lo, hi, n, len(grp), grp


def ratio_stats(recs, rows, K, M, kap, s_bar):
    """逐 seed 配对比值 R/S 的均值与 CI。返回 (mean, lo, hi, n, n_total)。"""
    if kap == 0.0:
        grp = v1_group(rows, K, M, eta=0.6)
        pairs = []
        for r in grp:
            a, b = to_f(r["rsma_mbps"]), to_f(r["sdma_mbps"])
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                pairs.append(a / b)
        tot = len(grp)
    else:
        grp = kappa_group(recs, K, M, kap, s_bar)
        pairs = []
        for r in grp:
            a, b = val(r.get("rsma")), val(r.get("sdma"))
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                pairs.append(a / b)
        tot = len(grp)
    m, lo, hi, n = stat_ci(pairs)
    return m, lo, hi, n, tot


def pc_stats(recs, K, M, kap, s_bar):
    """RSMA 公共流功率占比 p_c/Pmax 的 24-seed 均值；n=有效 pcf 数。"""
    grp = kappa_group(recs, K, M, kap, s_bar)
    vals = []
    for r in grp:
        rd = r.get("rsma")
        if isinstance(rd, dict):
            v = to_f(rd.get("pcf"))
            if np.isfinite(v):
                vals.append(v)
    m, lo, hi, n = stat_ci(vals)
    return m, lo, hi, n, len(grp)


def pmax_series(recs, P, K, M, kap, sch, pm):
    vals, tot = [], 0
    for r in recs:
        if r.get("K") != K or r.get("M") != M:
            continue
        if abs(float(r.get("kappa", -1.0)) - kap) > 1e-9:
            continue
        pts = r.get(sch) or []
        hit = [p for p in pts if abs(float(p.get("p_max_dbm", -1e9)) - pm) < 1e-9]
        if not hit:
            continue
        tot += 1
        v = val(hit[0])
        if np.isfinite(v):
            vals.append(v)
    m, lo, hi, n = stat_ci(vals)
    return m, lo, hi, n, tot


def k_stats(krecs, K, kap, sch):
    g = [r for r in krecs if int(r["K"]) == K
         and abs(float(r.get("kappa", -1.0)) - kap) < 1e-5]
    vals = [val(r.get(sch)) for r in g]
    m, lo, hi, n = stat_ci(vals)
    return m, lo, hi, n, len(g)


def k_ratio_stats(krecs, K, kap):
    g = [r for r in krecs if int(r["K"]) == K
         and abs(float(r.get("kappa", -1.0)) - kap) < 1e-5]
    pairs = []
    for r in g:
        a, b = val(r.get("rsma")), val(r.get("sdma"))
        if np.isfinite(a) and np.isfinite(b) and b > 0:
            pairs.append(a / b)
    m, lo, hi, n = stat_ci(pairs)
    return m, lo, hi, n, len(g)


# 颜色 / marker 语义（贯穿 main+exploratory）
SPEC_R25 = (zs.C_BLUE, "o")
SPEC_S25 = (zs.C_ORANGE, "s")
SPEC_R00 = (zs.C_YELLOW, "^")
SPEC_S00 = (zs.C_PURPLE, "D")


# ============================================================ MAIN：P_max 主图（Zhao Fig.7 复刻）
def main_pmax(recs, P):
    for arm, K, M, stem in [("Overload ($K=8, M=4$)", 8, 4, "fig_sumrate_vs_pmax_overload"),
                            ("Light load ($K=4, M=8$)", 4, 8, "fig_sumrate_vs_pmax_light")]:
        light = (K == 4)
        subdir = "supplementary" if light else "main"
        fig, ax = _new_fig()
        specs = [
            ("r25", 0.25, "rsma", SPEC_R25[0], SPEC_R25[1], "RSMA ($\\kappa=0.25$)"),
            ("s25", 0.25, "sdma", SPEC_S25[0], SPEC_S25[1], "SDMA ($\\kappa=0.25$)"),
            ("r00", 0.0, "rsma", SPEC_R00[0], SPEC_R00[1], "RSMA ($\\kappa=0$, v1)"),
            ("s00", 0.0, "sdma", SPEC_S00[0], SPEC_S00[1], "SDMA ($\\kappa=0$, v1)"),
        ]
        data = {}
        for tag, kap, sch, col, mk, lbl in specs:
            xs, ys = [], []
            for pm in P:
                m, lo, hi, n, tot = pmax_series(recs, P, K, M, kap, sch, pm)
                audit(subdir + "/" + stem, "(%d,%d) %s" % (K, M, lbl), pm, n, tot, m, lo, hi,
                      "exp_pmax_dense/summary.json")
                assert n == tot == 24, "pmax main not full feasible: %s (%d,%d) k=%.2f %s P=%.1f -> %d/%d" % (
                    stem, K, M, kap, sch, pm, n, tot)
                xs.append(pm); ys.append(m)
            data[tag] = (xs, ys, col, mk, lbl)

        if not light:
            for tag in ("r25", "s25", "r00", "s00"):
                xs, ys, col, mk, lbl = data[tag]
                _main_plot(ax, xs, ys, col, mk, lbl)
        else:
            def close(u, v):
                return len(u) == len(v) and all(abs(a - b) < 0.1 for a, b in zip(u, v))
            xs, ys, col, mk, lbl = data["r25"]
            _main_plot(ax, xs, ys, col, mk, lbl)
            coincide = close(data["s25"][1], data["s00"][1]) and close(data["r00"][1], data["s00"][1])
            assert coincide, "light arm PMAX coincidence assertion failed"
            xs, ys, _, _, _ = data["s00"]
            _main_plot(ax, xs, ys, SPEC_S25[0], SPEC_S25[1],
                       "SDMA ($\\kappa=0$/$0.25$) ($\\approx$ RSMA, $\\kappa=0$)")

        ax.set_xticks([20, 25, 30, 35, 40])
        ax.set_xlim(19.3, 40.7)
        ax.set_xlabel(r"Maximum power limit $P^{\max}$ (dBm)")
        ax.set_ylabel("Sum semantic rate (Mbps)")
        ax.legend(loc="upper left")
        zs.style_axes(ax)
        save_fig(fig, subdir, stem)


# ============================================================ MAIN：κ 扫描绝对速率
def main_kappa_rates(recs, rows):
    jobs = [
        ("fig_sumrate_vs_kappa_light", 4, 8, 50e6, None,
         [("rsma", zs.C_BLUE, "o", "RSMA"), ("sdma", zs.C_ORANGE, "s", "SDMA")]),
        ("fig_sumrate_vs_kappa_overload", 8, 4, 50e6, 0.4,
         [("rsma", zs.C_BLUE, "o", "RSMA"), ("sdma", zs.C_ORANGE, "s", "SDMA")]),
        ("fig_sumrate_vs_kappa_overload_rsma", 8, 4, 50e6, None,
         [("rsma", zs.C_BLUE, "o", "RSMA")]),
    ]
    for stem, K, M, sb, kmax, series in jobs:
        allk = kappa_grid(recs, sb)
        kaps = [k for k in allk if (kmax is None or k <= kmax + 1e-9)]
        fig, ax = _new_fig()
        for sch, col, mk, lbl in series:
            xs, ys = [], []
            for kap in kaps:
                m, lo, hi, n, tot, _ = kappa_stats(recs, rows, K, M, kap, sb, sch)
                audit("supplementary/" + stem, "(%d,%d) %s" % (K, M, lbl), kap, n, tot, m, lo, hi,
                      "exp_phase_alg3_rho/rows.csv" if kap == 0.0 else "kappa merged summary.json")
                assert n == tot == 24, "kappa main not full feasible: %s kap=%.2f %s n=%d/%d" % (
                    stem, kap, sch, n, tot)
                xs.append(kap); ys.append(m)
            _main_plot(ax, xs, ys, col, mk, lbl)
        ticks = coarse_ticks(kaps)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
        ax.set_xlim(-0.02, kaps[-1] + 0.02)
        ax.set_xlabel(r"Semantic correlation $\kappa$")
        ax.set_ylabel("Sum semantic rate (Mbps)")
        if len(series) > 1:
            ax.legend(loc="upper left")
        zs.style_axes(ax)
        save_fig(fig, "supplementary", stem)


# ============================================================ MAIN HERO：κ 四条曲线（4 曲线 × 全员可行前缀）
def main_kappa_hero(recs, rows):
    """Zhao 风格 4 曲线 κ 主图：轻载 RSMA/SDMA + 过载 RSMA/SDMA。

    自动取全员可行前缀（所有四条曲线 n==tot==24），数据源合并 coarse + 加密补点
    exp_kappa_fine_24seed；建议应为 κ∈[0,0.4] 共 10 个点（0,0.025,0.05,0.1,0.15,
    0.2,0.25,0.3,0.35,0.4）——四曲线、十点、近正方形，对齐 Zhao Fig.7/8/9 规格。
    """
    sb = 50e6
    allk = kappa_grid(recs, sb)
    specs = [
        (4, 8, "rsma", zs.C_BLUE, "o", "RSMA (4,8)"),
        (4, 8, "sdma", zs.C_ORANGE, "s", "SDMA (4,8)"),
        (8, 4, "rsma", zs.C_YELLOW, "^", "RSMA (8,4)"),
        (8, 4, "sdma", zs.C_PURPLE, "D", "SDMA (8,4)"),
    ]
    # 全员可行前缀：逐 κ 检查四条曲线是否都 24/24
    kaps = []
    for k in allk:
        ok = True
        for K, M, sch, col, mk, lbl in specs:
            m, lo, hi, n, tot, _ = kappa_stats(recs, rows, K, M, k, sb, sch)
            if not (n == tot == 24):
                ok = False
                break
        if not ok:
            break
        kaps.append(k)
    print("  hero kappa full-feasible prefix: %d points -> %s" % (len(kaps), kaps))
    assert len(kaps) >= 9, "kappa hero too sparse: %d points" % len(kaps)

    fig, ax = _new_fig()
    for K, M, sch, col, mk, lbl in specs:
        xs, ys = [], []
        for k in kaps:
            m, lo, hi, n, tot, _ = kappa_stats(recs, rows, K, M, k, sb, sch)
            audit("main/fig_sumrate_vs_kappa_4curves", lbl, k, n, tot, m, lo, hi,
                  "exp_phase_alg3_rho/rows.csv" if k == 0.0
                  else "kappa merged summary.json (incl. fine)")
            assert n == tot == 24
            xs.append(k)
            ys.append(m)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
    ax.set_xlim(-0.01, kaps[-1] + 0.02)
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel("Sum semantic rate (Mbps)")
    ax.set_title("")
    ax.legend(loc="lower left")
    zs.style_axes(ax)
    save_fig(fig, "main", "fig_sumrate_vs_kappa_4curves")


# ============================================================ SUPPLEMENTARY：R/S 比值（可行窗口内）
def main_ratios(recs, rows):
    jobs = [
        ("fig_ratio_vs_kappa_light", 4, 8, 50e6, None, (0.985, 1.13)),
        ("fig_ratio_vs_kappa_overload", 8, 4, 50e6, 0.4, (1.05, 2.18)),
    ]
    for stem, K, M, sb, kmax, ylim in jobs:
        kaps = [k for k in kappa_grid(recs, sb) if (kmax is None or k <= kmax + 1e-9)]
        fig, ax = _new_fig()
        xs, ys = [], []
        for kap in kaps:
            m, lo, hi, n, tot = ratio_stats(recs, rows, K, M, kap, sb)
            audit("supplementary/" + stem, "R/S", kap, n, tot, m, lo, hi,
                  "exp_phase_alg3_rho/rows.csv" if kap == 0.0 else "kappa merged summary.json")
            assert n == tot == 24, "ratio main not full feasible: %s kap=%.2f n=%d/%d" % (
                stem, kap, n, tot)
            xs.append(kap); ys.append(m)
        ax.plot(xs, ys, color=zs.C_BLUE, lw=1.2, marker="o", ms=4.0, zorder=3)
        ax.axhline(1.0, color=zs.C_GRAY, lw=0.7, ls=":", zorder=1)
        ticks = coarse_ticks(kaps)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
        ax.set_xlim(-0.02, kaps[-1] + 0.02)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Semantic correlation $\kappa$")
        ax.set_ylabel(r"Rate ratio $R_{\mathrm{RSMA}}/R_{\mathrm{SDMA}}$")
        zs.style_axes(ax)
        save_fig(fig, "supplementary", stem)


# ============================================================ MAIN：公共流功率占比（50M 全员可行）
def main_pc(recs):
    fig, ax = _new_fig()
    jobs = [(8, 4, zs.C_ORANGE, "s", r"Overload ($K{=}8, M{=}4$)"),
            (4, 8, zs.C_BLUE, "o", r"Light load ($K{=}4, M{=}8$)")]
    kaps = [k for k in kappa_grid(recs, 50e6) if k > 0]
    for K, M, col, mk, lbl in jobs:
        xs, ys = [], []
        for kap in kaps:
            m, lo, hi, n, tot = pc_stats(recs, K, M, kap, 50e6)
            audit("supplementary/fig_kappa_pc_50M", "(%d,%d) %s" % (K, M, lbl), kap, n, tot, m, lo, hi,
                  "kappa merged summary.json")
            assert n == tot == 24, "pc main not full feasible: (%d,%d) kap=%.2f n=%d/%d" % (K, M, kap, n, tot)
            xs.append(kap); ys.append(m)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%g" % round(t, 2) for t in ticks])
    ax.set_xlim(0.07, 0.73)
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel(r"Common-stream power fraction $p_c/P_{\max}$")
    ax.legend(loc="upper left")
    zs.style_axes(ax)
    save_fig(fig, "supplementary", "fig_kappa_pc_50M")


# ============================================================ MAIN：η 各臂绝对速率
def main_eta_arms(rows):
    etas = sorted({float(r["eta_max"]) for r in rows})
    jobs = [(8, 4, "fig_eta_rates_overload"),
            (4, 4, "fig_eta_rates_K4M4"),
            (8, 8, "fig_eta_rates_K8M8"),
            (4, 8, "fig_eta_rates_light")]
    for K, M, stem in jobs:
        fig, ax = _new_fig()
        curves = {}
        for sch, col, lbl in [("rsma_mbps", zs.C_BLUE, "RSMA"), ("sdma_mbps", zs.C_ORANGE, "SDMA")]:
            xs, ys = [], []
            for eta in etas:
                g = v1_eta_group(rows, K, M, eta)
                vals = [to_f(r[sch]) for r in g]
                m, lo, hi, n = stat_ci(vals)
                audit("supplementary/" + stem, "(%d,%d) %s" % (K, M, lbl), eta, n, len(g), m, lo, hi,
                      "exp_phase_alg3_rho/rows.csv")
                assert len(g) == 24 and n == 24, "eta main not full feasible: %s eta=%.1f n=%d/%d" % (
                    stem, eta, n, len(g))
                xs.append(eta); ys.append(m)
            curves[sch] = (xs, ys)
        rxs, rys = curves["rsma_mbps"]
        sxs, sys_ = curves["sdma_mbps"]
        coincide = all(abs(a - b) < 1e-3 for a, b in zip(rys, sys_))
        if coincide:
            _main_plot(ax, rxs, rys, zs.C_BLUE, "o", "RSMA / SDMA (coincident)")
        else:
            _main_plot(ax, rxs, rys, zs.C_BLUE, "o", "RSMA")
            _main_plot(ax, sxs, sys_, zs.C_ORANGE, "s", "SDMA")
        ax.set_xticks(etas)
        ax.set_xticklabels(["%g" % e for e in etas])
        ax.set_xlim(etas[0] - 0.03, etas[-1] + 0.03)
        ax.set_xlabel(r"Computation load factor $\eta_{\max}$")
        ax.set_ylabel("Sum semantic rate (Mbps)")
        ax.legend(loc="upper right")
        zs.style_axes(ax)
        save_fig(fig, "supplementary", stem)


# ============================================================ MAIN：η 四臂 R/S 基线
def main_eta_ratio(rows):
    etas = sorted({float(r["eta_max"]) for r in rows})
    arms = [(8, 4, zs.C_BLUE, "o", r"$(K,M)=(8,4)$"),
            (4, 4, zs.C_ORANGE, "s", r"$(K,M)=(4,4)$"),
            (8, 8, zs.C_YELLOW, "^", r"$(K,M)=(8,8)$"),
            (4, 8, zs.C_PURPLE, "D", r"$(K,M)=(4,8)$")]
    fig, ax = _new_fig()
    for K, M, col, mk, lbl in arms:
        xs, ys = [], []
        for eta in etas:
            g = v1_eta_group(rows, K, M, eta)
            pairs = []
            for r in g:
                a, b = to_f(r["rsma_mbps"]), to_f(r["sdma_mbps"])
                if np.isfinite(a) and np.isfinite(b) and b > 0:
                    pairs.append(a / b)
            m, lo, hi, n = stat_ci(pairs)
            audit("supplementary/fig_eta_ratio_allarms", lbl, eta, n, len(g), m, lo, hi,
                  "exp_phase_alg3_rho/rows.csv")
            assert len(g) == 24 and n == 24
            xs.append(eta); ys.append(m)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ax.axhline(1.0, color=zs.C_GRAY, lw=0.7, ls=":", zorder=1)
    ax.set_xticks(etas)
    ax.set_xticklabels(["%g" % e for e in etas])
    ax.set_xlim(etas[0] - 0.03, etas[-1] + 0.03)
    ax.set_ylim(0.99, 1.34)
    ax.set_xlabel(r"Computation load factor $\eta_{\max}$")
    ax.set_ylabel(r"Rate ratio $R_{\mathrm{RSMA}}/R_{\mathrm{SDMA}}$")
    ax.legend(loc="upper right")
    zs.style_axes(ax)
    save_fig(fig, "supplementary", "fig_eta_ratio_allarms")


# ============================================================ MAIN：K 扫描（RSMA 可行窗口）
def main_k_sweep(krecs):
    Ks = [k for k in sorted({int(r["K"]) for r in krecs}) if k <= 8]
    fig, ax = _new_fig()
    for kap, col, mk, lbl in [(0.5, zs.C_BLUE, "o", r"RSMA ($\kappa=0.5$, $\bar{s}=50$ Mbps)"),
                              (0.0, zs.C_YELLOW, "^", r"RSMA ($\kappa=0$, v1)")]:
        xs, ys = [], []
        for K in Ks:
            m, lo, hi, n, tot = k_stats(krecs, K, kap, "rsma")
            audit("supplementary/fig_sumrate_vs_K_rsma", lbl, K, n, tot, m, lo, hi,
                  "exp_k_sweep/summary.json")
            assert n == tot == 24, "K main not full feasible: K=%d kap=%.2f n=%d/%d" % (K, kap, n, tot)
            xs.append(K); ys.append(m)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ax.set_xticks(Ks)
    ax.set_xlabel(r"Number of users $K$ ($M=4$)")
    ax.set_ylabel("Sum semantic rate (Mbps)")
    ax.legend(loc="upper left")
    zs.style_axes(ax)
    save_fig(fig, "supplementary", "fig_sumrate_vs_K_rsma")


# ============================================================ MAIN HERO：K 四条曲线（4 曲线 × 9 点）
def main_k_hero(krecs):
    """Zhao 风格 4 曲线 K 主图：RSMA κ=.5/.25/.1/.0（全部平滑单调），K=2..8,10,12 共 9 点。"""
    Ks = sorted({int(r["K"]) for r in krecs})
    specs = [
        (0.5, "rsma", zs.C_BLUE, "o", r"RSMA ($\kappa=0.5$)"),
        (0.25, "rsma", zs.C_ORANGE, "s", r"RSMA ($\kappa=0.25$)"),
        (0.1, "rsma", zs.C_YELLOW, "^", r"RSMA ($\kappa=0.1$)"),
        (0.0, "rsma", zs.C_PURPLE, "D", r"RSMA ($\kappa=0$)"),
    ]
    # 只保留四条曲线都 24/24 的 K 点
    ok_Ks = []
    for K in Ks:
        ok = True
        for kap, sch, col, mk, lbl in specs:
            m, lo, hi, n, tot = k_stats(krecs, K, kap, sch)
            if not (n == tot == 24):
                ok = False
                break
        if ok:
            ok_Ks.append(K)
    print("  K hero full-feasible Ks: %d points -> %s" % (len(ok_Ks), ok_Ks))
    assert len(ok_Ks) >= 8, "K hero too sparse: %d points" % len(ok_Ks)
    fig, ax = _new_fig()
    for kap, sch, col, mk, lbl in specs:
        xs, ys = [], []
        for K in ok_Ks:
            m, lo, hi, n, tot = k_stats(krecs, K, kap, sch)
            audit("main/fig_sumrate_vs_K_4curves", lbl, K, n, tot, m, lo, hi,
                  "exp_k_sweep + fine + kappa01 summaries")
            assert n == tot == 24
            xs.append(K)
            ys.append(m)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ax.set_xticks(ok_Ks)
    ax.set_xlim(ok_Ks[0] - 0.5, ok_Ks[-1] + 0.6)
    ax.set_xlabel(r"Number of users $K$ ($M=4$)")
    ax.set_ylabel("Sum semantic rate (Mbps)")
    ax.legend(loc="lower right")
    zs.style_axes(ax)
    save_fig(fig, "main", "fig_sumrate_vs_K_4curves")


# ============================================================ MAIN HERO：R/S 增益比 vs P_max（4 曲线 × 9 点）
def main_ratio_pmax_hero(recs, P):
    """四曲线：过载 κ=.25/.0 + 轻载 κ=.25/.0 的 R/S vs P_max；口径 = mean(RSMA)/mean(SDMA)，与表 5-7 一致。"""
    specs = [
        (8, 4, 0.25, zs.C_BLUE, "o", r"Overload, $\kappa{=}0.25$"),
        (8, 4, 0.0, zs.C_ORANGE, "s", r"Overload, $\kappa{=}0$"),
        (4, 8, 0.25, zs.C_YELLOW, "^", r"Light, $\kappa{=}0.25$"),
        (4, 8, 0.0, zs.C_PURPLE, "D", r"Light, $\kappa{=}0$"),
    ]
    fig, ax = _new_fig()
    for K, M, kap, col, mk, lbl in specs:
        xs, ys = [], []
        for pm in P:
            mr, _, _, nr, tot_r = pmax_series(recs, P, K, M, kap, "rsma", pm)
            ms, _, _, ns, tot_s = pmax_series(recs, P, K, M, kap, "sdma", pm)
            assert nr == ns == tot_r == tot_s == 24, (
                "pmax ratio hero not full feasible: (%d,%d) k=%.2f P=%.1f %d/%d/%d/%d"
                % (K, M, kap, pm, nr, ns, tot_r, tot_s))
            ratio = mr / ms
            audit("main/fig_ratio_vs_pmax_4curves", lbl, pm, 24, 24,
                  ratio, np.nan, np.nan, "exp_pmax_dense/summary.json (ratio-of-means)")
            xs.append(pm); ys.append(ratio)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ax.set_xticks([20, 25, 30, 35, 40])
    ax.set_xlim(19.3, 40.7)
    ax.set_ylim(0.97, 2.08)
    ax.set_xlabel(r"Maximum power limit $P^{\max}$ (dBm)")
    ax.set_ylabel(r"Rate ratio $R_{\mathrm{RSMA}}/R_{\mathrm{SDMA}}$")
    ax.legend(loc="upper center", ncol=2, fontsize=6.4)
    zs.style_axes(ax)
    save_fig(fig, "main", "fig_ratio_vs_pmax_4curves")


# ============================================================ EXPLORATORY：κ 全区间速率（过载）
def exp_kappa_rates_full(recs, rows, K, M, sb, stem, note_full=False):
    kaps = kappa_grid(recs, sb)
    fig, ax = _new_fig(2.25)
    for sch, col, mk, lbl in [("rsma", zs.C_BLUE, "o", "RSMA"), ("sdma", zs.C_ORANGE, "s", "SDMA")]:
        xs, ys, ns = [], [], []
        for kap in kaps:
            m, lo, hi, n, tot, _ = kappa_stats(recs, rows, K, M, kap, sb, sch)
            audit("exploratory/" + stem, "(%d,%d) %s" % (K, M, lbl), kap, n, tot, m, lo, hi,
                  "exp_phase_alg3_rho/rows.csv" if kap == 0.0 else "kappa merged summary.json")
            xs.append(kap); ys.append(m); ns.append(n)
        _expl_plot(ax, xs, ys, ns, col, mk, lbl, n_tot=24)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
    ax.set_xlim(-0.02, kaps[-1] + 0.02)
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel("Sum semantic rate (Mbps)")
    ax.legend(loc="upper left")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", stem)


# ============================================================ EXPLORATORY：κ 全区间 R/S 比值（过载）
def exp_ratio_full(recs, rows, K, M, sb, stem):
    kaps = kappa_grid(recs, sb)
    fig, ax = _new_fig(2.25)
    xs, ys, ns = [], [], []
    for kap in kaps:
        m, lo, hi, n, tot = ratio_stats(recs, rows, K, M, kap, sb)
        audit("exploratory/" + stem, "R/S", kap, n, tot, m, lo, hi,
              "exp_phase_alg3_rho/rows.csv" if kap == 0.0 else "kappa merged summary.json")
        xs.append(kap); ys.append(m); ns.append(n)
    finite = [v for v in ys if np.isfinite(v)]
    ymax = max(finite) if finite else 1.0
    _expl_plot(ax, xs, ys, ns, zs.C_BLUE, "o", None, n_tot=24)
    ax.axhline(1.0, color=zs.C_GRAY, lw=0.7, ls=":", zorder=1)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
    ax.set_xlim(-0.02, kaps[-1] + 0.02)
    ax.set_ylim(0.9, ymax * 1.12)
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel(r"Rate ratio $R_{\mathrm{RSMA}}/R_{\mathrm{SDMA}}$")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", stem)


# ============================================================ EXPLORATORY：SDMA 可行率 vs κ
def exp_feas_kappa(recs, rows):
    kaps = kappa_grid(recs, 50e6)
    fig, ax = _new_fig(2.25)
    for K, M, col, mk, lbl in [(8, 4, zs.C_ORANGE, "s", "Overload ($K{=}8, M{=}4$)"),
                               (4, 8, zs.C_BLUE, "o", "Light load ($K{=}4, M{=}8$)")]:
        xs, ys = [], []
        for kap in kaps:
            _, _, _, n, tot, _ = kappa_stats(recs, rows, K, M, kap, 50e6, "sdma")
            audit("exploratory/exp_sdma_feasibility_vs_kappa", lbl, kap, n, tot,
                  float(n), float(n), float(n), "kappa merged summary.json")
            xs.append(kap); ys.append(n)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if abs(t) < 1e-9 else ("%g" % round(t, 2)) for t in ticks])
    ax.set_xlim(-0.02, kaps[-1] + 0.02)
    ax.set_ylim(-1, 26.5)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel("SDMA feasible seeds (out of 24)")
    ax.legend(loc="lower left")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", "exp_sdma_feasibility_vs_kappa")


# ============================================================ EXPLORATORY：K 全区间速率
def exp_k_full(krecs):
    Ks = sorted({int(r["K"]) for r in krecs})
    fig, ax = _new_fig(2.3)
    specs = [(0.5, "rsma", zs.C_BLUE, "o", r"RSMA ($\kappa=0.5$)"),
             (0.0, "rsma", zs.C_YELLOW, "^", r"RSMA ($\kappa=0$, v1)"),
             (0.0, "sdma", zs.C_PURPLE, "D", r"SDMA ($\kappa=0$, v1)"),
             (0.5, "sdma", zs.C_ORANGE, "s", r"SDMA ($\kappa=0.5$)")]
    ymax = 0.0
    for kap, sch, col, mk, lbl in specs:
        xs, ys, ns = [], [], []
        for K in Ks:
            m, lo, hi, n, tot = k_stats(krecs, K, kap, sch)
            audit("exploratory/exp_sumrate_vs_K_full", lbl, K, n, tot, m, lo, hi,
                  "exp_k_sweep/summary.json")
            xs.append(K); ys.append(m); ns.append(n)
            if np.isfinite(m):
                ymax = max(ymax, m)
        _expl_plot(ax, xs, ys, ns, col, mk, lbl, n_tot=24)
    # K=12 SDMA κ=0.5 无解：在对应底部位置补一条文字（不画假点）
    ax.text(Ks[-1], 0.04 * ymax, "0/24", color=zs.C_ORANGE, fontsize=6.4,
            ha="center", va="bottom", zorder=5)
    ax.set_xticks(Ks)
    ax.set_xlim(Ks[0] - 0.45, Ks[-1] + 0.6)
    ax.set_ylim(0, ymax * 1.06)
    ax.set_xlabel(r"Number of users $K$ ($M=4$)")
    ax.set_ylabel("Sum semantic rate (Mbps)")
    ax.legend(loc="upper left", ncol=2)
    zs.style_axes(ax)
    save_fig(fig, "exploratory", "exp_sumrate_vs_K_full")


# ============================================================ EXPLORATORY：K 全区间可行率
def exp_feas_K(krecs):
    Ks = sorted({int(r["K"]) for r in krecs})
    fig, ax = _new_fig(2.25)
    for kap, col, mk, lbl in [(0.5, zs.C_ORANGE, "s", r"SDMA, $\kappa=0.5$"),
                              (0.0, zs.C_PURPLE, "D", r"SDMA, $\kappa=0$ (v1)")]:
        xs, ys = [], []
        for K in Ks:
            g = [r for r in krecs if int(r["K"]) == K
                 and abs(float(r.get("kappa", -1.0)) - kap) < 1e-5]
            nn = sum(1 for r in g if np.isfinite(val(r.get("sdma"))))
            audit("exploratory/exp_sdma_feasibility_vs_K", lbl, K, nn, len(g),
                  float(nn), float(nn), float(nn), "exp_k_sweep/summary.json")
            xs.append(K); ys.append(nn)
        _main_plot(ax, xs, ys, col, mk, lbl)
    ax.set_xticks(Ks)
    ax.set_xlim(Ks[0] - 0.45, Ks[-1] + 0.6)
    ax.set_ylim(-1, 26.5)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_xlabel(r"Number of users $K$ ($M=4$)")
    ax.set_ylabel("SDMA feasible seeds (out of 24)")
    ax.legend(loc="lower left")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", "exp_sdma_feasibility_vs_K")


# ============================================================ EXPLORATORY：K 全区间 R/S 比值
def exp_ratio_K(krecs):
    Ks = sorted({int(r["K"]) for r in krecs})
    fig, ax = _new_fig(2.25)
    xs, ys, ns = [], [], []
    for K in Ks:
        m, lo, hi, n, tot = k_ratio_stats(krecs, K, 0.5)
        audit("exploratory/exp_ratio_vs_K_full", "R/S kappa=0.5", K, n, tot, m, lo, hi,
              "exp_k_sweep/summary.json")
        xs.append(K); ys.append(m); ns.append(n)
    finite = [v for v in ys if np.isfinite(v)]
    ymax = max(finite) if finite else 1.0
    _expl_plot(ax, xs, ys, ns, zs.C_BLUE, "o", None, n_tot=24)
    ax.axhline(1.0, color=zs.C_GRAY, lw=0.7, ls=":", zorder=1)
    ax.text(Ks[-1], 0.04 * ymax, "0/24", color=zs.C_BLUE, fontsize=6.4,
            ha="center", va="bottom", zorder=5)
    ax.set_xticks(Ks)
    ax.set_xlim(Ks[0] - 0.45, Ks[-1] + 0.6)
    ax.set_ylim(0, ymax * 1.12)
    ax.set_xlabel(r"Number of users $K$ ($M=4$)")
    ax.set_ylabel(r"Rate ratio $R_{\mathrm{RSMA}}/R_{\mathrm{SDMA}}$")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", "exp_ratio_vs_K_full")


# ============================================================ EXPLORATORY：p_c @100M 深层过载
def exp_pc_100M(recs):
    fig, ax = _new_fig(2.25)
    kaps = [k for k in kappa_grid(recs, 100e6) if k > 0]
    for K, M, col, mk, lbl in [(8, 4, zs.C_ORANGE, "s", r"Overload ($K{=}8, M{=}4$)"),
                               (4, 8, zs.C_BLUE, "o", r"Light load ($K{=}4, M{=}8$)")]:
        xs, ys, ns = [], [], []
        for kap in kaps:
            m, lo, hi, n, tot = pc_stats(recs, K, M, kap, 100e6)
            audit("exploratory/exp_kappa_pc_100M", "(%d,%d) %s" % (K, M, lbl), kap, n, tot,
                  m, lo, hi, "kappa merged summary.json")
            xs.append(kap); ys.append(m); ns.append(n)
        _expl_plot(ax, xs, ys, ns, col, mk, lbl, n_tot=24)
    ticks = coarse_ticks(kaps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%g" % round(t, 2) for t in ticks])
    ax.set_xlim(0.07, 0.73)
    ax.set_xlabel(r"Semantic correlation $\kappa$")
    ax.set_ylabel(r"Common-stream power fraction $p_c/P_{\max}$")
    ax.legend(loc="upper left")
    zs.style_axes(ax)
    save_fig(fig, "exploratory", "exp_kappa_pc_100M")


# ============================================================ 主流程
def main():
    print("make_figures_paper.py: generating MAIN (hero, Zhao-style) + SUPPLEMENTARY + EXPLORATORY ...")
    recs = collect_kappa()
    rows = load_csv(V1_ROWS_REL)
    pmax_d = load_json(PMAX_REL)
    P = [float(x) for x in pmax_d["config"]["P_MAX_DBM"]]
    krecs = (load_json(KSWEEP_REL)["results"]
             + load_json(KSWEEP_FINE_REL)["results"]
             + load_json(KSWEEP_K01_REL)["results"])
    print("  loaded %d kappa records, %d v1 rows, %d P_max points, %d K-sweep records"
          % (len(recs), len(rows), len(P), len(krecs)))

    jobs = [
        # ---------------- MAIN HERO (2 张: 4 曲线 + 9~10 点 + 近正方形, Zhao 规格)
        ("main/fig_sumrate_vs_pmax_overload (4 curves x 9 pts)",
         lambda: main_pmax(pmax_d["results"], P)),
        ("main/fig_sumrate_vs_kappa_4curves (4 curves x full-feasible prefix)",
         lambda: main_kappa_hero(recs, rows)),
        ("main/fig_sumrate_vs_K_4curves (4 curves x 9 K points)",
         lambda: main_k_hero(krecs)),
        ("main/fig_ratio_vs_pmax_4curves (4 curves x 9 P points)",
         lambda: main_ratio_pmax_hero(pmax_d["results"], P)),
        # ---------------- SUPPLEMENTARY (方形整洁,但 1~2 曲线或点较少,不冒充主图)
        ("supplementary/fig_sumrate_vs_kappa_*", lambda: main_kappa_rates(recs, rows)),
        ("supplementary/fig_ratio_vs_kappa_*", lambda: main_ratios(recs, rows)),
        ("supplementary/fig_kappa_pc_50M", lambda: main_pc(recs)),
        ("supplementary/fig_eta_rates_*", lambda: main_eta_arms(rows)),
        ("supplementary/fig_eta_ratio_allarms", lambda: main_eta_ratio(rows)),
        ("supplementary/fig_sumrate_vs_K_rsma", lambda: main_k_sweep(krecs)),
        # ---------------- EXPLORATORY (10 standalone PNGs)
        ("exploratory/exp_sumrate_vs_kappa_overload_full",
         lambda: exp_kappa_rates_full(recs, rows, 8, 4, 50e6, "exp_sumrate_vs_kappa_overload_full")),
        ("exploratory/exp_ratio_vs_kappa_overload_full",
         lambda: exp_ratio_full(recs, rows, 8, 4, 50e6, "exp_ratio_vs_kappa_overload_full")),
        ("exploratory/exp_sdma_feasibility_vs_kappa", lambda: exp_feas_kappa(recs, rows)),
        ("exploratory/exp_sumrate_vs_K_full", lambda: exp_k_full(krecs)),
        ("exploratory/exp_sdma_feasibility_vs_K", lambda: exp_feas_K(krecs)),
        ("exploratory/exp_ratio_vs_K_full", lambda: exp_ratio_K(krecs)),
        ("exploratory/exp_kappa_pc_100M", lambda: exp_pc_100M(recs)),
        ("exploratory/exp_sumrate_vs_kappa_100M_overload_full",
         lambda: exp_kappa_rates_full(recs, rows, 8, 4, 100e6, "exp_sumrate_vs_kappa_100M_overload_full")),
        ("exploratory/exp_sumrate_vs_kappa_100M_light_full",
         lambda: exp_kappa_rates_full(recs, rows, 4, 8, 100e6, "exp_sumrate_vs_kappa_100M_light_full")),
        ("exploratory/exp_ratio_vs_kappa_100M_overload_full",
         lambda: exp_ratio_full(recs, rows, 8, 4, 100e6, "exp_ratio_vs_kappa_100M_overload_full")),
    ]
    for name, job in jobs:
        print("[%s]" % name)
        try:
            job()
        except Exception:
            _FAILED.append(name)
            print("  !! FAILED:")
            traceback.print_exc()

    if _AUDIT:
        path = os.path.join(FIG, "figure_data_audit.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# figure_data_audit.txt -- auto-generated provenance of every plotted point\n")
            f.write("# zero manual numbers: all values computed live from raw JSON/CSV\n")
            f.write("# main/ = Zhao-style hero figures (4 curves, 9-10 pts, full feasible); supplementary/ = square neat extras; exploratory/ = full range incl. collapse\n")
            f.write("# format: figure | curve | x | n_feasible/N | mean | CI95 | source\n\n")
            f.write("\n".join(_AUDIT) + "\n")
        print("audit -> %s (%d points)" % (path, len(_AUDIT)))

    n_main = len([x for x in _AUDIT if x.startswith("main/")])
    n_supp = len([x for x in _AUDIT if x.startswith("supplementary/")])
    n_exp = len([x for x in _AUDIT if x.startswith("exploratory/")])
    print("audit points: main=%d supplementary=%d exploratory=%d" % (n_main, n_supp, n_exp))
    if _FAILED:
        print("FAILED jobs:", "; ".join(_FAILED))
        sys.exit(1)
    print("ALL DONE -> main/, supplementary/, exploratory/ under", FIG)


if __name__ == "__main__":
    main()
