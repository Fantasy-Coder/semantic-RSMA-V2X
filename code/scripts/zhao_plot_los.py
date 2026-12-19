#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_los.py —— V2X highway-LOS 主场景定稿插图（第二十批重校准后重画）。

本版对应重校准定标点（p0=0.04 W、c_min=1e7 bps；K=8、v=50 km/h、B=10 MHz、
Pmax=1 W、噪声 1×）。数据只读重校准批的真实 CSV：
    results/zhao_v2x_recal/sweep_{p0,pmax,bandwidth,noise}.csv   四类扫描
        （4 评测 seed × 1 episode × 30 步 = 120 步/点/方案；mean_mbps 为可行步
         均值、seed_std 为 4 seed 均值间 ddof=1 std、infeas 为不可行步数/120）
    results/zhao_v2x_recal/main_summary.csv                       主表（480 步；
        学习/混合图的参照线与锚点）
    results/zhao_ddpg_recal_s{0..3}/train_curve.csv              重训曲线
        （4 seed × 800 episode，step=30…24000；--p0 0.04 --cmin 1e7 覆盖）
    results/zhao_hybrid_recal/bench.csv                           训后评测聚合
        （4 ckpt × 480 步 = 1920 步；★ 24k 评测 = DDPG 行）

输出到 code/figs/los/：
    fig_p0.png/.pdf          图 5-1  p0 扫描（5 点，0.01–0.05 W，线性 x）
    fig_pmax.png/.pdf        图 5-2  Pmax 扫描（0.25–4 W；0.25 W 五线全部不可行）
    fig_bandwidth.png/.pdf    图 5-3  带宽 B 扫描（4 点，5–40 MHz）
    fig_noise.png/.pdf        图 5-4  噪声功率倍数扫描（4 点，0.5–4×）
    fig_learning.png/.pdf    图 5-5  DDPG 重校准重训学习曲线（4 seed + 均值带 + ★）
    fig_data_summary.json     全部关键数字与自动核对结果

用法（在 code/ 目录）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_los.py
    ... scripts\\zhao_plot_los.py --only fig_p0,fig_noise

设计要点（沿用本目录成熟风格）：
  * Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、×、→ 等回退）；
    白底、浅灰 y 向网格、去上/右边框、300 dpi；双栏宽 7.2 in；PDF 嵌入字体（42）。
  * 5 条解析线语义配色（与旧图一致）：RSMA+ (ref) 莓红空心圆、RSMA (Alg.1) 钢蓝
    实心三角（两线多处重合/贴边时“圆环套三角”仍可分辨）、NOMA-B 琥珀方、SDMA 青绿
    菱、Non-semantic 灰蓝虚线下三角；DDPG 系深青蓝；误差棒 = ±1 seed std（n=4）。
  * 不可行点：0.25 W（Pmax 扫描）全线不可行画浅灰竖带 + 旋转标注；个别线个别点
    不可行（SDMA@0.5 W、NonSem@5 MHz）在该 x 位置画同色 ×（注记框说明）。
  * 缺字零容忍：“Glyph ... missing” 警告升级为异常。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings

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
C_RSMA = "#B5475B"      # PSCom-RSMA+ (ref)（莓红空心圆）
C_RSMA02 = "#3F7FAE"    # PSCom-RSMA (Alg.1)（钢蓝实心三角，主线）
C_NOMA = "#D89B3C"      # PSCom-NOMA-B（琥珀方）
C_SDMA = "#16857C"      # PSCom-SDMA（青绿菱）
C_NONSEM = "#7F919B"    # Non-semantic-RSMA（灰蓝虚线下三角）
C_DDPG = "#1F6F8B"      # DDPG（深青蓝）
C_DDPGA = "#2E8B57"     # DDPG-A（绿）
C_DDPGA_CLOSED = "#5B8FBE"  # DDPG+闭式a（中蓝）
C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

SCHEMES = ["PSCom-RSMA (Alg.1)", "PSCom-RSMA+ (ref)", "PSCom-NOMA-B",
           "PSCom-SDMA", "Non-semantic-RSMA"]
SHORT = {"PSCom-RSMA (Alg.1)": "PSCom-RSMA (Alg.1)",
         "PSCom-RSMA+ (ref)": "PSCom-RSMA+ (ref)",
         "PSCom-NOMA-B": "PSCom-NOMA-B",
         "PSCom-SDMA": "PSCom-SDMA",
         "Non-semantic-RSMA": "Non-semantic-RSMA"}
STYLE = {
    "PSCom-RSMA (Alg.1)": dict(color=C_RSMA02, marker="^", ms=5.6, lw=1.9, z=6,
                               filled=True),
    "PSCom-RSMA+ (ref)": dict(color=C_RSMA, marker="o", ms=6.3, lw=1.55, z=7,
                              filled=False),
    "PSCom-NOMA-B": dict(color=C_NOMA, marker="s", ms=5.2, lw=1.7, z=5),
    "PSCom-SDMA": dict(color=C_SDMA, marker="D", ms=4.7, lw=1.5, z=4),
    "Non-semantic-RSMA": dict(color=C_NONSEM, marker="v", ms=5.2, lw=1.4, z=3,
                              ls=(0, (4.0, 2.0))),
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

SEED_LINE_COLORS = ["#B7D3DF", "#8AB4C6", "#5492AB", "#2A7A96"]  # s0→s3 浅→深


# ---------------------------------------------------------------------------
# 读取 / 核对
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    v = (v or "").strip()
    return None if v == "" or v.lower() == "nan" else float(v)


def load_sweep(name, xs_expected, n_steps=120):
    """读重校准扫描宽表 → {x: {scheme: {mean, std, infeas}}}；逐项断言。"""
    rows = read_csv(os.path.join(RES, "zhao_v2x_recal", f"sweep_{name}.csv"))
    cols = list(rows[0].keys())
    assert cols[0] == "value"
    schemes_csv = [c.split("|")[0] for c in cols[1:6]]
    assert schemes_csv == SCHEMES, (name, schemes_csv)
    data = {}
    for r in rows:
        x = float(r["value"])
        for s in SCHEMES:
            mean = _f(r[f"{s}|mean_mbps"])
            std = _f(r[f"{s}|seed_std"])
            infeas = int(r[f"{s}|infeas"])
            # 全不可行 ⇒ 均值/std 必为 nan；有可行步 ⇒ infeas < 120 且均值存在
            if infeas >= n_steps:
                assert mean is None and std is None, (name, x, s)
            else:
                assert mean is not None and mean > 0, (name, x, s)
            # seed std：可行点必须有 4 个 seed 均值 ⇒ std 存在（NonSem@5MHz 等
            # 个别点若某 seed 全不可行会缺 std，此时允许 None 并降级为 0 误差棒）
            data.setdefault(x, {})[s] = {"mean": mean, "std": std, "infeas": infeas}
    xs = sorted(data)
    assert np.allclose(xs, xs_expected), (name, xs, xs_expected)
    for x in xs:
        assert set(data[x]) == set(SCHEMES)
    return {"name": name, "xs": xs, "data": data, "n_steps": n_steps}


def load_main():
    """主表（480 步直接评估）→ {scheme: {...}}；与 summary.md 锚点核对。"""
    rows = read_csv(os.path.join(RES, "zhao_v2x_recal", "main_summary.csv"))
    out = {}
    for r in rows:
        out[r["scheme"]] = {
            "mean": float(r["mean_mbps"]), "seed_std": float(r["seed_std"]),
            "step_std": float(r["step_std"]), "cmin": float(r["c_min_ok"]),
            "infeas": int(r["infeasible_steps"]), "share": float(r["share_pct"]),
            "rho_uniq": float(r["rho_uniq"]), "bind": float(r["bind_frac"]),
        }
    assert set(out) == set(SCHEMES) | {"Even"}, sorted(out)
    anchors = {  # summary.md / 表 5-1（Mbps，±seed）
        "PSCom-RSMA (Alg.1)": (482.5, 8.8), "PSCom-RSMA+ (ref)": (485.4, 8.6),
        "PSCom-NOMA-B": (532.3, 32.8), "PSCom-SDMA": (202.0, 0.8),
        "Non-semantic-RSMA": (148.4, 2.1), "Even": (74.4, 0.01),
    }
    for k, (m, sd) in anchors.items():
        assert abs(out[k]["mean"] - m) < 0.15, (k, out[k]["mean"], m)
        assert abs(out[k]["seed_std"] - sd) < 0.15, (k, out[k]["seed_std"], sd)
    for k in SCHEMES:
        assert out[k]["cmin"] == 1.0 and out[k]["infeas"] == 0, k
    assert out["Even"]["cmin"] == 0.0
    return out


def load_hybrid():
    """混合策略 bench.csv（4 ckpt × 480 步 = 1920 步/线）。"""
    rows = read_csv(os.path.join(RES, "zhao_hybrid_recal", "bench.csv"))
    out = {}
    for r in rows:
        assert abs(float(r["c_min_ok"]) - 1.0) < 1e-12, r["policy"]
        assert int(float(r["n_steps"])) == 1920, r["policy"]
        out[r["policy"]] = {
            "mean_mbps": float(r["sum_c_mean"]) / 1e6,
            "seed_std_mbps": float(r["sum_c_seed_std"]) / 1e6,
            "ckpt_std_mbps": float(r["sum_c_ckpt_std"]) / 1e6,
            "reward": float(r["reward"]), "pc_mean": float(r["p_c_frac_mean"]),
        }
    assert set(out) == {"DDPG", "DDPG+闭式a", "DDPG+解析rho,a"}, sorted(out)
    anchors = {"DDPG": (425.2, 5.8, 9.4), "DDPG+闭式a": (435.0, 10.4, 18.3),
               "DDPG+解析rho,a": (474.8, 7.2, 1.8)}
    for k, (m, ss, cs) in anchors.items():
        assert abs(out[k]["mean_mbps"] - m) < 0.15, (k, out[k]["mean_mbps"])
        assert abs(out[k]["seed_std_mbps"] - ss) < 0.15, (k, out[k]["seed_std_mbps"])
        assert abs(out[k]["ckpt_std_mbps"] - cs) < 0.15, (k, out[k]["ckpt_std_mbps"])
    return out


def load_train():
    """重校准重训曲线：4 seed × 800 episode（step 30…24000）。"""
    S, OK = [], []
    steps = None
    for s in range(4):
        rr = read_csv(os.path.join(RES, f"zhao_ddpg_recal_s{s}", "train_curve.csv"))
        st = np.array([float(r["step"]) for r in rr], float)
        if steps is None:
            steps = st
        else:
            assert np.array_equal(steps, st), s
        assert len(rr) == 800, (s, len(rr))
        assert st[0] == 30.0 and st[-1] == 24000.0 and np.allclose(np.diff(st), 30.0), s
        S.append(np.array([float(r["sum_c"]) for r in rr], float) / 1e6)  # Mbps
        OK.append(np.array([float(r["c_min_ok"]) for r in rr], float))
    S = np.array(S, float)          # (4, 800) Mbps
    OK = np.array(OK, float)
    # 锚点（论文 5.6 节）：末 100 episode 4 seed 均值 434.9/421.1/411.4/430.8
    tail = S[:, -100:].mean(axis=1)
    assert np.allclose(tail, [434.9, 421.1, 411.4, 430.8], atol=0.3), tail
    viol = 1.0 - OK.mean(axis=1)     # 每 seed 违约步占比
    assert np.allclose(viol, [0.0077, 0.0131, 0.0001, 0.0001], atol=0.002), viol
    return steps, S, OK, viol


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
    fig.canvas.draw()          # 先以 fig.dpi=300 完成布局，再统一导出（宽度一致）
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, format=ext, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[fig] {stem}.png / .pdf", flush=True)


def pct_val(a, b):
    return (b / a - 1.0) * 100.0


def fmt_pct(v):
    return ("−" if v < 0 else "+") + f"{abs(v):.1f}%"


def plot_scan_lines(ax, sw, y_inf=25.0):
    """5 条解析线（可行点误差棒；个别不可行点画同色 ×）。"""
    for pol in SCHEMES:
        st = STYLE[pol]
        xs, ys, es = [], [], []
        for x in sw["xs"]:
            d = sw["data"][x][pol]
            if d["mean"] is None:
                ax.plot([x], [y_inf], marker="x", ms=6.4, mew=1.7,
                        color=st["color"], ls="none", zorder=st["z"] + 0.5,
                        clip_on=False)
            else:
                xs.append(x)
                ys.append(d["mean"])
                es.append(d["std"] if d["std"] is not None else 0.0)
        ax.errorbar(
            xs, ys, yerr=es, color=st["color"], marker=st["marker"],
            ms=st["ms"], lw=st["lw"], ls=st.get("ls", "-"), label=SHORT[pol],
            capsize=2.3, capthick=0.9, elinewidth=0.9, zorder=st["z"],
            markeredgecolor="white", markeredgewidth=0.55,
            markerfacecolor=(st["color"] if st.get("filled", True) else "white"),
            solid_capstyle="round", dash_capstyle="round",
        )


def note_box(ax, x, y, text, ha="left", va="top", face="#F6F9FB", edge="#D7E1E8",
             fontsize=7.05):
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
        color=C_INK, linespacing=1.45, zorder=30,
        bbox=dict(boxstyle="round,pad=0.46,rounding_size=0.55", facecolor=face,
                  edgecolor=edge, linewidth=0.7),
    )


def scan_common(sw, *, title, subtitle, xlabel, log_base, xticks, xticklabels,
                xlim, ylim, ystep, annotation, note_xy, note_ha="left",
                note_va="top", default_line=None, default_label=None,
                default_label_y=0.985, fig_size=(7.2, 3.65)):
    fig, ax = plt.subplots(figsize=fig_size, dpi=300, layout="constrained")
    if default_line is not None:
        ax.axvline(default_line, color="#B7C0C8", lw=0.9, ls=(0, (2.4, 2.2)),
                   zorder=0.4)
    plot_scan_lines(ax, sw, y_inf=ylim[1] * 0.035)
    if log_base is not None:
        ax.set_xscale("log", base=log_base)
        ax.minorticks_off()
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("语义速率和 Σc（Mbps）")
    tidy(ax)
    note_box(ax, note_xy[0], note_xy[1], annotation, ha=note_ha, va=note_va)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False,
               fontsize=7.75, handlelength=2.15, columnspacing=1.35)
    fig.suptitle(title + "\n" + subtitle, fontsize=9.25, fontweight="bold",
                 x=0.5, linespacing=1.38)
    if default_line is not None and default_label:
        ax.annotate(default_label, xy=(default_line, ylim[1] * default_label_y),
                    xytext=(4, 0), textcoords="offset points", fontsize=7.1,
                    color=C_MUTED, ha="left", va="top", zorder=12,
                    annotation_clip=False)
    return fig, ax


def std_subtitle(sw, extra=""):
    s = (f"5 条解析线；点 = 4 seed 均值（{sw['n_steps']} 步/点），"
         f"误差棒 = ±1 seed std；× = 该点不可行")
    return s + (("；" + extra) if extra else "")


# ---------------------------------------------------------------------------
# 图 5-1：p0 扫描（5 点，0.01–0.05 W，线性 x；默认 0.04 W）
# ---------------------------------------------------------------------------
def fig_p0(ctx):
    sw = ctx["p0"]
    d = sw["data"]
    xs = sw["xs"]
    a1 = "PSCom-RSMA (Alg.1)"
    rp = "PSCom-RSMA+ (ref)"
    noma = "PSCom-NOMA-B"
    # 五线均单调不升
    for pol in SCHEMES:
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] <= vals[i] + 1e-6 for i in range(len(vals) - 1)), (pol, vals)
    # Alg.1 与 RSMA+ 在 0.01–0.04 相差 ≤0.8%；0.05 时 Alg.1 回落
    gaps = [abs(d[x][rp]["mean"] / d[x][a1]["mean"] - 1.0) * 100.0 for x in xs]
    assert max(gaps[:4]) < 0.9 and gaps[4] > 15.0, gaps
    # NOMA-B 全程最高
    for x in xs:
        assert d[x][noma]["mean"] == max(d[x][p]["mean"] for p in SCHEMES), x

    drop = {p: pct_val(d[xs[0]][p]["mean"], d[xs[-1]][p]["mean"]) for p in SCHEMES}
    annotation = (
        f"p0 ↑：NOMA-B {fmt_pct(drop[noma])}、RSMA+ {fmt_pct(drop[rp])}、"
        f"SDMA {fmt_pct(drop['PSCom-SDMA'])}、NonSem {fmt_pct(drop['Non-semantic-RSMA'])}"
        f"（p_comp 挤占 P_tx）\n"
        f"NOMA-B 全程最高；RSMA+ 与 Alg.1 相差 ≤0.8%，"
        f"0.05 W 时 Alg.1 回落至 {d[0.05][a1]['mean']:.0f}±{d[0.05][a1]['std']:.0f}"
    )
    title = "V2X highway-LOS · p0 扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W，c_min=10 Mbps）"
    fig, ax = scan_common(
        sw, title=title,
        subtitle=std_subtitle(sw, "默认 p0=0.04 W"),
        xlabel="压缩功耗系数 p0（W）", log_base=None,
        xticks=xs, xticklabels=["0.01", "0.02", "0.03", "0.04", "0.05"],
        xlim=(0.0088, 0.0512), ylim=(0.0, 760.0), ystep=100.0,
        annotation=annotation, note_xy=(0.025, 0.028), note_ha="left",
        note_va="bottom", default_line=0.04, default_label="默认 p0=0.04 W",
    )
    save(fig, "fig_p0")
    return {
        "figure": "fig_p0", "caption": "图 5-1",
        "source": "zhao_v2x_recal/sweep_p0.csv",
        "x": xs, "unit_x": "W", "unit_y": "Mbps", "n_steps": sw["n_steps"],
        "default_x": 0.04,
        "series": {p: {"mean": [d[x][p]["mean"] for x in xs],
                       "seed_std": [d[x][p]["std"] for x in xs]} for p in SCHEMES},
        "derived": {
            "drop_0.01_to_0.05_pct": {p: float(v) for p, v in drop.items()},
            "RSMA_plus_vs_Alg1_gap_pct_per_point": [float(g) for g in gaps],
        },
    }


# ---------------------------------------------------------------------------
# 图 5-2：Pmax 扫描（0.25–4 W；0.25 W 五线全部不可行）
# ---------------------------------------------------------------------------
def fig_pmax(ctx):
    sw = ctx["pmax"]
    d = sw["data"]
    xs = sw["xs"]
    a1, rp, noma = "PSCom-RSMA (Alg.1)", "PSCom-RSMA+ (ref)", "PSCom-NOMA-B"
    # 0.25 W：五线全部不可行；SDMA 0.5 W 不可行
    assert all(d[0.25][p]["mean"] is None and d[0.25][p]["infeas"] == 120
               for p in SCHEMES)
    assert d[0.5]["PSCom-SDMA"]["mean"] is None and d[0.5]["PSCom-SDMA"]["infeas"] == 120
    # 其余可行点五线单调不降
    for pol in SCHEMES:
        vals = [d[x][pol]["mean"] for x in xs if d[x][pol]["mean"] is not None]
        assert all(vals[i + 1] >= vals[i] - 1e-6 for i in range(len(vals) - 1)), (pol, vals)
    # 2/4 W 时 Alg.1 与 RSMA+ 重合
    for x in (2.0, 4.0):
        assert abs(d[x][a1]["mean"] - d[x][rp]["mean"]) < 0.05, (x, d[x][a1], d[x][rp])
    for x in (0.5, 1.0, 2.0, 4.0):
        if x == 0.5:
            assert d[x][rp]["mean"] > d[x][noma]["mean"], x      # 0.5 W：RSMA+ 反超
        else:
            assert d[x][noma]["mean"] == max(d[x][p]["mean"] for p in SCHEMES
                                             if d[x][p]["mean"] is not None), x

    def _gain(p):
        x0 = next(x for x in (0.5, 1.0) if d[x][p]["mean"] is not None)
        return pct_val(d[x0][p]["mean"], d[4.0][p]["mean"]), x0

    gain = {p: _gain(p)[0] for p in SCHEMES}
    annotation = (
        f"Pmax ↑：可行点五线单调上升（0.5→4 W：NOMA-B {fmt_pct(gain[noma])}、"
        f"RSMA+ {fmt_pct(gain[rp])}、Alg.1 {fmt_pct(gain[a1])}）；1 W 起 NOMA-B 最高\n"
        f"0.25 W 全不可行（灰带）；SDMA 0.5 W 不可行（×）；"
        f"0.5 W RSMA+ {d[0.5][rp]['mean']:.0f} 反超 NOMA-B {d[0.5][noma]['mean']:.0f}；"
        f"2/4 W 两 RSMA 线重合"
    )
    title = "V2X highway-LOS · 最大发射功率 Pmax 扫描（K=8，v=50 km/h，B=10 MHz，p0=0.04 W）"
    fig, ax = scan_common(
        sw, title=title,
        subtitle=std_subtitle(sw, "1 W = 30 dBm"),
        xlabel="最大发射功率 Pmax（W，对数刻度）", log_base=2,
        xticks=xs, xticklabels=["0.25", "0.5", "1", "2", "4"],
        xlim=(0.208, 4.75), ylim=(0.0, 1000.0), ystep=100.0,
        annotation=annotation, note_xy=(0.145, 0.958), note_ha="left",
        note_va="top", default_line=1.0, default_label="默认 Pmax=1 W",
        default_label_y=0.74,
    )
    # 0.25 W 全不可行浅灰竖带 + 旋转标注（y 用轴分数，避开 x 刻度）
    ax.axvspan(0.25 * 0.84, 0.25 * 1.18, color="#EFF2F5", zorder=0.3)
    ax.axvline(0.25, color="#C4CDD4", lw=0.8, ls=(0, (2.2, 2.0)), zorder=0.35)
    ax.text(0.25, 0.50, "0.25 W：五线全部不可行", rotation=90, ha="center",
            va="center", fontsize=7.1, color=C_MUTED, zorder=12,
            transform=ax.get_yaxis_transform())
    save(fig, "fig_pmax")
    return {
        "figure": "fig_pmax", "caption": "图 5-2",
        "source": "zhao_v2x_recal/sweep_pmax.csv",
        "x": xs, "unit_x": "W", "unit_y": "Mbps", "n_steps": sw["n_steps"],
        "default_x": 1.0,
        "series": {p: {"mean": [d[x][p]["mean"] for x in xs],
                       "seed_std": [d[x][p]["std"] for x in xs],
                       "infeas": [d[x][p]["infeas"] for x in xs]} for p in SCHEMES},
        "derived": {
            "infeasible_points": {"0.25W": "all 5 schemes (120/120)",
                                  "0.5W": {"PSCom-SDMA": 120}},
            "gain_0.5_to_4W_pct": {p: float(v) for p, v in gain.items()},
            "Alg1_equals_RSMAplus_at_W": [2.0, 4.0],
        },
    }


# ---------------------------------------------------------------------------
# 图 5-3：带宽 B 扫描（4 点，5–40 MHz；NonSem@5MHz 不可行）
# ---------------------------------------------------------------------------
def fig_bandwidth(ctx):
    sw = ctx["bandwidth"]
    d = sw["data"]
    xs = sw["xs"]
    noma, a1, rp = "PSCom-NOMA-B", "PSCom-RSMA (Alg.1)", "PSCom-RSMA+ (ref)"
    assert d[5.0]["Non-semantic-RSMA"]["mean"] is None
    assert d[5.0]["Non-semantic-RSMA"]["infeas"] == 120
    for pol in SCHEMES:
        vals = [d[x][pol]["mean"] for x in xs if d[x][pol]["mean"] is not None]
        assert all(vals[i + 1] > vals[i] for i in range(len(vals) - 1)), (pol, vals)
    for x in xs:
        assert d[x][noma]["mean"] == max(d[x][p]["mean"] for p in SCHEMES
                                         if d[x][p]["mean"] is not None), x
    ratios = {}
    for pol in SCHEMES:
        v0 = d[xs[0]][pol]["mean"] if d[xs[0]][pol]["mean"] is not None else d[xs[1]][pol]["mean"]
        ratios[pol] = d[40.0][pol]["mean"] / v0
    dbl = [d[xs[i + 1]][p]["mean"] / d[xs[i]][p]["mean"]
           for i in range(3) for p in SCHEMES
           if d[xs[i]][p]["mean"] is not None and d[xs[i + 1]][p]["mean"] is not None]
    assert 1.80 < min(dbl) < 2.0, (min(dbl), max(dbl))

    annotation = (
        f"B ↑：五线近线性增长（逐倍频 ×{min(dbl):.2f}–×{max(dbl):.2f}）；"
        f"NOMA-B 全程最高（{d[5.0][noma]['mean']:.0f}→{d[40.0][noma]['mean']:.0f}，"
        f"×{ratios[noma]:.2f}）\n"
        f"B=5 MHz 时 NonSem 不可行（×：ρ=1 下 8 户 c_min=10 Mbps 无 QoS 解）；"
        f"Alg.1 ×{ratios[a1]:.2f} / RSMA+ ×{ratios[rp]:.2f} / SDMA ×{ratios['PSCom-SDMA']:.2f}"
    )
    title = "V2X highway-LOS · 带宽 B 扫描（K=8，v=50 km/h，Pmax=1 W，p0=0.04 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw, "默认 B=10 MHz"),
        xlabel="带宽 B（MHz，对数刻度）", log_base=2,
        xticks=xs, xticklabels=["5", "10", "20", "40"],
        xlim=(4.3, 46.5), ylim=(0.0, 2400.0), ystep=400.0,
        annotation=annotation, note_xy=(0.025, 0.968), note_ha="left",
        note_va="top", default_line=10.0, default_label="默认 B=10 MHz",
        default_label_y=0.80,
    )
    save(fig, "fig_bandwidth")
    return {
        "figure": "fig_bandwidth", "caption": "图 5-3",
        "source": "zhao_v2x_recal/sweep_bandwidth.csv",
        "x": xs, "unit_x": "MHz", "unit_y": "Mbps", "n_steps": sw["n_steps"],
        "default_x": 10.0,
        "series": {p: {"mean": [d[x][p]["mean"] for x in xs],
                       "seed_std": [d[x][p]["std"] for x in xs],
                       "infeas": [d[x][p]["infeas"] for x in xs]} for p in SCHEMES},
        "derived": {
            "ratio_5_to_40": {p: float(v) for p, v in ratios.items()},
            "doubling_ratio_min": float(min(dbl)), "doubling_ratio_max": float(max(dbl)),
            "infeasible_points": {"5MHz": {"Non-semantic-RSMA": 120}},
        },
    }


# ---------------------------------------------------------------------------
# 图 5-4：噪声倍数扫描（4 点，0.5–4×；全部可行、单调下降）
# ---------------------------------------------------------------------------
def fig_noise(ctx):
    sw = ctx["noise"]
    d = sw["data"]
    xs = sw["xs"]
    noma, a1, rp = "PSCom-NOMA-B", "PSCom-RSMA (Alg.1)", "PSCom-RSMA+ (ref)"
    for pol in SCHEMES:
        assert all(d[x][pol]["mean"] is not None and d[x][pol]["infeas"] == 0
                   for x in xs), pol
        vals = [d[x][pol]["mean"] for x in xs]
        assert all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)), (pol, vals)
    for x in xs:
        assert d[x][noma]["mean"] == max(d[x][p]["mean"] for p in SCHEMES), x
    gaps = [abs(d[x][rp]["mean"] / d[x][a1]["mean"] - 1.0) * 100.0 for x in xs]
    assert max(gaps) < 1.2, gaps

    drop = {p: pct_val(d[0.5][p]["mean"], d[4.0][p]["mean"]) for p in SCHEMES}
    annotation = (
        f"噪声 ↑（总噪声 n0B 同步放大）：五线单调下降——NOMA-B {fmt_pct(drop[noma])}、"
        f"RSMA+ {fmt_pct(drop[rp])}、Alg.1 {fmt_pct(drop[a1])}、"
        f"SDMA {fmt_pct(drop['PSCom-SDMA'])}、NonSem {fmt_pct(drop['Non-semantic-RSMA'])}\n"
        f"NOMA-B 全程最高；RSMA+ 与 Alg.1 各点相差 ≤{max(gaps):.1f}%"
        f"（0.5×：{d[0.5][rp]['mean']:.0f} vs {d[0.5][a1]['mean']:.0f}；"
        f"4×：{d[4.0][rp]['mean']:.0f} vs {d[4.0][a1]['mean']:.0f}）"
    )
    title = "V2X highway-LOS · 噪声功率倍数扫描（K=8，v=50 km/h，B=10 MHz，Pmax=1 W，p0=0.04 W）"
    fig, ax = scan_common(
        sw, title=title, subtitle=std_subtitle(sw, "默认噪声 1×"),
        xlabel="噪声功率倍数（× 标称值，对数刻度）", log_base=2,
        xticks=xs, xticklabels=["0.5", "1", "2", "4"],
        xlim=(0.43, 4.66), ylim=(0.0, 680.0), ystep=100.0,
        annotation=annotation, note_xy=(0.03, 0.51), note_ha="left",
        note_va="top", default_line=1.0, default_label="默认 1×",
    )
    save(fig, "fig_noise")
    return {
        "figure": "fig_noise", "caption": "图 5-4",
        "source": "zhao_v2x_recal/sweep_noise.csv",
        "x": xs, "unit_x": "× nominal noise power", "unit_y": "Mbps",
        "n_steps": sw["n_steps"], "default_x": 1.0,
        "series": {p: {"mean": [d[x][p]["mean"] for x in xs],
                       "seed_std": [d[x][p]["std"] for x in xs]} for p in SCHEMES},
        "derived": {
            "drop_0.5_to_4x_pct": {p: float(v) for p, v in drop.items()},
            "RSMA_plus_vs_Alg1_gap_pct_per_point": [float(g) for g in gaps],
        },
    }


# ---------------------------------------------------------------------------
# 图 5-5：DDPG 重校准重训学习曲线（4 seed + 均值带 + ★ 24k 评测）
# ---------------------------------------------------------------------------
def fig_learning(ctx):
    main = ctx["main"]
    hy = ctx["hybrid"]
    steps = ctx["learn_steps"]
    seed_roll = ctx["learn_seed_roll"]        # (4, 800) Mbps
    viol = ctx["learn_viol"]                  # (4,)
    mean = seed_roll.mean(axis=0)
    std = seed_roll.std(axis=0, ddof=1)
    x = steps / 1000.0
    ev = hy["DDPG"]
    rsma_a1 = main["PSCom-RSMA (Alg.1)"]["mean"]
    rsma_rp = main["PSCom-RSMA+ (ref)"]["mean"]
    noma = main["PSCom-NOMA-B"]["mean"]
    share = ev["mean_mbps"] / rsma_a1 * 100.0
    assert abs(share - 88.1) < 0.15, share

    fig, ax = plt.subplots(figsize=(7.2, 3.75), dpi=300, layout="constrained")
    # 主表参照线（同定标点、480 步直接评估）
    ax.axhline(noma, color=C_NOMA, ls=(0, (4.2, 2.0)), lw=1.05, zorder=1.5)
    ax.axhline(rsma_rp, color=C_RSMA, ls=(0, (4.2, 2.0)), lw=1.05, zorder=1.5)
    ax.axhline(rsma_a1, color=C_RSMA02, ls=(0, (1.6, 1.9)), lw=1.15, zorder=1.5)
    ax.text(0.35, noma + 7.0, f"PSCom-NOMA-B  {noma:.1f}", ha="left", va="bottom",
            fontsize=7.25, color=C_NOMA, fontweight="bold", zorder=10)
    # 4 条单 seed 细线（浅→深）+ 均值 ± std 阴影带 + 粗均值线
    for s in range(4):
        ax.plot(x, seed_roll[s], color=SEED_LINE_COLORS[s], lw=0.95, alpha=0.95,
                zorder=2.6, solid_capstyle="round")
    ax.fill_between(x, mean - std, mean + std, color=C_DDPG, alpha=0.15, lw=0,
                    zorder=2)
    ax.plot(x, mean, color=C_DDPG, lw=1.9, zorder=4, solid_capstyle="round")
    # ★ 24k 训后评测（4 ckpt × 480 步聚合；±1 ckpt std）
    ax.errorbar([24.0], [ev["mean_mbps"]], yerr=[ev["ckpt_std_mbps"]], fmt="*",
                ms=11.5, mfc=C_DDPG, mec="white", mew=0.8, ecolor=C_DDPG,
                elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=8)
    # ★ 数值（右下空白：曲线在 x>15k 后均 ≥280，下方整条带空白）
    ax.text(24.85, 118.0,
            f"★ 24k 评测 {ev['mean_mbps']:.1f} ± {ev['ckpt_std_mbps']:.1f} Mbps"
            f"（±1 ckpt std）\n= RSMA(Alg.1) {rsma_a1:.1f} 的 {share:.1f}%；"
            f"seed std {ev['seed_std_mbps']:.1f}",
            ha="right", va="bottom", fontsize=7.15, color=C_DDPG, fontweight="bold",
            linespacing=1.45, zorder=10)
    # QoS 违约脚注（左下空白）
    ax.text(0.005, 0.028,
            "训练期探索噪声下偶发 QoS 违约（4 seed 违约步 0.77/1.31/0.01/0.01%）；"
            "24k 评测 c_min_ok = 1.000",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9,
            color=C_MUTED, zorder=10)

    ax.set_xlim(0.0, 25.2)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(60.0, 600.0)
    ax.yaxis.set_major_locator(MultipleLocator(80.0))
    ax.set_xlabel("训练步数（×10³ 步）")
    ax.set_ylabel("语义速率和 Σc（Mbps）")
    tidy(ax)
    handles = [
        Line2D([], [], color=C_DDPG, lw=1.9, label="4-seed 均值（25-ep 滚动）"),
        Patch(facecolor=C_DDPG, alpha=0.16, label="±1 std（4 seed）"),
        Line2D([], [], color=SEED_LINE_COLORS[2], lw=0.95,
               label="单 seed 滚动（浅→深）"),
        Line2D([], [], ls="none", marker="*", ms=10.5, mfc=C_DDPG, mec="white",
               mew=0.7, label=f"★ 24k 评测 {ev['mean_mbps']:.1f}±{ev['ckpt_std_mbps']:.1f}"),
        Line2D([], [], color=C_NOMA, ls=(0, (4.2, 2.0)), lw=1.05,
               label=f"主表参照 NOMA-B {noma:.1f}"),
        Line2D([], [], color=C_RSMA, ls=(0, (4.2, 2.0)), lw=1.05,
               label=f"主表参照 RSMA+ {rsma_rp:.1f}"),
        Line2D([], [], color=C_RSMA02, ls=(0, (1.6, 1.9)), lw=1.15,
               label=f"主表参照 Alg.1 {rsma_a1:.1f}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.3, handlelength=2.0, columnspacing=1.15)
    fig.suptitle(
        "V2X highway-LOS · DDPG 重校准重训学习曲线（os5；K=8，v=50 km/h，B=10 MHz，"
        "p0=0.04 W，c_min=1×10⁷ bps）\n"
        "细线 = 单 seed 25-ep 滚动（4 训练 seed × 24k 步）；粗线 = 4-seed 均值 ±1 std；"
        "★ = 24k 评测（4 ckpt × 480 步）\n"
        "水平虚/点线 = 重校准主表参照（表 5-1，480 步直接评估，同定标点）",
        fontsize=9.2, fontweight="bold", x=0.5, linespacing=1.38,
    )
    save(fig, "fig_learning")
    return {
        "figure": "fig_learning", "caption": "图 5-5",
        "source": "zhao_ddpg_recal_s{0..3}/train_curve.csv（800 ep/seed）；"
                  "★ = zhao_hybrid_recal/bench.csv DDPG 行（1920 步）；"
                  "参照线 = zhao_v2x_recal/main_summary.csv",
        "x": [float(v) for v in steps], "unit_x": "steps", "unit_y": "Mbps",
        "smoothing": "per-seed trailing 25-episode rolling mean (Mbps)",
        "seed_tail100_mean_mbps": [float(v) for v in seed_roll[:, -100:].mean(axis=1)],
        "roll_mean_tail_mbps": float(mean[-1]),
        "roll_std_tail_mbps": float(std[-1]),
        "eval_star": {"step": 24000, "mean_mbps": ev["mean_mbps"],
                      "ckpt_std_mbps": ev["ckpt_std_mbps"],
                      "seed_std_mbps": ev["seed_std_mbps"],
                      "share_of_Alg1_pct": float(share),
                      "per_ckpt_mbps_paper": [430.0, 430.8, 411.2, 428.9]},
        "main_refs_mbps": {"NOMA-B": noma, "RSMA+ (ref)": rsma_rp,
                           "RSMA (Alg.1)": rsma_a1},
        "qos_violation_frac_per_seed": [float(v) for v in viol],
    }


# ---------------------------------------------------------------------------
# 数据装载 + 主流程
# ---------------------------------------------------------------------------
def build_context():
    p0 = load_sweep("p0", [0.01, 0.02, 0.03, 0.04, 0.05])
    pmax = load_sweep("pmax", [0.25, 0.5, 1.0, 2.0, 4.0])
    bw = load_sweep("bandwidth", [5.0, 10.0, 20.0, 40.0])
    noise = load_sweep("noise", [0.5, 1.0, 2.0, 4.0])
    main = load_main()
    hy = load_hybrid()

    # 默认点四处（p0=0.04 / Pmax=1 / B=10 / noise=1×）逐位一致（同为 120 步批）
    for pol in SCHEMES:
        vals = [sw["data"][x][pol]["mean"] for sw, x in
                [(p0, 0.04), (pmax, 1.0), (bw, 10.0), (noise, 1.0)]]
        assert max(v for v in vals if v is not None) - \
               min(v for v in vals if v is not None) < 0.05, (pol, vals)

    steps, S, OK, viol = load_train()
    win = 25
    seed_roll = np.vstack([rolling_mean(row, win) for row in S])

    return {
        "p0": p0, "pmax": pmax, "bandwidth": bw, "noise": noise,
        "main": main, "hybrid": hy,
        "learn_steps": steps, "learn_seed_roll": seed_roll, "learn_viol": viol,
    }


ALL = {
    "fig_p0": fig_p0,
    "fig_pmax": fig_pmax,
    "fig_bandwidth": fig_bandwidth,
    "fig_noise": fig_noise,
    "fig_learning": fig_learning,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔，如 fig_p0,fig_noise")
    args = ap.parse_args()
    warnings.filterwarnings("error", message=".*Glyph.*")
    print("[load] reading & verifying recal CSV ...", flush=True)
    ctx = build_context()
    print(f"[load] verified: p0 {len(ctx['p0']['xs'])} pts, pmax {len(ctx['pmax']['xs'])} pts, "
          f"bandwidth {len(ctx['bandwidth']['xs'])} pts, noise {len(ctx['noise']['xs'])} pts "
          f"(120 步/点)；main 6 行；hybrid 3 行；DDPG 4 seed × 800 ep", flush=True)
    todo = [k.strip() for k in args.only.split(",")] if args.only else list(ALL)
    stats = {}
    for k in todo:
        if k not in ALL:
            raise SystemExit(f"unknown figure: {k}")
        print(f"[run] {k}", flush=True)
        stats[k] = ALL[k](ctx)
    if args.only is None:
        payload = {
            "script": "scripts/zhao_plot_los.py",
            "batch": "第二十批重校准（p0=0.04 W、c_min=1e7 bps 定标点）",
            "data_tags": ["zhao_v2x_recal（sweep_*：120 步/点；main：480 步）",
                          "zhao_ddpg_recal_s0..3（4 seed × 800 ep，os5 重训）",
                          "zhao_hybrid_recal（4 ckpt × 480 步 = 1920 步/线）"],
            "python": sys.version.split()[0],
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "figures": stats,
            "checks": {
                "sweep_protocol": "4 评测 seed × 1 episode × 30 步 = 120 步/点/方案；"
                                  "mean = 可行步均值；全不可行点 = nan",
                "default_point_consistency": "p0=0.04 / Pmax=1 / B=10 / noise=1× 四处"
                                              "5 线逐位一致（<0.05 Mbps）",
                "main_table_anchors": "482.5/485.4/532.3/202.0/148.4/74.4（summary.md）",
                "hybrid_anchors": "DDPG 425.2±5.8(seed)/9.4(ckpt)；+闭式a 435.0±10.4/18.3；"
                                   "解析rho,a 474.8±7.2/1.8（Mbps，表 5-2）",
                "train_anchors": "末 100 ep 4 seed 均值 434.9/421.1/411.4/430.8 Mbps；"
                                 "违约步占比 0.77/1.31/0.01/0.01%",
                "infeasible_points": {"pmax_0.25W": "5/5 schemes",
                                      "pmax_0.5W": ["PSCom-SDMA"],
                                      "bandwidth_5MHz": ["Non-semantic-RSMA"]},
            },
        }
        path = os.path.join(OUT, "fig_data_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
        print(f"[json] {path}", flush=True)


if __name__ == "__main__":
    main()
