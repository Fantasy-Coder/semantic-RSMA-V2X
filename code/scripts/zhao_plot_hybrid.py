# -*- coding: utf-8 -*-
"""zhao_plot_hybrid.py —— 图 5-6：DDPG 与解析层混合策略（V2X highway-LOS，基础修复后 os5）。

数据（全部为第十三批修复后重跑）：
    * results/zhao_los2_A/sweep_p0_summary.csv 默认点（p0=0.005 W）→ PSCom-RSMA+、PSCom-NOMA；
    * results/zhao_hybrid_ddpg_los_os5/bench.csv → DDPG、DDPG+闭式a、DDPG+解析rho,a（os5 重训）；
    * results/zhao_hybrid_ddpg_los2/bench.csv    → DDPG-A(os2)（旧动作范围，仅末柱对照）。

画法：6 条柱按 Σc 降序；误差棒 = ±1 ckpt std（4 个 ckpt 各 480 步 eval 均值的 ddof=1 std，
对 DDPG / 混合三线；旧 os2 同样用 ckpt std）；RSMA+/NOMA 误差棒 = 4 seed std。
os5 的 seed std 仅在 README/总表脚注出现，不用作误差棒。全部 c_min_ok=1.000。
风格与 zhao_plot_los.py 保持一致（Arial + Microsoft YaHei、白底浅灰网格、300 dpi、PDF 嵌入字体）。
"""
from __future__ import annotations

import csv
import os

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
C_NOMA = "#D89B3C"
C_DDPG = "#1F6F8B"
C_DDPGA = "#2E8B57"
C_DDPGA_CLOSED = "#5B8FBE"
C_DDPGA_OLD_FACE = "#C9E2D3"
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


def pct_val(a, b):
    return (b / a - 1.0) * 100.0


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


def _sweep_rows(folder, name):
    return read_csv(os.path.join(RES, folder, f"sweep_{name}_summary.csv"))


def _default_analytic():
    """从 zhao_los2_A p0 默认点取 RSMA+/NOMA；与 bandwidth=10 / noise=1 交叉核对。"""
    rows = _sweep_rows("zhao_los2_A", "p0")
    d = {(round(float(r["param_value"]), 6), r["policy"]): r for r in rows}
    out = {}
    for pol in ("PSCom-RSMA+", "PSCom-NOMA"):
        out[pol] = {"mean": float(d[(0.005, pol)]["sum_c_mean"]),
                    "std": float(d[(0.005, pol)]["sum_c_seed_std"])}
    # 默认点在 B=10 / noise=1 两套扫描中应逐位相同
    for folder, name in (("zhao_los2_B", "bandwidth"), ("zhao_los2_B", "noise")):
        rr = _sweep_rows(folder, name)
        x = 10.0 if name == "bandwidth" else 1.0
        dd = {(round(float(r["param_value"]), 6), r["policy"]): r for r in rr}
        for pol in out:
            assert abs(float(dd[(x, pol)]["sum_c_mean"]) - out[pol]["mean"]) < 1e-6, (name, pol)
            assert abs(float(dd[(x, pol)]["sum_c_seed_std"]) - out[pol]["std"]) < 1e-6, (name, pol)
    assert abs(out["PSCom-RSMA+"]["mean"] - 6.0697939949e8) < 1e4
    assert abs(out["PSCom-NOMA"]["mean"] - 4.8477028076e8) < 1e4
    return out


def _hybrid(tag):
    rows = read_csv(os.path.join(RES, tag, "bench.csv"))
    out = {}
    for r in rows:
        assert abs(float(r["c_min_ok"]) - 1.0) < 1e-12
        assert int(float(r["n_steps"])) == 1920
        out[r["policy"]] = {
            "mean": float(r["sum_c_mean"]),
            "seed_std": float(r["sum_c_seed_std"]),
            "ckpt_std": float(r["sum_c_ckpt_std"]),
            "cmin": float(r["c_min_ok"]),
            "pc_mean": float(r["p_c_frac_mean"]),
        }
    assert set(out) == {"DDPG", "DDPG+闭式a", "DDPG+解析rho,a"}
    return out


def main():
    analytic = _default_analytic()
    h5 = _hybrid("zhao_hybrid_ddpg_los_os5")
    h2 = _hybrid("zhao_hybrid_ddpg_los2")

    # 关键锚点（第十三批总表）
    assert abs(h5["DDPG"]["mean"] - 4.1679585680e8) < 1e4
    assert abs(h5["DDPG+闭式a"]["mean"] - 4.7494123756e8) < 1e4
    assert abs(h5["DDPG+解析rho,a"]["mean"] - 5.4948245967e8) < 1e4
    assert abs(h5["DDPG"]["ckpt_std"] - 4.2954007760e7) < 1e3
    assert abs(h5["DDPG+闭式a"]["ckpt_std"] - 3.0368743898e7) < 1e3
    assert abs(h5["DDPG+解析rho,a"]["ckpt_std"] - 1.9163851106e7) < 1e3
    assert abs(h2["DDPG"]["mean"] - 2.5098041361e8) < 1e4
    assert abs(h2["DDPG+闭式a"]["mean"] - 2.6812225321e8) < 1e4
    assert abs(h2["DDPG+解析rho,a"]["mean"] - 3.9898264740e8) < 1e4
    assert abs(h2["DDPG+解析rho,a"]["ckpt_std"] - 7.1456914133e6) < 1e3

    rsma = analytic["PSCom-RSMA+"]
    noma = analytic["PSCom-NOMA"]
    d5 = h5["DDPG"]
    a5 = h5["DDPG+闭式a"]
    h_a5 = h5["DDPG+解析rho,a"]
    h_a2 = h2["DDPG+解析rho,a"]

    bars = [
        # label, mean, err, err_kind, color, old
        ("PSCom-RSMA+", rsma["mean"], rsma["std"], "seed_std", C_RSMA, False),
        ("DDPG-A(os5)", h_a5["mean"], h_a5["ckpt_std"], "ckpt_std", C_DDPGA, False),
        ("PSCom-NOMA", noma["mean"], noma["std"], "seed_std", C_NOMA, False),
        ("DDPG+闭式a(os5)", a5["mean"], a5["ckpt_std"], "ckpt_std", C_DDPGA_CLOSED, False),
        ("DDPG(os5)", d5["mean"], d5["ckpt_std"], "ckpt_std", C_DDPG, False),
        ("DDPG-A(os2，旧)", h_a2["mean"], h_a2["ckpt_std"], "ckpt_std", C_DDPGA_OLD_FACE, True),
    ]
    assert all(bars[i][1] > bars[i + 1][1] for i in range(len(bars) - 1)), [b[1] for b in bars]

    labels = [b[0] for b in bars]
    vals = np.array([b[1] for b in bars], float) / 1e8
    errs = np.array([b[2] for b in bars], float) / 1e8
    colors = [b[4] for b in bars]
    old = [b[5] for b in bars]
    x = np.arange(len(bars))
    edgecolors = ["#2E8B57" if o else "white" for o in old]
    hatches = ["////" if o else None for o in old]

    fig, ax = plt.subplots(figsize=(7.2, 3.85), layout="constrained")
    ax.bar(x, vals, width=0.62, color=colors, edgecolor=edgecolors, linewidth=0.75,
           hatch=hatches, zorder=2, alpha=0.97)
    for i in range(len(vals)):
        ax.errorbar(x[i], vals[i], yerr=errs[i], fmt="none", ecolor=C_INK,
                    elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=5)
        ax.text(x[i], vals[i] + errs[i] + 0.085, f"{vals[i]:.3f}", ha="center", va="bottom",
                fontsize=8.3, color=C_INK, fontweight="bold" if not old[i] else "normal",
                zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.55)
    ax.set_ylabel("语义速率和 Σc（×10⁸ bps）")
    ax.set_ylim(0.0, 7.25)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlim(-0.62, 5.62)
    tidy(ax, "y")

    # 右上空白区注记（全部由数据现算）
    ax.text(0.985, 0.965,
            f"os5 = out_scale=5 重训；DDPG(os5) → +闭式a → DDPG-A："
            f"{d5['mean'] / 1e8:.3f} → {a5['mean'] / 1e8:.3f} → {h_a5['mean'] / 1e8:.3f}×10⁸"
            f"（+{pct_val(d5['mean'], h_a5['mean']):.1f}%）\n"
            f"DDPG-A(os5) = RSMA+ 的 {h_a5['mean'] / rsma['mean'] * 100:.1f}%，"
            f"NOMA 的 {h_a5['mean'] / noma['mean'] * 100:.1f}%；全部 6 条 c_min_ok = 1.000",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0, color=C_INK,
            linespacing=1.45, zorder=30,
            bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.5", facecolor="#F6F9FB",
                      edgecolor="#D7E1E8", linewidth=0.7))

    fig.suptitle(
        "V2X highway-LOS · DDPG 与解析层的混合策略（K=8，v=50 km/h，B=10 MHz，p0=0.005 W，Pmax=1 W）\n"
        "4 ckpt × 4 seed × 4 ep = 1920 步/线；误差棒：解析线 ±1 seed std，DDPG/混合 ±1 ckpt std（n=4）；斜纹柱 = 旧 os2 对照",
        fontsize=9.15, fontweight="bold", x=0.5, linespacing=1.38,
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_hybrid.{ext}"), format=ext,
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("[fig] fig_hybrid.png / .pdf", flush=True)


if __name__ == "__main__":
    main()
