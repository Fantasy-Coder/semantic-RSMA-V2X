#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zhao_plot_fair.py —— 图 5-7：波束 W 优化 / SCA 公平对照与低 SNR 探针（V2X-LOS）。

双面板（横向 2 列）：
  (a) V2X-LOS：不同口径下的四方案 Σc（Mbps，480 步）——分组柱状图。
      四组：PSCom-RSMA+、PSCom-RSMA(0.2)、PSCom-SDMA、PSCom-NOMA；
      每组 4 根：标量 MRT（主表口径）、真-h MRT-realized、W-opt（4×300, torch）、
      SCA（式(43)/Alg.2, cvxpy, 单起点 30 轮；误差棒 = 480 步样本 std（ddof=1），见下）。
      NOMA-SCA 在 V2X-LOS 下 480 步首解全部失败，退化为 best-MRT（421.04），
      图中用斜纹柱 + “†best-MRT” 标出；RSMA(0.2) 与 RSMA+ 同 ρ=0.25，SCA 未单列（—）。
  (b) 低 SNR 探针：Σc vs 噪声倍数（10/30/100/300×，log x），5 条线：
      RSMA+、NOMA、RSMA(0.2)、SDMA、Non-semantic-RSMA；突出 RSMA+ 全程最高、
      NOMA 在 300× 掉到 SDMA 之下（并低于 RSMA(0.2)，跌至第 4）。

数据来源（只读）：
  * results/zhao_beam_fair/summary.csv        —— MRT-realized / W-opt / 直接标量式均值等
  * results/zhao_beam_fair/prep_info.json     —— published_env_mean_bps（主表登记口径的
                                                  标量 MRT 均值 606.98/248.30/208.39/484.77）、
                                                  K=8、v=50、480 步、ρ 统计
  * results/zhao_beam_fair/scheme_compare.csv —— 方案间 W-opt 比值（README/核对用）
  * results/zhao_sca_K8_v2x/summary_v2x.csv   —— V2X-LOS SCA 均值与 std（n=480）
  * docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md §2 —— 低 SNR 探针表
      （文档表以 ×10⁸ bps 给到 3 位小数；本脚本按 1×10⁸ bps = 100 Mbps 换算，
       并保留 lead 探针原值的 10×–300× 细位数：461.0/397.2/...；NonSem 70.45/...）

SCA 误差棒口径（2026-12-19 lead 定稿：统一用 ddof=1 样本 std）：
  * 直接取 summary_v2x.csv 的 sca_std_mbps 列（480 步逐点值的样本 std，ddof=1，n=480）：
      RSMA 170.4637 → 170.46、SDMA 115.0139 → 115.01、NOMA 30.2982 → 30.30 Mbps；
  * 文档第十四批 §5 / 第十五批 §1 正文写的 170.29 / 114.89 / 30.27 是总体 std（ddof=0），
    与 ddof=1 列差 ×sqrt(479/480)；本图不再使用该口径，README 同步注明。
  * 注意：该 std 是 480 步（4 seed × 4 ep × 30 step）逐点值的样本 std，不是 4 个 seed
    均值之间的 std（后者为 9.90 / 9.55 / 6.69，供辨析）。

风格与 zhao_plot_los.py / zhao_plot_hybrid.py 一致：
  Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、×、→ 回退），
  axes.unicode_minus=False，白底浅灰 y 向网格，去上/右边框，300 dpi，
  PNG 2155 px 宽（7.2 in），PDF 嵌入 TrueType 字体（pdf.fonttype=42）。
  “Glyph ... missing” 警告升级为异常：缺字直接报错。

复现（在 code/ 目录，使用 <root>\\envs\\rsma_sem\\python.exe）：
    $env:PYTHONIOENCODING='utf-8'
    E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_plot_fair.py

只写 code/figs/los/fig_fair.png、fig_fair.pdf；不改 results/、不 commit。
"""
from __future__ import annotations

import csv
import json
import os
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "los")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# 主题 / 调色板
# ---------------------------------------------------------------------------
# 方案语义色（与 zhao_plot_los.py 一致；panel (b) 使用）
C_RSMA = "#B5475B"      # PSCom-RSMA+
C_NOMA = "#D89B3C"      # PSCom-NOMA
C_RSMA02 = "#3F7FAE"    # PSCom-RSMA(0.2)
C_SDMA = "#16857C"      # PSCom-SDMA
C_NONSEM = "#7F919B"    # Non-semantic-RSMA

# panel (a) 的“口径”配色（浅灰蓝 → 钢蓝 → 深青 → 紫；紫 = SCA）
C_SCALAR = "#C3CDD6"
C_MRT = "#7FA6C2"
C_WOPT = "#1F6F8B"
C_SCA = "#7B5EA7"

C_INK = "#25313A"
C_MUTED = "#6B7785"
C_GRID = "#DDE3E8"
C_SPINE = "#6F7B86"

plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 9.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 5.0,
    "axes.labelsize": 9.0,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "legend.handlelength": 1.45,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.05,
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
# 数据规格与锚点
# ---------------------------------------------------------------------------
SCHEME_SPECS = [
    # 显示名, summary.csv 的 method, prep_info.scalar_summary 的 name 前缀, summary_v2x 的 scheme
    ("PSCom-RSMA+", "rsma_wopt_plus", "PSCom-RSMA+ ", "rsma"),
    ("PSCom-RSMA(0.2)", "rsma_wopt_02", "PSCom-RSMA(0.2) ", None),
    ("PSCom-SDMA", "sdma_wopt", "PSCom-SDMA ", "sdma"),
    ("PSCom-NOMA", "noma_wopt", "PSCom-NOMA ", "noma"),
]

# 任务/文档中的两位小数锚点（Mbps）——防止误读旧 tag / 错列
ANCHORS = {
    "PSCom-RSMA+": {"scalar": 606.98, "mrt": 493.07, "wopt": 1724.58,
                    "sca": 1750.21, "sca_std": 170.46},
    "PSCom-RSMA(0.2)": {"scalar": 248.30, "mrt": 228.35, "wopt": 1735.94,
                        "sca": None, "sca_std": None},
    "PSCom-SDMA": {"scalar": 208.39, "mrt": 223.46, "wopt": 1430.24,
                   "sca": 1526.53, "sca_std": 115.01},
    "PSCom-NOMA": {"scalar": 484.77, "mrt": 410.33, "wopt": 469.74,
                   "sca": 421.04, "sca_std": 30.30},
}

# summary_v2x.csv 的 sca_std_mbps 原值（480 步逐点值样本 std，ddof=1，n=480）
SCA_STD_ANCHOR = {"rsma": 170.4636510101573, "sdma": 115.01393077493924,
                  "noma": 30.29820947085001}

# 低 SNR 探针：噪声倍数 → Σc（Mbps）。来源：第十五批文档 §2（e8 ×100），
# NonSem 等保留 lead 探针原值的细位数。
LOW_SNR_X = np.array([10.0, 30.0, 100.0, 300.0])
LOW_SNR = {
    "PSCom-RSMA+": np.array([461.0, 397.2, 325.6, 257.9]),
    "PSCom-NOMA": np.array([335.9, 272.9, 204.6, 144.5]),
    "PSCom-RSMA(0.2)": np.array([247.0, 244.3, 235.6, 215.7]),
    "PSCom-SDMA": np.array([207.7, 206.2, 201.3, 189.4]),
    "Non-semantic-RSMA": np.array([70.45, 69.56, 66.68, 60.22]),
}
# 文档表（×10⁸ bps，3 位小数），用于核对换算
LOW_SNR_DOC_E8 = {
    "PSCom-RSMA+": np.array([4.610, 3.972, 3.256, 2.579]),
    "PSCom-NOMA": np.array([3.359, 2.729, 2.046, 1.445]),
    "PSCom-RSMA(0.2)": np.array([2.470, 2.443, 2.356, 2.157]),
    "PSCom-SDMA": np.array([2.077, 2.062, 2.013, 1.894]),
    "Non-semantic-RSMA": np.array([0.705, 0.696, 0.667, 0.602]),
}

ORDER_B = ["PSCom-RSMA+", "PSCom-NOMA", "PSCom-RSMA(0.2)", "PSCom-SDMA",
           "Non-semantic-RSMA"]
STYLE_B = {
    "PSCom-RSMA+": dict(color=C_RSMA, marker="o", ms=5.2, lw=1.95, z=7),
    "PSCom-NOMA": dict(color=C_NOMA, marker="s", ms=4.9, lw=1.7, z=6),
    "PSCom-RSMA(0.2)": dict(color=C_RSMA02, marker="^", ms=4.9, lw=1.5, z=5),
    "PSCom-SDMA": dict(color=C_SDMA, marker="D", ms=4.5, lw=1.45, z=4),
    "Non-semantic-RSMA": dict(color=C_NONSEM, marker="v", ms=4.9, lw=1.3, z=3,
                              ls=(0, (4.0, 2.0))),
}


def read_csv(relpath):
    with open(os.path.join(RES, relpath), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 读取 / 核对
# ---------------------------------------------------------------------------
def load_beam_data():
    """读 zhao_beam_fair + zhao_sca_K8_v2x，逐项核对锚点，返回 panel (a) 数据。"""
    with open(os.path.join(RES, "zhao_beam_fair", "prep_info.json"), encoding="utf-8") as f:
        prep = json.load(f)
    summary = {r["method"]: r for r in read_csv("zhao_beam_fair/summary.csv")}
    sca = {r["scheme"]: r for r in read_csv("zhao_sca_K8_v2x/summary_v2x.csv")}
    cmp_rows = {(r["comparison"].split(" vs ")[0], r["comparison"].split(" vs ")[1]): r
                for r in read_csv("zhao_beam_fair/scheme_compare.csv")}

    # 协议锚点：K=8、v=50 km/h、4 评测 seed × 4 ep × 30 步 = 480 步
    assert int(prep["K"]) == 8
    assert float(prep["speed_kmh"]) == 50.0
    assert int(prep["n_steps"]) == 480
    assert int(prep["episodes"]) == 4 and int(prep["episode_len"]) == 30
    assert int(prep["n_steps"]) == int(prep["episodes"]) * int(prep["episode_len"]) * 4

    scalar_by_prefix = {s["name"]: s for s in prep["scalar_summary"]}
    data = {}
    for label, method, prefix, sca_key in SCHEME_SPECS:
        s = summary[method]
        assert int(float(s["n"])) == 480
        assert float(s["scalar_mean_mbps"]) > 0.0
        # 主表登记的标量 MRT：prep_info 的 published_env_mean_bps（env 执行口径）
        p = next(v for k, v in scalar_by_prefix.items() if k.startswith(prefix))
        scalar = float(p["published_env_mean_bps"]) / 1e6
        d = {
            "scalar": scalar,
            "scalar_direct": float(s["scalar_mean_mbps"]),
            "mrt": float(s["mrt_realized_mean_mbps"]),
            "wopt": float(s["wopt_mean_mbps"]),
            "wopt_std": float(s["wopt_std_mbps"]),
            "sca": None,
            "sca_std": None,
            "n": int(float(s["n"])),
        }
        # 直接标量式与主表登记值差 ≤0.62%（编码差），只作脚注/README
        assert abs(d["scalar"] / d["scalar_direct"] - 1.0) < 0.007
        if sca_key is not None:
            sc = sca[sca_key]
            assert int(float(sc["n"])) == 480
            d["sca"] = float(sc["sca_mean_mbps"])
            # 统一用 summary_v2x.csv 的 sca_std_mbps（480 步样本 std，ddof=1，n=480）
            d["sca_std"] = float(sc["sca_std_mbps"])
            assert abs(d["sca_std"] - SCA_STD_ANCHOR[sca_key]) < 1e-9
        # 两位小数锚点
        for field in ("scalar", "mrt", "wopt"):
            assert abs(round(d[field], 2) - ANCHORS[label][field]) < 1e-9, (label, field, d[field])
        if ANCHORS[label]["sca"] is None:
            assert d["sca"] is None
        else:
            assert abs(round(d["sca"], 2) - ANCHORS[label]["sca"]) < 1e-9, (label, d["sca"])
            assert abs(round(float(d["sca_std"]), 2) - ANCHORS[label]["sca_std"]) < 1e-9, \
                (label, d["sca_std"])
        data[label] = d

    # NOMA-SCA：480 步首解全部失败 → best-MRT 退化（mean_n_iter=0, converged=0；
    # feasible=1、cmin_ok=1 只说明退化的 MRT 解可行，不代表 SCA 求解成功）
    noma_sca = sca["noma"]
    assert float(noma_sca["sca_mean_n_iter"]) == 0.0
    assert float(noma_sca["sca_converged_rate"]) == 0.0
    assert float(noma_sca["sca_feasible_rate"]) == 1.0
    assert float(noma_sca["sca_cmin_ok_rate"]) == 1.0
    assert data["PSCom-NOMA"]["sca"] < data["PSCom-NOMA"]["wopt"]

    # SCA 仅跑了 RSMA（rho_rsmaplus=0.25）、SDMA、NOMA；
    # RSMA+ 与 RSMA(0.2) 的 rho 全 480 步都是 0.25（W-opt 实为同一固定-rho 子问题），
    # 因此图 (a) 中 RSMA(0.2) 的 SCA 位置留空（—），不重复画同一 SCA 值。
    assert set(prep["rho_stats"]["rho_rsmaplus"].keys()) == {"0.25"}
    assert set(prep["rho_stats"]["rho_rsma02"].keys()) == {"0.25"}
    assert set(prep["rho_stats"]["rho_sdma"].keys()) == {"0.25"}
    assert set(prep["rho_stats"]["rho_noma"].keys()) == {"0.25", "0.7"}
    assert prep["rho_stats"]["rho_rsmaplus"] == prep["rho_stats"]["rho_rsma02"]

    # scheme_compare.csv：W-opt 口径 RSMA+ / SDMA = 1.206×、RSMA+ / NOMA = 3.671×
    c_sdma = cmp_rows[("rsma_wopt_plus", "sdma_wopt")]
    c_noma = cmp_rows[("rsma_wopt_plus", "noma_wopt")]
    ratio_sdma = float(c_sdma["wopt_ratio_a_over_b"])
    ratio_noma = float(c_noma["wopt_ratio_a_over_b"])
    assert abs(ratio_sdma - 1.2057942452475627) < 1e-9
    assert abs(ratio_noma - 3.671314425066928) < 1e-9
    assert int(float(c_sdma["n"])) == 480 and int(float(c_noma["n"])) == 480
    # 与 summary 均值比一致
    assert abs(data["PSCom-RSMA+"]["wopt"] / data["PSCom-SDMA"]["wopt"] - ratio_sdma) < 1e-9
    assert abs(data["PSCom-RSMA+"]["wopt"] / data["PSCom-NOMA"]["wopt"] - ratio_noma) < 1e-9
    extra = {
        "ratio_wopt_rsma_over_sdma": ratio_sdma,
        "ratio_wopt_rsma_over_noma": ratio_noma,
    }
    return data, extra


def load_low_snr():
    """核对低 SNR 探针表（文档 3 位小数 e8 与 Mbps 细值一致）。"""
    assert np.allclose(LOW_SNR_X, [10.0, 30.0, 100.0, 300.0])
    for name, vals in LOW_SNR.items():
        assert vals.shape == (4,)
        assert np.all(vals > 0)
        assert np.all(np.diff(vals) < 0), name  # 每条线随噪声倍数单调下降
        diff = np.abs(vals / 100.0 - LOW_SNR_DOC_E8[name])
        assert np.all(diff <= 0.0005000001), (name, diff)
    # 关键定性锚点：RSMA+ 全程最高；100× 时 NOMA 仍略高于 SDMA 但低于 RSMA(0.2)；
    # 300× 时 NOMA < SDMA < RSMA(0.2) < RSMA+（NOMA 跌至第 4）
    assert all(LOW_SNR["PSCom-RSMA+"][i] > max(LOW_SNR[k][i] for k in LOW_SNR if k != "PSCom-RSMA+")
               for i in range(4))
    assert LOW_SNR["PSCom-NOMA"][2] > LOW_SNR["PSCom-SDMA"][2]
    assert LOW_SNR["PSCom-NOMA"][2] < LOW_SNR["PSCom-RSMA(0.2)"][2]
    order300 = sorted(LOW_SNR, key=lambda k: -LOW_SNR[k][3])
    assert order300 == ["PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-SDMA", "PSCom-NOMA",
                        "Non-semantic-RSMA"], order300
    return {
        "xs": LOW_SNR_X,
        "values": LOW_SNR,
        "derived": {
            "rsma_over_sdma_ratio": (LOW_SNR["PSCom-RSMA+"] / LOW_SNR["PSCom-SDMA"]).tolist(),
            "rsma_over_noma_ratio": (LOW_SNR["PSCom-RSMA+"] / LOW_SNR["PSCom-NOMA"]).tolist(),
        },
    }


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
    ax.tick_params(length=2.8, width=0.7, pad=2.5, labelsize=8.0)


def fmt_val(v):
    """低 SNR 端点标签：最多两位小数，去掉尾随 0。"""
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s


# ---------------------------------------------------------------------------
# (a) 分组柱状图：不同口径下的四方案 Σc
# ---------------------------------------------------------------------------
def draw_panel_a(ax, fig, data):
    labels = [s[0] for s in SCHEME_SPECS]
    x = np.arange(len(labels), dtype=float)
    bw = 0.19
    offs = {"scalar": -1.5 * bw, "mrt": -0.5 * bw, "wopt": 0.5 * bw, "sca": 1.5 * bw}
    colors = {"scalar": C_SCALAR, "mrt": C_MRT, "wopt": C_WOPT, "sca": C_SCA}
    names = {"scalar": "标量 MRT", "mrt": "真-h MRT", "wopt": "W-opt", "sca": "SCA"}

    # 柱：标量 / 真-h / W-opt 全部实心；SCA 实心（NOMA 用浅紫斜纹表示 best-MRT）
    for key in ("scalar", "mrt", "wopt"):
        vals = np.array([data[n][key] for n in labels], float)
        ax.bar(x + offs[key], vals, width=bw, color=colors[key],
               edgecolor="white", linewidth=0.65, zorder=3)

    # SCA：RSMA(0.2) 无单列值，留空并标 “—”；NOMA 首解失败 → 斜纹 best-MRT
    for i, name in enumerate(labels):
        d = data[name]
        xpos = x[i] + offs["sca"]
        if d["sca"] is None:
            ax.text(xpos, 46.0, "—", ha="center", va="bottom", fontsize=8.6,
                    color="#9AA6B0", zorder=8)
            continue
        hatched = (name == "PSCom-NOMA")
        ax.bar(xpos, d["sca"], width=bw,
               color=("#E7DDF2" if hatched else C_SCA),
               edgecolor=(C_SCA if hatched else "white"),
               linewidth=(0.85 if hatched else 0.65),
               hatch=("////" if hatched else None), zorder=3)
        ax.errorbar(xpos, d["sca"], yerr=d["sca_std"], fmt="none", ecolor=C_INK,
                    elinewidth=0.95, capsize=2.5, capthick=0.95, zorder=6)

    # 柱顶数值（旋转 90°；SCA 标在误差棒上缘之上，避免压误差棒）
    gap_pts = 4.5
    tr = mtransforms.offset_copy(ax.transData, fig=fig, x=0.0, y=gap_pts, units="points")
    for i, name in enumerate(labels):
        d = data[name]
        for key in ("scalar", "mrt", "wopt", "sca"):
            v = d[key]
            if v is None:
                continue
            if key == "sca":
                ypos = v + d["sca_std"]
                txt = f"{v:.2f}" + ("†" if name == "PSCom-NOMA" else "")
                col = C_SCA if name == "PSCom-NOMA" else C_INK
            else:
                ypos = v
                txt = f"{v:.2f}"
                col = C_INK
            ax.text(x[i] + offs[key], ypos, txt, transform=tr, rotation=90,
                    ha="center", va="bottom", fontsize=5.15, color=col,
                    fontweight="bold" if key == "sca" else "normal", zorder=9,
                    clip_on=False)

    # NOMA 的 SCA 柱是 best-MRT 退化值：在柱顶标签上方另标 “†best-MRT”
    noma_pos = 3.0 + offs["sca"]
    ax.text(noma_pos, 780.0, "†best-MRT", ha="center", va="bottom", fontsize=5.9,
            color=C_SCA, fontweight="bold", zorder=10)

    ax.set_xticks(x)
    ax.set_xticklabels(["PSCom-\nRSMA+", "PSCom-\nRSMA(0.2)", "PSCom-\nSDMA",
                        "PSCom-\nNOMA"], fontsize=7.65, linespacing=1.18)
    ax.set_xlim(-0.52, 3.62)
    ax.set_ylim(0.0, 2450.0)
    ax.yaxis.set_major_locator(MultipleLocator(500.0))
    ax.set_ylabel("语义速率和 Σc（Mbps）")
    tidy(ax, "y")

    # 图例：4 项（口径配色，面板内上缘一行）
    handles = [Patch(facecolor=colors[k], edgecolor="white", linewidth=0.5,
                     label=names[k]) for k in ("scalar", "mrt", "wopt", "sca")]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                    ncol=4, fontsize=6.75, handlelength=1.35, handletextpad=0.42,
                    columnspacing=0.95, borderaxespad=0.28, borderpad=0.3,
                    labelspacing=0.25)
    leg.set_zorder(20)

    ax.set_title("(a) V2X-LOS：不同口径下的四方案 Σc（Mbps，480 步）",
                 loc="left", fontsize=8.95, fontweight="bold", pad=4.5)


# ---------------------------------------------------------------------------
# (b) 低 SNR 探针：Σc vs 噪声倍数
# ---------------------------------------------------------------------------
def draw_panel_b(ax, low):
    xs = low["xs"]
    vals = low["values"]
    for name in ORDER_B:
        st = STYLE_B[name]
        ax.plot(xs, vals[name], color=st["color"], marker=st["marker"], ms=st["ms"],
                lw=st["lw"], ls=st.get("ls", "-"), label=name,
                markeredgecolor="white", markeredgewidth=0.55,
                solid_capstyle="round", dash_capstyle="round", zorder=st["z"])

    ax.set_xscale("log", base=10)
    ax.set_xlim(8.0, 520.0)
    ax.set_xticks([10.0, 30.0, 100.0, 300.0])
    ax.set_xticklabels(["10×", "30×", "100×", "300×"], fontsize=7.8)
    ax.minorticks_off()
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.0, 560.0)
    ax.yaxis.set_major_locator(MultipleLocator(100.0))
    ax.set_xlabel("噪声功率倍数（× 标称值，对数刻度）")
    ax.set_ylabel("语义速率和 Σc（Mbps）")
    tidy(ax, "y")

    # 300× 竖向细虚线（端点引导）
    ax.axvline(300.0, color="#C9D2D9", lw=0.75, ls=(0, (2.2, 2.2)), zorder=0.5)

    # 300× 端点数值标签（放在点右侧空白）
    for name in ORDER_B:
        st = STYLE_B[name]
        ax.text(318.0, float(vals[name][-1]), fmt_val(float(vals[name][-1])),
                ha="left", va="center", fontsize=5.75, color=st["color"],
                fontweight="bold" if name == "PSCom-RSMA+" else "normal", zorder=12)

    # 图例：面板内右上空白；标题直接点出 RSMA+ 全程最高
    leg = ax.legend(loc="upper right", fontsize=6.3, handlelength=1.9,
                    labelspacing=0.30, borderaxespad=0.35, handletextpad=0.5,
                    title="RSMA+ 全程最高", title_fontsize=6.7)
    leg.get_title().set_color(C_RSMA)
    leg.get_title().set_fontweight("bold")
    leg.set_zorder(20)

    # 突出：NOMA 100× 起低于 RSMA(0.2)；300× 跌破 SDMA，跌至第 4
    ax.annotate("NOMA 100× 起低于 RSMA(0.2)，\n300× 为 144.5 < SDMA 189.4，跌至第 4",
                xy=(300.0, 144.5), xytext=(298.0, 84.0), textcoords="data",
                ha="right", va="bottom", fontsize=5.75, color=C_INK, linespacing=1.38,
                bbox=dict(boxstyle="round,pad=0.34,rounding_size=0.45",
                          facecolor="#FBF6EC", edgecolor="#E7C98E", linewidth=0.65),
                arrowprops=dict(arrowstyle="-|>", color=C_NOMA, lw=0.85,
                                shrinkA=2.5, shrinkB=2.0,
                                connectionstyle="arc3,rad=-0.24"),
                zorder=15)

    ax.set_title("(b) 低 SNR 探针：Σc vs 噪声倍数（×10–300）",
                 loc="left", fontsize=8.95, fontweight="bold", pad=4.5)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
FOOTNOTE = ("标量 MRT=主表口径；真-h=同 h 的 MRT-realized；W-opt=4×300；"
            "SCA=式(43)/Alg.2 单起点 30 轮；†=NOMA-SCA 高 SNR 首解失败→best-MRT 退化。")
FOOTNOTE2 = "注：RSMA(0.2) 与 RSMA+ 同 ρ=0.25，SCA 未单列（—）；SCA 误差棒为 480 步（4 seed×4 ep×30）样本 std（ddof=1）。"


def main():
    warnings.filterwarnings("error", message=".*Glyph.*")
    print("[load] reading & verifying zhao_beam_fair / zhao_sca_K8_v2x ...", flush=True)
    data, extra = load_beam_data()
    low = load_low_snr()
    print("[load] verified: 4 方案 × 4 口径；SCA 均值/样本 std（ddof=1）与 CSV 锚点一致；"
          "低 SNR 探针 5 线 × 4 点与文档表一致", flush=True)
    for name in [s[0] for s in SCHEME_SPECS]:
        d = data[name]
        sca_txt = "—" if d["sca"] is None else f"{d['sca']:.2f}±{d['sca_std']:.2f}"
        print(f"  {name:16s} scalar={d['scalar']:7.2f} mrt={d['mrt']:7.2f} "
              f"wopt={d['wopt']:8.2f} sca={sca_txt}", flush=True)
    print("  W-opt ratios: RSMA+/SDMA = {:.4f}, RSMA+/NOMA = {:.4f}".format(
        extra["ratio_wopt_rsma_over_sdma"], extra["ratio_wopt_rsma_over_noma"]), flush=True)
    print("  low-SNR RSMA+/SDMA ratios:", [round(v, 3) for v in low["derived"]["rsma_over_sdma_ratio"]],
          flush=True)

    fig = plt.figure(figsize=(7.2, 4.95), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.23, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    draw_panel_a(ax_a, fig, data)
    draw_panel_b(ax_b, low)

    fig.suptitle(
        "图 5-7 波束 W 优化 / SCA 公平对照与低 SNR 探针"
        "（V2X-LOS，480 步；K=8，v=50 km/h）",
        fontsize=9.35, fontweight="bold", x=0.5, linespacing=1.35,
    )
    fig.supxlabel(FOOTNOTE + "\n" + FOOTNOTE2, fontsize=6.35, color=C_MUTED,
                  x=0.5, linespacing=1.55)

    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"fig_fair.{ext}")
        fig.savefig(p, format=ext, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("[fig] fig_fair.png / .pdf", flush=True)


if __name__ == "__main__":
    main()
