# -*- coding: utf-8 -*-
"""论文插图生成（中期版）。

只用仓库里已产出的 bench.csv，不重跑仿真，保证图与表同源。
输出到 code/figs/。同一物理量的柱图共用一套配色，便于跨图比较。

数据口径说明（与论文表格一致）：
  * methods_K8/bench.csv —— dd_methods.py 产出，四种多址 × 六种策略、逐评测种子 4 条；
  * dd_sca2/bench.csv    —— dd_sca.py --mode coupled，SCA-BCD 与四条参照线同表，
                            但这些行的 K 写成了 8.0、seed 写成种子均值 2001.5，
                            因此读入时统一按整数键处理，不按 seed 过滤；
  * sca_K*/sca_v*        —— K 与车速扫描，每表一行 SCA-BCD + 一行 Even*。

用法：
    & envs\\rsma_sem\\python.exe code\\tools\\plot_paper.py
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figs")
sys.stdout.reconfigure(encoding="utf-8")

# 中文字体：Windows 自带微软雅黑 / 黑体 / 宋体，缺哪个退哪个
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

METHOD_COLOR = {
    "RSMA-Sem": "#1f4e79",
    "RSMA-Bit": "#4e86b8",
    "NOMA-Sem": "#c0504d",
    "OMA-Sem": "#8c8c8c",
}
METHOD_HATCH = {"RSMA-Sem": "", "RSMA-Bit": "//", "NOMA-Sem": "..", "OMA-Sem": "xx"}

# SCA 与 Even* 的配色，全图统一
SCA_COLOR = "#1f4e79"
EVEN_COLOR = "#e8a33d"


def read_csv(*parts: str) -> list[dict]:
    path = os.path.join(RES, *parts)
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fnum(row: dict, key: str) -> float:
    try:
        return float(row.get(key, "") or "nan")
    except ValueError:
        return float("nan")


def mean_by(rows: list[dict], key: str, policy: str) -> float:
    """按 policy 名取均值；对不上则返回 nan，便于在图上暴露缺数据而不是静默画 0。"""
    vals = [fnum(r, key) for r in rows if r["policy"].strip() == policy]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def fig_methods() -> None:
    """图 5-1：四种多址 × 六种策略的奖励（K=8，v=50，4 个评测种子均值）。"""
    rows = read_csv("methods_K8", "bench.csv")
    methods = ["RSMA-Sem", "RSMA-Bit", "NOMA-Sem", "OMA-Sem"]
    policies = ["Random", "SNR-Greedy", "Tilted-Even", "Even", "Even@best-g", "ms_base_s0"]
    labels = ["Random", "SNR-\nGreedy", "Tilted-\nEven", "Even", "Even@\nbest-g", "DDPG\n(ours)"]

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    x = np.arange(len(policies))
    width = 0.20
    for i, m in enumerate(methods):
        sub = [r for r in rows if r["method"] == m]
        ys = [mean_by(sub, "reward", p) for p in policies]
        bars = ax.bar(
            x + (i - 1.5) * width, ys, width,
            label=m, color=METHOD_COLOR[m], hatch=METHOD_HATCH[m],
            edgecolor="black", linewidth=0.4,
        )
        # 只给 RSMA-Sem 与 NOMA-Sem 标数值，否则太挤
        if m in ("RSMA-Sem", "NOMA-Sem"):
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("奖励（无量纲）")
    # 上沿只留到 1.00 附近：Even@best-g 的 0.969 竖直标签需要约 0.02 的余量，
    # 再高会把 1.00 参考线以下的柱体压扁
    ax.set_ylim(0.65, 1.005)
    ax.axhline(1.0, color="black", lw=0.6, ls=":")
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    # 图例放在标题与坐标框之间：标题 pad 与图例锚点必须配套，否则会互相压住
    ax.set_title("K=8、车速 50 km/h：语义层 × 多址方式 × 参数策略", fontsize=10.5, pad=26)
    ax.legend(ncol=4, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False)
    fig.savefig(os.path.join(OUT, "fig5_1_methods_reward.png"))
    plt.close(fig)


def fig_seed_spread() -> None:
    """图 5-2：DDPG 三个训练种子与 Even / Even@best-g 的逐评测种子得分。"""
    rows = read_csv("methods_K8", "bench.csv")
    rsma = [r for r in rows if r["method"] == "RSMA-Sem"]
    seeds = sorted({int(round(fnum(r, "seed"))) for r in rsma})

    curves: dict[str, list[float]] = {}
    for p in ("Even", "Even@best-g"):
        curves[p] = [
            mean_by([r for r in rsma if int(round(fnum(r, "seed"))) == s], "reward", p) for s in seeds
        ]
    for tag in ("ms_base_s0", "ms_base_s1", "ms_base_s2"):
        sub = read_csv(f"{tag}_bench", "bench.csv")
        curves[tag] = [
            mean_by([r for r in sub if int(round(fnum(r, "seed"))) == s], "reward", tag) for s in seeds
        ]

    colors = {
        "Even": "#8c8c8c",
        "Even@best-g": EVEN_COLOR,
        "ms_base_s0": "#1f4e79",
        "ms_base_s1": "#4e86b8",
        "ms_base_s2": "#7fae8f",
    }
    names = {
        "Even": "Even",
        "Even@best-g": "Even@best-g",
        "ms_base_s0": "DDPG s0",
        "ms_base_s1": "DDPG s1",
        "ms_base_s2": "DDPG s2",
    }

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(seeds))
    order = ["Even", "Even@best-g", "ms_base_s0", "ms_base_s1", "ms_base_s2"]
    # 均值改用横向虚线画在末端，末端标签 = 曲线名 + 均值，
    # 否则 s0（0.922）与 Even（0.916）的均值标签会叠在同一高度上
    x_end = len(seeds) - 1
    # 依均值从高到低排好标签的纵坐标（数据坐标），间距 0.0125 保证 7 pt 字不重叠；
    # s0 与 Even 的均值只差 0.006（≈4 px），不排布会直接叠在一起。
    # 文本里写的仍是真实均值，排布只影响标签落点，不影响任何读数
    LABEL_Y = {}
    for _i, (_mu, _p) in enumerate(sorted(((float(np.mean(curves[q])), q) for q in order), reverse=True)):
        LABEL_Y[_p] = 0.995 - _i * 0.0125
    for i, p in enumerate(order):
        ys = curves[p]
        mu = float(np.mean(ys))
        ax.plot(x, ys, "o-" if p.startswith("ms") else "s--", color=colors[p],
                lw=1.3, ms=4.5, label=names[p])
        ax.plot([x_end, x_end + 0.34], [mu, mu], color=colors[p], lw=0.9, ls=":")
        ax.text(x_end + 0.40, LABEL_Y[p], f"{names[p]} μ={mu:.3f}", ha="left", va="center",
                fontsize=7.0, color=colors[p], clip_on=False)

    ax.set_xticks(x)
    ax.set_xticklabels([f"种子 {s}" for s in seeds], fontsize=8.5)
    # 右侧留出虚线 + 标签的位置
    # 右侧留出“虚线 + 约 150 px 的均值标签”的位置，xlim 必须再放宽，
    # 否则标签会被 axes 边界裁掉（clip_on=False 只解除裁剪，不解除坐标框限制）
    ax.set_xlim(-0.30, x_end + 1.55)
    ax.set_ylabel("奖励（无量纲）")
    ax.set_ylim(0.82, 1.04)
    ax.grid(ls="--", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower left", ncol=2)
    ax.set_title("DDPG 训练种子的散布 vs 参照线（K=8，4 个评测种子）", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig5_2_seed_spread.png"))
    plt.close(fig)


def fig_sca_vs_policies() -> None:
    """图 5-3：K=8 下 SCA-BCD 上界与各参照策略的奖励（dd_sca2 同表同口径）。"""
    rows = read_csv("dd_sca2", "bench.csv")
    names = []
    vals = []
    cols = []
    for pol, show, color in [
        ("Random", "Random", "#bdbdbd"),
        ("SNR-Greedy", "SNR-Greedy", "#a0a0a0"),
        ("Tilted-Even", "Tilted-Even", "#d9b382"),
        ("Even*", "Even*", EVEN_COLOR),
        ("SCA-BCD", "SCA-BCD", SCA_COLOR),
    ]:
        v = mean_by(rows, "reward", pol)
        if np.isfinite(v):
            names.append(show)
            vals.append(v)
            cols.append(color)

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bars = ax.bar(np.arange(len(names)), vals, 0.62, color=cols, edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("奖励（无量纲）")
    ax.set_ylim(0.70, max(vals) * 1.08)
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title("K=8、v=50：SCA-BCD 上界与四条参照线（同表、同 4 个评测种子）", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig5_3_sca_vs_policies.png"))
    plt.close(fig)


def fig_scan() -> None:
    """图 5-4：K 与车速扫描下的 reward 与 s_se_net（SCA-BCD vs Even*）。"""
    ks = [(3, "sca_K3"), (5, "sca_K5"), (8, "dd_sca2"), (12, "sca_K12")]
    vs = [(20, "sca_v20"), (50, "dd_sca2"), (80, "sca_v80"), (100, "sca_v100")]

    def one(dirname: str, pol: str, key: str) -> float:
        return mean_by(read_csv(dirname, "bench.csv"), key, pol)

    ks_list = [k for k, _ in ks]
    vs_list = [v for v, _ in vs]
    r_sca_k = [one(d, "SCA-BCD", "reward") for _, d in ks]
    r_even_k = [one(d, "Even*", "reward") for _, d in ks]
    r_sca_v = [one(d, "SCA-BCD", "reward") for _, d in vs]
    r_even_v = [one(d, "Even*", "reward") for _, d in vs]
    s_sca_k = [one(d, "SCA-BCD", "s_se_net") for _, d in ks]
    s_even_k = [one(d, "Even*", "s_se_net") for _, d in ks]
    s_sca_v = [one(d, "SCA-BCD", "s_se_net") for _, d in vs]
    s_even_v = [one(d, "Even*", "s_se_net") for _, d in vs]

    sse_label = "S-SE / (语义单元/(时隙·Hz))"
    # S-SE 量级上万、跨 K 差 3 倍，线性坐标会把 (c)(d) 压扁 ⇒ 这两块用对数纵轴
    panels = [
        ("用户数 K", "奖励", "(a) 奖励随用户数变化", False),
        ("车速 / (km/h)", "奖励", "(b) 奖励随车速变化", False),
        ("用户数 K", sse_label, "(c) 语义谱效率随用户数变化", True),
        ("车速 / (km/h)", sse_label, "(d) 语义谱效率随车速变化", True),
    ]
    data = [
        (ks_list, r_sca_k, r_even_k),
        (vs_list, r_sca_v, r_even_v),
        (ks_list, s_sca_k, s_even_k),
        (vs_list, s_sca_v, s_even_v),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    for ax, (xlabel, ylabel, title, is_sse), (xs, y_sca, y_even) in zip(
        axes.flat, panels, data
    ):
        ax.plot(xs, y_sca, "o-", color=SCA_COLOR, label="SCA-BCD", lw=1.6, ms=5)
        ax.plot(xs, y_even, "s--", color=EVEN_COLOR, label="Even*", lw=1.4, ms=5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(xs)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, frameon=False, loc="lower left" if not is_sse else "upper left")
        if is_sse:
            ax.set_yscale("log")
            # 对数轴留 25% 上下余量给标注，否则端点标签会压到图例或跑出坐标框
            lo = min(y_sca + y_even) * 0.62
            hi = max(y_sca + y_even) * 1.35
            ax.set_ylim(lo, hi)
            # 自动对数刻度会出现 2×10^3 这类难读的档位，直接给 10/15/20/30/…/50k 的固定档
            ticks = [t for t in (10000, 15000, 20000, 30000, 40000, 50000, 80000)
                     if lo <= t <= hi]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _p: f"{v / 1000:g}k"))
            ax.yaxis.set_minor_locator(mtick.NullLocator())
            ax.yaxis.set_minor_formatter(mtick.NullFormatter())
            # 标注单位用 k，SCA 点标在右上方、Even* 标在正下方，避免两条曲线靠近时互相压住
            for xx, yy in zip(xs, y_sca):
                if xx == xs[0]:
                    # 曲线左端的 SCA 点夹在两条线之间，标签放左侧与点齐平（纵轴刻度最上到 50k，不会撞）
                    ax.annotate(f"{yy / 1000:.1f}k", (xx, yy), textcoords="offset points",
                                xytext=(-24, 0), ha="right", va="center",
                                fontsize=6.6, color=SCA_COLOR)
                else:
                    ax.annotate(f"{yy / 1000:.1f}k", (xx, yy), textcoords="offset points",
                                xytext=(0, 8) if yy > y_even[xs.index(xx)] else (0, -15),
                                ha="center", va="baseline", fontsize=6.6, color=SCA_COLOR)
            for xx, yy in zip(xs, y_even):
                ax.annotate(f"{yy / 1000:.1f}k", (xx, yy), textcoords="offset points",
                            xytext=(0, -15) if yy > y_sca[xs.index(xx)] else (0, 8),
                            ha="center", va="baseline", fontsize=6.6, color="#a56a17")
            ax.grid(ls="--", lw=0.4, alpha=0.45, which="major")
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        else:
            ax.set_ylim(min(y_sca + y_even) - 0.10, max(y_sca + y_even) + 0.09)
            for xx, yy in zip(xs, y_sca):
                ax.annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=6.8, color=SCA_COLOR)
            for xx, yy in zip(xs, y_even):
                ax.annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points",
                            xytext=(0, -12), ha="center", fontsize=6.8, color="#a56a17")
            ax.grid(ls="--", lw=0.4, alpha=0.45)

    fig.suptitle("负载（K）与车速（v）扫描：SCA-BCD 相对 Even* 的增益", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, "fig5_4_scan.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for fn in (fig_methods, fig_seed_spread, fig_sca_vs_policies, fig_scan):
        fn()
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".png"):
            print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
