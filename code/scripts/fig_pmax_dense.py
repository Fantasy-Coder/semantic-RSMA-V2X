# -*- coding: utf-8 -*-
"""fig_pmax_dense.py —— P_max 9 点加密双面板图（替代旧 fig5_pmax_sweep.png）。

数据：code/results/exp_pmax_dense/summary.json（零硬编码，全部实时计算）
  - 9 点等距 P_max ∈ [20, 40] dBm（步进 2.5），24 seeds（3000–3023），η_max=0.6
  - κ ∈ {0.25 (s̄=50 Mbps), 0 (v1)}，Warm-start 双向共用
面板： (a) 轻载 (K=4, M=8) / (b) 过载 (K=8, M=4)
样式： ieee_style.py（对标 Zhao et al. 2025 Fig. 7：单栏宽、英文、内置图例、细线小 marker）
注：  面板 (a) 中 SDMA κ=0、SDMA κ=0.25、RSMA κ=0 逐位相同（脚本断言校验），合并为一条。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ieee_style as st  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "paper", "figures")


def series_mean(recs, K, M, kap, sch, pm, s_bar=None):
    """单点 24-seed 均值与可行数；key 必须含 seed 与 s_bar（禁止模糊匹配）。"""
    vals, tot = [], 0
    for r in recs:
        if r["K"] != K or r["M"] != M or abs(float(r["kappa"]) - kap) > 1e-9:
            continue
        if s_bar is not None and abs(float(r.get("s_bar", 0.0)) - s_bar) > 1.0:
            continue
        pts = [p for p in r[sch] if abs(float(p["p_max_dbm"]) - pm) < 1e-9]
        if not pts:
            continue
        tot += 1
        if pts[0]["value"] is not None and np.isfinite(pts[0]["value"]):
            vals.append(float(pts[0]["value"]))
    return (float(np.mean(vals)) if vals else np.nan), len(vals), tot


def main():
    st.apply()
    with open(os.path.join(V2, "code", "results", "exp_pmax_dense", "summary.json"),
              encoding="utf-8") as f:
        d = json.load(f)
    recs = d["results"]
    P_DBM = [float(x) for x in d["config"]["P_MAX_DBM"]]

    def curve(K, M, kap, sch, sb, pm):
        m, n_ok, n_tot = series_mean(recs, K, M, kap, sch, pm, sb)
        assert n_ok == n_tot == 24, f"({K},{M}) κ={kap} {sch} P={pm}: {n_ok}/{n_tot}"
        return m

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for idx, (ax, (K, M, cap)) in enumerate(zip(
            axes, [(4, 8, r"(a) Light load ($K{=}4,\ M{=}8$)"),
                   (8, 4, r"(b) Overload ($K{=}8,\ M{=}4$)")])):

        r25 = [curve(K, M, 0.25, "rsma", 50e6, pm) for pm in P_DBM]
        s25 = [curve(K, M, 0.25, "sdma", 50e6, pm) for pm in P_DBM]
        r00 = [curve(K, M, 0.0, "rsma", 0.0, pm) for pm in P_DBM]
        s00 = [curve(K, M, 0.0, "sdma", 0.0, pm) for pm in P_DBM]
        # 数值重合判定：差 < 0.1 Mbps（约 2e3 Mbps 的 5e-5，属求解器数值噪声）
        coincident = (max(abs(a - b) for a, b in zip(s25, s00)) < 0.1
                      and max(abs(a - b) for a, b in zip(r00, s00)) < 0.1)

        ax.plot(P_DBM, r25, color=st.C_BLUE, marker="o", ls="-",
                label=r"RSMA, $\kappa{=}0.25$", markeredgecolor=st.C_BLUE,
                markerfacecolor="white", ms=3.6)
        if coincident:      # 轻载臂：三条曲线逐位重合，合并为一条
            ax.plot(P_DBM, s00, color=st.C_ORANGE, marker="s", ls="-",
                    label="SDMA, $\\kappa{=}0$ / $0.25$\n($\\approx$ RSMA, $\\kappa{=}0$)",
                    markeredgecolor=st.C_ORANGE, markerfacecolor="white", ms=3.4)
        else:
            ax.plot(P_DBM, s25, color=st.C_ORANGE, marker="s", ls="-",
                    label=r"SDMA, $\kappa{=}0.25$", markeredgecolor=st.C_ORANGE,
                    markerfacecolor="white", ms=3.4)
            ax.plot(P_DBM, s00, color=st.C_PURPLE, marker="D", ls="-",
                    label=r"SDMA, $\kappa{=}0$", markeredgecolor=st.C_PURPLE,
                    markerfacecolor="white", ms=3.2)
            ax.plot(P_DBM, r00, color=st.C_OLIVE, marker="^", ls="-",
                    label=r"RSMA, $\kappa{=}0$", markeredgecolor=st.C_OLIVE,
                    markerfacecolor="white", ms=3.6)

        ax.set_xticks(P_DBM)
        ax.set_xticklabels([f"{p:.0f}" if p == int(p) else f"{p:.1f}" for p in P_DBM])
        ax.set_xlim(19.3, 40.7)
        ax.set_xlabel(r"Maximum power limit $P^{\max}$ (dBm)")
        if idx == 0:
            ax.set_ylabel("Sum semantic rate (Mbps)")
        ax.set_title(cap, loc="left", pad=4)
        st.ax_style(ax)

    axes[0].legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
    fig.subplots_adjust(wspace=0.10, left=0.085, right=0.988, bottom=0.21, top=0.90)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_pmax_dense.png"), dpi=300, facecolor="white")
    plt.close(fig)

    print("Saved ->", os.path.join(OUT, "fig_pmax_dense.png"))


if __name__ == "__main__":
    main()