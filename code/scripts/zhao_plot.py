# -*- coding: utf-8 -*-
"""zhao_plot.py —— 从真实结果 CSV 生成论文插图（每张图的数据都可追溯到 results/）。

输出到 code/figs/zhao/：
  fig1_learning.png    DDPG 24k 训练曲线（4 seed 的 sum_c 与 c_min_ok）
  fig2_main.png        K=8 主表（sum_c 与 c_min_ok）
  fig3_k_sweep.png     K 扫描（Ref+/Random/Even/Ref）
  fig4_w_opt.png       W 优化 vs MRT（480 步全协议）
  fig5_sensitivity.png p0 / c_min 敏感性
  fig6_mask_tradeoff.png 掩码：质量–速率权衡
"""
from __future__ import annotations

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RES = os.path.join(CODE, "results")
OUT = os.path.join(CODE, "figs", "zhao")
os.makedirs(OUT, exist_ok=True)

# 中文字体（Windows 自带 SimHei / Microsoft YaHei）
for f in ("Microsoft YaHei", "SimHei", "SimSun"):
    if f in {x.name for x in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

C_MAIN = "#1f4e79"
C_REF = "#c0504d"
C_EVEN = "#8c8c8c"
C_DP = "#2e8b57"


def rcsv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x)


def smooth(y, w=8):
    y = np.asarray(y, dtype=float)
    if len(y) < 2 * w:
        return y
    # 边缘复制（mode='nearest'）避免卷积零填充在序列两端造出假跌崖
    try:
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(y, size=w, mode="nearest")
    except Exception:
        k = np.ones(w) / w
        ypad = np.concatenate([np.full(w, y[0]), y, np.full(w, y[-1])])
        return np.convolve(ypad, k, mode="same")[w:-w]


# ----------------------------------------------------------------------
# 图 1：学习曲线
# ----------------------------------------------------------------------
def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    tags = [f"zhao_ddpg_M24_s{s}" for s in range(4)]
    all_sc = []
    for s, tag in enumerate(tags):
        rows = rcsv(os.path.join(RES, tag, "train_curve.csv"))
        step = np.array([fnum(r["step"]) for r in rows]) / 1e3
        sc = np.array([fnum(r["sum_c"]) for r in rows]) / 1e7
        ck = np.array([fnum(r["c_min_ok"]) for r in rows])
        axes[0].plot(step, smooth(sc), color=C_MAIN, alpha=0.35, lw=1.2)
        axes[1].plot(step, smooth(ck), color=C_MAIN, alpha=0.35, lw=1.2)
        all_sc.append(sc[-1])
    # 均值（逐 episode 对齐：4 条曲线步数相同）
    m = np.mean([[fnum(r["sum_c"]) for r in rcsv(os.path.join(RES, t, "train_curve.csv"))]
                 for t in tags], axis=0) / 1e7
    mc = np.mean([[fnum(r["c_min_ok"]) for r in rcsv(os.path.join(RES, t, "train_curve.csv"))]
                  for t in tags], axis=0)
    step = np.arange(len(m)) * 30 / 1e3
    axes[0].plot(step, smooth(m), color=C_MAIN, lw=2.0, label="4 seed 均值")
    axes[1].plot(step, smooth(mc), color=C_MAIN, lw=2.0, label="4 seed 均值")
    axes[0].axhline(5.702, color=C_REF, ls="--", lw=1.2, label="Zhao-Ref+ (5.702e7)")
    axes[0].axhline(2.516, color=C_EVEN, ls=":", lw=1.2, label="Even (2.516e7)")
    axes[0].set_xlabel("训练步数 (×10³)")
    axes[0].set_ylabel("Σc_k (×10⁷ bps)")
    axes[0].set_title("(a) Σc_k 随训练步数")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("训练步数 (×10³)")
    axes[1].set_ylabel("c_min 满足率")
    axes[1].set_title("(b) c_min 满足率")
    axes[1].set_ylim(0.4, 1.02)
    axes[1].grid(alpha=0.3)
    fig.suptitle("DDPG（Zhao 口径，4 个训练 seed，24k 步；细线=单 seed，粗线=均值）", fontsize=10)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_learning.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("[fig]", p)


# ----------------------------------------------------------------------
# 图 2：主表
# ----------------------------------------------------------------------
def _bench_means(tag, policy):
    rows = rcsv(os.path.join(RES, tag, "bench.csv"))
    r = [x for x in rows if x["policy"] == policy]
    return (np.mean([fnum(x["sum_c_mean"]) for x in r]),
            np.mean([fnum(x["c_min_ok_rate"]) for x in r]))


def fig2():
    # 无 repair 主表（bench K8_M）+ DDPG 4-seed 均值 + repair 结果
    b = {p: _bench_means("zhao_bench_K8_M", p) for p in
         ("Even", "Zhao-Ref", "Random", "Zhao-Ref+")}
    def ddpg(tag_prefix, n=4):
        sc, ck = [], []
        for s in range(n):
            tag = f"{tag_prefix}{s}" if tag_prefix.endswith("_s") else f"{tag_prefix}{s}"
            r = rcsv(os.path.join(RES, tag, "eval_quick.csv"))
            d = [x for x in r if x["policy"] == "DDPG"][0]
            sc.append(fnum(d["sum_c_mean"]) / 1e7)
            ck.append(fnum(d["c_min_ok_rate"]))
        return np.array(sc), np.array(ck)
    sc12, ck12 = ddpg("zhao_ddpg_M_s")
    sc24, ck24 = ddpg("zhao_ddpg_M24_s")
    scr, ckr = ddpg("zhao_ddpg_MR_s")
    labels = ["Even", "Zhao-Ref\n(Alg.1)", "Random", "DDPG\n12k", "DDPG\n24k",
              "Zhao-Ref+"]
    sc = [b["Even"][0] / 1e7, b["Zhao-Ref"][0] / 1e7, b["Random"][0] / 1e7,
          sc12.mean(), sc24.mean(), b["Zhao-Ref+"][0] / 1e7]
    err = [0, 0, 0, sc12.std(ddof=1), sc24.std(ddof=1), 0]
    ck = [b["Even"][1], b["Zhao-Ref"][1], b["Random"][1],
          ck12.mean(), ck24.mean(), b["Zhao-Ref+"][1]]
    errc = [0, 0, 0, ck12.std(ddof=1), ck24.std(ddof=1), 0]
    colors = [C_EVEN, "#a0a0a0", "#b0b0b0", "#4e86b8", "#2a6fb0", C_REF]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].bar(x, sc, yerr=err, color=colors, capsize=3)
    for i, v in enumerate(sc):
        axes[0].text(i, v + err[i] + 0.12, f"{v:.2f}", ha="center", fontsize=7)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("Σc_k (×10⁷ bps)")
    axes[0].set_title("(a) 语义速率和（K=8，4 seed×4 episode）")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, ck, yerr=errc, color=colors, capsize=3)
    for i, v in enumerate(ck):
        axes[1].text(i, v + errc[i] + 0.015, f"{v:.3f}", ha="center", fontsize=7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("c_min 满足率")
    axes[1].set_title("(b) 约束 (12e) 满足率")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_main.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


# ----------------------------------------------------------------------
# 图 3：K 扫描
# ----------------------------------------------------------------------
def fig3():
    Ks = [4, 8, 12]
    tags = {4: "zhao_bench_K4_M", 8: "zhao_bench_K8_M", 12: "zhao_bench_K12_M"}
    pols = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
    styles = {"Zhao-Ref+": (C_REF, "o"), "Random": ("#b07aa1", "s"),
              "Even": (C_EVEN, "^"), "Zhao-Ref": ("#7f7f7f", "d")}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for pol in pols:
        vals, cks = [], []
        for k in Ks:
            rows = rcsv(os.path.join(RES, tags[k], "bench.csv"))
            r = [x for x in rows if x["policy"] == pol][0]
            vals.append(fnum(r["sum_c_mean"]) / 1e7)
            cks.append(fnum(r["c_min_ok_rate"]))
        c, mk = styles[pol]
        axes[0].plot(Ks, vals, marker=mk, color=c, label=pol, lw=1.6)
        axes[1].plot(Ks, cks, marker=mk, color=c, label=pol, lw=1.6)
    axes[0].set_xticks(Ks); axes[0].set_xlabel("用户数 K")
    axes[0].set_ylabel("Σc_k (×10⁷ bps)")
    axes[0].set_title("(a) Σc_k vs K")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].set_xticks(Ks); axes[1].set_xlabel("用户数 K")
    axes[1].set_ylabel("c_min 满足率")
    axes[1].set_title("(b) c_min 满足率 vs K")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_k_sweep.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


# ----------------------------------------------------------------------
# 图 4：W 优化（480 步全协议）
# ----------------------------------------------------------------------
def fig4():
    rows = rcsv(os.path.join(RES, "zhao_beam_K8_full", "bench.csv"))
    mrt = np.array([fnum(r["sum_c_mrt_legacy_bps"]) for r in rows]) / 1e6
    wop = np.array([fnum(r["sum_c_wopt_bps"]) for r in rows]) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar([0, 1], [mrt.mean(), wop.mean()],
                yerr=[mrt.std(ddof=1), wop.std(ddof=1)],
                color=[C_EVEN, C_DP], capsize=4)
    for i, (v, sd) in enumerate([(mrt.mean(), mrt.std(ddof=1)),
                                 (wop.mean(), wop.std(ddof=1))]):
        axes[0].text(i, v + sd + 10, f"{v:.1f}", ha="center", fontsize=9)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["MRT 等功率", "W 数值优化"])
    axes[0].set_ylabel("Σc_k (Mbps)")
    axes[0].set_title("(a) W 优化 vs MRT（480 步全协议）")
    axes[0].grid(axis="y", alpha=0.3)
    gain = wop - mrt
    axes[1].hist(gain, bins=30, color=C_DP, alpha=0.85)
    axes[1].axvline(gain.mean(), color=C_REF, ls="--", lw=1.3,
                    label=f"均值 +{gain.mean():.1f} Mbps")
    axes[1].set_xlabel("W-opt − MRT（Mbps，逐 step）")
    axes[1].set_ylabel("步数")
    axes[1].set_title(f"(b) 配对差分布（{int((gain>0).sum())}/{len(gain)} 步提升）")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_w_opt.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


# ----------------------------------------------------------------------
# 图 5：敏感性
# ----------------------------------------------------------------------
def fig5():
    p0s = ["0.002", "0.005", "0.01", "0.02"]
    cmins = ["100000", "200000", "400000", "800000"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for pol, col in (("Zhao-Ref+", C_REF), ("Random", "#b07aa1"), ("Even", C_EVEN)):
        v = []
        for p0 in p0s:
            rows = rcsv(os.path.join(RES, f"zhao_sens_p0_{p0}", "bench.csv"))
            r = [x for x in rows if x["policy"] == pol][0]
            v.append(fnum(r["sum_c_mean"]) / 1e7)
        axes[0].plot([fnum(x) for x in p0s], v, marker="o", color=col, label=pol)
    axes[0].set_xscale("log"); axes[0].set_xlabel("p0 (W)")
    axes[0].set_ylabel("Σc_k (×10⁷ bps)")
    axes[0].set_title("(a) p0 敏感性（repair 开）")
    axes[0].set_xticks([0.002, 0.005, 0.01, 0.02])
    axes[0].set_xticklabels(["0.002", "0.005", "0.01", "0.02"])
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    for pol, col in (("Zhao-Ref+", C_REF), ("Random", "#b07aa1"), ("Even", C_EVEN)):
        v = []
        for c in cmins:
            rows = rcsv(os.path.join(RES, f"zhao_sens_cmin_{c}", "bench.csv"))
            r = [x for x in rows if x["policy"] == pol][0]
            v.append(fnum(r["c_min_ok_rate"]))
        axes[1].plot([fnum(x) / 1e5 for x in cmins], v, marker="o", color=col, label=pol)
    axes[1].set_xscale("log"); axes[1].set_xlabel("c_min (×10⁵ bps)")
    axes[1].set_ylabel("c_min 满足率")
    axes[1].set_title("(b) c_min 敏感性（repair 开）")
    axes[1].set_xticks([1, 2, 4, 8])
    axes[1].set_xticklabels(["1", "2", "4", "8"])
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    axes[0].minorticks_off(); axes[1].minorticks_off()
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_sensitivity.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


# ----------------------------------------------------------------------
# 图 6：掩码质量-速率权衡
# ----------------------------------------------------------------------
def fig6():
    rows = rcsv(os.path.join(RES, "zhao_mask_K8", "bench.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = {"B0 Even (no mask)": "B0 无掩码",
              "B1 Fixed theta=0.40": "B1 θ=0.40", "B1 Fixed theta=0.55": "B1 θ=0.55",
              "B1 Fixed theta=0.65": "B1 θ=0.65", "B2 R-SNR": "B2 R-SNR"}
    for r in rows:
        nm = r["policy"]
        lab = labels.get(nm, nm)
        x = fnum(r["sum_c_mean"]) / 1e7
        y = fnum(r["Q_mean"])
        axes[0].scatter([x], [y], s=40, color=C_MAIN)
        axes[0].annotate(lab, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
        axes[1].scatter([fnum(r["c_min_ok_rate"])], [fnum(r["Q_ok_user_rate"])],
                        s=40, color=C_REF)
        axes[1].annotate(lab, (fnum(r["c_min_ok_rate"]), fnum(r["Q_ok_user_rate"])),
                         textcoords="offset points", xytext=(4, 4), fontsize=7)
    axes[0].set_xlabel("Σc_k (×10⁷ bps)")
    axes[0].set_ylabel("mean Q（语义质量代理）")
    axes[0].set_title("(a) 质量–速率权衡")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("c_min 满足率")
    axes[1].set_ylabel("Q_ok_user（逐用户质量达标率）")
    axes[1].set_title("(b) 质量达标 vs 速率约束")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig6_mask_tradeoff.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


def fig7():
    """c_min 投影前后对比（Ref+ / DDPG-24k）。数值来自 docs/结果-Zhao-第五批。"""
    groups = ["Zhao-Ref+", "DDPG-24k"]
    sc_no = np.array([5.702, 5.669]); sc_rep = np.array([5.702, 5.920])
    err_no = np.array([0.0, 0.240]); err_rep = np.array([0.0, 0.191])
    ck_no = np.array([0.815, 0.880]); ck_rep = np.array([1.000, 0.994])
    x = np.arange(len(groups)); w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    axes[0].bar(x - w / 2, sc_no, w, yerr=err_no, color="#9ecae1", capsize=3, label="无投影")
    axes[0].bar(x + w / 2, sc_rep, w, yerr=err_rep, color=C_DP, capsize=3, label="+c_min 投影")
    for i in range(2):
        axes[0].text(x[i] - w / 2, sc_no[i] + err_no[i] + 0.08, f"{sc_no[i]:.3f}", ha="center", fontsize=7)
        axes[0].text(x[i] + w / 2, sc_rep[i] + err_rep[i] + 0.08, f"{sc_rep[i]:.3f}", ha="center", fontsize=7)
    axes[0].set_xticks(x); axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("Σc_k (×10⁷ bps)"); axes[0].set_ylim(0, 7.2)
    axes[0].set_title("(a) Σc_k：投影前后")
    axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x - w / 2, ck_no, w, color="#9ecae1", label="无投影")
    axes[1].bar(x + w / 2, ck_rep, w, color=C_DP, label="+c_min 投影")
    for i in range(2):
        axes[1].text(x[i] - w / 2, ck_no[i] + 0.015, f"{ck_no[i]:.3f}", ha="center", fontsize=7)
        axes[1].text(x[i] + w / 2, ck_rep[i] + 0.015, f"{ck_rep[i]:.3f}", ha="center", fontsize=7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(groups)
    axes[1].set_ylim(0, 1.12); axes[1].set_ylabel("c_min 满足率")
    axes[1].set_title("(b) 约束 (12e) 满足率")
    axes[1].legend(fontsize=7); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig7_repair.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print("done →", OUT)
