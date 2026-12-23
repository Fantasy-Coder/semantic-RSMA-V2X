# -*- coding: utf-8 -*-
"""make_figures.py —— 从 runs/<tag>/train_log.csv 与 results/eval_<tag>.json 出图。

产物（全在 drl/figures/ 内，与 v2的 paper/figures 完全隔离）：
    train_curve_<tag>.png     训练曲线（reward / 可行率 / val sum_c / KL）
    eval_<tag>_scatter.png     逐 seed DRL+SCA vs E1 散点（y=x 参考线）
    eval_<tag>_bars.png       四方法均值 ± 95% CI 柱状图
图内文字用英文（避免中文字体问题），文件名/说明见 README。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_train_log(run_dir):
    path = os.path.join(run_dir, "train_log.csv")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def fig_train_curve(tag, run_dir, out_dir):
    rows = load_train_log(run_dir)
    if not rows:
        print(f"[figs] 未找到 {run_dir}/train_log.csv，跳过训练曲线")
        return
    it = np.array([int(r["iter"]) for r in rows])
    rew = np.array([float(r["mean_rew"]) for r in rows])
    feas = np.array([float(r["feas_rate"]) for r in rows])
    val_it = [int(r["iter"]) for r in rows if r.get("val_rew") not in ("nan", "")]
    val_sc = [
        float(r["val_sum_c_mbps"])
        for r in rows
        if r.get("val_sum_c_mbps") not in ("nan", "")
    ]
    kl = np.array([float(r["approx_kl"]) for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax = axes[0][0]
    ax.plot(it, rew, lw=1.2, color="tab:blue", label="train mean reward")
    if val_it:
        ax.plot(
            val_it,
            [float(r["val_rew"]) for r in rows if r.get("val_rew") not in ("nan", "")],
            "o-",
            ms=3,
            lw=1.0,
            color="tab:red",
            label="val reward (det.)",
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("reward (Mbps/1000)")
    ax.set_title("Hierarchical PPO reward")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(it, feas, lw=1.2, color="tab:green")
    ax.set_xlabel("iteration")
    ax.set_ylabel("feasibility rate (train)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Feasibility rate")
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    if val_it:
        ax.plot(val_it, val_sc, "o-", ms=3, lw=1.0, color="tab:purple")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("val sum_c (Mbps, deterministic)")
    ax.set_title("Validation sum semantic rate")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(it, kl, lw=1.0, color="tab:orange")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("approx KL")
    ax.set_title("Approx KL (early stop guard)")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Hierarchical dual-agent PPO training — cell {tag}", fontsize=12)
    fig.tight_layout()
    out = os.path.join(out_dir, f"train_curve_{tag}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figs] wrote {out}")


def fig_eval(tag, out_dir, suffix=""):
    path = os.path.join(_DRL, "results", f"eval_{tag}{suffix}.json")
    if not os.path.exists(path):
        print(f"[figs] 未找到 {path}，跳过评估图")
        return
    with open(path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    rows = rep["rows"]

    # ---- 散点：DRL+SCA vs E1 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    pts = [
        (r["E1"], r["DRL_SCA"])
        for r in rows
        if r["E1"] is not None and r["DRL_SCA"] is not None
    ]
    pts_raw = [
        (r["E1"], r["DRL_raw"])
        for r in rows
        if r["E1"] is not None and r["DRL_raw_feas"]
    ]
    if pts:
        x, y = zip(*pts)
        ax.scatter(
            x, y, s=42, zorder=3, color="tab:blue", label="DRL+SCA (single start)"
        )
    if pts_raw:
        xr, yr = zip(*pts_raw)
        ax.scatter(
            xr,
            yr,
            s=26,
            zorder=3,
            color="tab:cyan",
            marker="^",
            label="DRL raw (feasible seeds)",
        )
    e1_vals = [r["E1"] for r in rows if r["E1"] is not None]
    if not e1_vals:
        print("[figs] E1 全为 None，跳过散点坐标")
        lo, hi = 0.0, 1.0
    else:
        lo = min(e1_vals) * 0.9
        hi = max(e1_vals) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x (expert E1)")
    ax.plot([lo, hi], [lo * 0.95, hi * 0.95], "r:", lw=1, label="y = 0.95x (gate)")
    ax.set_xlabel("E1 multi-start SCA expert (Mbps)")
    ax.set_ylabel("DRL (Mbps)")
    ax.set_title("Per-seed comparison (24 seeds, 3000-3023)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- 柱状：方法均值 ± CI ----
    ax = axes[1]
    keys = ["E1", "E1_single", "E2", "DRL_raw", "DRL_SCA"]
    labels = [
        "E1\n(SCA expert,\n12 starts)",
        "E1_single\n(fixed 1 start)",
        "E2\n(raw starts)",
        "DRL raw",
        "DRL+SCA",
    ]
    means, los, his = [], [], []
    for k in keys:
        s = rep["stats"][k]
        means.append(s["mean"] if s["mean"] is not None else 0.0)
        los.append(s["mean"] - s["ci"][0] if s["mean"] is not None else 0.0)
        his.append(s["ci"][1] - s["mean"] if s["mean"] is not None else 0.0)
    xs = np.arange(len(keys))
    ax.bar(
        xs,
        means,
        yerr=[los, his],
        capsize=4,
        color=["tab:gray", "tab:brown", "tab:olive", "tab:cyan", "tab:blue"],
        alpha=0.85,
    )
    for i, k in enumerate(keys):
        fr = rep["feas_rate"].get(k)
        if fr is not None:
            ax.text(
                xs[i],
                8,
                f"feas\n{fr * 100:.0f}%",
                ha="center",
                fontsize=8,
                color="white",
                fontweight="bold",
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("sum semantic rate (Mbps)")
    ax.set_title(f"Means ± bootstrap 95% CI — {rep.get('verdict', '')[:38]}")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"DRL vs SCA expert — cell {tag} (iter {rep.get('iter')})", fontsize=12
    )
    fig.tight_layout()
    out = os.path.join(out_dir, f"eval_{tag}{suffix}_compare.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figs] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--run", default=None, help="runs/ 下目录名（默认同 tag）")
    ap.add_argument(
        "--eval-suffix",
        default="",
        help="对应 eval_<tag><suffix>.json（如 _n3 / _holdout）",
    )
    ap.add_argument(
        "--curve-tag",
        default=None,
        help="训练曲线文件名 tag（默认同 --tag；用于曲线名与评估名解耦）",
    )
    args = ap.parse_args()
    out_dir = os.path.join(_DRL, "figures")
    os.makedirs(out_dir, exist_ok=True)
    run_dir = os.path.join(_DRL, "runs", args.run or args.tag)
    if not args.eval_suffix:
        fig_train_curve(args.curve_tag or args.tag, run_dir, out_dir)
    fig_eval(args.tag, out_dir, args.eval_suffix)


if __name__ == "__main__":
    main()
