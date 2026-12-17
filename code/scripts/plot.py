"""
  plot.py —— 论文图表绘制（读 CSV 产 PNG，300 dpi）
---------------------------------------------------------------------
  三个入口（可组合，一次画一张）：
      # 1) PPO 收敛曲线（训练历史）
      python scripts/plot.py --curve results/ppo_K8_s0/train_curve.csv \
          --out figs/convergence.png

      # 2) 方法对比（evaluate.py 产出的 eval.csv）
      python scripts/plot.py --eval results/eval_K8/eval.csv \
          --out figs/methods.png

      # 3) N0 标定回顾（d6_calibration.csv，附录图）
      python scripts/plot.py --d6 results/d6_calibration.csv \
          --out figs/calibration.png

  约定：
      · 不用 pandas，轻量 csv.DictReader；
      · 中文用 Microsoft YaHei（Windows 自带），论文图标签中文+英文单位；
      · 所有图统一风格：网格、无顶右边框、颜色与各脚本一致。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 四方法的统一配色（全文一致，便于跨图对照）
METHOD_COLOR = {
    "RSMA-Sem": "#d62728", "RSMA-Bit": "#ff9896",
    "NOMA-Sem": "#1f77b4", "OMA-Sem": "#7f7f7f",
}
METHOD_LS = {"RSMA-Sem": "-", "RSMA-Bit": "--", "NOMA-Sem": "-.", "OMA-Sem": ":"}


def read_csv(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    """滑动平均（k=1 退化原值），用于收敛曲线降噪。"""
    if k <= 1 or len(x) < k:
        return x
    ker = np.ones(k) / k
    return np.convolve(x, ker, mode="valid")


def plot_curve(csv_path: str, out: str) -> None:
    """PPO 学习曲线：episode 回报（平滑）+ 违约率副轴。"""
    rows = read_csv(csv_path)
    step = np.array([_f(r, "step") for r in rows])
    ep_ret = np.array([_f(r, "ep_ret") for r in rows])
    viol = np.array([_f(r, "violation") for r in rows])

    k = max(1, len(ep_ret) // 20)
    sm = smooth(ep_ret, k)
    sm_step = step[k - 1:] if k > 1 else step

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(step, ep_ret, color="#9ecae1", lw=0.8, alpha=0.6, label="每回合回报")
    ax.plot(sm_step, sm, color="#08519c", lw=2.0,
            label=f"滑动平均（窗口 {k}）")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("平均回合回报")
    ax2 = ax.twinx()
    ax2.plot(sm_step, smooth(viol, k), color="#e6550d", lw=1.4, ls="--", label="违约率")
    ax2.set_ylabel("违约率", color="#e6550d")
    ax2.grid(False)
    ax2.tick_params(axis="y", colors="#e6550d")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=9)
    ax.set_title("PPO 训练收敛曲线（K=8 拥塞场景）")
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] 收敛曲线 → {out}")


def plot_eval(csv_path: str, out: str) -> None:
    """方法 × 策略分组柱状图：四核心指标（uok / min_sat / jain / reward）。

    输入可以是 evaluate.py 的 eval.csv（逐条）或 eval_summary.csv（多 seed
    汇总，带 *_mean/*_std）；后者会画误差棒，论文图用这张。
    """
    rows = read_csv(csv_path)
    has_std = "uok_rate_mean" in rows[0] if rows else False
    # 统一成 {method: {policy: (mean, std|nan)}}，并对多 K/车速取均值
    agg: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in rows:
        key = (r["method"], r["policy"])
        d = agg.setdefault(key, {})
        src = {"uok": "uok_rate", "min_sat": "min_sat",
               "jain": "jain", "reward": "reward"}
        for mk, sk in src.items():
            m = _f(r, f"{sk}_mean") if has_std else _f(r, sk)
            s = _f(r, f"{sk}_std") if has_std else float("nan")
            d.setdefault(mk, [[], []])[0].append(m)
            d[mk][1].append(s)
    methods = sorted({m for m, _ in agg})
    policies = sorted({p for _, p in agg})

    def stat(meth: str, pol: str, mk: str):
        if (meth, pol) not in agg:
            return float("nan"), 0.0
        means = np.array(agg[(meth, pol)][mk][0], dtype=float)
        stds = np.array(agg[(meth, pol)][mk][1], dtype=float)
        stds = np.nan_to_num(stds, nan=0.0)
        # 多个 K/车速时：两者均方合成（跨格点分散 + 种内波动）
        return float(means.mean()), float(np.sqrt(np.mean(stds ** 2)))

    metrics = [("uok", "最弱用户达标率 uok_rate"), ("min_sat", "最差用户满意度"),
               ("jain", "Jain 公平指数"), ("reward", "平均回报")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    width = 0.8 / max(len(policies), 1)
    for ax, (mkey, mname) in zip(axes, metrics):
        for i, pol in enumerate(policies):
            xs, ys, es = [], [], []
            for j, meth in enumerate(methods):
                mu, sd = stat(meth, pol, mkey)
                if np.isnan(mu):
                    continue
                xs.append(j + (i - (len(policies) - 1) / 2) * width)
                ys.append(mu)
                es.append(sd)
            ax.bar(xs, ys, width=width * 0.92, color=f"C{i}", alpha=0.9,
                   yerr=es if has_std else None, capsize=2.5,
                   error_kw={"lw": 0.9, "ecolor": "k"})
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, fontsize=8)
        ax.set_title(mname, fontsize=10)
        ax.set_ylim(0, 1 if mkey in ("uok", "min_sat", "jain") else None)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=f"C{i}") for i in range(len(policies))],
               policies, loc="lower center", ncol=len(policies), frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("多址方式 × 决策策略 对比（相同信道 freeze"
                 + ("，均值±标准差，多信道 seed）" if has_std else "）"), y=1.02)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 方法对比 → {out}")


def plot_d6(csv_path: str, out: str) -> None:
    """N0 标定图：uok 与 S-SE vs N0，K 分面。

    RSMA-Sem(κ=1)、RSMA-Bit、NOMA-Sem、OMA-Sem 四条实线；
    RSMA-Sem(κ=0.35) 用同色虚线，仅表示"压缩救援上限"，不与方法混排。
    uok 子图两根锚线：N0=30（RSMA 配置基线）与 N0=60（OMA 配置基线）。
    """
    rows = read_csv(csv_path)
    Ks = sorted({int(float(r["K"])) for r in rows})
    fig, axes = plt.subplots(2, len(Ks), figsize=(3.2 * len(Ks), 5.8),
                             sharex=True, squeeze=False)
    series = [("k1.0", "RSMA-Sem", "-", 1.0),
              ("k1.0", "RSMA-Bit", "-", 1.0),
              ("k1.0", "NOMA-Sem", "-", 1.0),
              ("k1.0", "OMA-Sem", "-", 1.0),
              ("k0.35", "RSMA-Sem", "--", 1.0)]
    for j, K in enumerate(Ks):
        sub_K = [r for r in rows if int(float(r["K"])) == K]
        for col, (mkey, ylabel) in enumerate((("uok", "最弱用户达标率 uok"),
                                              ("sse_net", "S-SE"))):
            ax = axes[col][j]
            # N0=500 时全部方法的 uok 掉到 0.16 以下、S-SE 掉到 1e3 量级（服务崩溃），
            # 在图上只是一条贴底的竖线，看不到有效信息，统一截到 300 并在标题注明。
            for pol, meth, ls, alpha in series:
                xs, ys = [], []
                for r in sub_K:
                    if r["policy"] == pol and r["method"] == meth:
                        xs.append(int(float(r["n0"])))
                        ys.append(_f(r, mkey))
                if not xs:
                    continue
                xs = np.asarray(xs); ys = np.asarray(ys)
                order = np.argsort(xs)
                xs, ys = xs[order], ys[order]
                keep = xs < 300                  # 500 表示崩溃，超出坐标，丢弃
                ax.plot(xs[keep], ys[keep],
                        color=METHOD_COLOR[meth],
                        ls=ls if ls == "--" else METHOD_LS[meth],
                        marker="o", ms=3, lw=1.6, alpha=alpha)
                # “救援”变体（κ=0.35）与 κ=1 曲线重合/贴住时看不出来，
                # 这里补一个短标签，仅标注一条曲线的最后一个点。
                if pol == "k0.35" and mkey == "uok" and xs[keep][-1] >= 300:
                    ax.text(xs[keep][-1], ys[keep][-1] - 0.055, "虚线=κ0.35",
                            fontsize=6.5, color=METHOD_COLOR[meth],
                            ha="right", va="top")
            ax.set_xscale("log")
            ax.set_xlim(7, 350)
            if col == 0:
                ax.set_title(f"K={K}")
                ax.set_ylim(-0.03, 1.03)
                # 锚线：N0=30（RSMA 配置基线）与 N0=60（OMA 配置基线）；
                # K=12 时 OMA 基线 N0=60 落在窗口内，K<12 时同理，都是 30/60。
                for n0_anchor, tag in ((30, "RSMA 基线"), (60, "OMA 基线")):
                    if n0_anchor > 300:
                        continue
                    ax.axvline(n0_anchor, color="0.35", lw=0.8, ls=":", zorder=0)
                    if j == 0:
                        ax.text(n0_anchor * 1.06, 0.97, tag, fontsize=7,
                                color="0.35", va="top", rotation=90)
            else:
                ax.set_yscale("log")
            ax.set_xlabel("基准负载 N0（对数轴）")
        axes[0][0].set_ylabel("uok")
        axes[1][0].set_ylabel("S-SE（对数轴）")
    handles = [plt.Line2D([], [], color=METHOD_COLOR[m], ls="-", marker="o", ms=3,
                          lw=1.6, label=m) for m in ("RSMA-Sem", "RSMA-Bit",
                                                     "NOMA-Sem", "OMA-Sem")]
    handles.append(plt.Line2D([], [], color=METHOD_COLOR["RSMA-Sem"], ls="--",
                              marker="o", ms=3, lw=1.6, label="RSMA-Sem (κ=0.35)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("负载标定：N0 扫描（EvenPolicy，冻结信道；N0=500 服务崩溃，"
                 "超出坐标范围未绘）", y=0.985)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 标定图 → {out}")


def plot_sweep(csv_path: str, out: str, xkey: str = "K",
               policies: list[str] | None = None) -> None:
    """扫描图：横轴 K（或车速），四方法 × 策略折线（带 ±std 误差带）。

    输入 eval_summary.csv（多 seed 汇总）。xkey: "K" 或 "speed_kmh"。
    每个子图固定一个策略，四个子图分别是 uok / min_sat / s_se / jain。
    """
    rows = read_csv(csv_path)
    if "uok_rate_mean" not in rows[0]:
        raise SystemExit("扫描图需要 eval_summary.csv（evaluate.py --seeds 产物）")
    pols = policies or sorted({r["policy"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    xvals = sorted({float(r[xkey]) for r in rows})

    metrics = [("uok_rate", "最弱用户达标率 uok"), ("min_sat", "最差满意度 min_sat"),
               ("s_se", "S-SE（每用户每 Hz 语义单元/s）"),
               ("jain", "Jain 公平指数")]
    nx = f"{xkey}" if xkey != "speed_kmh" else "车速 (km/h)"
    fig, axes = plt.subplots(len(pols), len(metrics),
                             figsize=(3.3 * len(metrics), 2.7 * len(pols)),
                             sharex=True, squeeze=False)
    for i, pol in enumerate(pols):
        for j, (mkey, mname) in enumerate(metrics):
            ax = axes[i][j]
            for meth in methods:
                xs, mu, sd = [], [], []
                for xv in xvals:
                    hit = [r for r in rows if r["method"] == meth and r["policy"] == pol
                           and float(r[xkey]) == xv]
                    if not hit:
                        continue
                    xs.append(xv)
                    mu.append(_f(hit[0], f"{mkey}_mean"))
                    sd.append(_f(hit[0], f"{mkey}_std"))
                if not xs:
                    continue
                mu = np.array(mu); sd = np.nan_to_num(np.array(sd), nan=0.0)
                ax.plot(xs, mu, color=METHOD_COLOR.get(meth, "k"),
                        ls=METHOD_LS.get(meth, "-"), marker="o", ms=3.5,
                        lw=1.8, label=meth)
                ax.fill_between(xs, mu - sd, mu + sd,
                                color=METHOD_COLOR.get(meth, "k"), alpha=0.13, lw=0)
            if i == 0:
                ax.set_title(mname, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{pol}\n", fontsize=10)
            if i == len(pols) - 1:
                ax.set_xlabel(nx)
            if mkey in ("uok_rate", "min_sat", "jain"):
                ax.set_ylim(-0.02, 1.02)
    handles = [plt.Line2D([], [], color=METHOD_COLOR[m], ls=METHOD_LS[m], marker="o",
                          ms=3.5, lw=1.8, label=m) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=len(methods),
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"扫描：{'用户数 K' if xkey == 'K' else '车速'} 变化下的方法对比"
                 f"（多信道 seed 均值±标准差）", y=1.0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 扫描图 → {out}")


def plot_strategy(csv_path: str, out: str) -> None:
    """策略对比图：dd_sweep 产物（策略 × K × 车速，单一多址方式）。

    布局：行 = 指标（reward / uok / S-SE / min_sat），列 = 车速。
    每格是横轴 K、折线为策略。用来回答"手调常数在换场景后是否要重调"。
    """
    rows = read_csv(csv_path)
    pols = sorted({r["policy"] for r in rows})
    Ks = sorted({int(float(r["K"])) for r in rows})
    speeds = sorted({float(r["speed_kmh"]) for r in rows})
    metrics = [("reward", "归一化奖励"), ("uok_rate", "最弱用户达标率 uok"),
               ("s_se", "S-SE"), ("min_sat", "最差满意度 min_sat")]
    colors = dict(zip(pols, ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52"]))
    marks = dict(zip(pols, ["o", "s", "^", "D", "v"]))
    fig, axes = plt.subplots(len(metrics), len(speeds),
                             figsize=(3.1 * len(speeds), 2.5 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False)
    for i, (mkey, mname) in enumerate(metrics):
        for j, v in enumerate(speeds):
            ax = axes[i][j]
            for pol in pols:
                xs, mu, sd = [], [], []
                for K in Ks:
                    hit = [r for r in rows if r["policy"] == pol
                           and int(float(r["K"])) == K and float(r["speed_kmh"]) == v]
                    if not hit:
                        continue
                    xs.append(K); mu.append(_f(hit[0], f"{mkey}_mean")); sd.append(_f(hit[0], f"{mkey}_std"))
                if not xs:
                    continue
                mu = np.asarray(mu); sd = np.nan_to_num(np.asarray(sd), nan=0.0)
                ax.plot(xs, mu, color=colors[pol], marker=marks[pol], ms=4, lw=1.7, label=pol)
                ax.fill_between(xs, mu - sd, mu + sd, color=colors[pol], alpha=0.12, lw=0)
            if i == 0:
                ax.set_title(f"车速 {v:.0f} km/h", fontsize=10)
            if j == 0:
                ax.set_ylabel(mname, fontsize=9)
            if i == len(metrics) - 1:
                ax.set_xlabel("用户数 K")
            ax.set_xticks(Ks)
            if mkey in ("uok_rate", "min_sat"):
                ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.25, lw=0.5)
    handles = [plt.Line2D([], [], color=colors[p], marker=marks[p], ms=4, lw=1.7, label=p)
               for p in pols]
    fig.legend(handles=handles, loc="lower center", ncol=len(pols), frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("RSMA-Sem 下 PPO 与手调启发式的泛化对比（多 seed 均值±标准差）", y=1.0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] 策略对比图 → {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="论文图表绘制")
    parser.add_argument("--curve", default=None, help="train_curve.csv 路径")
    parser.add_argument("--eval", default=None, help="eval.csv 路径")
    parser.add_argument("--d6", default=None, help="d6_calibration.csv 路径")
    parser.add_argument("--sweep", default=None, help="eval_summary.csv 路径（扫描图）")
    parser.add_argument("--strategy", default=None,
                        help="dd_sweep 的 sweep_summary.csv 路径（策略对比图）")
    parser.add_argument("--xkey", default="K", choices=["K", "speed_kmh"],
                        help="扫描图横轴")
    parser.add_argument("--out", required=True, help="输出 PNG 路径（相对 code/）")
    args = parser.parse_args()

    out = args.out if os.path.isabs(args.out) else os.path.join(CODE_DIR, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    done = False
    if args.curve:
        plot_curve(args.curve, out); done = True
    if args.eval:
        plot_eval(args.eval, out); done = True
    if args.d6:
        plot_d6(args.d6, out); done = True
    if args.sweep:
        plot_sweep(args.sweep, out, xkey=args.xkey); done = True
    if args.strategy:
        plot_strategy(args.strategy, out); done = True
    if not done:
        raise SystemExit("至少指定 --curve / --eval / --d6 / --sweep / --strategy 之一")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
