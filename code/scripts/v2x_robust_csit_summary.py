# -*- coding: utf-8 -*-
"""v2x_robust_csit_summary.py —— 汇总不完美 CSIT 鲁棒设计实验（v2x_robust_csit + _noma）。

主指标 = 遍历（ergodic）期望语义和速率：先对误差样本平均速率 (E[R_c,k], E[R_p,k])，
再取 min_k / 分配 a（Joudeh & Clerckx 2016 式(10)-(11) 口径）。
次指标 = 逐样本 sum_c 的均值（per-sample，偏乐观）、逐样本可行率、p_c。
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_robust_csit")


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float); n = len(x); m = x.mean(); sd = x.std(ddof=1); se = sd / np.sqrt(n)
    tc = float(stats.t.ppf(0.975, n - 1))
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - tc * se), float(m + tc * se)]}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    noma_dir = os.path.join(CODE, "results", "zhao_robust_csit_noma")
    for f in sorted(glob.glob(os.path.join(noma_dir, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    alphas = sorted({float(r["alpha"]) for r in rows})
    states = sorted({int(r["step"]) for r in rows})
    assert len(rows) == len(states) * len(alphas) * 6, len(rows)

    def get(a, s, m, col):
        return np.array([float(r[col]) for r in rows if float(r["alpha"]) == a
                         and r["scheme"] == s and r["method"] == m])

    out = {"n_states": len(states), "states": states, "alphas": alphas,
           "metric": "ergodic_sum_c (mean rates first, then min_k & allocate a) = primary; "
                     "mean_sum_c (per-sample) = secondary",
           "note": "24 states; alpha = amplitude coefficient => sigma_e^2 = alpha^2; "
                   "n_err=16; eval n=200 independent error samples; rho=v3 refine best; p0=0.04 cmin=1e7"}
    for a in alphas:
        blk = {}
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                blk[f"{s}_{m}"] = {
                    "ergodic_sum_c": ci95(get(a, s, m, "ergodic_sum_c")),
                    "mean_sum_c": ci95(get(a, s, m, "mean_sum_c")),
                    "feasible_rate_mean": float(get(a, s, m, "feasible_rate").mean()),
                    "p_c_mean": float(get(a, s, m, "p_c").mean()),
                }
        for s in ("rsma", "sdma"):
            d = get(a, s, "robust", "ergodic_sum_c") - get(a, s, "nominal", "ergodic_sum_c")
            blk[f"{s}_robust_minus_nominal"] = ci95(d)
            blk[f"{s}_gain_pct"] = float(d.mean() / get(a, s, "nominal", "ergodic_sum_c").mean() * 100)
        for m in ("nominal", "robust"):
            rr = get(a, "rsma", m, "ergodic_sum_c") / get(a, "sdma", m, "ergodic_sum_c")
            blk[f"ratio_rsma_over_sdma_{m}"] = {
                "ratio_of_means": float(get(a, "rsma", m, "ergodic_sum_c").mean() /
                                        get(a, "sdma", m, "ergodic_sum_c").mean()),
                "mean_of_ratio": float(rr.mean()), "ci95": ci95(rr)["ci95"]}
        # rsma robust vs noma robust
        blk["ratio_rsma_robust_over_noma_robust"] = float(
            get(a, "rsma", "robust", "ergodic_sum_c").mean() /
            get(a, "noma", "robust", "ergodic_sum_c").mean())
        out[f"alpha_{a}"] = blk

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    for a in alphas:
        b = out[f"alpha_{a}"]
        print(f"\n=== alpha {a}  (sigma_e^2={a*a:.3f})")
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                x = b[f"{s}_{m}"]
                print(f"  {s:4s} {m:8s}  erg {x['ergodic_sum_c']['mean']:7.1f} "
                      f"[{x['ergodic_sum_c']['ci95'][0]:6.1f},{x['ergodic_sum_c']['ci95'][1]:6.1f}]  "
                      f"per-sample {x['mean_sum_c']['mean']:7.1f}  feas {x['feasible_rate_mean']:.2f}  "
                      f"p_c {x['p_c_mean']:.3f}")
        print(f"   gain robust-vs-nominal (ergodic): RSMA {b['rsma_gain_pct']:+.1f}%  SDMA {b['sdma_gain_pct']:+.1f}%")
        print(f"   ratio RSMA/SDMA: nominal {b['ratio_rsma_over_sdma_nominal']['ratio_of_means']:.2f}  "
              f"robust {b['ratio_rsma_over_sdma_robust']['ratio_of_means']:.2f}  |  "
              f"RSMA_rob/NOMA_rob {b['ratio_rsma_robust_over_noma_robust']:.2f}")


if __name__ == "__main__":
    main()
