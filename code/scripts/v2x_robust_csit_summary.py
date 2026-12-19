# -*- coding: utf-8 -*-
"""v2x_robust_csit_summary.py —— 汇总不完美 CSIT 鲁棒设计实验（v2x_robust_csit）。"""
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
           "note": "24 states; alpha grid 0.1-0.5; nominal vs SAA robust; eval 40 independent error samples; "
                   "rho = v3 refine best; p0=0.04 cmin=1e7"}
    for a in alphas:
        blk = {}
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                blk[f"{s}_{m}"] = {
                    "mean_sum_c": ci95(get(a, s, m, "mean_sum_c")),
                    "feasible_rate_mean": float(get(a, s, m, "feasible_rate").mean()),
                    "p_c_mean": float(get(a, s, m, "p_c").mean()),
                }
        # paired robust-nominal
        for s in ("rsma", "sdma"):
            d = get(a, s, "robust", "mean_sum_c") - get(a, s, "nominal", "mean_sum_c")
            blk[f"{s}_robust_minus_nominal"] = ci95(d)
            blk[f"{s}_gain_pct"] = float(d.mean() / get(a, s, "nominal", "mean_sum_c").mean() * 100)
        # ratio RSMA/SDMA (per state)
        for m in ("nominal", "robust"):
            rr = get(a, "rsma", m, "mean_sum_c") / get(a, "sdma", m, "mean_sum_c")
            blk[f"ratio_rsma_over_sdma_{m}"] = {
                "ratio_of_means": float(get(a, "rsma", m, "mean_sum_c").mean() /
                                        get(a, "sdma", m, "mean_sum_c").mean()),
                "mean_of_ratio": float(rr.mean()), "ci95": ci95(rr)["ci95"]}
        out[f"alpha_{a}"] = blk

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    for a in alphas:
        b = out[f"alpha_{a}"]
        print(f"\n=== alpha {a}")
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                x = b[f"{s}_{m}"]
                print(f"  {s:4s} {m:8s}  {x['mean_sum_c']['mean']:7.1f} "
                      f"[{x['mean_sum_c']['ci95'][0]:6.1f},{x['mean_sum_c']['ci95'][1]:6.1f}]  "
                      f"feas {x['feasible_rate_mean']:.2f}  p_c {x['p_c_mean']:.3f}")
        print(f"   gain robust-vs-nominal: RSMA {b['rsma_gain_pct']:+.1f}%  SDMA {b['sdma_gain_pct']:+.1f}%")
        print(f"   ratio RSMA/SDMA: nominal {b['ratio_rsma_over_sdma_nominal']['ratio_of_means']:.2f}  "
              f"robust {b['ratio_rsma_over_sdma_robust']['ratio_of_means']:.2f}")


if __name__ == "__main__":
    main()
