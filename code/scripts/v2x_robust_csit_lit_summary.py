# -*- coding: utf-8 -*-
"""v2x_robust_csit_lit_summary.py —— 汇总文献口径 CSIT 鲁棒实验（h_hat ⊥ e, σ² 网格）。"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_robust_csit_lit")


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float); n = len(x); m = x.mean(); sd = x.std(ddof=1); se = sd / np.sqrt(n)
    tc = float(stats.t.ppf(0.975, n - 1))
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - tc * se), float(m + tc * se)]}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    for f in sorted(glob.glob(os.path.join(CODE, "results", "zhao_robust_csit_lit_noma", "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    sigmas = sorted({float(r["sigma2"]) for r in rows})
    states = sorted({int(r["step"]) for r in rows})
    assert len(rows) == len(states) * len(sigmas) * 6, len(rows)

    def get(s2, s, m, col):
        return np.array([float(r[col]) for r in rows if float(r["sigma2"]) == s2
                         and r["scheme"] == s and r["method"] == m])

    out = {"n_states": len(states), "sigmas": sigmas,
           "metric": "ergodic_sum_c (E-first) primary; feasible_rate = per-sample; p_c",
           "note": "literature generation: h_hat=sqrt(1-sigma2)*h_true; e CN(0,sigma2*p_k I); "
                   "n_err=16; eval 200; rho=v3; p0=0.04 cmin=1e7"}
    for s2 in sigmas:
        blk = {}
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                blk[f"{s}_{m}"] = {
                    "ergodic_sum_c": ci95(get(s2, s, m, "ergodic_sum_c")),
                    "feasible_rate_mean": float(get(s2, s, m, "feasible_rate").mean()),
                    "p_c_mean": float(get(s2, s, m, "p_c").mean()),
                }
        for s in ("rsma", "sdma"):
            d = get(s2, s, "robust", "ergodic_sum_c") - get(s2, s, "nominal", "ergodic_sum_c")
            blk[f"{s}_gain_pct"] = float(d.mean() / get(s2, s, "nominal", "ergodic_sum_c").mean() * 100)
            blk[f"{s}_robust_minus_nominal"] = ci95(d)
        blk["ratio_nominal"] = float(get(s2, "rsma", "nominal", "ergodic_sum_c").mean() /
                                     get(s2, "sdma", "nominal", "ergodic_sum_c").mean())
        blk["ratio_robust"] = float(get(s2, "rsma", "robust", "ergodic_sum_c").mean() /
                                    get(s2, "sdma", "robust", "ergodic_sum_c").mean())
        blk["rsma_robust_over_noma_robust"] = float(
            get(s2, "rsma", "robust", "ergodic_sum_c").mean() /
            get(s2, "noma", "robust", "ergodic_sum_c").mean())
        out[f"sigma2_{s2}"] = blk

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    for s2 in sigmas:
        b = out[f"sigma2_{s2}"]
        print(f"\n=== sigma2 {s2}")
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                x = b[f"{s}_{m}"]
                print(f"  {s:4s} {m:8s}  erg {x['ergodic_sum_c']['mean']:7.1f} "
                      f"[{x['ergodic_sum_c']['ci95'][0]:6.1f},{x['ergodic_sum_c']['ci95'][1]:6.1f}]  "
                      f"feas {x['feasible_rate_mean']:.2f}  p_c {x['p_c_mean']:.3f}")
        print(f"   gain: RSMA {b['rsma_gain_pct']:+.1f}%  SDMA {b['sdma_gain_pct']:+.1f}%   "
              f"ratio nom {b['ratio_nominal']:.2f} rob {b['ratio_robust']:.2f}  "
              f"RSMA_rob/NOMA_rob {b['rsma_robust_over_noma_robust']:.2f}")


if __name__ == "__main__":
    main()
