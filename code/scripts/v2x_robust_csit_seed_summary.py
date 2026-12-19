# -*- coding: utf-8 -*-
"""v2x_robust_csit_seed_summary.py —— 24-seed 分层 CSIT 复核的 seed 级统计。"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np
from scipy import stats

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_robust_csit_seed")
SEEDS = list(range(2000, 2024))


def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); sd = x.std(ddof=1)
    t = float(stats.t.ppf(0.975, n - 1))
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - t * sd / np.sqrt(n)), float(m + t * sd / np.sqrt(n))]}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    sigmas = sorted({float(r["sigma2"]) for r in rows})
    out = {"n_seeds": 24, "states_per_seed": 5, "n_states": 120, "sigmas": sigmas,
           "note": "24 seeds (2000-2023) x 5 states (local 2,26,50,74,98); literature generation; "
                   "rho=v3; S=16; eval 200"}
    for a in sigmas:
        blk = {}
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                v = {sd: float(np.mean([float(r["ergodic_sum_c"]) for r in rows
                                        if float(r["sigma2"]) == a and r["scheme"] == s
                                        and r["method"] == m and int(r["seed"]) == sd]))
                     for sd in SEEDS}
                blk[f"{s}_{m}"] = ci(list(v.values()))
        # per-seed ratio & gain (using per-seed means)
        def sdmean(s, m, sd):
            return float(np.mean([float(r["ergodic_sum_c"]) for r in rows
                                  if float(r["sigma2"]) == a and r["scheme"] == s
                                  and r["method"] == m and int(r["seed"]) == sd]))
        rr = np.array([sdmean("rsma", "robust", sd) / sdmean("sdma", "robust", sd) for sd in SEEDS])
        rn = np.array([sdmean("rsma", "nominal", sd) / sdmean("sdma", "nominal", sd) for sd in SEEDS])
        gain = np.array([sdmean("rsma", "robust", sd) / sdmean("rsma", "nominal", sd) - 1 for sd in SEEDS])
        blk["ratio_robust"] = ci(rr); blk["ratio_robust"]["seeds_gt1"] = int((rr > 1).sum())
        blk["ratio_nominal"] = ci(rn); blk["ratio_nominal"]["seeds_gt1"] = int((rn > 1).sum())
        blk["gain_robust_vs_nominal_pct"] = ci(gain * 100)
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                blk[f"{s}_{m}"]["feasible"] = float(np.mean([float(r["feasible_rate"]) for r in rows
                                                             if float(r["sigma2"]) == a and r["scheme"] == s
                                                             and r["method"] == m]))
                blk[f"{s}_{m}"]["p_c"] = float(np.mean([float(r["p_c"]) for r in rows
                                                        if float(r["sigma2"]) == a and r["scheme"] == s
                                                        and r["method"] == m]))
        out[f"sigma2_{a}"] = blk

    with open(os.path.join(OUT, "summary_seed.json"), "w") as f:
        json.dump(out, f, indent=2)

    for a in sigmas:
        b = out[f"sigma2_{a}"]
        print(f"\n=== sigma2 {a} (24 seeds x 5 states)")
        for s in ("rsma", "sdma", "noma"):
            for m in ("nominal", "robust"):
                x = b[f"{s}_{m}"]
                print(f"  {s:4s} {m:8s} {x['mean']:7.1f} sd {x['sd']:5.1f} CI [{x['ci95'][0]:6.1f},{x['ci95'][1]:6.1f}]"
                      f" feas {x['feasible']:.2f} p_c {x['p_c']:.3f}")
        print(f"  ratio robust {b['ratio_robust']['mean']:.3f} CI {b['ratio_robust']['ci95']} seeds>1 {b['ratio_robust']['seeds_gt1']}/24")
        print(f"  ratio nominal {b['ratio_nominal']['mean']:.3f} CI {b['ratio_nominal']['ci95']}")
        print(f"  gain {b['gain_robust_vs_nominal_pct']['mean']:.1f}% CI {b['gain_robust_vs_nominal_pct']['ci95']}")


if __name__ == "__main__":
    main()
