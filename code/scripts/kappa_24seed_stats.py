# -*- coding: utf-8 -*-
"""kappa_24seed_stats.py —— 24-seed 统计（v2r2 headline 数字的 CI）。"""
import csv
import json
import os

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"
d = json.load(open(os.path.join(V2, "code", "results", "exp_kappa_24seed", "summary.json"), encoding="utf-8"))
res = d["results"]
v1r = {}
for row in csv.DictReader(open(os.path.join(V2, "code", "results", "exp_phase_alg3_rho", "rows.csv"),
                               encoding="utf-8-sig")):
    v1r[(int(row["K"]), int(row["M"]), round(float(row["eta_max"]), 2), int(row["seed"]))] = row


def boot_ci(x, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


for (K, M, kap, sb) in [(8, 4, 0.5, 50e6), (8, 4, 0.5, 100e6), (4, 8, 0.5, 50e6), (4, 8, 0.5, 100e6)]:
    g = [r for r in res if r["K"] == K and r["M"] == M and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
    R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
    S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
    pcf = np.array([r["rsma"]["pcf"] if r["rsma"] else np.nan for r in g])
    Rv1 = np.array([float(v1r[(K, M, 0.6, int(r["seed"]))]["rsma_mbps"]) for r in g])
    Sv1 = np.array([float(v1r[(K, M, 0.6, int(r["seed"]))]["sdma_mbps"]) for r in g])
    nR = int(np.isfinite(R).sum())
    nS = int(np.isfinite(S).sum())
    okR = R[np.isfinite(R)]
    okS = S[np.isfinite(S)]
    print(f"== ({K},{M}) kappa={kap} s_bar={sb/1e6:.0f}M  (24 seeds)")
    dR = (okR - Rv1[np.isfinite(R)]).mean() if nR else float("nan")
    print(f"   RSMA: {okR.mean():.1f} ± {okR.std(ddof=1):.1f}  [feas {nR}/24]  Δ vs v1 {dR:+.1f}")
    if nS == 0:
        print("   SDMA: 无可行解  [0/24]")
    else:
        dS = (okS - Sv1[np.isfinite(S)]).mean()
        print(f"   SDMA: {okS.mean():.1f} ± {okS.std(ddof=1):.1f}  [feas {nS}/24]  Δ vs v1 {dS:+.1f}")
    if nS > 0 and nR > 0:
        both = np.isfinite(R) & np.isfinite(S)
        ratio = R[both] / S[both]
        ci = boot_ci(ratio)
        print(f"   R/S(共同可行 {int(both.sum())} seeds): mean {ratio.mean():.3f}  boot95 [{ci[0]:.3f},{ci[1]:.3f}]")
    print(f"   p_c: {np.nanmean(pcf):.3f}")
    print(f"   v1 基线: RSMA {Rv1.mean():.1f} / SDMA {Sv1.mean():.1f} (R/S {Rv1.mean()/Sv1.mean():.4f})")
