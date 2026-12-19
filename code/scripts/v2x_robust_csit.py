# -*- coding: utf-8 -*-
"""v2x_robust_csit.py —— 不完美 CSIT 下的「标称设计 vs 期望速率（SAA）鲁棒设计」实验。

设定（重校准主表口径）：p0=0.04, cmin=1e7, K=8, M=4, B=10MHz, Pmax=1W；
ρ 取 v3 精修主表（zhao_recal_refine_v3）该状态该方案的最优 ρ（固定）；
CSIT 误差：ĥ = h + e（design 用），e_k ~ CN(0, α²·mean|h_k|²·I_M)；
评估：在 h_eval = ĥ + e 的独立误差样本上（n_eval 个）算 E[Σc]、可行率、p_c。
对比（同一 h_hat、同一 ρ、同一预算 n_restarts·n_iter、同一评估样本）：
  nominal ：zhao_beam.optimize / zhao_beam_baselines.optimize_sdma（把 ĥ 当真值，目标无误差项）
  robust  ：zhao_robust.optimize_expected_rsma / _sdma（SAA，误差样本平均的目标）
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_beam_baselines as zbb  # noqa: E402
from src import zhao_robust as zr  # noqa: E402

OUT = os.path.join(CODE, "results", "zhao_robust_csit")


def load_v3_rho():
    rhos = {}
    for f in sorted(glob.glob(os.path.join(CODE, "results", "zhao_recal_refine_v3", "part_*.csv"))):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            rhos[(int(r["step"]), r["scheme"])] = np.array([float(x) for x in r["rho_final"].split(";")])
    return rhos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="")
    ap.add_argument("--alphas", default="0.2,0.5")
    ap.add_argument("--schemes", default="rsma,sdma")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_robust_csit")
    ap.add_argument("--n-err", type=int, default=8)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--n-restarts", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=300)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    H = z["h"]; G = z["gamma0"]
    rhos = load_v3_rho()
    rp = np.load(os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    for i in range(480):
        rhos[(i, "noma")] = rp["rho_noma_b"][i]

    states = [int(x) for x in args.states.split(",") if x.strip() != ""]
    alphas = [float(x) for x in args.alphas.split(",")]

    rows = []
    t_start = time.time()
    for i in states:
        for alpha in alphas:
            h_true = H[i]; g = G[i]
            h_hat = zr.make_hat(h_true, alpha, seed=5000 + i * 13 + int(alpha * 100))
            for scheme in args.schemes.split(","):
                rho = rhos[(i, scheme)]
                t0 = time.time()
                if scheme == "rsma":
                    o = zb.optimize(g, rho, rho_c=0.5, params=p, h=h_hat, seed=1000 + i,
                                    n_restarts=args.n_restarts, n_iter=args.n_iter)
                    Wnom = o["W"]
                elif scheme == "sdma":
                    o = zbb.optimize_sdma(g, rho, params=p, h=h_hat, seed=1000 + i,
                                          n_restarts=args.n_restarts, n_iter=args.n_iter)
                    Wnom = o["W_priv"]
                else:
                    o = zbb.optimize_noma(g, rho, params=p, h=h_hat, seed=1000 + i,
                                          n_restarts=args.n_restarts, n_iter=args.n_iter)
                    Wnom = o["w0"]
                ev = zr.evaluate_candidates(scheme, h_hat, rho, [Wnom], alpha,
                                            args.n_eval, seed=7000 + i, params=p)
                rows.append({"step": i, "alpha": alpha, "scheme": scheme, "method": "nominal",
                             "mean_sum_c": ev["mean_sum_c"][0], "feasible_rate": ev["feasible_rate"][0],
                             "ergodic_sum_c": ev["ergodic_sum_c"][0],
                             "p_c": ev["p_c"][0], "time_s": time.time() - t0})

                t0 = time.time()
                if scheme == "rsma":
                    rres = zr.optimize_expected_rsma(g, rho, h_hat, alpha, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                elif scheme == "sdma":
                    rres = zr.optimize_expected_sdma(g, rho, h_hat, alpha, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                else:
                    rres = zr.optimize_expected_noma(g, rho, h_hat, alpha, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                Ws = rres["Ws"]
                # 用独立验证样本从 n_restarts 个候选中选（按 ergodic_sum_c = 先平均再分配 最高）
                val = zr.evaluate_candidates(scheme, h_hat, rho, Ws, alpha, 20,
                                             seed=9000 + i, params=p)
                j = int(np.argmax(val["ergodic_sum_c"]))
                evr = zr.evaluate_candidates(scheme, h_hat, rho, [Ws[j]], alpha,
                                             args.n_eval, seed=7000 + i, params=p)
                rows.append({"step": i, "alpha": alpha, "scheme": scheme, "method": "robust",
                             "mean_sum_c": evr["mean_sum_c"][0],
                             "ergodic_sum_c": evr["ergodic_sum_c"][0],
                             "feasible_rate": evr["feasible_rate"][0], "p_c": evr["p_c"][0],
                             "time_s": time.time() - t0})
        print(f"[robust-csit part {args.part}] state {i} done ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[robust-csit part {args.part}] saved ({time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
