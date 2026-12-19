# -*- coding: utf-8 -*-
"""v2x_robust_csit_lit.py —— 按文献口径（ĥ⊥e 的 (1−σ²) 分解）重做 CSIT 鲁棒设计实验。

文献口径（Clerckx 2021 p.8/p.21；Mao 2022 §IV-A1）：
    ĥ_k ~ CN(0,(1−σ_e²)p_k I),  e_k ~ CN(0, σ_e² p_k I),  e_k ⟂ ĥ_k,  h_k = ĥ_k + e_k
从 cache 的 h_true（每用户 p_k=mean|h_true_k|²）出发：
    ĥ = sqrt(1−σ²)·h_true         （其每维方差 (1−σ²)p_k）
    误差样本 h = ĥ + e，e 每维方差 σ² p_k（⇒ 相对 ĥ 的 α_eff = sqrt(σ²/(1−σ²))，复用 make_error_samples）
    SAA 训练用 S 个；评估用 200 个全新样本。
σ² 网格：{0.01, 0.03, 0.10, 0.20}（doc 19 建议）+ 0.25（衔接旧 α=0.5 的 σ²）。
对照：标称设计 vs SAA 鲁棒设计（同 4×300 Adam、同初始化、同 ρ=v3）。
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


def load_v3_rho():
    rhos = {}
    for f in sorted(glob.glob(os.path.join(CODE, "results", "zhao_recal_refine_v3", "part_*.csv"))):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            rhos[(int(r["step"]), r["scheme"])] = np.array([float(x) for x in r["rho_final"].split(";")])
    return rhos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="")
    ap.add_argument("--sigmas", default="0.01,0.03,0.10,0.20,0.25")
    ap.add_argument("--schemes", default="rsma,sdma")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_robust_csit_lit")
    ap.add_argument("--n-err", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=200)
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
    sigmas = [float(x) for x in args.sigmas.split(",")]

    rows = []
    t_start = time.time()
    for i in states:
        for s2 in sigmas:
            h_true = H[i]; g = G[i]
            h_hat = np.sqrt(max(1.0 - s2, 0.0)) * h_true
            alpha_eff = float(np.sqrt(s2 / (1.0 - s2))) if s2 < 1.0 else 1.0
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
                ev = zr.evaluate_candidates(scheme, h_hat, rho, [Wnom], alpha_eff,
                                            args.n_eval, seed=7000 + i, params=p)
                rows.append({"step": i, "sigma2": s2, "alpha_eff": alpha_eff, "scheme": scheme,
                             "method": "nominal", "mean_sum_c": ev["mean_sum_c"][0],
                             "feasible_rate": ev["feasible_rate"][0], "ergodic_sum_c": ev["ergodic_sum_c"][0],
                             "p_c": ev["p_c"][0], "time_s": time.time() - t0})

                t0 = time.time()
                if scheme == "rsma":
                    rres = zr.optimize_expected_rsma(g, rho, h_hat, alpha_eff, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                elif scheme == "sdma":
                    rres = zr.optimize_expected_sdma(g, rho, h_hat, alpha_eff, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                else:
                    rres = zr.optimize_expected_noma(g, rho, h_hat, alpha_eff, params=p, seed=1000 + i,
                                                     n_restarts=args.n_restarts, n_iter=args.n_iter,
                                                     n_err=args.n_err)
                Ws = rres["Ws"]
                val = zr.evaluate_candidates(scheme, h_hat, rho, Ws, alpha_eff, 20,
                                             seed=9000 + i, params=p)
                j = int(np.argmax(val["ergodic_sum_c"]))
                evr = zr.evaluate_candidates(scheme, h_hat, rho, [Ws[j]], alpha_eff,
                                             args.n_eval, seed=7000 + i, params=p)
                rows.append({"step": i, "sigma2": s2, "alpha_eff": alpha_eff, "scheme": scheme,
                             "method": "robust", "mean_sum_c": evr["mean_sum_c"][0],
                             "feasible_rate": evr["feasible_rate"][0],
                             "ergodic_sum_c": evr["ergodic_sum_c"][0],
                             "p_c": evr["p_c"][0], "time_s": time.time() - t0})
        print(f"[robust-lit part {args.part}] state {i} done ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[robust-lit part {args.part}] saved ({time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
