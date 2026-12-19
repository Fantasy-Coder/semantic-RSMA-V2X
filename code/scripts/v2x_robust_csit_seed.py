# -*- coding: utf-8 -*-
"""v2x_robust_csit_seed.py —— 24-seed 分层的 CSIT 鲁棒设计复核（每 seed 5 个状态，σ²∈{0.10,0.25}）。

24 个 seed（2000–2023）× 5 个状态（local 2,26,50,74,98）= 120 状态。
- seed 2000–2003：`zhao_beam_fair/cache.npz` + `zhao_recal_refine_v3` 的 rho_final
- seed 2004–2023：`zhao_expand_seeds/cache_expand_2004_2023.npz` + `zhao_expand_refine_v3` 的 rho_final
其余同 v2x_robust_csit_lit：ĥ=√(1−σ²)·h_true、ĥ⊥e、S=16、eval 200、4×300 Adam、ρ=v3。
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

LOCAL_IDX = [2, 26, 50, 74, 98]


def load_rho_dir(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(CODE, "results", d, "part_*.csv"))):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            out[(int(r["step"]), r["scheme"])] = np.array([float(x) for x in r["rho_final"].split(";")])
    return out


def build_states():
    z0 = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    r0 = load_rho_dir("zhao_recal_refine_v3")
    z1 = np.load(os.path.join(CODE, "results", "zhao_expand_seeds", "cache_expand_2004_2023.npz"))
    r1 = load_rho_dir("zhao_expand_refine_v3")
    states = []
    for li in LOCAL_IDX:
        for s in range(2000, 2004):
            g = (s - 2000) * 120 + li
            states.append({"seed": s, "local": li, "h": z0["h"][g], "gamma0": z0["gamma0"][g],
                           "rho": {k: r0[(g, k)] for k in ("rsma", "sdma")}})
        for s in range(2004, 2024):
            g = (s - 2004) * 120 + li
            states.append({"seed": s, "local": li, "h": z1["h"][g], "gamma0": z1["gamma0"][g],
                           "rho": {k: r1[(g, k)] for k in ("rsma", "sdma")}})
    # noma rho
    for st, s in zip(states[:0], []):
        pass
    for st in states:
        s = st["seed"]
        if s < 2004:
            g = (s - 2000) * 120 + st["local"]
            st["rho"]["noma"] = rp0["rho_noma_b"][g]
        else:
            g = (s - 2004) * 120 + st["local"]
            st["rho"]["noma"] = rp1["rho_noma_b"][g]
    return states


rp0 = np.load(os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
rp1 = np.load(os.path.join(CODE, "results", "zhao_expand_seeds", "cache_expand_2004_2023.npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", default="0.10,0.25")
    ap.add_argument("--seeds", default="")          # comma list; default all 24
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_robust_csit_seed")
    ap.add_argument("--n-err", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=200)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag); os.makedirs(out_dir, exist_ok=True)
    p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
    states = build_states()
    if args.seeds:
        keep = {int(x) for x in args.seeds.split(",")}
        states = [st for st in states if st["seed"] in keep]
    sigmas = [float(x) for x in args.sigmas.split(",")]

    rows = []
    t0 = time.time()
    for st in states:
        i = st["seed"] * 10 + st["local"]
        for s2 in sigmas:
            h_true = st["h"]; g = st["gamma0"]
            h_hat = np.sqrt(max(1.0 - s2, 0.0)) * h_true
            alpha_eff = float(np.sqrt(s2 / (1.0 - s2)))
            for scheme in ("rsma", "sdma", "noma"):
                rho = st["rho"][scheme]
                if scheme == "rsma":
                    o = zb.optimize(g, rho, rho_c=0.5, params=p, h=h_hat, seed=1000 + i,
                                    n_restarts=4, n_iter=300)
                    Wnom = o["W"]
                elif scheme == "sdma":
                    o = zbb.optimize_sdma(g, rho, params=p, h=h_hat, seed=1000 + i,
                                          n_restarts=4, n_iter=300)
                    Wnom = o["W_priv"]
                else:
                    o = zbb.optimize_noma(g, rho, params=p, h=h_hat, seed=1000 + i,
                                          n_restarts=4, n_iter=300)
                    Wnom = o["w0"]
                ev = zr.evaluate_candidates(scheme, h_hat, rho, [Wnom], alpha_eff,
                                            args.n_eval, seed=7000 + i, params=p)
                rows.append({"seed": st["seed"], "local": st["local"], "sigma2": s2, "scheme": scheme,
                             "method": "nominal", "ergodic_sum_c": ev["ergodic_sum_c"][0],
                             "feasible_rate": ev["feasible_rate"][0], "p_c": ev["p_c"][0]})
                if scheme == "rsma":
                    rres = zr.optimize_expected_rsma(g, rho, h_hat, alpha_eff, params=p,
                                                     seed=1000 + i, n_restarts=4, n_iter=300,
                                                     n_err=args.n_err)
                elif scheme == "sdma":
                    rres = zr.optimize_expected_sdma(g, rho, h_hat, alpha_eff, params=p,
                                                     seed=1000 + i, n_restarts=4, n_iter=300,
                                                     n_err=args.n_err)
                else:
                    rres = zr.optimize_expected_noma(g, rho, h_hat, alpha_eff, params=p,
                                                     seed=1000 + i, n_restarts=4, n_iter=300,
                                                     n_err=args.n_err)
                Ws = rres["Ws"]
                val = zr.evaluate_candidates(scheme, h_hat, rho, Ws, alpha_eff, 20,
                                             seed=9000 + i, params=p)
                j = int(np.argmax(val["ergodic_sum_c"]))
                evr = zr.evaluate_candidates(scheme, h_hat, rho, [Ws[j]], alpha_eff,
                                             args.n_eval, seed=7000 + i, params=p)
                rows.append({"seed": st["seed"], "local": st["local"], "sigma2": s2, "scheme": scheme,
                             "method": "robust", "ergodic_sum_c": evr["ergodic_sum_c"][0],
                             "feasible_rate": evr["feasible_rate"][0], "p_c": evr["p_c"][0]})
        print(f"[csit-seed part {args.part}] seed {st['seed']} local {st['local']} done ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[csit-seed part {args.part}] saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
