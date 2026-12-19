# -*- coding: utf-8 -*-
"""v2x_recal_alg3.py —— 重校准标定下的 Algorithm 3（Alg1 ρ ↔ Alg2 SCA 交替）主表。

重校准 SCA 主表（v2x_recal_sca.py）里 RSMA 的 ρ 外生取自标量解（混合 0.25/0.4/0.55/0.7）。
此处做真正的 joint ρ：用 zhao_alg3.alg3_solve 从重校准标量解 ρ0 出发交替
Alg1（ρ 子问题）↔ SCA（W,a），看 ρ 是否变化、Σc 是否更高。

设置：ZhaoParams(p0=0.04, c_min=1e7), M=4, K=8, B=10 MHz, Pmax=1 W；
      E=4 外层，SCA: max_iter=30, tol=1e-4, patience=2, margin_bps=1000,
      cmin_margin_bps=200, solver_tol=1e-6；rho_c_init=0.5。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from src import zhao_alg3 as za  # noqa: E402

SCA_KW = dict(max_iter=30, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="zhao_recal_alg3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--E", type=int, default=4)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4

    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    rp = np.load(os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    H = z["h"]; G = z["gamma0"]
    RHO = rp["rho_rsmaplus"]
    N = int(args.limit) if args.limit else H.shape[0]
    prob_a = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)

    rows, rhos = [], []
    t_start = time.time()
    for i in range(N):
        hi = H[i].copy(); g0i = G[i].copy(); rho0 = RHO[i].copy()
        t1 = time.time()
        a3 = za.alg3_solve(hi, rho0, gamma0=g0i, params=p, rho_c_init=0.5, E=args.E,
                           tol=1e-4, problem=prob_a, verbose=False, sca_kwargs=dict(SCA_KW))
        tt = time.time() - t1
        r1 = None
        for rr in a3["history"]:
            if rr["stage"] == "after_alg2":
                r1 = rr; break
        rho_final = np.asarray(a3["rho_best"], dtype=float)
        rhos.append(rho_final)
        rows.append({
            "step": i, "seed": int(z["seed"][i]), "episode": int(z["episode"][i]), "t": int(z["t"][i]),
            "alg3_mbps": float(a3["sum_c_mbps"]),
            "alg3_round1_mbps": None if r1 is None else float(r1["sum_c_mbps"]),
            "alg3_feasible": bool(a3["feasible"]), "alg3_cmin_ok": bool(a3["c_min_ok"]),
            "alg3_rounds": int(a3["n_rounds"]), "alg3_converged": bool(a3["converged"]),
            "alg3_total_sca_iters": int(a3["total_sca_iters"]), "alg3_time_s": float(tt),
            "alg3_rho_changed": bool(not np.allclose(rho_final, rho0, atol=1e-12)),
            "alg3_rho_min": float(rho_final.min()), "alg3_rho_max": float(rho_final.max()),
            "alg3_rho_mean": float(rho_final.mean()),
            "alg3_rho0_mean": float(rho0.mean()),
            "alg3_pcf": float(a3["p_c"] / max(a3["tx_power"], 1e-30)),
        })
        if (i + 1) % 30 == 0 or i == 0 or i == N - 1:
            print(f"[recal-alg3 {i+1:3d}/{N}] Σc={a3['sum_c_mbps']:7.1f} rounds={a3['n_rounds']} "
                  f"rho_changed={not np.allclose(rho_final, rho0)} rho={rho_final[:3]} "
                  f"({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, "bench.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(out_dir, "rho_final.npz"), rho=np.stack(rhos))

    v = np.array([r["alg3_mbps"] for r in rows])
    print(f"\n[recal-alg3] mean={v.mean():.1f} std={v.std(ddof=1):.1f} "
          f"feas={np.mean([r['alg3_feasible'] for r in rows]):.3f} "
          f"rho_changed={np.mean([r['alg3_rho_changed'] for r in rows]):.3f} "
          f"rounds={np.mean([r['alg3_rounds'] for r in rows]):.2f} "
          f"rho0_mean={np.mean([r['alg3_rho0_mean'] for r in rows]):.3f} "
          f"rho_mean={np.mean([r['alg3_rho_mean'] for r in rows]):.3f}")
    print(f"[recal-alg3] saved → {out_dir} ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
