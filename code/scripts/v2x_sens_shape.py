# -*- coding: utf-8 -*-
"""v2x_sens_shape.py —— ρ_min 与 f(ρ) 分段形状的敏感性（uniform 多起点 + SCA，24 状态）。

与第十三轮（p0、cmin）同构：候选 ρ = uniform 网格（受 ρ_min 下界约束），SCA 200 轮 + 功率投影，
每状态取 feasible 最优；**不含 scalar 候选**（跨参数点一致）。基线 ρ_min=0.25 + 默认 A=(-1,-3,-6)。
  --rho-min ρ_min 下界（uniform 网格起点）
  --a        f(ρ) 的斜率 A 的绝对大小（如 "1,3,6" 或 "0.5,1.5,3"）→ A=(-a1,-a2,-a3)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from src import zhao_beam as zb  # noqa: E402

SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)


def _noma_candidates(h, rho, params, Ptx):
    h = np.asarray(h, dtype=complex)
    g = np.sum(np.abs(h) ** 2, axis=1)
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    out = [("mrt_weakest", np.sqrt(Ptx) * hn[int(np.argmin(g))])]
    v = hn.sum(axis=0)
    out.append(("sum_unit", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    wgt = 1.0 / np.sqrt(np.maximum(g, 1e-12))
    v = (hn * wgt[:, None]).sum(axis=0)
    out.append(("sum_invsqrt", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho-min", type=float, default=0.25)
    ap.add_argument("--a", default="1,3,6")
    ap.add_argument("--states", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag); os.makedirs(out_dir, exist_ok=True)
    aA = tuple(-float(x) for x in args.a.split(","))
    p = ZhaoParams(p0=0.04, c_min=1e7, rho_min=args.rho_min, A=aA); p.M = 4
    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    H = z["h"]; G = z["gamma0"]
    states = [int(x) for x in args.states.split(",") if x.strip() != ""]
    probs = {"rsma": zs.RSMASCAProblem(8, 4, p.B_hz, 1.0),
             "sdma": zs.SDMASCAProblem(8, 4, p.B_hz, 1.0),
             "noma": zs.NOMASCAProblem(8, 4, p.B_hz, 1.0)}
    us = [round(args.rho_min + 0.05 * j, 3) for j in range(int(round((0.60 - args.rho_min) / 0.05)) + 1)]
    us = [u for u in us if u <= 0.6001]

    rows = []
    t0 = time.time()
    for i in states:
        hi, gi = H[i], G[i]
        for scheme in ("rsma", "sdma", "noma"):
            for u in us:
                rho = np.full(8, u)
                try:
                    if scheme == "rsma":
                        mr = zb.mrt_realized(gi, hi, rho, rho_c=0.5, params=p)
                        o = zs.sca_solve(hi, rho, params=p, problem=probs["rsma"], W0=mr["W"], **SCA_KW)
                    elif scheme == "sdma":
                        o = zs.sdma_sca_solve(hi, rho, params=p, problem=probs["sdma"], **SCA_KW)
                    else:
                        Ptx = p.P_max - p.p0 * float(np.sum(p.load(rho)))
                        if Ptx <= 0.01:
                            continue
                        w0b, _ = zs._mrt_noma_init(hi, rho, p, Ptx, 1.0)
                        res = []
                        for nm, w0 in [("best_mrt", w0b)] + _noma_candidates(hi, rho, p, Ptx):
                            res.append(zs.noma_sca_solve(hi, rho, params=p, problem=probs["noma"], W0=w0,
                                                         max_iter=200, tol=1e-4, patience=2,
                                                         margin_bps=0.0, cmin_margin_bps=0.0,
                                                         solver_tol=1e-6))
                        nf = [x for x in res if x["feasible"]]
                        o = max(nf, key=lambda x: x["sum_c_mbps"]) if nf else None
                        if o is None:
                            continue
                    rows.append({"step": i, "scheme": scheme, "cand": f"u{u:.2f}",
                                 "sum_c_mbps": float(o["sum_c_mbps"]),
                                 "feasible": bool(o["feasible"]), "converged": bool(o["converged"]),
                                 "n_iter": int(o["n_iter"]),
                                 "pcf": float(o["p_c"] / max(o["tx_power"], 1e-30)) if scheme == "rsma" else 0.0})
                except Exception as e:  # noqa: BLE001
                    print(f"[shape] err {i} {scheme} {u}: {e}", flush=True)
        if (i + 1) % 4 == 0:
            print(f"[shape rho_min={args.rho_min} a={args.a} part {args.part}] {i+1}/{len(states)} ({time.time()-t0:.0f}s)", flush=True)

    fn = f"rm{args.rho_min:g}_a{args.a.replace(',','-')}_part{args.part}.csv"
    with open(os.path.join(out_dir, fn), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "scheme", "cand", "sum_c_mbps", "feasible",
                                           "converged", "n_iter", "pcf"]); w.writeheader(); w.writerows(rows)
    print(f"[shape] saved {fn} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
