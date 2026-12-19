# -*- coding: utf-8 -*-
"""v2x_sensitivity.py —— 主表结论对自设参数的敏感性：p0 与 cmin 扫描（joint-ρ SCA，24 状态子集）。

对每个 (p0, cmin) 参数点，在 24 个状态上做与 v2 主表同构的 multi-start joint ρ + SCA：
  候选 ρ = 该参数点下的标量解（重算：RSMA+ ref / SDMA / NOMA-B） + uniform {0.25..0.60}
  → SCA（200 轮、功率投影）→ 每状态取 feasible 最优 → 报 RSMA、SDMA、NOMA 与比值。
（不做 per-user 精修，以控制计算量；同协议跨参数点比较。）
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from zhao_v2x_recal_main import solve_scheme  # noqa: E402

UNIFORMS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
MAP = {"rsma": "PSCom-RSMA+ (ref)", "sdma": "PSCom-SDMA", "noma": "PSCom-NOMA-B"}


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
    ap.add_argument("--p0", type=float, default=0.04)
    ap.add_argument("--cmin", type=float, default=1e7)
    ap.add_argument("--states", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    k = f"p0_{args.p0:g}_cmin_{args.cmin:g}"
    p = ZhaoParams(p0=args.p0, c_min=args.cmin); p.M = 4
    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    H = z["h"]; G = z["gamma0"]
    states = [int(x) for x in args.states.split(",") if x.strip() != ""]

    probs = {"rsma": zs.RSMASCAProblem(8, 4, p.B_hz, 1.0),
             "sdma": zs.SDMASCAProblem(8, 4, p.B_hz, 1.0),
             "noma": zs.NOMASCAProblem(8, 4, p.B_hz, 1.0)}

    rows = []
    t0 = time.time()
    for i in states:
        hi = H[i]; gi = G[i]
        for scheme in ("rsma", "sdma", "noma"):
            sol = solve_scheme(p, gi, MAP[scheme])
            cands = []
            if sol is not None:
                cands.append(("scalar", np.asarray(sol["rho"], dtype=float)))
            cands += [(f"u{u:.2f}", np.full(8, u)) for u in UNIFORMS]
            for cname, rho in cands:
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
                    pcf = (float(o["p_c"] / max(o["tx_power"], 1e-30)) if scheme == "rsma"
                           else (0.0 if scheme == "sdma" else 1.0))
                    rows.append({"step": i, "scheme": scheme, "cand": cname,
                                 "sum_c_mbps": float(o["sum_c_mbps"]),
                                 "feasible": bool(o["feasible"]), "converged": bool(o["converged"]),
                                 "n_iter": int(o["n_iter"]), "pcf": pcf})
                except Exception as e:  # noqa: BLE001
                    print(f"[sens] err step {i} {scheme} {cname}: {e}", flush=True)
        if (i + 1) % 4 == 0:
            print(f"[sens {k} part {args.part}] {i+1}/{len(states)} ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"{k}_part{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "scheme", "cand", "sum_c_mbps", "feasible",
                                           "converged", "n_iter", "pcf"])
        w.writeheader(); w.writerows(rows)
    print(f"[sens {k} part {args.part}] saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
