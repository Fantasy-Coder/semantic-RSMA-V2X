# -*- coding: utf-8 -*-
"""v2x_recal_joint_rho.py —— 重校准标定下 multi-start joint（ρ → SCA）主表。

背景：重校准 SCA 主表（zhao_recal_sca）用「外生 ρ（来自标量解）」→ 发现
  - SDMA 的标量解 ρ=0.25 在 p0=0.04 下把 p_tx 锁死到 0.008 W；uniform ρ=0.4 给 566（vs 215）
  - RSMA 的标量 ρ 在 SCA 下也非最优（state0 uniform 0.3 → 1082 > 953.7）
  - Alg1↔SCA 交替是局部不动点（需多起点）
所以主表必须对三个方案用同一套多起点 ρ 搜索（joint ρ）。

协议（三个方案完全一致）：
  candidates = [该方案的标量解 ρ, uniform 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
  对每个 candidate：SCA（同参数：max_iter=30, tol=1e-4, patience=2, margin_bps=1000,
  cmin_margin_bps=200, solver_tol=1e-6；RSMA W0=MRT-realized rho_c=0.5；SDMA/NOMA 同旧实现）
  取每状态 «feasible 且 Σc 最大» 的候选作为该状态的最优 joint 解。

按状态区间分片（--start/--end），可多进程并行；输出 part_{part}.csv。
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
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

UNIFORMS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)


def _noma_candidates(h, rho, params, Ptx):
    h = np.asarray(h, dtype=complex)
    g = np.sum(np.abs(h) ** 2, axis=1)
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    cands = []
    j = int(np.argmin(g))
    cands.append(("mrt_weakest", np.sqrt(Ptx) * hn[j]))
    v = hn.sum(axis=0)
    cands.append(("sum_unit", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    wgt = 1.0 / np.sqrt(np.maximum(g, 1e-12))
    v = (hn * wgt[:, None]).sum(axis=0)
    cands.append(("sum_invsqrt", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=480)
    ap.add_argument("--tag", default="zhao_recal_joint_rho")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--cache", default=None, help="默认 results/zhao_beam_fair/cache.npz")
    ap.add_argument("--rho-profiles", default=None, help="默认 results/zhao_v2x_recal/rho_profiles.npz")
    ap.add_argument("--uniforms", default=None, help="逗号分隔 uniform 候选；缺省 0.25..0.60 全 8 个")
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    cache_path = args.cache or os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz")
    rho_path = args.rho_profiles or os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz")
    z = np.load(cache_path)
    rp = np.load(rho_path)
    H = z["h"]; G = z["gamma0"]
    RHO_SCALAR = {"rsma": rp["rho_rsmaplus"], "sdma": rp["rho_sdma"], "noma": rp["rho_noma_b"]}
    uniforms = ([float(x) for x in args.uniforms.split(",")] if args.uniforms else UNIFORMS)

    prob = {"rsma": zs.RSMASCAProblem(8, 4, p.B_hz, 1.0),
            "sdma": zs.SDMASCAProblem(8, 4, p.B_hz, 1.0),
            "noma": zs.NOMASCAProblem(8, 4, p.B_hz, 1.0)}

    rows = []
    t_start = time.time()
    for i in range(args.start, args.end):
        hi = H[i].copy(); g0i = G[i].copy()
        for scheme in ("rsma", "sdma", "noma"):
            cands = [("scalar", np.asarray(RHO_SCALAR[scheme][i], dtype=float))]
            cands += [(f"u{u:.2f}", np.full(8, u)) for u in uniforms]
            for cname, rho in cands:
                t0 = time.time()
                if scheme == "rsma":
                    mr = zb.mrt_realized(g0i, hi, rho, rho_c=0.5, params=p)
                    o = zs.sca_solve(hi, rho, params=p, problem=prob["rsma"], W0=mr["W"], **SCA_KW)
                    val = o["sum_c_mbps"]; ok = bool(o["feasible"]); conv = bool(o["converged"])
                    nit = int(o["n_iter"]); pcf = float(o["p_c"] / max(o["tx_power"], 1e-30))
                elif scheme == "sdma":
                    o = zs.sdma_sca_solve(hi, rho, params=p, problem=prob["sdma"], **SCA_KW)
                    val = o["sum_c_mbps"]; ok = bool(o["feasible"]); conv = bool(o["converged"])
                    nit = int(o["n_iter"]); pcf = 0.0
                else:
                    Ptx_n = p.P_max - p.p0 * float(np.sum(p.load(rho)))
                    w0_best, _ = zs._mrt_noma_init(hi, rho, p, Ptx_n, 1.0)
                    starts = [("best_mrt", w0_best)] + _noma_candidates(hi, rho, p, Ptx_n)
                    res = []
                    for nm, w0 in starts:
                        oo = zs.noma_sca_solve(hi, rho, params=p, problem=prob["noma"], W0=w0,
                                               max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                               patience=SCA_KW["patience"], margin_bps=0.0,
                                               cmin_margin_bps=0.0, solver_tol=SCA_KW["solver_tol"])
                        res.append(oo)
                    nf = [x for x in res if x["feasible"]]
                    o = max(nf, key=lambda x: x["sum_c_mbps"]) if nf else max(res, key=lambda x: x["sum_c_mbps"])
                    val = o["sum_c_mbps"]; ok = bool(o["feasible"]); conv = bool(o["converged"])
                    nit = int(o["n_iter"]); pcf = 1.0
                rows.append({"step": i, "seed": int(z["seed"][i]) if "seed" in z.files else "",
                             "scheme": scheme, "cand": cname,
                             "sum_c_mbps": float(val), "feasible": ok, "converged": conv,
                             "n_iter": nit, "pcf": pcf, "time_s": time.time() - t0,
                             "n_proj": int(o.get("n_power_projected", 0)),
                             "rho": ";".join(f"{x:.3f}" for x in rho)})
        if (i + 1) % 5 == 0 or i == args.start:
            print(f"[joint part {args.part}] {i+1}/{args.end} ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[joint part {args.part}] done {args.start}-{args.end} ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
