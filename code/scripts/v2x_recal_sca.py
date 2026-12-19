# -*- coding: utf-8 -*-
"""v2x_recal_sca.py —— 重校准标定（p0=0.04 W, c_min=1e7）下的 SCA 主表。

背景：旧主表（zhao_sca_K8_v2x）在定标前参数（p0=0.005, cmin=2e5）下跑；
重校准标量表（zhao_v2x_recal）在 p0=0.04/cmin=1e7 下跑——两套标定并存是审稿
致命问题。本脚本在**重校准标定**下重跑 SCA，使主表与标量表同口径。

输入：
  results/zhao_beam_fair/cache.npz     —— 480 步的 h/gamma0（与重校准主表同一环境
                                          种子序列；已验证 gamma0 与 env 完全一致）
  results/zhao_v2x_recal/rho_profiles.npz —— v2x_recal_rho_dump.py 导出的重校准
                                          逐状态 ρ（RSMA+ ref / SDMA / NOMA-B）
设置：ZhaoParams(p0=0.04, c_min=1e7)，Pmax=1 W，B=10 MHz，M=4，K=8；
      与旧 zhao_sca_bench.run_v2x 同一 SCA 实现（式(43)+Alg.2，cvxpy/Clarabel）。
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
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

OUT = os.path.join(CODE, "results", "zhao_recal_sca")
os.makedirs(OUT, exist_ok=True)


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
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pc-frac-init", type=float, default=0.5)
    ap.add_argument("--max-iter", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--margin-bps", type=float, default=1000.0)
    ap.add_argument("--cmin-margin-bps", type=float, default=200.0)
    ap.add_argument("--solver-tol", type=float, default=1e-6)
    ap.add_argument("--tag", default="zhao_recal_sca")
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4

    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    rp = np.load(os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    H = z["h"]
    gamma0 = z["gamma0"]
    N = int(args.limit) if args.limit else H.shape[0]

    rho_r_all = rp["rho_rsmaplus"]
    rho_s_all = rp["rho_sdma"]
    rho_n_all = rp["rho_noma_b"]
    assert rho_r_all.shape == (480, 8), rho_r_all.shape
    assert not np.isnan(rho_r_all[:N]).any()

    print(f"[recal-sca] N={N} K={H.shape[1]} M={H.shape[2]}; p0={p.p0}, cmin={p.c_min}; "
          f"pc_frac_init={args.pc_frac_init}", flush=True)

    prob_r = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_s = zs.SDMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_n = zs.NOMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)

    rows = []
    t_start = time.time()
    for i in range(N):
        hi = H[i].copy()
        g0i = gamma0[i].copy()
        rho_r = np.asarray(rho_r_all[i], dtype=float)
        rho_s = np.asarray(rho_s_all[i], dtype=float)
        rho_n = np.asarray(rho_n_all[i], dtype=float)

        # --- RSMA-SCA ---
        t0 = time.time()
        mr_r = zb.mrt_realized(g0i, hi, rho_r, rho_c=float(args.pc_frac_init), params=p)
        rs = zs.sca_solve(hi, rho_r, params=p, problem=prob_r, W0=mr_r["W"],
                          max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                          margin_bps=args.margin_bps, cmin_margin_bps=args.cmin_margin_bps,
                          solver_tol=args.solver_tol)
        tr = time.time() - t0

        # --- SDMA-SCA ---
        t0 = time.time()
        ss = zs.sdma_sca_solve(hi, rho_s, params=p, problem=prob_s,
                               max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                               margin_bps=0.0, cmin_margin_bps=args.cmin_margin_bps,
                               solver_tol=args.solver_tol)
        ts = time.time() - t0

        # --- NOMA-SCA（best MRT + 3 deterministic starts）---
        t0 = time.time()
        Ptx_n = p.P_max - p.p0 * float(np.sum(p.load(rho_n)))
        w0_best, _ = zs._mrt_noma_init(hi, rho_n, p, Ptx_n, 1.0)
        cands = [("best_mrt", w0_best)] + _noma_candidates(hi, rho_n, p, Ptx_n)
        nres = []
        for nm, w0 in cands:
            o = zs.noma_sca_solve(hi, rho_n, params=p, problem=prob_n, W0=w0,
                                  max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                                  margin_bps=0.0, cmin_margin_bps=0.0,
                                  solver_tol=args.solver_tol)
            o["start_name"] = nm
            nres.append(o)
        nf = [o for o in nres if o["feasible"]]
        ns = max(nf, key=lambda o: o["sum_c_mbps"]) if nf else max(nres, key=lambda o: o["sum_c_mbps"])
        tn = time.time() - t0

        rows.append({
            "step": i, "seed": int(z["seed"][i]), "episode": int(z["episode"][i]), "t": int(z["t"][i]),
            "rsma_sca_mbps": rs["sum_c_mbps"], "rsma_sca_feasible": rs["feasible"],
            "rsma_sca_cmin_ok": rs["c_min_ok"], "rsma_sca_converged": rs["converged"],
            "rsma_sca_n_iter": rs["n_iter"], "rsma_sca_pcf": rs["p_c"] / max(rs["tx_power"], 1e-30),
            "rsma_sca_time_s": tr,
            "sdma_sca_mbps": ss["sum_c_mbps"], "sdma_sca_feasible": ss["feasible"],
            "sdma_sca_cmin_ok": ss["c_min_ok"], "sdma_sca_converged": ss["converged"],
            "sdma_sca_n_iter": ss["n_iter"], "sdma_sca_time_s": ts,
            "noma_sca_mbps": ns["sum_c_mbps"], "noma_sca_feasible": ns["feasible"],
            "noma_sca_cmin_ok": ns["c_min_ok"], "noma_sca_converged": ns["converged"],
            "noma_sca_best_start": ns.get("start_name", ""),
            "noma_sca_n_feasible_starts": int(sum(1 for o in nres if o["feasible"])),
            "noma_sca_time_s": tn,
        })

        if (i + 1) % 30 == 0 or i == 0 or i == N - 1:
            print(f"[recal-sca {i+1:3d}/{N}] RSMA sca={rs['sum_c_mbps']:7.1f}(f={rs['feasible']},"
                  f"conv={rs['converged']}) | SDMA={ss['sum_c_mbps']:7.1f} | "
                  f"NOMA={ns['sum_c_mbps']:7.1f}(feasstarts={sum(1 for o in nres if o['feasible'])}) | "
                  f"{time.time()-t_start:.0f}s", flush=True)

    with open(os.path.join(out_dir, "bench.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # 汇总
    def col(k):
        return np.array([float(r[k]) for r in rows], dtype=float)

    summary = []
    for name, pref in [("rsma", "rsma_sca"), ("sdma", "sdma_sca"), ("noma", "noma_sca")]:
        v = col(pref + "_mbps")
        conv = np.array([r[pref + "_converged"] for r in rows]).astype(float)
        feas = np.array([r[pref + "_feasible"] for r in rows]).astype(float)
        summary.append({
            "method": name, "n": int(len(v)), "mean_mbps": float(np.mean(v)),
            "std_mbps": float(np.std(v, ddof=1)), "median": float(np.median(v)),
            "feasible_rate": float(np.mean(feas)), "converged_rate": float(np.mean(conv)),
        })
        print(f"{name:>6} mean={np.mean(v):7.1f} std={np.std(v, ddof=1):6.1f} "
              f"feas={np.mean(feas):.3f} conv={np.mean(conv):.3f}")
    print("RSMA/SDMA =", float(np.mean(col("rsma_sca_mbps")) / np.mean(col("sdma_sca_mbps"))))
    print("RSMA/NOMA =", float(np.mean(col("rsma_sca_mbps")) / np.mean(col("noma_sca_mbps"))))

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[recal-sca] saved → {out_dir} ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
