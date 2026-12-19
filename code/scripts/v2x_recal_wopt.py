# -*- coding: utf-8 -*-
"""v2x_recal_wopt.py —— 重校准标定下的 W-opt（Adam）同协议交叉验证。

与 SCA joint-ρ 主表（v2x_recal_joint_rho.py）**同一候选协议**：
  每状态每方案 9 个候选 ρ = 该方案标量解 + uniform 0.25..0.60；同一 h；取 feasible 最优。

W-opt 预算同旧 zhao_beam_fair：n_restarts=4, n_iter=300（Adam，lr=0.02, pen=300）。
  - RSMA: zb.optimize(gamma0, rho, rho_c=0.5, params=p, h=h, seed=..., n_restarts=4, n_iter=300)
          （rho_c=0.5 与 SCA 的 W0=MRT(rho_c=0.5) 一致）
  - SDMA: zbb.optimize_sdma(...)
  - NOMA: zbb.optimize_noma(...)
seed：同 zhao_beam_fair 的 opt_seed 公式（1000 + seed*100 + ep + 100000*t），逐状态固定。

输出：results/<tag>/part_<k>.csv，每行 = (step, scheme, cand, sum_c_mbps, feasible,
      c_min_ok, p_c_frac, repair_used, time_s, rho)。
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
from src import zhao_beam_baselines as zbb  # noqa: E402

UNIFORMS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=480)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_recal_wopt")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rho-profiles", default=None)
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    z = np.load(args.cache or os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    rp = np.load(args.rho_profiles or os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    H = z["h"]; G = z["gamma0"]
    RHO_SCALAR = {"rsma": rp["rho_rsmaplus"], "sdma": rp["rho_sdma"], "noma": rp["rho_noma_b"]}

    rows = []
    t_start = time.time()
    for i in range(args.start, args.end):
        hi = H[i].copy(); g0i = G[i].copy()
        opt_seed = int(1000 + z["seed"][i] * 100 + z["episode"][i] + 100000 * z["t"][i])
        for scheme in ("rsma", "sdma", "noma"):
            cands = [("scalar", np.asarray(RHO_SCALAR[scheme][i], dtype=float))]
            cands += [(f"u{u:.2f}", np.full(8, u)) for u in UNIFORMS]
            for cname, rho in cands:
                t0 = time.time()
                try:
                    if scheme == "rsma":
                        o = zb.optimize(g0i, rho, rho_c=0.5, params=p, h=hi, seed=opt_seed,
                                        n_restarts=4, n_iter=300)
                    elif scheme == "sdma":
                        o = zbb.optimize_sdma(g0i, rho, params=p, h=hi, seed=opt_seed,
                                              n_restarts=4, n_iter=300)
                    else:
                        o = zbb.optimize_noma(g0i, rho, params=p, h=hi, seed=opt_seed,
                                              n_restarts=4, n_iter=300)
                    ok = bool(o.get("feasible", False)) and bool(o.get("c_min_ok", False))
                    tx = float(o.get("tx_power", 0.0))
                    pcf = float(o.get("p_c", 0.0)) / max(tx, 1e-30)
                    rows.append({"step": i, "scheme": scheme, "cand": cname,
                                 "sum_c_mbps": float(o["sum_c"]) / 1e6,
                                 "feasible": ok,
                                 "c_min_ok": bool(o.get("c_min_ok", False)),
                                 "p_c_frac": pcf,
                                 "repair_used": bool(o.get("repair_used", False)),
                                 "time_s": time.time() - t0,
                                 "rho": ";".join(f"{x:.3f}" for x in rho)})
                except Exception as e:  # noqa: BLE001
                    rows.append({"step": i, "scheme": scheme, "cand": cname,
                                 "sum_c_mbps": float("nan"), "feasible": False,
                                 "c_min_ok": False, "p_c_frac": float("nan"),
                                 "repair_used": False, "time_s": time.time() - t0,
                                 "rho": ";".join(f"{x:.3f}" for x in rho)})
                    print(f"[recal-wopt] ERROR step {i} {scheme} {cname}: {e}", flush=True)
        if (i + 1) % 5 == 0 or i == args.start:
            print(f"[recal-wopt part {args.part}] {i+1}/{args.end} ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[recal-wopt part {args.part}] done {args.start}-{args.end} ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
