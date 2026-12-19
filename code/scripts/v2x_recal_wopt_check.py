# -*- coding: utf-8 -*-
"""v2x_recal_wopt_check.py —— 重校准 W-opt 对账（与 SCA 主表 v2 选中的同一 ρ）。

对每个状态：取 SCA joint-ρ 主表 v2 被选中的候选（bench.csv 的 *_cand），
用**同一 ρ**、同一 h、同一标定跑 W-opt（Adam，4 起点×300 步，RSMA rho_c=0.5），
比较 W-opt 与 SCA 的 Σc 和 RSMA/SDMA 比值。

用法：python v2x_recal_wopt_check.py --start 0 --end 60 --part 0 --tag zhao_recal_wopt_check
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


def rho_of(cand, k):
    u = float(cand[1:]) if cand.startswith("u") else None
    return None if u is None else np.full(k, u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=480)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_recal_wopt_check")
    args = ap.parse_args()
    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    rp = np.load(os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    bench = {int(r["step"]): r for r in csv.DictReader(
        open(os.path.join(CODE, "results", "zhao_recal_joint_rho_v2", "bench.csv"), encoding="utf-8-sig"))}
    H = z["h"]; G = z["gamma0"]

    rows = []
    t0 = time.time()
    for i in range(args.start, args.end):
        hi = H[i]; gi = G[i]
        b = bench[i]
        seed = int(1000 + z["seed"][i] * 100 + z["episode"][i] + 100000 * z["t"][i])
        for scheme in ("rsma", "sdma", "noma"):
            cand = b[f"{scheme}_cand"]
            if cand == "scalar":
                rho = np.asarray({"rsma": rp["rho_rsmaplus"], "sdma": rp["rho_sdma"],
                                  "noma": rp["rho_noma_b"]}[scheme][i], dtype=float)
            else:
                rho = rho_of(cand, 8)
            t1 = time.time()
            if scheme == "rsma":
                o = zb.optimize(gi, rho, rho_c=0.5, params=p, h=hi, seed=seed,
                                n_restarts=4, n_iter=300)
            elif scheme == "sdma":
                o = zbb.optimize_sdma(gi, rho, params=p, h=hi, seed=seed,
                                      n_restarts=4, n_iter=300)
            else:
                o = zbb.optimize_noma(gi, rho, params=p, h=hi, seed=seed,
                                      n_restarts=4, n_iter=300)
            rows.append({"step": i, "scheme": scheme, "cand": cand,
                         "sca_mbps": float(b[f"{scheme}_mbps"]),
                         "wopt_mbps": float(o["sum_c"]) / 1e6,
                         "wopt_feasible": bool(o.get("feasible", False)) and bool(o.get("c_min_ok", False)),
                         "wopt_pcf": float(o.get("p_c", 0.0)) / max(float(o.get("tx_power", 0.0)), 1e-30),
                         "time_s": time.time() - t1})
        if (i + 1) % 10 == 0 or i == args.start:
            print(f"[wopt-check part {args.part}] {i+1}/{args.end} ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[wopt-check part {args.part}] done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
