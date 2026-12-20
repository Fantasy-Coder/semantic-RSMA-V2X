# -*- coding: utf-8 -*-
"""v2x_recal_refine.py —— 在 v2 主表 best ρ 之上做「逐用户 ρ 精修」（Alg1 ↔ SCA 交替）。

动机（第十轮后 A3）：v2 的 joint ρ 只是 9 点候选（uniform + 标量混合解）。取 v2 每状态的
最优 ρ 作为起点，做 Algorithm 1 ↔ SCA 的交替精修，允许**逐用户非均匀**的 ρ：
    给定 SCA 解 (a, r_p, p_tx) → alg1_rho(a, r_p, p_tx) → 新 ρ → SCA → …
（SDMA 用 a=0 的同一 Alg1 步骤；NOMA 的 SCA 未启动，不动。）

对 RSMA 与 SDMA 用**同一精修规则**（同轮数上限、同停止条件）；记录每轮 sum_c / ρ，
取整个轨迹里 feasible 且 Σc 最大的解。

用法：python v2x_recal_refine.py --start 0 --end 60 --part 0 --tag zhao_recal_refine_v3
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
from src import zhao_alg3 as za  # noqa: E402

SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
MAX_ROUNDS = 4


def cand_rho(cand, scalar_rho, k=8):
    if cand == "scalar":
        return np.asarray(scalar_rho, dtype=float)
    return np.full(k, float(cand[1:]))


def main():
    global MAX_ROUNDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=480)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_recal_refine_v3")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rho-profiles", default=None)
    ap.add_argument("--bench", default=None)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    args = ap.parse_args()
    MAX_ROUNDS = int(args.max_rounds)

    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
    z = np.load(args.cache or os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    rp = np.load(args.rho_profiles or os.path.join(CODE, "results", "zhao_v2x_recal", "rho_profiles.npz"))
    bench = {int(r["step"]): r for r in csv.DictReader(
        open(args.bench or os.path.join(CODE, "results", "zhao_recal_joint_rho_v2", "bench.csv"),
             encoding="utf-8-sig"))}
    H = z["h"]; G = z["gamma0"]
    prob_r = zs.RSMASCAProblem(8, 4, p.B_hz, 1.0)
    prob_s = zs.SDMASCAProblem(8, 4, p.B_hz, 1.0)

    rows = []
    t_start = time.time()
    for i in range(args.start, args.end):
        hi = H[i]; gi = G[i]
        for scheme in ("rsma", "sdma"):
            cand = bench[i][f"{scheme}_cand"]
            rho = cand_rho(cand, rp["rho_rsmaplus" if scheme == "rsma" else "rho_sdma"][i])
            rounds = []  # list of (sum_c, rho is same?)
            best = None
            for k in range(0, MAX_ROUNDS + 1):
                if scheme == "rsma":
                    mr = zb.mrt_realized(gi, hi, rho, rho_c=0.5, params=p)
                    o = zs.sca_solve(hi, rho, params=p, problem=prob_r, W0=mr["W"], **SCA_KW)
                else:
                    o = zs.sdma_sca_solve(hi, rho, params=p, problem=prob_s, **SCA_KW)
                val = float(o["sum_c_mbps"]); ok = bool(o["feasible"])
                rounds.append(val)
                if ok and (best is None or val > best["sum_c_mbps"]):
                    best = {"sum_c_mbps": val, "rho": rho.copy(), "round": k}
                # Alg1 更新（RSMA 用 a；SDMA 用 a=0）
                a = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(8)
                a1 = za.alg1_rho(a, np.asarray(o["r_p"], dtype=float), float(o["tx_power"]), params=p)
                rho_new = np.asarray(a1["rho"], dtype=float)
                if np.allclose(rho_new, rho, atol=1e-6):
                    break
                rho = rho_new
            rows.append({"step": i, "scheme": scheme, "start_cand": cand,
                         "v2_mbps": float(bench[i][f"{scheme}_mbps"]),
                         "best_mbps": best["sum_c_mbps"], "best_round": best["round"],
                         "rounds": ";".join(f"{x:.1f}" for x in rounds),
                         "rho_final": ";".join(f"{x:.3f}" for x in best["rho"]),
                         "rho_unique": int(len(np.unique(np.round(best["rho"], 3)))),
                         "time_s": time.time() - t_start})
        if (i + 1) % 10 == 0 or i == args.start:
            print(f"[refine part {args.part}] {i+1}/{args.end} ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[refine part {args.part}] done ({time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
