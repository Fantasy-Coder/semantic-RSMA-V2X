# -*- coding: utf-8 -*-
"""v2x_csit_pc_baseline.py —— CSIT 的"固定 p_c"便宜基线（分离 SAA 优化的价值 vs 功率移向公共流）。

对 24-seed 分层的 120 个状态（与 zhao_robust_csit_seed 相同，σ²=.25）：
  对每个 c ∈ {0.2,0.3,...,0.9,0.95}：固定 p_c=c（fixed_rho_c=True），在 ĥ 上做标称 W-opt
  （同 4 起点×300 步 Adam、同初始化、同 ρ=v3），再在 200 个独立误差样本上算遍历期望 Σc、可行率。
对照：标称（p_c 自由）= 278.9；SAA 鲁棒 = 434.7。
若"某固定 c"就能拿到 ≈434.7，则 SAA 的贡献主要是"把功率挪向公共流"；若拿不到，则是 SAA 优化本身有价值。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
sys.path.insert(0, SCRIPTS)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_robust as zr  # noqa: E402
import v2x_robust_csit_seed as cs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma2", type=float, default=0.25)
    ap.add_argument("--parts", type=int, default=6)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--tag", default="zhao_csit_pc_baseline")
    ap.add_argument("--c-grid", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95")
    args = ap.parse_args()

    out_dir = os.path.join(CODE, "results", args.tag); os.makedirs(out_dir, exist_ok=True)
    p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
    states = cs.build_states()
    states = [st for k, st in enumerate(states) if k % args.parts == args.part]
    c_grid = [float(x) for x in args.c_grid.split(",")]
    s2 = args.sigma2
    rows = []
    t0 = time.time()
    for st in states:
        i = st["seed"] * 10 + st["local"]
        h_true = st["h"]; g = st["gamma0"]; rho = st["rho"]["rsma"]
        h_hat = np.sqrt(1.0 - s2) * h_true
        alpha_eff = float(np.sqrt(s2 / (1.0 - s2)))
        for c in c_grid:
            o = zb.optimize(g, rho, rho_c=c, params=p, h=h_hat, seed=1000 + i,
                            n_restarts=4, n_iter=300, fixed_rho_c=True)
            W = o["W"]
            ev = zr.evaluate_candidates("rsma", h_hat, rho, [W], alpha_eff, 200,
                                        seed=7000 + i, params=p)
            rows.append({"seed": st["seed"], "local": st["local"], "sigma2": s2, "c": c,
                         "ergodic_sum_c": ev["ergodic_sum_c"][0],
                         "feasible_rate": ev["feasible_rate"][0],
                         "p_c_actual": ev["p_c"][0]})
        print(f"[pc-base part {args.part}] seed {st['seed']} local {st['local']} ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(out_dir, f"part_{args.part}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[pc-base part {args.part}] saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
