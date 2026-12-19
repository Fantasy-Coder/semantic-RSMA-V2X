# -*- coding: utf-8 -*-
"""v2x_recal_sdma_rho_check.py —— 重校准下 SDMA 的 ρ 是否被标量解「锁死」？

重校准 SCA 主表（zhao_recal_sca）里 SDMA=215.4、RSMA=953.4 → 4.43×。
但 SDMA 的 ρ 来自标量解：全 0.25（ρ 外生）。在 p0=0.04 下 ρ=0.25 ⇒
p_comp=0.992 W ⇒ 发射功率只剩 0.008 W —— 这是标量 MRT 下的最优（私有流被
1/M 封顶），但 SCA 波束优化后私有流不再封顶，SDMA 的最优 ρ 可能变。

诊断：固定 6 个状态，把 SDMA 的 ρ 取均匀值扫 0.25→1.0，用 SDMA-SCA 求解，
看它的最优 ρ 是否还是 0.25。若是 → 外生 ρ 无碍；若否 → 需要「joint ρ」。
"""
from __future__ import annotations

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

OUT = os.path.join(CODE, "results", "recal_sdma_rho_check")
os.makedirs(OUT, exist_ok=True)

N = 6
RHO_LIST = [0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]


def main():
    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    z = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    H = z["h"]

    prob_s = zs.SDMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)

    out = {}
    print(f"{'rho':>5} {'p_comp':>8} {'SDMA Σc (Mbps)':>16} {'feas':>6} {'conv':>6}")
    for ru in RHO_LIST:
        rho = np.full(H.shape[1], ru)
        p_comp = p.p0 * float(np.sum(p.load(rho)))
        p_tx = p.P_max - p_comp
        if p_tx <= 0.01:
            print(f"{ru:>5.2f} {p_comp:>8.3f}  INFEASIBLE (p_tx={p_tx:.3f})")
            continue
        sums, feas, conv = [], [], []
        for i in range(N):
            ss = zs.sdma_sca_solve(H[i], rho, params=p, problem=prob_s,
                                   max_iter=30, tol=1e-4, patience=2,
                                   margin_bps=0.0, cmin_margin_bps=200.0, solver_tol=1e-6)
            sums.append(ss["sum_c_mbps"]); feas.append(ss["feasible"]); conv.append(ss["converged"])
        print(f"{ru:>5.2f} {p_comp:>8.3f} {np.mean(sums):>16.1f} {np.mean(feas):>6.2f} {np.mean(conv):>6.2f}")
        out[str(ru)] = {"p_comp": p_comp, "mean_mbps": float(np.mean(sums)),
                        "feasible_rate": float(np.mean(feas))}

    with open(os.path.join(OUT, "sdma_rho_check.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[sdma-rho-check] saved → {OUT}")


if __name__ == "__main__":
    main()
