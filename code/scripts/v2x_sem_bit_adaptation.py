# -*- coding: utf-8 -*-
"""v2x_sem_bit_adaptation.py —— 资源分配策略随流量混合比的自适应。

核心问题：当我们从全语义逐步过渡到混合语义-比特时，
系统的最优资源分配策略（ρ_sem, p_comp, p_c）如何变化？

这展示了 RSMA 的"资源分配自适应能力"。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_adaptation")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
CMIN_SEM = 1e7
CMIN_BIT = 3e7  # 固定 QoS=30M
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
N_BIT_LIST = [0, 1, 2, 3, 4, 5, 6]


def load_A_fn():
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rg = np.array(d["fit_grid"]["rho"])
            Ag = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rg, Ag, left=Ag[0], right=Ag[-1]))
    return lambda r: 1.0


def main():
    A_fn = load_A_fn()
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:8]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    print("=== 资源分配策略随流量混合比的自适应 ===\n")
    print(f"固定 QoS: 语义 10M, 比特 30M\n")
    print(f"{'n_bit':>5} {'n_sem':>5} {'ρ_sem':>6} {'p_comp':>7} {'p_tx':>6} "
          f"{'p_c':>5} {'Σc':>8} {'S-R':>8} {'Jain':>6} {'sem均':>7} {'bit均':>7}")

    results = []
    for n_bit in N_BIT_LIST:
        n_sem = K - n_bit
        if n_sem <= 0: continue

        sem = list(range(n_sem))
        bit = list(range(n_sem, K))
        cmin = np.full(K, CMIN_SEM)
        if n_bit > 0: cmin[bit] = CMIN_BIT

        sols = []
        for gi in range(len(gamma0)):
            g = gamma0[gi]
            best = None
            for rho_sem in RHO_GRID:
                rho = np.ones(K)
                rho[sem] = rho_sem
                p_comp = params.p0 * np.sum(params.load(rho[sem])) if sem else 0
                if p_comp >= params.P_max: continue
                p_tx = params.P_max - p_comp
                if p_tx <= 0.01: continue
                for pc in PC_GRID:
                    p_c = pc * p_tx
                    p_k = np.full(K, (p_tx - p_c) / K)
                    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
                    a_lo = np.maximum(0.0, cmin * rho - r_p)
                    if float(np.sum(a_lo)) > r_0c + 1e-6: continue
                    a = a_lo.copy()
                    remain = r_0c - float(np.sum(a_lo))
                    if remain > 0:
                        w = np.ones(K)
                        if sem: w[sem] = 1/rho[sem]
                        a[int(np.argmax(w))] += remain
                    c = np.zeros(K)
                    for k in range(K):
                        if k in sem: c[k] = (a[k]+r_p[k])/rho[k]
                        else: c[k] = a[k]+r_p[k]
                    if not np.all(c >= cmin - 1e-6): continue
                    sc = float(np.sum(c))
                    if best is None or sc > best["sc"]:
                        acc = np.array([A_fn(rho[k]) if k in sem else 1.0 for k in range(K)])
                        s_r = float(np.sum(acc * c))
                        x = c / sc
                        jain = float(np.sum(x)**2 / (K * np.sum(x**2)))
                        best = {"sc": sc, "sr": s_r, "jain": jain,
                                "rho": rho_sem, "pc": pc, "pcomp": p_comp,
                                "ptx": p_tx, "c": c}
            if best: sols.append(best)

        if sols:
            m_rho = np.mean([s["rho"] for s in sols])
            m_pcomp = np.mean([s["pcomp"] for s in sols])
            m_ptx = np.mean([s["ptx"] for s in sols])
            m_pc = np.mean([s["pc"] for s in sols])
            m_sc = np.mean([s["sc"] for s in sols]) / 1e6
            m_sr = np.mean([s["sr"] for s in sols]) / 1e6
            m_jain = np.mean([s["jain"] for s in sols])
            sem_avg = np.mean([np.mean(s["c"][:n_sem]) for s in sols]) / 1e6 if n_sem > 0 else 0
            bit_avg = np.mean([np.mean(s["c"][n_sem:]) for s in sols]) / 1e6 if n_bit > 0 else 0

            print(f"{n_bit:>5} {n_sem:>5} {m_rho:>6.2f} {m_pcomp:>7.3f} {m_ptx:>6.3f} "
                  f"{m_pc:>5.2f} {m_sc:>8.1f} {m_sr:>8.1f} {m_jain:>6.3f} "
                  f"{sem_avg:>7.1f} {bit_avg:>7.1f}")
            results.append({
                "n_bit": n_bit, "n_sem": n_sem, "rho_sem": m_rho,
                "p_comp": m_pcomp, "p_tx": m_ptx, "p_c": m_pc,
                "sum_c": m_sc, "s_r": m_sr, "jain": m_jain,
                "sem_avg": sem_avg, "bit_avg": bit_avg,
            })

    with open(os.path.join(OUT, "adaptation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[adaptation] saved → {OUT}")


if __name__ == "__main__":
    main()
