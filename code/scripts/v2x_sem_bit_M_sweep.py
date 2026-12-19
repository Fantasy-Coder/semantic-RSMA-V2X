# -*- coding: utf-8 -*-
"""v2x_sem_bit_M_sweep.py —— 天线数 M 对语义-比特共存的影响。

M 越大 → 私有流波束越多自由度 → 比特用户可能通过私有流满足 QoS
→ 公共流需求降低 → Pareto 前沿移动。

扫描 M ∈ {2, 4, 8}，看 Jain 峰值和可行边界如何变化。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_M_sweep")
os.makedirs(OUT, exist_ok=True)

K = 8
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
QOS_LIST = [2e7, 3e7, 4e7, 4.5e7, 5e7, 5.5e7, 6e7, 7e7]


def load_A_fn():
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rg = np.array(d["fit_grid"]["rho"])
            Ag = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rg, Ag, left=Ag[0], right=Ag[-1]))
    return lambda r: 1.0


def solve(params, g, M, A_fn, cmin_bit):
    """给定 M 和比特 QoS，求解。"""
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT] = cmin_bit
    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        rho[SEM] = rho_sem
        p_comp = params.p0 * np.sum(params.load(rho[SEM]))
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
                w = np.zeros(K); w[SEM] = 1/rho[SEM]; w[BIT] = 1.0
                a[int(np.argmax(w))] += remain
            c = np.zeros(K)
            for k in range(K):
                if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
                else: c[k] = a[k]+r_p[k]
            if not np.all(c >= cmin - 1e-6): continue
            sc = float(np.sum(c))
            x = c / sc
            jain = float(np.sum(x)**2 / (K * np.sum(x**2)))
            if best is None or sc > best["sc"]:
                best = {"sc": sc, "jain": jain, "rho": rho_sem}
    return best


def main():
    A_fn = load_A_fn()
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    # 用 SNR 生成不同 M 的信道
    gamma0 = cache["gamma0"][:8]

    print("=== 天线数 M 对语义-比特共存的影响 ===\n")
    print(f"{'M':>3} {'QoS':>5} {'Σc':>8} {'Jain':>7} {'可行':>5} {'ρ':>5}")

    all_results = {}
    for M in [2, 4, 8]:
        params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
        params.M = M
        results_M = []

        for cmin_bit in QOS_LIST:
            sols = []
            for gi in range(len(gamma0)):
                g = gamma0[gi]
                sol = solve(params, g, M, A_fn, cmin_bit)
                if sol: sols.append(sol)

            if sols:
                m_sc = np.mean([s["sc"] for s in sols]) / 1e6
                m_j = np.mean([s["jain"] for s in sols])
                m_r = np.mean([s["rho"] for s in sols])
                n = len(sols)
                print(f"{M:>3} {cmin_bit/1e6:>5.0f} {m_sc:>8.1f} {m_j:>7.3f} {n:>4}/{len(gamma0)} {m_r:>5.2f}")
                results_M.append({"qos": cmin_bit/1e6, "sum_c": m_sc, "jain": m_j,
                                  "rho": m_r, "n": n})
            else:
                print(f"{M:>3} {cmin_bit/1e6:>5.0f}  INFEASIBLE")
        all_results[f"M={M}"] = results_M
        print()

    # 找各 M 的 Jain 峰值
    print("=== Jain 峰值 vs M ===")
    for m_key, results in all_results.items():
        if results:
            best_jain = max(r["jain"] for r in results)
            best_qos = [r["qos"] for r in results if r["jain"] == best_jain][0]
            best_sc = [r["sum_c"] for r in results if r["jain"] == best_jain][0]
            max_qos = max(r["qos"] for r in results)
            print(f"  {m_key}: Jain峰值={best_jain:.3f} @ QoS={best_qos:.0f}M, "
                  f"Σc={best_sc:.1f}Mbps, 最大可行QoS={max_qos:.0f}M")

    with open(os.path.join(OUT, "M_sweep_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[M-sweep] saved → {OUT}")


if __name__ == "__main__":
    main()
