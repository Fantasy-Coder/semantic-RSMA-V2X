# -*- coding: utf-8 -*-
"""v2x_sem_bit_pareto.py —— 语义-比特共存的 Pareto 前沿。

扫描比特用户 QoS（从 10 到 60 Mbps），对每个 QoS 值求解最优配置，
画出吞吐 vs 公平的完整 Pareto 前沿。

这回答：RSMA 公共流能否让系统在效率-公平权衡的任何点上运行？
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_pareto")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
B_HZ = 10e6
PC_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
# 比特 QoS 扫描
BIT_QOS_LIST = [1e7, 2e7, 3e7, 4e7, 4.5e7, 5e7, 5.5e7, 6e7]


def load_A_fn():
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rho_g = np.array(d["fit_grid"]["rho"])
            A_g = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rho_g, A_g, left=A_g[0], right=A_g[-1]))
    return lambda r: 1.0


def solve_pareto_point(params, g, A_fn, cmin_bit):
    """对一个比特 QoS 值求最优解。"""
    rho_arr_sem = RHO_GRID
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT] = cmin_bit

    best = None
    for rho_sem in rho_arr_sem:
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
                weight = np.zeros(K)
                weight[SEM] = 1.0 / rho[SEM]
                weight[BIT] = 1.0
                a[int(np.argmax(weight))] += remain

            c = np.zeros(K)
            for k in range(K):
                if k in SEM: c[k] = (a[k] + r_p[k]) / rho[k]
                else: c[k] = a[k] + r_p[k]

            if not np.all(c >= cmin - 1e-6): continue

            sum_c = float(np.sum(c))
            acc = np.array([A_fn(rho[k]) if k in SEM else 1.0 for k in range(K)])
            s_r = float(np.sum(acc * c))
            x = c / max(np.sum(c), 1e-12)
            jain = float(np.sum(x)**2 / (K * np.sum(x**2)))

            if best is None or sum_c > best["sum_c"]:
                best = {"sum_c": sum_c, "s_r": s_r, "jain": jain,
                        "rho_sem": rho_sem, "pc": pc, "p_comp": p_comp,
                        "min_c": float(np.min(c))}
    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:12]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M
    A_fn = load_A_fn()

    print("=== 语义-比特 Pareto 前沿 ===\n")
    print(f"{'QoS_bit':>8} {'Σc':>8} {'S-R':>8} {'Jain':>7} {'ρ_sem':>6} {'可行':>5}")

    pareto_points = []
    for cmin_bit in BIT_QOS_LIST:
        sols = []
        for gi in range(len(gamma0)):
            g = gamma0[gi]
            sol = solve_pareto_point(params, g, A_fn, cmin_bit)
            if sol: sols.append(sol)

        if sols:
            m_sc = np.mean([s["sum_c"] for s in sols]) / 1e6
            m_sr = np.mean([s["s_r"] for s in sols]) / 1e6
            m_j = np.mean([s["jain"] for s in sols])
            m_r = np.mean([s["rho_sem"] for s in sols])
            n = len(sols)
            print(f"{cmin_bit/1e6:>8.0f} {m_sc:>8.1f} {m_sr:>8.1f} {m_j:>7.3f} {m_r:>6.2f} {n:>4}/{len(gamma0)}")
            pareto_points.append({
                "qos_bit_mbps": cmin_bit/1e6, "sum_c_mbps": m_sc,
                "s_r_mbps": m_sr, "jain": m_j, "rho_sem": m_r,
                "n_feasible": n,
            })
        else:
            print(f"{cmin_bit/1e6:>8.0f}  INFEASIBLE")

    with open(os.path.join(OUT, "pareto_results.json"), "w") as f:
        json.dump(pareto_points, f, indent=2)
    print(f"\n[pareto] saved → {OUT}")


if __name__ == "__main__":
    main()
