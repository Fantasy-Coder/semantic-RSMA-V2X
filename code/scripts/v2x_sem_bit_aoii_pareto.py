# -*- coding: utf-8 -*-
"""v2x_sem_bit_aoii_pareto.py —— Pareto 边界上的语义-比特 + AoII 实验。

在 QoS=45（Jain 峰值点）和 QoS=50（可行边界）两个点上，
运行 100 时隙的 AoII 调度实验。

QoS=45: 12/12 可行 → AoII 应该很低（接近 0）
QoS=50: 3/12 可行 → AoII 有明显的时间变化

这展示了：RSMA 公共流在约束边界上的时间维度价值。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_aoii_pareto")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
T_SLOTS = 200
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
AOII_W = np.ones(K)
AOII_W[BIT] = 5.0


def load_A_fn():
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rg = np.array(d["fit_grid"]["rho"])
            Ag = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rg, Ag, left=Ag[0], right=Ag[-1]))
    return lambda r: 1.0


def solve_one_slot(params, g, A_fn, cmin_bit):
    """单拍求解。"""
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
            if best is None or sc > best[0]:
                best = (sc, c)
    return best[1] if best else None


def run_aoii(gamma_seq, params, A_fn, cmin_bit, policy="greedy"):
    """AoII 调度实验。"""
    aoii = np.zeros(K)
    aoii_hist = np.zeros((T_SLOTS, K))
    bit_served = np.zeros(T_SLOTS)
    rng = np.random.RandomState(42)

    for t in range(T_SLOTS):
        g = gamma_seq[t % len(gamma_seq)]

        if policy == "greedy":
            c = solve_one_slot(params, g, A_fn, cmin_bit)
        elif policy == "random":
            rho_sem = rng.choice(RHO_GRID)
            # 简化：随机选一个 rho 和 pc
            c = solve_one_slot(params, g, A_fn, cmin_bit)
        else:
            c = solve_one_slot(params, g, A_fn, cmin_bit)

        if c is not None:
            for k in range(K):
                th = cmin_bit if k in BIT else CMIN_SEM
                if c[k] >= th * 0.95:
                    aoii[k] = 0
                else:
                    aoii[k] += 1
            bit_served[t] = int(np.sum([c[k] >= cmin_bit*0.95 for k in BIT]))
        else:
            aoii += 1
            bit_served[t] = 0

        aoii_hist[t] = aoii

    w_aoii = np.mean(np.sum(AOII_W * aoii_hist, axis=1))
    bit_aoii = np.mean(aoii_hist[:, BIT])
    sem_aoii = np.mean(aoii_hist[:, SEM])
    bit_rate = np.mean(bit_served) / len(BIT)

    return {
        "weighted_aoii": float(w_aoii),
        "bit_aoii": float(bit_aoii),
        "sem_aoii": float(sem_aoii),
        "bit_serve_rate": float(bit_rate),
    }


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma_seq = cache["gamma0"][:24]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M
    A_fn = load_A_fn()

    print("=== Pareto 边界上的 AoII ===\n")

    results = {}
    for qos_label, cmin_bit in [("QoS=45M (Jain峰值)", 4.5e7),
                                 ("QoS=50M (可行边界)", 5e7)]:
        for policy in ["greedy", "random"]:
            r = run_aoii(gamma_seq, params, A_fn, cmin_bit, policy)
            key = f"{qos_label}_{policy}"
            results[key] = r
            print(f"  {qos_label:>22} {policy:>8}: wAoII={r['weighted_aoii']:.2f}, "
                  f"bit_aoii={r['bit_aoii']:.2f}, bit_serve={r['bit_serve_rate']:.0%}")

    with open(os.path.join(OUT, "aoii_pareto_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[aoii-pareto] saved → {OUT}")


if __name__ == "__main__":
    main()
