# -*- coding: utf-8 -*-
"""v2x_sem_bit_feasibility.py —— 比特用户数 × QoS 的可行域热力图。

扫描 (n_bit, QoS_bit) 的所有组合，找到系统的完整可行域。
这回答：多少个比特用户、多高的 QoS，系统还能撑住？
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_feasibility")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
CMIN_SEM = 1e7
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
N_BIT_LIST = [0, 1, 2, 3, 4, 5, 6]  # 比特用户数
QOS_LIST = [1e7, 2e7, 3e7, 4e7, 5e7, 6e7, 8e7]  # 比特 QoS


def solve_one(params, g, n_bit, cmin_bit):
    """给定配置，检查是否可行并返回最优。"""
    n_sem = K - n_bit
    if n_sem <= 0:
        return None  # 全比特，不支持

    sem = list(range(n_sem))
    bit = list(range(n_sem, K))
    cmin = np.full(K, CMIN_SEM)
    if n_bit > 0:
        cmin[bit] = cmin_bit

    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        if n_sem > 0:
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
            x = c / sc
            jain = float(np.sum(x)**2 / (K * np.sum(x**2)))
            if best is None or sc > best["sc"]:
                best = {"sc": sc, "jain": jain, "rho": rho_sem}
    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:8]  # 8 states for speed
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    print("=== 语义-比特可行域 (n_bit × QoS) ===\n")

    # 可行性矩阵
    feas_matrix = np.zeros((len(N_BIT_LIST), len(QOS_LIST)))
    jain_matrix = np.zeros((len(N_BIT_LIST), len(QOS_LIST)))
    sc_matrix = np.zeros((len(N_BIT_LIST), len(QOS_LIST)))

    for i, n_bit in enumerate(N_BIT_LIST):
        for j, cmin_bit in enumerate(QOS_LIST):
            sols = []
            for gi in range(len(gamma0)):
                g = gamma0[gi]
                sol = solve_one(params, g, n_bit, cmin_bit)
                if sol: sols.append(sol)

            if sols and len(sols) >= len(gamma0) * 0.5:  # >50% states feasible
                feas_matrix[i, j] = 1
                jain_matrix[i, j] = np.mean([s["jain"] for s in sols])
                sc_matrix[i, j] = np.mean([s["sc"] for s in sols]) / 1e6

    # 打印热力图
    print("可行域（✓=可行, ✗=不可行）:\n")
    header = "n_bit\\QoS  " + "".join(f"{q/1e6:>6.0f}M" for q in QOS_LIST)
    print(header)
    for i, n_bit in enumerate(N_BIT_LIST):
        row = f"  {n_bit:>3} bit   "
        for j in range(len(QOS_LIST)):
            row += "    ✓ " if feas_matrix[i, j] else "    ✗ "
        print(row)

    print("\nJain 公平指数（可行区域）:\n")
    print(header)
    for i, n_bit in enumerate(N_BIT_LIST):
        row = f"  {n_bit:>3} bit   "
        for j in range(len(QOS_LIST)):
            if feas_matrix[i, j]:
                row += f" {jain_matrix[i, j]:>5.3f}"
            else:
                row += "    —  "
        print(row)

    print("\nΣc 吞吐（可行区域, Mbps）:\n")
    print(header)
    for i, n_bit in enumerate(N_BIT_LIST):
        row = f"  {n_bit:>3} bit   "
        for j in range(len(QOS_LIST)):
            if feas_matrix[i, j]:
                row += f" {sc_matrix[i, j]:>5.1f}"
            else:
                row += "    —  "
        print(row)

    # 保存
    results = {
        "n_bit_list": N_BIT_LIST,
        "qos_list_mbps": [q/1e6 for q in QOS_LIST],
        "feasible": feas_matrix.tolist(),
        "jain": jain_matrix.tolist(),
        "sum_c": sc_matrix.tolist(),
    }
    with open(os.path.join(OUT, "feasibility_map.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[feasibility] saved → {OUT}")


if __name__ == "__main__":
    main()
