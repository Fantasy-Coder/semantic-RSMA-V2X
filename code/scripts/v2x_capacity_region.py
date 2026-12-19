# -*- coding: utf-8 -*-
"""v2x_capacity_region.py —— M × n_bit × QoS 联合容量域。

三维扫描：天线数 M ∈ {2,4,8} × 比特用户数 n_bit ∈ {0..6} × QoS
输出：每个 M 的 (n_bit, QoS) 可行域热力图

这回答："有 M 根天线，能服务多少比特用户，QoS 多高？"
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "capacity_region")
os.makedirs(OUT, exist_ok=True)

K = 8
CMIN_SEM = 1e7
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
N_BIT_LIST = [0, 1, 2, 3, 4, 5, 6]
QOS_LIST = [1e7, 2e7, 3e7, 4e7, 5e7, 6e7, 8e7]
M_LIST = [2, 4, 8]


def solve(params, g, n_bit, cmin_bit):
    n_sem = K - n_bit
    if n_sem <= 0: return None
    sem = list(range(n_sem))
    bit = list(range(n_sem, K))
    cmin = np.full(K, CMIN_SEM)
    if n_bit > 0: cmin[bit] = cmin_bit

    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        rho[sem] = rho_sem
        p_comp = params.p0 * np.sum(params.load(rho[sem]))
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
            if best is None or sc > best:
                best = sc
    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:6]  # fewer states for speed

    print("=== M × n_bit × QoS 联合容量域 ===\n")

    all_results = {}
    for M in M_LIST:
        params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
        params.M = M

        feas = np.zeros((len(N_BIT_LIST), len(QOS_LIST)))
        for i, n_bit in enumerate(N_BIT_LIST):
            for j, cmin_bit in enumerate(QOS_LIST):
                count = 0
                for gi in range(len(gamma0)):
                    g = gamma0[gi]
                    sol = solve(params, g, n_bit, cmin_bit)
                    if sol: count += 1
                feas[i, j] = count / len(gamma0)

        # 找每个 n_bit 的最大可行 QoS
        max_qos = []
        for i, n_bit in enumerate(N_BIT_LIST):
            mq = 0
            for j, q in enumerate(QOS_LIST):
                if feas[i, j] >= 0.5:
                    mq = q / 1e6
            max_qos.append(mq)

        print(f"--- M={M} ---")
        print(f"  n_bit: {N_BIT_LIST}")
        print(f"  max_QoS (Mbps): {max_qos}")
        print()

        all_results[f"M={M}"] = {
            "n_bit_list": N_BIT_LIST,
            "qos_list": [q/1e6 for q in QOS_LIST],
            "feasible_rate": feas.tolist(),
            "max_qos_per_nbit": max_qos,
        }

    # 保存
    with open(os.path.join(OUT, "capacity_region.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[capacity] saved → {OUT}")


if __name__ == "__main__":
    main()
