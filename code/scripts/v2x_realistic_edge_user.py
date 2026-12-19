# -*- coding: utf-8 -*-
"""v2x_realistic_edge_user.py —— 现实场景：均匀小区 + 边缘用户。

原始 V2X：7 个用户 34-56 dB（均匀高 SNR）
加入：1 个边缘用户 15-20 dB（弯道遮挡/远距离）

问题：一个边缘用户能否激活逐用户优化？
如果可以 → 现实 V2X（大部分近+少数远）天然适合逐用户
如果不可以 → 需要更多样化的 SNR 分布
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))

from src.zhao import ZhaoParams
from v2x_snr_diverse_v2 import A_steep, RHO_GRID

OUT = os.path.join(CODE, "results", "realistic_edge")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
A_MIN = 0.60
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def solve(params, snr_db, mode="per_user"):
    snr_linear = 10 ** (np.asarray(snr_db) / 10)

    rho_pu = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_steep(r, snr_db[k]) >= A_MIN:
                rho_pu[k] = r
                break

    if mode == "uniform":
        rho_arr = np.full(K, rho_pu[0])
    else:
        rho_arr = rho_pu

    best = None
    for pc in PC_GRID:
        p_comp = params.p0 * np.sum(params.load(rho_arr))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue
        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(snr_linear, p_c, p_k)
        a = params.optimal_a(rho_arr, r_p, r_0c)
        if a is None: continue
        c = params.semantic_rate(a, r_p, rho_arr)
        if not np.all(c >= CMIN): continue
        sc = float(np.sum(c))
        if best is None or sc > best:
            best = sc
    return best, rho_pu


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    print("=== 现实场景：均匀小区 + 边缘用户 ===\n")

    # 场景设计
    scenarios = [
        ("全均匀（无边缘）", [40, 42, 44, 46, 48, 50, 52, 54]),
        ("1 个 15dB 边缘", [15, 40, 42, 44, 46, 48, 50, 52]),
        ("1 个 20dB 边缘", [20, 40, 42, 44, 46, 48, 50, 52]),
        ("1 个 25dB 边缘", [25, 40, 42, 44, 46, 48, 50, 52]),
        ("2 个边缘 (20+25)", [20, 25, 40, 42, 44, 46, 50, 52]),
        ("3 个边缘 (15+20+25)", [15, 20, 25, 40, 42, 46, 50, 52]),
        ("全部多样化 (15-45)", [15, 20, 25, 30, 35, 40, 42, 45]),
    ]

    print(f"{'场景':>20} {'ρ(边缘→正常)':>15} {'均匀Σc':>8} {'逐用户Σc':>9} {'增益':>6}")

    results = []
    for name, snr_db in scenarios:
        sc_uni, rho_pu = solve(params, snr_db, "uniform")
        sc_pu, rho_pu = solve(params, snr_db, "per_user")

        if sc_uni and sc_pu and sc_uni > 0:
            gain = sc_pu / sc_uni
            rho_str = f"{rho_pu[0]:.2f}→{rho_pu[-1]:.2f}"
            print(f"{name:>20} {rho_str:>15} {sc_uni/1e6:>8.1f} {sc_pu/1e6:>9.1f} {gain:>5.2f}×")
            results.append({"scenario": name, "snr": snr_db, "gain": gain,
                           "uniform": sc_uni/1e6, "per_user": sc_pu/1e6})
        else:
            print(f"{name:>20}  INFEASIBLE")

    # 分析
    print(f"\n=== 分析 ===")
    for r in results:
        if r["gain"] > 1.05:
            print(f"  {r['scenario']}: 增益 {r['gain']:.2f}× ← 逐用户有效")
        elif r["gain"] > 0.95:
            print(f"  {r['scenario']}: 增益 {r['gain']:.2f}× ← 边缘")
        else:
            print(f"  {r['scenario']}: 增益 {r['gain']:.2f}× ← 逐用户反而有害")

    with open(os.path.join(OUT, "realistic_edge_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[realistic] saved → {OUT}")


if __name__ == "__main__":
    main()
