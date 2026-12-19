# -*- coding: utf-8 -*-
"""v2x_two_level_vs_per_user.py —— 二分法（强/弱两类）vs 全逐用户优化。

问题：逐用户 ρ 优化的结构是连续梯度还是简单二分？
  如果二分法（强→ρ_min / 弱→ρ_weak）≈ 逐用户 → 结构简单
  如果二分法显著差 → 最优剖面需要连续的 SNR→ρ 映射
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

OUT = os.path.join(CODE, "results", "two_level_vs_per_user")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
A_MIN = 0.60
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def evaluate(params, snr_db, rho_arr):
    snr_linear = 10 ** (np.asarray(snr_db) / 10)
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
        return float(np.sum(c))
    return 0.0


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 多种 SNR 分布
    distributions = [
        ("均匀 15-45dB", np.linspace(15, 45, 8)),
        ("两簇 (15/40)", np.array([15, 15, 15, 15, 40, 40, 40, 40])),
        ("三簇 (15/25/40)", np.array([15, 15, 25, 25, 25, 40, 40, 40])),
        ("连续梯度 15-50", np.linspace(15, 50, 8)),
        ("随机混合", np.array([15, 22, 28, 35, 38, 42, 48, 52])),
    ]

    print("=== 二分法 vs 全逐用户 ===\n")
    print(f"{'分布':>16} {'均匀':>8} {'二分':>8} {'逐用户':>8} {'二分/逐用户':>10}")

    results = []
    for name, snr_db in distributions:
        snr_arr = np.asarray(snr_db)

        # 1. 均匀（最弱用户的最优 ρ）
        rho_pu = np.ones(K)
        for k in range(K):
            for r in sorted(RHO_GRID):
                if A_steep(r, snr_arr[k]) >= A_MIN:
                    rho_pu[k] = r; break
        rho_uniform = np.full(K, rho_pu[0])
        sc_uni = evaluate(params, snr_arr, rho_uniform)

        # 2. 二分法（中位数分界：强→ρ_min / 弱→最弱用户的最优 ρ）
        median_snr = np.median(snr_arr)
        strong = snr_arr > median_snr
        weak = ~strong
        rho_two = np.ones(K)
        rho_two[weak] = rho_pu[weak]  # 弱用户各自的最优
        rho_two[strong] = rho_pu[np.argmax(snr_arr)]  # 强用户用最强的最优 ρ
        # 简化二分：弱用户全用最弱的 ρ，强用户全用最强的 ρ
        rho_two_simple = np.full(K, rho_pu[0])  # 默认弱
        rho_two_simple[strong] = rho_pu[-1]  # 强用最强用户的最优
        sc_two = evaluate(params, snr_arr, rho_two_simple)

        # 3. 全逐用户
        sc_pu = evaluate(params, snr_arr, rho_pu)

        if sc_uni > 0 and sc_pu > 0:
            gain_pu = sc_pu / sc_uni
            gain_two = sc_two / sc_uni if sc_two > 0 else 0
            two_vs_pu = sc_two / sc_pu if sc_pu > 0 else 0

            print(f"{name:>16} {sc_uni/1e6:>8.1f} {sc_two/1e6:>8.1f} {sc_pu/1e6:>8.1f} "
                  f"{two_vs_pu:>10.1%}")
            results.append({
                "name": name, "uniform": sc_uni/1e6, "two_level": sc_two/1e6,
                "per_user": sc_pu/1e6, "two_vs_pu": two_vs_pu,
                "rho_pu": rho_pu.tolist(), "rho_two": rho_two_simple.tolist(),
            })

    # 分析
    if results:
        avg_two_vs_pu = np.mean([r["two_vs_pu"] for r in results])
        print(f"\n二分法平均达逐用户的: {avg_two_vs_pu:.0%}")
        if avg_two_vs_pu > 0.95:
            print("→ 结构简单：二分法足够（强/弱两类即可）")
        else:
            print("→ 结构复杂：需要连续的逐用户映射")

    with open(os.path.join(OUT, "two_level_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[two-level] saved → {OUT}")


if __name__ == "__main__":
    main()
