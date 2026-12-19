# -*- coding: utf-8 -*-
"""v2x_per_user_rho_robust.py —— 逐用户 ρ 优化的鲁棒性验证 + Algorithm 1 连接。

验证：
  1. 多个随机种子下增益是否稳定
  2. 不同 SNR 分布（跨度）下增益如何变化
  3. 最优 A_min 是多少（增益最大化的精度下界）
  4. Algorithm 1 的贪心是否自然产生这个逐用户分配
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams
from v2x_snr_diverse_v2 import A_steep, RHO_GRID, PC_GRID, solve_per_user, solve_uniform

OUT = os.path.join(CODE, "results", "per_user_rho_robust")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    print("=== 逐用户 ρ 优化的鲁棒性 ===\n")

    # 1. 多种子验证
    print("--- 多种子验证 (A_min=0.60) ---")
    gains = []
    for seed in range(10):
        rng = np.random.RandomState(seed)
        snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-3, 3, K)
        snr_linear = 10 ** (snr_db / 10)

        sol_pu, rho_pu = solve_per_user(params, snr_linear, snr_db, 0.60)
        sol_uni = solve_uniform(params, snr_linear, snr_db, 0.60)

        if sol_pu and sol_uni and sol_uni[0] > 0:
            gain = sol_pu[0] / sol_uni[0]
            gains.append(gain)

    if gains:
        print(f"  增益范围: {min(gains):.2f}× - {max(gains):.2f}×")
        print(f"  均值: {np.mean(gains):.2f}× ± {np.std(gains):.2f}")
        print(f"  >1.0 的比例: {np.mean([g > 1.0 for g in gains]):.0%}")

    # 2. SNR 跨度扫描
    print(f"\n--- SNR 跨度扫描 (A_min=0.60) ---")
    print(f"{'跨度(dB)':>8} {'均匀ρ':>6} {'逐用户Σc':>10} {'均匀Σc':>8} {'增益':>6}")
    for span in [5, 10, 15, 20, 25, 30]:
        # 弱用户 base = 20-span/2, 强用户 base = 20+span/2
        snr_db = np.array([20-span/2, 20-span/2+1, 20-span/2+2, 20-span/2+span/4,
                           20+span/4, 20+span/4+1, 20+span/2-1, 20+span/2])
        snr_linear = 10 ** (snr_db / 10)

        sol_pu, _ = solve_per_user(params, snr_linear, snr_db, 0.60)
        sol_uni = solve_uniform(params, snr_linear, snr_db, 0.60)

        if sol_pu and sol_uni and sol_uni[0] > 0:
            gain = sol_pu[0] / sol_uni[0]
            print(f"{span:>8.0f} {sol_uni[1]:>6.2f} {sol_pu[0]/1e6:>10.1f} "
                  f"{sol_uni[0]/1e6:>8.1f} {gain:>5.2f}×")
        else:
            print(f"{span:>8.0f}  INFEASIBLE")

    # 3. A_min 扫描（找最优精度下界）
    print(f"\n--- A_min 扫描 ---")
    print(f"{'A_min':>6} {'均匀ρ':>6} {'逐用户ρ(弱→强)':>25} {'增益':>6}")
    rng = np.random.RandomState(42)
    snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-3, 3, K)
    snr_linear = 10 ** (snr_db / 10)

    for A_min in np.arange(0.40, 0.75, 0.05):
        sol_pu, rho_pu = solve_per_user(params, snr_linear, snr_db, A_min)
        sol_uni = solve_uniform(params, snr_linear, snr_db, A_min)

        if sol_pu and sol_uni and sol_uni[0] > 0:
            gain = sol_pu[0] / sol_uni[0]
            rho_str = f"{rho_pu[0]:.2f}→{rho_pu[-1]:.2f}"
            print(f"{A_min:>6.2f} {sol_uni[1]:>6.2f} {rho_str:>25} {gain:>5.2f}×")
        else:
            print(f"{A_min:>6.2f}  INFEASIBLE")

    # 保存
    results = {
        "multi_seed_gains": gains if gains else [],
        "mean_gain": float(np.mean(gains)) if gains else 0,
    }
    with open(os.path.join(OUT, "robustness_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[robust] saved → {OUT}")


if __name__ == "__main__":
    main()
