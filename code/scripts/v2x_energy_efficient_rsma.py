# -*- coding: utf-8 -*-
"""v2x_energy_efficient_rsma.py —— 能效优化的 RSMA（Yang 2023 方向）。

核心思想：把优化目标从"最大化语义速率"改为"最大化能效"。

  原目标（Zhao 2025）:  max Σc_k                       [语义速率]
  新目标（本文创新）:    max Σc_k / (P_tx + P_comp)     [语义速率/瓦特 = bits/Joule]

关键预期：
  1. 最优 P_tx < P_max（不是把功率用满——因为更多的发射功率
     带来的速率增益被能量消耗抵消）
  2. 最优 ρ 在内点（压缩代价 p_0·f(ρ) 与语义增益 1/ρ 的权衡
     在能效口径下更清晰）
  3. 公共流/私有流的功率分配随能效目标变化

数学：
  EE = Σ_k A(ρ_k)·(a_k + r_k^p)/ρ_k / (P_tx + p_0·Σf(ρ_k))
     = [语义速率总量] / [总功率消耗]  [semantic bits / Joule]

实现：在现有 RSMA+ 网格搜索上叠加 P_tx 扫描维度。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "energy_efficient")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 1e7
PC_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
# P_tx 扫描：不满功率使用（能效的关键维度）
PTX_GRID = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1)


def solve_energy_efficient(params, g, use_accuracy=False, A_fn=None):
    """能效优化：max Σc_k / (P_tx + P_comp)。

    在 (P_tx, p_c, ρ) 三维网格上搜索。
    """
    best_ee, best_sol = 0, None
    best_sr, best_sr_sol = 0, None  # 同时记录最优速率解（对照）

    for P_tx in PTX_GRID:
        for pc in PC_GRID:
            for rho in RHO_GRID:
                # 计算速率
                rho_arr = np.full(K, rho)
                p_comp = params.p0 * np.sum(params.load(rho_arr))
                if p_comp >= P_tx:
                    continue  # 计算功率超过发射预算

                p_tx_actual = P_tx - p_comp
                if p_tx_actual <= 0.01:
                    continue

                p_c = pc * p_tx_actual
                p_k = np.full(K, (p_tx_actual - p_c) / K)
                r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

                # 语义速率
                a = params.optimal_a(rho_arr, r_p, r_0c)
                if a is None:
                    continue

                if use_accuracy and A_fn is not None:
                    acc = np.array([A_fn(r) for r in rho_arr])
                    c = acc * (a + r_p) / rho_arr
                else:
                    c = (a + r_p) / rho_arr

                sum_c = float(np.sum(c))

                # 检查 QoS
                if not np.all(c >= params.c_min - 1e-6):
                    continue

                # 能效 = 语义速率 / 总功率
                total_power = P_tx  # 发射 + 计算
                ee = sum_c / total_power

                if ee > best_ee:
                    best_ee = ee
                    best_sol = {
                        "P_tx": P_tx, "p_comp": p_comp, "pc": pc, "rho": rho,
                        "sum_c": sum_c, "EE": ee,
                        "p_c_abs": p_c, "r_0c": r_0c,
                    }

                # 同时跟踪最优速率解
                if sum_c > best_sr:
                    best_sr = sum_c
                    best_sr_sol = {
                        "P_tx": P_tx, "p_comp": p_comp, "pc": pc, "rho": rho,
                        "sum_c": sum_c, "EE": sum_c / total_power,
                    }

    return best_sol, best_sr_sol


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:24]
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    print("=== 能效优化 RSMA vs 速率优化 RSMA ===\n")
    print(f"{'方案':>15} {'P_tx(W)':>8} {'p_comp(W)':>9} {'Σc(Mbps)':>10} "
          f"{'EE(Mbps/W)':>11} {'ρ':>5} {'p_c':>6}")

    # 逐状态求解
    ee_sols, sr_sols = [], []
    for gi in range(min(12, len(gamma0))):
        g = gamma0[gi]

        ee_sol, sr_sol = solve_energy_efficient(params, g)
        if ee_sol:
            ee_sols.append(ee_sol)
        if sr_sol:
            sr_sols.append(sr_sol)

    if ee_sols and sr_sols:
        # 均值（单位统一为 Mbps 和 Mbps/W）
        ee_ptx = np.mean([s["P_tx"] for s in ee_sols])
        ee_comp = np.mean([s["p_comp"] for s in ee_sols])
        ee_c = np.mean([s["sum_c"] for s in ee_sols]) / 1e6  # bps→Mbps
        ee_val = np.mean([s["EE"] for s in ee_sols]) / 1e6  # bps/W→Mbps/W
        ee_rho = np.mean([s["rho"] for s in ee_sols])
        ee_pc = np.mean([s["pc"] for s in ee_sols])

        sr_ptx = np.mean([s["P_tx"] for s in sr_sols])
        sr_comp = np.mean([s["p_comp"] for s in sr_sols])
        sr_c = np.mean([s["sum_c"] for s in sr_sols]) / 1e6
        sr_val = np.mean([s["EE"] for s in sr_sols]) / 1e6
        sr_rho = np.mean([s["rho"] for s in sr_sols])
        sr_pc = np.mean([s["pc"] for s in sr_sols])

        print(f"{'能效优化':>15} {ee_ptx:>8.2f} {ee_comp:>9.2f} {ee_c:>10.1f} "
              f"{ee_val:>11.1f} {ee_rho:>5.2f} {ee_pc:>6.2f}")
        print(f"{'速率优化':>15} {sr_ptx:>8.2f} {sr_comp:>9.2f} {sr_c:>10.1f} "
              f"{sr_val:>11.1f} {sr_rho:>5.2f} {sr_pc:>6.2f}")

        ee_gain = ee_val / sr_val if sr_val > 0 else 0
        rate_loss = (1 - ee_c / sr_c) * 100 if sr_c > 0 else 0
        ptx_saving = (1 - ee_ptx / sr_ptx) * 100 if sr_ptx > 0 else 0

        print(f"\n  能效增益: {ee_gain:.2f}× ({(ee_gain-1)*100:+.0f}%)")
        print(f"  速率损失: {rate_loss:.0f}%")
        print(f"  功率节省: {ptx_saving:.0f}%")
        print(f"  最优 P_tx: {ee_ptx:.2f} W (vs 速率优化的 {sr_ptx:.2f} W)")

    # 保存
    results = {
        "energy_efficient": {
            "mean_P_tx": float(ee_ptx), "mean_p_comp": float(ee_comp),
            "mean_sum_c_mbps": float(ee_c), "mean_EE_mbps_per_W": float(ee_val),
            "mean_rho": float(ee_rho), "mean_pc": float(ee_pc),
        },
        "rate_optimal": {
            "mean_P_tx": float(sr_ptx), "mean_p_comp": float(sr_comp),
            "mean_sum_c_mbps": float(sr_c), "mean_EE_mbps_per_W": float(sr_val),
            "mean_rho": float(sr_rho), "mean_pc": float(sr_pc),
        },
        "comparison": {
            "ee_gain": float(ee_gain), "rate_loss_pct": float(rate_loss),
            "power_saving_pct": float(ptx_saving),
        },
    }
    with open(os.path.join(OUT, "energy_efficient_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ee-rsma] saved → {OUT}")


if __name__ == "__main__":
    main()
