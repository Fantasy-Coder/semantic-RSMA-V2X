# -*- coding: utf-8 -*-
"""v2x_aoii_rsma.py —— Age of Incorrect Information (AoII) 驱动的 RSMA。

文献依据：Dizdar & Wang 2024 (WCL) "RSMA for Semantic-Aware Networks:
An Age of Incorrect Information Perspective"

核心创新：把优化目标从"单拍语义速率最大化"改为"跨拍信息新鲜度最优化"。

  原目标（Zhao 2025）:  max Σc_k（单拍，无记忆）
  新目标（本文）:      min Σ_k E[ΔAoII_k]（跨拍，有记忆）

AoII 的定义（简化版）：
  AoII_k(t) = t - V_k(t)
  其中 V_k(t) 是用户 k 最后一次"信息正确"的时间。
  当 c_k(t) ≥ threshold_k 时，用户 k 的信息被更新（AoII 重置为 0）。

  RSMA 的优势：公共流"一拍多送达"——一次广播同时更新多个用户的 AoII。

实验设计：
  1. T = 100 个时隙的序列决策
  2. 每时隙选择 (p_c, ρ) 策略
  3. 语义用户：AoII 在 c_k ≥ c_min 时重置
  4. 比特用户：AoII 在 c_k ≥ R_min 时重置
  5. 目标：最小化 T 步的平均 AoII
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "aoii_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
T_SLOTS = 100
PC_GRID = (0.0, 0.2, 0.5, 0.8, 0.95, 0.99)
RHO_GRID = (1.0, 0.7, 0.5, 0.4, 0.3, 0.25)


def solve_single_slot(params, g, rho, pc):
    """单拍求解（复用现有框架）。"""
    rho_arr = np.full(K, rho)
    p_comp = params.p0 * np.sum(params.load(rho_arr))
    if p_comp >= params.P_max:
        return None
    p_tx = params.P_max - p_comp
    if p_tx <= 0.01:
        return None

    p_c = pc * p_tx
    p_k = np.full(K, (p_tx - p_c) / K)
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
    a = params.optimal_a(rho_arr, r_p, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_p, rho_arr)
    return c


def run_aoii_experiment(gamma_seq, params, policy="greedy"):
    """AoII 实验：跨 T_SLOTS 步的序列决策。

    策略：
    - "greedy": 每步选让最多用户 AoII 归零的 (p_c, ρ)
    - "round_robin": 轮流优化不同用户子集
    - "random": 随机选择
    """
    aoii = np.full(K, 0.0)  # 当前各用户的 AoII
    aoii_history = np.zeros((T_SLOTS, K))
    total_resets = np.zeros(K)

    rng = np.random.RandomState(42)

    for t in range(T_SLOTS):
        g = gamma_seq[t % len(gamma_seq)]

        if policy == "greedy":
            # 选择让最多 AoII 高的用户归零的 (p_c, ρ)
            best_n_resets, best_sol = 0, None
            for rho in RHO_GRID:
                for pc in PC_GRID:
                    c = solve_single_slot(params, g, rho, pc)
                    if c is None:
                        continue
                    # 计算有多少高 AoII 用户会被重置
                    n_resets = int(np.sum(c >= params.c_min * 0.95))
                    if n_resets > best_n_resets:
                        best_n_resets = n_resets
                        best_sol = c
            c = best_sol

        elif policy == "random":
            rho = rng.choice(RHO_GRID)
            pc = rng.choice(PC_GRID)
            c = solve_single_slot(params, g, rho, pc)

        else:  # round_robin
            rho = RHO_GRID[t % len(RHO_GRID)]
            pc = PC_GRID[t % len(PC_GRID)]
            c = solve_single_slot(params, g, rho, pc)

        # 更新 AoII
        if c is not None:
            for k in range(K):
                if c[k] >= params.c_min * 0.95:  # 信息被正确接收
                    if aoii[k] > 0:  # 只在之前有"过时"时才算重置
                        total_resets[k] += 1
                    aoii[k] = 0
                else:
                    aoii[k] += 1
        else:
            aoii += 1  # 没有有效解，所有用户的 AoII 增加

        aoii_history[t] = aoii

    # 统计
    avg_aoii = np.mean(aoii_history)
    avg_aoii_per_user = np.mean(aoii_history, axis=0)
    max_aoii = np.max(aoii_history)
    total_reset_rate = np.mean(total_resets) / T_SLOTS

    return {
        "avg_aoii": float(avg_aoii),
        "avg_aoii_per_user": avg_aoii_per_user.tolist(),
        "max_aoii": float(max_aoii),
        "total_reset_rate": float(total_reset_rate),
        "aoii_history_last10": aoii_history[-10:].tolist(),
    }


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma_seq = cache["gamma0"][:24]  # 24 个信道状态循环
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    print("=== AoII 驱动的 RSMA ===\n")

    policies = ["greedy", "random", "round_robin"]
    results = {}

    for pol in policies:
        r = run_aoii_experiment(gamma_seq, params, pol)
        results[pol] = r
        print(f"  {pol:>12}: avg_aoii={r['avg_aoii']:.2f}, max={r['max_aoii']:.0f}, "
              f"reset_rate={r['total_reset_rate']:.0%}")

    # 比较
    g_aoii = results["greedy"]["avg_aoii"]
    r_aoii = results["random"]["avg_aoii"]
    print(f"\n  Greedy vs Random: {g_aoii:.2f} vs {r_aoii:.2f} "
          f"({(1-g_aoii/r_aoii)*100:+.0f}% 改善)")

    with open(os.path.join(OUT, "aoii_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[aoii] saved → {OUT}")


if __name__ == "__main__":
    main()
