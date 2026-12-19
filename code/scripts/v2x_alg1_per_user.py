# -*- coding: utf-8 -*-
"""v2x_alg1_per_user.py —— Algorithm 1 贪心在 SNR 多样化场景下的行为。

验证：Zhao 的 Algorithm 1（强用户先压缩贪心）是否自然产生
我们发现的逐用户 ρ 剖面（弱用户少压缩、强用户多压缩）？

Algorithm 1 的贪心逻辑：
  1. 按 R_k = a_k + r_k^p 降序排（强用户优先）
  2. 初始化 ρ_k = min(R_k/c_min, 段顶)
  3. 对每个用户（强→弱）：分配尽可能多的计算功率 → 压到最低可行 ρ
  4. 加上 A_min 约束后：弱用户在 A(ρ,SNR)≥A_min 处停止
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

OUT = os.path.join(CODE, "results", "alg1_per_user")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6


def alg1_greedy_with_amin(params, gamma_arr, snr_db_arr, A_min, P_tx_budget):
    """带 A_min 约束的 Algorithm 1 贪心。

    按 Zhao Algorithm 1 的逻辑：
    1. 排序（强用户优先）
    2. 逐个分配计算功率
    3. 弱用户在 A(ρ, SNR) ≥ A_min 处停止压缩
    """
    # 1. 计算各用户的基础速率（用于排序）
    #    假设初始 p_c = 0.7 * P_tx（典型值）
    p_c_init = 0.7 * P_tx_budget
    p_k_init = np.full(K, (P_tx_budget - p_c_init) / K)
    r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c_init, p_k_init)

    # 2. 排序（R_k 降序 = 强用户先）
    R_k = r_p  # 简化：用私有流速率作为"强度"指标
    order = np.argsort(-R_k)  # 强→弱

    # 3. 贪心分配
    rho = np.ones(K)  # 初始不压缩
    remaining_budget = P_tx_budget  # 总功率预算（计算+发射）

    for idx in order:
        k = idx
        # 找满足 A_min 的最小 ρ（最大压缩）
        best_rho = 1.0
        for r in sorted(RHO_GRID):
            if A_steep(r, snr_db_arr[k]) >= A_min:
                best_rho = r
                break

        # 检查计算功率是否够
        f_cost = params.p0 * params.load(np.array([best_rho]))[0]
        # 计算已用功率
        used_comp = sum(params.p0 * params.load(np.array([rho[j]]))[0]
                        for j in range(K) if rho[j] < 1.0)
        if used_comp + f_cost <= remaining_budget * 0.9:  # 留10%给发射
            rho[k] = best_rho
        else:
            # 预算不够，用较高的 ρ（少压缩）
            for r in sorted(RHO_GRID, reverse=True):
                if r < 1.0:
                    f_cost_r = params.p0 * params.load(np.array([r]))[0]
                    if used_comp + f_cost_r <= remaining_budget * 0.9:
                        if A_steep(r, snr_db_arr[k]) >= A_min:
                            rho[k] = r
                            break

    return rho


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # SNR 多样化场景
    rng = np.random.RandomState(42)
    snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-3, 3, K)
    snr_linear = 10 ** (snr_db / 10)

    print("=== Algorithm 1 贪心在 SNR 多样化场景 ===\n")
    print(f"用户 SNR (dB): {np.round(snr_db, 1)}")
    print(f"排序（强→弱）: {np.argsort(-snr_linear)}\n")

    # 总功率预算
    P_tx_budget = 1.0  # P_max

    for A_min in [0.55, 0.60, 0.65]:
        # Algorithm 1 贪心
        rho_alg1 = alg1_greedy_with_amin(params, snr_linear, snr_db, A_min, P_tx_budget)

        # 理论最优逐用户 ρ（从 v2 实验中的方法）
        rho_optimal = np.ones(K)
        for k in range(K):
            for r in sorted(RHO_GRID):
                if A_steep(r, snr_db[k]) >= A_min:
                    rho_optimal[k] = r
                    break

        # 比较
        match = np.array2string(rho_alg1 == rho_optimal)
        print(f"A_min={A_min:.2f}:")
        print(f"  Alg1 贪心:  ρ = {np.array2string(rho_alg1, precision=2)}")
        print(f"  理论最优:   ρ = {np.array2string(rho_optimal, precision=2)}")
        print(f"  匹配: {match}")
        print()

    # 保存
    results = {
        "snr_db": snr_db.tolist(),
        "note": "验证 Algorithm 1 贪心是否自然产生逐用户 ρ 分配",
    }
    with open(os.path.join(OUT, "alg1_per_user.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[alg1] saved → {OUT}")


if __name__ == "__main__":
    main()
