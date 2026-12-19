# -*- coding: utf-8 -*-
"""v2x_learn_per_user_rho.py —— 学习法能否发现逐用户 ρ 剖面？

问题：给定 8 个用户的 SNR，能否通过学习找到最优的逐用户 ρ？

方法：
  1. 随机搜索（下界）：随机采样 ρ 向量，看能否接近最优
  2. 结构化策略（先验）：ρ_k = f(SNR_k) 的参数化映射
  3. 与 Algorithm 1（贪心）对比

这回答："逐用户 ρ 优化的可学习性"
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

OUT = os.path.join(CODE, "results", "learn_per_user_rho")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
A_MIN = 0.60
N_TRIALS_RANDOM = 500
N_TRIALS_STRUCTURED = 200


def evaluate_rho(params, gamma_arr, snr_db_arr, rho_arr):
    """评估一组 ρ 的性能。"""
    # 检查精度约束
    for k in range(K):
        if A_steep(rho_arr[k], snr_db_arr[k]) < A_MIN:
            return 0.0  # 不可行

    p_comp = params.p0 * np.sum(params.load(rho_arr))
    if p_comp >= params.P_max:
        return 0.0
    p_tx = params.P_max - p_comp
    if p_tx <= 0.01:
        return 0.0

    # 简化：用固定 p_c = 0.95
    p_c = 0.95 * p_tx
    p_k = np.full(K, (p_tx - p_c) / K)
    r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)
    a = params.optimal_a(rho_arr, r_p, r_0c)
    if a is None:
        return 0.0
    c = params.semantic_rate(a, r_p, rho_arr)
    if not np.all(c >= CMIN):
        return 0.0
    return float(np.sum(c))


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 固定场景
    rng = np.random.RandomState(42)
    snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-3, 3, K)
    snr_linear = 10 ** (snr_db / 10)

    print("=== 学习逐用户 ρ 的可学习性 ===\n")
    print(f"SNR: {np.round(snr_db, 1)} dB")
    print(f"A_min = {A_MIN}\n")

    # 1. 最优解（理论/贪心）
    rho_optimal = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_steep(r, snr_db[k]) >= A_MIN:
                rho_optimal[k] = r
                break
    sc_optimal = evaluate_rho(params, snr_linear, snr_db, rho_optimal)
    print(f"最优（贪心）: ρ = {np.array2string(rho_optimal, precision=2)}, "
          f"Σc = {sc_optimal/1e6:.1f} Mbps")

    # 2. 随机搜索
    best_random, best_random_rho = 0, None
    feasible_count = 0
    for trial in range(N_TRIALS_RANDOM):
        # 随机采样 ρ（从网格中随机选）
        rho_rand = np.array([rng.choice(RHO_GRID) for _ in range(K)])
        sc = evaluate_rho(params, snr_linear, snr_db, rho_rand)
        if sc > 0:
            feasible_count += 1
        if sc > best_random:
            best_random = sc
            best_random_rho = rho_rand

    feas_rate = feasible_count / N_TRIALS_RANDOM
    random_ratio = best_random / sc_optimal if sc_optimal > 0 else 0
    print(f"\n随机搜索 ({N_TRIALS_RANDOM} 次):")
    print(f"  可行率: {feas_rate:.1%}")
    print(f"  最优: Σc = {best_random/1e6:.1f} Mbps ({random_ratio:.1%} of optimal)")
    print(f"  ρ = {np.array2string(best_random_rho, precision=2) if best_random_rho is not None else 'N/A'}")

    # 3. 结构化策略：ρ_k = sigmoid(a × SNR_k + b)
    print(f"\n结构化策略 ({N_TRIALS_STRUCTURED} 次参数搜索):")
    best_structured, best_params_ab = 0, None
    for trial in range(N_TRIALS_STRUCTURED):
        # 随机参数
        a = rng.uniform(-0.5, -0.01)  # 负斜率（SNR高→ρ低）
        b = rng.uniform(5, 25)  # 偏置

        # 生成 ρ
        rho_struct = np.ones(K)
        for k in range(K):
            z = a * snr_db[k] + b
            rho_cont = 1.0 / (1.0 + np.exp(-z))  # sigmoid → (0,1)
            # 映射到最近的网格值
            rho_struct[k] = min(RHO_GRID, key=lambda r: abs(r - rho_cont))

        sc = evaluate_rho(params, snr_linear, snr_db, rho_struct)
        if sc > best_structured:
            best_structured = sc
            best_params_ab = (a, b)

    if best_structured > 0:
        # 用最优参数重新生成 ρ
        a, b = best_params_ab
        rho_best = np.ones(K)
        for k in range(K):
            z = a * snr_db[k] + b
            rho_cont = 1.0 / (1.0 + np.exp(-z))
            rho_best[k] = min(RHO_GRID, key=lambda r: abs(r - rho_cont))
        struct_ratio = best_structured / sc_optimal if sc_optimal > 0 else 0
        print(f"  最优: Σc = {best_structured/1e6:.1f} Mbps ({struct_ratio:.1%} of optimal)")
        print(f"  参数: a={a:.3f}, b={b:.2f}")
        print(f"  ρ = {np.array2string(rho_best, precision=2)}")
    else:
        print(f"  无可行解")

    # 4. 均匀策略（对照）
    rho_uniform = np.full(K, rho_optimal[0])  # 最弱用户的 ρ
    sc_uniform = evaluate_rho(params, snr_linear, snr_db, rho_uniform)
    uni_ratio = sc_uniform / sc_optimal if sc_optimal > 0 else 0
    print(f"\n均匀策略: ρ = {rho_uniform[0]:.2f} (全部), "
          f"Σc = {sc_uniform/1e6:.1f} Mbps ({uni_ratio:.1%})")

    # 汇总
    print(f"\n=== 汇总 ===")
    print(f"{'方法':>16} {'Σc':>8} {'vs 最优':>8}")
    print(f"{'贪心(最优)':>16} {sc_optimal/1e6:>8.1f} {'100%':>8}")
    print(f"{'结构化策略':>16} {best_structured/1e6:>8.1f} {f'{struct_ratio:.0%}':>8}" if best_structured > 0 else "N/A")
    print(f"{'随机搜索':>16} {best_random/1e6:>8.1f} {f'{random_ratio:.0%}':>8}" if best_random > 0 else "N/A")
    print(f"{'均匀策略':>16} {sc_uniform/1e6:>8.1f} {f'{uni_ratio:.0%}':>8}" if sc_uniform > 0 else "N/A")

    # 保存
    results = {
        "optimal": {"sc_mbps": sc_optimal/1e6, "rho": rho_optimal.tolist()},
        "random_best": {"sc_mbps": best_random/1e6, "ratio": random_ratio,
                        "feasible_rate": feas_rate},
        "structured_best": {"sc_mbps": best_structured/1e6, "ratio": struct_ratio,
                           "params": best_params_ab},
        "uniform": {"sc_mbps": sc_uniform/1e6, "ratio": uni_ratio},
    }
    with open(os.path.join(OUT, "learnability_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[learnability] saved → {OUT}")


if __name__ == "__main__":
    main()
