# -*- coding: utf-8 -*-
"""v2x_correct_Arho_per_user.py —— 用理论正确的 A(ρ) 形式验证逐用户优化。

理论形式（率失真推导）：
  A(ρ) = A_∞ + (A(1) - A_∞)(1 - 2^(-c·ρ))

  其中 A_∞ 是任务地板（不可消除的误差），
  c 是率参数（由源统计决定）。

对比旧形式（幂律，已证明为假设）：
  A(ρ) = A_max × ρ^β

验证：在正确的 A(ρ) 形式下，逐用户优化是否仍有增益？
（理论预测：有——因为条件率失真分解定理，与 β/c 的具体值无关）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "correct_Arho")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)


def A_correct(rho, snr_db):
    """理论正确的 A(ρ)：带地板的饱和指数。

    参数从新 DeepSC 实测拟合：
    - A_∞(SNR): 任务+信道地板
    - A(1): 不压缩的精度
    - c(SNR): 率参数
    """
    # 各 SNR 的参数（从新 DeepSC 数据拟合）
    # 数据源: bleu_vs_rho_snr.json
    if snr_db <= 0:
        A_floor, A_1, c = 0.30, 0.652, 2.0
    elif snr_db <= 5:
        A_floor, A_1, c = 0.35, 0.691, 1.8
    elif snr_db <= 10:
        A_floor, A_1, c = 0.40, 0.708, 1.5
    elif snr_db <= 15:
        A_floor, A_1, c = 0.42, 0.714, 1.4
    else:  # 20dB+（饱和）
        A_floor, A_1, c = 0.43, 0.714, 1.3
    return A_floor + (A_1 - A_floor) * (1 - 2 ** (-c * rho))


def get_rho_optimal(snr_db, A_min):
    """每个用户的最优 ρ（满足 A_min 的最小网格值）。"""
    rho = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_correct(r, snr_db[k]) >= A_min:
                rho[k] = r
                break
    return rho


def solve(params, snr_db, rho_arr):
    """评估。"""
    snr_linear = 10 ** (np.asarray(snr_db) / 10)
    best = 0.0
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
        if sc > best: best = sc
    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    print("=== 用理论正确的 A(ρ) 验证逐用户优化 ===\n")

    # 展示 A_correct 的形状
    print("A_correct(ρ, SNR) 矩阵:\n")
    print(f"{'ρ':>6}", end="")
    for snr in [0, 5, 10, 15, 20]:
        print(f"  {snr:>3}dB", end="")
    print()
    for rho in [1.0, 0.7, 0.55, 0.4, 0.25]:
        print(f"  {rho:>4.2f}", end="")
        for snr in [0, 5, 10, 15, 20]:
            print(f"  {A_correct(rho, snr):.3f}", end="")
        print()
    print()

    # 测试多个 A_min
    rng = np.random.RandomState(42)

    scenarios = [
        ("极端混合 (0-45dB)", np.array([0, 5, 10, 15, 25, 30, 40, 45])),
        ("含 0dB 边缘", np.array([0, 10, 15, 20, 25, 30, 35, 40])),
        ("含 5dB 边缘", np.array([5, 10, 15, 20, 25, 30, 35, 40])),
        ("中等混合 (15-40dB)", np.array([15, 18, 21, 25, 30, 33, 37, 40])),
        ("全高 SNR (30-50dB)", np.array([30, 33, 36, 39, 42, 45, 48, 50])),
    ]

    print(f"{'场景':>18} {'ρ_pu范围':>10} {'均匀':>8} {'逐用户':>8} {'增益':>6}")
    print("-" * 55)

    for name, snr_db in scenarios:
        for A_min in [0.50, 0.55]:
            rho_pu = get_rho_optimal(snr_db, A_min)
            rho_uni = np.full(K, rho_pu[0])

            sc_uni = solve(params, snr_db, rho_uni)
            sc_pu = solve(params, snr_db, rho_pu)

            if sc_uni > 0 and sc_pu > 0:
                gain = sc_pu / sc_uni
                rho_range = f"{rho_pu[0]:.2f}-{rho_pu[-1]:.2f}"
                status = "✓" if gain > 1.05 else ("=" if gain > 0.95 else "✗")
                print(f"{name:>16}(A={A_min:.2f}) {rho_range:>10} {sc_uni/1e6:>8.1f} "
                      f"{sc_pu/1e6:>8.1f} {gain:>5.2f}×{status}")
            else:
                print(f"{name:>16}(A={A_min:.2f})  INFEASIBLE")

    # 保存
    results = {"note": "使用理论正确的饱和指数A(ρ)形式验证"}
    with open(os.path.join(OUT, "correct_Arho_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[correct-Arho] saved → {OUT}")


if __name__ == "__main__":
    main()
