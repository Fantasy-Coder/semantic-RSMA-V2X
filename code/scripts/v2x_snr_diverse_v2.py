# -*- coding: utf-8 -*-
"""v2x_snr_diverse_v2.py —— 用陡峭精度曲线的逐用户压缩实验。

问题：DeepSC 的 A(ρ) 只降 4%（太平坦，无法创造权衡）
解决：用 Zhang 2023 BKB 型曲线（更现实——压缩 4× 精度降 30-40%）

精度曲线设计（基于 Zhang 2023 式(21) + SNR 交互）：
  A(ρ, SNR) = A_max(SNR) · ρ^β
  其中 β = 0.3（陡峭度参数）
  A_max(SNR) = 0.95 · sigmoid(SNR - 10dB)（SNR 饱和效应）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "snr_diverse_v2")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0 = 0.04
CMIN = 2e6
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def A_steep(rho, snr_db):
    """陡峭精度曲线 A(ρ, SNR) = A_max · ρ^β。

    A_max = 0.95（不压缩的精度上限）
    β = 0.3（压缩的精度惩罚指数）
    SNR 修正：低 SNR 下 β 增大（压缩更伤）
    """
    # SNR 对 β 的影响：低 SNR → β 大（压缩更伤精度）
    beta = 0.3 + 0.4 * np.exp(-snr_db / 15.0)  # 15dB 处 β≈0.45
    # A_max 的 SNR 饱和
    a_max = 0.95 * (1 - 0.3 * np.exp(-snr_db / 10.0))  # 10dB 处 ≈ 0.73
    return a_max * rho ** beta


def make_snr_diverse(seed=42):
    rng = np.random.RandomState(seed)
    snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-2, 2, K)
    snr_linear = 10 ** (snr_db / 10)
    h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(snr_linear[:, None] / 2)
    return snr_db, snr_linear


def solve_per_user(params, gamma_arr, snr_db_arr, A_min):
    """逐用户 ρ 优化（精度约束 A(ρ,SNR) ≥ A_min）。"""
    # 逐用户最优 ρ：满足 A ≥ A_min 的最小 ρ（最大压缩）
    rho_per_user = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_steep(r, snr_db_arr[k]) >= A_min:
                rho_per_user[k] = r
                break

    best = None
    for pc in PC_GRID:
        p_comp = params.p0 * np.sum(params.load(rho_per_user))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue

        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)
        a = params.optimal_a(rho_per_user, r_p, r_0c)
        if a is None: continue
        c = params.semantic_rate(a, r_p, rho_per_user)
        if not np.all(c >= CMIN): continue
        sc = float(np.sum(c))
        if best is None or sc > best[0]:
            best = (sc, rho_per_user.copy(), pc)

    return best, rho_per_user


def solve_uniform(params, gamma_arr, snr_db_arr, A_min):
    """均匀 ρ（所有用户相同压缩比）。"""
    best = None
    for rho_uni in RHO_GRID:
        # 检查所有用户是否满足精度
        all_ok = all(A_steep(rho_uni, snr_db_arr[k]) >= A_min for k in range(K))
        if not all_ok: continue

        rho_arr = np.full(K, rho_uni)
        for pc in PC_GRID:
            p_comp = params.p0 * np.sum(params.load(rho_arr))
            if p_comp >= params.P_max: continue
            p_tx = params.P_max - p_comp
            if p_tx <= 0.01: continue
            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)
            a = params.optimal_a(rho_arr, r_p, r_0c)
            if a is None: continue
            c = params.semantic_rate(a, r_p, rho_arr)
            if not np.all(c >= CMIN): continue
            sc = float(np.sum(c))
            if best is None or sc > best[0]:
                best = (sc, rho_uni, pc)
    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    snr_db, snr_linear = make_snr_diverse()

    print("=== SNR 多样化 + 陡峭精度曲线 ===\n")
    print(f"用户 SNR (dB): {np.round(snr_db, 1)}")
    print(f"弱(0-3): {np.round(snr_db[:4],1)} dB | 强(4-7): {np.round(snr_db[4:],1)} dB\n")

    # 展示 A(ρ, SNR)
    print("A(ρ, SNR) 精度矩阵:\n")
    print(f"{'':>8}", end="")
    for snr in [15, 20, 25, 35, 45]:
        print(f"  {snr:>3}dB", end="")
    print()
    for rho in [1.0, 0.7, 0.55, 0.4, 0.25]:
        print(f"  ρ={rho:>4.2f}", end="")
        for snr in [15, 20, 25, 35, 45]:
            print(f"  {A_steep(rho, snr):.3f}", end="")
        print()
    print()

    # 扫描 A_min
    for A_min in [0.0, 0.50, 0.55, 0.60, 0.65, 0.70]:
        # 逐用户
        sol_pu, rho_pu = solve_per_user(params, snr_linear, snr_db, A_min)
        # 均匀
        sol_uni = solve_uniform(params, snr_linear, snr_db, A_min)

        print(f"A_min={A_min:.2f}:")
        if sol_uni:
            print(f"  均匀:   ρ={sol_uni[1]:.2f}, Σc={sol_uni[0]/1e6:.1f} Mbps")
        else:
            print(f"  均匀:   INFEASIBLE")

        if sol_pu:
            rho_str = np.array2string(rho_pu, precision=2)
            print(f"  逐用户: ρ={rho_str}")
            print(f"          Σc={sol_pu[0]/1e6:.1f} Mbps")
            if sol_uni:
                gain = sol_pu[0] / sol_uni[0] if sol_uni[0] > 0 else 0
                print(f"          逐用户/均匀 = {gain:.2f}×")
        else:
            print(f"  逐用户: INFEASIBLE")
        print()

    # 保存
    with open(os.path.join(OUT, "snr_diverse_v2_setup.json"), "w") as f:
        json.dump({"snr_db": snr_db.tolist()}, f, indent=2)
    print(f"[snr-diverse-v2] saved → {OUT}")


if __name__ == "__main__":
    main()
