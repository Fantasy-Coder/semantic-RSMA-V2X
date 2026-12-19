# -*- coding: utf-8 -*-
"""v2x_beta_sensitivity.py —— 精度曲线陡峭度 β 对逐用户增益的影响。

β 是 A(ρ) = A_max · ρ^β 中的指数：
  β=0.1 → 曲线极平（压缩几乎不伤精度）→ 逐用户无意义
  β=0.3 → 我们的选择 → 1.51× 增益
  β=0.5 → 曲线陡 → 可能更高增益

这回答："什么样的任务适合逐用户压缩优化？"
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

OUT = os.path.join(CODE, "results", "beta_sensitivity")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def A_beta(rho, snr_db, beta_base):
    """可调 β 的精度曲线。"""
    beta = beta_base + 0.1 * np.exp(-snr_db / 20.0)  # 低 SNR 略陡
    a_max = 0.95 * (1 - 0.3 * np.exp(-snr_db / 10.0))
    return a_max * rho ** beta


def solve(params, gamma_arr, snr_db_arr, A_min, beta_base, mode="per_user"):
    """求解（逐用户或均匀）。"""
    # 逐用户最优 ρ
    rho_per_user = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_beta(r, snr_db_arr[k], beta_base) >= A_min:
                rho_per_user[k] = r
                break

    if mode == "uniform":
        # 均匀：取最弱用户的 ρ
        rho_arr = np.full(K, rho_per_user[0])  # 最弱用户的约束值
    else:
        rho_arr = rho_per_user

    best = None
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
        if best is None or sc > best:
            best = sc
    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 固定 SNR 分布
    rng = np.random.RandomState(42)
    snr_db = np.array([15, 18, 21, 25, 35, 38, 42, 45]) + rng.uniform(-3, 3, K)
    snr_linear = 10 ** (snr_db / 10)

    print("=== β 敏感度：什么样的任务适合逐用户压缩？ ===\n")
    print(f"SNR: {np.round(snr_db[:4],1)}...{np.round(snr_db[4:],1)} dB")
    print(f"A_min = 0.60\n")

    print(f"{'β':>5} {'A(ρ=1,15dB)':>12} {'A(ρ=0.25,15dB)':>14} "
          f"{'精度降(15dB)':>12} {'均匀Σc':>8} {'逐用户Σc':>9} {'增益':>6}")

    results = []
    for beta in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        # 弱用户在 ρ=0.25 时的精度
        a_full = A_beta(1.0, 15, beta)
        a_comp = A_beta(0.25, 15, beta)
        drop = (a_full - a_comp) / a_full * 100

        # 求解
        sc_uni = solve(params, snr_linear, snr_db, 0.60, beta, mode="uniform")
        sc_pu = solve(params, snr_linear, snr_db, 0.60, beta, mode="per_user")

        if sc_uni and sc_pu and sc_uni > 0:
            gain = sc_pu / sc_uni
            print(f"{beta:>5.2f} {a_full:>12.3f} {a_comp:>14.3f} "
                  f"{drop:>11.1f}% {sc_uni/1e6:>8.1f} {sc_pu/1e6:>9.1f} {gain:>5.2f}×")
            results.append({"beta": beta, "drop_pct": drop,
                            "uniform": sc_uni/1e6, "per_user": sc_pu/1e6,
                            "gain": gain})
        else:
            print(f"{beta:>5.2f}  INFEASIBLE")

    # 找增益峰值
    if results:
        best = max(results, key=lambda r: r["gain"])
        print(f"\n增益峰值: β={best['beta']:.2f}, gain={best['gain']:.2f}×, "
              f"精度降={best['drop_pct']:.0f}%")

    with open(os.path.join(OUT, "beta_sensitivity.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[beta] saved → {OUT}")


if __name__ == "__main__":
    main()
