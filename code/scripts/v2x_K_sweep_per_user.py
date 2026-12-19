# -*- coding: utf-8 -*-
"""v2x_K_sweep_per_user.py —— 用户数 K 对逐用户 ρ 增益的影响。

K=4: 用户少，SNR 多样性可能不够
K=8: 我们的默认（已验证 1.51×）
K=16: 用户多，预算竞争可能加剧
K=32: 大规模，逐用户是否还有意义？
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

OUT = os.path.join(CODE, "results", "K_sweep_per_user")
os.makedirs(OUT, exist_ok=True)

M = 4
P0, CMIN = 0.04, 2e6
A_MIN = 0.60
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
K_LIST = [4, 8, 12, 16, 24, 32]


def make_snr(K, seed=42):
    """生成 SNR 多样化的用户。"""
    rng = np.random.RandomState(seed)
    # 均匀分布在 15-45 dB
    snr_db = np.linspace(15, 45, K) + rng.uniform(-2, 2, K)
    return snr_db


def solve(params, K, snr_db, mode="per_user"):
    """求解。"""
    snr_linear = 10 ** (snr_db / 10)

    # 逐用户最优 ρ
    rho_per_user = np.ones(K)
    for k in range(K):
        for r in sorted(RHO_GRID):
            if A_steep(r, snr_db[k]) >= A_MIN:
                rho_per_user[k] = r
                break

    if mode == "uniform":
        rho_arr = np.full(K, rho_per_user[0])  # 最弱用户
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
        r_c, r_p, r_0c = params.rsma_rates(snr_linear, p_c, p_k)
        a = params.optimal_a(rho_arr, r_p, r_0c)
        if a is None: continue
        c = params.semantic_rate(a, r_p, rho_arr)
        if not np.all(c >= CMIN): continue
        sc = float(np.sum(c))
        if best is None or sc > best:
            best = sc
    return best, rho_per_user


def main():
    print("=== K 用户数扫描：逐用户 ρ 增益 ===\n")
    print(f"{'K':>4} {'均匀Σc':>10} {'逐用户Σc':>10} {'增益':>6} {'ρ范围':>12} {'p_comp':>7}")

    results = []
    for K in K_LIST:
        params = ZhaoParams(p0=P0, c_min=CMIN)
        params.M = M

        snr_db = make_snr(K)
        sc_uni, rho_pu = solve(params, K, snr_db, "uniform")
        sc_pu, rho_pu = solve(params, K, snr_db, "per_user")

        if sc_uni and sc_pu and sc_uni > 0:
            gain = sc_pu / sc_uni
            rho_range = f"{rho_pu[0]:.2f}-{rho_pu[-1]:.2f}"
            # 估算 p_comp
            p_comp = params.p0 * np.sum(params.load(rho_pu))
            print(f"{K:>4} {sc_uni/1e6:>10.1f} {sc_pu/1e6:>10.1f} {gain:>5.2f}× "
                  f"{rho_range:>12} {p_comp:>7.2f}")
            results.append({"K": K, "uniform": sc_uni/1e6, "per_user": sc_pu/1e6,
                           "gain": gain, "rho_range": rho_range})
        else:
            print(f"{K:>4}  INFEASIBLE")

    # 分析
    if results:
        best = max(results, key=lambda r: r["gain"])
        print(f"\n增益峰值: K={best['K']}, gain={best['gain']:.2f}×")
        print(f"趋势: K增大→预算竞争加剧→增益可能下降")

    with open(os.path.join(OUT, "K_sweep_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[K-sweep] saved → {OUT}")


if __name__ == "__main__":
    main()
