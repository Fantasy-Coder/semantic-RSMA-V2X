# -*- coding: utf-8 -*-
"""v2x_channel_hardness.py —— 信道硬度对 RSMA 行为的影响。

文献依据（Clerckx 2021, "Is NOMA Efficient in Multi-Antenna Networks"）：
  信道"硬度"（hardness）= 用户信道向量之间的相似度。
  - "软"信道（用户信道差异大）→ 私有波束容易区分用户 → SDMA 近最优 → p_c 低
  - "硬"信道（用户信道相似）→ 私有波束无法区分 → 干扰强 → 公共流变得重要 → p_c 高

  RSMA 的优势预期在"硬"信道下最显著。

实验设计：
  控制用户间的 SNR 差异（从 0 dB 到 22 dB），观察 p_c 和 RSMA/SDMA 的变化。
  SNR 差异小 = "硬"信道（所有用户信道相似）
  SNR 差异大 = "软"信道（用户信道差异大，我们的 V2X 默认 22 dB）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import src.zhao_beam as zb
from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "hardness_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 16
B_HZ = 10e6
RHO = np.full(K, 0.4)


def make_hardness_channel(base_snr_db, snr_spread_db, M, K, seed=0):
    """生成指定"硬度"的信道。

    snr_spread_db = 0 → 所有用户 SNR 相同（最硬）
    snr_spread_db = 22 → 用户 SNR 从 base 到 base+22 dB（我们的 V2X 默认，最软）
    """
    rng = np.random.RandomState(seed)
    # 用户 SNR 均匀分布在 [base, base+spread] dB
    snr_db = base_snr_db + rng.uniform(0, snr_spread_db, K)
    snr_linear = 10 ** (snr_db / 10)

    # 生成信道（所有用户共享相同的空间相关矩阵，只有 SNR 不同）
    h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(snr_linear[:, None] / 2)
    return h


def compute_rates(h_real, W, rho, params, K):
    total_power = np.sum(np.abs(W)**2)
    if total_power > 0.2:
        W = W * np.sqrt(0.2 / total_power)
    w0 = W[0]
    w_priv = W[1:]
    sig_common = np.abs(h_real @ w0.conj())**2
    sig_priv = np.abs(h_real @ w_priv.conj().T)**2
    interf_priv = np.zeros(K)
    for k in range(K):
        others = np.abs(h_real[k] @ w_priv.conj().T)**2
        others[k] = 0
        interf_priv[k] = np.sum(others) + 1.0
    sinr_priv = np.array([sig_priv[k, k] / interf_priv[k] for k in range(K)])
    r_priv = params.B_hz * np.log2(1 + sinr_priv)
    sinr_common = sig_common / (np.sum(sig_priv, axis=1) + 1.0)
    r_0c = np.min(params.B_hz * np.log2(1 + sinr_common))
    a = params.optimal_a(rho, r_priv, r_0c)
    if a is None:
        return None, 0.0
    c = params.semantic_rate(a, r_priv, rho)
    p_common = np.sum(np.abs(w0)**2)
    p_total = np.sum(np.abs(W)**2)
    return c, p_common / max(p_total, 1e-12)


def main():
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    # 信道硬度扫描：SNR 差异从 0（最硬）到 22 dB（最软，V2X 默认）
    spreads = [0, 2, 5, 10, 15, 22]

    print("=== 信道硬度 → RSMA 行为 ===")
    print(f"{'SNR差(dB)':>10} {'p_c':>8} {'RSMA':>10} {'SDMA':>10} {'R/S':>6} {'min_c':>8}")

    results = []
    for spread in spreads:
        seed_pcs, seed_rsma, seed_sdma, seed_minc = [], [], [], []

        for state in range(N_STATES):
            h = make_hardness_channel(40, spread, M, K, seed=state)

            # 构造 gamma0（用于 zb.optimize）
            gamma0 = np.sum(np.abs(h)**2, axis=1)

            # RSMA
            opt_r = zb.optimize(gamma0, RHO, rho_c=0.3, params=params, h=h,
                               seed=state, n_restarts=3, n_iter=150)
            if opt_r and opt_r.get("W") is not None:
                c, pc = compute_rates(h, opt_r["W"], RHO, params, K)
                if c is not None:
                    seed_rsma.append(np.sum(c)/1e6)
                    seed_pcs.append(pc)
                    seed_minc.append(np.min(c)/1e6)

            # SDMA
            opt_s = zb.optimize(gamma0, RHO, rho_c=0.0, params=params, h=h,
                               seed=state, n_restarts=3, n_iter=150)
            if opt_s and opt_s.get("W") is not None:
                c_s, _ = compute_rates(h, opt_s["W"], RHO, params, K)
                if c_s is not None:
                    seed_sdma.append(np.sum(c_s)/1e6)

        if seed_rsma and seed_sdma:
            pc_m = np.mean(seed_pcs) if seed_pcs else 0
            r_m = np.mean(seed_rsma)
            s_m = np.mean(seed_sdma)
            mc_m = np.mean(seed_minc) if seed_minc else 0
            ratio = r_m / s_m if s_m > 0 else 0
            print(f"{spread:>10.0f} {pc_m:>8.1%} {r_m:>10.1f} {s_m:>10.1f} {ratio:>6.2f}x {mc_m:>8.2f}")
            results.append({
                "snr_spread_db": spread, "p_c": pc_m,
                "rsma_mbps": r_m, "sdma_mbps": s_m,
                "rsma_over_sdma": ratio, "min_c_mbps": mc_m,
                "n_states": len(seed_rsma),
            })

    with open(os.path.join(OUT, "hardness_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[hardness] saved → {OUT}")


if __name__ == "__main__":
    main()
