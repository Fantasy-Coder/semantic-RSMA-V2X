# -*- coding: utf-8 -*-
"""v2x_csit_v2.py —— 不完美 CSIT 实验 v2（修复误差模型）。

v1 的问题：误差 ∝ 全局平均信道范数 → 弱用户（34 dB）的相对误差远大于
强用户（56 dB）→ 弱用户的波束完全偏 → 不可行。

v2 修复：误差 ∝ 各用户自己的信道范数（更现实的模型——估计误差
通常与信号功率成正比）。

文献标准（Mao 2022, Clerckx 2021）：
  h_k = ĥ_k + e_k, e_k ~ CN(0, α²σ_k²I_M)
  其中 σ_k² = E[|h_k|²]/M（用户 k 自己的信道功率）
  α ∈ (0,1) 是 CSIT 质量参数（α=0 完美，α=1 完全未知）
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

OUT = os.path.join(CODE, "results", "csit_v2")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 24
ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8]
RHO = np.full(K, 0.4)


def make_channel(gamma0, M, K, seed=0):
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


def add_per_user_csi_error(h_true, alpha, rng):
    """逐用户 CSI 误差（v2 修复版）。

    h_true: (n_states, K, M) 或 (K, M)
    每个用户的误差标准差 ∝ 该用户自己的信道功率。
    """
    if alpha == 0:
        return h_true.copy()

    h_est = h_true.copy()
    if h_true.ndim == 3:
        # (n_states, K, M) — 逐状态逐用户
        for s in range(h_true.shape[0]):
            for k in range(h_true.shape[1]):
                user_power = np.mean(np.abs(h_true[s, k])**2)
                err_std = alpha * np.sqrt(user_power / 2)
                n_ant = h_true.shape[2]
                noise = (rng.randn(n_ant) + 1j * rng.randn(n_ant)) * err_std
                h_est[s, k] = h_true[s, k] + noise
    else:
        # (K, M) — 单状态
        for k in range(h_true.shape[0]):
            user_power = np.mean(np.abs(h_true[k])**2)
            err_std = alpha * np.sqrt(user_power / 2)
            n_ant = h_true.shape[1]
            noise = (rng.randn(n_ant) + 1j * rng.randn(n_ant)) * err_std
            h_est[k] = h_true[k] + noise
    return h_est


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
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:N_STATES]
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    h_true = make_channel(gamma0, M, K, seed=42)

    # 多个 CSI 误差 seed
    seeds = [100, 200, 300]

    print("=== CSIT v2（逐用户误差模型）===")
    print(f"{'alpha':>6} {'p_c':>8} {'±std':>6} {'RSMA':>10} {'SDMA':>10} {'R/S':>6} {'n_valid':>8}")

    all_results = []
    for alpha in ALPHAS:
        seed_pcs, seed_rsma, seed_sdma = [], [], []
        n_valid = 0
        n_total = 0

        for sd in seeds:
            rng = np.random.RandomState(sd)
            h_est = add_per_user_csi_error(h_true, alpha, rng)

            pcs, rsma_vals, sdma_vals = [], [], []
            for gi in range(N_STATES):
                g = gamma0[gi]
                h_r = h_true[gi]
                h_e = h_est[gi]
                n_total += 1

                # RSMA
                opt_r = zb.optimize(g, RHO, rho_c=0.3, params=params, h=h_e,
                                   seed=gi, n_restarts=3, n_iter=150)
                if opt_r and opt_r.get("W") is not None:
                    c, pc = compute_rates(h_r, opt_r["W"], RHO, params, K)
                    if c is not None:
                        rsma_vals.append(np.sum(c)/1e6)
                        pcs.append(pc)
                        n_valid += 1

                # SDMA
                opt_s = zb.optimize(g, RHO, rho_c=0.0, params=params, h=h_e,
                                   seed=gi, n_restarts=3, n_iter=150)
                if opt_s and opt_s.get("W") is not None:
                    c_s, _ = compute_rates(h_r, opt_s["W"], RHO, params, K)
                    if c_s is not None:
                        sdma_vals.append(np.sum(c_s)/1e6)

            seed_pcs.append(np.mean(pcs) if pcs else 0)
            seed_rsma.append(np.mean(rsma_vals) if rsma_vals else 0)
            seed_sdma.append(np.mean(sdma_vals) if sdma_vals else 0)

        pc_m = np.mean(seed_pcs)
        pc_s = np.std(seed_pcs, ddof=1) if len(seed_pcs) > 1 else 0
        r_m = np.mean(seed_rsma)
        s_m = np.mean(seed_sdma)
        ratio = r_m / s_m if s_m > 0 else 0

        print(f"{alpha:>6.1f} {pc_m:>8.1%} {pc_s:>6.1%} {r_m:>10.1f} {s_m:>10.1f} "
              f"{ratio:>6.2f}x {n_valid:>5}/{n_total}")

        all_results.append({
            "alpha": alpha, "p_c_mean": pc_m, "p_c_std": pc_s,
            "rsma_mbps": r_m, "sdma_mbps": s_m,
            "rsma_over_sdma": ratio,
            "n_valid": n_valid, "n_total": n_total,
        })

    with open(os.path.join(OUT, "csit_v2_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[csit-v2] saved → {OUT}")


if __name__ == "__main__":
    main()
