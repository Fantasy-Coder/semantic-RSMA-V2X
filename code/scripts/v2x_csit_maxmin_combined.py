# -*- coding: utf-8 -*-
"""v2x_csit_maxmin_combined.py —— CSIT + MaxMin 组合实验（RSMA 终极压力测试）。

双重激活：同时施加不完美 CSIT 和 Max-Min 公平目标。
  预期：p_c 比 49%（单独 MaxMin）或 45.5%（单独 CSIT）更高，
        RSMA/SDMA 增益比单独条件更强。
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

OUT = os.path.join(CODE, "results", "csit_maxmin")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 16
RHO = np.full(K, 0.4)
ALPHAS = [0.0, 0.3, 0.5]


def generate_channel(gamma0, M, K, seed=0):
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


def compute_rates_mm(h_real, W, rho, params, K):
    """计算速率并用 Max-Min 方式分配公共流速率。"""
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

    # Max-Min 分配：公共流速率均匀分给所有用户
    a_lo = np.maximum(0.0, params.c_min * rho - r_priv)
    if float(np.sum(a_lo)) > r_0c + 1e-6:
        return None, 0.0
    a = a_lo.copy()
    remain = r_0c - float(np.sum(a_lo))
    if remain > 0:
        a += remain / K  # 均匀分配（而非给最强）

    c = params.semantic_rate(a, r_priv, rho)
    p_common = np.sum(np.abs(w0)**2)
    p_total = np.sum(np.abs(W)**2)
    return c, p_common / max(p_total, 1e-12)


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:N_STATES]
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    h_true = generate_channel(gamma0, M, K, seed=42)

    print("=== CSIT + MaxMin 组合实验 ===")
    print(f"{'α':>5} {'p_c':>8} {'RSMA':>10} {'SDMA':>10} {'R/S':>6} {'min_c':>8}")

    results = []
    for alpha in ALPHAS:
        rng = np.random.RandomState(100)

        if alpha == 0:
            h_est = h_true.copy()
        else:
            h_norm = np.mean(np.abs(h_true)**2)
            err_std = np.sqrt(alpha * h_norm / 2)
            noise = (rng.randn(*h_true.shape) + 1j * rng.randn(*h_true.shape)) * err_std
            h_est = h_true + noise

        seed_pcs, seed_rsma, seed_sdma, seed_minc = [], [], [], []

        for gi in range(N_STATES):
            g = gamma0[gi]
            h_r = h_true[gi]
            h_e = h_est[gi]

            # RSMA with max-min a-allocation
            opt_r = zb.optimize(g, RHO, rho_c=0.3, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_r and opt_r.get("W") is not None:
                c, pc = compute_rates_mm(h_r, opt_r["W"], RHO, params, K)
                if c is not None:
                    seed_rsma.append(np.sum(c)/1e6)
                    seed_pcs.append(pc)
                    seed_minc.append(np.min(c)/1e6)

            # SDMA
            opt_s = zb.optimize(g, RHO, rho_c=0.0, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_s and opt_s.get("W") is not None:
                c_s, _ = compute_rates_mm(h_r, opt_s["W"], RHO, params, K)
                if c_s is not None:
                    seed_sdma.append(np.sum(c_s)/1e6)

        if seed_rsma and seed_sdma:
            pc_m = np.mean(seed_pcs) if seed_pcs else 0
            r_m = np.mean(seed_rsma)
            s_m = np.mean(seed_sdma)
            mc_m = np.mean(seed_minc) if seed_minc else 0
            ratio = r_m / s_m if s_m > 0 else 0
            print(f"{alpha:>5.1f} {pc_m:>8.1%} {r_m:>10.1f} {s_m:>10.1f} {ratio:>6.2f}x {mc_m:>8.2f}")
            results.append({
                "alpha": alpha, "p_c": pc_m,
                "rsma_mbps": r_m, "sdma_mbps": s_m,
                "rsma_over_sdma": ratio, "min_c_mbps": mc_m,
                "n_states": len(seed_rsma),
            })

    with open(os.path.join(OUT, "csit_maxmin_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[csit-maxmin] saved → {OUT}")


if __name__ == "__main__":
    main()
