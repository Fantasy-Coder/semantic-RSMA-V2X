# -*- coding: utf-8 -*-
"""v2x_csit_full.py —— 不完美 CSIT 全量实验（48 状态，扩展统计功效）。

扩展 v2x_imperfect_csit.py 的 12 状态探针到 48 状态，
加入 seed std 和更多 α 档，使结果可入论文统计表。
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import src.zhao_beam as zb
from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "csit_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 48
ALPHAS = [0.0, 0.2, 0.5, 0.8]
RHO = np.full(K, 0.4)


def generate_channel(gamma0, M, K, seed=0):
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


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

    h_true = generate_channel(gamma0, M, K, seed=42)

    # 3 个 CSI 误差 seed 取 std
    seeds = [100, 200, 300]
    all_results = []

    print(f"{'α':>5} {'p_c':>8} {'±std':>6} {'RSMA':>10} {'±std':>7} {'SDMA':>10} {'±std':>7} "
          f"{'NOMA':>10} {'R/S':>6} {'n':>4}")

    for alpha in ALPHAS:
        seed_pcs, seed_rsma, seed_sdma, seed_noma = [], [], [], []
        for sd in seeds:
            rng = np.random.RandomState(sd)
            if alpha == 0:
                h_est = h_true.copy()
            else:
                h_norm = np.mean(np.abs(h_true)**2)
                err_std = np.sqrt(alpha * h_norm / 2)
                noise = (rng.randn(*h_true.shape) + 1j * rng.randn(*h_true.shape)) * err_std
                h_est = h_true + noise

            pcs, rsma, sdma, noma = [], [], [], []
            for gi in range(N_STATES):
                g = gamma0[gi]
                h_r = h_true[gi]
                h_e = h_est[gi]

                opt_r = zb.optimize(g, RHO, rho_c=0.3, params=params, h=h_e,
                                   seed=gi, n_restarts=2, n_iter=100)
                if opt_r and opt_r.get("W") is not None:
                    c, pc = compute_rates(h_r, opt_r["W"], RHO, params, K)
                    if c is not None:
                        rsma.append(np.sum(c)/1e6)
                        pcs.append(pc)

                opt_s = zb.optimize(g, RHO, rho_c=0.0, params=params, h=h_e,
                                   seed=gi, n_restarts=2, n_iter=100)
                if opt_s and opt_s.get("W") is not None:
                    c_s, _ = compute_rates(h_r, opt_s["W"], RHO, params, K)
                    if c_s is not None:
                        sdma.append(np.sum(c_s)/1e6)

                opt_n = zb.optimize(g, RHO, rho_c=1.0, params=params, h=h_e,
                                   seed=gi, n_restarts=2, n_iter=100)
                if opt_n and opt_n.get("W") is not None:
                    c_n, _ = compute_rates(h_r, opt_n["W"], RHO, params, K)
                    if c_n is not None:
                        noma.append(np.sum(c_n)/1e6)

            seed_pcs.append(np.mean(pcs) if pcs else 0)
            seed_rsma.append(np.mean(rsma) if rsma else 0)
            seed_sdma.append(np.mean(sdma) if sdma else 0)
            seed_noma.append(np.mean(noma) if noma else 0)

        pc_m = np.mean(seed_pcs)
        pc_s = np.std(seed_pcs, ddof=1) if len(seed_pcs) > 1 else 0
        r_m = np.mean(seed_rsma)
        r_s = np.std(seed_rsma, ddof=1) if len(seed_rsma) > 1 else 0
        s_m = np.mean(seed_sdma)
        s_s = np.std(seed_sdma, ddof=1) if len(seed_sdma) > 1 else 0
        n_m = np.mean(seed_noma)
        ratio = r_m / s_m if s_m > 0 else 0

        print(f"{alpha:>5.1f} {pc_m:>8.1%} {pc_s:>6.1%} {r_m:>10.1f} {r_s:>7.1f} "
              f"{s_m:>10.1f} {s_s:>7.1f} {n_m:>10.1f} {ratio:>6.2f}x {len(seed_rsma):>4}")

        all_results.append({
            "alpha": alpha, "p_c_mean": pc_m, "p_c_std": pc_s,
            "rsma_mbps": r_m, "rsma_std": r_s,
            "sdma_mbps": s_m, "sdma_std": s_s,
            "noma_mbps": n_m,
            "rsma_over_sdma": ratio,
            "n_states": N_STATES, "n_seeds": len(seeds),
        })

    with open(os.path.join(OUT, "csit_full_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    with open(os.path.join(OUT, "csit_full_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        w.writeheader()
        w.writerows(all_results)
    print(f"\n[csit-full] saved → {OUT}")


if __name__ == "__main__":
    main()
