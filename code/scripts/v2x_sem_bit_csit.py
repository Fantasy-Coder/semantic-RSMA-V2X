# -*- coding: utf-8 -*-
"""v2x_sem_bit_csit.py —— 语义-比特共存 + 不完美 CSIT 组合实验。

两个约束叠加：
  1. 语义-比特共存（比特用户大流量使系统约束）
  2. 不完美 CSIT（波束对不准使干扰增大）

预期：RSMA 的公共流在两个约束同时存在时最有价值——
  - 比特用户需要公共流的大管道
  - CSIT 误差使私有波束不可靠 → 公共流更鲁棒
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

OUT = os.path.join(CODE, "results", "sem_bit_csit")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
CMIN_BIT = 4e7  # 40 Mbps（低于50M以增加可行率）
RHO_SEM = 0.4
ALPHAS = [0.0, 0.2, 0.4]


def make_channel(gamma0, M, K, seed=0):
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


def add_per_user_error(h, alpha, rng):
    """逐用户 CSI 误差（处理 2D 和 3D 数组）。"""
    if alpha == 0:
        return h.copy()
    h_est = h.copy()
    if h.ndim == 3:
        for s in range(h.shape[0]):
            for k in range(h.shape[1]):
                up = np.mean(np.abs(h[s, k])**2)
                es = alpha * np.sqrt(up / 2)
                na = h.shape[2]
                noise = (rng.randn(na) + 1j * rng.randn(na)) * es
                h_est[s, k] = h[s, k] + noise
    else:
        for k in range(h.shape[0]):
            up = np.mean(np.abs(h[k])**2)
            es = alpha * np.sqrt(up / 2)
            na = h.shape[1]
            noise = (rng.randn(na) + 1j * rng.randn(na)) * es
            h_est[k] = h[k] + noise
    return h_est


def compute_sem_bit_rates(h_real, W, rho, params, K, sem, bit, cmin_sem, cmin_bit):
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
    r_0c = float(np.min(params.B_hz * np.log2(1 + sinr_common)))

    cmin = np.full(K, cmin_sem)
    cmin[bit] = cmin_bit
    rho_full = np.ones(K)
    rho_full[sem] = RHO_SEM

    a_lo = np.maximum(0.0, cmin * rho_full - r_priv)
    if float(np.sum(a_lo)) > r_0c + 1e-6:
        return None, 0.0
    a = a_lo.copy()
    remain = r_0c - float(np.sum(a_lo))
    if remain > 0:
        weight = np.zeros(K)
        weight[sem] = 1.0 / RHO_SEM
        weight[bit] = 1.0
        a[int(np.argmax(weight))] += remain

    c = np.zeros(K)
    for k in range(K):
        if k in sem:
            c[k] = (a[k] + r_priv[k]) / rho_full[k]
        else:
            c[k] = a[k] + r_priv[k]

    p_common = np.sum(np.abs(w0)**2)
    p_total = np.sum(np.abs(W)**2)
    return c, p_common / max(p_total, 1e-12)


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:16]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    h_true = make_channel(gamma0, M, K, seed=42)
    rho = np.full(K, 1.0)
    rho[SEM] = RHO_SEM

    print("=== 语义-比特 + CSIT 组合 ===\n")
    print(f"{'α':>5} {'p_c':>8} {'RSMA':>10} {'SDMA':>10} {'R/S':>6} {'bit_ok':>8} {'n_valid':>8}")

    results = []
    for alpha in ALPHAS:
        rng = np.random.RandomState(100)
        h_est = add_per_user_error(h_true, alpha, rng)

        pcs, rsma_vals, sdma_vals, bit_oks = [], [], [], []
        n_valid = 0

        for gi in range(len(gamma0)):
            g = gamma0[gi]
            h_r = h_true[gi]
            h_e = h_est[gi]

            # RSMA
            opt_r = zb.optimize(g, rho, rho_c=0.3, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_r and opt_r.get("W") is not None:
                c, pc = compute_sem_bit_rates(h_r, opt_r["W"], rho, params, K, SEM, BIT, CMIN_SEM, CMIN_BIT)
                if c is not None:
                    rsma_vals.append(np.sum(c)/1e6)
                    pcs.append(pc)
                    bit_ok = all(c[k] >= CMIN_BIT*0.95 for k in BIT)
                    bit_oks.append(bit_ok)
                    n_valid += 1

            # SDMA
            opt_s = zb.optimize(g, rho, rho_c=0.0, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_s and opt_s.get("W") is not None:
                # SDMA: no common stream, bit users rely on private only
                W_s = opt_s["W"]
                tp = np.sum(np.abs(W_s)**2)
                if tp > 0.2: W_s = W_s * np.sqrt(0.2/tp)
                w_priv_s = W_s[1:]
                sig_p = np.abs(h_r @ w_priv_s.conj().T)**2
                interf = np.zeros(K)
                for k in range(K):
                    oth = np.abs(h_r[k] @ w_priv_s.conj().T)**2
                    oth[k] = 0
                    interf[k] = np.sum(oth) + 1.0
                sinr = np.array([sig_p[k,k]/interf[k] for k in range(K)])
                r_p = params.B_hz * np.log2(1 + sinr)
                c_s = np.zeros(K)
                for k in range(K):
                    if k in SEM: c_s[k] = r_p[k]/RHO_SEM
                    else: c_s[k] = r_p[k]
                sdma_vals.append(np.sum(c_s)/1e6)

        if rsma_vals and sdma_vals:
            pc_m = np.mean(pcs) if pcs else 0
            r_m = np.mean(rsma_vals)
            s_m = np.mean(sdma_vals)
            ratio = r_m / s_m if s_m > 0 else 0
            bok = np.mean(bit_oks) if bit_oks else 0
            print(f"{alpha:>5.1f} {pc_m:>8.1%} {r_m:>10.1f} {s_m:>10.1f} {ratio:>6.2f}x {bok:>8.0%} {n_valid:>5}/{len(gamma0)}")
            results.append({
                "alpha": alpha, "p_c": pc_m, "rsma_mbps": r_m, "sdma_mbps": s_m,
                "ratio": ratio, "bit_ok_rate": bok, "n_valid": n_valid,
            })

    with open(os.path.join(OUT, "sem_bit_csit.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[sem-bit-csit] saved → {OUT}")


if __name__ == "__main__":
    main()
