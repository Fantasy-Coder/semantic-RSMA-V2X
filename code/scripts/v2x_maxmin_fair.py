# -*- coding: utf-8 -*-
"""v2x_maxmin_fair.py —— Max-Min 公平目标下的 RSMA 优势实验。

文献依据（Mao 2022 Fig.28、Clerckx 2021）：
  求和速率目标下公共流被最差用户钳住 → p_c → 0（RSMA→SDMA 退化）。
  Max-Min 公平目标下弱用户必须被服务 → 公共流必须分配功率 → p_c 显著增大。

实验设计：
  目标改为 max min_k c_k（最弱用户的语义速率最大化）
  对比 RSMA vs SDMA vs NOMA 在 max-min 口径下的最弱用户速率。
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

OUT = os.path.join(CODE, "results", "maxmin_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 24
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
        return None, 0.0, None
    c = params.semantic_rate(a, r_priv, rho)
    p_common = np.sum(np.abs(w0)**2)
    p_total = np.sum(np.abs(W)**2)
    return c, p_common / max(p_total, 1e-12), a


def maxmin_allocate_a(rho, r_priv, r_0c, params):
    """Max-Min 版闭式 a：把公共流速率均匀分给所有用户（而非给最强）。"""
    a_lo = np.maximum(0.0, params.c_min * rho - r_priv)
    if float(np.sum(a_lo)) > r_0c + 1e-6:
        return None  # 不可行
    a = a_lo.copy()
    remain = r_0c - float(np.sum(a_lo))
    if remain > 0:
        # Max-Min：把余额均匀分给所有用户（而不是全给最强）
        a += remain / K
    return a


def run_maxmin():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:N_STATES]
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M
    h_true = generate_channel(gamma0, M, K, seed=42)

    print("=== Max-Min 公平目标下的 RSMA vs SDMA vs NOMA ===")
    print(f"{'方案':>12} {'p_c':>8} {'min c_k':>10} {'mean c_k':>10} {'Σc_k':>10} {'Jain':>6}")

    results = {}
    for scheme, rho_c_start in [("RSMA", 0.3), ("SDMA", 0.0), ("NOMA", 1.0)]:
        min_cs, mean_cs, sum_cs, pcs, jains = [], [], [], [], []
        for gi in range(N_STATES):
            g = gamma0[gi]
            h_r = h_true[gi]

            opt = zb.optimize(g, RHO, rho_c=rho_c_start, params=params, h=h_r,
                             seed=gi, n_restarts=3, n_iter=150)
            if opt and opt.get("W") is not None:
                c, pc, a_std = compute_rates(h_r, opt["W"], RHO, params, K)
                if c is not None:
                    # 用 max-min 版闭式 a 重新分配
                    w0 = opt["W"][0]
                    w_priv = opt["W"][1:]
                    sig_common = np.abs(h_r @ w0.conj())**2
                    sig_priv = np.abs(h_r @ w_priv.conj().T)**2
                    interf = np.zeros(K)
                    for k in range(K):
                        oth = np.abs(h_r[k] @ w_priv.conj().T)**2
                        oth[k] = 0
                        interf[k] = np.sum(oth) + 1.0
                    sinr_p = np.array([sig_priv[k,k]/interf[k] for k in range(K)])
                    r_p = params.B_hz * np.log2(1 + sinr_p)
                    sinr_c = sig_common / (np.sum(sig_priv, axis=1) + 1.0)
                    r_0c = np.min(params.B_hz * np.log2(1 + sinr_c))

                    a_mm = maxmin_allocate_a(RHO, r_p, r_0c, params)
                    if a_mm is not None:
                        c_mm = params.semantic_rate(a_mm, r_p, RHO)
                        min_cs.append(np.min(c_mm)/1e6)
                        mean_cs.append(np.mean(c_mm)/1e6)
                        sum_cs.append(np.sum(c_mm)/1e6)
                        # Jain 公平指数
                        x = c_mm / np.sum(c_mm)
                        jains.append(float(np.sum(x)**2 / max(np.sum(x**2), 1e-12)))
                        pcs.append(pc)

        if min_cs:
            mc, mnc, sc = np.mean(min_cs), np.mean(mean_cs), np.mean(sum_cs)
            pc_m = np.mean(pcs) if pcs else 0
            jn = np.mean(jains) if jains else 0
            print(f"{scheme:>12} {pc_m:>8.1%} {mc:>10.2f} {mnc:>10.1f} {sc:>10.1f} {jn:>6.3f}")
            results[scheme] = {
                "p_c": pc_m, "min_c_mbps": mc, "mean_c_mbps": mnc,
                "sum_c_mbps": sc, "jain_index": jn, "n_states": len(min_cs),
            }

    # 保存
    with open(os.path.join(OUT, "maxmin_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[maxmin] saved → {OUT}")
    return results


if __name__ == "__main__":
    run_maxmin()
