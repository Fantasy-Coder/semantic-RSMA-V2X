# -*- coding: utf-8 -*-
"""v2x_cmin_pc.py —— c_min 压力对 SCA 口径下 p_c 的影响（RSMA 激活连续谱）。

从求和速率（c_min=10M，p_c=1.75%）到 max-min（p_c=49%）之间的连续谱：
  提高 c_min → 弱用户 QoS 压力增大 → 公共流必须服务弱用户 → p_c 上升。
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

OUT = os.path.join(CODE, "results", "cmin_pc")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
N_STATES = 16
RHO = np.full(K, 0.4)
CMIN_LIST = [5e6, 10e6, 20e6, 30e6, 40e6, 50e6, 60e6]  # QoS 下界扫描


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
    h_true = generate_channel(gamma0, M, K, seed=42)

    print("=== c_min 压力 → p_c 变化（SCA/W-opt 口径）===")
    print(f"{'c_min (Mbps)':>13} {'p_c':>8} {'Σc (Mbps)':>12} {'min c (Mbps)':>13} {'feasible':>9}")

    results = []
    for cmin in CMIN_LIST:
        params = ZhaoParams(p0=0.04, c_min=cmin)
        params.M = M

        pcs, sum_cs, min_cs, feas = [], [], [], 0
        for gi in range(N_STATES):
            g = gamma0[gi]
            h_r = h_true[gi]
            opt = zb.optimize(g, RHO, rho_c=0.3, params=params, h=h_r,
                             seed=gi, n_restarts=3, n_iter=150)
            if opt and opt.get("W") is not None:
                c, pc = compute_rates(h_r, opt["W"], RHO, params, K)
                if c is not None:
                    # 检查 QoS 可行性
                    if np.all(c >= cmin * 0.95):  # 5% 容差
                        feas += 1
                    pcs.append(pc)
                    sum_cs.append(np.sum(c)/1e6)
                    min_cs.append(np.min(c)/1e6)

        if pcs:
            pc_m = np.mean(pcs)
            sc_m = np.mean(sum_cs)
            mc_m = np.mean(min_cs)
            print(f"{cmin/1e6:>13.0f} {pc_m:>8.1%} {sc_m:>12.1f} {mc_m:>13.2f} {feas:>7}/{N_STATES}")
            results.append({
                "cmin_mbps": cmin/1e6, "p_c": pc_m,
                "sum_c_mbps": sc_m, "min_c_mbps": mc_m,
                "feasible": f"{feas}/{N_STATES}",
            })

    with open(os.path.join(OUT, "cmin_pc_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT, "cmin_pc_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        if results:
            w.writeheader()
            w.writerows(results)
    print(f"\n[cmin-pc] saved → {OUT}")


if __name__ == "__main__":
    main()
