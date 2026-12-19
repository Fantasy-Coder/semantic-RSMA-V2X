# -*- coding: utf-8 -*-
"""v2x_sem_bit_wopt.py —— 语义-比特共存 + W-opt 波束优化。

在 SCA/W-opt 口径下重做语义-比特共存实验。
预期：波束优化解除私有流 M/(K-1) 封顶 → 比特用户可能通过私有流满足 QoS
→ 公共流功率需求降低 → p_c 不同于标量口径。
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

OUT = os.path.join(CODE, "results", "sem_bit_wopt")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
CMIN_BIT = 5e7  # 50 Mbps
RHO_SEM = 0.4


def compute_rates_wopt(h, W, rho, params, K, sem, bit, cmin_sem, cmin_bit):
    """用 W-opt 波束计算语义-比特共存速率。"""
    total_power = np.sum(np.abs(W)**2)
    if total_power > 0.2:
        W = W * np.sqrt(0.2 / total_power)
    w0 = W[0]
    w_priv = W[1:]

    sig_common = np.abs(h @ w0.conj())**2
    sig_priv = np.abs(h @ w_priv.conj().T)**2

    interf_priv = np.zeros(K)
    for k in range(K):
        others = np.abs(h[k] @ w_priv.conj().T)**2
        others[k] = 0
        interf_priv[k] = np.sum(others) + 1.0
    sinr_priv = np.array([sig_priv[k, k] / interf_priv[k] for k in range(K)])
    r_priv = params.B_hz * np.log2(1 + sinr_priv)

    sinr_common = sig_common / (np.sum(sig_priv, axis=1) + 1.0)
    r_0c = np.min(params.B_hz * np.log2(1 + sinr_common))

    # 语义-比特闭式 a
    cmin = np.full(K, cmin_sem)
    cmin[bit] = cmin_bit
    rho_full = np.ones(K)
    rho_full[sem] = RHO_SEM

    a_lo = np.maximum(0.0, cmin * rho_full - r_priv)
    if float(np.sum(a_lo)) > r_0c + 1e-6:
        return None, 0.0, None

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
    return c, p_common / max(p_total, 1e-12), a


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:16]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    rng = np.random.RandomState(42)
    h_channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        h_channels.append(h)

    rho = np.full(K, 1.0)
    rho[SEM] = RHO_SEM

    print("=== 语义-比特共存 + W-opt ===\n")
    print(f"配置: {len(SEM)} 语义(QoS 10M) + {len(BIT)} 比特(QoS 50M)")
    print(f"ρ_sem = {RHO_SEM}\n")

    results = {"rsma_wopt": [], "sdma_wopt": []}
    pcs, feas = [], []

    for gi in range(len(gamma0)):
        g = gamma0[gi]
        h = h_channels[gi]

        # RSMA W-opt
        opt_r = zb.optimize(g, rho, rho_c=0.3, params=params, h=h,
                           seed=gi, n_restarts=3, n_iter=150)
        if opt_r and opt_r.get("W") is not None:
            c, pc, a = compute_rates_wopt(h, opt_r["W"], rho, params, K, SEM, BIT, CMIN_SEM, CMIN_BIT)
            if c is not None:
                sum_c = np.sum(c)
                bit_ok = all(c[k] >= CMIN_BIT * 0.95 for k in BIT)
                sem_ok = all(c[k] >= CMIN_SEM * 0.95 for k in SEM)
                results["rsma_wopt"].append({
                    "sum_c": sum_c / 1e6, "pc": pc,
                    "bit_ok": bit_ok, "sem_ok": sem_ok,
                    "bit_c": [c[k]/1e6 for k in BIT],
                    "sem_c_avg": np.mean([c[k] for k in SEM])/1e6,
                })
                pcs.append(pc)
                feas.append(bit_ok and sem_ok)

        # SDMA W-opt (p_c=0)
        opt_s = zb.optimize(g, rho, rho_c=0.0, params=params, h=h,
                           seed=gi, n_restarts=3, n_iter=150)
        if opt_s and opt_s.get("W") is not None:
            # For SDMA, no common stream — check if bit users meet QoS via private only
            W_s = opt_s["W"]
            total_power = np.sum(np.abs(W_s)**2)
            if total_power > 0.2:
                W_s = W_s * np.sqrt(0.2 / total_power)
            w_priv_s = W_s[1:]
            sig_p = np.abs(h @ w_priv_s.conj().T)**2
            interf = np.zeros(K)
            for k in range(K):
                oth = np.abs(h[k] @ w_priv_s.conj().T)**2
                oth[k] = 0
                interf[k] = np.sum(oth) + 1.0
            sinr = np.array([sig_p[k,k]/interf[k] for k in range(K)])
            r_p = params.B_hz * np.log2(1 + sinr)
            c_sdma = np.zeros(K)
            for k in range(K):
                if k in SEM:
                    c_sdma[k] = r_p[k] / RHO_SEM
                else:
                    c_sdma[k] = r_p[k]
            results["sdma_wopt"].append({
                "sum_c": np.sum(c_sdma)/1e6,
                "bit_ok": all(c_sdma[k] >= CMIN_BIT*0.95 for k in BIT),
                "bit_c": [c_sdma[k]/1e6 for k in BIT],
            })

    # 汇总
    if results["rsma_wopt"]:
        rsma_sums = [r["sum_c"] for r in results["rsma_wopt"]]
        rsma_pcs = [r["pc"] for r in results["rsma_wopt"]]
        rsma_bitok = [r["bit_ok"] for r in results["rsma_wopt"]]
        rsma_bitc = [r["bit_c"] for r in results["rsma_wopt"]]
        print(f"RSMA W-opt: n={len(rsma_sums)}, sum_c={np.mean(rsma_sums):.1f} Mbps, "
              f"p_c={np.mean(rsma_pcs):.1%}")
        print(f"  bit_ok rate: {np.mean(rsma_bitok):.0%}")
        print(f"  bit user c: {np.mean(rsma_bitc):.1f} Mbps (QoS=50)")

    if results["sdma_wopt"]:
        sdma_sums = [r["sum_c"] for r in results["sdma_wopt"]]
        sdma_bitok = [r["bit_ok"] for r in results["sdma_wopt"]]
        sdma_bitc = [r["bit_c"] for r in results["sdma_wopt"]]
        print(f"\nSDMA W-opt: n={len(sdma_sums)}, sum_c={np.mean(sdma_sums):.1f} Mbps")
        print(f"  bit_ok rate: {np.mean(sdma_bitok):.0%}")
        print(f"  bit user c: {np.mean(sdma_bitc):.1f} Mbps (QoS=50)")

    # 对比标量口径
    print(f"\n--- 对比 ---")
    print(f"标量口径 6S+2B: sum=172.1, p_c=0.99, bit_c=100 (from earlier)")
    if results["rsma_wopt"]:
        print(f"W-opt 口径 6S+2B: sum={np.mean(rsma_sums):.1f}, p_c={np.mean(rsma_pcs):.1%}")

    # 保存
    out = {
        "rsma_wopt_mean": np.mean(rsma_sums) if rsma_sums else 0,
        "rsma_wopt_pc": np.mean(rsma_pcs) if rsma_pcs else 0,
        "bit_ok_rate": np.mean(rsma_bitok) if rsma_bitok else 0,
        "n_states": len(rsma_sums),
    }
    with open(os.path.join(OUT, "sem_bit_wopt.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[sem-bit-wopt] saved → {OUT}")


if __name__ == "__main__":
    main()
