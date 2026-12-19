# -*- coding: utf-8 -*-
"""v2x_original_channel_per_user.py —— 原始 V2X 信道 + 陡峭 A(ρ) 曲线。

问题：原始 V2X 的 SNR 范围是 34-56 dB（全高 SNR 区），
用陡峭 A(ρ) 曲线后，逐用户优化是否有效？

理论预测：
  34 dB 用户: β=0.341, A(0.25)=0.580 < 0.60 → 需要更高 ρ (≈0.30)
  56 dB 用户: β=0.310, A(0.25)=0.622 > 0.60 → 可以用 ρ=0.25
  → 应该有分化（增益小但非零）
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

OUT = os.path.join(CODE, "results", "original_channel_per_user")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN = 0.04, 2e6
A_MIN = 0.60
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def evaluate(params, snr_db, rho_arr):
    snr_linear = 10 ** (np.asarray(snr_db) / 10)
    best = 0.0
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
        if sc > best: best = sc
    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 加载原始 V2X 信道
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:8]  # 前 8 个状态

    print("=== 原始 V2X 信道 + 陡峭 A(ρ) ===\n")

    # 展示理论预测
    print("理论预测（A_min=0.60）:\n")
    for snr in [34, 40, 46, 52, 56]:
        beta = 0.3 + 0.4 * np.exp(-snr / 15)
        a_max = 0.95 * (1 - 0.3 * np.exp(-snr / 10))
        a_25 = A_steep(0.25, snr)
        feasible = "OK" if a_25 >= A_MIN else "BLOCKED"
        # 最小可行 ρ
        rho_min = 1.0
        for r in sorted(RHO_GRID):
            if A_steep(r, snr) >= A_MIN:
                rho_min = r; break
        print(f"  SNR={snr:>2}dB: β={beta:.3f}, A(0.25)={a_25:.3f} [{feasible}], "
              f"min ρ={rho_min:.2f}")
    print()

    # 逐状态实验
    all_gains = []
    for gi in range(len(gamma0)):
        g = np.asarray(gamma0[gi]).flatten()[:K]
        snr_db = 10 * np.log10(g)

        # 逐用户最优 ρ
        rho_pu = np.ones(K)
        for k in range(K):
            for r in sorted(RHO_GRID):
                if A_steep(r, snr_db[k]) >= A_MIN:
                    rho_pu[k] = r; break

        # 均匀（最弱用户的最优 ρ）
        rho_uniform = np.full(K, rho_pu[0])

        sc_uni = evaluate(params, snr_db, rho_uniform)
        sc_pu = evaluate(params, snr_db, rho_pu)

        if sc_uni > 0 and sc_pu > 0:
            gain = sc_pu / sc_uni
            n_diff = np.sum(rho_pu != rho_uniform)
            all_gains.append(gain)
            if gi < 4:  # 只打印前 4 个
                print(f"  State {gi}: SNR={np.round(snr_db,0)}, "
                      f"ρ_pu={np.array2string(rho_pu, precision=2)}, "
                      f"均匀={sc_uni/1e6:.1f}, 逐用户={sc_pu/1e6:.1f}, "
                      f"增益={gain:.3f}×, 差异用户={n_diff}")

    if all_gains:
        print(f"\n平均增益: {np.mean(all_gains):.3f}× ± {np.std(all_gains):.3f}")
        print(f">1.0 比例: {np.mean([g > 1.0 for g in all_gains]):.0%}")
        print(f"最大增益: {max(all_gains):.3f}×")

    # 保存
    with open(os.path.join(OUT, "original_v2x_per_user.json"), "w") as f:
        json.dump({"avg_gain": float(np.mean(all_gains)) if all_gains else 0,
                   "max_gain": float(max(all_gains)) if all_gains else 0,
                   "n_states": len(all_gains)}, f, indent=2)
    print(f"\n[original-v2x] saved → {OUT}")


if __name__ == "__main__":
    main()
