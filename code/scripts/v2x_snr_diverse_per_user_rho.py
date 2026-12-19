# -*- coding: utf-8 -*-
"""v2x_snr_diverse_per_user_rho.py —— SNR 多样化场景下的逐用户压缩优化。

核心问题：当用户 SNR 差异大时（弯道遮挡 5dB vs 直视 35dB），
最优压缩比 ρ_k 是否应该因用户而异？

关键洞察：A(ρ, SNR) 的交互效应——
  低 SNR 用户：压缩 4× 精度降 18.7%（0.507→0.412）
  高 SNR 用户：压缩 4× 精度只降 4.5%（0.550→0.525）

如果加上精度下界约束 A ≥ A_min，低 SNR 用户被迫少压缩。

这是第一个让逐用户 ρ 优化真正有意义的实验。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "snr_diverse")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0 = 0.04
CMIN = 2e6  # 降低 QoS：2 Mbps（V2X 安全消息的合理下界）
# SNR 多样化：4 个中 SNR（15-25 dB）+ 4 个高 SNR（35-45 dB）
WEAK_SNR_DB = [15, 18, 21, 25]
STRONG_SNR_DB = [35, 38, 42, 45]
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


# ======================================================================
# A(ρ, SNR) 查找表（从 DeepSC BLEU 矩阵插值）
# ======================================================================
BLEU_DATA = {
    # rho: {snr_db: accuracy}
    1.00: {0: 0.5068, 5: 0.5351, 10: 0.5450, 15: 0.5477, 20: 0.5498},
    0.85: {0: 0.5017, 5: 0.5318, 10: 0.5410, 15: 0.5437, 20: 0.5448},
    0.70: {0: 0.4894, 5: 0.5247, 10: 0.5329, 15: 0.5357, 20: 0.5385},
    0.55: {0: 0.4740, 5: 0.5210, 10: 0.5300, 15: 0.5359, 20: 0.5392},
    0.40: {0: 0.4699, 5: 0.5157, 10: 0.5310, 15: 0.5357, 20: 0.5373},
    0.30: {0: 0.4323, 5: 0.5009, 10: 0.5214, 15: 0.5281, 20: 0.5324},
    0.25: {0: 0.4118, 5: 0.4952, 10: 0.5147, 15: 0.5257, 20: 0.5252},
}
SNR_GRID_DB = [0, 5, 10, 15, 20]


def A_lookup(rho, snr_db):
    """查 A(ρ, SNR)——对 ρ 和 SNR 双线性插值。"""
    # SNR 外推：>20dB 用 20dB 值（饱和），<0dB 用 0dB 值
    snr = np.clip(snr_db, 0, 20)
    # ρ 插值
    rho_vals = sorted(BLEU_DATA.keys())
    rho_arr = np.array(rho_vals)
    # 找相邻的两个 ρ
    idx = np.searchsorted(rho_arr, rho)
    if idx == 0:
        rho_lo = rho_hi = rho_vals[0]
    elif idx >= len(rho_vals):
        rho_lo = rho_hi = rho_vals[-1]
    else:
        rho_lo, rho_hi = rho_vals[idx-1], rho_vals[idx]

    # 对两个 ρ 分别做 SNR 插值
    def interp_snr(r):
        snr_vals = [BLEU_DATA[r][s] for s in SNR_GRID_DB]
        return float(np.interp(snr, SNR_GRID_DB, snr_vals))

    if rho_lo == rho_hi:
        return interp_snr(rho_lo)
    # ρ 方向线性插值
    a_lo = interp_snr(rho_lo)
    a_hi = interp_snr(rho_hi)
    frac = (rho - rho_lo) / (rho_hi - rho_lo) if rho_hi > rho_lo else 0
    return a_lo + frac * (a_hi - a_lo)


def make_snr_diverse_gamma(seed=42):
    """生成 SNR 多样化的信道（4 弱 + 4 强）。"""
    rng = np.random.RandomState(seed)
    snr_db = np.array(WEAK_SNR_DB + STRONG_SNR_DB)
    # 加一些随机变化
    snr_db = snr_db + rng.uniform(-2, 2, K)
    snr_linear = 10 ** (snr_db / 10)
    # 构造 MIMO 信道
    h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(snr_linear[:, None] / 2)
    return snr_db, snr_linear, h


def solve_per_user_rho(params, gamma_arr, snr_db_arr, A_min=0.50):
    """逐用户 ρ 优化（考虑 A(ρ, SNR) ≥ A_min 约束）。"""
    best = None

    for pc in PC_GRID:
        # 先假设所有用户用同一个 ρ（找到可行的功率分配）
        for rho_uni in RHO_GRID:
            rho_arr = np.full(K, rho_uni)
            # 检查精度约束
            acc_ok = all(A_lookup(rho_arr[k], snr_db_arr[k]) >= A_min for k in range(K))
            if not acc_ok:
                continue

            p_comp = params.p0 * np.sum(params.load(rho_arr))
            if p_comp >= params.P_max: continue
            p_tx = params.P_max - p_comp
            if p_tx <= 0.01: continue

            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)

            a = params.optimal_a(rho_arr, r_p, r_0c)
            if a is None: continue
            c = params.semantic_rate(a, r_p, rho_arr)
            if not np.all(c >= CMIN): continue
            sc = float(np.sum(c))
            if best is None or sc > best["sc"]:
                best = {"sc": sc, "rho": rho_arr, "pc": pc, "mode": "uniform"}

    # 逐用户优化：强用户可以更激进压缩
    for pc in PC_GRID:
        # 逐用户选择最优 ρ（满足精度约束下最小）
        rho_per_user = np.ones(K)
        for k in range(K):
            # 找满足 A ≥ A_min 的最小 ρ（最大压缩）
            for r in sorted(RHO_GRID):
                if A_lookup(r, snr_db_arr[k]) >= A_min:
                    rho_per_user[k] = r
                    break

        p_comp = params.p0 * np.sum(params.load(rho_per_user))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue

        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)
        a = params.optimal_a(rho_per_user, r_p, r_0c)
        if a is None: continue
        c = params.semantic_rate(a, r_p, rho_per_user)
        if not np.all(c >= CMIN): continue
        sc = float(np.sum(c))
        if best is None or sc > best["sc"]:
            best = {"sc": sc, "rho": rho_per_user, "pc": pc, "mode": "per_user"}

    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    snr_db, snr_linear, h = make_snr_diverse_gamma()

    print("=== SNR 多样化场景下的逐用户压缩优化 ===\n")
    print(f"用户 SNR (dB): {np.round(snr_db, 1)}")
    print(f"弱用户 (0-3): {np.round(snr_db[:4], 1)} dB")
    print(f"强用户 (4-7): {np.round(snr_db[4:], 1)} dB\n")

    # A(ρ, SNR) 矩阵展示
    print("A(ρ, SNR) 精度矩阵（关键几个点）:\n")
    print(f"{'':>8}", end="")
    for snr in [5, 10, 15, 30, 40]:
        print(f"  {snr:>3}dB", end="")
    print()
    for rho in [1.0, 0.55, 0.25]:
        print(f"  ρ={rho:>4.2f}", end="")
        for snr in [5, 10, 15, 30, 40]:
            print(f"  {A_lookup(rho, snr):.3f}", end="")
        print()
    print()

    # 对不同 A_min 做实验
    for A_min in [0.40, 0.45, 0.48, 0.50, 0.52]:
        sol = solve_per_user_rho(params, snr_linear, snr_db, A_min)
        if sol:
            rho_str = np.array2string(sol["rho"], precision=2)
            print(f"A_min={A_min:.2f}: mode={sol['mode']}, ρ={rho_str}, "
                  f"Σc={sol['sc']/1e6:.1f} Mbps, p_c={sol['pc']:.2f}")
        else:
            print(f"A_min={A_min:.2f}: INFEASIBLE")

    # 无精度约束的对照
    print(f"\n--- 对照：无精度约束 ---")
    sol_free = solve_per_user_rho(params, snr_linear, snr_db, A_min=0.0)
    if sol_free:
        print(f"自由: mode={sol_free['mode']}, ρ={np.array2string(sol_free['rho'], precision=2)}, "
              f"Σc={sol_free['sc']/1e6:.1f} Mbps")

    # 保存
    results = {
        "snr_db": snr_db.tolist(),
        "weak_users": list(range(4)),
        "strong_users": list(range(4, 8)),
    }
    with open(os.path.join(OUT, "snr_diverse_setup.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[snr-diverse] saved → {OUT}")


if __name__ == "__main__":
    main()
