# -*- coding: utf-8 -*-
"""v2x_sem_bit_time_varying.py —— 时变信道下的语义-比特 RSMA 自适应。

核心问题：V2X 车辆在移动 → 信道随时间变化 → 最优 (ρ, p_c) 也在变。
系统如何追踪最优解？

这是学习法（DDPG/在线优化）真正有价值的场景：
  - 静态快照优化：每时隙独立求解（计算贵但最优）
  - 贪心追踪：用上一时隙的解作为起点微调（快但可能陷入局部最优）
  - 学习法：从历史模式中学到"什么信道用什么策略"

信道模型：AR(1) 时变（Jakes 模型的简化版）
  γ(t+1) = ρ_γ · γ(t) + √(1-ρ_γ²) · n(t)
  ρ_γ = J_0(2π f_D T_s) ≈ 0.95 (50 km/h, 5.9 GHz, 5ms slot)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_time_varying")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
T_SLOTS = 200
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
CMIN_BIT = 3e7
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
# AR(1) 信道时间相关系数
RHO_GAMMA = 0.95


def generate_time_varying_gamma(gamma0_init, T, rho_gamma=0.95, seed=42):
    """AR(1) 时变信道 SNR。

    gamma(t+1) = rho * gamma(t) + sqrt(1-rho^2) * noise
    保持 SNR 的分布不变（均值和方差守恒）。
    """
    rng = np.random.RandomState(seed)
    K = len(gamma0_init)
    gamma_seq = np.zeros((T, K))
    gamma_seq[0] = gamma0_init

    mu = np.mean(gamma0_init)
    sigma = np.std(gamma0_init)

    for t in range(1, T):
        for k in range(K):
            noise = rng.randn() * sigma
            gamma_seq[t, k] = rho_gamma * gamma_seq[t-1, k] + \
                np.sqrt(1 - rho_gamma**2) * noise + \
                (1 - rho_gamma) * mu  # 均值回归
        # 确保正数
        gamma_seq[t] = np.maximum(gamma_seq[t], 1.0)

    return gamma_seq


def solve_one_slot(params, g, cmin_bit):
    """单拍最优解。"""
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT] = cmin_bit
    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        rho[SEM] = rho_sem
        p_comp = params.p0 * np.sum(params.load(rho[SEM]))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue
        for pc in PC_GRID:
            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
            a_lo = np.maximum(0.0, cmin * rho - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6: continue
            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                w = np.ones(K); w[SEM] = 1/rho[SEM]
                a[int(np.argmax(w))] += remain
            c = np.zeros(K)
            for k in range(K):
                if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
                else: c[k] = a[k]+r_p[k]
            if not np.all(c >= cmin - 1e-6): continue
            sc = float(np.sum(c))
            if best is None or sc > best[0]:
                best = (sc, rho_sem, pc)
    return best


def solve_greedy_tracking(params, g, cmin_bit, prev_rho, prev_pc):
    """贪心追踪：只搜索上一时隙解的邻域。"""
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT] = cmin_bit
    best = None

    # 邻域搜索：上一时隙的 ρ ±1 档，p_c ±0.1
    rho_candidates = [r for r in RHO_GRID if abs(r - prev_rho) <= 0.15]
    if not rho_candidates:
        rho_candidates = [prev_rho]
    pc_candidates = [p for p in PC_GRID if abs(p - prev_pc) <= 0.15]
    if not pc_candidates:
        pc_candidates = [prev_pc]

    for rho_sem in rho_candidates:
        rho = np.ones(K)
        rho[SEM] = rho_sem
        p_comp = params.p0 * np.sum(params.load(rho[SEM]))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue
        for pc in pc_candidates:
            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
            a_lo = np.maximum(0.0, cmin * rho - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6: continue
            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                w = np.ones(K); w[SEM] = 1/rho[SEM]
                a[int(np.argmax(w))] += remain
            c = np.zeros(K)
            for k in range(K):
                if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
                else: c[k] = a[k]+r_p[k]
            if not np.all(c >= cmin - 1e-6): continue
            sc = float(np.sum(c))
            if best is None or sc > best[0]:
                best = (sc, rho_sem, pc)

    # 如果邻域无解，扩大搜索
    if best is None:
        return solve_one_slot(params, g, cmin_bit)
    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma_init = np.asarray(cache["gamma0"][0]).flatten()[:K]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    # 生成时变信道
    gamma_seq = generate_time_varying_gamma(gamma_init, T_SLOTS, RHO_GAMMA, seed=42)

    print("=== 时变信道下的语义-比特 RSMA 自适应 ===\n")

    # 快变信道测试
    for rho_gamma in [0.95, 0.7, 0.5, 0.3]:
        gamma_seq = generate_time_varying_gamma(gamma_init, T_SLOTS, rho_gamma, seed=42)

        # 逐拍最优
        optimal_sums = []
        for t in range(T_SLOTS):
            g = gamma_seq[t]
            best = solve_one_slot(params, g, CMIN_BIT)
            optimal_sums.append(best[0]/1e6 if best else 0)

        # 固定策略
        best_init = solve_one_slot(params, gamma_seq[0], CMIN_BIT)
        fixed_rho, fixed_pc = (best_init[1], best_init[2]) if best_init else (0.4, 0.9)
        fixed_sums = []
        for t in range(T_SLOTS):
            g = gamma_seq[t]
            rho = np.ones(K); rho[SEM] = fixed_rho
            cmin_arr = np.full(K, CMIN_SEM); cmin_arr[BIT] = CMIN_BIT
            p_comp = params.p0 * np.sum(params.load(rho[SEM]))
            if p_comp >= params.P_max:
                fixed_sums.append(0); continue
            p_tx = params.P_max - p_comp
            p_c = fixed_pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
            a_lo = np.maximum(0.0, cmin_arr * rho - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6:
                fixed_sums.append(0); continue
            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                w = np.ones(K); w[SEM] = 1/rho[SEM]
                a[int(np.argmax(w))] += remain
            c = np.zeros(K)
            for k in range(K):
                if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
                else: c[k] = a[k]+r_p[k]
            if not np.all(c >= cmin_arr - 1e-6):
                fixed_sums.append(0); continue
            fixed_sums.append(float(np.sum(c)) / 1e6)

        m_opt = np.mean(optimal_sums)
        m_fixed = np.mean(fixed_sums)
        ratio = m_fixed / m_opt if m_opt > 0 else 0
        feas = np.mean([s > 0 for s in optimal_sums])

        print(f"  ρ_γ={rho_gamma:.2f}: 最优={m_opt:.1f} 固定={m_fixed:.1f} "
              f"固定/最优={ratio:.1%} 可行={feas:.0%}")

    print()

    # 1. 逐时隙最优（上界）
    optimal_sums, optimal_rhos, optimal_pcs = [], [], []
    for t in range(T_SLOTS):
        g = gamma_seq[t]
        best = solve_one_slot(params, g, CMIN_BIT)
        if best:
            optimal_sums.append(best[0] / 1e6)
            optimal_rhos.append(best[1])
            optimal_pcs.append(best[2])
        else:
            optimal_sums.append(0)
            optimal_rhos.append(0)
            optimal_pcs.append(0)

    # 2. 贪心追踪
    tracking_sums = []
    prev_rho, prev_pc = 0.4, 0.9  # 初始猜测
    for t in range(T_SLOTS):
        g = gamma_seq[t]
        best = solve_greedy_tracking(params, g, CMIN_BIT, prev_rho, prev_pc)
        if best:
            tracking_sums.append(best[0] / 1e6)
            prev_rho, prev_pc = best[1], best[2]
        else:
            tracking_sums.append(0)

    # 3. 固定策略（用初始信道的最优，之后不变）
    g_init = gamma_seq[0]
    best_init = solve_one_slot(params, g_init, CMIN_BIT)
    fixed_rho, fixed_pc = (best_init[1], best_init[2]) if best_init else (0.4, 0.9)
    fixed_sums = []
    for t in range(T_SLOTS):
        g = gamma_seq[t]
        # 用固定的 ρ 和 p_c
        rho = np.ones(K); rho[SEM] = fixed_rho
        cmin = np.full(K, CMIN_SEM); cmin[BIT] = CMIN_BIT
        p_comp = params.p0 * np.sum(params.load(rho[SEM]))
        if p_comp >= params.P_max:
            fixed_sums.append(0); continue
        p_tx = params.P_max - p_comp
        p_c = fixed_pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
        a_lo = np.maximum(0.0, cmin * rho - r_p)
        if float(np.sum(a_lo)) > r_0c + 1e-6:
            fixed_sums.append(0); continue
        a = a_lo.copy()
        remain = r_0c - float(np.sum(a_lo))
        if remain > 0:
            w = np.ones(K); w[SEM] = 1/rho[SEM]
            a[int(np.argmax(w))] += remain
        c = np.zeros(K)
        for k in range(K):
            if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
            else: c[k] = a[k]+r_p[k]
        if not np.all(c >= cmin - 1e-6):
            fixed_sums.append(0); continue
        fixed_sums.append(float(np.sum(c)) / 1e6)

    # 汇总
    m_opt = np.mean(optimal_sums)
    m_track = np.mean(tracking_sums)
    m_fixed = np.mean(fixed_sums)

    track_ratio = m_track / m_opt if m_opt > 0 else 0
    fixed_ratio = m_fixed / m_opt if m_opt > 0 else 0

    # 追踪延迟（最优 ρ 变了但追踪策略跟了多久）
    rho_changes = sum(1 for i in range(1, T_SLOTS) if optimal_rhos[i] != optimal_rhos[i-1])
    pc_changes = sum(1 for i in range(1, T_SLOTS) if optimal_pcs[i] != optimal_pcs[i-1])

    print(f"{'策略':>12} {'Σc (Mbps)':>12} {'vs 最优':>8} {'可行率':>6}")
    print(f"{'-'*40}")
    print(f"{'逐拍最优':>12} {m_opt:>12.1f} {'100%':>8} {np.mean([s>0 for s in optimal_sums]):>6.0%}")
    print(f"{'贪心追踪':>12} {m_track:>12.1f} {track_ratio:>7.1%} {np.mean([s>0 for s in tracking_sums]):>6.0%}")
    print(f"{'固定策略':>12} {m_fixed:>12.1f} {fixed_ratio:>7.1%} {np.mean([s>0 for s in fixed_sums]):>6.0%}")

    print(f"\n最优 ρ 变化次数: {rho_changes}/{T_SLOTS}")
    print(f"最优 p_c 变化次数: {pc_changes}/{T_SLOTS}")

    # 保存
    results = {
        "optimal_mean_mbps": m_opt,
        "tracking_mean_mbps": m_track,
        "tracking_ratio": track_ratio,
        "fixed_mean_mbps": m_fixed,
        "fixed_ratio": fixed_ratio,
        "rho_changes": rho_changes,
        "pc_changes": pc_changes,
        "channel_rho": RHO_GAMMA,
        "n_slots": T_SLOTS,
    }
    with open(os.path.join(OUT, "time_varying_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[time-varying] saved → {OUT}")


if __name__ == "__main__":
    main()
