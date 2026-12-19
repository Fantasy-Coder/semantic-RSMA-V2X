# -*- coding: utf-8 -*-
"""v2x_sem_bit_aoii.py —— 语义-比特共存 + AoII 组合实验。

这是两个创新方向的融合：
  语义-比特共存（Liu & Clerckx 2026）：比特用户的大流量使系统约束
  AoII 驱动调度（Dizdar & Wang 2024）：在约束场景中新鲜度才有意义

实验设计：
  6 个语义用户（QoS 10 Mbps）+ 2 个比特用户（QoS 50 Mbps）
  100 个时隙，每时隙选择 (p_c, ρ_sem) 策略
  优化目标：最小化加权 AoII（比特用户权重更高——安全信息）

  预期：
  - 有些时隙比特用户达不到 50 Mbps → AoII 增加
  - RSMA 公共流可以同时更新多个用户
  - 贪心策略 vs 随机策略在约束场景中差异显著
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_aoii")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
T_SLOTS = 100
SEM_USERS = [0, 1, 2, 3, 4, 5]  # 语义用户
BIT_USERS = [6, 7]              # 比特用户
CMIN_SEM = 1e7   # 语义 QoS: 10 Mbps
CMIN_BIT = 5e7   # 比特 QoS: 50 Mbps（边界：62% 状态可行）
# AoII 权重（比特用户更重要——安全关键）
AOII_WEIGHT = np.ones(K)
AOII_WEIGHT[BIT_USERS] = 5.0

PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)
RHO_GRID = (1.0, 0.7, 0.55, 0.4, 0.3, 0.25)


def solve_sem_bit_slot(params, g, rho_sem):
    """单拍语义-比特共存求解。"""
    rho = np.ones(K)
    rho[SEM_USERS] = rho_sem

    # 各用户 QoS
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT_USERS] = CMIN_BIT

    p_comp = params.p0 * np.sum(params.load(rho[SEM_USERS]))
    if p_comp >= params.P_max:
        return None
    p_tx = params.P_max - p_comp
    if p_tx <= 0.01:
        return None

    best = None
    for pc in PC_GRID:
        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

        a_lo = np.maximum(0.0, cmin * rho - r_p)
        if float(np.sum(a_lo)) > r_0c + 1e-6:
            continue

        a = a_lo.copy()
        remain = r_0c - float(np.sum(a_lo))
        if remain > 0:
            # 给语义用户（1/ρ 乘子大）
            weight = np.zeros(K)
            weight[SEM_USERS] = 1.0 / rho[SEM_USERS]
            weight[BIT_USERS] = 1.0
            k_best = int(np.argmax(weight))
            a[k_best] += remain

        c = np.zeros(K)
        for k in range(K):
            if k in SEM_USERS:
                c[k] = (a[k] + r_p[k]) / rho[k]
            else:
                c[k] = a[k] + r_p[k]

        sum_c = float(np.sum(c))
        if best is None or sum_c > best["sum_c"]:
            best = {"c": c, "sum_c": sum_c, "pc": pc, "rho": rho_sem}

    return best


def run_sem_bit_aoii(gamma_seq, params, policy="aoii_greedy"):
    """语义-比特共存 + AoII 调度。"""
    aoii = np.zeros(K)
    aoii_history = np.zeros((T_SLOTS, K))
    bit_served_history = np.zeros(T_SLOTS)
    sem_served_history = np.zeros(T_SLOTS)
    rng = np.random.RandomState(42)

    for t in range(T_SLOTS):
        g = gamma_seq[t % len(gamma_seq)]

        if policy == "aoii_greedy":
            # 选最小化加权 AoII 的 (ρ, p_c)
            best_score, best_sol = 1e18, None
            for rho in RHO_GRID:
                sol = solve_sem_bit_slot(params, g, rho)
                if sol is None:
                    continue
                c = sol["c"]
                # 计算加权 AoII 变化
                new_aoii = aoii.copy()
                for k in range(K):
                    if c[k] >= (CMIN_BIT if k in BIT_USERS else CMIN_SEM) * 0.95:
                        new_aoii[k] = 0
                    else:
                        new_aoii[k] += 1
                score = float(np.sum(AOII_WEIGHT * new_aoii))
                if score < best_score:
                    best_score = score
                    best_sol = sol
            sol = best_sol

        elif policy == "random":
            rho = rng.choice(RHO_GRID)
            sol = solve_sem_bit_slot(params, g, rho)

        elif policy == "throughput_greedy":
            # 只管总吞吐，不管 AoII
            best_sum, best_sol = 0, None
            for rho in RHO_GRID:
                sol = solve_sem_bit_slot(params, g, rho)
                if sol and sol["sum_c"] > best_sum:
                    best_sum = sol["sum_c"]
                    best_sol = sol
            sol = best_sol

        # 更新 AoII
        if sol is not None:
            c = sol["c"]
            for k in range(K):
                threshold = CMIN_BIT if k in BIT_USERS else CMIN_SEM
                if c[k] >= threshold * 0.95:
                    aoii[k] = 0
                else:
                    aoii[k] += 1
            bit_served = int(np.sum([c[k] >= CMIN_BIT*0.95 for k in BIT_USERS]))
            sem_served = int(np.sum([c[k] >= CMIN_SEM*0.95 for k in SEM_USERS]))
        else:
            aoii += 1
            bit_served = 0
            sem_served = 0

        aoii_history[t] = aoii
        bit_served_history[t] = bit_served
        sem_served_history[t] = sem_served

    # 统计
    weighted_aoii = np.mean(np.sum(AOII_WEIGHT * aoii_history, axis=1))
    bit_aoii = np.mean(aoii_history[:, BIT_USERS])
    sem_aoii = np.mean(aoii_history[:, SEM_USERS])
    bit_serve_rate = np.mean(bit_served_history) / len(BIT_USERS)
    sem_serve_rate = np.mean(sem_served_history) / len(SEM_USERS)

    return {
        "weighted_avg_aoii": float(weighted_aoii),
        "bit_user_avg_aoii": float(bit_aoii),
        "sem_user_avg_aoii": float(sem_aoii),
        "bit_serve_rate": float(bit_serve_rate),
        "sem_serve_rate": float(sem_serve_rate),
        "aoii_history_last20_bit": aoii_history[-20:, BIT_USERS].tolist(),
    }


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma_seq = cache["gamma0"][:24]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    print("=== 语义-比特共存 + AoII 调度 ===\n")
    print(f"配置: {len(SEM_USERS)} 语义(QoS 10M) + {len(BIT_USERS)} 比特(QoS 50M)")
    print(f"比特用户 AoII 权重: {AOII_WEIGHT[BIT_USERS][0]:.0f}×\n")

    policies = ["aoii_greedy", "throughput_greedy", "random"]
    results = {}

    for pol in policies:
        r = run_sem_bit_aoii(gamma_seq, params, pol)
        results[pol] = r
        print(f"  {pol:>18}: wAoII={r['weighted_avg_aoii']:.2f}, "
              f"bit_aoii={r['bit_user_avg_aoii']:.2f}, "
              f"bit_serve={r['bit_serve_rate']:.0%}, "
              f"sem_serve={r['sem_serve_rate']:.0%}")

    # 比较
    print("\n=== 分析 ===")
    if "aoii_greedy" in results and "random" in results:
        ag = results["aoii_greedy"]["weighted_avg_aoii"]
        rg = results["random"]["weighted_avg_aoii"]
        if rg > 0:
            print(f"  AoII-Greedy vs Random: {ag:.2f} vs {rg:.2f} "
                  f"({(1-ag/rg)*100:+.0f}% 改善)")

    if "aoii_greedy" in results and "throughput_greedy" in results:
        ag = results["aoii_greedy"]["weighted_avg_aoii"]
        tg = results["throughput_greedy"]["weighted_avg_aoii"]
        print(f"  AoII-Greedy vs Throughput-Greedy: {ag:.2f} vs {tg:.2f} "
              f"({(1-ag/tg)*100 if tg > 0 else 0:+.0f}% 改善)")
        print(f"  → AoII 感知调度 {'优于' if ag < tg else '不优于'} 纯吞吐调度")

    with open(os.path.join(OUT, "sem_bit_aoii_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[sem-bit-aoii] saved → {OUT}")


if __name__ == "__main__":
    main()
