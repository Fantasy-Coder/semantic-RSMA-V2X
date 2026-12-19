# -*- coding: utf-8 -*-
"""v2x_semantic_bit_coexistence.py —— 语义-比特共存混合用户 RSMA。

文献依据：Liu & Clerckx 2026 (TCOM) "RSMA for Coexistence of Semantic and Bit
Communications"——语义用户（压缩+任务导向）与比特用户（传统大流量）共享
RSMA 下行链路。

核心创新（在现有式 (12) 骨架上叠加）：
  用户集 K = S ∪ B
  - 语义用户 k∈S: ρ_k ∈ (0,1]，有计算代价 f(ρ_k)，速率乘子 1/ρ_k
    c_k = A(ρ_k)·(a_k + r_k^p) / ρ_k     （任务精度加权语义速率）
  - 比特用户 k∈B: ρ_k ≡ 1，无计算代价，无压缩乘子
    c_k = a_k + r_k^p                      （传统 Shannon 速率）

  比特用户的大流量需求（MB 级）使私有流/公共流真正吃紧——
  修复了纯语义场景下事件路由不绑定的问题。

数学：
  max Σ_{k∈S} A(ρ_k)(a_k+r_k^p)/ρ_k + Σ_{k∈B} (a_k+r_k^p)
  s.t. Σ_{k∈S} p_0·f(ρ_k) + P_tx ≤ P_max
       Σ a_k ≤ r_0^c
       c_k ≥ c_k^min ∀k
       ρ_k = 1 ∀k∈B（比特用户不压缩）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_coexist")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0, CMIN_SEM = 0.04, 1e7  # 语义用户 QoS: 10 Mbps
CMIN_BIT = 5e7  # 比特用户 QoS: 50 Mbps（视频/文件传输）
PC_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)


def solve_sem_bit(params, g, sem_users, bit_users, A_fn=None):
    """语义-比特共存 RSMA 求解。

    sem_users: list of user indices (语义用户)
    bit_users: list of user indices (比特用户)
    """
    K = len(sem_users) + len(bit_users)
    is_sem = np.zeros(K, dtype=bool)
    is_sem[sem_users] = True

    # 各用户的 QoS
    cmin = np.full(K, CMIN_SEM)
    cmin[bit_users] = CMIN_BIT

    best, best_sr = None, None

    for rho_sem in RHO_GRID:
        # 语义用户的压缩比（比特用户固定 ρ=1）
        rho = np.ones(K)
        rho[sem_users] = rho_sem

        # 计算功率（只有语义用户）
        p_comp = params.p0 * np.sum(params.load(rho[sem_users]))
        if p_comp >= params.P_max:
            continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01:
            continue

        for pc in PC_GRID:
            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

            # 语义速率
            if A_fn is not None:
                acc = np.ones(K)
                for k in sem_users:
                    acc[k] = A_fn(rho[k])
            else:
                acc = np.ones(K)

            # 逐用户语义速率
            c = np.zeros(K)
            for k in range(K):
                if is_sem[k]:
                    c[k] = acc[k] * (0 + r_p[k]) / rho[k]  # 先算私有流部分
                else:
                    c[k] = r_p[k]  # 比特用户无压缩

            # 闭式 a 分配（考虑两种用户的 QoS）
            a_lo = np.maximum(0.0, cmin * rho / np.maximum(acc, 1e-6) - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6:
                continue  # 不可行

            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                # 给语义增益最大的用户（语义用户优先，因为 1/ρ 乘子大）
                weight = np.zeros(K)
                for k in range(K):
                    if is_sem[k]:
                        weight[k] = acc[k] / rho[k]
                    else:
                        weight[k] = 1.0
                k_best = int(np.argmax(weight))
                a[k_best] += remain

            # 最终速率
            for k in range(K):
                if is_sem[k]:
                    c[k] = acc[k] * (a[k] + r_p[k]) / rho[k]
                else:
                    c[k] = a[k] + r_p[k]

            sum_c = float(np.sum(c))
            qos_ok = bool(np.all(c >= cmin - 1e-6))

            if qos_ok and (best is None or sum_c > best["sum_c"]):
                best = {
                    "sum_c": sum_c, "pc": pc, "rho_sem": rho_sem,
                    "p_comp": p_comp, "p_tx": p_tx,
                    "c": c.tolist(), "a": a.tolist(),
                    "r_0c": r_0c, "r_p": r_p.tolist(),
                    "qos_ok": True,
                }

    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:24]
    params = ZhaoParams(p0=P0, c_min=CMIN_SEM)
    params.M = M

    # 尝试不同的语义/比特用户比例
    configs = [
        ("全语义 (8S+0B)", list(range(K)), []),
        ("混合 6S+2B", [0,1,2,3,4,5], [6,7]),
        ("混合 4S+4B", [0,1,2,3], [4,5,6,7]),
        ("混合 2S+6B", [0,1], [2,3,4,5,6,7]),
        ("全比特 (0S+8B)", [], list(range(K))),
    ]

    print("=== 语义-比特共存 RSMA ===\n")
    print(f"{'配置':>15} {'Σc(Mbps)':>10} {'ρ_sem':>7} {'p_c':>6} {'p_comp(W)':>9} "
          f"{'sem Σc':>9} {'bit Σc':>9} {'QoS':>5}")

    results = {}
    for name, sem, bit in configs:
        sums, rhos, pcs, comps = [], [], [], []
        sem_sums, bit_sums, oks = [], [], []

        for gi in range(min(12, len(gamma0))):
            g = gamma0[gi]
            sol = solve_sem_bit(params, g, sem, bit)
            if sol:
                sums.append(sol["sum_c"]/1e6)
                rhos.append(sol["rho_sem"])
                pcs.append(sol["pc"])
                comps.append(sol["p_comp"])
                sem_sum = sum(sol["c"][k] for k in sem) if sem else 0
                bit_sum = sum(sol["c"][k] for k in bit) if bit else 0
                sem_sums.append(sem_sum/1e6)
                bit_sums.append(bit_sum/1e6)
                oks.append(sol["qos_ok"])

        if sums:
            m_sum = np.mean(sums)
            m_rho = np.mean(rhos)
            m_pc = np.mean(pcs)
            m_comp = np.mean(comps)
            m_sem = np.mean(sem_sums) if sem_sums else 0
            m_bit = np.mean(bit_sums) if bit_sums else 0
            ok_rate = np.mean(oks)
            print(f"{name:>15} {m_sum:>10.1f} {m_rho:>7.2f} {m_pc:>6.2f} {m_comp:>9.2f} "
                  f"{m_sem:>9.1f} {m_bit:>9.1f} {ok_rate:>5.0%}")
            results[name] = {
                "sum_c_mbps": m_sum, "rho_sem": m_rho, "pc": m_pc,
                "p_comp": m_comp, "sem_sum": m_sem, "bit_sum": m_bit,
                "qos_rate": ok_rate, "n_states": len(sums),
            }
        else:
            print(f"{name:>15}  INFEASIBLE")

    # 分析：比特用户比例对系统的影响
    print("\n=== 分析 ===")
    if "全语义 (8S+0B)" in results and "混合 4S+4B" in results:
        all_sem = results["全语义 (8S+0B)"]["sum_c_mbps"]
        mixed = results["混合 4S+4B"]["sum_c_mbps"]
        print(f"  全语义 Σc: {all_sem:.1f} Mbps")
        print(f"  混合 4S+4B Σc: {mixed:.1f} Mbps")
        print(f"  变化: {(mixed/all_sem-1)*100:+.0f}%")

    with open(os.path.join(OUT, "sem_bit_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[sem-bit] saved → {OUT}")


if __name__ == "__main__":
    main()
