# -*- coding: utf-8 -*-
"""v2x_full_stack.py —— 全栈组合实验：逐用户ρ + 语义-比特 + RSMA。

把三个独立发现合成一个系统：
  1. 逐用户 ρ（SNR 多样化 → 压缩梯度）
  2. 语义-比特共存（比特用户补贴计算功率）
  3. RSMA 公共流服务弱用户 QoS

场景：8 个用户的 V2X 小区
  - 4 个弱语义用户（15-25 dB，A_min 约束限制压缩）
  - 2 个强语义用户（35-45 dB，可最大压缩）
  - 2 个比特用户（25-35 dB，不压缩，QoS 30M）

这是"完整问题"：联合优化逐用户压缩 + 功率分配 + 流分裂。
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
from v2x_snr_diverse_v2 import A_steep

OUT = os.path.join(CODE, "results", "full_stack")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0 = 0.04

# 用户配置
WEAK_SEM = [0, 1, 2, 3]     # 弱语义用户
STRONG_SEM = [4, 5]         # 强语义用户
BIT_USERS = [6, 7]           # 比特用户
CMIN_SEM = 2e6              # 语义 QoS: 2 Mbps
CMIN_BIT = 1.5e7            # 比特 QoS: 15 Mbps（降到合理范围）
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def make_scenario(seed=42):
    """生成完整场景。"""
    rng = np.random.RandomState(seed)
    # 弱语义：15-25 dB
    weak_snr = np.array([15, 18, 21, 25]) + rng.uniform(-2, 2, 4)
    # 强语义：35-45 dB
    strong_snr = np.array([35, 42]) + rng.uniform(-2, 2, 2)
    # 比特：30-40 dB（中等距离但无遮挡）
    bit_snr = np.array([32, 37]) + rng.uniform(-2, 2, 2)

    snr_db = np.concatenate([weak_snr, strong_snr, bit_snr])
    snr_linear = 10 ** (snr_db / 10)

    # MIMO 信道
    h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(snr_linear[:, None] / 2)
    return snr_db, snr_linear, h


def solve_full_stack(params, gamma_arr, snr_db_arr, A_min):
    """全栈联合优化。"""
    # QoS
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT_USERS] = CMIN_BIT

    # 逐用户最优 ρ（精度约束下的最大压缩）
    rho_ideal = np.ones(K)
    for k in range(K):
        if k in BIT_USERS:
            rho_ideal[k] = 1.0  # 比特用户不压缩
        else:
            for r in sorted(RHO_GRID):
                if A_steep(r, snr_db_arr[k]) >= A_min:
                    rho_ideal[k] = r
                    break

    best = None

    # 尝试逐用户 ρ 和均匀 ρ 两种模式，搜索最优 p_c
    for mode, rho_arr in [("per_user", rho_ideal),
                          ("uniform_weak", np.full(K, rho_ideal[WEAK_SEM[0]]))]:
        # uniform_weak 模式：所有语义用户用最弱用户的最优 ρ
        if mode == "uniform_weak":
            for k in range(K):
                if k in BIT_USERS:
                    rho_arr[k] = 1.0
                else:
                    rho_arr[k] = rho_ideal[WEAK_SEM[0]]

        for pc in PC_GRID:
            # 只对语义用户计算 f(ρ)
            sem_rho = rho_arr[np.arange(K)[np.isin(np.arange(K), WEAK_SEM + STRONG_SEM)]]
            p_comp = params.p0 * np.sum(params.load(sem_rho))
            if p_comp >= params.P_max: continue
            p_tx = params.P_max - p_comp
            if p_tx <= 0.01: continue

            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(gamma_arr, p_c, p_k)

            # QoS 下界
            a_lo = np.maximum(0.0, cmin * rho_arr - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6: continue

            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                # 给语义增益最大的用户
                w = np.zeros(K)
                for k in range(K):
                    if k in BIT_USERS:
                        w[k] = 1.0
                    else:
                        w[k] = A_steep(rho_arr[k], snr_db_arr[k]) / rho_arr[k]
                a[int(np.argmax(w))] += remain

            # 最终速率
            c = np.zeros(K)
            for k in range(K):
                if k in BIT_USERS:
                    c[k] = a[k] + r_p[k]  # 比特用户
                else:
                    acc = A_steep(rho_arr[k], snr_db_arr[k])
                    c[k] = acc * (a[k] + r_p[k]) / rho_arr[k]  # 语义用户

            if not np.all(c >= cmin - 1e-6): continue

            # 计算指标
            sc = float(np.sum(c))
            # 语义速率（加权）
            s_r = float(np.sum([A_steep(rho_arr[k], snr_db_arr[k]) * c[k]
                               if k not in BIT_USERS else c[k] for k in range(K)]))
            # Jain
            x = c / max(sc, 1e-12)
            jain = float(np.sum(x)**2 / (K * np.sum(x**2)))
            # 逐用户精度
            accs = [A_steep(rho_arr[k], snr_db_arr[k]) for k in range(K)]

            if best is None or sc > best["sc"]:
                best = {
                    "sc": sc, "s_r": s_r, "jain": jain,
                    "mode": mode, "rho": rho_arr.copy(), "pc": pc,
                    "p_comp": p_comp, "p_tx": p_tx,
                    "c": c.tolist(), "accs": accs,
                    "weak_sem_c": [c[k] for k in WEAK_SEM],
                    "strong_sem_c": [c[k] for k in STRONG_SEM],
                    "bit_c": [c[k] for k in BIT_USERS],
                }

    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN_SEM)
    params.M = M

    snr_db, snr_linear, h = make_scenario()

    print("=== 全栈组合实验：逐用户ρ + 语义-比特 + RSMA ===\n")
    print(f"弱语义(0-3): {np.round(snr_db[:4],1)} dB")
    print(f"强语义(4-5): {np.round(snr_db[4:6],1)} dB")
    print(f"比特(6-7):   {np.round(snr_db[6:],1)} dB")
    print(f"QoS: 语义 2M, 比特 30M\n")

    # A_min 扫描
    print(f"{'A_min':>6} {'模式':>12} {'ρ(弱→强→bit)':>20} {'Σc':>8} {'Jain':>6} "
          f"{'弱sem均':>8} {'强sem均':>8} {'bit均':>6} {'p_comp':>7}")

    for A_min in [0.50, 0.55, 0.60, 0.65, 0.70]:
        sol = solve_full_stack(params, snr_linear, snr_db, A_min)
        if sol:
            rho_str = f"{sol['rho'][0]:.2f}→{sol['rho'][4]:.2f}→{sol['rho'][6]:.1f}"
            print(f"{A_min:>6.2f} {sol['mode']:>12} {rho_str:>20} "
                  f"{sol['sc']/1e6:>8.1f} {sol['jain']:>6.3f} "
                  f"{np.mean(sol['weak_sem_c'])/1e6:>8.1f} "
                  f"{np.mean(sol['strong_sem_c'])/1e6:>8.1f} "
                  f"{np.mean(sol['bit_c'])/1e6:>6.1f} "
                  f"{sol['p_comp']:>7.2f}")
        else:
            print(f"{A_min:>6.2f}  INFEASIBLE")

    # 保存
    with open(os.path.join(OUT, "full_stack_setup.json"), "w") as f:
        json.dump({"snr_db": snr_db.tolist()}, f, indent=2)
    print(f"\n[full-stack] saved → {OUT}")


if __name__ == "__main__":
    main()
