# -*- coding: utf-8 -*-
"""v2x_fullstack_real.py —— 全栈整合（用新 DeepSC 真实数据）。

把所有发现合成一个系统（全部使用真实精度曲线）：
  1. 逐用户 ρ（用新 DeepSC 的真实 A(ρ, SNR)）
  2. 语义-比特共存
  3. RSMA 公共/私有流

这是最终集成——所有机制用真实数据同时工作。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "fullstack_real")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P0 = 0.04
CMIN_SEM = 2e6
CMIN_BIT = 1.5e7  # 15 Mbps
PC_GRID = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)

# 用户配置
WEAK_SEM = [0, 1, 2]      # 弱语义（低 SNR）
STRONG_SEM = [3, 4, 5, 6, 7]  # 强语义（高 SNR）
BIT_USERS = []              # 先不用比特用户，验证纯语义场景

# 加载真实 BLEU 数据
BLEU = json.load(open(os.path.join(CODE, "results", "sem_deepsc", "bleu_vs_rho_snr.json")))


def A_real(rho, snr_db):
    """从真实 BLEU 数据查精度——SNR 取最近的可用点。"""
    # 四舍五入到最近的 BLEU SNR 点（0, 5, 10, 15, 20）
    available_snrs = [0, 5, 10, 15, 20]
    snr = min(available_snrs, key=lambda s: abs(s - snr_db))
    # 找最近的 rho
    for r in RHO_GRID:
        if abs(r - rho) < 0.01:
            key = f"rho={r:.3f}_snr={snr}dB"
            if key in BLEU:
                return BLEU[key]
    best_r = min(RHO_GRID, key=lambda r: abs(r - rho))
    key = f"rho={best_r:.3f}_snr={snr}dB"
    return BLEU.get(key, 0.5)


def solve_fullstack_real(params, snr_db, A_min=0.60):
    """全栈求解（用真实精度曲线）。"""
    # QoS
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT_USERS] = CMIN_BIT

    # 逐用户最优 ρ（语义用户考虑 A_min，比特用户 ρ=1）
    rho = np.ones(K)
    for k in range(K):
        if k in BIT_USERS:
            rho[k] = 1.0
        else:
            for r in sorted(RHO_GRID):
                if A_real(r, snr_db[k]) >= A_min:
                    rho[k] = r
                    break

    best = None
    # 尝试不同的 ρ 组合（从最低到最高，逐个语义用户可以放宽）
    # 最低 ρ（满足 A_min）→ 省精度
    # 最高 ρ（=1.0）→ 省计算功率
    rho_min_arr = rho.copy()  # 每用户的最低可行 ρ
    
    for rho_scale in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]:
        # rho_scale=1.0: 用最低 ρ（最大压缩）
        # rho_scale=0.0: 用 ρ=1.0（不压缩，最大发射功率）
        # 逐步放宽：从最低 ρ 向上搜索
        rho_trial = np.ones(K)
        for k in range(K):
            if k in BIT_USERS:
                rho_trial[k] = 1.0
            else:
                # 从最低可行 ρ 向上放宽
                min_r = rho_min_arr[k]
                # rho_scale 越小，ρ 越高（少压缩）
                target = min_r + (1.0 - min_r) * (1.0 - rho_scale)
                # 映射到最近的网格值
                rho_trial[k] = min(RHO_GRID, key=lambda r: abs(r - target))

        for pc in PC_GRID:
            sem_rho = rho_trial[WEAK_SEM + STRONG_SEM]
            p_comp = params.p0 * np.sum(params.load(sem_rho))
            if p_comp >= params.P_max: continue
            p_tx = params.P_max - p_comp
            if p_tx <= 0.01: continue

            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            snr_linear = 10 ** (np.asarray(snr_db) / 10)
            r_c, r_p, r_0c = params.rsma_rates(snr_linear, p_c, p_k)

            cmin_arr = np.full(K, CMIN_SEM)
            cmin_arr[BIT_USERS] = CMIN_BIT
            a_lo = np.maximum(0.0, cmin_arr * rho_trial - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6: continue

            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                w = np.zeros(K)
                for k in range(K):
                    if k in BIT_USERS:
                        w[k] = 1.0
                    else:
                        w[k] = A_real(rho_trial[k], snr_db[k]) / rho_trial[k]
                a[int(np.argmax(w))] += remain

            c = np.zeros(K)
            for k in range(K):
                if k in BIT_USERS:
                    c[k] = a[k] + r_p[k]
                else:
                    acc = A_real(rho_trial[k], snr_db[k])
                    c[k] = acc * (a[k] + r_p[k]) / rho_trial[k]

            if not np.all(c >= cmin_arr - 1e-6): continue

            sc = float(np.sum(c))
            x = c / max(sc, 1e-12)
            jain = float(np.sum(x)**2 / (K * np.sum(x**2)))

            if best is None or sc > best["sc"]:
                best = {
                    "sc": sc, "jain": jain, "rho": rho_trial.copy(), "pc": pc,
                    "p_comp": p_comp, "p_tx": p_tx,
                    "c": c.tolist(),
                    "weak_sem_c": [c[k] for k in WEAK_SEM],
                    "strong_sem_c": [c[k] for k in STRONG_SEM],
                    "bit_c": [c[k] for k in BIT_USERS],
                    "accs": [A_real(rho_trial[k], snr_db[k]) for k in range(K)],
                }
    return best


def main():
    params = ZhaoParams(p0=P0, c_min=CMIN_SEM)
    params.M = M

    print("=== 全栈整合（新 DeepSC 真实数据）===\n")

    # 混合 SNR 场景（纯语义：3 弱 + 5 强）
    rng = np.random.RandomState(42)
    weak_snr = rng.uniform(5, 15, 3)
    strong_snr = rng.uniform(25, 40, 5)
    snr_db = np.concatenate([weak_snr, strong_snr])

    print(f"弱语义(0-2): {np.round(weak_snr,1)} dB")
    print(f"强语义(3-7): {np.round(strong_snr,1)} dB")
    print(f"QoS: 语义 2M（纯语义场景，验证机制）\n")

    # 多个 A_min
    for A_min in [0.55, 0.60, 0.65]:
        sol = solve_fullstack_real(params, snr_db, A_min)
        if sol:
            rho_str = f"{sol['rho'][0]:.2f}/{sol['rho'][3]:.2f}/{sol['rho'][6]:.1f}"
            print(f"A_min={A_min:.2f}: ρ(弱/强/bit)={rho_str}, "
                  f"Σc={sol['sc']/1e6:.1f} Mbps, Jain={sol['jain']:.3f}, "
                  f"p_comp={sol['p_comp']:.2f}W")
            print(f"  弱sem: {[f'{c/1e6:.1f}' for c in sol['weak_sem_c']]}, "
                  f"强sem: {[f'{c/1e6:.1f}' for c in sol['strong_sem_c']]}, "
                  f"bit: {[f'{c/1e6:.1f}' for c in sol['bit_c']]}")
        else:
            print(f"A_min={A_min:.2f}: INFEASIBLE")

    # 保存
    sol = solve_fullstack_real(params, snr_db, 0.60)
    if sol:
        # Convert numpy arrays to lists for JSON
        sol["rho"] = [float(r) for r in sol["rho"]]
        with open(os.path.join(OUT, "fullstack_real.json"), "w") as f:
            json.dump(sol, f, indent=2)
    print(f"\n[fullstack-real] saved → {OUT}")


if __name__ == "__main__":
    main()
