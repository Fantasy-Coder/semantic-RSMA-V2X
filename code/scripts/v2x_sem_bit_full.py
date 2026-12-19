# -*- coding: utf-8 -*-
"""v2x_sem_bit_full.py —— 语义-比特共存的完整实验（标准指标版）。

使用：
  - 新 7 点 A(ρ) 曲线（100 epochs DeepSC）
  - 语义通信标准指标（S-SE, S-R, 端到端时延, 能效, Jain）
  - 不同语义/比特用户比例的完整扫描

输出：论文可直接使用的表格。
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
from v2x_semantic_metrics import SemanticMetrics

OUT = os.path.join(CODE, "results", "sem_bit_full")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
B_HZ = 10e6
P0 = 0.04
PC_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)


def load_A_fn():
    """加载新 A(ρ) 曲线。"""
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rho = np.array(d["fit_grid"]["rho"])
            A = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rho, A, left=A[0], right=A[-1]))
    return lambda r: 1.0


def solve_sem_bit_full(params, g, sem_users, bit_users, A_fn,
                        cmin_sem=1e7, cmin_bit=5e7):
    """语义-比特共存 RSMA 求解（完整版，返回所有指标）。"""
    K = len(sem_users) + len(bit_users)
    is_sem = np.zeros(K, dtype=bool)
    is_sem[sem_users] = True

    cmin = np.full(K, cmin_sem)
    cmin[bit_users] = cmin_bit

    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        rho[sem_users] = rho_sem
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

            # QoS 下界
            a_lo = np.maximum(0.0, cmin * rho - r_p)
            if float(np.sum(a_lo)) > r_0c + 1e-6:
                continue

            a = a_lo.copy()
            remain = r_0c - float(np.sum(a_lo))
            if remain > 0:
                weight = np.zeros(K)
                for k in range(K):
                    if is_sem[k]:
                        weight[k] = A_fn(rho[k]) / rho[k]
                    else:
                        weight[k] = 1.0
                a[int(np.argmax(weight))] += remain

            # 最终速率
            c = np.zeros(K)
            for k in range(K):
                if is_sem[k]:
                    c[k] = (a[k] + r_p[k]) / rho[k]
                else:
                    c[k] = a[k] + r_p[k]

            sum_c = float(np.sum(c))
            if not np.all(c >= cmin - 1e-6):
                continue

            if best is None or sum_c > best["sum_c"]:
                # 语义指标
                acc = np.array([A_fn(r) if is_sem[k] else 1.0
                                for k, r in enumerate(rho)])
                s_r = float(np.sum(acc * c))  # 语义速率
                s_se = s_r / B_HZ  # 语义频谱效率
                ee = s_r / params.P_max  # 能效
                # Jain 公平
                x = c / max(np.sum(c), 1e-12)
                jain = float(np.sum(x)**2 / (K * np.sum(x**2)))
                # 最弱用户时延（编码2ms+传输+解码3ms）
                weakest = int(np.argmin(c))
                msg_bits = 1000
                t_tx_ms = (msg_bits * rho[weakest] / max(c[weakest], 1)) * 1000
                delay_ms = 2.0 + t_tx_ms + 3.0

                best = {
                    "sum_c": sum_c, "s_r": s_r, "s_se": s_se,
                    "ee": ee, "jain": jain, "delay_ms": delay_ms,
                    "rho_sem": rho_sem, "pc": pc, "p_comp": p_comp,
                    "p_tx": p_tx, "c": c.tolist(),
                    "sem_c": [c[k] for k in sem_users] if sem_users else [],
                    "bit_c": [c[k] for k in bit_users] if bit_users else [],
                    "min_c": float(np.min(c)),
                }
    return best


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:24]
    params = ZhaoParams(p0=P0, c_min=1e7)
    params.M = M
    A_fn = load_A_fn()

    configs = [
        ("全语义 (8S+0B)", list(range(K)), []),
        ("混合 (7S+1B)", [0,1,2,3,4,5,6], [7]),
        ("混合 (6S+2B)", [0,1,2,3,4,5], [6,7]),
        ("混合 (5S+3B)", [0,1,2,3,4], [5,6,7]),
        ("混合 (4S+4B)", [0,1,2,3], [4,5,6,7]),
    ]

    print("=== 语义-比特共存：完整指标表 ===\n")
    header = (f"{'配置':>14} {'Σc':>7} {'S-R':>7} {'S-SE':>7} {'EE':>8} "
              f"{'Jain':>6} {'时延':>6} {'ρ_sem':>6} {'p_c':>5} {'p_comp':>7} "
              f"{'sem均':>7} {'bit均':>7} {'min':>6}")
    print(header)
    print("-" * len(header) * 2)

    all_results = {}
    for name, sem, bit in configs:
        sols = []
        for gi in range(min(12, len(gamma0))):
            g = gamma0[gi]
            sol = solve_sem_bit_full(params, g, sem, bit, A_fn)
            if sol:
                sols.append(sol)

        if sols:
            m = {k: np.mean([s[k] for s in sols]) for k in
                 ["sum_c", "s_r", "s_se", "ee", "jain", "delay_ms",
                  "rho_sem", "pc", "p_comp", "min_c"]}
            sem_avg = np.mean([np.mean(s["sem_c"]) for s in sols if s["sem_c"]]) if sem else 0
            bit_avg = np.mean([np.mean(s["bit_c"]) for s in sols if s["bit_c"]]) if bit else 0

            print(f"{name:>14} {m['sum_c']/1e6:>7.1f} {m['s_r']/1e6:>7.1f} "
                  f"{m['s_se']:>7.2f} {m['ee']/1e6:>8.1f} {m['jain']:>6.3f} "
                  f"{m['delay_ms']:>6.1f} {m['rho_sem']:>6.2f} {m['pc']:>5.2f} "
                  f"{m['p_comp']:>7.2f} {sem_avg/1e6:>7.1f} {bit_avg/1e6:>7.1f} "
                  f"{m['min_c']/1e6:>6.1f}")

            all_results[name] = {
                "sum_c_mbps": m["sum_c"]/1e6, "s_r_mbps": m["s_r"]/1e6,
                "s_se_bps_hz": m["s_se"], "ee_mbps_w": m["ee"]/1e6,
                "jain": m["jain"], "delay_ms": m["delay_ms"],
                "rho_sem": m["rho_sem"], "pc": m["pc"], "p_comp": m["p_comp"],
                "sem_avg_mbps": sem_avg/1e6, "bit_avg_mbps": bit_avg/1e6,
                "min_c_mbps": m["min_c"]/1e6, "n_states": len(sols),
            }
        else:
            print(f"{name:>14}  INFEASIBLE")
            all_results[name] = {"feasible": False}

    # 保存
    with open(os.path.join(OUT, "sem_bit_full_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[sem-bit-full] saved → {OUT}")


if __name__ == "__main__":
    main()
