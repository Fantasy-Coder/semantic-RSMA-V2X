# -*- coding: utf-8 -*-
"""v2x_theory_experiment_match.py —— 理论闭式解与实验结果的精确匹配验证。

理论：ρ*_k = (A_min/A_max(SNR_k))^(1/β(SNR_k))
实验：网格搜索的最优 ρ

量化：理论值与网格值的偏差，以及由此产生的性能损失。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))

from v2x_snr_diverse_v2 import A_steep, RHO_GRID
from v2x_per_user_rho_module import theoretical, full

OUT = os.path.join(CODE, "results", "theory_match")
os.makedirs(OUT, exist_ok=True)


def main():
    print("=== 理论闭式解 vs 实验网格搜索 ===\n")

    # 多种 SNR 分布
    test_cases = [
        ("理论验证 15-45dB", np.array([15, 18, 21, 25, 35, 38, 42, 45])),
        ("两簇 15/40", np.array([15, 15, 15, 15, 40, 40, 40, 40])),
        ("三簇 15/25/40", np.array([15, 15, 25, 25, 25, 40, 40, 40])),
        ("连续 15-50", np.linspace(15, 50, 8)),
        ("原始 V2X 34-56", np.array([34, 38, 42, 46, 50, 53, 55, 56])),
    ]

    A_MIN = 0.60
    print(f"A_min = {A_MIN}\n")
    print(f"{'场景':>18} {'理论ρ(范围)':>14} {'实验ρ(范围)':>14} {'最大偏差':>8} {'平均偏差':>8}")

    results = []
    for name, snr_db in test_cases:
        snr_arr = np.asarray(snr_db)

        # 理论闭式解
        rho_theory = theoretical(snr_arr, A_MIN)

        # 实验网格搜索
        rho_exp = full(snr_arr, A_MIN)

        # 偏差
        diff = np.abs(rho_theory - rho_exp)
        max_diff = np.max(diff)
        avg_diff = np.mean(diff)

        print(f"{name:>18} [{rho_theory[0]:.3f}-{rho_theory[-1]:.3f}]  "
              f"[{rho_exp[0]:.2f}-{rho_exp[-1]:.2f}]  "
              f"{max_diff:>8.3f}  {avg_diff:>8.3f}")

        # 逐用户比较（前4个）
        if len(results) < 2:
            print(f"  理论: {np.array2string(rho_theory, precision=3)}")
            print(f"  实验: {np.array2string(rho_exp, precision=2)}")
            print()

        results.append({
            "name": name, "max_diff": float(max_diff), "avg_diff": float(avg_diff),
            "rho_theory": rho_theory.tolist(), "rho_exp": rho_exp.tolist(),
        })

    # 分析
    all_max = [r["max_diff"] for r in results]
    all_avg = [r["avg_diff"] for r in results]
    print(f"\n=== 匹配质量 ===")
    print(f"  最大偏差: {max(all_max):.3f}")
    print(f"  平均偏差: {np.mean(all_avg):.3f}")
    print(f"  理论是否可用: {'是' if np.mean(all_avg) < 0.15 else '需网格校正'}")

    # 理论的适用条件
    print(f"\n=== 理论适用条件 ===")
    print(f"  β < 1（压缩惩罚指数小于1）")
    print(f"  A_min < A_max(SNR)（精度下界可达）")
    print(f"  网格足够密（偏差 < 0.05）")

    with open(os.path.join(OUT, "theory_match.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[theory-match] saved → {OUT}")


if __name__ == "__main__":
    main()
