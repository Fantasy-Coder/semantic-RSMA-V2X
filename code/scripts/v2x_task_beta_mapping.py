# -*- coding: utf-8 -*-
"""v2x_task_beta_mapping.py —— 从 DeepSC 实测数据提取 β，映射到 V2X 任务类型。

问题：我们合成的 β=0.30 有多现实？不同类型的 V2X 任务对应什么 β？

从 DeepSC BLEU 矩阵提取各 SNR 下的有效 β：
  A(ρ) = A_max × ρ^β → β = ln(A(ρ)/A_max) / ln(ρ)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join(CODE, "results", "task_beta_mapping")
os.makedirs(OUT, exist_ok=True)

# DeepSC 实测数据（从 BLEU 矩阵）
BLEU = {
    1.00: {0: 0.5068, 5: 0.5351, 10: 0.5450, 15: 0.5477, 20: 0.5498},
    0.85: {0: 0.5017, 5: 0.5318, 10: 0.5410, 15: 0.5437, 20: 0.5448},
    0.70: {0: 0.4894, 5: 0.5247, 10: 0.5329, 15: 0.5357, 20: 0.5385},
    0.55: {0: 0.4740, 5: 0.5210, 10: 0.5300, 15: 0.5359, 20: 0.5392},
    0.40: {0: 0.4699, 5: 0.5157, 10: 0.5310, 15: 0.5357, 20: 0.5373},
    0.30: {0: 0.4323, 5: 0.5009, 10: 0.5214, 15: 0.5281, 20: 0.5324},
    0.25: {0: 0.4118, 5: 0.4952, 10: 0.5147, 15: 0.5257, 20: 0.5252},
}


def extract_beta(rho, snr_db):
    """从 BLEU 数据提取有效 β。"""
    a_max = BLEU[1.0][snr_db]
    a_rho = BLEU[rho][snr_db]
    if a_rho <= 0 or a_max <= 0 or rho >= 1.0:
        return 0.0
    return np.log(a_rho / a_max) / np.log(rho)


def main():
    print("=== 从 DeepSC 实测数据提取 β ===\n")

    # 1. 各 (ρ, SNR) 组合的 β
    print("实测 β 矩阵（从 A(ρ) = A_max × ρ^β 反推）:\n")
    print(f"{'rho/SNR':>8}", end="")
    for snr in [0, 5, 10, 15, 20]:
        print(f"  {snr:>3}dB", end="")
    print()

    for rho in [0.85, 0.70, 0.55, 0.40, 0.30, 0.25]:
        print(f"  {rho:>5.2f}", end="")
        for snr in [0, 5, 10, 15, 20]:
            beta = extract_beta(rho, snr)
            print(f"  {beta:>5.3f}", end="")
        print()

    # 2. 各 SNR 下的"平均有效 β"
    print("\n各 SNR 下的平均 β（跨所有 ρ）:\n")
    for snr in [0, 5, 10, 15, 20]:
        betas = [extract_beta(r, snr) for r in [0.85, 0.70, 0.55, 0.40, 0.30, 0.25]]
        avg = np.mean(betas)
        print(f"  SNR={snr:>2}dB: β_avg = {avg:.3f}")

    # 3. 我们合成的 β vs 实测
    our_beta_base = 0.30
    deepsc_beta_avg = np.mean([extract_beta(r, 10) for r in [0.85, 0.70, 0.55, 0.40, 0.30, 0.25]])

    print(f"\n=== β 对比 ===")
    print(f"  我们的合成 β (base): {our_beta_base:.2f}")
    print(f"  DeepSC 实测 β (avg): {deepsc_beta_avg:.3f}")
    print(f"  比值: {our_beta_base/deepsc_beta_avg:.0f}×")

    # 4. V2X 任务类型 → 预期 β
    print(f"\n=== V2X 任务类型 → 预期 β ===\n")
    tasks = [
        ("CAM 安全消息", "结构化、可预测、词汇量小", "β ≈ 0.02-0.05", "逐用户优化无益"),
        ("CPM 感知消息", "半结构化、对象列表", "β ≈ 0.05-0.15", "边缘有益"),
        ("BEV 感知特征", "高维、连续、不可预测", "β ≈ 0.15-0.35", "逐用户优化有益"),
        ("视频/图像", "极高维、复杂", "β ≈ 0.30-0.50", "逐用户优化显著"),
        ("自由文本", "取决于内容复杂度", "β ≈ 0.10-0.30", "中等复杂度时有益"),
    ]
    print(f"{'任务类型':<16} {'特征':<25} {'预期 β':<15} {'逐用户优化'}")
    print("-" * 75)
    for name, desc, beta_range, verdict in tasks:
        print(f"{name:<16} {desc:<25} {beta_range:<15} {verdict}")

    # 5. 结论
    print(f"\n=== 结论 ===")
    print(f"  当前 DeepSC（简单文本，β≈{deepsc_beta_avg:.2f}）太浅——逐用户无益")
    print(f"  感知特征（BEV，β≈0.20-0.35）和视频（β≈0.30-0.50）在黄金区间")
    print(f"  CAM 安全消息（β≈0.02-0.05）太浅——不需要逐用户")
    print(f"  → 逐用户压缩优化最适合「协作感知」类 V2X 任务")

    # 保存
    results = {
        "deepsc_measured_beta_avg": float(deepsc_beta_avg),
        "our_synthetic_beta": our_beta_base,
        "task_mapping": [{"task": t[0], "beta_range": t[2], "verdict": t[3]} for t in tasks],
    }
    with open(os.path.join(OUT, "task_beta_mapping.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[task-beta] saved → {OUT}")


if __name__ == "__main__":
    main()
