# -*- coding: utf-8 -*-
"""verify_k_sweep.py —— 从 raw JSON 重算 K 扫描全部统计（修正文档表格）。"""
import json
import os

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"
with open(os.path.join(V2, "code", "results", "exp_k_sweep", "summary.json"),
          encoding="utf-8") as f:
    d = json.load(f)
res = d["results"]

print("K 扫描 24-seed 统计（从 raw JSON 重算）：")
print(f"{'K':>3} {'K/M':>4}  {'κ=0 R/S':>10}  {'κ=0.5 R/S':>10}  {'SDMA可行':>12}")
print("-" * 55)
for K in [2, 4, 6, 8, 10, 12]:
    line = f"{K:>3} {K/4:>4.1f}"
    for kap in [0.0, 0.5]:
        g = [r for r in res if r["K"] == K and r["kappa"] == kap]
        R = np.array([r["rsma"] if r["rsma"] else np.nan for r in g])
        S = np.array([r["sdma"] if r["sdma"] else np.nan for r in g])
        nR = int(np.isfinite(R).sum())
        nS = int(np.isfinite(S).sum())
        both = np.isfinite(R) & np.isfinite(S)
        if both.sum() > 0:
            ratio = (R[both] / S[both]).mean()
            line += f"  {ratio:>10.4f}"
        else:
            line += f"  {'N/A':>10}"
        if kap == 0.5:
            line += f"  {nS:>4}/24"
    print(line)
