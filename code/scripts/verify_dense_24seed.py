# -*- coding: utf-8 -*-
"""verify_dense_24seed.py —— 验证 dense κ 24-seed 结果完整性。"""
import json
import os
import sys

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"

# 显式 UTF-8
with open(os.path.join(V2, "code", "results", "exp_kappa_dense_24seed", "summary.json"),
          encoding="utf-8") as f:
    d = json.load(f)
res = d["results"]
print("总任务:", len(res))
print("seeds:", sorted(set(r["seed"] for r in res)))
print("kappas:", sorted(set(r["kappa"] for r in res)))
print("s_bars:", sorted(set(r["s_bar"] for r in res)))
print("arms:", sorted(set((r["K"], r["M"]) for r in res)))
print()

for (K, M) in [(8, 4), (4, 8)]:
    for sb in [50e6, 100e6]:
        for kap in sorted(set(r["kappa"] for r in res)):
            g = [r for r in res if r["K"] == K and r["M"] == M
                 and r["kappa"] == kap and abs(r["s_bar"] - sb) < 1]
            nR = sum(1 for r in g if r["rsma"])
            nS = sum(1 for r in g if r["sdma"])
            # 配对 R/S（同 seed）
            pairs = [(r["rsma"]["value"], r["sdma"]["value"])
                     for r in g if r["rsma"] and r["sdma"]]
            if pairs:
                ratios = np.array([a / b for a, b in pairs])
                print(f"  ({K},{M}) k={kap} sb={sb/1e6:.0f}M: "
                      f"R:{nR}/24 S:{nS}/24 "
                      f"R/S(paired mean)={ratios.mean():.3f} [{len(pairs)} pairs]")
            else:
                print(f"  ({K},{M}) k={kap} sb={sb/1e6:.0f}M: "
                      f"R:{nR}/24 S:{nS}/24")
