"""------------------------------------------------------------
dd_bench.py 多轮汇总：把同一口径下多个 bench.csv 的 reward 均值排到一起。

用法：python scripts/diag/zz_bench_sum.py a.csv b.csv ...
口径：每行先按 (policy, seed) 求均值（同一 seed 可能出现多行），再跨 seed 求均值；
      不同 bench.csv 若共用评测 seed（都是 2000–2003），合起来就是同一批种子的重复；
      若 seed 集合不同（如选参用 1500–1503），只取重复 seed 才可比。
------------------------------------------------------------
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

if len(sys.argv) < 2:
    print("用法: zz_bench_sum.py <bench.csv> [bench.csv ...]")
    sys.exit(1)

rows = []
for p in sys.argv[1:]:
    if not os.path.exists(p):
        print(f"[跳过] 不存在 {p}")
        continue
    with open(p, encoding="utf-8") as f:
        rows.extend(list(csv.DictReader(f)))

# (policy, seed) -> [reward...]
cell = defaultdict(list)
for r in rows:
    cell[(r["policy"], int(r["seed"]))].append(float(r["reward"]))

pols = defaultdict(list)
for (pol, seed), v in cell.items():
    pols[pol].append(float(np.mean(v)))

seeds = defaultdict(set)
for (pol, seed) in cell:
    seeds[pol].add(seed)

order = sorted(pols, key=lambda k: -np.mean(pols[k]))
print(f"{'policy':22s} {'n_seed':>6s} {'seeds':>18s} {'mean':>7s} {'std':>7s}")
for k in order:
    v = np.asarray(pols[k])
    sd = ",".join(str(s) for s in sorted(seeds[k]))
    if len(sd) > 18:
        sd = sd[:15] + "..."
    print(f"{k:22s} {v.size:6d} {sd:>18s} {v.mean():7.4f} {v.std():7.4f}")
