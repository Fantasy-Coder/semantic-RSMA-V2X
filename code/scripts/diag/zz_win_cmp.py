"""------------------------------------------------------------
dd_bench.py 的逐 seed 明细对照：窗口超参把 uok 从 0.447 提到了多少？

dd_win1 与 dd_bc_kap50v2 在同一批评测 seed（2000–2003）上跑，越迁固定，
所以可以逐 seed 比较 uok / min_sat / violation，看提升是真是假。
------------------------------------------------------------
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(CODE, "results", "dd_bc_bench2", "bench.csv")
B = os.path.join(CODE, "results", "dd_win1_bench", "bench.csv")
POL = "dd_bc_kap50v2"
NEW = "dd_win1"


def load(p, pol):
    with open(p, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["policy"] == pol]


ra, rb = load(A, POL), load(B, NEW)
print(f"{'seed':5s} {'uok旧':>6s} {'uok新':>6s} {'min_sat旧':>9s} {'min_sat新':>9s} "
      f"{'viol旧':>7s} {'viol新':>7s} {'R旧':>6s} {'R新':>6s}")
for x, y in zip(ra, rb):
    print(f"{x['seed']:5s} {float(x['uok_rate']):6.3f} {float(y['uok_rate']):6.3f} "
          f"{float(x['min_sat']):9.3f} {float(y['min_sat']):9.3f} "
          f"{float(x['violation']):7.3f} {float(y['violation']):7.3f} "
          f"{float(x['reward']):6.3f} {float(y['reward']):6.3f}")
for k in ("uok_rate", "min_sat", "violation", "reward"):
    print(f"{k:10s} 旧 {np.mean([float(x[k]) for x in ra]):.3f}  新 {np.mean([float(y[k]) for y in rb]):.3f}")
