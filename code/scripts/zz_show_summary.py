# -*- coding: utf-8 -*-
"""zz_show_summary.py —— 把 eval_summary.csv 打成对齐的终端表格。"""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/eval_main_K8/eval_summary.csv"
with open(path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
COL = [("reward", "reward"), ("uok_rate", "uok"), ("s_se", "s_se"),
       ("min_sat", "min_sat"), ("jain", "jain"), ("fid", "fid"),
       ("delay_ms", "delay"), ("violation", "viol")]
print(f"{'method':9s} {'policy':12s} " + " ".join(f"{n:>15s}" for _, n in COL))
for r in rows:
    cells = []
    for k, _ in COL:
        m = float(r[k + "_mean"])
        s = float(r[k + "_std"])
        cells.append(f"({m:8.3f}±{s:5.3f})")
    print(f"{r['method']:9s} {r['policy']:12s} " + " ".join(cells))
