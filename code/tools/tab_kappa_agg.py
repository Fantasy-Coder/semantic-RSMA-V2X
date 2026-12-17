# -*- coding: utf-8 -*-
"""κ_c 汇聚规则敏感性（min / mean / max）汇总表。

数据来源：results/kagg_{min,mean,max}/bench.csv，由 dd_bench.py 在
K=8、v=50 km/h、4 seed（2000–2003）×60 步、freeze=True 下生成，
三次运行除 `semantic.kappa_c_agg` 外完全相同。

输出两张表：
  A. Even / Even@best-g 在三种汇聚下的逐指标对比（κ 恒定的策略基本不动）；
  B. Random / DDPG 两种"κ 逐用户不同"的策略（真正受汇聚规则影响）。
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = ["min", "mean", "max"]
POLS = ["Even", "Even@best-g", "Random", "DDPG"]
COLS = [("reward", "%+.4f"), ("uok_rate", "%+.3f"), ("s_se_net", "%+.1f"),
        ("fid", "%+.3f"), ("delay_ms", "%+.2f")]


def load(mode: str):
    p = os.path.join(CODE_DIR, "results", "kagg_%s" % mode, "bench.csv")
    with open(p, "r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def mean_of(rows, pol, key):
    v = [float(r[key]) for r in rows if r["policy"] == pol]
    return float(np.mean(v)) if v else float("nan")


def main() -> int:
    data = {m: load(m) for m in MODES}
    hdr = "%-13s %-8s " % ("policy", "agg") + " ".join("%11s" % k for k, _ in COLS)
    print(hdr)
    for pol in POLS:
        for m in MODES:
            line = "%-13s %-8s " % (pol, m)
            line += " ".join("%11s" % (fmt % mean_of(data[m], pol, k)) for k, fmt in COLS)
            print(line)
        line = "%-13s %-8s " % (pol, "Δmax-min")
        line += " ".join("%11s" % (fmt % (mean_of(data["max"], pol, k)
                                         - mean_of(data["min"], pol, k)))
                         for k, fmt in COLS)
        print(line)
        print("-" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
