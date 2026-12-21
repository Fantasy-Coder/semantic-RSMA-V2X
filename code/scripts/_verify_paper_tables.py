# -*- coding: utf-8 -*-
"""_verify_paper_tables.py —— 抽查论文表 5-7 / 5-8 数字 vs raw JSON。"""
import json

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"
d = json.load(open(V2 + r"\code\results\exp_pmax_dense\summary.json", encoding="utf-8"))
recs = d["results"]


def mean(sch, K, M, kap, dbm):
    v = []
    for r in recs:
        if r["K"] == K and r["M"] == M and abs(r["kappa"] - kap) < 1e-9:
            for p in r[sch]:
                if p["p_max_dbm"] == dbm and p["value"] is not None:
                    v.append(p["value"])
    return float(np.mean(v)) if v else float("nan")


print("spot check Pmax (light/over, kappa=.25):")
for dbm in [20, 30, 40]:
    print(dbm, "light R", round(mean("rsma", 4, 8, 0.25, dbm), 1),
          "S", round(mean("sdma", 4, 8, 0.25, dbm), 1),
          "| over R", round(mean("rsma", 8, 4, 0.25, dbm), 1),
          "S", round(mean("sdma", 8, 4, 0.25, dbm), 1))

dk = json.load(open(V2 + r"\code\results\exp_k_sweep\summary.json", encoding="utf-8"))["results"]


def km(sch, K, kap):
    v = [r[sch] for r in dk if r["K"] == K and abs(r["kappa"] - kap) < 1e-9 and r[sch] is not None]
    if not v:
        return None
    return round(float(np.mean(v)), 1), round(float(np.std(v, ddof=1)), 1), len(v)


for K in [2, 4, 6, 8, 10, 12]:
    print("K=", K, "k0 R", km("rsma", K, 0.0), "S", km("sdma", K, 0.0),
          "| k.5 R", km("rsma", K, 0.5), "S", km("sdma", K, 0.5))
