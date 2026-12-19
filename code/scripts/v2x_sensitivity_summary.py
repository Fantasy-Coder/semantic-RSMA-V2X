# -*- coding: utf-8 -*-
"""v2x_sensitivity_summary.py —— 汇总 p0 / cmin 参数敏感性扫描结果。"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_sens")


def main():
    files = sorted(glob.glob(os.path.join(OUT, "p0_*_cmin_*_part*.csv")))
    bypt = collections.defaultdict(list)
    for f in files:
        m = re.search(r"p0_([0-9.eE+-]+)_cmin_([0-9.eE+-]+)_part", os.path.basename(f))
        if not m:
            continue
        p0 = float(m.group(1)); cmin = float(m.group(2))
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            bypt[(p0, cmin)].append(r)

    out = {}
    for (p0, cmin), rows in sorted(bypt.items()):
        best = {}
        for r in rows:
            key = (int(r["step"]), r["scheme"])
            v = float(r["sum_c_mbps"]); ok = r["feasible"].lower() == "true"
            if key not in best:
                best[key] = (v, ok, r["cand"], bool(r["converged"].lower() == "true"), float(r["pcf"]))
            else:
                bv, bok = best[key][0], best[key][1]
                if (ok and not bok) or (ok == bok and v > bv):
                    best[key] = (v, ok, r["cand"], bool(r["converged"].lower() == "true"), float(r["pcf"]))
        states = sorted({k[0] for k in best})
        res = {"p0": p0, "cmin": cmin, "n_states": len(states)}
        for s in ("rsma", "sdma", "noma"):
            v = np.array([best[(i, s)][0] for i in states if (i, s) in best])
            res[s] = float(v.mean()) if len(v) else float("nan")
            res[f"{s}_feasible"] = int(sum(1 for i in states if (i, s) in best and best[(i, s)][1]))
        res["ratio"] = res["rsma"] / res["sdma"] if res["sdma"] else float("nan")
        res["p_c_mean"] = float(np.mean([best[(i, "rsma")][4] for i in states if (i, "rsma") in best]))
        res["rsma_converged"] = float(np.mean([best[(i, "rsma")][3] for i in states if (i, "rsma") in best]))
        out[f"p0_{p0:g}_cmin_{cmin:g}"] = res

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"{'p0':>5} {'cmin':>8} {'RSMA':>8} {'SDMA':>8} {'NOMA':>8} {'ratio':>6} {'p_c':>6} {'rsma_conv':>9}")
    for k, r in out.items():
        print(f"{r['p0']:>5.2f} {r['cmin']/1e6:>7.1f}M {r['rsma']:>8.1f} {r['sdma']:>8.1f} "
              f"{r['noma']:>8.1f} {r['ratio']:>6.2f} {r['p_c_mean']:>6.2f} {r['rsma_converged']:>9.2f}")


if __name__ == "__main__":
    main()
