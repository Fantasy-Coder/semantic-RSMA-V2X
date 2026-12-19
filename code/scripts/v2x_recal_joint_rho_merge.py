# -*- coding: utf-8 -*-
"""v2x_recal_joint_rho_merge.py —— 合并 8 个分片的 multi-start joint ρ 主表。

输出：
  results/zhao_recal_joint_rho/bench.csv       —— 每状态每方案最优候选（480 行）
  results/zhao_recal_joint_rho/summary.json    —— 均值、步 std、seed std、比率、候选分布
（原始候选级数据：part_*.csv，共 12960 行 = 480 × 3 方案 × 9 候选）
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_recal_joint_rho")


def main():
    files = sorted(glob.glob(os.path.join(OUT, "part_*.csv")))
    rows = []
    for f in files:
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    assert len(rows) == 480 * 3 * 9, len(rows)

    best = {}
    for r in rows:
        key = (int(r["step"]), r["scheme"])
        v = float(r["sum_c_mbps"]); ok = r["feasible"].lower() == "true"
        if key not in best:
            best[key] = r
        else:
            b = best[key]; bv = float(b["sum_c_mbps"]); bok = b["feasible"].lower() == "true"
            if (ok and not bok) or (ok == bok and v > bv):
                best[key] = r

    seeds = [2000 + i // 120 for i in range(480)]
    out_rows = []
    for i in range(480):
        row = {"step": i, "seed": seeds[i]}
        for s in ("rsma", "sdma", "noma"):
            b = best[(i, s)]
            row[f"{s}_mbps"] = float(b["sum_c_mbps"])
            row[f"{s}_cand"] = b["cand"]
            row[f"{s}_converged"] = b["converged"].lower() == "true"
        out_rows.append(row)

    with open(os.path.join(OUT, "bench.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)

    summary = {"table": "重校准标定 (p0=0.04, cmin=1e7) multi-start joint rho + SCA; 480 states; same h"}
    for s in ("rsma", "sdma", "noma"):
        v = np.array([r[f"{s}_mbps"] for r in out_rows])
        sm = [float(np.mean([r[f"{s}_mbps"] for r in out_rows if r["seed"] == sd])) for sd in (2000, 2001, 2002, 2003)]
        summary[s] = {
            "mean_mbps": float(v.mean()), "std_mbps": float(v.std(ddof=1)),
            "seed_means": sm, "seed_std": float(np.std(sm, ddof=1)),
            "median_mbps": float(np.median(v)),
            "candidate_counts": dict(collections.Counter(r[f"{s}_cand"] for r in out_rows)),
            "converged_rate": float(np.mean([r[f"{s}_converged"] for r in out_rows])),
        }
    rv = np.array([r["rsma_mbps"] / r["sdma_mbps"] for r in out_rows])
    sdv = np.array([r["sdma_mbps"] for r in out_rows])
    summary["ratio_rsma_over_sdma"] = {
        "mean_of_ratio": float(rv.mean()), "median": float(np.median(rv)),
        "min": float(rv.min()), "max": float(rv.max()), "n_gt1": int((rv > 1).sum()),
        "ratio_of_means": float(np.mean([r["rsma_mbps"] for r in out_rows]) / sdv.mean()),
    }
    summary["ratio_rsma_over_noma"] = float(
        np.mean([r["rsma_mbps"] for r in out_rows]) / np.mean([r["noma_mbps"] for r in out_rows]))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
