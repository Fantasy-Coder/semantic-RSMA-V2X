# -*- coding: utf-8 -*-
"""v2x_recal_refine_summary.py —— 汇总 v3 逐用户 ρ 精修结果（480 状态）。"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_recal_refine_v3")


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    assert len(rows) == 480 * 2, len(rows)
    by = {}
    for r in rows:
        by.setdefault(r["scheme"], []).append(r)

    res = {}
    for s in ("rsma", "sdma"):
        v2 = np.array([float(r["v2_mbps"]) for r in by[s]])
        v3 = np.array([float(r["best_mbps"]) for r in by[s]])
        sm = [float(np.mean(v3[i * 120:(i + 1) * 120])) for i in range(4)]
        res[s] = {
            "v2_mean": float(v2.mean()), "v3_mean": float(v3.mean()),
            "v3_std": float(v3.std(ddof=1)), "v3_seed_means": sm,
            "v3_seed_std": float(np.std(sm, ddof=1)),
            "mean_gain_pct": float((v3.mean() / v2.mean() - 1) * 100),
            "n_improved": int((v3 > v2 + 1e-9).sum()),
            "n_improved_gt1pct": int((v3 > v2 * 1.01).sum()),
            "rounds_mean": float(np.mean([float(r["best_round"]) for r in by[s]])),
            "rho_unique_mean": float(np.mean([float(r["rho_unique"]) for r in by[s]])),
        }
    r3 = np.array([float(by["rsma"][i]["best_mbps"]) for i in range(480)])
    s3 = np.array([float(by["sdma"][i]["best_mbps"]) for i in range(480)])
    res["ratio_v3"] = {"ratio_of_means": float(r3.mean() / s3.mean()),
                       "mean_of_ratio": float((r3 / s3).mean()),
                       "median": float(np.median(r3 / s3)),
                       "min": float((r3 / s3).min()), "max": float((r3 / s3).max()),
                       "n_gt1": int((r3 > s3).sum())}
    res["ratio_v2"] = float(np.mean([float(r["v2_mbps"]) for r in by["rsma"]]) /
                            np.mean([float(r["v2_mbps"]) for r in by["sdma"]]))
    print(json.dumps(res, indent=2))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
