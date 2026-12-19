# -*- coding: utf-8 -*-
"""v2x_recal_joint_rho_merge.py —— 合并分片的 multi-start joint ρ 主表。

用法：python v2x_recal_joint_rho_merge.py [--tag zhao_recal_joint_rho_v2]
输出：results/<tag>/bench.csv、summary.json

取优规则：每状态每方案在候选里取「feasible 优先 → Σc 最大」。
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="zhao_recal_joint_rho")
    args = ap.parse_args()
    OUT = os.path.join(CODE, "results", args.tag)

    files = sorted(glob.glob(os.path.join(OUT, "part_*.csv")))
    rows = []
    for f in files:
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    n_states = max(int(r["step"]) for r in rows) + 1
    n_cands = len({r["cand"] for r in rows})
    assert len(rows) == n_states * 3 * n_cands, (len(rows), n_states, n_cands)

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

    seeds = sorted({int(best[(i, "rsma")]["seed"]) if "seed" in best[(i, "rsma")] else 0 for i in range(n_states)})
    out_rows = []
    for i in range(n_states):
        row = {"step": i}
        for s in ("rsma", "sdma", "noma"):
            b = best[(i, s)]
            row[f"{s}_mbps"] = float(b["sum_c_mbps"])
            row[f"{s}_cand"] = b["cand"]
            row[f"{s}_converged"] = b["converged"].lower() == "true"
            row[f"{s}_n_iter"] = int(float(b.get("n_iter", 0) or 0))
            row[f"{s}_n_proj"] = int(float(b.get("n_proj", 0) or 0))
        out_rows.append(row)

    with open(os.path.join(OUT, "bench.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)

    # seed 由 step 推：480 → 2000 + i//120；扩展集另有 seed 列时用其自身的
    def seed_of(i):
        b = best[(i, "rsma")]
        return int(b["seed"]) if "seed" in b and str(b["seed"]).strip() != "" else 2000 + i // 120

    sd_list = sorted({seed_of(i) for i in range(n_states)})

    summary = {"table": f"{args.tag} (p0=0.04, cmin=1e7) multi-start joint rho + SCA; {n_states} states"}
    for s in ("rsma", "sdma", "noma"):
        v = np.array([r[f"{s}_mbps"] for r in out_rows])
        sm = [float(np.mean([r[f"{s}_mbps"] for r in out_rows if seed_of(r["step"]) == sd])) for sd in sd_list]
        summary[s] = {
            "mean_mbps": float(v.mean()), "std_mbps": float(v.std(ddof=1)),
            "seed_means": sm, "seed_std": float(np.std(sm, ddof=1)),
            "median_mbps": float(np.median(v)),
            "candidate_counts": dict(collections.Counter(r[f"{s}_cand"] for r in out_rows)),
            "converged_rate": float(np.mean([r[f"{s}_converged"] for r in out_rows])),
            "n_power_projected_total": int(sum(r[f"{s}_n_proj"] for r in out_rows)),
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
    # 候选级 feasible / converged
    for s in ("rsma", "sdma", "noma"):
        rs = [r for r in rows if r["scheme"] == s]
        summary.setdefault("candidate_level", {})[s] = {
            "n": len(rs),
            "feasible_rate": float(np.mean([r["feasible"].lower() == "true" for r in rs])),
            "converged_rate": float(np.mean([r["converged"].lower() == "true" for r in rs])),
        }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
