# -*- coding: utf-8 -*-
"""v2x_stats_24seed_v3.py —— 24-seed 统计（v3 精修主表：Alg1↔SCA）。

数据：zhao_recal_refine_v3（480 状态，seeds 2000–2003）+ zhao_expand_refine_v3（2400 状态，2004–2023）。
统计单元 = seed（24）；方法同 v2x_stats_24seed.py。
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_stats_24seed")


def load_v3(tag, seed0):
    rows = []
    for f in sorted(glob.glob(os.path.join(CODE, "results", tag, "part_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    d = {}
    for r in rows:
        d.setdefault(int(r["step"]), {})[r["scheme"]] = float(r["best_mbps"])
    out = []
    for i in sorted(d):
        out.append({"step": i, "seed": seed0 + i // 120, "ep": (i % 120) // 30,
                    "rsma": d[i]["rsma"], "sdma": d[i]["sdma"]})
    return out


def tci(x):
    x = np.asarray(x, float); n = len(x)
    m = x.mean(); sd = x.std(ddof=1); se = sd / np.sqrt(n)
    from scipy import stats
    tc = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else float("nan")
    return {"n": n, "mean": float(m), "sd": float(sd), "se": float(se),
            "ci95": [float(m - tc * se), float(m + tc * se)],
            "t": float(m / se) if se > 0 else float("nan"), "p": p}


def boot_ci(arr, stat, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed); B = len(arr); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, B, B); vals.append(stat(arr[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    rows = load_v3("zhao_recal_refine_v3", 2000) + load_v3("zhao_expand_refine_v3", 2004)
    assert len(rows) == 2880, len(rows)
    seeds = sorted({r["seed"] for r in rows})
    per_seed = {s: [float(np.mean([r[s] for r in rows if r["seed"] == sd])) for sd in seeds]
                for s in ("rsma", "sdma")}
    out = {"n_states": len(rows), "n_seeds": len(seeds)}
    for s in ("rsma", "sdma"):
        out[s] = tci(per_seed[s])
    d_state = np.array([r["rsma"] - r["sdma"] for r in rows])
    d_seed = np.array([np.mean([d_state[i] for i, r in enumerate(rows) if r["seed"] == sd]) for sd in seeds])
    out["paired_diff"] = tci(d_seed)
    r_seed = np.array(per_seed["rsma"]) / np.array(per_seed["sdma"])
    out["ratio"] = {
        "ratio_of_means": float(np.mean(per_seed["rsma"]) / np.mean(per_seed["sdma"])),
        "mean_seed_ratio": float(r_seed.mean()), "sd_seed_ratio": float(r_seed.std(ddof=1)),
        "ci95": tci(r_seed)["ci95"],
        "seed_block_bootstrap_ci": boot_ci(r_seed, lambda x: x.mean()),
        "n_gt1": int((r_seed > 1).sum()),
    }
    ep_blocks = {}
    for r in rows:
        ep_blocks.setdefault((r["seed"], r["ep"]), []).append(r)
    ks = sorted(ep_blocks)
    erm = np.array([np.mean([x["rsma"] for x in ep_blocks[k]]) for k in ks])
    esd = np.array([np.mean([x["sdma"] for x in ep_blocks[k]]) for k in ks])
    out["episode_block_bootstrap"] = {"n_blocks": len(ks),
                                       "ratio_ci": boot_ci(erm / esd, lambda x: x.mean()),
                                       "diff_ci": boot_ci(erm - esd, lambda x: x.mean())}
    with open(os.path.join(OUT, "summary_v3.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
