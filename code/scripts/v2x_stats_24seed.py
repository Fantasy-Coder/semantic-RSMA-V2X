# -*- coding: utf-8 -*-
"""v2x_stats_24seed.py —— 24-seed 统计（v2 主表 + 扩展种子）。

统计单元是 **seed**（24 个：2000–2023，每个 120 状态 = 4 ep × 30 步），不是 480/2880 个相关步。
- seed-level mean / SD / 95% CI（t, df=23）
- 配对差（RSMA−SDMA）：逐状态差 → 逐 seed 均值 → mean、CI、t、p（n=24）
- 比值：ratio_of_means；seed-block bootstrap（重采样 24 个 seed）→ 95% CI
- 次级：episode-block bootstrap（96 episode 块）→ 95% CI
输出 results/zhao_stats_24seed/{summary.json, seed_means.csv}
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_stats_24seed")
os.makedirs(OUT, exist_ok=True)


def load_v2():
    rows = list(csv.DictReader(open(os.path.join(CODE, "results", "zhao_recal_joint_rho_v2", "bench.csv"),
                                   encoding="utf-8-sig")))
    for r in rows:
        r["seed"] = 2000 + int(r["step"]) // 120
        r["ep"] = (int(r["step"]) % 120) // 30
    return rows


def load_expand():
    rows = list(csv.DictReader(open(os.path.join(CODE, "results", "zhao_expand_joint_rho", "bench.csv"),
                                   encoding="utf-8-sig")))
    for r in rows:
        r["seed"] = 2004 + int(r["step"]) // 120
        r["ep"] = (int(r["step"]) % 120) // 30
    return rows


def tci(x):
    x = np.asarray(x, float); n = len(x)
    m = x.mean(); sd = x.std(ddof=1) if n > 1 else 0.0
    se = sd / np.sqrt(n)
    # two-sided 95% t critical values (df 23 → 2.0687); fall back to normal for large n
    try:
        from scipy import stats
        tc = float(stats.t.ppf(0.975, n - 1))
        p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else float("nan")
    except Exception:
        tc = 2.0687 if n == 24 else 1.96
        p = float("nan")
    return {"n": n, "mean": float(m), "sd": float(sd), "se": float(se),
            "ci95": [float(m - tc * se), float(m + tc * se)], "t": float(m / se) if se > 0 else float("nan"), "p": p}


def boot_ci(vals_by_block, stat, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals_by_block)
    B = len(arr)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, B, B)
        out.append(stat(arr[idx]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    v2 = load_v2()
    ex = load_expand()
    allrows = v2 + ex
    assert len(allrows) == 2880, len(allrows)
    seeds = sorted({int(r["seed"]) for r in allrows})
    assert seeds == list(range(2000, 2024)), seeds

    schemes = ["rsma", "sdma", "noma"]
    per_seed = {s: [] for s in schemes}
    for sd in seeds:
        sub = [r for r in allrows if int(r["seed"]) == sd]
        for s in schemes:
            per_seed[s].append(float(np.mean([float(r[f"{s}_mbps"]) for r in sub])))

    out = {"n_states": len(allrows), "n_seeds": len(seeds), "seeds": seeds,
           "note": "unit of inference = seed (24); each seed = 4 ep x 30 steps = 120 states"}
    for s in schemes:
        out[s] = tci(per_seed[s])
        out[s]["mean_of_state_values"] = float(np.mean([float(r[f"{s}_mbps"]) for r in allrows]))

    # paired diff per state -> per-seed mean
    d_state = np.array([float(r["rsma_mbps"]) - float(r["sdma_mbps"]) for r in allrows])
    d_seed = np.array([np.mean(d_state[[i for i, r in enumerate(allrows) if int(r["seed"]) == sd]]) for sd in seeds])
    out["paired_diff_rsma_minus_sdma"] = tci(d_seed)

    # ratio: ratio of seed means; per-seed ratio
    r_seed = np.array(per_seed["rsma"]) / np.array(per_seed["sdma"])
    out["ratio_rsma_over_sdma"] = {
        "ratio_of_means": float(np.mean(per_seed["rsma"]) / np.mean(per_seed["sdma"])),
        "mean_seed_ratio": float(r_seed.mean()), "sd_seed_ratio": float(r_seed.std(ddof=1)),
        "ci95_t": tci(r_seed)["ci95"],
        "seed_block_bootstrap_ci": boot_ci(per_seed["rsma"] / np.array(per_seed["sdma"]), lambda x: x.mean()),
        "n_seed_ratio_gt1": int((r_seed > 1).sum()),
    }
    # ratio using block bootstrap on states-by-seed (ratio of means)
    def ratio_of_means(idx):
        rr = np.array(per_seed["rsma"])[idx].mean(); ss = np.array(per_seed["sdma"])[idx].mean()
        return rr / ss
    out["ratio_rsma_over_sdma"]["seed_block_bootstrap_ci_ratio_of_means"] = boot_ci(
        np.arange(len(seeds)), ratio_of_means)

    # episode-block bootstrap (96 blocks)
    ep_blocks = {}
    for r in allrows:
        key = (int(r["seed"]), int(r["ep"]))
        ep_blocks.setdefault(key, []).append(r)
    ep_keys = sorted(ep_blocks)
    ep_rm = np.array([np.mean([float(x["rsma_mbps"]) for x in ep_blocks[k]]) for k in ep_keys])
    ep_sd = np.array([np.mean([float(x["sdma_mbps"]) for x in ep_blocks[k]]) for k in ep_keys])
    out["episode_block_bootstrap"] = {
        "n_blocks": len(ep_keys),
        "ratio_of_means_ci": boot_ci(ep_rm / ep_sd, lambda x: x.mean()),
        "diff_ci": boot_ci(ep_rm - ep_sd, lambda x: x.mean()),
    }

    # per-seed table
    with open(os.path.join(OUT, "seed_means.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "rsma", "sdma", "noma", "ratio"])
        for i, sd in enumerate(seeds):
            w.writerow([sd, per_seed["rsma"][i], per_seed["sdma"][i], per_seed["noma"][i],
                        per_seed["rsma"][i] / per_seed["sdma"][i]])

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
