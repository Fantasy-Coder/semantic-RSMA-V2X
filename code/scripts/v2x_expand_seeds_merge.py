# -*- coding: utf-8 -*-
"""v2x_expand_seeds_merge.py —— 合并 20 个新 seed（2004–2023）的 prep npz。

输出 results/zhao_expand_seeds/cache_expand_2004_2023.npz：
  step(0..2399), seed, episode, t, gamma0, h,
  rho_rsmaplus, rho_sdma, rho_noma_b, sum_rsmaplus, sum_sdma, sum_noma_b
（与 v2x_recal_joint_rho.py --cache/--rho-profiles 兼容：同一文件可兼作二者。）
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "zhao_expand_seeds")


def main():
    files = sorted(glob.glob(os.path.join(OUT, "cache_seeds_*.npz")))
    files = [f for f in files if "cache_seeds_2004_2004" not in f]  # 2004 已单独存在也一起并入
    allf = sorted(glob.glob(os.path.join(OUT, "cache_seeds_*.npz")))
    assert len(allf) == 20, len(allf)
    arr = {}
    for f in allf:
        z = np.load(f)
        for k in z.files:
            arr.setdefault(k, []).append(z[k])
    cat = {k: np.concatenate(v, axis=0) for k, v in arr.items()}
    n = len(cat["seed"])
    assert n == 2400, n
    cat["step"] = np.arange(n)
    np.savez_compressed(os.path.join(OUT, "cache_expand_2004_2023.npz"), **cat)

    s = {"n": int(n), "seeds": [int(x) for x in np.unique(cat["seed"])]}
    s["gamma0_mean_db"] = float(np.mean(10 * np.log10(cat["gamma0"])))
    s["gamma0_min_db"] = float(np.min(10 * np.log10(cat["gamma0"])))
    s["gamma0_max_db"] = float(np.max(10 * np.log10(cat["gamma0"])))
    for k in ("sum_rsmaplus", "sum_sdma", "sum_noma_b"):
        s[k + "_mean_mbps"] = float(np.mean(cat[k]) / 1e6)
    s["rho_rsmaplus_mean"] = float(cat["rho_rsmaplus"].mean())
    s["rho_sdma_unique"] = [float(x) for x in np.unique(cat["rho_sdma"])]
    s["rho_noma_b_mean"] = float(cat["rho_noma_b"].mean())
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
