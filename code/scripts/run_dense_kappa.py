# -*- coding: utf-8 -*-
"""run_dense_kappa.py —— 并行加密 κ 扫描（补充 0.1, 0.2, 0.3, 0.4, 0.6, 0.7）。
与已有的 24-seed κ=0, 0.25, 0.5 合并后，折线图横轴拥有 9 个连续采样点：
κ ∈ [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]。
使用 seeds=[3000, 3001, 3002, 3003] 保持与已有结果完全配对。
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from scripts.exp_kappa import _run_seed  # noqa: E402

OUT_DIR = os.path.join(CODE, "results", "exp_kappa_dense")
os.makedirs(OUT_DIR, exist_ok=True)


def _worker(task):
    res = _run_seed(task, acc_min=None)
    return {
        "K": res["K"],
        "M": res["M"],
        "eta": res["eta"],
        "seed": res["seed"],
        "kappa": res["kappa"],
        "s_bar": res["s_bar"],
        "mode": res["mode"],
        "rsma": None if res["rsma"] is None else {
            k: v for k, v in res["rsma"].items() if k not in ("rho", "W")
        },
        "sdma": None if res["sdma"] is None else {
            k: v for k, v in res["sdma"].items() if k not in ("rho", "W")
        },
    }


def main():
    eta = 0.6
    seeds = [3000, 3001, 3002, 3003]
    arms = [(8, 4), (4, 8)]
    kappas = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7]
    s_bars = [50e6, 100e6]

    tasks = [
        (K, M, eta, s, kap, sb, "joint")
        for (K, M) in arms
        for kap in kappas
        for sb in s_bars
        for s in seeds
    ]
    t0 = time.time()
    print(f"[dense_kappa] {len(tasks)} tasks, max_workers=8", flush=True)
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if done % 12 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # Sort deterministically
    results.sort(key=lambda r: (r["K"], r["M"], r["s_bar"], r["kappa"], r["seed"]))
    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "eta": eta,
                "kappas": kappas,
                "s_bars": s_bars,
                "seeds": seeds,
                "arms": [list(a) for a in arms],
                "mode": "joint",
            },
            "elapsed_s": time.time() - t0,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"[dense_kappa] DONE {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
