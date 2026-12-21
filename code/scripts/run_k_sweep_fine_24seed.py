# -*- coding: utf-8 -*-
"""run_k_sweep_fine_24seed.py —— K 扫描加密补点（把 K 主图凑成 4 曲线 × 9 点）。

协议与 exp_k_sweep.py 完全一致（同一 _run_seed、同 config/η/起点/SCA/seed 3000-3023）；
新增内容：
  A) 奇数 K = 3, 5, 7 的 κ=0 与 κ=0.5（原 exp_k_sweep 只有偶数 K=2,4,6,8,10,12）
  B) 新 κ=0.25（s̄=50M）在 K = 2,3,4,5,6,7,8,10,12 的整条曲线
输出独立目录 code/results/exp_k_sweep_fine_24seed/summary.json，不覆盖既有 exp_k_sweep。
预计 15 cells × 24 seeds = 360 tasks；6 进程并行（内存限制，不用 8）。
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

OUT_DIR = os.path.join(CODE, "results", "exp_k_sweep_fine_24seed")
M_FIXED = 4
SEEDS = list(range(3000, 3024))


def _worker(task):
    from scripts.exp_k_sweep import _run_seed
    K, M, seed, kap, sb = task
    return _run_seed(K, M, seed, kap, sb)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    workers = int(os.environ.get("DSH_KSWEEP_WORKERS", "6"))
    cells = []
    for K in (3, 5, 7):
        cells.append((K, 0.0, 0.0))
        cells.append((K, 0.5, 50e6))
    for K in (2, 3, 4, 5, 6, 7, 8, 10, 12):
        cells.append((K, 0.25, 50e6))
    tasks = [(K, M_FIXED, seed, kap, sb) for (K, kap, sb) in cells for seed in SEEDS]
    t0 = time.time()
    print(f"[k-fine-24seed] {len(cells)} cells, {len(tasks)} tasks, max_workers={workers}", flush=True)
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if done % 24 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    results.sort(key=lambda r: (r["K"], r["kappa"], r["seed"]))
    out = os.path.join(OUT_DIR, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "M": M_FIXED, "seeds": SEEDS, "eta": 0.6,
                "kappas_sbars": [[k, sb] for (k, sb) in
                                  [(0.0, 0.0), (0.5, 50e6), (0.25, 50e6)]],
                "cells": [[K, kap, sb] for (K, kap, sb) in cells],
                "note": "K 加密补点：odd K=3,5,7 for κ=0/.5 + 新 κ=.25 曲线；协议同 exp_k_sweep",
            },
            "elapsed_s": time.time() - t0,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"[k-fine-24seed] DONE {time.time()-t0:.1f}s -> {out}", flush=True)
