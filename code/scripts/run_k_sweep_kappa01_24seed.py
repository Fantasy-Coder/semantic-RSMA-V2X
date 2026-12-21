# -*- coding: utf-8 -*-
"""run_k_sweep_kappa01_24seed.py —— 为 K 主图补 RSMA κ=0.1 曲线（4 条平滑 RSMA 曲线之一）。

协议与 exp_k_sweep.py 完全一致（同一 _run_seed、同 config/η/起点/SCA、seed 3000-3023）；
κ=0.1, s̄=50M, K=2,3,4,5,6,7,8,10,12；输出独立目录，不覆盖既有数据。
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

OUT_DIR = os.path.join(CODE, "results", "exp_k_sweep_kappa01_24seed")
M_FIXED = 4
SEEDS = list(range(3000, 3024))
KS = [2, 3, 4, 5, 6, 7, 8, 10, 12]


def _worker(task):
    from scripts.exp_k_sweep import _run_seed
    K, M, seed, kap, sb = task
    return _run_seed(K, M, seed, kap, sb)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    workers = int(os.environ.get("DSH_KSWEEP_WORKERS", "6"))
    tasks = [(K, M_FIXED, seed, 0.1, 50e6) for K in KS for seed in SEEDS]
    t0 = time.time()
    print(f"[k-kappa01-24seed] {len(tasks)} tasks, max_workers={workers}", flush=True)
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
                "kappas_sbars": [[0.1, 50e6]], "K_VALUES": KS,
                "note": "K 主图 RSMA κ=0.1 曲线；协议同 exp_k_sweep",
            },
            "elapsed_s": time.time() - t0,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"[k-kappa01-24seed] DONE {time.time()-t0:.1f}s -> {out}", flush=True)
