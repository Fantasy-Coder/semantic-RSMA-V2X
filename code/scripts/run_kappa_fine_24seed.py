# -*- coding: utf-8 -*-
"""run_kappa_fine_24seed.py —— κ 加密补点（只为把 κ 主图的数据点密度对齐 Zhao Fig.7/8 的 10 点）。

协议与 run_dense_kappa_24seed.py 完全一致（同一 exp_kappa._run_seed、同一 seeds 3000-3023、
同一 η=0.6、同一 arms、同一 s̄=50M 与起点/SCA 参数）；仅新增 κ 点位，输出独立目录，
不覆盖既有 exp_kappa_dense_24seed / exp_kappa_24seed / _k025 的 summary.json。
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

OUT_DIR = os.path.join(CODE, "results", "exp_kappa_fine_24seed")
os.makedirs(OUT_DIR, exist_ok=True)


def _worker(task):
    from scripts.exp_kappa import _run_seed
    res = _run_seed(task, acc_min=None)
    return {
        "K": res["K"], "M": res["M"], "eta": res["eta"],
        "seed": res["seed"], "kappa": res["kappa"], "s_bar": res["s_bar"],
        "mode": res["mode"],
        "rsma": None if res["rsma"] is None else {
            k: v for k, v in res["rsma"].items() if k not in ("rho", "W")},
        "sdma": None if res["sdma"] is None else {
            k: v for k, v in res["sdma"].items() if k not in ("rho", "W")},
    }


if __name__ == "__main__":
    eta = 0.6
    seeds = list(range(3000, 3024))
    arms = [(8, 4), (4, 8)]
    kappas = [0.025, 0.05, 0.15, 0.35, 0.45]
    s_bars = [50e6]
    workers = int(os.environ.get("DSH_KAPPA_WORKERS", "8"))

    tasks = [
        (K, M, eta, s, kap, sb, "joint")
        for (K, M) in arms
        for kap in kappas
        for sb in s_bars
        for s in seeds
    ]
    t0 = time.time()
    print(f"[kappa-fine-24seed] {len(tasks)} tasks, max_workers={workers}", flush=True)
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

    results.sort(key=lambda r: (r["K"], r["M"], r["s_bar"], r["kappa"], r["seed"]))
    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "eta": eta, "kappas": kappas, "s_bars": s_bars,
                "seeds": seeds, "arms": [list(a) for a in arms], "mode": "joint",
                "note": "κ 加密补点(0.025/0.05/0.15/0.35/0.45, s_bar=50M) 24 seeds；协议同 exp_kappa_dense_24seed",
            },
            "elapsed_s": time.time() - t0,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"[kappa-fine-24seed] DONE {time.time()-t0:.1f}s -> {out_path}", flush=True)
