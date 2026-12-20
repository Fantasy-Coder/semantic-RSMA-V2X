# -*- coding: utf-8 -*-
"""audit_v3_sdma_multistart.py — 旧 v3 口径下 SDMA 多初值的 24 状态快筛。

目的：交接13第2项。旧 v3（手设 f、p0=.04、cmin=1e7、K=8/M=4）的 1.3848× 是
按原 SDMA-SCA（单 MRT 起点 + Alg1 精修）得到的。这里**不改参数、不用新 f**，
只取每个 seed 的第一个状态（24 seeds -> 24 states，非按结果挑选），保留该
状态的旧 `rho_final`，重新做一次 SDMA-SCA：
  - single_mrt: 新 Problem、默认 MRT 起点（与旧口径最接近的对照）
  - rzf:        同一 Ptx 的 RZF 私有波束起点
  - rand0..3:   4 个 seeded 的复高斯归一化 W 起点
所有起点均为新 SDMASCAProblem、max_iter=200（旧 v3 同设置）。
新 SDMA = max(single_mrt, rzf, rand0..3 可行值)；与旧 SDMA 的改善只作快筛，
不把“同一旧 rho_final 上的改进”冒充完整 v3 重制。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import _rzf_priv, _random_W, _boot_ci  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "audit_v3_sdma_multistart")
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
RAND_BASE = 770000


def load_rows():
    rows = {}
    for tag in ("zhao_recal_refine_v3", "zhao_expand_refine_v3"):
        for f in glob.glob(os.path.join(RES, tag, "part_*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8-sig")):
                rows[(tag, int(r["step"]), r["scheme"])] = r
    return rows


def _eval_one(task):
    """Evaluate the six SDMA starts for one old-v3 state (top-level for multiprocessing)."""
    tag, seed, st, h, old_r, old_s, rho = task
    p = ZhaoParams(p0=0.04, c_min=1e7, M=4)
    Ptx = p.P_max - p.p0 * float(np.sum(p.load(rho)))
    o0 = zs.sdma_sca_solve(h, rho, params=p,
                           problem=zs.SDMASCAProblem(8, 4, p.B_hz, 1.0), **SCA_KW)
    cands = {"single_mrt": float(o0["sum_c_mbps"]) if o0["feasible"] else -1.0}
    o1 = zs.sdma_sca_solve(h, rho, params=p,
                           problem=zs.SDMASCAProblem(8, 4, p.B_hz, 1.0),
                           W0=_rzf_priv(h, Ptx), **SCA_KW)
    cands["rzf"] = float(o1["sum_c_mbps"]) if o1["feasible"] else -1.0
    for j in range(4):
        oj = zs.sdma_sca_solve(h, rho, params=p,
                               problem=zs.SDMASCAProblem(8, 4, p.B_hz, 1.0),
                               W0=_random_W(h, Ptx, RAND_BASE + int(seed) * 100 + j), **SCA_KW)
        cands[f"rand{j}"] = float(oj["sum_c_mbps"]) if oj["feasible"] else -1.0
    bk = max(cands, key=cands.get)
    new_s = cands[bk]
    return {
        "tag": tag, "seed": int(seed), "step_global": int(st),
        "old_rsma_mbps": float(old_r), "old_sdma_mbps": float(old_s),
        "new_sdma_mbps": float(new_s), "best_kind": bk,
        "single_mrt_mbps": cands["single_mrt"], "rzf_mbps": cands["rzf"],
        **{f"rand{j}_mbps": cands[f"rand{j}"] for j in range(4)},
        "delta_mbps": float(new_s) - float(old_s),
        "delta_pct": 100.0 * (float(new_s) / float(old_s) - 1.0),
        "old_ratio": float(old_r) / float(old_s), "new_ratio": float(old_r) / float(new_s),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("quick24", "all"), default="quick24")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = load_rows()
    tasks = []
    for tag, zname in (("zhao_recal_refine_v3", "zhao_beam_fair/cache.npz"),
                       ("zhao_expand_refine_v3", "zhao_expand_seeds/cache_expand_2004_2023.npz")):
        z = np.load(os.path.join(RES, zname))
        for seed in np.unique(z["seed"]):
            inds = np.where(z["seed"] == seed)[0]
            if args.scope == "quick24":
                inds = inds[:1]  # 每 seed 第一个状态：固定规则，不看结果选
            for i in inds:
                i = int(i); st = int(z["step"][i])
                old_sd = rows[(tag, st, "sdma")]; old_rs = rows[(tag, st, "rsma")]
                rho = np.fromstring(old_sd["rho_final"], sep=";")
                tasks.append((tag, int(seed), st, np.asarray(z["h"][i]).copy(),
                              float(old_rs["best_mbps"]), float(old_sd["best_mbps"]), rho))
    t0 = time.time()
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            records = list(ex.map(_eval_one, tasks, chunksize=24))
    else:
        records = [_eval_one(t) for t in tasks]
    records.sort(key=lambda x: (x["seed"], x["step_global"]))
    stem = "quick24" if args.scope == "quick24" else "all"
    with open(os.path.join(OUT, f"{stem}_rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
    old_s = np.array([x["old_sdma_mbps"] for x in records])
    new_s = np.array([x["new_sdma_mbps"] for x in records])
    old_r = np.array([x["old_rsma_mbps"] for x in records])
    seeds = sorted(set(x["seed"] for x in records))
    per_seed = []
    for sd in seeds:
        g = [x for x in records if x["seed"] == sd]
        mr = float(np.mean([x["old_rsma_mbps"] for x in g]))
        ms_old = float(np.mean([x["old_sdma_mbps"] for x in g]))
        ms_new = float(np.mean([x["new_sdma_mbps"] for x in g]))
        per_seed.append({"seed": sd, "rsma_mean": mr, "old_sdma_mean": ms_old,
                         "new_sdma_mean": ms_new, "old_seed_ratio": mr / ms_old,
                         "new_seed_ratio": mr / ms_new})
    with open(os.path.join(OUT, f"{stem}_seed_means.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys())); w.writeheader(); w.writerows(per_seed)
    old_seed_ratios = np.array([x["old_seed_ratio"] for x in per_seed])
    new_seed_ratios = np.array([x["new_seed_ratio"] for x in per_seed])
    summary = {
        "scope": args.scope, "n_states": len(records), "n_seeds": len(seeds),
        "old_rsma_mean": float(old_r.mean()), "old_sdma_mean": float(old_s.mean()),
        "new_sdma_mean": float(new_s.mean()),
        "delta_sdma_mean_mbps": float((new_s - old_s).mean()),
        "delta_sdma_mean_pct": float(100.0 * (new_s.mean() / old_s.mean() - 1.0)),
        "improved_count": int(np.sum(new_s > old_s + 0.01)),
        "old_ratio_of_means": float(old_r.mean() / old_s.mean()),
        "new_ratio_of_means": float(old_r.mean() / new_s.mean()),
        "old_mean_of_state_ratios": float(np.mean(old_r / old_s)),
        "new_mean_of_state_ratios": float(np.mean(old_r / new_s)),
        "old_mean_seed_ratio": float(old_seed_ratios.mean()),
        "new_mean_seed_ratio": float(new_seed_ratios.mean()),
        "old_seed_ratio_ci95": _boot_ci(old_seed_ratios),
        "new_seed_ratio_ci95": _boot_ci(new_seed_ratios),
        "best_kind_counts": {k: int(sum(1 for x in records if x["best_kind"] == k))
                             for k in ("single_mrt", "rzf", "rand0", "rand1", "rand2", "rand3")},
        "elapsed_s": float(time.time() - t0),
        "note": "old rho_final kept fixed; new SDMA is a lower-bound improvement; full all=2880 states" if args.scope == "all" else
                "Only one per-seed state for quick24; old rho_final kept fixed; new SDMA is a lower-bound improvement, not a full v3 rerun.",
    }
    with open(os.path.join(OUT, f"{stem}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
