# -*- coding: utf-8 -*-
"""exp_2x2_pgf_eta.py —— 2×2 控制变量快筛（PG 推导 f(ρ) + 无量纲计算功耗占比 η_max）。

设计目的：
  1. 采用 Zhao 2024 概率图范式推导的 f_PG(ρ)：
       C = (1.0, 0.70, 0.40, 0.25), A = (-3.333333, -0.7, -0.8)  (f_PG(0.25) = 2.33)
     彻底弃用手设 (-1, -3, -6)。
  2. 用无量纲参数 η_max := K * p0 * f_PG(ρ_min) / P_max 取代有量纲的 p0：
       p0 = η_max * P_max / (K * f_PG(ρ_min))
     这样 K=4 与 K=8 拥有完全相同的“最大计算功耗占总功率比”张力，避免混淆 K 与 p0。
  3. 固定同一信道（V2X highway-LOS, configs/v2x_los.yaml）与同一 QoS（c_min=5e6 bps），
     只切换 (K, M) ∈ {(4,8) 轻载, (8,4) 过载} 与 η_max ∈ {0.30, 0.60}。
  4. 同一优化框架（SCA max_iter=200, 统一 ρ 候选网格）：
       - RSMA (multi-ρ SCA)
       - SDMA (multi-ρ SCA)
       - NonSem-RSMA (ρ ≡ 1.0, SCA —— 衡量语义压缩净增益)
       - NOMA-MRT (诚实标注为 MRT 基线)

用法（在 code/ 下）：
  python scripts/exp_2x2_pgf_eta.py 24
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_baselines as zbl  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

# PG 推导 f(ρ)（来自 scripts/v2x_f_from_pg.py）
PG_C = (1.0, 0.70, 0.40, 0.25)
PG_A = (-3.333333, -0.7, -0.8)

RHO_GRID = [0.25, 0.35, 0.50, 0.70, 1.0]
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
C_MIN = 5.0e6
CONFIG = "configs/v2x_los.yaml"
H_SEED_BASE = 20261220


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
    }


def _boot_ci(vals, n_boot=2000, seed=42):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _run_cell(args):
    K, M, eta_max, n_seeds = args
    t0 = time.time()
    cfg = load_config(CONFIG)

    # 先算出 f_PG(ρ_min)，再由无量纲 η_max 反解 p0
    p_tmp = ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    f_min = float(p_tmp.load(np.array([0.25]))[0])
    p0 = float(eta_max * p_tmp.P_max / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)

    prob_rsma = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
    prob_sdma = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)

    rows = []
    for s_idx in range(n_seeds):
        seed = 3000 + s_idx
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p = p
        env.reset(K, 50.0)
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M)
        h = zb.make_channel(g0, rng=h_rng, M=M)

        # NOMA-MRT 基线（诚实标注为 MRT，避免未收敛 NOMA-SCA 干扰）
        nm = zbl.solve_noma(p, g0)
        noma_mbps = float(nm["sum_c"]) / 1e6

        cands = [(f"u{u:.2f}", np.full(K, u)) for u in RHO_GRID]

        # RSMA multi-ρ SCA
        best_r = None
        for cname, rho in cands:
            mr = zb.mrt_realized(g0, h, rho, rho_c=0.4, params=p)
            o = zs.sca_solve(h, rho, params=p, problem=prob_rsma, W0=mr["W"], **SCA_KW)
            val = float(o["sum_c_mbps"])
            ok = bool(o["feasible"])
            pcf = float(o["p_c"] / max(o["tx_power"], 1e-30))
            cand = (ok, val, cname, pcf, bool(o["converged"]))
            if best_r is None or (ok and not best_r[0]) or (ok == best_r[0] and val > best_r[1]):
                best_r = cand

        # SDMA multi-ρ SCA
        best_s = None
        for cname, rho in cands:
            o = zs.sdma_sca_solve(h, rho, params=p, problem=prob_sdma, **SCA_KW)
            val = float(o["sum_c_mbps"])
            ok = bool(o["feasible"])
            cand = (ok, val, cname, bool(o["converged"]))
            if best_s is None or (ok and not best_s[0]) or (ok == best_s[0] and val > best_s[1]):
                best_s = cand

        # NonSem-RSMA (ρ ≡ 1.0, SCA)
        rho_ns = np.ones(K)
        mr_ns = zb.mrt_realized(g0, h, rho_ns, rho_c=0.2, params=p)
        o_ns = zs.sca_solve(h, rho_ns, params=p, problem=prob_rsma, W0=mr_ns["W"], **SCA_KW)
        ns_ok = bool(o_ns["feasible"])
        ns_val = float(o_ns["sum_c_mbps"])

        ratio = best_r[1] / max(best_s[1], 1e-12)
        sem_gain = best_r[1] / max(ns_val, 1e-12)
        rows.append({
            "K": K, "M": M, "eta_max": eta_max, "p0": p0, "seed": seed,
            "rsma_mbps": best_r[1], "rsma_feas": best_r[0], "rsma_conv": best_r[4],
            "rsma_cand": best_r[2], "rsma_pcf": best_r[3],
            "sdma_mbps": best_s[1], "sdma_feas": best_s[0], "sdma_conv": best_s[3],
            "sdma_cand": best_s[2],
            "nonsem_mbps": ns_val, "nonsem_feas": ns_ok,
            "noma_mrt_mbps": noma_mbps,
            "ratio_rsma_sdma": ratio,
            "ratio_rsma_nonsem": sem_gain,
        })

    cell_sum = {
        "K": K, "M": M, "eta_max": eta_max, "p0": p0, "f_pg_min": f_min,
        "c_min": C_MIN, "n_seeds": n_seeds,
        "rsma_mbps": _stats([r["rsma_mbps"] for r in rows]),
        "sdma_mbps": _stats([r["sdma_mbps"] for r in rows]),
        "nonsem_mbps": _stats([r["nonsem_mbps"] for r in rows]),
        "noma_mrt_mbps": _stats([r["noma_mrt_mbps"] for r in rows]),
        "ratio_rsma_sdma": _stats([r["ratio_rsma_sdma"] for r in rows]),
        "ratio_ci95": _boot_ci([r["ratio_rsma_sdma"] for r in rows]),
        "ratio_rsma_nonsem": _stats([r["ratio_rsma_nonsem"] for r in rows]),
        "rsma_gt_sdma_count": int(sum(1 for r in rows if r["rsma_mbps"] > r["sdma_mbps"])),
        "rsma_pcf": _stats([r["rsma_pcf"] for r in rows]),
        "feas_rate": {
            "rsma": float(np.mean([r["rsma_feas"] for r in rows])),
            "sdma": float(np.mean([r["sdma_feas"] for r in rows])),
            "nonsem": float(np.mean([r["nonsem_feas"] for r in rows])),
        },
        "top_cand_rsma": max(set(r["rsma_cand"] for r in rows),
                             key=lambda c: sum(1 for r in rows if r["rsma_cand"] == c)),
        "elapsed_s": float(time.time() - t0),
    }
    print(
        f"[cell K={K} M={M} eta={eta_max:.2f} p0={p0:.4f}] "
        f"R={cell_sum['rsma_mbps']['mean']:.1f} S={cell_sum['sdma_mbps']['mean']:.1f} "
        f"NS={cell_sum['nonsem_mbps']['mean']:.1f} N(MRT)={cell_sum['noma_mrt_mbps']['mean']:.1f} | "
        f"R/S={cell_sum['ratio_rsma_sdma']['mean']:.4f} {cell_sum['ratio_ci95']} "
        f"R>S={cell_sum['rsma_gt_sdma_count']}/{n_seeds} pc={cell_sum['rsma_pcf']['mean']:.3f} "
        f"R/NS={cell_sum['ratio_rsma_nonsem']['mean']:.2f}x ({cell_sum['elapsed_s']:.1f}s)",
        flush=True,
    )
    return cell_sum, rows


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out_dir = os.path.join(CODE, "results", "exp_2x2_pgf_eta")
    os.makedirs(out_dir, exist_ok=True)

    tasks = [
        (4, 8, 0.30, n_seeds),
        (4, 8, 0.60, n_seeds),
        (8, 4, 0.30, n_seeds),
        (8, 4, 0.60, n_seeds),
    ]
    t0 = time.time()
    all_rows = []
    summaries = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_cell, t) for t in tasks]
        for f in as_completed(futs):
            cs, rs = f.result()
            summaries.append(cs)
            all_rows.extend(rs)

    summaries.sort(key=lambda d: (d["K"], d["eta_max"]))
    with open(os.path.join(out_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"cells": summaries, "elapsed_s": float(time.time() - t0)}, f, ensure_ascii=False, indent=2)
    print(f"[exp_2x2_pgf_eta] ALL DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
