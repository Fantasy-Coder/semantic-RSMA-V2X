# -*- coding: utf-8 -*-
"""recheck_2x2_multistart.py —— 修复 K=8, M=4 下 RSMA/NonSem-RSMA 单初值 SCA 局部次优问题（精简快速版）。"""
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

PG_C = (1.0, 0.70, 0.40, 0.25)
PG_A = (-3.333333, -0.7, -0.8)
RHO_U = 0.25
RSMA_PC_INITS = [0.01, 0.20, 0.40]
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
C_MIN = 5.0e6
CONFIG = "configs/v2x_los.yaml"
H_SEED_BASE = 20261220


def _rzf_sdma_W0(h, Ptx, reg=1e-2):
    K, _ = h.shape
    H = np.asarray(h, dtype=complex)
    G = H @ H.conj().T + reg * np.trace(H @ H.conj().T).real / K * np.eye(K)
    try:
        V = H.conj().T @ np.linalg.inv(G)
    except np.linalg.LinAlgError:
        V = H.conj().T
    W_priv = V.T
    W_priv = W_priv / np.maximum(np.linalg.norm(W_priv, axis=1, keepdims=True), 1e-30)
    return W_priv * np.sqrt(Ptx / K)


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size), "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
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


def _run_chunk(args):
    K, M, eta_max, seed_list = args
    cfg = load_config(CONFIG)
    p_tmp = ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    f_min = float(p_tmp.load(np.array([0.25]))[0])
    p0 = float(eta_max * p_tmp.P_max / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)

    prob_rsma = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
    prob_sdma = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)
    rho = np.full(K, RHO_U)
    Ptx = p.P_max - p.p0 * float(np.sum(p.load(rho)))
    rho_ns = np.ones(K)

    rows = []
    for seed in seed_list:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p = p
        env.reset(K, 50.0)
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M)
        h = zb.make_channel(g0, rng=h_rng, M=M)

        noma_mbps = float(zbl.solve_noma(p, g0)["sum_c"]) / 1e6

        # RSMA 3-start
        best_r = None
        for pc_init in RSMA_PC_INITS:
            mr = zb.mrt_realized(g0, h, rho, rho_c=pc_init, params=p)
            o = zs.sca_solve(h, rho, params=p, problem=prob_rsma, W0=mr["W"], **SCA_KW)
            cand = (bool(o["feasible"]), float(o["sum_c_mbps"]), pc_init,
                    float(o["p_c"] / max(o["tx_power"], 1e-30)), bool(o["converged"]))
            if best_r is None or (cand[0] and not best_r[0]) or (cand[0] == best_r[0] and cand[1] > best_r[1]):
                best_r = cand

        # SDMA 2-start (MRT + RZF)
        o1 = zs.sdma_sca_solve(h, rho, params=p, problem=prob_sdma, **SCA_KW)
        o2 = zs.sdma_sca_solve(h, rho, params=p, problem=prob_sdma, W0=_rzf_sdma_W0(h, Ptx), **SCA_KW)
        best_s = None
        for lbl, o in (("mrt", o1), ("rzf", o2)):
            cand = (bool(o["feasible"]), float(o["sum_c_mbps"]), lbl, bool(o["converged"]))
            if best_s is None or (cand[0] and not best_s[0]) or (cand[0] == best_s[0] and cand[1] > best_s[1]):
                best_s = cand

        # NonSem-RSMA 3-start (ρ ≡ 1.0)
        best_ns = None
        for pc_init in RSMA_PC_INITS:
            mr_ns = zb.mrt_realized(g0, h, rho_ns, rho_c=pc_init, params=p)
            o_ns = zs.sca_solve(h, rho_ns, params=p, problem=prob_rsma, W0=mr_ns["W"], **SCA_KW)
            cand = (bool(o_ns["feasible"]), float(o_ns["sum_c_mbps"]), pc_init, bool(o_ns["converged"]))
            if best_ns is None or (cand[0] and not best_ns[0]) or (cand[0] == best_ns[0] and cand[1] > best_ns[1]):
                best_ns = cand

        rows.append({
            "K": K, "M": M, "eta_max": eta_max, "p0": p0, "seed": seed,
            "rsma_mbps": best_r[1], "rsma_feas": best_r[0], "rsma_conv": best_r[4],
            "rsma_init": best_r[2], "rsma_pcf": best_r[3],
            "sdma_mbps": best_s[1], "sdma_feas": best_s[0], "sdma_conv": best_s[3],
            "sdma_init": best_s[2],
            "nonsem_mbps": best_ns[1], "nonsem_feas": best_ns[0], "nonsem_init": best_ns[2],
            "noma_mrt_mbps": noma_mbps,
            "ratio_rsma_sdma": best_r[1] / max(best_s[1], 1e-12),
            "ratio_rsma_nonsem": best_r[1] / max(best_ns[1], 1e-12),
        })
    return rows


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out_dir = os.path.join(CODE, "results", "recheck_2x2_multistart")
    os.makedirs(out_dir, exist_ok=True)
    seeds = [3000 + i for i in range(n_seeds)]
    half = n_seeds // 2
    tasks = [
        (8, 4, 0.30, seeds[:half]),
        (8, 4, 0.30, seeds[half:]),
        (8, 4, 0.60, seeds[:half]),
        (8, 4, 0.60, seeds[half:]),
    ]
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for rs in ex.map(_run_chunk, tasks):
            all_rows.extend(rs)
    all_rows.sort(key=lambda r: (r["eta_max"], r["seed"]))

    with open(os.path.join(out_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summaries = []
    for eta in (0.30, 0.60):
        rows = [r for r in all_rows if r["eta_max"] == eta]
        cs = {
            "K": 8, "M": 4, "eta_max": eta, "p0": rows[0]["p0"], "n_seeds": len(rows),
            "rsma_mbps": _stats([r["rsma_mbps"] for r in rows]),
            "sdma_mbps": _stats([r["sdma_mbps"] for r in rows]),
            "nonsem_mbps": _stats([r["nonsem_mbps"] for r in rows]),
            "noma_mrt_mbps": _stats([r["noma_mrt_mbps"] for r in rows]),
            "ratio_rsma_sdma": _stats([r["ratio_rsma_sdma"] for r in rows]),
            "ratio_ci95": _boot_ci([r["ratio_rsma_sdma"] for r in rows]),
            "ratio_rsma_nonsem": _stats([r["ratio_rsma_nonsem"] for r in rows]),
            "rsma_gt_sdma_count": int(sum(1 for r in rows if r["rsma_mbps"] > r["sdma_mbps"])),
            "sdma_rzf_wins": int(sum(1 for r in rows if r["sdma_init"] == "rzf")),
            "rsma_pcf": _stats([r["rsma_pcf"] for r in rows]),
            "feas_rate": {
                "rsma": float(np.mean([r["rsma_feas"] for r in rows])),
                "sdma": float(np.mean([r["sdma_feas"] for r in rows])),
                "nonsem": float(np.mean([r["nonsem_feas"] for r in rows])),
            },
        }
        summaries.append(cs)
        print(
            f"[MS K=8 M=4 eta={eta:.2f} p0={cs['p0']:.4f}] "
            f"R={cs['rsma_mbps']['mean']:.1f}(med={cs['rsma_mbps']['median']:.1f},min={cs['rsma_mbps']['min']:.1f}) "
            f"S={cs['sdma_mbps']['mean']:.1f}(rzf_win={cs['sdma_rzf_wins']}/{len(rows)}) "
            f"NS={cs['nonsem_mbps']['mean']:.1f}(min={cs['nonsem_mbps']['min']:.1f}) | "
            f"R/S={cs['ratio_rsma_sdma']['mean']:.4f} {cs['ratio_ci95']} "
            f"R>S={cs['rsma_gt_sdma_count']}/{len(rows)} pc={cs['rsma_pcf']['mean']:.3f} "
            f"R/NS={cs['ratio_rsma_nonsem']['mean']:.2f}x",
            flush=True,
        )

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"cells": summaries, "elapsed_s": float(time.time() - t0)}, f, ensure_ascii=False, indent=2)
    print(f"[recheck_2x2_multistart] DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
