# -*- coding: utf-8 -*-
"""recheck_k4m8_fair.py —— 在修复后的代码上重跑 Zhao 2025 原设置 (K=4, M=8) 公平对照（24 独立 seed 快筛）。

目的（对应 docs/00-唯一主线.md 待执行第 1 项）：
  验证第十轮修复（_project_power 容差、SCA max_iter=200）之后，
  论文原设置 (K=4, M=8, PL=128.1+37.6lg d_km, 4dB 阴影, p0=0.005, c_min=2e5) 下，
  在同等优化预算（SCA + W-opt）下是否仍呈现 “RSMA ≈ SDMA 打平”。

做法：
  - 24 个独立 seed（2000..2023），每个 seed 取 1 个静态 block fading 信道 h (K=4, M=8)。
  - 候选 ρ：各方案标量解 ρ + uniform [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]。
  - 1) 多起点 SCA（max_iter=200, tol=1e-4, patience=2, solver_tol=1e-6）：
       对 RSMA / SDMA / NOMA 使用同一套 ρ 候选，取 feasible 且 Σc 最大。
       （RSMA 额外记录 p_c/P_tx、converged、n_iter；NOMA 用多起点 MRT init。）
  - 2) W-opt（4 restarts × 300 Adam）：使用与 SCA 选中相同的 ρ（另跑各方案标量解 ρ 做对照）。
  - 同时输出标量 MRT 参考值。
  - 结果写入 results/recheck_k4m8_fair/summary.json 与 rows.csv。
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_channel import ZhaoChannel, ZHAO_K, ZHAO_M  # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS  # noqa: E402
from src import zhao_baselines as zbl  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_beam_baselines as zbb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

UNIFORMS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
H_SEED_BASE = 20261218


def _noma_candidates(h, Ptx):
    h = np.asarray(h, dtype=complex)
    g = np.sum(np.abs(h) ** 2, axis=1)
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    cands = []
    j = int(np.argmin(g))
    cands.append(("mrt_weakest", np.sqrt(Ptx) * hn[j]))
    v = hn.sum(axis=0)
    cands.append(("sum_unit", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    wgt = 1.0 / np.sqrt(np.maximum(g, 1e-12))
    v = (hn * wgt[:, None]).sum(axis=0)
    cands.append(("sum_invsqrt", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    return cands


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
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def _boot_ci(vals, n_boot=2000, seed=42):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return [float(v[0]), float(v[0])] if v.size == 1 else [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out_dir = os.path.join(CODE, "results", "recheck_k4m8_fair")
    os.makedirs(out_dir, exist_ok=True)

    cfg = load_config()
    p = ZhaoParams(M=int(ZHAO_M))  # p0=0.005, c_min=2e5, P_max=1.0, B_hz=10e6, rho_min=0.25, M=8
    K, M = int(ZHAO_K), int(ZHAO_M)

    prob = {
        "rsma": zs.RSMASCAProblem(K, M, p.B_hz, 1.0),
        "sdma": zs.SDMASCAProblem(K, M, p.B_hz, 1.0),
        "noma": zs.NOMASCAProblem(K, M, p.B_hz, 1.0),
    }

    rows = []
    t0 = time.time()
    print(f"[recheck_k4m8] start: n_seeds={n_seeds}, K={K}, M={M}, p0={p.p0}, c_min={p.c_min}", flush=True)

    for s_idx in range(n_seeds):
        seed = 2000 + s_idx
        ch = ZhaoChannel(cfg, np.random.default_rng(seed))
        ch.reset(K, 0.0)
        g0 = np.maximum(ch.snr_linear(1.0), 1e-12)
        h_rng = np.random.default_rng(H_SEED_BASE + seed * 100)
        h = zb.make_channel(g0, rng=h_rng, M=M)

        # Scalar MRT baselines
        best_sc = None
        for pc in PC_FRAC_GRID_RSMAPLUS:
            sol = p.solve_coord(g0, rho_c=float(pc))
            if sol is not None and (best_sc is None or float(sol["sum_c"]) > best_sc[0]):
                best_sc = (float(sol["sum_c"]), float(pc), sol)
        sd_sc = zbl.solve_sdma(p, g0)
        nm_sc = zbl.solve_noma(p, g0)
        ns_sc = zbl.solve_nonsemantic(p, g0)

        rho_scalar = {
            "rsma": np.asarray(best_sc[2]["rho"], dtype=float),
            "sdma": np.asarray(sd_sc["rho"], dtype=float),
            "noma": np.asarray(nm_sc["rho"], dtype=float),
        }
        scalar_mbps = {
            "rsma": best_sc[0] / 1e6,
            "sdma": float(sd_sc["sum_c"]) / 1e6,
            "noma": float(nm_sc["sum_c"]) / 1e6,
            "nonsem": float(ns_sc["sum_c"]) / 1e6,
        }

        rec = {
            "seed": seed,
            "scalar_rsma_mbps": scalar_mbps["rsma"],
            "scalar_rsma_pc": best_sc[1],
            "scalar_sdma_mbps": scalar_mbps["sdma"],
            "scalar_noma_mbps": scalar_mbps["noma"],
            "scalar_nonsem_mbps": scalar_mbps["nonsem"],
        }

        for scheme in ("rsma", "sdma", "noma"):
            cands = [("scalar", rho_scalar[scheme])] + [(f"u{u:.2f}", np.full(K, u)) for u in UNIFORMS]
            best_sca = None
            for cname, rho in cands:
                if scheme == "rsma":
                    mr = zb.mrt_realized(g0, h, rho, rho_c=0.2, params=p)
                    o = zs.sca_solve(h, rho, params=p, problem=prob["rsma"], W0=mr["W"], **SCA_KW)
                    val = float(o["sum_c_mbps"])
                    ok = bool(o["feasible"])
                    conv = bool(o["converged"])
                    nit = int(o["n_iter"])
                    pcf = float(o["p_c"] / max(o["tx_power"], 1e-30))
                    nproj = int(o.get("n_power_projected", 0))
                elif scheme == "sdma":
                    o = zs.sdma_sca_solve(h, rho, params=p, problem=prob["sdma"], **SCA_KW)
                    val = float(o["sum_c_mbps"])
                    ok = bool(o["feasible"])
                    conv = bool(o["converged"])
                    nit = int(o["n_iter"])
                    pcf = 0.0
                    nproj = int(o.get("n_power_projected", 0))
                else:
                    Ptx_n = p.P_max - p.p0 * float(np.sum(p.load(rho)))
                    w0_best, _ = zs._mrt_noma_init(h, rho, p, Ptx_n, 1.0)
                    starts = [("best_mrt", w0_best)] + _noma_candidates(h, Ptx_n)
                    res = []
                    for _, w0 in starts:
                        oo = zs.noma_sca_solve(
                            h, rho, params=p, problem=prob["noma"], W0=w0,
                            max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                            patience=SCA_KW["patience"], margin_bps=0.0,
                            cmin_margin_bps=0.0, solver_tol=SCA_KW["solver_tol"],
                        )
                        res.append(oo)
                    nf = [x for x in res if x["feasible"]]
                    o = max(nf, key=lambda x: x["sum_c_mbps"]) if nf else max(res, key=lambda x: x["sum_c_mbps"])
                    val = float(o["sum_c_mbps"])
                    ok = bool(o["feasible"])
                    conv = bool(o["converged"])
                    nit = int(o["n_iter"])
                    pcf = 1.0
                    nproj = int(o.get("n_power_projected", 0))

                cand_info = (ok, val, cname, rho, conv, nit, pcf, nproj)
                if best_sca is None or (ok and not best_sca[0]) or (ok == best_sca[0] and val > best_sca[1]):
                    best_sca = cand_info

            ok, val, cname, rho_best, conv, nit, pcf, nproj = best_sca
            rec[f"sca_{scheme}_mbps"] = val
            rec[f"sca_{scheme}_cand"] = cname
            rec[f"sca_{scheme}_feas"] = ok
            rec[f"sca_{scheme}_conv"] = conv
            rec[f"sca_{scheme}_niter"] = nit
            rec[f"sca_{scheme}_pcf"] = pcf
            rec[f"sca_{scheme}_nproj"] = nproj

            # W-opt on the same selected rho (4 restarts x 300 Adam)
            wseed = 1000 + seed * 100
            if scheme == "rsma":
                wo = zb.optimize(g0, rho_best, rho_c=0.2, params=p, h=h, seed=wseed,
                                 n_restarts=4, n_iter=300)
                w_pcf = float(wo.get("p_c", 0.0)) / max(float(wo.get("tx_power", 0.0)), 1e-30)
            elif scheme == "sdma":
                wo = zbb.optimize_sdma(g0, rho_best, params=p, h=h, seed=wseed,
                                       n_restarts=4, n_iter=300)
                w_pcf = 0.0
            else:
                wo = zbb.optimize_noma(g0, rho_best, params=p, h=h, seed=wseed,
                                       n_restarts=4, n_iter=300)
                w_pcf = 1.0
            rec[f"wopt_{scheme}_mbps"] = float(wo["sum_c"]) / 1e6
            rec[f"wopt_{scheme}_feas"] = bool(wo.get("feasible", False)) and bool(wo.get("c_min_ok", False))
            rec[f"wopt_{scheme}_pcf"] = w_pcf

        rec["sca_ratio_rsma_sdma"] = rec["sca_rsma_mbps"] / max(rec["sca_sdma_mbps"], 1e-12)
        rec["wopt_ratio_rsma_sdma"] = rec["wopt_rsma_mbps"] / max(rec["wopt_sdma_mbps"], 1e-12)
        rows.append(rec)
        print(
            f"[{s_idx+1:2d}/{n_seeds}] seed={seed} "
            f"SCA: R={rec['sca_rsma_mbps']:.2f}(pc={rec['sca_rsma_pcf']:.3f},{rec['sca_rsma_cand']}) "
            f"S={rec['sca_sdma_mbps']:.2f} N={rec['sca_noma_mbps']:.2f} r={rec['sca_ratio_rsma_sdma']:.4f} | "
            f"Wopt: R={rec['wopt_rsma_mbps']:.2f}(pc={rec['wopt_rsma_pcf']:.3f}) "
            f"S={rec['wopt_sdma_mbps']:.2f} N={rec['wopt_noma_mbps']:.2f} r={rec['wopt_ratio_rsma_sdma']:.4f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    csv_path = os.path.join(out_dir, "rows.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "setup": {"K": K, "M": M, "p0": p.p0, "c_min": p.c_min, "P_max": p.P_max, "B_hz": p.B_hz,
                  "rho_min": p.rho_min, "n_seeds": n_seeds, "sca_kw": SCA_KW, "uniforms": UNIFORMS},
        "scalar_mrt": {k: _stats([r[f"scalar_{k}_mbps"] for r in rows]) for k in ("rsma", "sdma", "noma", "nonsem")},
        "sca": {
            "rsma_mbps": _stats([r["sca_rsma_mbps"] for r in rows]),
            "sdma_mbps": _stats([r["sca_sdma_mbps"] for r in rows]),
            "noma_mbps": _stats([r["sca_noma_mbps"] for r in rows]),
            "rsma_ci95": _boot_ci([r["sca_rsma_mbps"] for r in rows]),
            "sdma_ci95": _boot_ci([r["sca_sdma_mbps"] for r in rows]),
            "ratio_rsma_sdma": _stats([r["sca_ratio_rsma_sdma"] for r in rows]),
            "ratio_ci95": _boot_ci([r["sca_ratio_rsma_sdma"] for r in rows]),
            "rsma_gt_sdma_count": int(sum(1 for r in rows if r["sca_rsma_mbps"] > r["sca_sdma_mbps"])),
            "rsma_pcf": _stats([r["sca_rsma_pcf"] for r in rows]),
            "feas_rate": {k: float(np.mean([r[f"sca_{k}_feas"] for r in rows])) for k in ("rsma", "sdma", "noma")},
            "conv_rate": {k: float(np.mean([r[f"sca_{k}_conv"] for r in rows])) for k in ("rsma", "sdma", "noma")},
            "nproj_sum": {k: int(sum(r[f"sca_{k}_nproj"] for r in rows)) for k in ("rsma", "sdma", "noma")},
        },
        "wopt": {
            "rsma_mbps": _stats([r["wopt_rsma_mbps"] for r in rows]),
            "sdma_mbps": _stats([r["wopt_sdma_mbps"] for r in rows]),
            "noma_mbps": _stats([r["wopt_noma_mbps"] for r in rows]),
            "rsma_ci95": _boot_ci([r["wopt_rsma_mbps"] for r in rows]),
            "sdma_ci95": _boot_ci([r["wopt_sdma_mbps"] for r in rows]),
            "ratio_rsma_sdma": _stats([r["wopt_ratio_rsma_sdma"] for r in rows]),
            "ratio_ci95": _boot_ci([r["wopt_ratio_rsma_sdma"] for r in rows]),
            "rsma_gt_sdma_count": int(sum(1 for r in rows if r["wopt_rsma_mbps"] > r["wopt_sdma_mbps"])),
            "rsma_pcf": _stats([r["wopt_rsma_pcf"] for r in rows]),
            "feas_rate": {k: float(np.mean([r[f"wopt_{k}_feas"] for r in rows])) for k in ("rsma", "sdma", "noma")},
        },
        "elapsed_s": float(time.time() - t0),
    }
    sum_path = os.path.join(out_dir, "summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY (Zhao 2025 K=4, M=8, patched code) ===", flush=True)
    print(f"Scalar MRT: R={summary['scalar_mrt']['rsma']['mean']:.2f}  "
          f"N={summary['scalar_mrt']['noma']['mean']:.2f}  "
          f"S={summary['scalar_mrt']['sdma']['mean']:.2f}  "
          f"NonSem={summary['scalar_mrt']['nonsem']['mean']:.2f} Mbps", flush=True)
    print(f"SCA  (200): R={summary['sca']['rsma_mbps']['mean']:.2f} {summary['sca']['rsma_ci95']}  "
          f"S={summary['sca']['sdma_mbps']['mean']:.2f} {summary['sca']['sdma_ci95']}  "
          f"N={summary['sca']['noma_mbps']['mean']:.2f}  "
          f"ratio={summary['sca']['ratio_rsma_sdma']['mean']:.4f} {summary['sca']['ratio_ci95']}  "
          f"R>S={summary['sca']['rsma_gt_sdma_count']}/{n_seeds}  "
          f"pc_mean={summary['sca']['rsma_pcf']['mean']:.4f}", flush=True)
    print(f"Wopt (4x300): R={summary['wopt']['rsma_mbps']['mean']:.2f} {summary['wopt']['rsma_ci95']}  "
          f"S={summary['wopt']['sdma_mbps']['mean']:.2f} {summary['wopt']['sdma_ci95']}  "
          f"N={summary['wopt']['noma_mbps']['mean']:.2f}  "
          f"ratio={summary['wopt']['ratio_rsma_sdma']['mean']:.4f} {summary['wopt']['ratio_ci95']}  "
          f"R>S={summary['wopt']['rsma_gt_sdma_count']}/{n_seeds}  "
          f"pc_mean={summary['wopt']['rsma_pcf']['mean']:.4f}", flush=True)
    print(f"Saved: {sum_path} ({summary['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
