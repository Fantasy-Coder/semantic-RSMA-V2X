# -*- coding: utf-8 -*-
"""zhao_sca_bench.py —— Zhao 2025 (43)/Algorithm 2 的 SCA smoke 与 480 步同 h/rho 对照。

只新增本文件；不改 `src/zhao.py` / `src/zhao_beam.py` / `src/zhao_env.py`。

用法（在 code/ 目录下，环境 envs/rsma_sem/python.exe）：
    python scripts/zhao_sca_bench.py smoke
    python scripts/zhao_sca_bench.py bench
    python scripts/zhao_sca_bench.py bench --verify-wopt 12
    python scripts/zhao_sca_bench.py bench --limit 60 --tag zhao_sca_K8_60

数据来源：
  * 480 步的 h / rho / gamma0 直接读取 `results/zhao_beam_K8_full/channels.npz`
    （即 4 评测 seed 2000–2003 × 4 episode × 30 step；与既有 MRT/W-opt 完全同 h、同 rho）。
  * MRT-legacy 与 W-opt（4×300, multi-start）直接取 `zhao_beam_K8_full/bench.csv`
    的既有记录，并在 smoke / verify-wopt 子集上重算核对。
  * RSMA-SCA、SDMA-SCA、NOMA-SCA、MRT-realized、MRT-SDMA、MRT-NOMA 本次实时计算。

结果（默认）：
  results/zhao_sca_smoke/  —— 单步（seed 2000 ep0 t0）逐步收敛、基线与耗时
  results/zhao_sca_K8/     —— 480 步全量对照（bench.csv / summary.csv / paired_diff.csv /
                               summary_by_seed.csv / wopt_verify.csv / run_info.json 等）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

REF_DIR = os.path.join(CODE_DIR, "results", "zhao_beam_K8_full")
H_SEED_BASE = 20261218


# ======================================================================
# 通用 I/O / 统计
# ======================================================================
def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size), "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)),
        "max": float(np.max(v)), "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }


def _load_ref():
    z = np.load(os.path.join(REF_DIR, "channels.npz"))
    with open(os.path.join(REF_DIR, "bench.csv"), "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return z, rows


def _noma_candidates(h, rho, params, Ptx):
    """NOMA 的 3 个确定性初始波束：最弱用户 MRT、等权单位方向之和、1/sqrt(gamma0) 加权和。"""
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


def _run_noma_multistart(h, rho, params, problem, max_iter=30, tol=1e-4, patience=2,
                         solver_tol=1e-6, verbose=False):
    """从 3 个确定性初值分别跑 NOMA-SCA，取“可行且 sum_c 最大”的结果并附 starts 摘要。"""
    Ptx = params.P_max - params.p0 * float(np.sum(params.load(rho)))
    cands = _noma_candidates(h, rho, params, Ptx)
    results, t0 = [], time.time()
    for name, w0 in cands:
        o = zs.noma_sca_solve(h, rho, params=params, problem=problem, W0=w0,
                              max_iter=max_iter, tol=tol, patience=patience,
                              margin_bps=0.0, cmin_margin_bps=0.0,
                              solver_tol=solver_tol, verbose=verbose)
        o["start_name"] = name
        o["start_w0"] = w0
        results.append(o)
    feas = [o for o in results if o["feasible"]]
    best = max(feas, key=lambda o: o["sum_c_mbps"]) if feas else max(results, key=lambda o: o["sum_c_mbps"])
    out = dict(best)
    out["n_starts"] = len(results)
    out["n_feasible_starts"] = len(feas)
    out["starts"] = [{
        "name": o["start_name"], "sum_c_mbps": o["sum_c_mbps"],
        "feasible": o["feasible"], "r_0c_mbps": o["r_0c"] / 1e6,
        "n_iter": o["n_iter"], "converged": o["converged"], "time_s": o["time_s"],
    } for o in results]
    out["time_s_total_starts"] = float(time.time() - t0)
    out["method"] = "noma_sca_multistart"
    return out


def _last_rels(hist):
    if len(hist) < 2:
        return None, None
    a, b = hist[-2], hist[-1]
    rs = abs(b["sca_obj_mbps"] - a["sca_obj_mbps"]) / max(abs(a["sca_obj_mbps"]), 1e-15)
    re_ = abs(b["sum_c_mbps"] - a["sum_c_mbps"]) / max(abs(a["sum_c_mbps"]), 1e-15)
    return float(rs), float(re_)


def _hist_rows(out, method):
    rows = []
    for r in out["history"]:
        d = {k: v for k, v in r.items() if k != "W"}
        d["method"] = method
        rows.append(d)
    return rows


def _summary_row(name, label, v, feas, cmin, pwr, t, extra=None):
    st = _stats(v)
    row = {
        "method": name, "label": label, "n": int(st["n"]),
        "sum_c_mean_mbps": st["mean"], "sum_c_std_mbps": st["std"],
        "sum_c_median_mbps": st["median"], "sum_c_min_mbps": st["min"],
        "sum_c_max_mbps": st["max"], "sum_c_p05_mbps": st["p05"],
        "sum_c_p95_mbps": st["p95"],
        "feasible_rate": float(np.mean(feas)) if len(feas) else 0.0,
        "c_min_ok_rate": float(np.mean(cmin)) if len(cmin) else 0.0,
        "mean_power_w": float(np.mean(pwr)) if len(pwr) else 0.0,
        "mean_time_s": float(np.mean(t)) if len(t) else 0.0,
    }
    if extra:
        row.update(extra)
    return row


# ======================================================================
# smoke：seed 2000 ep0 t0
# ======================================================================
def run_smoke(args):
    out_dir = os.path.join(CODE_DIR, "results", args.tag or "zhao_sca_smoke")
    os.makedirs(out_dir, exist_ok=True)
    p = ZhaoParams()
    z, ref_rows = _load_ref()
    step = int(args.step)
    h = z["h"][step].copy()
    rho = z["rho"][step].copy()
    g0 = z["gamma0"][step].copy()
    ref = ref_rows[step]
    seed = int(z["seed"][step]); ep = int(z["episode"][step]); t = int(z["t"][step])
    print(f"[smoke] step={step} seed={seed} ep={ep} t={t} rho={np.round(rho,2)}")
    print(f"[smoke] params: K={h.shape[0]} M={h.shape[1]} B={p.B_hz/1e6}MHz Pmax={p.P_max}W "
          f"p0={p.p0} cmin={p.c_min/1e6}Mbps rho_min={p.rho_min}")

    summary, hist_all = [], []
    # ---- 基线：既有记录 + 实时重算 ----
    leg = zb.mrt_legacy(g0, rho, rho_c=0.2, params=p)
    summary.append({
        "method": "mrt_legacy", "label": "MRT-legacy (scalar rsma_rates + optimal_a, same rho)",
        "sum_c_mbps": leg["sum_c_mbps"], "feasible": leg["feasible"],
        "c_min_ok": leg["c_min_ok"], "power_used_w": leg["power_used"],
        "p_c_frac": leg["p_c"] / max(leg["tx_power"], 1e-30),
        "n_iter": 0, "converged": True, "time_s": np.nan,
        "init_sum_c_mbps": np.nan, "best_iter": 0,
        "notes": f"recorded={float(ref['sum_c_mrt_legacy_mbps']):.6f} Mbps",
    })
    mr = zb.mrt_realized(g0, h, rho, rho_c=0.2, params=p)
    evr = zs.evaluate_rsma(h, mr["W"], rho, p, 1.0)
    summary.append({
        "method": "mrt_realized", "label": "MRT-realized (same h/rho; p_c=0.2Ptx, private equal)",
        "sum_c_mbps": evr["sum_c_mbps"], "feasible": evr["feasible"],
        "c_min_ok": evr["c_min_ok"], "power_used_w": evr["power_used"],
        "p_c_frac": evr["p_c"] / max(evr["tx_power"], 1e-30),
        "n_iter": 0, "converged": True, "time_s": np.nan,
        "init_sum_c_mbps": np.nan, "best_iter": 0,
        "notes": f"mrt_target={mr.get('mrt_target')}",
    })
    summary.append({
        "method": "wopt_recorded", "label": "W-opt recorded in zhao_beam_K8_full (4x300, same h/rho)",
        "sum_c_mbps": float(ref["sum_c_wopt_mbps"]), "feasible": bool(ref["feasible_wopt"]),
        "c_min_ok": bool(ref["c_min_ok_wopt"]),
        "power_used_w": float(ref["power_wopt_w"]),
        "p_c_frac": float(ref["p_c_frac_wopt"]),
        "n_iter": 300, "converged": None, "time_s": float(ref["time_wopt_s"]),
        "init_sum_c_mbps": np.nan, "best_iter": np.nan,
        "notes": f"repair_used={ref['repair_used_wopt']}",
    })

    # ---- W-opt 重算（同 seed、4×300 与 8×600），用于同 h 核对与 Q1 ----
    opt_seed = 1000 + seed * 100 + ep + 100000 * t
    print("[smoke] recomputing W-opt 4x300 and 8x600 on this h ...", flush=True)
    t0 = time.time()
    w4 = zb.optimize(g0, rho, rho_c=0.2, params=p, h=h, seed=opt_seed,
                     n_restarts=4, n_iter=300)
    t_w4 = time.time() - t0
    t0 = time.time()
    w8 = zb.optimize(g0, rho, rho_c=0.2, params=p, h=h, seed=opt_seed,
                     n_restarts=8, n_iter=600)
    t_w8 = time.time() - t0
    for nm, lab, ww, tt in [
        ("wopt_4x300", "W-opt recomputed (4x300, same seed)", w4, t_w4),
        ("wopt_8x600", "W-opt recomputed (8x600, same seed)", w8, t_w8),
    ]:
        summary.append({
            "method": nm, "label": lab, "sum_c_mbps": ww["sum_c_mbps"],
            "feasible": ww["feasible"], "c_min_ok": ww["c_min_ok"],
            "power_used_w": ww["power_used"],
            "p_c_frac": ww["p_c"] / max(ww["tx_power"], 1e-30),
            "n_iter": 300 if nm == "wopt_4x300" else 600,
            "converged": None, "time_s": tt, "init_sum_c_mbps": np.nan,
            "best_iter": np.nan,
            "notes": f"repair_used={ww['repair_used']}",
        })

    # ---- RSMA-SCA (Algorithm 2)，带完整逐轮历史 ----
    print("[smoke] RSMA-SCA from MRT ...", flush=True)
    sca = zs.sca_solve(h, rho, params=p, max_iter=args.max_iter, tol=args.tol,
                       patience=args.patience, margin_bps=args.margin_bps,
                       cmin_margin_bps=args.cmin_margin_bps,
                       solver_tol=args.solver_tol, verbose=True)
    _write_csv(os.path.join(out_dir, "smoke_history_rsma.csv"), _hist_rows(sca, "rsma_sca"))
    np.savez_compressed(os.path.join(out_dir, "smoke_history_rsma_W.npz"),
                        W=np.stack([r["W"] for r in sca["history"]]),
                        iter=np.array([r["iter"] for r in sca["history"]]))
    summary.append({
        "method": "rsma_sca", "label": "RSMA-SCA (Alg 2, eq.(43), from MRT; 30 iters, tol 1e-4)",
        "sum_c_mbps": sca["sum_c_mbps"], "feasible": sca["feasible"],
        "c_min_ok": sca["c_min_ok"], "power_used_w": sca["power_used"],
        "p_c_frac": sca["p_c"] / max(sca["tx_power"], 1e-30),
        "n_iter": sca["n_iter"], "converged": sca["converged"],
        "time_s": sca["time_s"], "init_sum_c_mbps": sca["history"][0]["sum_c_mbps"],
        "best_iter": sca["best_iter"],
        "notes": f"is_dcp={sca['is_dcp']} is_dpp={sca['is_dpp']} a_slack={sca['a_slack']/1e6:+.2e}Mbps",
    })
    # RSMA-SCA 从 W-opt 8x600 热启动（Q1：SCA 能否改进 W-opt / W-opt 是否已到 SCA 局部点）
    print("[smoke] RSMA-SCA warm-started from W-opt 8x600 ...", flush=True)
    sca_w = zs.sca_solve(h, rho, params=p, W0=w8["W"], max_iter=args.max_iter,
                         tol=args.tol, patience=args.patience,
                         margin_bps=args.margin_bps, cmin_margin_bps=args.cmin_margin_bps,
                         solver_tol=args.solver_tol, verbose=False)
    _write_csv(os.path.join(out_dir, "smoke_history_rsma_warm.csv"),
               _hist_rows(sca_w, "rsma_sca_warm_from_wopt"))
    summary.append({
        "method": "rsma_sca_warm_wopt", "label": "RSMA-SCA warm-started at W-opt 8x600 W",
        "sum_c_mbps": sca_w["sum_c_mbps"], "feasible": sca_w["feasible"],
        "c_min_ok": sca_w["c_min_ok"], "power_used_w": sca_w["power_used"],
        "p_c_frac": sca_w["p_c"] / max(sca_w["tx_power"], 1e-30),
        "n_iter": sca_w["n_iter"], "converged": sca_w["converged"],
        "time_s": sca_w["time_s"], "init_sum_c_mbps": sca_w["history"][0]["sum_c_mbps"],
        "best_iter": sca_w["best_iter"], "notes": "Q1 warm-start check",
    })

    # ---- SDMA-SCA / NOMA-SCA ----
    print("[smoke] SDMA-SCA ...", flush=True)
    sdma = zs.sdma_sca_solve(h, rho, params=p, max_iter=args.max_iter, tol=args.tol,
                             patience=args.patience, margin_bps=0.0,
                             cmin_margin_bps=max(args.cmin_margin_bps, 0.0),
                             solver_tol=args.solver_tol, verbose=False)
    _write_csv(os.path.join(out_dir, "smoke_history_sdma.csv"), _hist_rows(sdma, "sdma_sca"))
    summary.append({
        "method": "sdma_sca", "label": "SDMA-SCA (private streams only, same h/rho/Ptx)",
        "sum_c_mbps": sdma["sum_c_mbps"], "feasible": sdma["feasible"],
        "c_min_ok": sdma["c_min_ok"], "power_used_w": sdma["power_used"],
        "p_c_frac": 0.0, "n_iter": sdma["n_iter"], "converged": sdma["converged"],
        "time_s": sdma["time_s"], "init_sum_c_mbps": sdma["history"][0]["sum_c_mbps"],
        "best_iter": sdma["best_iter"],
        "notes": f"is_dcp={sdma['is_dcp']} is_dpp={sdma['is_dpp']}",
    })
    print("[smoke] NOMA-SCA (3 starts) ...", flush=True)
    prob_n = zs.NOMASCAProblem(h.shape[0], h.shape[1], p.B_hz, 1.0)
    noma = _run_noma_multistart(h, rho, p, prob_n, max_iter=args.max_iter,
                                tol=args.tol, patience=args.patience,
                                solver_tol=args.solver_tol, verbose=False)
    _write_csv(os.path.join(out_dir, "smoke_history_noma.csv"), _hist_rows(noma, "noma_sca"))
    summary.append({
        "method": "noma_sca", "label": "NOMA-SCA (common stream only; 3 starts, best feasible)",
        "sum_c_mbps": noma["sum_c_mbps"], "feasible": noma["feasible"],
        "c_min_ok": noma["c_min_ok"], "power_used_w": noma["power_used"],
        "p_c_frac": 1.0, "n_iter": noma["n_iter"], "converged": noma["converged"],
        "time_s": noma["time_s_total_starts"],
        "init_sum_c_mbps": noma["history"][0]["sum_c_mbps"],
        "best_iter": noma["best_iter"],
        "notes": f"best_start={noma['start_name']} feas_starts={noma['n_feasible_starts']}/3 r0c={noma['r_0c']/1e6:.3f}Mbps is_dcp={noma['is_dcp']} is_dpp={noma['is_dpp']}",
    })
    # MRT SDMA / NOMA
    ms = zs.mrt_sdma(h, rho, params=p)
    summary.append({
        "method": "mrt_sdma", "label": "SDMA MRT equal-private-power (same h/rho)",
        "sum_c_mbps": ms["sum_c_mbps"], "feasible": ms["feasible"],
        "c_min_ok": ms["c_min_ok"], "power_used_w": ms["power_used"],
        "p_c_frac": 0.0, "n_iter": 0, "converged": True, "time_s": np.nan,
        "init_sum_c_mbps": np.nan, "best_iter": 0, "notes": "",
    })
    mn = zs.mrt_noma(h, rho, params=p)
    summary.append({
        "method": "mrt_noma", "label": "NOMA MRT w0 (best of K users; same h/rho)",
        "sum_c_mbps": mn["sum_c_mbps"], "feasible": mn["feasible"],
        "c_min_ok": mn["c_min_ok"], "power_used_w": mn["power_used"],
        "p_c_frac": 1.0, "n_iter": 0, "converged": True, "time_s": np.nan,
        "init_sum_c_mbps": np.nan, "best_iter": 0,
        "notes": f"mrt_target={mn.get('mrt_target')} r0c={mn['r_0c']/1e6:.3f}Mbps",
    })
    _write_csv(os.path.join(out_dir, "smoke_summary.csv"), summary)

    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "smoke", "step": step, "seed": seed, "episode": ep, "t": t,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "elapsed_s": None, "args": vars(args),
        "params": {"K": int(h.shape[0]), "M": int(h.shape[1]), "B_hz": p.B_hz,
                   "P_max": p.P_max, "p0": p.p0, "c_min": p.c_min,
                   "rho_min": p.rho_min, "rho": [float(x) for x in rho],
                   "Pcomp": p.p0 * float(np.sum(p.load(rho))),
                   "Ptx": p.P_max - p.p0 * float(np.sum(p.load(rho)))},
        "is_dcp": {"rsma": sca["is_dcp"], "sdma": sdma["is_dcp"], "noma": noma["is_dcp"]},
        "is_dpp": {"rsma": sca["is_dpp"], "sdma": sdma["is_dpp"], "noma": noma["is_dpp"]},
        "history_rsma_exact_mbps": [r["sum_c_mbps"] for r in sca["history"]],
        "history_rsma_sca_obj_mbps": [r["sca_obj_mbps"] for r in sca["history"]],
        "history_rsma_feasible": [r["feasible"] for r in sca["history"]],
        "summary": summary,
        "wopt_verify": {"recorded_sum_c_mbps": float(ref["sum_c_wopt_mbps"]),
                        "recomputed_4x300_mbps": w4["sum_c_mbps"],
                        "recomputed_8x600_mbps": w8["sum_c_mbps"],
                        "time_4x300_s": t_w4, "time_8x600_s": t_w8},
        "noma_starts": noma["starts"],
    }
    with open(os.path.join(out_dir, "smoke_run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    print("\n" + "=" * 108)
    print(f"[smoke] step {step} (seed {seed} ep {ep} t {t}) — sum_c in Mbps")
    print("=" * 108)
    print(f"{'method':<24s} {'sum_c':>9s} {'feas':>5s} {'cmin':>5s} {'power':>8s} {'p_cf':>6s} {'iters':>5s} {'time_s':>8s}")
    for s in summary:
        print(f"{s['method']:<24s} {s['sum_c_mbps']:9.2f} {str(s['feasible']):>5s} {str(s['c_min_ok']):>5s} "
              f"{s['power_used_w']:8.5f} {s['p_c_frac']:6.3f} {str(s['n_iter']):>5s} {s['time_s']:8.3f}")
    print(f"[smoke] RSMA-SCA history: n_iter={sca['n_iter']} converged={sca['converged']} "
          f"best_iter={sca['best_iter']} time={sca['time_s']:.3f}s")
    print(f"[smoke] 落盘 → {out_dir}")
    return 0


# ======================================================================
# bench：480 步全量
# ======================================================================
def run_bench(args):
    out_dir = os.path.join(CODE_DIR, "results", args.tag or "zhao_sca_K8")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    p = ZhaoParams()
    z, ref_rows = _load_ref()
    H, RHO, G0 = z["h"], z["rho"], z["gamma0"]
    N = int(args.limit) if args.limit else H.shape[0]
    seeds = [int(x) for x in np.unique(z["seed"][:N])]
    print(f"[bench] N={N} steps; K={H.shape[1]} M={H.shape[2]}; seeds={seeds}; "
          f"existing ref: {REF_DIR}")
    print(f"[bench] params: B={p.B_hz/1e6}MHz Pmax={p.P_max}W p0={p.p0} cmin={p.c_min/1e6}Mbps "
          f"rho_min={p.rho_min}; SCA max_iter={args.max_iter} tol={args.tol} patience={args.patience} "
          f"margin_bps={args.margin_bps} cmin_margin_bps={args.cmin_margin_bps}")

    prob_r = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_s = zs.SDMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_n = zs.NOMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    print(f"[bench] DCP/DPP: RSMA {prob_r.is_dcp}/{prob_r.is_dpp}  "
          f"SDMA {prob_s.is_dcp}/{prob_s.is_dpp}  NOMA {prob_n.is_dcp}/{prob_n.is_dpp}", flush=True)

    rows = []
    W_rsma_list, W_sdma_list, W_noma_list = [], [], []
    max_mrt_legacy_rel = 0.0
    max_wopt_rel = 0.0
    for i in range(N):
        hi = H[i].copy(); rhoi = RHO[i].copy(); g0i = G0[i].copy()
        ref = ref_rows[i]
        seed = int(z["seed"][i]); ep = int(z["episode"][i]); t = int(z["t"][i])
        # MRT-legacy（同时核对既有记录）
        t0 = time.time()
        leg = zb.mrt_legacy(g0i, rhoi, rho_c=0.2, params=p)
        t_leg = time.time() - t0
        rec_leg = float(ref["sum_c_mrt_legacy_bps"])
        max_mrt_legacy_rel = max(max_mrt_legacy_rel,
                                 abs(leg["sum_c"] - rec_leg) / max(abs(rec_leg), 1.0))
        # MRT-realized（同 h）
        t0 = time.time()
        mr = zb.mrt_realized(g0i, hi, rhoi, rho_c=0.2, params=p)
        ev_mr = zs.evaluate_rsma(hi, mr["W"], rhoi, p, 1.0)
        t_mr = time.time() - t0
        # MRT SDMA / NOMA（同 h）
        ms = zs.mrt_sdma(hi, rhoi, params=p)
        mn = zs.mrt_noma(hi, rhoi, params=p)
        # W-opt：可选在当前环境按同一 seed 重算 4×300（推荐；torch 版本变化会让
        # 边界可行候选的 5 bps 级可行性翻转，存档记录不保证逐点复现）
        opt_seed = 1000 + seed * 100 + ep + 100000 * t
        wopt = None
        if args.rerun_wopt:
            t0 = time.time()
            wopt = zb.optimize(g0i, rhoi, rho_c=0.2, params=p, h=hi, seed=opt_seed,
                               n_restarts=args.wopt_restarts, n_iter=args.wopt_iters)
            t_wopt = time.time() - t0
        else:
            t_wopt = float(ref["time_wopt_s"])
        # RSMA-SCA
        t0 = time.time()
        rs = zs.sca_solve(hi, rhoi, params=p, problem=prob_r, max_iter=args.max_iter,
                          tol=args.tol, patience=args.patience,
                          margin_bps=args.margin_bps, cmin_margin_bps=args.cmin_margin_bps,
                          solver_tol=args.solver_tol)
        rs["_wall"] = time.time() - t0
        # SDMA-SCA
        t0 = time.time()
        ss = zs.sdma_sca_solve(hi, rhoi, params=p, problem=prob_s, max_iter=args.max_iter,
                               tol=args.tol, patience=args.patience,
                               margin_bps=0.0, cmin_margin_bps=args.cmin_margin_bps,
                               solver_tol=args.solver_tol)
        ss["_wall"] = time.time() - t0
        # NOMA-SCA (3 starts)
        t0 = time.time()
        ns = _run_noma_multistart(hi, rhoi, p, prob_n, max_iter=args.max_iter,
                                  tol=args.tol, patience=args.patience,
                                  solver_tol=args.solver_tol)
        ns["_wall"] = time.time() - t0
        W_rsma_list.append(rs["W"]); W_sdma_list.append(ss["W"]); W_noma_list.append(ns["W"])
        rs_last_s, rs_last_e = _last_rels(rs["history"])
        ss_last_s, ss_last_e = _last_rels(ss["history"])
        rec_wopt = float(ref["sum_c_wopt_mbps"])
        if wopt is not None:
            wopt_sum = wopt["sum_c_mbps"]
            wopt_feas = wopt["feasible"]; wopt_cmin = wopt["c_min_ok"]
            wopt_pow = wopt["power_used"]
            wopt_pcf = wopt["p_c"] / max(wopt["tx_power"], 1e-30)
            wopt_repair = wopt["repair_used"]; wopt_time = t_wopt
            wopt_niter = args.wopt_iters
        else:
            wopt_sum = rec_wopt
            wopt_feas = bool(ref["feasible_wopt"]); wopt_cmin = bool(ref["c_min_ok_wopt"])
            wopt_pow = float(ref["power_wopt_w"]); wopt_pcf = float(ref["p_c_frac_wopt"])
            wopt_repair = bool(ref["repair_used_wopt"]); wopt_time = t_wopt
            wopt_niter = 300
        row = {
            "step": i, "seed": seed, "episode": ep, "t": t,
            # MRT-legacy
            "sum_c_mrt_legacy_mbps": leg["sum_c_mbps"], "feasible_mrt_legacy": leg["feasible"],
            "c_min_ok_mrt_legacy": leg["c_min_ok"], "power_mrt_legacy_w": leg["power_used"],
            "time_mrt_legacy_s": t_leg,
            # MRT-realized
            "sum_c_mrt_realized_mbps": ev_mr["sum_c_mbps"], "feasible_mrt_realized": ev_mr["feasible"],
            "c_min_ok_mrt_realized": ev_mr["c_min_ok"], "power_mrt_realized_w": ev_mr["power_used"],
            "p_c_frac_mrt_realized": ev_mr["p_c"] / max(ev_mr["tx_power"], 1e-30),
            "mrt_target": int(mr.get("mrt_target", -1)), "time_mrt_realized_s": t_mr,
            # W-opt（主表用当前环境重算值；同时保留旧记录作对照）
            "sum_c_wopt_mbps": wopt_sum, "feasible_wopt": wopt_feas,
            "c_min_ok_wopt": wopt_cmin, "power_wopt_w": wopt_pow,
            "p_c_frac_wopt": wopt_pcf, "time_wopt_s": wopt_time,
            "repair_used_wopt": wopt_repair, "n_iter_wopt": wopt_niter,
            "sum_c_wopt_recorded_mbps": rec_wopt, "feasible_wopt_recorded": bool(ref["feasible_wopt"]),
            "c_min_ok_wopt_recorded": bool(ref["c_min_ok_wopt"]),
            "power_wopt_recorded_w": float(ref["power_wopt_w"]),
            "p_c_frac_wopt_recorded": float(ref["p_c_frac_wopt"]),
            "time_wopt_recorded_s": float(ref["time_wopt_s"]),
            "repair_used_wopt_recorded": bool(ref["repair_used_wopt"]),
            # RSMA-SCA
            "sum_c_rsma_sca_mbps": rs["sum_c_mbps"], "feasible_rsma_sca": rs["feasible"],
            "c_min_ok_rsma_sca": rs["c_min_ok"], "a_feasible_rsma_sca": rs["a_feasible"],
            "power_rsma_sca_w": rs["power_used"],
            "p_c_frac_rsma_sca": rs["p_c"] / max(rs["tx_power"], 1e-30),
            "a_slack_rsma_sca_mbps": rs["a_slack"] / 1e6,
            "n_iter_rsma_sca": rs["n_iter"], "converged_rsma_sca": rs["converged"],
            "best_iter_rsma_sca": rs["best_iter"],
            "time_rsma_sca_s": rs["_wall"], "init_sum_c_rsma_sca_mbps": rs["history"][0]["sum_c_mbps"],
            "iter1_sum_c_rsma_sca_mbps": rs["history"][1]["sum_c_mbps"] if len(rs["history"]) > 1 else np.nan,
            "last_rel_surr_rsma_sca": rs_last_s, "last_rel_exact_rsma_sca": rs_last_e,
            # SDMA-SCA
            "sum_c_sdma_sca_mbps": ss["sum_c_mbps"], "feasible_sdma_sca": ss["feasible"],
            "c_min_ok_sdma_sca": ss["c_min_ok"], "power_sdma_sca_w": ss["power_used"],
            "n_iter_sdma_sca": ss["n_iter"], "converged_sdma_sca": ss["converged"],
            "time_sdma_sca_s": ss["_wall"], "init_sum_c_sdma_sca_mbps": ss["history"][0]["sum_c_mbps"],
            "last_rel_exact_sdma_sca": ss_last_e,
            # NOMA-SCA
            "sum_c_noma_sca_mbps": ns["sum_c_mbps"], "feasible_noma_sca": ns["feasible"],
            "c_min_ok_noma_sca": ns["c_min_ok"], "power_noma_sca_w": ns["power_used"],
            "p_c_frac_noma_sca": 1.0, "n_iter_noma_sca": ns["n_iter"],
            "converged_noma_sca": ns["converged"], "time_noma_sca_s": ns["_wall"],
            "n_starts_noma_sca": ns["n_starts"], "n_feasible_starts_noma_sca": ns["n_feasible_starts"],
            "best_start_noma_sca": ns["start_name"],
            "init_sum_c_noma_sca_mbps": ns["history"][0]["sum_c_mbps"],
            "r_0c_noma_sca_mbps": ns["r_0c"] / 1e6,
            # MRT SDMA/NOMA
            "sum_c_mrt_sdma_mbps": ms["sum_c_mbps"], "feasible_mrt_sdma": ms["feasible"],
            "c_min_ok_mrt_sdma": ms["c_min_ok"],
            "sum_c_mrt_noma_mbps": mn["sum_c_mbps"], "feasible_mrt_noma": mn["feasible"],
            "c_min_ok_mrt_noma": mn["c_min_ok"], "r_0c_mrt_noma_mbps": mn["r_0c"] / 1e6,
            # 配对差
            "diff_sca_minus_wopt_mbps": rs["sum_c_mbps"] - wopt_sum,
            "gain_sca_vs_wopt_pct": (rs["sum_c_mbps"] / max(wopt_sum, 1e-12) - 1.0) * 100.0,
            "diff_sca_minus_mrt_legacy_mbps": rs["sum_c_mbps"] - leg["sum_c_mbps"],
            "gain_sca_vs_mrt_legacy_pct": (rs["sum_c_mbps"] / max(leg["sum_c_mbps"], 1e-12) - 1.0) * 100.0,
            "diff_sca_minus_mrt_realized_mbps": rs["sum_c_mbps"] - ev_mr["sum_c_mbps"],
            "diff_sca_minus_sdma_sca_mbps": rs["sum_c_mbps"] - ss["sum_c_mbps"],
            "gain_sca_vs_sdma_sca_pct": (rs["sum_c_mbps"] / max(ss["sum_c_mbps"], 1e-12) - 1.0) * 100.0,
            "diff_sca_minus_noma_sca_mbps": rs["sum_c_mbps"] - ns["sum_c_mbps"],
            "diff_sdma_sca_minus_mrt_sdma_mbps": ss["sum_c_mbps"] - ms["sum_c_mbps"],
            "gain_sdma_sca_vs_mrt_sdma_pct": (ss["sum_c_mbps"] / max(ms["sum_c_mbps"], 1e-12) - 1.0) * 100.0,
            "diff_noma_sca_minus_mrt_noma_mbps": ns["sum_c_mbps"] - mn["sum_c_mbps"],
        }
        rows.append(row)
        if (i + 1) % 30 == 0 or i == 0 or i == N - 1:
            print(f"[{i+1:3d}/{N}] seed={seed} ep={ep} t={t} "
                  f"MRTleg={leg['sum_c_mbps']:7.2f} Wopt={wopt_sum:7.2f} "
                  f"SCA={rs['sum_c_mbps']:7.2f}(n={rs['n_iter']},conv={rs['converged']}) "
                  f"SDMA={ss['sum_c_mbps']:7.2f} NOMA={ns['sum_c_mbps']:6.2f} "
                  f"t_sca={rs['_wall']:.2f}s t_sdma={ss['_wall']:.2f}s t_noma={ns['_wall']:.2f}s "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)

    # ---------------- 落盘主表 ----------------
    _write_csv(os.path.join(out_dir, "bench.csv"), rows)
    np.savez_compressed(os.path.join(out_dir, "W_sca.npz"),
                        W_rsma=np.stack(W_rsma_list), W_sdma=np.stack(W_sdma_list),
                        w0_noma=np.stack(W_noma_list))
    np.savez_compressed(os.path.join(out_dir, "channels_ref.npz"),
                        gamma0=G0[:N], h=H[:N], rho=RHO[:N],
                        seed=z["seed"][:N], episode=z["episode"][:N], t=z["t"][:N])

    # ---------------- 汇总 ----------------
    def col(key):
        return np.array([float(r[key]) for r in rows], dtype=float)

    def bcol(key):
        return np.array([bool(r[key]) for r in rows], dtype=bool)

    methods = [
        ("mrt_legacy", "MRT-legacy (scalar model, same rho)",
         col("sum_c_mrt_legacy_mbps"), bcol("feasible_mrt_legacy"), bcol("c_min_ok_mrt_legacy"),
         col("power_mrt_legacy_w"), col("time_mrt_legacy_s"), {}),
        ("mrt_realized", "MRT-realized (same h/rho, p_c=0.2Ptx, private equal)",
         col("sum_c_mrt_realized_mbps"), bcol("feasible_mrt_realized"), bcol("c_min_ok_mrt_realized"),
         col("power_mrt_realized_w"), col("time_mrt_realized_s"), {}),
        ("wopt", "W-opt (zhao_beam.optimize 4x300, same h/rho, current env)",
         col("sum_c_wopt_mbps"), bcol("feasible_wopt"), bcol("c_min_ok_wopt"),
         col("power_wopt_w"), col("time_wopt_s"), {}),
        ("rsma_sca", "RSMA-SCA (Alg 2, eq.(43), from MRT, 30 iters)",
         col("sum_c_rsma_sca_mbps"), bcol("feasible_rsma_sca"), bcol("c_min_ok_rsma_sca"),
         col("power_rsma_sca_w"), col("time_rsma_sca_s"),
         {"mean_n_iter": float(np.mean(col("n_iter_rsma_sca"))),
          "converged_rate": float(np.mean(bcol("converged_rsma_sca"))),
          "mean_final_rel_exact": float(np.nanmean(col("last_rel_exact_rsma_sca"))),
          "mean_init_sum_c_mbps": float(np.mean(col("init_sum_c_rsma_sca_mbps")))}),
        ("sdma_sca", "SDMA-SCA (private only; same h/rho/Ptx)",
         col("sum_c_sdma_sca_mbps"), bcol("feasible_sdma_sca"), bcol("c_min_ok_sdma_sca"),
         col("power_sdma_sca_w"), col("time_sdma_sca_s"),
         {"mean_n_iter": float(np.mean(col("n_iter_sdma_sca"))),
          "converged_rate": float(np.mean(bcol("converged_sdma_sca"))),
          "mean_init_sum_c_mbps": float(np.mean(col("init_sum_c_sdma_sca_mbps")))}),
        ("noma_sca", "NOMA-SCA (common only; 3 starts, best feasible; same h/rho/Ptx)",
         col("sum_c_noma_sca_mbps"), bcol("feasible_noma_sca"), bcol("c_min_ok_noma_sca"),
         col("power_noma_sca_w"), col("time_noma_sca_s"),
         {"mean_n_iter": float(np.mean(col("n_iter_noma_sca"))),
          "converged_rate": float(np.mean(bcol("converged_noma_sca"))),
          "feasible_starts_mean": float(np.mean(col("n_feasible_starts_noma_sca")))}),
        ("mrt_sdma", "SDMA MRT equal-private-power (same h/rho)",
         col("sum_c_mrt_sdma_mbps"), bcol("feasible_mrt_sdma"), bcol("c_min_ok_mrt_sdma"),
         np.full(len(rows), np.nan), np.full(len(rows), np.nan), {}),
        ("mrt_noma", "NOMA MRT w0 (best of K users; same h/rho)",
         col("sum_c_mrt_noma_mbps"), bcol("feasible_mrt_noma"), bcol("c_min_ok_mrt_noma"),
         np.full(len(rows), np.nan), np.full(len(rows), np.nan), {}),
    ]
    if args.rerun_wopt:
        methods.insert(4, (
            "wopt_recorded_old", "W-opt archived 4x300 record (same h/rho; earlier torch)",
            col("sum_c_wopt_recorded_mbps"), bcol("feasible_wopt_recorded"),
            bcol("c_min_ok_wopt_recorded"), col("power_wopt_recorded_w"),
            col("time_wopt_recorded_s"), {}))
    summary = [_summary_row(n, lab, v, f, c, pw, tm, ex) for n, lab, v, f, c, pw, tm, ex in methods]
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)

    def paired(name, label, a, b):
        d = a - b
        g = (a / np.maximum(np.abs(b), 1e-12) - 1.0) * 100.0
        st, gst = _stats(d), _stats(g)
        return {
            "pair": name, "label": label, "n": int(len(d)),
            "diff_mean_mbps": st["mean"], "diff_std_mbps": st["std"],
            "diff_median_mbps": st["median"], "diff_min_mbps": st["min"],
            "diff_max_mbps": st["max"],
            "gain_mean_pct": gst["mean"], "gain_std_pct": gst["std"],
            "gain_median_pct": gst["median"], "gain_min_pct": gst["min"],
            "gain_max_pct": gst["max"],
            "n_improved": int(np.sum(d > 0)), "n_degraded": int(np.sum(d < 0)),
            "n_equal": int(np.sum(d == 0)),
            "ratio_of_means": float(np.mean(a) / np.mean(b)),
        }

    r_v = col("sum_c_rsma_sca_mbps"); w_v = col("sum_c_wopt_mbps")
    paired_rows = [
        paired("rsma_sca - wopt", "RSMA-SCA − W-opt(4x300 current env)", r_v, w_v),
        paired("rsma_sca - mrt_legacy", "RSMA-SCA − MRT-legacy", r_v, col("sum_c_mrt_legacy_mbps")),
        paired("rsma_sca - mrt_realized", "RSMA-SCA − MRT-realized", r_v, col("sum_c_mrt_realized_mbps")),
        paired("rsma_sca - sdma_sca", "RSMA-SCA − SDMA-SCA", r_v, col("sum_c_sdma_sca_mbps")),
        paired("rsma_sca - noma_sca", "RSMA-SCA − NOMA-SCA", r_v, col("sum_c_noma_sca_mbps")),
        paired("sdma_sca - mrt_sdma", "SDMA-SCA − SDMA-MRT", col("sum_c_sdma_sca_mbps"), col("sum_c_mrt_sdma_mbps")),
        paired("noma_sca - mrt_noma", "NOMA-SCA − NOMA-MRT", col("sum_c_noma_sca_mbps"), col("sum_c_mrt_noma_mbps")),
        paired("wopt - mrt_legacy", "W-opt − MRT-legacy", w_v, col("sum_c_mrt_legacy_mbps")),
        paired("wopt - wopt_recorded", "W-opt(current env) − W-opt(archived)", w_v, col("sum_c_wopt_recorded_mbps")),
    ]
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), paired_rows)

    # 按 seed
    by_seed = []
    for sd in seeds:
        idx = np.array([int(r["seed"]) == sd for r in rows])
        by_seed.append({
            "seed": int(sd), "n": int(idx.sum()),
            "mrt_legacy_mean_mbps": float(np.mean(col("sum_c_mrt_legacy_mbps")[idx])),
            "mrt_realized_mean_mbps": float(np.mean(col("sum_c_mrt_realized_mbps")[idx])),
            "wopt_mean_mbps": float(np.mean(w_v[idx])),
            "wopt_recorded_mean_mbps": float(np.mean(col("sum_c_wopt_recorded_mbps")[idx])),
            "rsma_sca_mean_mbps": float(np.mean(r_v[idx])),
            "sdma_sca_mean_mbps": float(np.mean(col("sum_c_sdma_sca_mbps")[idx])),
            "noma_sca_mean_mbps": float(np.mean(col("sum_c_noma_sca_mbps")[idx])),
            "rsma_sca_feasible_rate": float(np.mean(bcol("feasible_rsma_sca")[idx])),
            "rsma_sca_converged_rate": float(np.mean(bcol("converged_rsma_sca")[idx])),
            "rsma_sca_mean_n_iter": float(np.mean(col("n_iter_rsma_sca")[idx])),
            "rsma_sca_vs_wopt_gain_mean_pct": float(np.mean((r_v[idx] / w_v[idx] - 1.0) * 100.0)),
            "rsma_sca_vs_sdma_sca_gain_mean_pct": float(np.mean((r_v[idx] / col("sum_c_sdma_sca_mbps")[idx] - 1.0) * 100.0)),
        })
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # ---------------- 子集：W-opt 复核 + SCA 热启动（Q1） ----------------
    verify_rows = []
    nv = int(args.verify_wopt)
    if nv > 0:
        sel = sorted(set(int(round(x)) for x in np.linspace(0, N - 1, nv)))
        print(f"[verify] recomputing W-opt and SCA warm starts on {len(sel)} steps: {sel}", flush=True)
        for i in sel:
            hi = H[i].copy(); rhoi = RHO[i].copy(); g0i = G0[i].copy()
            seed = int(z["seed"][i]); ep = int(z["episode"][i]); t = int(z["t"][i])
            opt_seed = 1000 + seed * 100 + ep + 100000 * t
            t0 = time.time()
            w4 = zb.optimize(g0i, rhoi, rho_c=0.2, params=p, h=hi, seed=opt_seed,
                             n_restarts=4, n_iter=300)
            tw4 = time.time() - t0
            t0 = time.time()
            w8 = zb.optimize(g0i, rhoi, rho_c=0.2, params=p, h=hi, seed=opt_seed,
                             n_restarts=8, n_iter=600)
            tw8 = time.time() - t0
            t0 = time.time()
            warm = zs.sca_solve(hi, rhoi, params=p, W0=w8["W"], max_iter=args.max_iter,
                                tol=args.tol, patience=args.patience,
                                margin_bps=args.margin_bps, cmin_margin_bps=args.cmin_margin_bps,
                                solver_tol=args.solver_tol)
            twarm = time.time() - t0
            rrow = rows[i]
            verify_rows.append({
                "step": i, "seed": seed, "episode": ep, "t": t,
                "wopt_4x300_mbps": w4["sum_c_mbps"],
                "wopt_4x300_feasible": w4["feasible"],
                "main_table_wopt_mbps": rrow["sum_c_wopt_mbps"],
                "recorded_wopt_4x300_mbps": rrow["sum_c_wopt_recorded_mbps"],
                "diff_recomputed_vs_main_table_mbps": w4["sum_c_mbps"] - rrow["sum_c_wopt_mbps"],
                "diff_recomputed_vs_recorded_mbps": w4["sum_c_mbps"] - rrow["sum_c_wopt_recorded_mbps"],
                "wopt_8x600_mbps": w8["sum_c_mbps"],
                "rsma_sca_from_mrt_mbps": rrow["sum_c_rsma_sca_mbps"],
                "rsma_sca_warm_from_wopt8_mbps": warm["sum_c_mbps"],
                "rsma_sca_warm_feasible": warm["feasible"],
                "rsma_sca_warm_n_iter": warm["n_iter"],
                "rsma_sca_warm_converged": warm["converged"],
                "gain_wopt8_vs_wopt4_pct": (w8["sum_c_mbps"] / max(w4["sum_c_mbps"], 1e-12) - 1.0) * 100.0,
                "gain_sca_warm_vs_mrt_pct": (warm["sum_c_mbps"] / max(rrow["sum_c_rsma_sca_mbps"], 1e-12) - 1.0) * 100.0,
                "time_wopt4_s": tw4, "time_wopt8_s": tw8, "time_sca_warm_s": twarm,
            })
            print(f"[verify] step={i:3d} rec={rrow['sum_c_wopt_recorded_mbps']:.2f} w4={w4['sum_c_mbps']:.2f} "
                  f"w8={w8['sum_c_mbps']:.2f} sca_mrt={rrow['sum_c_rsma_sca_mbps']:.2f} "
                  f"sca_warm={warm['sum_c_mbps']:.2f} ({twarm:.2f}s)", flush=True)
        _write_csv(os.path.join(out_dir, "wopt_verify.csv"), verify_rows)
        ver = {
            "n": len(verify_rows),
            "steps": [int(r["step"]) for r in verify_rows],
            "max_abs_diff_wopt4_vs_main_table_mbps": float(max(abs(r["diff_recomputed_vs_main_table_mbps"]) for r in verify_rows)),
            "max_abs_diff_wopt4_vs_recorded_mbps": float(max(abs(r["diff_recomputed_vs_recorded_mbps"]) for r in verify_rows)),
            "mean_wopt4_mbps": float(np.mean([r["wopt_4x300_mbps"] for r in verify_rows])),
            "mean_recorded_wopt4_mbps": float(np.mean([r["recorded_wopt_4x300_mbps"] for r in verify_rows])),
            "mean_wopt8_mbps": float(np.mean([r["wopt_8x600_mbps"] for r in verify_rows])),
            "mean_sca_from_mrt_mbps": float(np.mean([r["rsma_sca_from_mrt_mbps"] for r in verify_rows])),
            "mean_sca_warm_from_wopt8_mbps": float(np.mean([r["rsma_sca_warm_from_wopt8_mbps"] for r in verify_rows])),
            "mean_gain_wopt8_vs_wopt4_pct": float(np.mean([r["gain_wopt8_vs_wopt4_pct"] for r in verify_rows])),
            "mean_gain_sca_warm_vs_mrt_pct": float(np.mean([r["gain_sca_warm_vs_mrt_pct"] for r in verify_rows])),
            "mean_gain_sca_mrt_vs_wopt8_pct": float(np.mean([(r["rsma_sca_from_mrt_mbps"] / max(r["wopt_8x600_mbps"], 1e-12) - 1.0) * 100.0 for r in verify_rows])),
            "mean_gain_sca_warm_vs_wopt8_pct": float(np.mean([(r["rsma_sca_warm_from_wopt8_mbps"] / max(r["wopt_8x600_mbps"], 1e-12) - 1.0) * 100.0 for r in verify_rows])),
            "n_sca_warm_better_than_mrt": int(np.sum([r["gain_sca_warm_vs_mrt_pct"] > 0 for r in verify_rows])),
            "mean_time_wopt4_s": float(np.mean([r["time_wopt4_s"] for r in verify_rows])),
            "mean_time_wopt8_s": float(np.mean([r["time_wopt8_s"] for r in verify_rows])),
            "mean_time_sca_warm_s": float(np.mean([r["time_sca_warm_s"] for r in verify_rows])),
        }
    else:
        ver = None

    # ---------------- run_info ----------------
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "bench", "tag": args.tag or "zhao_sca_K8",
        "python": sys.version.split()[0], "platform": platform.platform(),
        "elapsed_s": float(time.time() - t_start),
        "args": vars(args),
        "n_steps": int(N), "seeds": seeds,
        "steps_per_seed": int(N // max(1, len(seeds))),
        "source": {"channels": os.path.join(REF_DIR, "channels.npz"),
                   "wopt_mrt_records": os.path.join(REF_DIR, "bench.csv")},
        "params": {"K": int(H.shape[1]), "M": int(H.shape[2]), "B_hz": p.B_hz,
                   "P_max": p.P_max, "p0": p.p0, "c_min": p.c_min, "rho_min": p.rho_min,
                   "M_dbg": p.M},
        "rho_source": "ZhaoParams.solve_coord(gamma0, rho_c=0.2)['rho'] from channels.npz (same as zhao_beam_K8_full)",
        "sca_settings": {"max_iter": args.max_iter, "tol": args.tol, "patience": args.patience,
                         "margin_bps": args.margin_bps, "cmin_margin_bps": args.cmin_margin_bps,
                         "solver": "CLARABEL", "solver_tol": args.solver_tol,
                         "is_dcp": {"rsma": prob_r.is_dcp, "sdma": prob_s.is_dcp, "noma": prob_n.is_dcp},
                         "is_dpp": {"rsma": prob_r.is_dpp, "sdma": prob_s.is_dpp, "noma": prob_n.is_dpp},
                         "W0": "RSMA/SDMA: MRT equal power (zhao_beam.mrt_realized for RSMA, equal private MRT for SDMA); NOMA: 3 deterministic starts (weakest MRT, sum_unit, sum_invsqrt), best feasible"},
        "verification": {"max_rel_diff_mrt_legacy_vs_recorded": float(max_mrt_legacy_rel),
                         "wopt_verify": ver},
        "summary": summary, "paired_diff": paired_rows, "summary_by_seed": by_seed,
        "notes": [
            "RSMA-SCA implements eq.(43) of Zhao 2025 with the coefficient-2 first-order Taylor for (42); is_dcp() asserted in module.",
            "SCA objective is in Mbps; exact sum_c recomputed from W via (4)(5) and reported in Mbps.",
            "W-opt numbers in main table are the existing 4x300 records from zhao_beam_K8_full (same channels.npz); verify subset recomputes W-opt 4x300/8x600.",
            "NOMA-SCA uses the same rho as RSMA-SCA (from solve_coord); for NOMA the cmin constraint is tight, so 3 initial beams are tried and the best feasible result is reported.",
            "SDMA-SCA/NOMA-SCA use the same rho and Pcomp as RSMA-SCA; rho is not separately optimized for SDMA/NOMA.",
            "No Algorithm 3 outer rho alternation is included in this benchmark; rho is fixed as in zhao_beam_K8_full.",
        ],
        "paths": {k: os.path.join(out_dir, v) for k, v in {
            "bench": "bench.csv", "summary": "summary.csv", "paired_diff": "paired_diff.csv",
            "summary_by_seed": "summary_by_seed.csv", "wopt_verify": "wopt_verify.csv",
            "W_sca": "W_sca.npz", "channels_ref": "channels_ref.npz"}.items()},
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 116)
    print(f"[bench] 汇总（N={N} 步，sum_c 单位 Mbps）")
    print("=" * 116)
    print(f"{'method':<28s} {'mean':>9s} {'std':>8s} {'median':>9s} {'min':>9s} {'max':>9s} {'feas':>6s} {'cmin':>6s} {'time_s':>8s}")
    for s in summary:
        print(f"{s['method']:<28s} {s['sum_c_mean_mbps']:9.2f} {s['sum_c_std_mbps']:8.2f} "
              f"{s['sum_c_median_mbps']:9.2f} {s['sum_c_min_mbps']:9.2f} {s['sum_c_max_mbps']:9.2f} "
              f"{s['feasible_rate']:6.3f} {s['c_min_ok_rate']:6.3f} {s['mean_time_s']:8.4f}")
    print("-" * 116)
    for r in paired_rows:
        print(f"{r['pair']:<28s} mean diff={r['diff_mean_mbps']:+8.2f} Mbps (median {r['diff_median_mbps']:+8.2f}), "
              f"gain mean={r['gain_mean_pct']:+7.2f}% (median {r['gain_median_pct']:+7.2f}%), "
              f"improved={r['n_improved']}/{r['n']}, ratio_means={r['ratio_of_means']:.4f}")
    print(f"[bench] elapsed {time.time()-t_start:.1f}s; output → {out_dir}")
    return 0


def run_v2x(args):
    """V2X-LOS（`results/zhao_beam_fair/cache.npz`）480 步：RSMA+/SDMA/NOMA 各用自己 rho 的 SCA，
    与 `zhao_beam_fair` 的 W-opt / MRT-realized / scalar 同 h 对照。"""
    fair_dir = os.path.join(CODE_DIR, "results", "zhao_beam_fair")
    out_dir = os.path.join(CODE_DIR, "results", args.tag or "zhao_sca_K8_v2x")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    p = ZhaoParams()
    z = np.load(os.path.join(fair_dir, "cache.npz"))
    with open(os.path.join(fair_dir, "bench.csv"), "r", encoding="utf-8-sig", newline="") as f:
        frows = list(csv.DictReader(f))
    fmap = {}
    for r in frows:
        fmap[(r["method"], int(r["step"]))] = r
    H = z["h"]; N = int(args.limit) if args.limit else H.shape[0]
    print(f"[v2x] N={N} K={H.shape[1]} M={H.shape[2]}; gamma0 mean dB={float(np.mean(10*np.log10(z['gamma0'][:N]))):.2f}; "
          f"RSMA rho unique={np.unique(z['rho_rsmaplus'][:N])} SDMA rho unique={np.unique(z['rho_sdma'][:N])} "
          f"NOMA rho unique={np.unique(z['rho_noma'][:N])}", flush=True)
    print(f"[v2x] RSMA initial MRT p_c_frac={args.pc_frac_init}; SCA max_iter={args.max_iter} tol={args.tol}", flush=True)
    prob_r = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_s = zs.SDMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    prob_n = zs.NOMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    rows = []
    Wr_list, Ws_list, Wn_list = [], [], []
    for i in range(N):
        hi = H[i].copy(); g0i = z["gamma0"][i].copy()
        rho_r = z["rho_rsmaplus"][i].copy()
        rho_s = z["rho_sdma"][i].copy()
        rho_n = z["rho_noma"][i].copy()
        seed = int(z["seed"][i]); ep = int(z["episode"][i]); t = int(z["t"][i])
        # RSMA-SCA（V2X 高 SNR 用 p_c_frac=0.5 的 MRT 初值，避免 p_c=0.2 初值进入不可行/坏点）
        t0 = time.time()
        mr_r = zb.mrt_realized(g0i, hi, rho_r, rho_c=float(args.pc_frac_init), params=p)
        rs = zs.sca_solve(hi, rho_r, params=p, problem=prob_r, W0=mr_r["W"],
                          max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                          margin_bps=args.margin_bps, cmin_margin_bps=args.cmin_margin_bps,
                          solver_tol=args.solver_tol)
        tr = time.time() - t0
        # SDMA-SCA
        t0 = time.time()
        ss = zs.sdma_sca_solve(hi, rho_s, params=p, problem=prob_s,
                               max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                               margin_bps=0.0, cmin_margin_bps=args.cmin_margin_bps,
                               solver_tol=args.solver_tol)
        ts = time.time() - t0
        # NOMA-SCA：best MRT + 3 个确定性初值，取可行且 sum_c 最大；高 SNR 下多会首解失败，退化为最优 MRT
        t0 = time.time()
        Ptx_n = p.P_max - p.p0 * float(np.sum(p.load(rho_n)))
        w0_best, _ = zs._mrt_noma_init(hi, rho_n, p, Ptx_n, 1.0)
        cands = [("best_mrt", w0_best)] + _noma_candidates(hi, rho_n, p, Ptx_n)
        nres = []
        for nm, w0 in cands:
            o = zs.noma_sca_solve(hi, rho_n, params=p, problem=prob_n, W0=w0,
                                  max_iter=args.max_iter, tol=args.tol, patience=args.patience,
                                  margin_bps=0.0, cmin_margin_bps=0.0,
                                  solver_tol=args.solver_tol)
            o["start_name"] = nm
            nres.append(o)
        nf = [o for o in nres if o["feasible"]]
        ns = max(nf, key=lambda o: o["sum_c_mbps"]) if nf else max(nres, key=lambda o: o["sum_c_mbps"])
        tn = time.time() - t0
        Wr_list.append(rs["W"]); Ws_list.append(ss["W"]); Wn_list.append(ns["W"])
        fr = fmap[("rsma_wopt_plus", i)]; fs = fmap[("sdma_wopt", i)]; fn = fmap[("noma_wopt", i)]
        row = {
            "step": i, "seed": seed, "episode": ep, "t": t,
            "rsma_sca_mbps": rs["sum_c_mbps"], "rsma_sca_feasible": rs["feasible"],
            "rsma_sca_cmin_ok": rs["c_min_ok"], "rsma_sca_power_w": rs["power_used"],
            "rsma_sca_pcf": rs["p_c"] / max(rs["tx_power"], 1e-30),
            "rsma_sca_n_iter": rs["n_iter"], "rsma_sca_converged": rs["converged"],
            "rsma_sca_time_s": tr, "rsma_sca_init_mbps": rs["history"][0]["sum_c_mbps"],
            "rsma_wopt_mbps": float(fr["wopt_sum_c_bps"]) / 1e6,
            "rsma_wopt_feasible": fr["wopt_feasible"],
            "rsma_mrt_realized_mbps": float(fr["mrt_realized_sum_c_bps"]) / 1e6,
            "rsma_scalar_mbps": float(fr["scalar_sum_c_bps"]) / 1e6,
            "rsma_wopt_time_s": float(fr["wopt_time_s"]),
            "rsma_sca_minus_wopt_mbps": rs["sum_c_mbps"] - float(fr["wopt_sum_c_bps"]) / 1e6,
            "rsma_sca_gain_vs_wopt_pct": (rs["sum_c_mbps"] / (float(fr["wopt_sum_c_bps"]) / 1e6) - 1.0) * 100.0,
            "rsma_sca_minus_mrt_mbps": rs["sum_c_mbps"] - float(fr["mrt_realized_sum_c_bps"]) / 1e6,
            "sdma_sca_mbps": ss["sum_c_mbps"], "sdma_sca_feasible": ss["feasible"],
            "sdma_sca_cmin_ok": ss["c_min_ok"], "sdma_sca_power_w": ss["power_used"],
            "sdma_sca_n_iter": ss["n_iter"], "sdma_sca_converged": ss["converged"],
            "sdma_sca_time_s": ts, "sdma_sca_init_mbps": ss["history"][0]["sum_c_mbps"],
            "sdma_wopt_mbps": float(fs["wopt_sum_c_bps"]) / 1e6,
            "sdma_wopt_feasible": fs["wopt_feasible"],
            "sdma_mrt_realized_mbps": float(fs["mrt_realized_sum_c_bps"]) / 1e6,
            "sdma_scalar_mbps": float(fs["scalar_sum_c_bps"]) / 1e6,
            "sdma_wopt_time_s": float(fs["wopt_time_s"]),
            "sdma_sca_minus_wopt_mbps": ss["sum_c_mbps"] - float(fs["wopt_sum_c_bps"]) / 1e6,
            "sdma_sca_gain_vs_wopt_pct": (ss["sum_c_mbps"] / (float(fs["wopt_sum_c_bps"]) / 1e6) - 1.0) * 100.0,
            "sdma_sca_minus_mrt_mbps": ss["sum_c_mbps"] - float(fs["mrt_realized_sum_c_bps"]) / 1e6,
            "noma_sca_mbps": ns["sum_c_mbps"], "noma_sca_feasible": ns["feasible"],
            "noma_sca_cmin_ok": ns["c_min_ok"], "noma_sca_power_w": ns["power_used"],
            "noma_sca_n_iter": ns["n_iter"], "noma_sca_converged": ns["converged"],
            "noma_sca_time_s": tn, "noma_sca_init_mbps": ns["history"][0]["sum_c_mbps"],
            "noma_sca_best_start": ns.get("start_name", ""),
            "noma_sca_n_feasible_starts": int(sum(1 for o in nres if o["feasible"])),
            "noma_sca_r0c_mbps": ns["r_0c"] / 1e6,
            "noma_wopt_mbps": float(fn["wopt_sum_c_bps"]) / 1e6,
            "noma_wopt_feasible": fn["wopt_feasible"],
            "noma_mrt_realized_mbps": float(fn["mrt_realized_sum_c_bps"]) / 1e6,
            "noma_scalar_mbps": float(fn["scalar_sum_c_bps"]) / 1e6,
            "noma_wopt_time_s": float(fn["wopt_time_s"]),
            "noma_sca_minus_wopt_mbps": ns["sum_c_mbps"] - float(fn["wopt_sum_c_bps"]) / 1e6,
            "noma_sca_gain_vs_wopt_pct": (ns["sum_c_mbps"] / (float(fn["wopt_sum_c_bps"]) / 1e6) - 1.0) * 100.0,
            "noma_sca_minus_mrt_mbps": ns["sum_c_mbps"] - float(fn["mrt_realized_sum_c_bps"]) / 1e6,
        }
        rows.append(row)
        if (i + 1) % 30 == 0 or i == 0 or i == N - 1:
            print(f"[v2x {i+1:3d}/{N}] RSMA sca={rs['sum_c_mbps']:7.1f}(n={rs['n_iter']},f={rs['feasible']}) "
                  f"wopt={float(fr['wopt_sum_c_bps'])/1e6:7.1f} | SDMA sca={ss['sum_c_mbps']:7.1f} "
                  f"wopt={float(fs['wopt_sum_c_bps'])/1e6:7.1f} | NOMA sca={ns['sum_c_mbps']:6.1f} "
                  f"wopt={float(fn['wopt_sum_c_bps'])/1e6:6.1f} | {time.time()-t_start:.0f}s", flush=True)
    _write_csv(os.path.join(out_dir, "bench_v2x.csv"), rows)
    np.savez_compressed(os.path.join(out_dir, "W_sca_v2x.npz"),
                        W_rsma=np.stack(Wr_list), W_sdma=np.stack(Ws_list), w0_noma=np.stack(Wn_list))
    # 汇总
    def col(k): return np.array([float(r[k]) for r in rows], dtype=float)
    def bcol(k): return np.array([r[k] is True or str(r[k]).lower() == "true" for r in rows], dtype=bool)
    summary, paired = [], []
    for scheme, pref, wpref in [("rsma", "rsma_sca", "rsma_wopt"),
                                ("sdma", "sdma_sca", "sdma_wopt"),
                                ("noma", "noma_sca", "noma_wopt")]:
        v = col(f"{pref}_mbps"); w = col(f"{wpref}_mbps"); m = col(f"{scheme}_mrt_realized_mbps")
        st = _stats(v)
        summary.append({
            "scheme": scheme, "n": N,
            "sca_mean_mbps": st["mean"], "sca_std_mbps": st["std"],
            "sca_median_mbps": st["median"], "sca_min_mbps": st["min"], "sca_max_mbps": st["max"],
            "sca_feasible_rate": float(np.mean(bcol(f"{pref}_feasible"))),
            "sca_cmin_ok_rate": float(np.mean(bcol(f"{pref}_cmin_ok"))),
            "sca_mean_n_iter": float(np.mean(col(f"{pref}_n_iter"))),
            "sca_converged_rate": float(np.mean(bcol(f"{pref}_converged"))),
            "sca_mean_time_s": float(np.mean(col(f"{pref}_time_s"))),
            "wopt_mean_mbps": float(np.mean(w)), "wopt_std_mbps": float(np.std(w, ddof=1)),
            "wopt_median_mbps": float(np.median(w)),
            "mrt_realized_mean_mbps": float(np.mean(m)),
            "scalar_mean_mbps": float(np.mean(col(f"{scheme}_scalar_mbps"))),
            "ratio_sca_over_wopt_means": float(np.mean(v) / np.mean(w)),
        })
        d = v - w; g = (v / w - 1.0) * 100.0
        dst = _stats(d); gst = _stats(g)
        paired.append({
            "scheme": scheme, "pair": f"{scheme}_sca - {scheme}_wopt", "n": N,
            "diff_mean_mbps": dst["mean"], "diff_std_mbps": dst["std"],
            "diff_median_mbps": dst["median"], "diff_min_mbps": dst["min"], "diff_max_mbps": dst["max"],
            "gain_mean_pct": gst["mean"], "gain_median_pct": gst["median"],
            "gain_min_pct": gst["min"], "gain_max_pct": gst["max"],
            "n_sca_better": int(np.sum(d > 0)), "n_sca_worse": int(np.sum(d < 0)),
            "ratio_of_means": float(np.mean(v) / np.mean(w)),
        })
        d2 = v - m
        paired.append({
            "scheme": scheme, "pair": f"{scheme}_sca - {scheme}_mrt_realized", "n": N,
            "diff_mean_mbps": float(np.mean(d2)), "diff_std_mbps": float(np.std(d2, ddof=1)),
            "diff_median_mbps": float(np.median(d2)), "diff_min_mbps": float(np.min(d2)),
            "diff_max_mbps": float(np.max(d2)),
            "gain_mean_pct": float(np.mean((v / m - 1.0) * 100.0)),
            "gain_median_pct": float(np.median((v / m - 1.0) * 100.0)),
            "gain_min_pct": float(np.min((v / m - 1.0) * 100.0)),
            "gain_max_pct": float(np.max((v / m - 1.0) * 100.0)),
            "n_sca_better": int(np.sum(d2 > 0)), "n_sca_worse": int(np.sum(d2 < 0)),
            "ratio_of_means": float(np.mean(v) / np.mean(m)),
        })
    _write_csv(os.path.join(out_dir, "summary_v2x.csv"), summary)
    _write_csv(os.path.join(out_dir, "paired_diff_v2x.csv"), paired)
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "v2x", "dataset": os.path.join(fair_dir, "cache.npz"),
        "reference": os.path.join(fair_dir, "bench.csv"),
        "n_steps": N, "elapsed_s": float(time.time() - t_start), "args": vars(args),
        "gamma0_mean_db": float(np.mean(10 * np.log10(z["gamma0"][:N]))),
        "rho": {"rsma": np.unique(z["rho_rsmaplus"][:N]).tolist(),
                "sdma": np.unique(z["rho_sdma"][:N]).tolist(),
                "noma": np.unique(z["rho_noma"][:N]).tolist()},
        "sca_init": {"rsma": f"MRT-realized with rho_c={args.pc_frac_init}",
                     "sdma": "MRT equal private power", "noma": "best MRT + 3 deterministic starts, take best feasible"},
        "summary": summary, "paired_diff": paired,
        "note": "V2X-LOS high-SNR: RSMA-SCA uses p_c_frac=0.5 MRT init (p_c=0.2 init falls into numerically infeasible basin after iter 5-6); SDMA-SCA original init; NOMA-SCA mostly first-solve failure, falls back to best feasible MRT. W-opt/MRT-realized/scalar values are from zhao_beam_fair (same h/rho).",
    }
    with open(os.path.join(out_dir, "run_info_v2x.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    print("\n" + "=" * 100)
    print("[v2x] 汇总（Mbps）")
    print("=" * 100)
    for s in summary:
        print(f"{s['scheme']:<5s} SCA mean={s['sca_mean_mbps']:8.2f} (std {s['sca_std_mbps']:7.2f}, med {s['sca_median_mbps']:7.2f}) "
              f"feas={s['sca_feasible_rate']:.3f} conv={s['sca_converged_rate']:.3f} time={s['sca_mean_time_s']:.2f}s | "
              f"W-opt mean={s['wopt_mean_mbps']:8.2f} | MRT mean={s['mrt_realized_mean_mbps']:7.2f} | ratio={s['ratio_sca_over_wopt_means']:.4f}")
    for r in paired:
        print(f"{r['pair']:<38s} mean diff={r['diff_mean_mbps']:+8.2f} median={r['diff_median_mbps']:+7.2f} "
              f"gain mean={r['gain_mean_pct']:+6.2f}% median={r['gain_median_pct']:+6.2f}% better={r['n_sca_better']}/{r['n']}")
    print(f"[v2x] elapsed {time.time()-t_start:.1f}s → {out_dir}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Zhao SCA smoke / 480-step benchmark")
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("smoke", "bench", "v2x"):
        sp = sub.add_parser(name)
        sp.add_argument("--tag", default=None)
        sp.add_argument("--max-iter", type=int, default=30)
        sp.add_argument("--tol", type=float, default=1e-4)
        sp.add_argument("--patience", type=int, default=2)
        sp.add_argument("--margin-bps", type=float, default=1000.0)
        sp.add_argument("--cmin-margin-bps", type=float, default=200.0)
        sp.add_argument("--solver-tol", type=float, default=1e-6)
        if name == "smoke":
            sp.add_argument("--step", type=int, default=0)
        elif name == "bench":
            sp.add_argument("--limit", type=int, default=0)
            sp.add_argument("--verify-wopt", type=int, default=12)
            sp.add_argument("--rerun-wopt", action="store_true",
                            help="在当前 torch 环境重算 480 步 W-opt(4x300)，主表用它；否则用 zhao_beam_K8_full 旧记录")
            sp.add_argument("--wopt-restarts", type=int, default=4)
            sp.add_argument("--wopt-iters", type=int, default=300)
        else:
            sp.add_argument("--limit", type=int, default=0)
            sp.add_argument("--pc-frac-init", type=float, default=0.5,
                            help="V2X-LOS 高 SNR：RSMA-SCA 的 MRT 初始公共功率占比 (默认 0.5)")
    args = ap.parse_args()
    if args.mode == "smoke":
        return run_smoke(args)
    if args.mode == "bench":
        return run_bench(args)
    return run_v2x(args)


if __name__ == "__main__":
    raise SystemExit(main())
