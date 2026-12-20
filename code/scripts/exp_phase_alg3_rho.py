# -*- coding: utf-8 -*-
"""exp_phase_alg3_rho.py — Gemini 交接第 3 步：f_PG + 无量纲 η_max 的 4 档相图。

前置（已完成并提交）：
  - recheck_2x2_multistart_v2 / light_v2：对称 6 起点、warm-start 修复、NonSem 结构起点；
  - exp_2x2_alg3_rho：ρ 作为优化变量的 Alg1↔SCA 验证（自下/自上多起点）。

本脚本把同一协议扩到 η ∈ {0.20, 0.40, 0.60, 0.80} × 两臂 (4,8)/(8,4) × 24 seeds：
  - RSMA：6 个 W 起点（MRT×3 ρc + RZF-mixed×3 ρc）× ρ0 ∈ {0.25, 0.55, 1.0}，
    每条轨迹 Alg1↔SCA 交替（E=4，ρ 不变即停，每次 SCA 新建 Problem，轮间 W 热启动）；
  - SDMA：6 个 W 起点（MRT + RZF + rand×4）× 同三档 ρ0，同样交替（Alg1 用 a=0）；
  - NonSem：按定义 ρ≡1，不交替；7 个起点（MRT×3 + RZF-mixed×3 + 同 ρ=1 的
    SDMA 解公共流置零），与 v2 协议一致，但因 η 变化需逐格重算；
  - 每格记录 ρ 形态（是否全员 ρ_min、混合 ρ 的 seed 数）、可行/收敛率、p_c、
    R/S 的 seed bootstrap CI、配对差。

结论规则：只描述数据（相边界、单调性、ρ 形态），不写"证明/坐实"。
"""
from __future__ import annotations

import argparse
import copy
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
from scripts.recheck_2x2_multistart_v2 import (  # noqa: E402
    PG_C, PG_A, PC_INITS, _rzf_priv, _random_W, _boot_ci,
)
from scripts.exp_2x2_alg3_rho import _run_lineage, _best_of, _stats, _rzf_rsma_W0_k  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
ARMS = ((4, 8), (8, 4), (4, 4), (8, 8))
NS = 24
SEED_BASE = 3000


def _run_seed(task):
    K, M, eta, seed, rho0_list = task
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    tmp = ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    f_min = float(tmp.load(np.array([0.25]))[0])
    p0 = float(eta * tmp.P_max / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    noma = float(zbl.solve_noma(p, g0)["sum_c"]) / 1e6

    # ---------------- SDMA：rho0 × 6 W 起点，Alg1(a=0)<->SCA（先跑，供 RSMA 结构起点） ----------------
    s_cands, s_meta = [], []
    for r0 in rho0_list:
        rho0 = np.full(K, float(r0))
        Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
        for j in range(6):
            if j == 0:
                kind, W0 = "mrt", None
            elif j == 1:
                kind, W0 = "rzf", _rzf_priv(h, Ptx0)
            else:
                kind, W0 = f"rand{j}", _random_W(h, Ptx0, RAND_BASE + seed * 1000 + j)
            b, stop, n = _run_lineage(h, rho0, W0, "sdma", p, K, M)
            s_cands.append(b); s_meta.append((kind, 0.0, stop, n, float(r0)))
    sb = _best_of(s_cands)
    si = s_cands.index(sb) if sb is not None else -1

    # ---------------- RSMA：rho0 × 6 W 起点 + SDMA 解结构起点（保证逐 seed R>=S） ----------------
    r_cands, r_meta = [], []
    for r0 in rho0_list:
        rho0 = np.full(K, float(r0))
        for rc in PC_INITS:
            W0 = zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"]
            b, stop, n = _run_lineage(h, rho0, W0, "rsma", p, K, M)
            r_cands.append(b); r_meta.append(("mrt", float(rc), stop, n, float(r0)))
        for rc in PC_INITS:
            W0 = _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"]
            b, stop, n = _run_lineage(h, rho0, W0, "rsma", p, K, M)
            r_cands.append(b); r_meta.append(("rzf", float(rc), stop, n, float(r0)))
    # B2 修复：1-layer RSMA 的可行集包含 SDMA（w_0=0）。把 SDMA 最优解本身计入 RSMA
    # 候选（同一 W、同一 rho、a=0 ⇒ 值逐位相等），保证逐 seed R >= S 严格成立。
    if sb is not None:
        r_cands.append({"value": sb["value"], "rho": np.asarray(sb["rho"]).copy(),
                        "conv": bool(sb["conv"]), "n_iter": int(sb["n_iter"]),
                        "round": 0, "pcf": 0.0})
        r_meta.append(("sdma", 0.0, s_meta[si][2] if si >= 0 else "",
                       s_meta[si][3] if si >= 0 else 0, float(s_meta[si][4]) if si >= 0 else float("nan")))
    rb = _best_of(r_cands)
    ri = r_cands.index(rb) if rb is not None else -1

    # ---------------- NonSem：rho≡1、p_comp=0（B1 修复：论文定义"全部功率给传输"，
    # Fig.6 判据"NonSem 不随 p0 变"；旧实现 zhao_baselines.py 同口径），7 起点，不交替 ----------------
    rho_ns = np.ones(K)
    p_ns = ZhaoParams(p0=0.0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    ns_cands, ns_meta = [], []
    for rc in PC_INITS:
        # B1b：NonSem 的起点也用 p_ns（否则起点幅度随 η 变，NS 会通过局部最优泄漏 η 依赖）
        W0 = zb.mrt_realized(g0, h, rho_ns, rho_c=float(rc), params=p_ns)["W"]
        prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
        o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0,
                         max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                         cmin_margin_bps=200.0, solver_tol=1e-6)
        ns_cands.append(o); ns_meta.append(("mrt", float(rc)))
    for rc in PC_INITS:
        W0 = _rzf_rsma_W0_k(g0, h, rho_ns, float(rc), p_ns)["W"]
        prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
        o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0,
                         max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                         cmin_margin_bps=200.0, solver_tol=1e-6)
        ns_cands.append(o); ns_meta.append(("rzf", float(rc)))
    o_sd = zs.sdma_sca_solve(h, rho_ns, params=p_ns,
                              problem=zs.SDMASCAProblem(K, M, p.B_hz, 1.0),
                              max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                              cmin_margin_bps=200.0, solver_tol=1e-6)
    W0_ns = np.vstack([np.zeros((1, M), dtype=complex), np.asarray(o_sd["W"]).copy()])
    prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
    o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0_ns,
                     max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                     cmin_margin_bps=200.0, solver_tol=1e-6)
    ns_cands.append(o); ns_meta.append(("sdma", 0.0))
    nsb = None
    for x in ns_cands:
        if not x["feasible"]:
            continue
        if nsb is None or float(x["sum_c_mbps"]) > float(nsb["sum_c_mbps"]):
            nsb = x
    nsi = ns_cands.index(nsb) if nsb is not None else -1

    r = rb["value"] if rb else float("nan")
    s = sb["value"] if sb else float("nan")
    ns = float(nsb["sum_c_mbps"]) if nsb else float("nan")
    rr = rb["rho"] if rb else np.full(K, 0.25)
    sr = sb["rho"] if sb else np.full(K, 0.25)
    return {
        "K": K, "M": M, "eta_max": eta, "p0": p0, "seed": seed, "mean_g0": float(np.mean(g0)),
        "rsma_mbps": r, "rsma_feas": bool(rb is not None), "rsma_conv": bool(rb and rb["conv"]),
        "rsma_best_kind": r_meta[ri][0] if ri >= 0 else "", "rsma_best_rc": r_meta[ri][1] if ri >= 0 else float("nan"),
        "rsma_best_rho0": r_meta[ri][4] if ri >= 0 else float("nan"),
        "rsma_stop": r_meta[ri][2] if ri >= 0 else "", "rsma_n_sca": r_meta[ri][3] if ri >= 0 else 0,
        "rsma_pcf": rb["pcf"] if rb else float("nan"),
        "rsma_rho_mean": float(np.mean(rr)), "rsma_rho_min": float(np.min(rr)), "rsma_rho_max": float(np.max(rr)),
        "rsma_rho_unique": int(len(np.unique(np.round(rr, 3)))),
        "rsma_rho_all_min": bool(np.all(rr <= 0.25 + 1e-9)),
        "sdma_mbps": s, "sdma_feas": bool(sb is not None), "sdma_conv": bool(sb and sb["conv"]),
        "sdma_best_kind": s_meta[si][0] if si >= 0 else "", "sdma_best_rho0": s_meta[si][4] if si >= 0 else float("nan"),
        "sdma_stop": s_meta[si][2] if si >= 0 else "", "sdma_n_sca": s_meta[si][3] if si >= 0 else 0,
        "sdma_rho_mean": float(np.mean(sr)), "sdma_rho_min": float(np.min(sr)), "sdma_rho_max": float(np.max(sr)),
        "sdma_rho_unique": int(len(np.unique(np.round(sr, 3)))),
        "sdma_rho_all_min": bool(np.all(sr <= 0.25 + 1e-9)),
        "nonsem_mbps": ns, "nonsem_feas": bool(nsb is not None),
        "nonsem_conv": bool(nsb and nsb.get("converged")), "nonsem_best_kind": ns_meta[nsi][0] if nsi >= 0 else "",
        "noma_mrt_mbps": noma,
        "ratio_rsma_sdma": r / max(s, 1e-12), "diff_rsma_sdma": r - s,
        "ratio_rsma_nonsem": r / max(ns, 1e-12),
    }


def _summarize(g):
    def a(name):
        return np.asarray([float(x[name]) for x in g], dtype=float)

    def b(name):
        return np.asarray([bool(x[name]) for x in g])
    ratios = a("ratio_rsma_sdma")
    return {
        "n": len(g),
        "rsma_mbps": _stats(a("rsma_mbps")), "sdma_mbps": _stats(a("sdma_mbps")),
        "nonsem_mbps": _stats(a("nonsem_mbps")), "noma_mrt_mbps": _stats(a("noma_mrt_mbps")),
        "ratio_rsma_sdma": _stats(ratios), "ratio_ci95": _boot_ci(ratios),
        "diff_rsma_sdma": _stats(a("diff_rsma_sdma")), "diff_ci95": _boot_ci(a("diff_rsma_sdma")),
        "ratio_rsma_nonsem": _stats(a("ratio_rsma_nonsem")),
        "ratio_rsma_nonsem_ratio_of_means": float(np.mean(a("rsma_mbps")) / np.mean(a("nonsem_mbps"))),
        "rsma_gt_sdma_count": int(np.sum(a("rsma_mbps") > a("sdma_mbps"))),
        "rsma_feas_rate": float(np.mean(b("rsma_feas"))), "sdma_feas_rate": float(np.mean(b("sdma_feas"))),
        "nonsem_feas_rate": float(np.mean(b("nonsem_feas"))),
        "rsma_conv_rate": float(np.mean(b("rsma_conv"))), "sdma_conv_rate": float(np.mean(b("sdma_conv"))),
        "nonsem_conv_rate": float(np.mean(b("nonsem_conv"))),
        "rsma_pcf_mean": float(np.mean(a("rsma_pcf"))), "rsma_pcf_median": float(np.median(a("rsma_pcf"))),
        "rsma_rho_all_min_count": int(np.sum(b("rsma_rho_all_min"))),
        "sdma_rho_all_min_count": int(np.sum(b("sdma_rho_all_min"))),
        "rsma_rho_mean": float(np.mean(a("rsma_rho_mean"))), "sdma_rho_mean": float(np.mean(a("sdma_rho_mean"))),
        "rsma_best_rho0_counts": {str(r): int(sum(1 for x in g if float(x["rsma_best_rho0"]) == float(r)))
                                    for r in sorted(set(float(x["rsma_best_rho0"]) for x in g))},
        "rsma_best_kind_counts": {k: int(sum(1 for x in g if x["rsma_best_kind"] == k)) for k in ("mrt", "rzf", "sdma")},
        "sdma_best_kind_counts": {k: int(sum(1 for x in g if x["sdma_best_kind"] == k)) for k in ("mrt", "rzf", "rand2", "rand3", "rand4", "rand5")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta-list", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--rho0-list", default="0.25,0.55,1.0")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=os.path.join(CODE, "results", "exp_phase_alg3_rho"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    eta_list = [float(x) for x in args.eta_list.split(",")]
    rho0_list = [float(x) for x in args.rho0_list.split(",")]
    tasks = [(K, M, eta, args.seed_base + s, rho0_list)
             for K, M in ARMS for eta in eta_list for s in range(NS)]
    t0 = time.time()
    print(f"[phase-alg3] start {len(tasks)} tasks, workers={args.workers}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_seed, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 24 == 0 or i == len(tasks):
                print(f"[phase-alg3] {i}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    rows.sort(key=lambda x: (x["K"], x["eta_max"], x["seed"]))
    with open(os.path.join(args.out_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    cells = []
    for K, M in ARMS:
        for eta in eta_list:
            g = [x for x in rows if x["K"] == K and x["M"] == M and abs(x["eta_max"] - eta) < 1e-12]
            c = {"K": K, "M": M, "eta_max": eta, "p0": g[0]["p0"], "n_seeds": len(g)}
            c.update(_summarize(g))
            cells.append(c)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"eta_list": eta_list, "rho0_list": rho0_list,
                              "E_rounds": 4, "h_seed_base": H_SEED_BASE, "seed_base": args.seed_base,
                               "note": "f_PG + eta factorial (4 arms x 4 eta); RSMA/SDMA Alg1<->SCA multi rho0 starts; "
                                       "B1 fix: NonSem p_comp=0 (paper definition); "
                                       "B2 fix: SDMA solution included as RSMA candidate (R>=S strict); fresh problem per SCA"},
                   "elapsed_s": time.time() - t0, "cells": cells}, f, ensure_ascii=False, indent=2)
    print(f"[phase-alg3] DONE {time.time()-t0:.1f}s", flush=True)
    for c in cells:
        print(f"K={c['K']} M={c['M']} eta={c['eta_max']:.2f}: "
              f"R={c['rsma_mbps']['mean']:.1f} S={c['sdma_mbps']['mean']:.1f} NS={c['nonsem_mbps']['mean']:.1f} "
              f"R/S={c['ratio_rsma_sdma']['mean']:.4f} CI={c['ratio_ci95']} wins={c['rsma_gt_sdma_count']}/24 "
              f"rhoAllMin R/S={c['rsma_rho_all_min_count']}/{c['sdma_rho_all_min_count']} "
              f"pcf={c['rsma_pcf_mean']:.3f} convR/S/NS={c['rsma_conv_rate']:.2f}/{c['sdma_conv_rate']:.2f}/{c['nonsem_conv_rate']:.2f} "
              f"feasR/S/NS={c['rsma_feas_rate']:.2f}/{c['sdma_feas_rate']:.2f}/{c['nonsem_feas_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
