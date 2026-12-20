# -*- coding: utf-8 -*-
"""exp_2x2_alg3_rho_opt.py — 修正"ρ 固定 0.25"的建模缺口：Alg1↔SCA 逐用户 ρ 优化。

背景：Zhao 2025 问题 (12) 中 ρ 是核心优化变量（论文标题即压缩比分配）。
此前 f_PG+η 的 2×2 把 ρ 固定在 ρ_min=0.25，只是控制变量筛查，不是 (12) 的解。

本脚本在完全相同的 24 seeds（3000–3023）/ 同一初始 W 家族 / 同一 η 参数化下，
把 RSMA 与 SDMA 都换成 Alg1（逐用户 ρ 贪心 + (18) 穷举定段）↔ SCA 交替（v3 协议）：
  - 每方案 6 条独立起点轨迹（RSMA: MRT×3 ρc + RZF-mixed×3；SDMA: MRT + RZF + rand×4），
    与 recheck_2x2_multistart_v2 的起点完全一致（round-0 逐位可比）；
  - 每次 SCA 新建 Problem（修 warm-start 串状态）；交替内用上一轮 W 热启动（论文 Alg3）；
  - E=4 轮；ρ 不变（atol 1e-6）或 Alg1 判不可行即停；保留全程最优可行点；
  - SDMA 的 Alg1 用 a=0（与旧 v3 refine 相同）；
  - NonSem 按定义 ρ≡1、协议不变，数值按 seed 从 v2 结果连接（不重跑）。

期望（先验）：η_max := K·p0·f(ρ_min)/Pmax 的参数化使"全 ρ=ρ_min"恰好用满计算预算；
若 SCA 打满发射功率，Alg1 的贪心（强用户优先压到 ρ_min）大概率回到全 0.25——
但这是要**实测**的结论，不能假设。本脚本输出 ρ 是否移动、移动多少、R/S 变多少。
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
from src import zhao_alg3 as za  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import (  # noqa: E402
    PG_C, PG_A, PC_INITS, _rzf_priv, _random_W, _boot_ci,
)


def _rzf_rsma_W0_k(g0, h, rho, rho_c, p):
    """RZF 私有流 + MRT 公共流初值（K 自适应版；v2 的 _rzf_rsma_W0 硬编码 K=8）。"""
    K = int(h.shape[0])
    Pcomp = p.p0 * float(np.sum(p.load(rho)))
    Ptx = p.P_max - Pcomp
    pc = rho_c * Ptx
    Wpriv = _rzf_priv(h, (1.0 - rho_c) * Ptx)
    hn = np.maximum(np.linalg.norm(h, axis=1), 1e-30)
    best = None
    for j in range(K):
        w0 = np.sqrt(pc) * h[j] / hn[j]
        W = np.vstack([w0[None, :], Wpriv])
        ev = zb.evaluate_W(g0, h, W, rho, p)
        if best is None or (ev["feasible"] and not best["feasible"]) or (
                ev["feasible"] == best["feasible"] and ev["sum_c"] > best["sum_c"]):
            best = ev
    return best

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
RHO0 = 0.25
SCA_KW = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
E_ROUNDS = 4
H_SEED_BASE = 20261220
RAND_BASE = 20261222
ETA_LIST = (0.30, 0.60)
ARMS = ((4, 8), (8, 4))
NS = 24
SEED_BASE = 3000


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}


def _run_lineage(h, rho0, W0, scheme, p, K, M):
    """一条起点轨迹的 Alg1↔SCA 交替。返回 (best dict, stop_reason, n_sca)。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    n_sca = 0
    stop = "max_rounds"
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        else:
            prob = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        n_sca += 1
        val = float(o["sum_c_mbps"]); feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy(), "conv": bool(o.get("converged")),
                    "n_iter": int(o.get("n_iter", 0)), "round": r,
                    "pcf": float(o.get("p_c", 0.0)) / max(float(o.get("tx_power", 1e-30)), 1e-30)}
        if r == E_ROUNDS:
            break
        a = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        alg1 = za.alg1_rho(a, np.asarray(o["r_p"], dtype=float),
                           float(o["tx_power"]), params=p)
        if not alg1["feasible"]:
            stop = "alg1_infeasible"
            break
        rho_new = np.asarray(alg1["rho"], dtype=float)
        if np.allclose(rho_new, rho, atol=1e-6):
            stop = "rho_fixed"
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best, stop, n_sca


def _best_of(cands):
    b = None
    for x in cands:
        if x is None:
            continue
        if b is None or x["value"] > b["value"]:
            b = x
    return b


def _run_seed(task):
    K, M, eta, seed, old, rho0_list = task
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

    # 每个 rho0 起点 × 6 个 W 起点（与 v2 完全一致的起点家族）。
    # rho0=0.25 为"自下"验证（round-0 与 v2 固定 rho 逐位可比）；
    # rho0∈{0.55,1.0} 为"自上"筛查（交替是否从高 rho 降到 0.25、途中是否更优）。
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
    rb = _best_of(r_cands)
    ri = r_cands.index(rb) if rb is not None else -1

    # SDMA：同 rho0 × 6 起点（MRT + RZF + rand4；随机起点种子与 v2 相同公式）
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

    r = rb["value"] if rb else float("nan")
    s = sb["value"] if sb else float("nan")
    rr = rb["rho"] if rb else np.full(K, RHO0)
    sr = sb["rho"] if sb else np.full(K, RHO0)
    row = {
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
        "sdma_best_kind": s_meta[si][0] if si >= 0 else "", "sdma_stop": s_meta[si][2] if si >= 0 else "",
        "sdma_best_rho0": s_meta[si][4] if si >= 0 else float("nan"),
        "sdma_n_sca": s_meta[si][3] if si >= 0 else 0,
        "sdma_rho_mean": float(np.mean(sr)), "sdma_rho_min": float(np.min(sr)), "sdma_rho_max": float(np.max(sr)),
        "sdma_rho_unique": int(len(np.unique(np.round(sr, 3)))),
        "sdma_rho_all_min": bool(np.all(sr <= 0.25 + 1e-9)),
        "nonsem_mbps": old["nonsem"], "noma_mrt_mbps": noma,
        "old_rsma_mbps": old["old_r"], "old_sdma_mbps": old["old_s"],
        "ratio_rsma_sdma": r / max(s, 1e-12), "diff_rsma_sdma": r - s,
        "ratio_rsma_nonsem": r / max(old["nonsem"], 1e-12),
        "delta_rsma_vs_fixed": r - old["old_r"], "delta_sdma_vs_fixed": s - old["old_s"],
        "rsma_any_rho_moved": bool(any(m[2] == "max_rounds" for m in r_meta)),
        "sdma_any_rho_moved": bool(any(m[2] == "max_rounds" for m in s_meta)),
    }
    return row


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
        "old_rsma_mbps": _stats(a("old_rsma_mbps")), "old_sdma_mbps": _stats(a("old_sdma_mbps")),
        "ratio_rsma_sdma": _stats(ratios), "ratio_ci95": _boot_ci(ratios),
        "diff_rsma_sdma": _stats(a("diff_rsma_sdma")), "diff_ci95": _boot_ci(a("diff_rsma_sdma")),
        "ratio_rsma_nonsem": _stats(a("ratio_rsma_nonsem")),
        "ratio_rsma_nonsem_ratio_of_means": float(np.mean(a("rsma_mbps")) / np.mean(a("nonsem_mbps"))),
        "rsma_gt_sdma_count": int(np.sum(a("rsma_mbps") > a("sdma_mbps"))),
        "rsma_feas_rate": float(np.mean(b("rsma_feas"))), "sdma_feas_rate": float(np.mean(b("sdma_feas"))),
        "rsma_conv_rate": float(np.mean(b("rsma_conv"))), "sdma_conv_rate": float(np.mean(b("sdma_conv"))),
        "rsma_pcf_mean": float(np.mean(a("rsma_pcf"))),
        "rsma_rho_all_min_count": int(np.sum(b("rsma_rho_all_min"))),
        "sdma_rho_all_min_count": int(np.sum(b("sdma_rho_all_min"))),
        "rsma_rho_mean": float(np.mean(a("rsma_rho_mean"))),
        "sdma_rho_mean": float(np.mean(a("sdma_rho_mean"))),
        "rsma_any_rho_moved_count": int(np.sum(b("rsma_any_rho_moved"))),
        "sdma_any_rho_moved_count": int(np.sum(b("sdma_any_rho_moved"))),
        "delta_rsma_vs_fixed": _stats(a("delta_rsma_vs_fixed")),
        "delta_sdma_vs_fixed": _stats(a("delta_sdma_vs_fixed")),
        "rsma_best_kind_counts": {k: int(sum(1 for x in g if x["rsma_best_kind"] == k)) for k in ("mrt", "rzf")},
        "rsma_best_rho0_counts": {str(r): int(sum(1 for x in g if float(x["rsma_best_rho0"]) == float(r)))
                                    for r in sorted(set(float(x["rsma_best_rho0"]) for x in g))},
        "sdma_best_rho0_counts": {str(r): int(sum(1 for x in g if float(x["sdma_best_rho0"]) == float(r)))
                                   for r in sorted(set(float(x["sdma_best_rho0"]) for x in g))},
        "sdma_best_kind_counts": {k: int(sum(1 for x in g if x["sdma_best_kind"] == k)) for k in ("mrt", "rzf", "rand2", "rand3", "rand4", "rand5")},
    }


def _load_old(over_rows, light_rows, K, M, eta, seed):
    # v2 两个脚本的 rows.csv 没有 K/M 列（各自模块常量），按来源文件区分臂。
    src = over_rows if (K, M) == (8, 4) else light_rows
    for x in src:
        if abs(float(x["eta_max"]) - eta) < 1e-12 and int(x["seed"]) == seed:
            return {"old_r": float(x["rsma_best_mbps"]), "old_s": float(x["sdma_best_mbps"]),
                    "nonsem": float(x["nonsem_best_mbps"])}
    raise KeyError(f"old row missing for {(K, M, eta, seed)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=os.path.join(CODE, "results", "exp_2x2_alg3_rho"))
    ap.add_argument("--old-overload", default=os.path.join(CODE, "results", "recheck_2x2_multistart_v2", "rows.csv"))
    ap.add_argument("--old-light", default=os.path.join(CODE, "results", "recheck_2x2_multistart_light_v2", "rows.csv"))
    ap.add_argument("--rho0-list", default="0.25,0.55,1.0",
                    help="逗号分隔的 rho 初值列表；0.25=自下验证，0.55/1.0=自上筛查")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    def read_rows(path):
        return list(csv.DictReader(open(path, encoding="utf-8-sig")))
    over_rows = read_rows(args.old_overload)
    light_rows = read_rows(args.old_light)
    rho0_list = [float(x) for x in args.rho0_list.split(",")]

    tasks = []
    for K, M in ARMS:
        for eta in ETA_LIST:
            for s in range(NS):
                seed = args.seed_base + s
                old = _load_old(over_rows, light_rows, K, M, eta, seed)
                tasks.append((K, M, eta, seed, old, rho0_list))
    t0 = time.time()
    print(f"[alg3-rho] start {len(tasks)} tasks, workers={args.workers}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_seed, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 12 == 0 or i == len(tasks):
                print(f"[alg3-rho] {i}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    rows.sort(key=lambda x: (x["K"], x["eta_max"], x["seed"]))
    with open(os.path.join(args.out_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    cells = []
    for K, M in ARMS:
        for eta in ETA_LIST:
            g = [x for x in rows if x["K"] == K and x["M"] == M and abs(x["eta_max"] - eta) < 1e-12]
            c = {"K": K, "M": M, "eta_max": eta, "p0": g[0]["p0"], "n_seeds": len(g)}
            c.update(_summarize(g))
            cells.append(c)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"rho0_list": rho0_list, "E_rounds": E_ROUNDS, "sca_kw": SCA_KW,
                              "h_seed_base": H_SEED_BASE, "seed_base": args.seed_base,
                              "note": "Alg1<->SCA per-user rho optimization, multi rho0 starts (from-below 0.25 + from-above); "
                                      "same W-start families as v2; fresh cvxpy Problem per SCA; NonSem carried from v2 (rho==1 by definition)"},
                   "elapsed_s": time.time() - t0, "cells": cells}, f, ensure_ascii=False, indent=2)
    print(f"[alg3-rho] DONE {time.time()-t0:.1f}s", flush=True)
    for c in cells:
        print(f"K={c['K']} M={c['M']} eta={c['eta_max']:.2f}: "
              f"R {c['old_rsma_mbps']['mean']:.1f}->{c['rsma_mbps']['mean']:.1f} "
              f"S {c['old_sdma_mbps']['mean']:.1f}->{c['sdma_mbps']['mean']:.1f} "
              f"R/S {c['ratio_rsma_sdma']['mean']:.4f} CI={c['ratio_ci95']} wins={c['rsma_gt_sdma_count']}/24 "
              f"rhoAllMin R/S={c['rsma_rho_all_min_count']}/{c['sdma_rho_all_min_count']} "
              f"rhoMoved R/S={c['rsma_any_rho_moved_count']}/{c['sdma_any_rho_moved_count']} "
              f"bestRho0 R={c['rsma_best_rho0_counts']} "
              f"pcf={c['rsma_pcf_mean']:.3f} convR/S={c['rsma_conv_rate']:.2f}/{c['sdma_conv_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
