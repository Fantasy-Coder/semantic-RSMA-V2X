# -*- coding: utf-8 -*-
"""recheck_2x2_multistart_light_v2.py — 修正轻载 (K=4,M=8) 臂的 n_ant 错配后重跑。

上一版 exp_2x2_pgf_eta.py 只把 ZhaoParams.M / h 的列数设为 8，却仍从
scenario.n_antennas=4 的 V2XChannel 取 gamma0（snr_linear 已含 n_ant 的
相干波束增益），轻载臂因此少 3.01 dB。本脚本用 cfg 副本把 n_antennas 设成 M，
其余协议与 recheck_2x2_multistart_v2.py 的过载复核一致。

  1) 上一版 recheck_2x2_multistart.py 在整个 process 内复用同一个 cvxpy
     Problem（solve 首次 warm_start=True），独立初值会继承上一个候选/seed 的变量值。
     本版每次 SCA 都新建 Problem，只保留一次 SCA 迭代内部的 warm-start。
  2) SDMA 得到 6 个独立起点（MRT 1 + RZF 1 + random 4），RSMA/NonSem 也各 6 个
     （MRT rho_c={.01,.20,.40} + RZF-private/MRT-common rho_c={.01,.20,.40}），
     使两边起始搜索预算相同；另保存各子类 best 便于审计。

这里只跑轻载 (K=4,M=8) 的 eta_max∈{.30,.60}、固定 rho=0.25、24 seeds。
"""
from __future__ import annotations

import argparse
import csv
import copy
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
PC_INITS = (0.01, 0.20, 0.40)
RZF_REG = 1e-2
SCA_KW = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
C_MIN = 5.0e6
CONFIG = "configs/v2x_los.yaml"
H_SEED_BASE = 20261220
RAND_BASE = 20261222
K, M = 4, 8
ETA_LIST = (0.30, 0.60)
NS = 24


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
    m = v[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _rzf_priv(h, Ptx, reg=RZF_REG):
    """正则化迫零的私有波束方向（每行归一后再等功率），与上一版 SDMA 的 RZF 相同。"""
    H = np.asarray(h, dtype=complex)
    k = H.shape[0]
    G = H @ H.conj().T + reg * np.trace(H @ H.conj().T).real / k * np.eye(k)
    V = H.conj().T @ np.linalg.inv(G)
    W = V.T
    W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-30)
    return W * np.sqrt(Ptx / k)


def _rzf_rsma_W0(g0, h, rho, rho_c, p):
    """RZF 私有流 + MRT 公共流初值。

    公共功率占比 rho_c 的取值与 MRT 三初值相同；私有部分得到 (1-rho_c)Ptx 的 RZF 方向。
    公共波束在 K 个 MRT 目标中按 evaluate_W 选最佳；不使用任何 SCA 结果。
    """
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


def _random_W(h, Ptx, seed):
    rng = np.random.default_rng(seed)
    z = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(2.0)
    return z * np.sqrt(Ptx / max(float(np.sum(np.abs(z) ** 2)), 1e-30))


def _run_seed(args):
    eta, seed = args
    cfg = copy.deepcopy(load_config(CONFIG))
    # 关键修复：gamma0=snr_linear(1) 已含 n_ant 的相干合并增益；必须与臂的 M 一致。
    cfg["scenario"]["n_antennas"] = int(M)
    p_tmp = ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    fmin = float(p_tmp.load(np.array([0.25]))[0])
    p0 = eta * p_tmp.P_max / (K * fmin)
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)
    rho = np.full(K, RHO_U)
    Pcomp = p.p0 * float(np.sum(p.load(rho)))
    Ptx = p.P_max - Pcomp
    noma = float(zbl.solve_noma(p, g0)["sum_c"]) / 1e6

    def run_rsma(rho_vec, with_rzf):
        """返回全部起点记录；每个起点都是 new RSMASCAProblem。"""
        recs = []
        for kind in ("mrt", "rzf"):
            if kind == "rzf" and not with_rzf:
                continue
            for rc in PC_INITS:
                if kind == "mrt":
                    W0 = zb.mrt_realized(g0, h, rho_vec, rho_c=rc, params=p)["W"]
                else:
                    W0 = _rzf_rsma_W0(g0, h, rho_vec, rc, p)["W"]
                prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
                o = zs.sca_solve(h, rho_vec, params=p, problem=prob, W0=W0, **SCA_KW)
                recs.append({
                    "kind": kind, "rc": rc, "value": float(o["sum_c_mbps"]),
                    "feas": bool(o["feasible"]), "conv": bool(o["converged"]),
                    "pcf": float(o["p_c"] / max(o["tx_power"], 1e-30)),
                    "n_iter": int(o["n_iter"]),
                })
        return recs

    def best_of(recs):
        b = None
        for x in recs:
            if b is None or (x["feas"] and not b["feas"]) or (x["feas"] == b["feas"] and x["value"] > b["value"]):
                b = x
        return b

    r_recs = run_rsma(rho, True)
    rb = best_of(r_recs)
    r_mrt = best_of([x for x in r_recs if x["kind"] == "mrt"])
    r_rzf = best_of([x for x in r_recs if x["kind"] == "rzf"])
    ns_recs = run_rsma(np.ones(K), True)
    nsb = best_of(ns_recs)
    ns_mrt = best_of([x for x in ns_recs if x["kind"] == "mrt"])
    ns_rzf = best_of([x for x in ns_recs if x["kind"] == "rzf"])

    # SDMA: MRT 1 + RZF 1 + random 4 = 6 个独立新 Problem
    sd_recs = []
    for j in range(6):
        if j == 0:
            kind, W0 = "mrt", None
        elif j == 1:
            kind, W0 = "rzf", _rzf_priv(h, Ptx)
        else:
            kind, W0 = "rand", _random_W(h, Ptx, RAND_BASE + seed * 1000 + j)
        prob = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)
        o = zs.sdma_sca_solve(h, rho, params=p, problem=prob, W0=W0, **SCA_KW)
        sd_recs.append({"kind": kind, "value": float(o["sum_c_mbps"]),
                        "feas": bool(o["feasible"]), "conv": bool(o["converged"]),
                        "W": np.asarray(o["W"]).copy()})
    sb = best_of(sd_recs)
    s_mrt = sd_recs[0]
    s_rzf = sd_recs[1]
    s_rand = best_of(sd_recs[2:])

    # NonSem 的遗漏起点：rho=1 的 SDMA 解（同一 rho 下）开公共流为零，仍是 RSMA 可行解。
    # 不能拿 rho=.25 的 SDMA 解（sb["W"]）来当 NS 起点：Ptx/波束都不同；过载 3006 已实测无效。
    # 1-layer RSMA 理论上包含 SDMA（p_c=0）；不给这个起点，NS 会停在 84 Mbps 的局部点。
    o_sdma_rho1 = zs.sdma_sca_solve(h, np.ones(K), params=p,
                                    problem=zs.SDMASCAProblem(K, M, p.B_hz, 1.0), **SCA_KW)
    W0_ns_sdma = np.vstack([np.zeros((1, M), dtype=complex), np.asarray(o_sdma_rho1["W"]).copy()])
    o_ns_sdma = zs.sca_solve(h, np.ones(K), params=p,
                             problem=zs.RSMASCAProblem(K, M, p.B_hz, 1.0),
                             W0=W0_ns_sdma, **SCA_KW)
    ns_sdma_rec = {"kind": "sdma", "rc": 0.0, "value": float(o_ns_sdma["sum_c_mbps"]),
                   "feas": bool(o_ns_sdma["feasible"]), "conv": bool(o_ns_sdma["converged"]),
                   "pcf": float(o_ns_sdma["p_c"] / max(o_ns_sdma["tx_power"], 1e-30)),
                   "n_iter": int(o_ns_sdma["n_iter"])}
    ns_recs.append(ns_sdma_rec)
    nsb = best_of(ns_recs)

    r = rb["value"]; sd = sb["value"]; nsv = nsb["value"]
    row = {
        "eta_max": eta, "p0": float(p.p0), "seed": seed, "mean_g0": float(np.mean(g0)),
        "rsma_best_mbps": r, "rsma_mrt_best_mbps": r_mrt["value"], "rsma_rzf_best_mbps": r_rzf["value"],
        "rsma_best_kind": rb["kind"], "rsma_best_rc": rb["rc"], "rsma_pcf": rb["pcf"],
        "rsma_feas": rb["feas"], "rsma_conv": rb["conv"], "rsma_best_niter": rb["n_iter"],
        "sdma_best_mbps": sd, "sdma_mrt_mbps": s_mrt["value"], "sdma_rzf_mbps": s_rzf["value"],
        "sdma_rand_best_mbps": s_rand["value"], "sdma_best_kind": sb["kind"],
        "sdma_feas": sb["feas"], "sdma_conv": sb["conv"],
        "nonsem_best_mbps": nsv, "nonsem_mrt_best_mbps": ns_mrt["value"], "nonsem_rzf_best_mbps": ns_rzf["value"],
        "nonsem_sdma_mbps": ns_sdma_rec["value"],
        "sdma_rho1_mbps": float(o_sdma_rho1["sum_c_mbps"]),
        "nonsem_best_kind": nsb["kind"], "nonsem_pcf": nsb["pcf"], "nonsem_feas": nsb["feas"],
        "nonsem_conv": nsb["conv"],
        "noma_mrt_mbps": noma,
        "ratio_rsma_sdma": r / max(sd, 1e-12), "diff_rsma_sdma": r - sd,
        "ratio_rsma_nonsem": r / max(nsv, 1e-12),
        "rsma_conv_rate": float(np.mean([x["conv"] for x in r_recs])),
        "sdma_conv_rate": float(np.mean([x["conv"] for x in sd_recs])),
        "nonsem_conv_rate": float(np.mean([x["conv"] for x in ns_recs])),
        "rsma_rzf_win": bool(r_rzf["value"] > r_mrt["value"] + 1e-6),
        "sdma_rzf_win": bool(s_rzf["value"] > s_mrt["value"] + 1e-6),
        "nonsem_rzf_win": bool(ns_rzf["value"] > ns_mrt["value"] + 1e-6),
    }
    return row


def _summarize(g):
    def a(name):
        return np.asarray([float(x[name]) for x in g], dtype=float)
    res = {
        "n": len(g),
        "rsma_best_mbps": _stats(a("rsma_best_mbps")),
        "rsma_mrt_best_mbps": _stats(a("rsma_mrt_best_mbps")),
        "rsma_rzf_best_mbps": _stats(a("rsma_rzf_best_mbps")),
        "sdma_best_mbps": _stats(a("sdma_best_mbps")),
        "sdma_mrt_mbps": _stats(a("sdma_mrt_mbps")),
        "sdma_rzf_mbps": _stats(a("sdma_rzf_mbps")),
        "sdma_rand_best_mbps": _stats(a("sdma_rand_best_mbps")),
        "nonsem_best_mbps": _stats(a("nonsem_best_mbps")),
        "nonsem_mrt_best_mbps": _stats(a("nonsem_mrt_best_mbps")),
        "nonsem_rzf_best_mbps": _stats(a("nonsem_rzf_best_mbps")),
        "nonsem_sdma_mbps": _stats(a("nonsem_sdma_mbps")),
        "sdma_rho1_mbps": _stats(a("sdma_rho1_mbps")),
        "noma_mrt_mbps": _stats(a("noma_mrt_mbps")),
        "ratio_rsma_sdma": _stats(a("ratio_rsma_sdma")),
        "ratio_ci95": _boot_ci(a("ratio_rsma_sdma")),
        "diff_rsma_sdma": _stats(a("diff_rsma_sdma")),
        "diff_ci95": _boot_ci(a("diff_rsma_sdma")),
        "ratio_rsma_nonsem": _stats(a("ratio_rsma_nonsem")),
        "ratio_rsma_nonsem_ci95": _boot_ci(a("ratio_rsma_nonsem")),
        "ratio_rsma_nonsem_ratio_of_means": float(np.mean(a("rsma_best_mbps")) / np.mean(a("nonsem_best_mbps"))),
        "rsma_gt_sdma_count": int(np.sum(a("rsma_best_mbps") > a("sdma_best_mbps"))),
        "rsma_rzf_win_count": int(np.sum(a("rsma_rzf_win"))),
        "sdma_rzf_win_count": int(np.sum(a("sdma_rzf_win"))),
        "nonsem_rzf_win_count": int(np.sum(a("nonsem_rzf_win"))),
        "nonsem_sdma_win_count": int(np.sum(a("nonsem_sdma_mbps") > a("nonsem_best_mbps") - 1e-9)),
        "nonsem_best_kind_counts": {k: int(np.sum([x["nonsem_best_kind"] == k for x in g])) for k in ("mrt", "rzf", "sdma")},
        "rsma_best_kind_counts": {k: int(np.sum([x["rsma_best_kind"] == k for x in g])) for k in ("mrt", "rzf")},
        "sdma_best_kind_counts": {k: int(np.sum([x["sdma_best_kind"] == k for x in g])) for k in ("mrt", "rzf", "rand")},
        "rsma_feas_rate": float(np.mean(a("rsma_feas"))),
        "sdma_feas_rate": float(np.mean(a("sdma_feas"))),
        "nonsem_feas_rate": float(np.mean(a("nonsem_feas"))),
        "rsma_best_conv_rate": float(np.mean(a("rsma_conv"))),
        "sdma_best_conv_rate": float(np.mean(a("sdma_conv"))),
        "nonsem_best_conv_rate": float(np.mean(a("nonsem_conv"))),
        "rsma_conv_rate_all_starts": float(np.mean(a("rsma_conv_rate"))),
        "sdma_conv_rate_all_starts": float(np.mean(a("sdma_conv_rate"))),
        "nonsem_conv_rate_all_starts": float(np.mean(a("nonsem_conv_rate"))),
        "rsma_pcf_mean": float(np.mean(a("rsma_pcf"))),
        "rsma_pcf_median": float(np.median(a("rsma_pcf"))),
        "rsma_multi_min": float(np.min(a("rsma_best_mbps"))),
        "sdma_multi_min": float(np.min(a("sdma_best_mbps"))),
        "nonsem_multi_min": float(np.min(a("nonsem_best_mbps"))),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=3000)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(CODE, "results", "recheck_2x2_multistart_light_v2")
    os.makedirs(out_dir, exist_ok=True)
    tasks = [(eta, args.seed_base + s) for eta in ETA_LIST for s in range(NS)]
    t0 = time.time()
    print("[recheck_2x2_multistart_light_v2] start", len(tasks), "tasks", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_seed, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 6 == 0 or i == len(tasks):
                print(f"[recheck_2x2_multistart_light_v2] {i}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    rows.sort(key=lambda x: (x["eta_max"], x["seed"]))
    with open(os.path.join(out_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    cells = []
    for eta in ETA_LIST:
        g = [x for x in rows if abs(x["eta_max"] - eta) < 1e-12]
        c = {"K": K, "M": M, "eta_max": eta, "p0": g[0]["p0"], "n_seeds": len(g)}
        c.update(_summarize(g))
        cells.append(c)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"rho_u": RHO_U, "pc_inits": PC_INITS, "rzf_reg": RZF_REG,
                              "sca_kw": SCA_KW, "h_seed_base": H_SEED_BASE, "seed_base": args.seed_base,
                              "note": "fresh cvxpy Problem per start; RSMA/NonSem MRT3+RZF3; SDMA MRT+RZF+4 random; NonSem additionally seeded by SDMA solution with zero common stream; cfg n_ant=M=8"},
                   "elapsed_s": time.time() - t0, "cells": cells}, f, ensure_ascii=False, indent=2)
    print("[recheck_2x2_multistart_light_v2] DONE", round(time.time() - t0, 1), flush=True)
    for c in cells:
        print(f"eta={c['eta_max']:.2f}: R={c['rsma_best_mbps']['mean']:.1f} "
              f"(MRT {c['rsma_mrt_best_mbps']['mean']:.1f} -> +RZF {c['rsma_rzf_best_mbps']['mean']:.1f}) "
              f"S={c['sdma_best_mbps']['mean']:.1f} NS={c['nonsem_best_mbps']['mean']:.1f} "
              f"minR={c['rsma_multi_min']:.1f} minS={c['sdma_multi_min']:.1f} minNS={c['nonsem_multi_min']:.1f} "
              f"R/S={c['ratio_rsma_sdma']['mean']:.4f} CI={c['ratio_ci95']} wins={c['rsma_gt_sdma_count']}/24 "
              f"rzfWinR={c['rsma_rzf_win_count']} rzfWinS={c['sdma_rzf_win_count']} "
              f"convR={c['rsma_best_conv_rate']:.3f} convS={c['sdma_best_conv_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
