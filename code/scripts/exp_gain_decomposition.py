# -*- coding: utf-8 -*-
"""exp_gain_decomposition.py —— 拆解 κ>0 的 RSMA 增益来源（多播/QoS vs 计算省电）。

Gemini 审稿质疑①："+195.7 Mbps 里有多少是多播贡献、有多少只是少算了 0.225 W 计算功率？"

设计：在 κ=0.5, s̄=50M 格（两臂 × 24 seeds），对比：
  (a) B-full（主线）：p_comp = p0·[κ·f(ρc) + (1-κ)·Σf(ρk)]（共享只压一次——计算省电生效）
  (b) B-nocompute：p_comp = p0·Σf(ρk)（锁回 v1 口径——不享受计算共享的省电）
  (c) v1 基线（从 rows.csv 拿）

(a) − (c) = 总增益；(b) − (c) = 多播/QoS 增益；(a) − (b) = 计算省电增益。
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from src import zhao_alg3 as za  # noqa: E402
from src import zhao_sca_b as zsb  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
OUT = os.path.join(CODE, "results", "exp_gain_decomp")


def _sca_b_variant(h, rho, p, K, M, W0, Ptx, cmin_eff, margin_eff, kappa, s_bar, pcomp_val):
    """B 模型 SCA 但 P_comp 可覆盖（v1 或 B 口径）。"""
    if W0 is None:
        W, _ = zs._mrt_rsma_W(h, rho, p, Ptx, 0.2)
    else:
        W = np.asarray(W0, dtype=complex).copy()
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0[:, 1:].sum(axis=1) - np.diag(S0[:, 1:]) + 1.0
    beta = S0[:, 1:].sum(axis=1) + 1.0
    gamma = zs._floors(np.diag(S0[:, 1:]) / alpha)
    delta = zs._floors(S0[:, 0] / beta)

    prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
    ev0 = zsb.evaluate_rsma_b(h, W, rho, p, kappa, s_bar, 0.25, pcomp_override=pcomp_val)
    best = dict(ev0)
    best_W = W.copy()
    converged = False
    small = 0
    prev_surr = None
    prev_exact = None
    for it in range(1, 601):
        prob.set_params(W, h, rho, Ptx, cmin_eff, alpha, beta, gamma, delta,
                        margin_mbps=margin_eff, cmin_margin_mbps=0.2)
        status, err, wall = prob.solve(solver="CLARABEL", solver_tol=1e-6)
        if status not in ("optimal", "optimal_inaccurate"):
            break
        sol = prob.read_solution()
        if sol is None:
            break
        Wnew, _ = zs._project_power(sol["W"], Ptx)
        ev = zsb.evaluate_rsma_b(h, Wnew, rho, p, kappa, s_bar, 0.25, pcomp_override=pcomp_val)
        if ev["feasible"] and ((not best["feasible"]) or ev["sum_c_mbps"] > best["sum_c_mbps"]):
            best = dict(ev)
            best_W = Wnew.copy()
        W = Wnew
        alpha, beta, gamma, delta = sol["alpha"], sol["beta"], sol["gamma"], sol["delta"]
        surr = float(prob.prob.value) if prob.prob.value is not None else float("nan")
        if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            small = small + 1 if (rel_s < 1e-4 and rel_e < 1e-4) else 0
            if small >= 2:
                converged = True
                break
        prev_surr, prev_exact = surr, ev["sum_c_mbps"]
    return best


def _run_lineage(h, rho0, W0, p, K, M, kappa, s_bar, pcomp_mode):
    """Alg1↔SCA 轨迹。pcomp_mode='B' 用共享省电；'v1' 锁回 v1 口径。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        u_sh = zsb.u_sh_b(kappa, s_bar)
        rc0 = zsb.rc0_b(kappa, s_bar, 0.25)
        if pcomp_mode == "B":
            pcomp_val = zsb.pcomp_b(p, rho, kappa, 0.25)
        else:
            pcomp_val = float(p.p0 * np.sum(p.load(rho)))
        Ptx = max(p.P_max - pcomp_val, 1e-9)
        cmin_eff = max(0.0, (float(p.c_min) - u_sh)) / 1e6
        margin_eff = 1000.0 / 1e6 + rc0 / 1e6
        o = _sca_b_variant(h, rho, p, K, M, W, Ptx, cmin_eff, margin_eff, kappa, s_bar, pcomp_val)
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float)
        alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float), float(o["tx_power"]), params=p)
        if not alg1["feasible"]:
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if np.allclose(rho_new, rho, atol=1e-6):
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best


def _run_seed(task):
    K, M, eta, seed, kappa, s_bar = task
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    rho0_list = [0.25, 0.55]
    cands = []
    for r0 in rho0_list:
        rho0 = np.full(K, float(r0))
        for rc in PC_INITS:
            starts = [("mrt", zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"]),
                      ("rzf", _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"])]
            for kind, W0 in starts:
                b = _run_lineage(h, rho0, W0, p, K, M, kappa, s_bar, "v1")
                if b is not None:
                    cands.append(b)
    ok = [c for c in cands if c is not None]
    best = max(ok, key=lambda c: c["value"]) if ok else None
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="3000,3001,3002,3003")
    ap.add_argument("--arms", default="8_4,4_8")
    ap.add_argument("--eta", type=float, default=0.6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = [tuple(int(v) for v in a.split("_")) for a in args.arms.split(",")]
    kappa, s_bar = 0.5, 50e6

    # v1 基线
    v1r = {}
    for row in csv.DictReader(open(os.path.join(CODE, "results", "exp_phase_alg3_rho", "rows.csv"),
                                   encoding="utf-8-sig")):
        v1r[(int(row["K"]), int(row["M"]), round(float(row["eta_max"]), 2), int(row["seed"]))] = row
    # B-full 数据（已有 24-seed）
    b_full = {}
    d = json.load(open(os.path.join(CODE, "results", "exp_kappa_24seed", "summary.json")))
    for r in d["results"]:
        if r["kappa"] == 0.5 and r["s_bar"] == 50e6:
            b_full[(r["K"], r["M"], r["seed"])] = r["rsma"]["value"] if r["rsma"] else None

    tasks = [(K, M, args.eta, s, kappa, s_bar) for (K, M) in arms for s in seeds]
    t0 = time.time()
    results = []
    for i, task in enumerate(tasks, 1):
        K, M, eta, seed, kap, sb = task
        nc = _run_seed(task)
        key = (K, M, seed)
        v1_val = float(v1r[(K, M, 0.6, seed)]["rsma_mbps"])
        bf_val = b_full.get(key)
        nc_val = nc["value"] if nc else None
        line = f"[{i}/{len(tasks)}] ({K},{M}) s={seed}: v1={v1_val:.1f} "
        line += f"B-full={bf_val if bf_val else 'N/A'} "
        line += f"B-nc={nc_val if nc_val else '无可行'}"
        if bf_val and nc_val:
            line += f" | 多播/QoS={nc_val-v1_val:+.1f} 省电={bf_val-nc_val:+.1f} 总={bf_val-v1_val:+.1f}"
        print(line, flush=True)
        results.append({"K": K, "M": M, "seed": seed, "v1": v1_val,
                        "b_full": bf_val, "b_nocompute": nc_val})

    print("\n===== 增益来源分解（κ=0.5, s̄=50M）=====")
    for (K, M) in arms:
        g = [r for r in results if r["K"] == K and r["M"] == M]
        v1_arr = np.array([r["v1"] for r in g])
        bf_arr = np.array([r["b_full"] if r["b_full"] else np.nan for r in g])
        nc_arr = np.array([r["b_nocompute"] if r["b_nocompute"] else np.nan for r in g])
        both = np.isfinite(bf_arr) & np.isfinite(nc_arr)
        if both.sum() > 0:
            total = (bf_arr[both] - v1_arr[both]).mean()
            multicast = (nc_arr[both] - v1_arr[both]).mean()
            compute = (bf_arr[both] - nc_arr[both]).mean()
            pm = multicast / total * 100 if total else 0
            pc = compute / total * 100 if total else 0
            print(f"({K},{M}): 总增益={total:+.1f} = 多播/QoS {multicast:+.1f} ({pm:.0f}%) + 计算省电 {compute:+.1f} ({pc:.0f}%)  [{int(both.sum())} seeds]")

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"kappa": kappa, "s_bar": s_bar, "eta": args.eta, "seeds": seeds,
                              "note": "增益分解：B-full（计算共享生效）vs B-nocompute（p_comp 锁回 v1 口径）"},
                   "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
