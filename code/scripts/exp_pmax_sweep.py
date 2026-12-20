# -*- coding: utf-8 -*-
"""exp_pmax_sweep.py —— Sum-rate vs P_max 曲线（IEEE 论文标配）。

扫描 P_max ∈ {20, 25, 30, 35, 40} dBm（线性 {0.1, 0.316, 1.0, 3.16, 10.0} W），
每点跑 κ=0（v1 基线）和 κ=0.5 s̄=50M（B-fixed），两臂 × 24 seeds。
η_max 固定 0.6（p0 随 P_max 线性调整保持计算占比不变）。
"""
from __future__ import annotations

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
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_pmax_sweep")
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)

# P_max 扫描点（dBm → 线性 W）
P_MAX_DBM = [20, 25, 30, 35, 40]
P_MAX_LIN = [10**(db / 10) / 1000 for db in P_MAX_DBM]


def _run_lineage(h, rho0, W0, scheme, p, K, M, kappa, s_bar):
    """Alg1↔SCA 轨迹（与 exp_kappa.py 相同协议）。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zsb.sca_solve_b(h, rho, kappa, s_bar, 0.25, params=p, W0=W,
                                problem=prob, **SCA_KW_B)
        else:
            p_s = ZhaoParams(p0=p.p0, C=p.C, A=p.A, rho_min=p.rho_min,
                             c_min=max(C_MIN, kappa * s_bar), M=p.M, P_max=p.P_max)
            prob = zs.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p_s, problem=prob, W0=W, **SCA_KW)
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        p_alg = ZhaoParams(p0=p.p0 * (1.0 - kappa), C=p.C, A=p.A, rho_min=p.rho_min,
                           c_min=p.c_min, M=p.M, P_max=p.P_max)
        alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float),
                           float(o["tx_power"]), params=p_alg)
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
    K, M, seed, kappa, s_bar, p_max_w = task
    eta = 0.6
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                             P_max=p_max_w).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min)) * p_max_w  # η_max 固定，p0 随 P_max 调整
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    out = {}
    for scheme in ("sdma", "rsma"):
        cands = []
        for r0 in [0.25, 0.55]:
            rho0 = np.full(K, float(r0))
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
            if scheme == "rsma":
                starts = []
                for rc in PC_INITS:
                    starts.append(zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"])
                for rc in PC_INITS:
                    starts.append(_rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"])
            else:
                starts = [None, _rzf_priv(h, Ptx0)]
                for j in range(2, 6):
                    starts.append(_random_W(h, Ptx0, RAND_BASE + seed * 1000 + j))
            for W0 in starts:
                b = _run_lineage(h, rho0, W0, scheme, p, K, M, kappa, s_bar)
                if b is not None:
                    cands.append(b)
        out[scheme] = max(cands, key=lambda c: c["value"])["value"] if cands else None
    return {"K": K, "M": M, "seed": seed, "kappa": kappa, "s_bar": s_bar,
            "p_max_w": p_max_w, "rsma": out["rsma"], "sdma": out["sdma"]}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    arms = [(8, 4), (4, 8)]
    kappas_sbars = [(0.0, 0.0), (0.5, 50e6)]
    seeds = list(range(3000, 3024))

    tasks = [(K, M, s, kap, sb, pw)
             for pw in P_MAX_LIN
             for (K, M) in arms
             for (kap, sb) in kappas_sbars
             for s in seeds]
    print(f"[pmax-sweep] {len(tasks)} tasks", flush=True)
    t0 = time.time()
    results = []
    for i, task in enumerate(tasks, 1):
        res = _run_seed(task)
        results.append(res)
        if i % 24 == 0:
            K, M, seed, kap, sb, pw = task
            r_val = res["rsma"] if res["rsma"] else "N/A"
            s_val = res["sdma"] if res["sdma"] else "N/A"
            print(f"[{i}/{len(tasks)}] P={pw*1000:.0f}mW ({K},{M}) κ={kap} s={seed}: "
                  f"R={r_val} S={s_val} ({time.time()-t0:.0f}s)", flush=True)

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"P_MAX_DBM": P_MAX_DBM, "P_MAX_LIN": P_MAX_LIN,
                              "eta": 0.6, "seeds": seeds,
                              "kappas_sbars": [list(ks) for ks in kappas_sbars],
                              "note": "Sum-rate vs P_max, η_max=0.6 fixed"},
                   "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}", flush=True)
