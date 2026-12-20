# -*- coding: utf-8 -*-
"""exp_fshape_sensitivity.py —— f(ρ) 双版本敏感性（PG 推导版 vs 手设斜率版）。

回应审稿质疑②+修复论文 §2.4 悬空引用："双版本敏感性见第 5 章"此前无数据支撑。
"""
from __future__ import annotations

import copy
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
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_fshape")

F_SHAPES = {
    "PG": {"C": (1.0, 0.70, 0.40, 0.25), "A": (-3.333333, -0.7, -0.8)},
    "HAND": {"C": (1.0, 0.70, 0.40, 0.25), "A": (-1.0, -3.0, -6.0)},
}


def _lineage(h, rho0, W0, scheme, p, K, M):
    """Alg1↔SCA 简化轨迹（E=4 轮，保留最优）。"""
    from src import zhao_sca as zs, zhao_alg3 as za
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        else:
            prob = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        val = float(o["sum_c_mbps"])
        if bool(o["feasible"]) and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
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


def run_arm(K, M, eta, seed, f_shape):
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    fs = F_SHAPES[f_shape]
    f_min = float(ZhaoParams(C=fs["C"], A=fs["A"], rho_min=0.25, c_min=C_MIN, M=M).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min))
    p = ZhaoParams(p0=p0, C=fs["C"], A=fs["A"], rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    r_cands = []
    for r0 in [0.25, 0.55]:
        rho0 = np.full(K, r0)
        for rc in PC_INITS:
            for W0 in [zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"],
                       _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"]]:
                b = _lineage(h, rho0, W0, "rsma", p, K, M)
                if b:
                    r_cands.append(b)
    rsma = max(r_cands, key=lambda c: c["value"])["value"] if r_cands else None

    s_cands = []
    for r0 in [0.25, 0.55]:
        rho0 = np.full(K, r0)
        Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
        W_starts = [None, _rzf_priv(h, Ptx0)] + [_random_W(h, Ptx0, RAND_BASE + seed * 1000 + j) for j in range(2, 6)]
        for W0 in W_starts:
            b = _lineage(h, rho0, W0, "sdma", p, K, M)
            if b:
                s_cands.append(b)
    sdma = max(s_cands, key=lambda c: c["value"])["value"] if s_cands else None
    return rsma, sdma


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=== f 形状双版本敏感性（κ=0, η=0.6, 4 seeds, 两臂）===")
    results = []
    for shape in ["PG", "HAND"]:
        for (K, M) in [(8, 4), (4, 8)]:
            for seed in [3000, 3001, 3002, 3003]:
                r, s = run_arm(K, M, 0.6, seed, shape)
                rs = r / s if (r and s) else None
                rs_str = f"{rs:.4f}" if rs else "N/A"
                print(f"{shape:>5} ({K},{M}) s={seed}: R={r:.1f} S={s:.1f} R/S={rs_str}" if r and s
                      else f"{shape:>5} ({K},{M}) s={seed}: R={r} S={s} N/A", flush=True)
                results.append({"shape": shape, "K": K, "M": M, "seed": seed,
                                 "rsma": r, "sdma": s, "ratio": rs})

    # 汇总
    print("\n=== 汇总（4-seed mean-of-ratio）===")
    for shape in ["PG", "HAND"]:
        for (K, M) in [(8, 4), (4, 8)]:
            g = [r for r in results if r["shape"] == shape and r["K"] == K and r["M"] == M and r["ratio"]]
            if g:
                ratios = [r["ratio"] for r in g]
                print(f"{shape:>5} ({K},{M}): R/S = {np.mean(ratios):.4f} ± {np.std(ratios, ddof=1):.4f}  [{len(g)} seeds]")

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDONE -> {OUT}")


if __name__ == "__main__":
    main()
