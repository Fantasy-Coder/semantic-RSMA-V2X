# -*- coding: utf-8 -*-
"""_test_sdma_warm.py —— 检查 SDMA 是否也能从 warm-start 受益（公平性核查）。"""
import sys

import numpy as np

sys.path.insert(0, r"E:\Graduation_project\mid-term-v2\code")
sys.path.insert(0, r"E:\Graduation_project\mid-term-v2\code\scripts")

from src import load_config
from src.zhao import ZhaoParams
from src.zhao_env import ZhaoSemanticEnv
from src import zhao_beam as zb
from src import zhao_sca as zs
from src import zhao_alg3 as za
from src import zhao_sca_b as zsb
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS

CONFIG = r"E:\Graduation_project\mid-term-v2\code\configs\v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)


def lineage(h, rho, W0, scheme, p, K, M, kappa, s_bar):
    rho = np.asarray(rho, dtype=float).copy()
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
            best = {"value": val, "W": np.asarray(o["W"]).copy(), "rho": rho.copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float),
                           float(o["tx_power"]), params=p)
        if not alg1["feasible"]:
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if np.allclose(rho_new, rho, atol=1e-6):
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best


def run_one(seed, K, M, kappa=0.25, s_bar=50e6):
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = ZhaoParams(p0=0.6 / (K * 2.3333), C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    P_DBM = [20, 22.5, 25, 27.5, 30]
    res_no_ws, res_ws = [], []
    prev_W = None
    for dbm in P_DBM:
        pw = 10 ** (dbm / 10) / 1000
        f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                                 P_max=pw).load(np.array([0.25]))[0])
        p0 = float(0.6 / (K * f_min)) * pw
        p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=pw)
        Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(np.full(K, 0.25))))
        starts = [None, _rzf_priv(h, Ptx0)] + [
            _random_W(h, Ptx0, RAND_BASE + seed * 1000 + j) for j in range(2, 6)]
        bw = None
        for W0 in starts:
            b = lineage(h, np.full(K, 0.25), W0, "sdma", p, K, M, kappa, s_bar)
            if b is not None and (bw is None or b["value"] > bw["value"]):
                bw = b
        res_no_ws.append(bw["value"] if bw else None)

        # with warm start from previous
        starts2 = starts + ([prev_W] if prev_W is not None else [])
        bw2 = None
        for W0 in starts2:
            b = lineage(h, np.full(K, 0.25), W0, "sdma", p, K, M, kappa, s_bar)
            if b is not None and (bw2 is None or b["value"] > bw2["value"]):
                bw2 = b
        res_ws.append(bw2["value"] if bw2 else None)
        if bw2 is not None:
            prev_W = bw2["W"]

    print(f"seed {seed} ({K},{M}) κ={kappa}:")
    for dbm, a, b in zip(P_DBM, res_no_ws, res_ws):
        print(f"  P={dbm}: SDMA no-warm={a:.1f}  with-warm={b:.1f}  diff={b-a:+.1f}")


if __name__ == "__main__":
    for seed in [3000, 3001]:
        run_one(seed, 8, 4, 0.25, 50e6)
    run_one(3000, 4, 8, 0.25, 50e6)
