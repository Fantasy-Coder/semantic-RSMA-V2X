"""Transmit-power sweep with warm-started multi-start SCA."""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
from src import load_config
from src.model import SystemParams
from src.environment import SemanticEnvironment
from src import beamforming as beamforming
from src import sca_solver as sca_solver
from src import alternating as alternating
from src import semantic_solver as semantic_solver
from src.solver_common import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W
from src.solver_common import (
    _rzf_rsma_W0_k,
    SCA_KW,
    E_ROUNDS,
    _run_lineage,
    _best_of,
    _stats,
)

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5000000.0
H_SEED_BASE = 20261220
RAND_BASE = 20261222
SCA_KW_B = dict(
    max_iter=600,
    tol=0.0001,
    patience=2,
    margin_bps=1000.0,
    cmin_margin_bps=200.0,
    solver_tol=1e-06,
)
P_MAX_DBM = [20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5, 40]
P_MAX_LIN = [10 ** (db / 10) / 1000 for db in P_MAX_DBM]


def _lineage(h, rho, W0, scheme, p, K, M, kappa, s_bar):
    """Run one alternating trajectory and return the best beamformer and rho for warm start."""
    rho = np.asarray(rho, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = sca_solver.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = semantic_solver.sca_solve_b(
                h, rho, kappa, s_bar, 0.25, params=p, W0=W, problem=prob, **SCA_KW_B
            )
        else:
            p_s = SystemParams(
                p0=p.p0,
                C=p.C,
                A=p.A,
                rho_min=p.rho_min,
                c_min=max(C_MIN, kappa * s_bar),
                M=p.M,
                P_max=p.P_max,
            )
            prob = sca_solver.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = sca_solver.sdma_sca_solve(
                h, rho, params=p_s, problem=prob, W0=W, **SCA_KW
            )
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val, "W": np.asarray(o["W"]).copy(), "rho": rho.copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        alg1 = alternating.alg1_rho(
            a_in, np.asarray(o["r_p"], dtype=float), float(o["tx_power"]), params=p
        )
        if not alg1["feasible"]:
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if np.allclose(rho_new, rho, atol=1e-06):
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best


def _worker_one_seed(task):
    """Evaluate all power points and both schemes for one seed."""
    seed, K, M, kappa, s_bar = task
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    f_min_base = float(
        SystemParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0).load(
            np.array([0.25])
        )[0]
    )
    p0_base = float(0.6 / (K * f_min_base))
    p_base = SystemParams(
        p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0
    )
    env = SemanticEnvironment(cfg, seed=seed)
    env.p = p_base
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = beamforming.make_channel(
        g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M
    )
    scheme = "rsma"
    results = {"rsma": [], "sdma": []}
    prev_W, prev_rho = (None, None)
    for p_max_w, p_max_dbm in zip(P_MAX_LIN, P_MAX_DBM):
        f_min = float(
            SystemParams(
                C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w
            ).load(np.array([0.25]))[0]
        )
        p0 = float(0.6 / (K * f_min)) * p_max_w
        p = SystemParams(
            p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w
        )
        rho_init = prev_rho if prev_rho is not None else np.full(K, 0.25)
        starts = []
        for rc in PC_INITS:
            starts.append(
                beamforming.mrt_realized(
                    g0, h, np.full(K, 0.25), rho_c=float(rc), params=p
                )["W"]
            )
        for rc in PC_INITS:
            starts.append(_rzf_rsma_W0_k(g0, h, np.full(K, 0.25), float(rc), p)["W"])
        if prev_W is not None:
            starts.append(prev_W)
        if prev_rho is not None and (not np.allclose(prev_rho, 0.25)):
            for rc in PC_INITS[:2]:
                starts.append(
                    beamforming.mrt_realized(
                        g0, h, np.full(K, 0.25), rho_c=float(rc), params=p
                    )["W"]
                )
        best = None
        for W0 in starts:
            b = _lineage(h, rho_init, W0, "rsma", p, K, M, kappa, s_bar)
            if b is not None and (best is None or b["value"] > best["value"]):
                best = b
        if best is not None:
            prev_W, prev_rho = (best["W"], best["rho"])
        results["rsma"].append(
            {
                "p_max_dbm": p_max_dbm,
                "p_max_w": p_max_w,
                "value": best["value"] if best else None,
            }
        )
    for p_max_w, p_max_dbm in zip(P_MAX_LIN, P_MAX_DBM):
        f_min = float(
            SystemParams(
                C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w
            ).load(np.array([0.25]))[0]
        )
        p0 = float(0.6 / (K * f_min)) * p_max_w
        p = SystemParams(
            p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w
        )
        Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(np.full(K, 0.25))))
        starts = [None, _rzf_priv(h, Ptx0)]
        for j in range(2, 6):
            starts.append(_random_W(h, Ptx0, RAND_BASE + seed * 1000 + j))
        best = None
        for W0 in starts:
            b = _lineage(h, np.full(K, 0.25), W0, "sdma", p, K, M, kappa, s_bar)
            if b is not None and (best is None or b["value"] > best["value"]):
                best = b
        results["sdma"].append(
            {
                "p_max_dbm": p_max_dbm,
                "p_max_w": p_max_w,
                "value": best["value"] if best else None,
            }
        )
    return {
        "seed": seed,
        "K": K,
        "M": M,
        "kappa": kappa,
        "s_bar": s_bar,
        "rsma": results["rsma"],
        "sdma": results["sdma"],
    }


def main():
    """Run the 9-point transmit-power sweep with 24 seeds."""
    ap = argparse.ArgumentParser(description="Transmit-power sweep experiments.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--out", default=None, help="Output JSON path (relative to code/ or absolute)."
    )
    args = ap.parse_args()
    arms = [(8, 4), (4, 8)]
    kappas_sbars = [(0.25, 50e6), (0.0, 0.0)]
    seeds = list(range(3000, 3024))
    tasks = [
        (seed, K, M, kap, sb)
        for K, M in arms
        for kap, sb in kappas_sbars
        for seed in seeds
    ]
    rel_out = args.out or os.path.join("results", "reruns", "pmax_dense.json")
    out_path = rel_out if os.path.isabs(rel_out) else os.path.join(CODE, rel_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(
        f"[pmax] {len(tasks)} tasks (each runs 9 power points x 2 schemes)", flush=True
    )
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_worker_one_seed, t) for t in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if done % 24 == 0 or done == len(tasks):
                print(
                    f"  progress {done}/{len(tasks)} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    results.sort(key=lambda r: (r["K"], r["M"], r["kappa"], r["seed"]))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "P_MAX_DBM": P_MAX_DBM,
                    "P_MAX_LIN": P_MAX_LIN,
                    "kappas_sbars": [list(ks) for ks in kappas_sbars],
                    "seeds": seeds,
                    "eta": 0.6,
                },
                "elapsed_s": time.time() - t0,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print(f"[pmax] DONE {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
