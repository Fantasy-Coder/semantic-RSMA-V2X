"""User-count sweep experiments for the RSMA semantic-rate model."""

from __future__ import annotations
import argparse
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
K_VALUES = [2, 4, 6, 8, 10, 12]
M_FIXED = 4


def _run_lineage(h, rho0, W0, scheme, p, K, M, kappa, s_bar):
    """Run one alternating greedy-rho and scheme-B SCA trajectory."""
    rho = np.asarray(rho0, dtype=float).copy()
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
            best = {"value": val}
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


def _run_seed(K, M, seed, kappa, s_bar):
    """Run all starts for one user-count task."""
    eta = 0.6
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(
        SystemParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0).load(
            np.array([0.25])
        )[0]
    )
    p0 = float(eta / (K * f_min))
    p = SystemParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = SemanticEnvironment(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = beamforming.make_channel(
        g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M
    )
    out = {}
    for scheme in ("sdma", "rsma"):
        cands = []
        for r0 in [0.25, 0.55]:
            rho0 = np.full(K, float(r0))
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
            if scheme == "rsma":
                starts = []
                for rc in PC_INITS:
                    starts.append(
                        beamforming.mrt_realized(
                            g0, h, rho0, rho_c=float(rc), params=p
                        )["W"]
                    )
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
    return {
        "K": K,
        "M": M,
        "seed": seed,
        "kappa": kappa,
        "s_bar": s_bar,
        "rsma": out["rsma"],
        "sdma": out["sdma"],
    }


K_PROFILES = {
    "base": [(K, 0.0, 0.0) for K in (2, 4, 6, 8, 10, 12)]
    + [(K, 0.5, 50e6) for K in (2, 4, 6, 8, 10, 12)],
    "fine": [(K, 0.0, 0.0) for K in (3, 5, 7)]
    + [(K, 0.5, 50e6) for K in (3, 5, 7)]
    + [(K, 0.25, 50e6) for K in (2, 3, 4, 5, 6, 7, 8, 10, 12)],
    "kappa01": [(K, 0.1, 50e6) for K in (2, 3, 4, 5, 6, 7, 8, 10, 12)],
}


def main():
    """Run one named K-sweep batch."""
    ap = argparse.ArgumentParser(description="User-count sweep experiments.")
    ap.add_argument("--profile", choices=sorted(K_PROFILES), default="base")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--out", default=None, help="Output JSON path (relative to code/ or absolute)."
    )
    args = ap.parse_args()
    cells = K_PROFILES[args.profile]
    seeds = list(range(3000, 3024))
    tasks = [(K, M_FIXED, seed, kap, sb) for K, kap, sb in cells for seed in seeds]
    rel_out = args.out or os.path.join(
        "results", "reruns", f"k_sweep_{args.profile}.json"
    )
    out_path = rel_out if os.path.isabs(rel_out) else os.path.join(CODE, rel_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"[k-sweep] profile={args.profile} tasks={len(tasks)}", flush=True)
    t0 = time.time()
    results = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run_seed, *t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 24 == 0 or i == len(tasks):
                    print(
                        f"  progress {i}/{len(tasks)} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
    else:
        for i, t in enumerate(tasks, 1):
            results.append(_run_seed(*t))
            if i % 24 == 0 or i == len(tasks):
                print(
                    f"  progress {i}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True
                )
    results.sort(key=lambda r: (r["K"], r["kappa"], r["seed"]))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "M": M_FIXED,
                    "seeds": seeds,
                    "eta": 0.6,
                    "profile": args.profile,
                    "cells": [[K, kap, sb] for K, kap, sb in cells],
                },
                "elapsed_s": time.time() - t0,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print(f"[k-sweep] DONE {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
