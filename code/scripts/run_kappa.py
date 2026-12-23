"""Semantic source-decomposition experiments over kappa: single runs and 24-seed batches."""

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
from src import load_config
from src.model import SystemParams
from src.environment import SemanticEnvironment
from src import beamforming as beamforming
from src import sca_solver as sca_solver
from src import alternating as alternating
from src import semantic_solver as semantic_solver
from src import accuracy as accuracy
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


def _run_lineage_b(h, rho0, W0, scheme, p, K, M, kappa, s_bar, acc_min=None):
    """Run one alternating greedy-rho and scheme-B SCA trajectory."""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    stop = "max_rounds"
    lo = None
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
            )
            prob = sca_solver.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = sca_solver.sdma_sca_solve(
                h, rho, params=p_s, problem=prob, W0=W, **SCA_KW
            )
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        ok_floor = True
        if acc_min is not None and feas:
            r_p_arr = np.asarray(o["r_p"], dtype=float)
            a_arr = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
            lo, n_viol, g_db = accuracy.floors_for(
                h, o["W"], r_p_arr, a_arr, acc_min, rho_min=0.25
            )
            ok_floor = bool(np.all(rho >= lo - 1e-09))
        if feas and ok_floor and (best is None or val > best["value"]):
            best = {
                "value": val,
                "rho": rho.copy(),
                "conv": bool(o.get("converged")),
                "n_iter": int(o.get("n_iter", 0)),
                "round": r,
                "pcf": float(o.get("p_c", 0.0))
                / max(float(o.get("tx_power", 1e-30)), 1e-30),
                "W": np.asarray(o["W"]).copy(),
            }
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        p_alg = SystemParams(
            p0=p.p0 * (1.0 - kappa),
            C=p.C,
            A=p.A,
            rho_min=p.rho_min,
            c_min=p.c_min,
            M=p.M,
        )
        fc = float(p.load(np.array([0.25]))[0])
        tx_adj = float(o["tx_power"]) + p.p0 * kappa * fc
        alg1 = alternating.alg1_rho(
            a_in, np.asarray(o["r_p"], dtype=float), tx_adj, params=p_alg
        )
        if not alg1["feasible"]:
            if acc_min is not None and lo is not None:
                rho_lift = np.clip(rho, lo, 1.0)
                if not np.allclose(rho_lift, rho, atol=1e-06):
                    rho = rho_lift
                    if o.get("W") is not None:
                        W = np.asarray(o["W"], dtype=complex).copy()
                    stop = "alg1_lift"
                    continue
            stop = "alg1_infeasible"
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if acc_min is not None and lo is not None:
            rho_new = np.clip(rho_new, lo, 1.0)
        if np.allclose(rho_new, rho, atol=1e-06):
            stop = "rho_fixed"
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return (best, stop)


def _run_seed(task, acc_min=None):
    """Run all starts for one (K, M, eta, seed, kappa, s_bar) task."""
    K, M, eta, seed, kappa, s_bar = task[:6]
    mode = task[6] if len(task) > 6 else "joint"
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(
        SystemParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M).load(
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
    rho0_list = [0.25, 0.55]
    out = {}
    for scheme in ("sdma", "rsma"):
        solve_kappa = 0.0 if mode == "twostage" and scheme == "rsma" else kappa
        cands = []
        for r0 in rho0_list:
            rho0 = np.full(K, float(r0))
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
            if scheme == "rsma":
                starts = []
                for rc in PC_INITS:
                    starts.append(
                        (
                            "mrt",
                            beamforming.mrt_realized(
                                g0, h, rho0, rho_c=float(rc), params=p
                            )["W"],
                        )
                    )
                for rc in PC_INITS:
                    starts.append(
                        ("rzf", _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"])
                    )
            else:
                starts = [("mrt", None), ("rzf", _rzf_priv(h, Ptx0))]
                for j in range(2, 6):
                    starts.append(
                        (f"rand{j}", _random_W(h, Ptx0, RAND_BASE + seed * 1000 + j))
                    )
            for kind, W0 in starts:
                b, stop = _run_lineage_b(
                    h, rho0, W0, scheme, p, K, M, solve_kappa, s_bar, acc_min=acc_min
                )
                if (
                    b is not None
                    and mode == "twostage"
                    and (scheme == "rsma")
                    and (kappa > 0)
                ):
                    evb = semantic_solver.evaluate_rsma_b(
                        h, b["W"], b["rho"], p, kappa, s_bar, 0.25
                    )
                    if not evb["feasible"]:
                        b = None
                    else:
                        b = {
                            "value": float(evb["sum_c_mbps"]),
                            "rho": np.asarray(b["rho"]).copy(),
                            "conv": b["conv"],
                            "n_iter": b["n_iter"],
                            "round": b["round"],
                            "pcf": float(evb["p_c"])
                            / max(float(evb["tx_power"]), 1e-30),
                            "W": b["W"],
                        }
                if b is not None:
                    b["kind"] = kind
                    b["rho0"] = float(r0)
                    b["stop"] = stop
                cands.append(b)
        if scheme == "rsma" and out.get("sdma") is not None and (kappa == 0.0):
            cands.append(
                {
                    "value": out["sdma"]["value"],
                    "rho": np.asarray(out["sdma"]["rho"]).copy(),
                    "conv": out["sdma"]["conv"],
                    "n_iter": out["sdma"]["n_iter"],
                    "round": 0,
                    "pcf": 0.0,
                    "kind": "sdma-seed",
                    "rho0": -1.0,
                    "stop": out["sdma"]["stop"],
                }
            )
        ok = [c for c in cands if c is not None]
        out[scheme] = max(ok, key=lambda c: c["value"]) if ok else None
    return {
        "K": K,
        "M": M,
        "eta": eta,
        "seed": seed,
        "kappa": kappa,
        "s_bar": s_bar,
        "mode": mode,
        "rsma": out["rsma"],
        "sdma": out["sdma"],
    }


PROFILES = {
    "dense": {
        "grid": [
            (k, sb) for k in (0.1, 0.2, 0.3, 0.4, 0.6, 0.7) for sb in (50e6, 100e6)
        ],
        "arms": [(4, 8), (8, 4)],
        "seeds": list(range(3000, 3024)),
        "workers": 6,
    },
    "fine": {
        "grid": [(k, 50e6) for k in (0.025, 0.05, 0.15, 0.35, 0.45)],
        "arms": [(8, 4), (4, 8)],
        "seeds": list(range(3000, 3024)),
        "workers": 8,
    },
    "k025": {
        "grid": [(0.25, 50e6), (0.25, 100e6)],
        "arms": [(8, 4), (4, 8)],
        "seeds": list(range(3000, 3024)),
        "workers": 6,
    },
    "k050": {
        "grid": [(0.5, 50e6), (0.5, 100e6)],
        "arms": [(8, 4), (4, 8)],
        "seeds": list(range(3000, 3024)),
        "workers": 6,
    },
}


def _parse_grid(text):
    return [
        (float(item.split(":")[0]), float(item.split(":")[1]))
        for item in text.split(",")
    ]


def main():
    """Run a single-point experiment or a named 24-seed batch."""
    ap = argparse.ArgumentParser(description="Kappa sweep experiments for scheme B.")
    ap.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default=None,
        help="Named batch: dense (576 tasks), fine (240), k025 (96), or k050 (96).",
    )
    ap.add_argument(
        "--grid", default=None, help="Comma-separated kappa:s_bar pairs, e.g. 0.5:50e6."
    )
    ap.add_argument("--seeds", default="3000")
    ap.add_argument("--arms", default="8_4,4_8")
    ap.add_argument("--eta", type=float, default=0.6)
    ap.add_argument(
        "--verify-k0", action="store_true", help="Also evaluate kappa=0 tasks."
    )
    ap.add_argument("--mode", default="joint", choices=["joint", "twostage"])
    ap.add_argument(
        "--acc-min", type=float, default=None, help="Optional per-user accuracy floor."
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--out", default=None, help="Output JSON path (relative to code/ or absolute)."
    )
    args = ap.parse_args()

    if args.profile:
        prof = PROFILES[args.profile]
        grid, arms, seeds = prof["grid"], prof["arms"], prof["seeds"]
        workers = args.workers if args.workers > 1 else prof["workers"]
    else:
        if not args.grid:
            ap.error("--grid is required unless --profile is given")
        grid = _parse_grid(args.grid)
        arms = [tuple(int(v) for v in item.split("_")) for item in args.arms.split(",")]
        seeds = [int(s) for s in args.seeds.split(",")]
        workers = args.workers
    rel_out = args.out or os.path.join(
        "results", "reruns", (args.profile or "kappa") + ".json"
    )
    out_path = rel_out if os.path.isabs(rel_out) else os.path.join(CODE, rel_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    baseline = {}
    base_path = os.path.join(CODE, "results", "baseline.json")
    if os.path.exists(base_path):
        with open(base_path, encoding="utf-8") as f:
            for r in json.load(f)["rows"]:
                baseline[
                    (
                        int(r["K"]),
                        int(r["M"]),
                        round(float(r["eta_max"]), 2),
                        int(r["seed"]),
                    )
                ] = r

    tasks = []
    if args.verify_k0:
        tasks += [
            (K, M, args.eta, s, 0.0, 0.0, "joint") for K, M in arms for s in seeds
        ]
    tasks += [
        (K, M, args.eta, s, kap, sb, args.mode)
        for K, M in arms
        for kap, sb in grid
        for s in seeds
    ]
    print(f"[kappa] {len(tasks)} tasks, workers={workers}", flush=True)
    t0 = time.time()
    results = []
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_run_seed, t, args.acc_min): i for i, t in enumerate(tasks)
            }
            for done, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if done % 24 == 0 or done == len(tasks):
                    print(
                        f"  progress {done}/{len(tasks)} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
    else:
        for i, task in enumerate(tasks, 1):
            res = _run_seed(task, acc_min=args.acc_min)
            results.append(res)
            rsma = res["rsma"]
            sdma = res["sdma"]
            r_txt = "infeasible" if rsma is None else f"{rsma['value']:.1f}"
            s_txt = "infeasible" if sdma is None else f"{sdma['value']:.1f}"
            print(
                f"[{i}/{len(tasks)}] K={res['K']} M={res['M']} kappa={res['kappa']:g} "
                f"s_bar={res['s_bar'] / 1e6:g}M seed={res['seed']} RSMA={r_txt} SDMA={s_txt}",
                flush=True,
            )
    key = lambda r: (r["K"], r["M"], float(r["kappa"]), r["s_bar"], r["seed"])
    results.sort(key=key)
    payload = {
        "config": {
            "eta": args.eta,
            "grid": grid,
            "seeds": seeds,
            "arms": [list(a) for a in arms],
            "verify_k0": bool(args.verify_k0),
            "mode": args.mode,
            "profile": args.profile,
        },
        "elapsed_s": time.time() - t0,
        "results": [
            dict(
                r,
                rsma=(
                    None
                    if r["rsma"] is None
                    else {k: v for k, v in r["rsma"].items() if k not in ("rho", "W")}
                ),
                sdma=(
                    None
                    if r["sdma"] is None
                    else {k: v for k, v in r["sdma"].items() if k not in ("rho", "W")}
                ),
                rsma_rho=(
                    None if r["rsma"] is None else np.asarray(r["rsma"]["rho"]).tolist()
                ),
            )
            for r in results
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"[kappa] DONE {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
