"""Shared experiment constants and multi-start helpers for SCA experiments."""

from __future__ import annotations

import numpy as np

from . import alternating
from . import beamforming
from . import sca_solver

PG_C = (1.0, 0.70, 0.40, 0.25)
PG_A = (-3.333333, -0.7, -0.8)
RHO_U = 0.25
PC_INITS = (0.01, 0.20, 0.40)
RZF_REG = 1e-2
SCA_KW = dict(
    max_iter=600,
    tol=1e-4,
    patience=2,
    margin_bps=1000.0,
    cmin_margin_bps=200.0,
    solver_tol=1e-6,
)
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
ETA_LIST = (0.30, 0.60)
NS = 24
SEED_BASE = 3000
E_ROUNDS = 4


def _stats(vals):
    """Return basic sample statistics ignoring non-finite values."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def _boot_ci(vals, n_boot=2000, seed=42):
    """Return a percentile bootstrap 95% confidence interval."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _rzf_priv(h, Ptx, reg=RZF_REG):
    """Return equal-power regularized zero-forcing private beams."""
    H = np.asarray(h, dtype=complex)
    k = H.shape[0]
    G = H @ H.conj().T + reg * np.trace(H @ H.conj().T).real / k * np.eye(k)
    V = H.conj().T @ np.linalg.inv(G)
    W = V.T
    W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-30)
    return W * np.sqrt(Ptx / k)


def _rzf_rsma_W0_k(g0, h, rho, rho_c, p):
    """Build an RZF-private plus MRT-common starting beamformer for any K."""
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
        ev = beamforming.evaluate_W(g0, h, W, rho, p)
        if (
            best is None
            or (ev["feasible"] and not best["feasible"])
            or (ev["feasible"] == best["feasible"] and ev["sum_c"] > best["sum_c"])
        ):
            best = ev
    return best


def _random_W(h, Ptx, seed):
    """Return a random beamforming matrix scaled to the transmit power."""
    rng = np.random.default_rng(seed)
    z = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(
        2.0
    )
    return z * np.sqrt(Ptx / max(float(np.sum(np.abs(z) ** 2)), 1e-30))


def _run_lineage(h, rho0, W0, scheme, p, K, M):
    """Run one alternating greedy-rho and SCA trajectory; return best, stop reason, count."""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    n_sca = 0
    stop = "max_rounds"
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = sca_solver.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = sca_solver.sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        else:
            prob = sca_solver.SDMASCAProblem(K, M, p.B_hz, 1.0)
            o = sca_solver.sdma_sca_solve(
                h, rho, params=p, problem=prob, W0=W, **SCA_KW
            )
        n_sca += 1
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {
                "value": val,
                "rho": rho.copy(),
                "conv": bool(o.get("converged")),
                "n_iter": int(o.get("n_iter", 0)),
                "round": r,
                "pcf": float(o.get("p_c", 0.0))
                / max(float(o.get("tx_power", 1e-30)), 1e-30),
            }
        if r == E_ROUNDS:
            break
        a = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        alg1 = alternating.alg1_rho(
            a, np.asarray(o["r_p"], dtype=float), float(o["tx_power"]), params=p
        )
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
    """Return the candidate with the largest value."""
    b = None
    for x in cands:
        if x is None:
            continue
        if b is None or x["value"] > b["value"]:
            b = x
    return b
