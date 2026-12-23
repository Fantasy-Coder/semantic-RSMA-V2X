"""Reference baselines: SDMA, NOMA, and non-semantic RSMA evaluators and policies."""

from __future__ import annotations
import os
import sys
import numpy as np

_SCRIPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
N_PASS = 2
NONSEM_PC_GRID = (0.1, 0.2, 0.3, 0.4)
_CMIN_TOL = 1e-06
_POWER_TOL = 1e-06
_PC_EPS = 0.0001


def _candidate(p, rho, p_c_frac, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp):
    """Build a baseline candidate in the common solution format."""
    rho = np.asarray(rho, dtype=float)
    a = np.asarray(a, dtype=float)
    p_k = np.asarray(p_k, dtype=float)
    c = p.semantic_rate(a, r_p, rho)
    power = float(p_c + np.sum(p_k) + p_comp)
    feasible = bool(feasible and power <= p.P_max + _POWER_TOL)
    min_ratio = float(np.min(c) / max(p.c_min, 1e-12))
    return {
        "a": a,
        "rho": rho,
        "p_c_frac": float(p_c_frac),
        "p_c": float(p_c),
        "p_k": p_k,
        "p_comp": float(p_comp),
        "r_c": np.asarray(r_c, dtype=float),
        "r_p": np.asarray(r_p, dtype=float),
        "r_0c": float(r_0c),
        "c": c,
        "sum_c": float(np.sum(c)),
        "power": power,
        "feasible": feasible,
        "min_ratio": min_ratio,
        "c_min_ok": bool(np.all(c >= p.c_min - 1e-06)),
    }


def _better(cand, best) -> bool:
    """Compare candidates by feasibility, sum rate, and minimum-rate violation."""
    if best is None:
        return True
    if cand["feasible"] != best["feasible"]:
        return cand["feasible"]
    if cand["feasible"]:
        return cand["sum_c"] > best["sum_c"]
    if cand["min_ratio"] != best["min_ratio"]:
        return cand["min_ratio"] > best["min_ratio"]
    return cand["sum_c"] > best["sum_c"]


def _coord_search(g, pack_fn, grid=RHO_GRID, n_pass=N_PASS):
    """Run a two-pass coordinate search over per-user compression ratios."""
    g = np.asarray(g, dtype=float)
    K = len(g)
    best = None
    for r in grid:
        cand = pack_fn(g, np.full(K, float(r)))
        if _better(cand, best):
            best = cand
    if best is None:
        raise RuntimeError("empty rho grid")
    rho = best["rho"].copy()
    for _ in range(n_pass):
        for k in range(K):
            for r in grid:
                trial = rho.copy()
                trial[k] = float(r)
                cand = pack_fn(g, trial)
                if _better(cand, best):
                    best = cand
                    rho = best["rho"].copy()
    return best


def sdma_pack(p, g, rho):
    """Evaluate an equal-power SDMA solution without a common stream."""
    g = np.asarray(g, dtype=float)
    rho = np.asarray(rho, dtype=float)
    K = len(g)
    p_comp = p.p0 * float(np.sum(p.load(rho)))
    p_tx = max(p.P_max - p_comp, 1e-09)
    p_c = 0.0
    p_k = np.full(K, p_tx / K)
    r_c, r_p, r_0c = p.rsma_rates(g, 0.0, p_k)
    a = np.zeros(K)
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    feasible = bool(float(np.sum(a_lo)) <= _CMIN_TOL)
    return _candidate(p, rho, 0.0, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp)


def solve_sdma(p, gamma0, grid=RHO_GRID, n_pass=N_PASS):
    """Return the best SDMA baseline over the coordinate search."""
    g = np.asarray(gamma0, dtype=float)
    return _coord_search(
        g, lambda gg, rr: sdma_pack(p, gg, rr), grid=grid, n_pass=n_pass
    )


def _waterfill_equalize(r_p, r_0c):
    """Raise per-user semantic rates equally within the common-rate budget."""
    r = np.asarray(r_p, dtype=float)
    K = len(r)
    order = np.argsort(r)
    rs = r[order]
    a = np.zeros(K)
    cum = 0.0
    m = 0
    t = 0.0
    for m in range(1, K + 1):
        cum += float(rs[m - 1])
        t = (r_0c + cum) / m
        if m == K or t <= float(rs[m]):
            break
    a[order[:m]] = np.maximum(0.0, t - rs[:m])
    return a


def noma_pack(p, g, rho):
    """Evaluate a NOMA solution with a single common stream."""
    g = np.asarray(g, dtype=float)
    rho = np.asarray(rho, dtype=float)
    K = len(g)
    p_comp = p.p0 * float(np.sum(p.load(rho)))
    p_tx = max(p.P_max - p_comp, 1e-09)
    p_c = float(p_tx)
    p_k = np.zeros(K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    power_probe = float(p_c + np.sum(p_k) + p_comp)
    if float(np.sum(a_lo)) <= r_0c + _CMIN_TOL and power_probe <= p.P_max + _POWER_TOL:
        a = p.optimal_a(rho, r_p, r_0c)
        if a is None:
            a = _waterfill_equalize(r_p, r_0c)
        feasible = True
    else:
        s = float(np.sum(rho))
        a = r_0c * rho / max(s, 1e-12) if s > 0 else np.zeros(K)
        feasible = False
    return _candidate(p, rho, 1.0, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp)


def solve_noma(p, gamma0, grid=RHO_GRID, n_pass=N_PASS):
    """Return the best NOMA baseline over the coordinate search."""
    g = np.asarray(gamma0, dtype=float)
    return _coord_search(
        g, lambda gg, rr: noma_pack(p, gg, rr), grid=grid, n_pass=n_pass
    )


def nonsemantic_pack(p, g, p_c_frac):
    """Evaluate a non-semantic RSMA solution with rho=1 and no computation power."""
    g = np.asarray(g, dtype=float)
    K = len(g)
    rho = np.ones(K)
    p_tx = float(p.P_max)
    p_c = float(p_c_frac) * p_tx
    p_k = np.full(K, (p_tx - p_c) / K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)
    a_lo = np.maximum(0.0, p.c_min - r_p)
    power_probe = float(p_c + np.sum(p_k))
    s_lo = float(np.sum(a_lo))
    if s_lo <= r_0c + _CMIN_TOL and power_probe <= p.P_max + _POWER_TOL:
        a = a_lo.copy()
        a += (r_0c - s_lo) / K
        feasible = True
    else:
        a = _waterfill_equalize(r_p, r_0c)
        feasible = False
    return _candidate(p, rho, p_c_frac, p_c, p_k, r_c, r_p, r_0c, a, feasible, 0.0)


def solve_nonsemantic(p, gamma0, pc_grid=NONSEM_PC_GRID):
    """Return the best non-semantic RSMA baseline over the common-power grid."""
    g = np.asarray(gamma0, dtype=float)
    best = None
    for frac in pc_grid:
        cand = nonsemantic_pack(p, g, float(frac))
        if _better(cand, best):
            best = cand
    if best is None:
        raise RuntimeError("empty p_c grid")
    return best


__all__ = [
    "RHO_GRID",
    "NONSEM_PC_GRID",
    "sdma_pack",
    "noma_pack",
    "nonsemantic_pack",
    "solve_sdma",
    "solve_noma",
    "solve_nonsemantic",
    "PSComSDMAPolicy",
    "PSComNOMAPolicy",
    "NonSemanticRSMAPolicy",
    "_encode_solver_action",
]
