"""Scheme B extension: semantic source decomposition with shared-content reservation and computation sharing."""

from __future__ import annotations
import time
import numpy as np
from .model import SystemParams
from .sca_solver import (
    RSMASCAProblem,
    evaluate_rsma,
    sca_solve,
    _floors,
    _project_power,
    _mrt_rsma_W,
    _resolve_params,
)


def pcomp_b(params: SystemParams, rho, kappa: float, rho_c: float) -> float:
    """Return computation power under the semantic sharing fraction kappa."""
    rho = np.asarray(rho, dtype=float).reshape(-1)
    fc = float(params.load(np.array([rho_c]))[0])
    return float(
        params.p0 * (kappa * fc + (1.0 - kappa) * float(np.sum(params.load(rho))))
    )


def u_sh_b(kappa: float, s_bar: float) -> float:
    """Return the shared semantic rate per user in bps."""
    return float(kappa) * float(s_bar)


def rc0_b(kappa: float, s_bar: float, rho_c: float) -> float:
    """Return the common-stream rate reserved for shared content."""
    return float(kappa) * float(s_bar) * float(rho_c)


def optimal_a_b(rho, r_p, r0c, u_sh, rc0, kappa, c_min):
    """Allocate common-stream private rates under the kappa reservation."""
    rho = np.asarray(rho, dtype=float)
    r_p = np.asarray(r_p, dtype=float)
    # The common stream must first reserve rc0 for shared content.
    budget = float(r0c) - float(rc0)
    a_lo = np.maximum(0.0, (c_min - u_sh) * rho - r_p)
    if float(np.sum(a_lo)) > budget + 1e-06:
        return None
    a = a_lo.copy()
    k_best = int(np.argmax(1.0 / rho))
    a[k_best] += budget - float(np.sum(a_lo))
    return a


def evaluate_rsma_b(
    h,
    W,
    rho,
    params: SystemParams | None = None,
    kappa: float = 0.0,
    s_bar: float = 0.0,
    rho_c: float = 0.25,
    sigma2: float = 1.0,
    pcomp_override: float | None = None,
) -> dict:
    """Evaluate RSMA sum rate and feasibility under scheme B."""
    p = params or SystemParams()
    kappa = float(kappa)
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    if kappa == 0.0:
        return evaluate_rsma(h, W, rho, p, sigma2)
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    r_c = p.B_hz * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + sig2))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = p.B_hz * np.log2(1.0 + diag / (int_p + sig2))
    r_0c = float(np.min(r_c))
    a = optimal_a_b(rho, r_p, r_0c, u_sh, rc0, kappa, p.c_min)
    a_feasible = a is not None
    if not a_feasible:
        a = np.maximum(0.0, (p.c_min - u_sh) * rho - r_p)
    c = u_sh + (a + r_p) / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = (
        pcomp_override if pcomp_override is not None else pcomp_b(p, rho, kappa, rho_c)
    )
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-09)
    c_min_ok = bool(np.all(c >= p.c_min - 0.001))
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1000000.0,
        "W": W,
        "p": p_vec,
        "p_c": float(p_vec[0]),
        "p_k": p_vec[1:].copy(),
        "rho": rho.copy(),
        "r_c": r_c,
        "r_p": r_p,
        "r_0c": r_0c,
        "a": a,
        "c": c,
        "u_sh": u_sh,
        "rc0": rc0,
        "kappa": kappa,
        "a_feasible": bool(a_feasible),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": tx_power,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": bool(a_feasible and c_min_ok and power_ok),
        "sigma2": sig2,
        "method": "rsma_sca_b_fixed_eval",
    }


def sca_solve_b(
    h,
    rho,
    kappa: float,
    s_bar: float,
    rho_c: float = 0.25,
    *,
    params: SystemParams | None = None,
    W0=None,
    rho_c_init: float = 0.2,
    max_iter: int = 600,
    tol: float = 0.0001,
    patience: int = 2,
    margin_bps: float = 1000.0,
    cmin_margin_bps: float = 200.0,
    solver_tol: float = 1e-06,
    solver: str = "CLARABEL",
    problem: RSMASCAProblem | None = None,
    verbose: bool = False,
    sigma2: float = 1.0,
) -> dict:
    """Solve the scheme-B SCA problem for a fixed rho vector."""
    # Scheme B reduces exactly to the baseline solver when kappa is zero.
    # Scheme B is constructed to reduce exactly to the baseline solver at kappa=0.
    if float(kappa) == 0.0:
        return sca_solve(
            h,
            rho,
            params=params,
            W0=W0,
            rho_c_init=rho_c_init,
            max_iter=max_iter,
            tol=tol,
            patience=patience,
            margin_bps=margin_bps,
            cmin_margin_bps=cmin_margin_bps,
            solver_tol=solver_tol,
            solver=solver,
            problem=problem,
            sigma2=sigma2,
        )
    t_start = time.time()
    p = _resolve_params(params, None, None, None)
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    Pcomp_ = pcomp_b(p, rho, kappa, rho_c)
    Ptx = max(p.P_max - Pcomp_, 1e-09)
    # Shared semantic content relaxes the private QoS floor and reserves common-stream rate.
    cmin_mbps_eff = max(0.0, float(p.c_min) - u_sh) / 1000000.0
    margin_mbps_eff = margin_bps / 1000000.0 + rc0 / 1000000.0
    if problem is None:
        problem = RSMASCAProblem(K, M, p.B_hz, sigma2)
    assert problem.K == K and problem.M == M
    if W0 is None:
        W, mr0 = _mrt_rsma_W(h, rho, p, Ptx, rho_c_init)
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mr0 = None
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0[:, 1:].sum(axis=1) - np.diag(S0[:, 1:]) + float(sigma2)
    beta = S0[:, 1:].sum(axis=1) + float(sigma2)
    gamma = _floors(np.diag(S0[:, 1:]) / alpha)
    delta = _floors(S0[:, 0] / beta)
    ev0 = evaluate_rsma_b(h, W, rho, p, kappa, s_bar, rho_c, sigma2)
    best = dict(ev0)
    best_W = W.copy()
    converged = False
    small = 0
    prev_surr = None
    prev_exact = None
    n_iter = 0
    last_status = None
    for it in range(1, int(max_iter) + 1):
        problem.set_params(
            W,
            h,
            rho,
            Ptx,
            cmin_mbps_eff,
            alpha,
            beta,
            gamma,
            delta,
            margin_mbps=margin_mbps_eff,
            cmin_margin_mbps=cmin_margin_bps / 1000000.0,
        )
        status, err, wall = problem.solve(solver=solver, solver_tol=solver_tol)
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        Wnew, _ = _project_power(sol["W"], Ptx)
        ev = evaluate_rsma_b(h, Wnew, rho, p, kappa, s_bar, rho_c, sigma2)
        n_iter = it
        if verbose:
            print(
                f"[sca-b] it {it:2d} exact={ev['sum_c_mbps']:8.2f} feas={ev['feasible']} pcf={ev['p_c'] / max(ev['tx_power'], 1e-30):.3f}",
                flush=True,
            )
        if ev["feasible"] and (
            not best["feasible"] or ev["sum_c_mbps"] > best["sum_c_mbps"]
        ):
            best = dict(ev)
            best_W = Wnew.copy()
        W = Wnew
        alpha, beta, gamma, delta = (
            sol["alpha"],
            sol["beta"],
            sol["gamma"],
            sol["delta"],
        )
        surr = (
            float(problem.prob.value)
            if problem.prob.value is not None
            else float("nan")
        )
        if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            small = small + 1 if rel_s < tol and rel_e < tol else 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = (surr, ev["sum_c_mbps"])
    final_eval = evaluate_rsma_b(h, best_W, rho, p, kappa, s_bar, rho_c, sigma2)
    out = dict(final_eval)
    out.update(
        {
            "method": "rsma_sca_b_fixed",
            "n_iter": int(n_iter),
            "converged": bool(converged),
            "solver": solver,
            "solver_tol": float(solver_tol),
            "Pcomp_w": float(Pcomp_),
            "Ptx_w": float(Ptx),
            "kappa": float(kappa),
            "s_bar": float(s_bar),
            "rho_c": float(rho_c),
            "sigma2": float(sigma2),
            "W_sca": best_W,
            "mrt_init": mr0,
            "last_status": last_status,
            "time_s": float(time.time() - t_start),
        }
    )
    return out
