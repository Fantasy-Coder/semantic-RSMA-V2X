"""Successive convex approximation solvers for RSMA, SDMA, and NOMA beamforming and rate allocation."""

from __future__ import annotations
import time
import warnings
from dataclasses import replace
import numpy as np
import cvxpy as cp
from .model import SystemParams
from . import beamforming as beamforming

__all__ = [
    "channel_real",
    "evaluate_rsma",
    "evaluate_sdma",
    "evaluate_noma",
    "RSMASCAProblem",
    "SDMASCAProblem",
    "NOMASCAProblem",
    "sca_solve",
    "sdma_sca_solve",
    "noma_sca_solve",
    "mrt_sdma",
    "mrt_noma",
    "sca_solve_rho_coord",
]
LN2 = float(np.log(2.0))
_CMIN_TOL_BPS = 1e-06
_POWER_TOL = 1e-09


def channel_real(gamma0, rng=None, seed: int = 0, M: int = 4):
    """Generate the real-valued channel representation used by the SCA problem."""
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    if rng is None:
        rng = np.random.default_rng(int(seed))
    u = (
        rng.standard_normal((g.size, M)) + 1j * rng.standard_normal((g.size, M))
    ) / np.sqrt(2.0)
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    return np.sqrt(np.maximum(g, 0.0))[:, None] * u / np.maximum(norm, 1e-30)


def _resolve_params(params, B, Pmax, cmin):
    """Normalize problem parameters and power budgets."""
    base = params if params is not None else SystemParams()
    B_ = float(base.B_hz if B is None else B)
    Pmax_ = float(base.P_max if Pmax is None else Pmax)
    cmin_ = float(base.c_min if cmin is None else cmin)
    if (
        abs(B_ - base.B_hz) > 0
        or abs(Pmax_ - base.P_max) > 0
        or abs(cmin_ - base.c_min) > 0
    ):
        base = replace(base, B_hz=B_, P_max=Pmax_, c_min=cmin_)
    return base


def _ptx(params, rho, Pcomp):
    if Pcomp is None:
        Pcomp = params.p0 * float(np.sum(params.load(rho)))
    Ptx = float(params.P_max) - float(Pcomp)
    return (float(Pcomp), float(Ptx))


def _floors(x):
    return np.maximum(np.asarray(x, dtype=float), 1e-12)


def _project_power(W, Ptx):
    """Project beamformers onto the transmit power budget."""
    tx = float(np.sum(np.abs(W) ** 2))
    if tx > Ptx and tx <= Ptx * (1.0 + 0.0001):
        return (W * np.sqrt(Ptx / tx), True)
    return (W, False)


def evaluate_rsma(
    h, W, rho, params: SystemParams | None = None, sigma2: float = 1.0
) -> dict:
    """Evaluate RSMA rates and feasibility for a channel, beamformers, and rho."""
    p = params or SystemParams()
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    if W.shape != (K + 1, M):
        raise ValueError(f"W shape {W.shape} != {(K + 1, M)}")
    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    r_c = p.B_hz * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + sig2))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = p.B_hz * np.log2(1.0 + diag / (int_p + sig2))
    r_0c = float(np.min(r_c))
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    a = p.optimal_a(rho, r_p, r_0c)
    a_feasible = a is not None
    if not a_feasible:
        a = a_lo.copy()
    c = (a + r_p) / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + _POWER_TOL)
    c_min_ok = bool(np.all(c >= p.c_min - _CMIN_TOL_BPS))
    slack = r_0c - sum_alo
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
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(slack),
        "a_violation": float(max(0.0, -slack)),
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
        "method": "sca_exact_eval",
    }


def evaluate_sdma(
    h, W, rho, params: SystemParams | None = None, sigma2: float = 1.0
) -> dict:
    """Evaluate SDMA rates and feasibility."""
    p = params or SystemParams()
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    if W.shape != (K, M):
        raise ValueError(f"SDMA W shape {W.shape} != {(K, M)}")
    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    diag = np.diag(S).copy()
    int_p = S.sum(axis=1) - diag
    r_p = p.B_hz * np.log2(1.0 + diag / (int_p + sig2))
    r_c = np.zeros(K)
    r_0c = 0.0
    a = np.zeros(K)
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    c = r_p / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + _POWER_TOL)
    c_min_ok = bool(np.all(c >= p.c_min - _CMIN_TOL_BPS))
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1000000.0,
        "W": W,
        "p": p_vec,
        "p_c": 0.0,
        "p_k": p_vec.copy(),
        "rho": rho.copy(),
        "r_c": r_c,
        "r_p": r_p,
        "r_0c": r_0c,
        "a": a,
        "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(-sum_alo),
        "a_violation": sum_alo,
        "a_feasible": bool(sum_alo <= _CMIN_TOL_BPS),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": tx_power,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": bool(c_min_ok and power_ok),
        "sigma2": sig2,
        "method": "sdma_exact_eval",
    }


def evaluate_noma(
    h, w0, rho, params: SystemParams | None = None, sigma2: float = 1.0
) -> dict:
    """Evaluate NOMA rates and feasibility."""
    p = params or SystemParams()
    h = np.asarray(h, dtype=complex)
    w0 = np.asarray(w0, dtype=complex).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    if w0.size != M:
        raise ValueError(f"w0 size {w0.size} != {M}")
    A = h.conj() @ w0
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    r_c = p.B_hz * np.log2(1.0 + S / sig2)
    r_p = np.zeros(K)
    r_0c = float(np.min(r_c))
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    a = p.optimal_a(rho, r_p, r_0c)
    a_feasible = a is not None
    if not a_feasible:
        a = a_lo.copy()
    c = (a + r_p) / rho
    p_vec = np.concatenate([[float(np.sum(np.abs(w0) ** 2))], np.zeros(K)])
    tx_power = float(p_vec[0])
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + _POWER_TOL)
    c_min_ok = bool(np.all(c >= p.c_min - _CMIN_TOL_BPS))
    slack = r_0c - sum_alo
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1000000.0,
        "W": w0.reshape(1, M).copy(),
        "p": p_vec,
        "p_c": tx_power,
        "p_k": np.zeros(K),
        "rho": rho.copy(),
        "r_c": r_c,
        "r_p": r_p,
        "r_0c": r_0c,
        "a": a,
        "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(slack),
        "a_violation": float(max(0.0, -slack)),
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
        "method": "noma_exact_eval",
    }


class _BaseSCAProblem:
    """Shared lifecycle for cvxpy SCA problem wrappers."""

    def __init__(self):
        self.prob = None
        self.is_dcp = False
        self.is_dpp = False
        self._scales = None

    def _finish_build(self):
        self.is_dcp = bool(self.prob.is_dcp())
        self.is_dpp = bool(self.prob.is_dpp())
        if not self.is_dcp:
            raise AssertionError("(43) SCA model is not DCP -- check constraints")
        if not self.is_dpp:
            warnings.warn("(43) SCA model is DCP but not DPP; solve will be slower")

    def solve(
        self,
        solver: str = "CLARABEL",
        solver_tol: float = 1e-06,
        solver_opts: dict | None = None,
        retries: int = 3,
    ):
        """Solve the current convex approximation and return status and diagnostics."""
        opts0 = dict(solver_opts or {})
        opts0.setdefault("tol_gap_abs", float(solver_tol))
        opts0.setdefault("tol_gap_rel", float(solver_tol))
        opts0.setdefault("tol_feas", float(solver_tol))
        opts0.setdefault("max_iter", 200)
        attempts = [(True, opts0), (False, dict(opts0))]
        opts_loose = dict(opts0)
        opts_loose["tol_gap_abs"] = float(solver_tol) * 10.0
        opts_loose["tol_gap_rel"] = float(solver_tol) * 10.0
        opts_loose["tol_feas"] = float(solver_tol) * 10.0
        attempts.append((False, opts_loose))
        t0 = time.time()
        last = None
        for i, (warm, opts) in enumerate(attempts[: max(1, retries)]):
            try:
                self.prob.solve(solver=solver, warm_start=warm, **opts)
                st = self.prob.status
                if st in ("optimal", "optimal_inaccurate"):
                    return (st, None, time.time() - t0)
                last = f"status={st}"
                if st in (
                    "infeasible",
                    "infeasible_inaccurate",
                    "unbounded",
                    "unbounded_inaccurate",
                ):
                    return (st, last, time.time() - t0)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
        return (None, last, time.time() - t0)


class RSMASCAProblem(_BaseSCAProblem):
    """SCA problem for RSMA beamforming and rate allocation."""

    def __init__(
        self, K: int, M: int, B_hz: float, sigma2: float = 1.0, soc42: bool = False
    ):
        super().__init__()
        self.K, self.M = (int(K), int(M))
        self.Bm = float(B_hz) / 1000000.0
        self.sigma2 = float(sigma2)
        self.soc42 = bool(soc42)
        self._idx = [[i for i in range(1, K + 1) if i != k + 1] for k in range(K)]
        self._build()

    def _build(self):
        K, M = (self.K, self.M)
        P = cp.Parameter
        self.Hrp = P((K, M))
        self.Hip = P((K, M))
        self.Hrc = P((K, M))
        self.Hic = P((K, M))
        self.Hra = P((K, M))
        self.Hia = P((K, M))
        self.Hzr = P((K, M))
        self.Hzi = P((K, M))
        self.Hzur = P((K, M))
        self.Hzui = P((K, M))
        self.gamp = P(K, nonneg=True)
        self.bemp = P(K, nonneg=True)
        self.vsc = P(K)
        self.zsq = P(K, nonneg=True)
        self.sig_a = P(K, nonneg=True)
        self.sig_b = P(K, nonneg=True)
        self.inv_rho = P(K, nonneg=True)
        self.cminrho = P(K, nonneg=True)
        self.Ptx = P(nonneg=True)
        self.mar = P(nonneg=True)
        self.Wr = cp.Variable((K + 1, M))
        self.Wi = cp.Variable((K + 1, M))
        self.av = cp.Variable(K, nonneg=True)
        self.tv = cp.Variable(K)
        self.at = cp.Variable(K, nonneg=True)
        self.bt = cp.Variable(K, nonneg=True)
        self.gt = cp.Variable(K, nonneg=True)
        self.dt = cp.Variable(K, nonneg=True)
        Apr = self.Hrp @ self.Wr.T + self.Hip @ self.Wi.T
        Api = self.Hrp @ self.Wi.T - self.Hip @ self.Wr.T
        Acr = self.Hrc @ self.Wr.T + self.Hic @ self.Wi.T
        Aci = self.Hrc @ self.Wi.T - self.Hic @ self.Wr.T
        priv = cp.hstack(
            [
                cp.sum_squares(cp.hstack([Apr[k, self._idx[k]], Api[k, self._idx[k]]]))
                for k in range(K)
            ]
        )
        comm = cp.hstack(
            [cp.sum_squares(cp.hstack([Acr[k, 1:], Aci[k, 1:]])) for k in range(K)]
        )
        obj = cp.Maximize(cp.sum(cp.multiply(self.inv_rho, self.av + self.tv)))
        cons = [
            cp.sum_squares(self.Wr) + cp.sum_squares(self.Wi) <= self.Ptx,
            self.av + self.Bm / LN2 * cp.log(1 + cp.multiply(self.gamp, self.gt))
            >= self.cminrho,
            cp.sum(self.av) + self.mar
            <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.bemp, self.dt)),
            self.tv <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.gamp, self.gt)),
        ]
        cons += [priv + self.sig_a <= self.at]
        cons += [comm + self.sig_b <= self.bt]
        re37 = cp.sum(cp.multiply(self.Hra, self.Wr[1:]), axis=1) + cp.sum(
            cp.multiply(self.Hia, self.Wi[1:]), axis=1
        )
        cons += [re37 >= 0.5 * (self.at + self.gt)]
        lhs = 2 * (self.Hzr @ self.Wr[0] - self.Hzi @ self.Wi[0]) - self.zsq
        rhs = 0.25 * (
            cp.square(self.dt + self.bt)
            - 2 * cp.multiply(self.vsc, self.dt - self.bt)
            + cp.square(self.vsc)
        )
        cons += [rhs <= lhs]
        if self.soc42:
            a_soc = self.Hzur @ self.Wr[0] - self.Hzui @ self.Wi[0]
            beta_expr = cp.multiply(self.bemp, self.bt)
            delta_expr = cp.multiply(self.bemp, self.dt)
            cons += [
                a_soc >= 0,
                cp.norm(cp.hstack([2 * a_soc, beta_expr - delta_expr]), 2)
                <= beta_expr + delta_expr,
            ]
        self.prob = cp.Problem(obj, cons)
        self._finish_build()

    def set_params(
        self,
        W,
        h,
        rho,
        Ptx,
        cmin_mbps,
        alpha,
        beta,
        gamma,
        delta,
        margin_mbps=0.0,
        cmin_margin_mbps=0.0,
    ):
        h = np.asarray(h, dtype=complex)
        rho = np.asarray(rho, dtype=float).reshape(-1)
        al, be, ga, de = (_floors(alpha), _floors(beta), _floors(gamma), _floors(delta))
        self._scales = (al, be, ga, de)
        self._rho = rho.copy()
        A = h.conj() @ np.asarray(W, dtype=complex).T
        zz = A[:, 0]
        hp = h / np.sqrt(al)[:, None]
        hc = h / np.sqrt(be)[:, None]
        ha = h / np.sqrt(ga * al)[:, None]
        hz = (np.conj(zz) / be**2)[:, None] * h.conj()
        zabs = np.maximum(np.abs(zz), 1e-30)
        hzu = (np.conj(zz) / zabs)[:, None] * h.conj()
        self.Hrp.value, self.Hip.value = (hp.real, hp.imag)
        self.Hrc.value, self.Hic.value = (hc.real, hc.imag)
        self.Hra.value, self.Hia.value = (ha.real, ha.imag)
        self.Hzr.value, self.Hzi.value = (hz.real, hz.imag)
        if self.soc42:
            self.Hzur.value, self.Hzui.value = (hzu.real, hzu.imag)
        self.gamp.value = ga
        self.bemp.value = be
        self.vsc.value = de / be - 1.0
        self.zsq.value = np.abs(zz) ** 2 / be**2
        self.sig_a.value = self.sigma2 / al
        self.sig_b.value = self.sigma2 / be
        self.inv_rho.value = 1.0 / rho
        self.cminrho.value = (float(cmin_mbps) + float(cmin_margin_mbps)) * rho
        self.Ptx.value = float(Ptx)
        self.mar.value = max(float(margin_mbps), 0.0)

    def read_solution(self):
        if self.Wr.value is None or self.Wi.value is None:
            return None
        W = np.asarray(self.Wr.value) + 1j * np.asarray(self.Wi.value)
        al, be, ga, de = self._scales
        return {
            "W": W,
            "a_sca": np.asarray(self.av.value, dtype=float) * 1000000.0,
            "alpha": al * np.asarray(self.at.value),
            "beta": be * np.asarray(self.bt.value),
            "gamma": _floors(ga * np.asarray(self.gt.value)),
            "delta": _floors(be * np.asarray(self.dt.value)),
            "tv_mbps": np.asarray(self.tv.value, dtype=float),
        }


class RSMASCAProblemZ(_BaseSCAProblem):
    """Numerically stabilized RSMA SCA formulation normalized by common-channel power."""

    def __init__(self, K: int, M: int, B_hz: float, sigma2: float = 1.0):
        super().__init__()
        self.K, self.M = (int(K), int(M))
        self.Bm = float(B_hz) / 1000000.0
        self.sigma2 = float(sigma2)
        self._idx = [[i for i in range(1, K + 1) if i != k + 1] for k in range(K)]
        self._build()

    def _build(self):
        K, M = (self.K, self.M)
        P = cp.Parameter
        self.Hrp = P((K, M))
        self.Hip = P((K, M))
        self.Hrc = P((K, M))
        self.Hic = P((K, M))
        self.Hra = P((K, M))
        self.Hia = P((K, M))
        self.Hzr = P((K, M))
        self.Hzi = P((K, M))
        self.gamp = P(K, nonneg=True)
        self.bemp = P(K, nonneg=True)
        self.del0 = P(K, nonneg=True)
        self.sqrt_s0 = P(K, nonneg=True)
        self.inv_sqrt_s0 = P(K, nonneg=True)
        self.vsc = P(K)
        self.sm1os = P(K)
        self.c0 = P(K, nonneg=True)
        self.sig_a = P(K, nonneg=True)
        self.sig_b = P(K, nonneg=True)
        self.inv_rho = P(K, nonneg=True)
        self.cminrho = P(K, nonneg=True)
        self.Ptx = P(nonneg=True)
        self.mar = P(nonneg=True)
        self.Wr = cp.Variable((K + 1, M))
        self.Wi = cp.Variable((K + 1, M))
        self.av = cp.Variable(K, nonneg=True)
        self.tv = cp.Variable(K)
        self.at = cp.Variable(K, nonneg=True)
        self.bt = cp.Variable(K, nonneg=True)
        self.gt = cp.Variable(K, nonneg=True)
        self.et = cp.Variable(K, nonneg=True)
        Apr = self.Hrp @ self.Wr.T + self.Hip @ self.Wi.T
        Api = self.Hrp @ self.Wi.T - self.Hip @ self.Wr.T
        Acr = self.Hrc @ self.Wr.T + self.Hic @ self.Wi.T
        Aci = self.Hrc @ self.Wi.T - self.Hic @ self.Wr.T
        priv = cp.hstack(
            [
                cp.sum_squares(cp.hstack([Apr[k, self._idx[k]], Api[k, self._idx[k]]]))
                for k in range(K)
            ]
        )
        comm = cp.hstack(
            [cp.sum_squares(cp.hstack([Acr[k, 1:], Aci[k, 1:]])) for k in range(K)]
        )
        obj = cp.Maximize(cp.sum(cp.multiply(self.inv_rho, self.av + self.tv)))
        cons = [
            cp.sum_squares(self.Wr) + cp.sum_squares(self.Wi) <= self.Ptx,
            self.av + self.Bm / LN2 * cp.log(1 + cp.multiply(self.gamp, self.gt))
            >= self.cminrho,
            cp.sum(self.av) + self.mar
            <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.del0, self.et)),
            self.tv <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.gamp, self.gt)),
            priv + self.sig_a <= self.at,
            comm + self.sig_b <= self.bt,
        ]
        re37 = cp.sum(cp.multiply(self.Hra, self.Wr[1:]), axis=1) + cp.sum(
            cp.multiply(self.Hia, self.Wi[1:]), axis=1
        )
        cons += [re37 >= 0.5 * (self.at + self.gt)]
        lhs = 2 * (self.Hzr @ self.Wr[0] - self.Hzi @ self.Wi[0]) - 1.0
        quad = cp.sum_squares(
            cp.multiply(self.sqrt_s0, self.et) + cp.multiply(self.inv_sqrt_s0, self.bt)
        )
        rhs = (
            0.25 * quad
            - 0.5 * cp.multiply(self.vsc, self.et)
            + 0.5 * cp.multiply(self.sm1os, self.bt)
            + self.c0
        )
        cons += [rhs <= lhs]
        self.prob = cp.Problem(obj, cons)
        self._finish_build()

    def set_params(
        self,
        W,
        h,
        rho,
        Ptx,
        cmin_mbps,
        alpha,
        beta,
        gamma,
        delta,
        margin_mbps=0.0,
        cmin_margin_mbps=0.0,
    ):
        h = np.asarray(h, dtype=complex)
        rho = np.asarray(rho, dtype=float).reshape(-1)
        al, be, ga, de = (_floors(alpha), _floors(beta), _floors(gamma), _floors(delta))
        self._scales = (al, be, ga, de)
        self._rho = rho.copy()
        A = h.conj() @ np.asarray(W, dtype=complex).T
        zz = A[:, 0]
        zabs = np.maximum(np.abs(zz), 1e-12)
        hp = h / np.sqrt(al)[:, None]
        hc = h / np.sqrt(be)[:, None]
        ha = h / np.sqrt(ga * al)[:, None]
        hz = (np.conj(zz) / zabs**2)[:, None] * h.conj()
        self.Hrp.value, self.Hip.value = (hp.real, hp.imag)
        self.Hrc.value, self.Hic.value = (hc.real, hc.imag)
        self.Hra.value, self.Hia.value = (ha.real, ha.imag)
        self.Hzr.value, self.Hzi.value = (hz.real, hz.imag)
        self.gamp.value = ga
        self.bemp.value = be
        self.del0.value = de
        s0 = de / be
        self.sqrt_s0.value = np.sqrt(s0)
        self.inv_sqrt_s0.value = 1.0 / np.sqrt(s0)
        self.vsc.value = s0 - 1.0
        self.sm1os.value = (s0 - 1.0) / s0
        self.c0.value = (s0 - 1.0) ** 2 / (4.0 * s0)
        self.sig_a.value = self.sigma2 / al
        self.sig_b.value = self.sigma2 / be
        self.inv_rho.value = 1.0 / rho
        self.cminrho.value = (float(cmin_mbps) + float(cmin_margin_mbps)) * rho
        self.Ptx.value = float(Ptx)
        self.mar.value = max(float(margin_mbps), 0.0)

    def read_solution(self):
        if self.Wr.value is None:
            return None
        W = np.asarray(self.Wr.value) + 1j * np.asarray(self.Wi.value)
        al, be, ga, de = self._scales
        return {
            "W": W,
            "a_sca": np.asarray(self.av.value, dtype=float) * 1000000.0,
            "alpha": al * np.asarray(self.at.value),
            "beta": be * np.asarray(self.bt.value),
            "gamma": _floors(ga * np.asarray(self.gt.value)),
            "delta": _floors(de * np.asarray(self.et.value)),
            "tv_mbps": np.asarray(self.tv.value, dtype=float),
        }


class SDMASCAProblem(_BaseSCAProblem):
    """SCA problem for SDMA beamforming."""

    def __init__(self, K: int, M: int, B_hz: float, sigma2: float = 1.0):
        super().__init__()
        self.K, self.M = (int(K), int(M))
        self.Bm = float(B_hz) / 1000000.0
        self.sigma2 = float(sigma2)
        self._idx = [[i for i in range(K) if i != k] for k in range(K)]
        self._build()

    def _build(self):
        K, M = (self.K, self.M)
        P = cp.Parameter
        self.Hrp = P((K, M))
        self.Hip = P((K, M))
        self.Hra = P((K, M))
        self.Hia = P((K, M))
        self.gamp = P(K, nonneg=True)
        self.sig_a = P(K, nonneg=True)
        self.inv_rho = P(K, nonneg=True)
        self.cminrho = P(K, nonneg=True)
        self.Ptx = P(nonneg=True)
        self.mar = P(nonneg=True)
        self.Wr = cp.Variable((K, M))
        self.Wi = cp.Variable((K, M))
        self.tv = cp.Variable(K)
        self.at = cp.Variable(K, nonneg=True)
        self.gt = cp.Variable(K, nonneg=True)
        Apr = self.Hrp @ self.Wr.T + self.Hip @ self.Wi.T
        Api = self.Hrp @ self.Wi.T - self.Hip @ self.Wr.T
        priv = cp.hstack(
            [
                cp.sum_squares(cp.hstack([Apr[k, self._idx[k]], Api[k, self._idx[k]]]))
                for k in range(K)
            ]
        )
        obj = cp.Maximize(cp.sum(cp.multiply(self.inv_rho, self.tv)))
        cons = [
            cp.sum_squares(self.Wr) + cp.sum_squares(self.Wi) <= self.Ptx,
            priv + self.sig_a <= self.at,
            self.tv >= self.cminrho + self.mar,
            self.tv <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.gamp, self.gt)),
        ]
        re37 = cp.sum(cp.multiply(self.Hra, self.Wr), axis=1) + cp.sum(
            cp.multiply(self.Hia, self.Wi), axis=1
        )
        cons += [re37 >= 0.5 * (self.at + self.gt)]
        self.prob = cp.Problem(obj, cons)
        self._finish_build()

    def set_params(
        self,
        W,
        h,
        rho,
        Ptx,
        cmin_mbps,
        alpha,
        gamma,
        margin_mbps=0.0,
        cmin_margin_mbps=0.0,
    ):
        h = np.asarray(h, dtype=complex)
        rho = np.asarray(rho, dtype=float).reshape(-1)
        al, ga = (_floors(alpha), _floors(gamma))
        self._scales = (al, ga)
        self._rho = rho.copy()
        hp = h / np.sqrt(al)[:, None]
        ha = h / np.sqrt(ga * al)[:, None]
        self.Hrp.value, self.Hip.value = (hp.real, hp.imag)
        self.Hra.value, self.Hia.value = (ha.real, ha.imag)
        self.gamp.value = ga
        self.sig_a.value = self.sigma2 / al
        self.inv_rho.value = 1.0 / rho
        self.cminrho.value = float(cmin_mbps) * rho
        self.Ptx.value = float(Ptx)
        self.mar.value = max(float(margin_mbps) + float(cmin_margin_mbps), 0.0)

    def read_solution(self):
        if self.Wr.value is None:
            return None
        W = np.asarray(self.Wr.value) + 1j * np.asarray(self.Wi.value)
        al, ga = self._scales
        return {
            "W": W,
            "alpha": al * np.asarray(self.at.value),
            "gamma": _floors(ga * np.asarray(self.gt.value)),
            "tv_mbps": np.asarray(self.tv.value, dtype=float),
        }


class NOMASCAProblemZ(_BaseSCAProblem):
    """Numerically stabilized NOMA SCA formulation."""

    def __init__(self, K: int, M: int, B_hz: float, sigma2: float = 1.0):
        super().__init__()
        self.K, self.M = (int(K), int(M))
        self.Bm = float(B_hz) / 1000000.0
        self.sigma2 = float(sigma2)
        self._build()

    def _build(self):
        K, M = (self.K, self.M)
        P = cp.Parameter
        self.Hzr = P((K, M))
        self.Hzi = P((K, M))
        self.bemp = P(K, nonneg=True)
        self.del0 = P(K, nonneg=True)
        self.sqrt_s0 = P(K, nonneg=True)
        self.inv_sqrt_s0 = P(K, nonneg=True)
        self.vsc = P(K)
        self.sm1os = P(K)
        self.c0 = P(K, nonneg=True)
        self.sig_b = P(K, nonneg=True)
        self.inv_rho = P(K, nonneg=True)
        self.cminrho = P(K, nonneg=True)
        self.Ptx = P(nonneg=True)
        self.mar = P(nonneg=True)
        self.mar_b = P(nonneg=True)
        self.Wr0 = cp.Variable(M)
        self.Wi0 = cp.Variable(M)
        self.av = cp.Variable(K, nonneg=True)
        self.bt = cp.Variable(K, nonneg=True)
        self.et = cp.Variable(K, nonneg=True)
        obj = cp.Maximize(cp.sum(cp.multiply(self.inv_rho, self.av)))
        cons = [
            cp.sum_squares(self.Wr0) + cp.sum_squares(self.Wi0) <= self.Ptx,
            self.sig_b <= self.bt,
            self.av >= self.cminrho + self.mar,
            cp.sum(self.av) + self.mar_b
            <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.del0, self.et)),
        ]
        lhs = 2 * (self.Hzr @ self.Wr0 - self.Hzi @ self.Wi0) - 1.0
        quad = cp.sum_squares(
            cp.multiply(self.sqrt_s0, self.et) + cp.multiply(self.inv_sqrt_s0, self.bt)
        )
        rhs = (
            0.25 * quad
            - 0.5 * cp.multiply(self.vsc, self.et)
            + 0.5 * cp.multiply(self.sm1os, self.bt)
            + self.c0
        )
        cons += [rhs <= lhs]
        self.prob = cp.Problem(obj, cons)
        self._finish_build()

    def set_params(
        self,
        w0,
        h,
        rho,
        Ptx,
        cmin_mbps,
        beta,
        delta,
        margin_mbps=0.0,
        cmin_margin_mbps=0.0,
    ):
        h = np.asarray(h, dtype=complex)
        w0 = np.asarray(w0, dtype=complex).reshape(-1)
        rho = np.asarray(rho, dtype=float).reshape(-1)
        be, de = (_floors(beta), _floors(delta))
        self._scales = (be, de)
        self._rho = rho.copy()
        zz = h.conj() @ w0
        zabs = np.maximum(np.abs(zz), 1e-12)
        hz = (np.conj(zz) / zabs**2)[:, None] * h.conj()
        self.Hzr.value, self.Hzi.value = (hz.real, hz.imag)
        self.bemp.value = be
        self.del0.value = de
        s0 = de / be
        self.sqrt_s0.value = np.sqrt(s0)
        self.inv_sqrt_s0.value = 1.0 / np.sqrt(s0)
        self.vsc.value = s0 - 1.0
        self.sm1os.value = (s0 - 1.0) / s0
        self.c0.value = (s0 - 1.0) ** 2 / (4.0 * s0)
        self.sig_b.value = self.sigma2 / be
        self.inv_rho.value = 1.0 / rho
        self.cminrho.value = float(cmin_mbps) * rho
        self.Ptx.value = float(Ptx)
        self.mar.value = max(float(cmin_margin_mbps), 0.0)
        self.mar_b.value = max(float(margin_mbps), 0.0)

    def read_solution(self):
        if self.Wr0.value is None:
            return None
        w0 = np.asarray(self.Wr0.value) + 1j * np.asarray(self.Wi0.value)
        be, de = self._scales
        return {
            "W": w0.reshape(1, self.M),
            "w0": w0,
            "a_sca": np.asarray(self.av.value, dtype=float) * 1000000.0,
            "beta": be * np.asarray(self.bt.value),
            "delta": _floors(de * np.asarray(self.et.value)),
        }


class NOMASCAProblem(_BaseSCAProblem):
    """SCA problem for NOMA beamforming."""

    def __init__(self, K: int, M: int, B_hz: float, sigma2: float = 1.0):
        super().__init__()
        self.K, self.M = (int(K), int(M))
        self.Bm = float(B_hz) / 1000000.0
        self.sigma2 = float(sigma2)
        self._build()

    def _build(self):
        K, M = (self.K, self.M)
        P = cp.Parameter
        self.Hzr = P((K, M))
        self.Hzi = P((K, M))
        self.bemp = P(K, nonneg=True)
        self.vsc = P(K)
        self.zsq = P(K, nonneg=True)
        self.sig_b = P(K, nonneg=True)
        self.inv_rho = P(K, nonneg=True)
        self.cminrho = P(K, nonneg=True)
        self.Ptx = P(nonneg=True)
        self.mar = P(nonneg=True)
        self.mar_b = P(nonneg=True)
        self.Wr0 = cp.Variable(M)
        self.Wi0 = cp.Variable(M)
        self.av = cp.Variable(K, nonneg=True)
        self.bt = cp.Variable(K, nonneg=True)
        self.dt = cp.Variable(K, nonneg=True)
        obj = cp.Maximize(cp.sum(cp.multiply(self.inv_rho, self.av)))
        cons = [
            cp.sum_squares(self.Wr0) + cp.sum_squares(self.Wi0) <= self.Ptx,
            self.sig_b <= self.bt,
            self.av >= self.cminrho + self.mar,
            cp.sum(self.av) + self.mar_b
            <= self.Bm / LN2 * cp.log(1 + cp.multiply(self.bemp, self.dt)),
        ]
        lhs = 2 * (self.Hzr @ self.Wr0 - self.Hzi @ self.Wi0) - self.zsq
        rhs = 0.25 * (
            cp.square(self.dt + self.bt)
            - 2 * cp.multiply(self.vsc, self.dt - self.bt)
            + cp.square(self.vsc)
        )
        cons += [rhs <= lhs]
        self.prob = cp.Problem(obj, cons)
        self._finish_build()

    def set_params(
        self,
        w0,
        h,
        rho,
        Ptx,
        cmin_mbps,
        beta,
        delta,
        margin_mbps=0.0,
        cmin_margin_mbps=0.0,
    ):
        h = np.asarray(h, dtype=complex)
        w0 = np.asarray(w0, dtype=complex).reshape(-1)
        rho = np.asarray(rho, dtype=float).reshape(-1)
        be, de = (_floors(beta), _floors(delta))
        self._scales = (be, de)
        self._rho = rho.copy()
        zz = h.conj() @ w0
        hz = (np.conj(zz) / be**2)[:, None] * h.conj()
        self.Hzr.value, self.Hzi.value = (hz.real, hz.imag)
        self.bemp.value = be
        self.vsc.value = de / be - 1.0
        self.zsq.value = np.abs(zz) ** 2 / be**2
        self.sig_b.value = self.sigma2 / be
        self.inv_rho.value = 1.0 / rho
        self.cminrho.value = float(cmin_mbps) * rho
        self.Ptx.value = float(Ptx)
        self.mar.value = max(float(cmin_margin_mbps), 0.0)
        self.mar_b.value = max(float(margin_mbps), 0.0)

    def read_solution(self):
        if self.Wr0.value is None:
            return None
        w0 = np.asarray(self.Wr0.value) + 1j * np.asarray(self.Wi0.value)
        be, de = self._scales
        return {
            "W": w0.reshape(1, self.M),
            "w0": w0,
            "a_sca": np.asarray(self.av.value, dtype=float) * 1000000.0,
            "beta": be * np.asarray(self.bt.value),
            "delta": _floors(be * np.asarray(self.dt.value)),
        }


def _metric_row(it, ev, surr, status, wall_s, a_sca=None, W=None, solver_iters=None):
    row = {
        "iter": int(it),
        "sca_obj_mbps": None if surr is None else float(surr),
        "sum_c_bps": float(ev["sum_c"]),
        "sum_c_mbps": float(ev["sum_c_mbps"]),
        "feasible": bool(ev["feasible"]),
        "a_feasible": bool(ev.get("a_feasible", True)),
        "c_min_ok": bool(ev["c_min_ok"]),
        "power_ok": bool(ev.get("power_ok", True)),
        "power_used_w": float(ev.get("power_used", np.nan)),
        "tx_power_w": float(ev.get("tx_power", np.nan)),
        "p_c_frac": float(ev.get("p_c", 0.0) / max(ev.get("tx_power", 1e-30), 1e-30)),
        "r_0c_mbps": float(ev.get("r_0c", 0.0)) / 1000000.0,
        "min_c_mbps": float(ev.get("c_min", np.nan)) / 1000000.0,
        "sum_a_lo_mbps": float(ev.get("sum_a_lo", 0.0)) / 1000000.0,
        "a_slack_mbps": float(ev.get("a_slack", 0.0)) / 1000000.0,
        "sum_c_sca_a_mbps": None,
        "status": status,
        "wall_s": float(wall_s),
        "solver_iters": None if solver_iters is None else int(solver_iters),
    }
    if a_sca is not None:
        row["sum_c_sca_a_mbps"] = (
            float(np.sum((np.asarray(a_sca) + ev["r_p"]) / ev["rho"])) / 1000000.0
        )
    if W is not None:
        row["W"] = np.asarray(W)
    return row


def _best_row_index(history):
    best_i, best_v = (None, -np.inf)
    for i, row in enumerate(history):
        if row["feasible"] and row["sum_c_mbps"] > best_v:
            best_i, best_v = (i, row["sum_c_mbps"])
    if best_i is None:
        for i, row in enumerate(history):
            if row["sum_c_mbps"] > best_v:
                best_i, best_v = (i, row["sum_c_mbps"])
    return best_i


def _solver_iters(prob):
    st = getattr(prob, "solver_stats", None)
    return None if st is None else getattr(st, "num_iters", None)


def _mrt_rsma_W(h, rho, params, Ptx, rho_c_init=0.2):
    g = np.sum(np.abs(h) ** 2, axis=1)
    mr = beamforming.mrt_realized(g, h, rho, rho_c=rho_c_init, params=params)
    return (np.asarray(mr["W"], dtype=complex).copy(), mr)


def _mrt_sdma_W(h, Ptx):
    hn = np.linalg.norm(h, axis=1, keepdims=True)
    return np.sqrt(float(Ptx) / max(h.shape[0], 1)) * h / np.maximum(hn, 1e-30)


def _mrt_noma_init(h, rho, params, Ptx, sigma2=1.0):
    K = h.shape[0]
    best, best_j = (None, -1)
    for j in range(K):
        w0 = np.sqrt(float(Ptx)) * h[j] / max(float(np.linalg.norm(h[j])), 1e-30)
        ev = evaluate_noma(h, w0, rho, params, sigma2)
        if best is None:
            best, best_j = (ev, j)
        elif ev["feasible"] != best["feasible"]:
            if ev["feasible"]:
                best, best_j = (ev, j)
        elif ev["sum_c"] > best["sum_c"]:
            best, best_j = (ev, j)
    best = dict(best)
    best["mrt_target"] = int(best_j)
    return (np.asarray(best["W"], dtype=complex).reshape(-1).copy(), best)


def mrt_sdma(
    h, rho, B=None, sigma2=1.0, Pmax=None, Pcomp=None, cmin=None, *, params=None
):
    """Return the equal-power private MRT baseline for SDMA."""
    p = _resolve_params(params, B, Pmax, cmin)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    Pcomp_, Ptx = _ptx(p, rho, Pcomp)
    W = _mrt_sdma_W(np.asarray(h, dtype=complex), Ptx)
    ev = evaluate_sdma(h, W, rho, p, sigma2)
    ev["method"] = "mrt_sdma"
    return ev


def mrt_noma(
    h, rho, B=None, sigma2=1.0, Pmax=None, Pcomp=None, cmin=None, *, params=None
):
    """Return the best single-direction MRT baseline for NOMA."""
    p = _resolve_params(params, B, Pmax, cmin)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    Pcomp_, Ptx = _ptx(p, rho, Pcomp)
    w0, ev = _mrt_noma_init(np.asarray(h, dtype=complex), rho, p, Ptx, sigma2)
    ev = dict(ev)
    ev["method"] = "mrt_noma"
    return ev


def sca_solve(
    h,
    rho,
    B=None,
    sigma2=1.0,
    Pmax=None,
    Pcomp=None,
    cmin=None,
    *,
    params: SystemParams | None = None,
    W0=None,
    rho_c_init: float = 0.2,
    max_iter: int = 30,
    tol: float = 0.0001,
    patience: int = 2,
    margin_bps: float = 1000.0,
    cmin_margin_bps: float = 200.0,
    solver_tol: float = 1e-06,
    solver: str = "CLARABEL",
    solver_opts: dict | None = None,
    problem: RSMASCAProblem | None = None,
    verbose: bool = False,
) -> dict:
    """Solve the RSMA SCA problem for a fixed rho vector."""
    t_start = time.time()
    p = _resolve_params(params, B, Pmax, cmin)
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    if rho.size != K:
        raise ValueError("rho length != K")
    Pcomp_, Ptx = _ptx(p, rho, Pcomp)
    cmin_mbps = float(p.c_min) / 1000000.0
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
    ev0 = evaluate_rsma(h, W, rho, p, sigma2)
    history = [_metric_row(0, ev0, None, "init", 0.0, a_sca=ev0["a"], W=W)]
    best = dict(ev0)
    best_W = W.copy()
    best_row = history[0]
    converged = False
    small = 0
    prev_surr = None
    prev_exact = None
    n_proj = 0
    last_status = None
    solve_wall = 0.0
    if verbose:
        print(
            f"[sca] init MRT sum_c={ev0['sum_c_mbps']:.2f} Mbps feasible={ev0['feasible']}",
            flush=True,
        )
    for it in range(1, int(max_iter) + 1):
        problem.set_params(
            W,
            h,
            rho,
            Ptx,
            cmin_mbps,
            alpha,
            beta,
            gamma,
            delta,
            margin_mbps=margin_bps / 1000000.0,
            cmin_margin_mbps=cmin_margin_bps / 1000000.0,
        )
        status, err, wall = problem.solve(
            solver=solver, solver_tol=solver_tol, solver_opts=solver_opts
        )
        solve_wall += wall
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            if verbose:
                print(f"[sca] it {it}: solve failed ({last_status})", flush=True)
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        Wnew = sol["W"]
        Wnew, _proj = _project_power(Wnew, Ptx)
        n_proj += int(_proj)
        ev = evaluate_rsma(h, Wnew, rho, p, sigma2)
        surr = (
            float(problem.prob.value)
            if problem.prob.value is not None
            else float("nan")
        )
        row = _metric_row(
            it,
            ev,
            surr,
            status,
            wall,
            a_sca=sol["a_sca"],
            W=Wnew,
            solver_iters=_solver_iters(problem.prob),
        )
        history.append(row)
        if verbose:
            print(
                f"[sca] it {it:2d} surr={surr:8.3f} exact={ev['sum_c_mbps']:8.2f} feas={ev['feasible']} slack={ev['a_slack'] / 1000000.0:+.2e} pcf={row['p_c_frac']:.4f} {wall * 1000.0:.1f}ms",
                flush=True,
            )
        if ev["feasible"] and (
            not best["feasible"] or ev["sum_c_mbps"] > best["sum_c_mbps"]
        ):
            best = dict(ev)
            best_W = Wnew.copy()
            best_row = row
        W = Wnew
        alpha, beta, gamma, delta = (
            sol["alpha"],
            sol["beta"],
            sol["gamma"],
            sol["delta"],
        )
        if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            if rel_s < tol and rel_e < tol:
                small += 1
            else:
                small = 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = (surr, ev["sum_c_mbps"])
    final_eval = evaluate_rsma(h, best_W, rho, p, sigma2)
    out = dict(final_eval)
    out.update(
        {
            "method": "rsma_sca_alg2",
            "sum_c_bps": final_eval["sum_c"],
            "sum_c_mbps": final_eval["sum_c_mbps"],
            "n_iter": int(len(history) - 1),
            "converged": bool(converged),
            "n_small": int(small),
            "n_power_projected": int(n_proj),
            "tol": float(tol),
            "patience": int(patience),
            "margin_bps": float(margin_bps),
            "cmin_margin_bps": float(cmin_margin_bps),
            "solver": solver,
            "solver_tol": float(solver_tol),
            "is_dcp": bool(problem.is_dcp),
            "is_dpp": bool(problem.is_dpp),
            "Pcomp_w": float(Pcomp_),
            "Ptx_w": float(Ptx),
            "sigma2": float(sigma2),
            "W_sca": best_W,
            "W_init": history[0]["W"],
            "best_iter": int(best_row["iter"]),
            "best_sca_obj_mbps": best_row["sca_obj_mbps"],
            "history": history,
            "last_status": last_status,
            "solve_wall_s": float(solve_wall),
            "time_s": float(time.time() - t_start),
            "mrt_init": mr0,
        }
    )
    return out


def sdma_sca_solve(
    h,
    rho,
    B=None,
    sigma2=1.0,
    Pmax=None,
    Pcomp=None,
    cmin=None,
    *,
    params: SystemParams | None = None,
    W0=None,
    max_iter: int = 30,
    tol: float = 0.0001,
    patience: int = 2,
    margin_bps: float = 0.0,
    cmin_margin_bps: float = 200.0,
    solver_tol: float = 1e-06,
    solver: str = "CLARABEL",
    solver_opts: dict | None = None,
    problem: SDMASCAProblem | None = None,
    verbose: bool = False,
) -> dict:
    """Solve the SDMA SCA problem for a fixed rho vector."""
    t_start = time.time()
    p = _resolve_params(params, B, Pmax, cmin)
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    Pcomp_, Ptx = _ptx(p, rho, Pcomp)
    cmin_mbps = float(p.c_min) / 1000000.0
    if problem is None:
        problem = SDMASCAProblem(K, M, p.B_hz, sigma2)
    assert problem.K == K and problem.M == M
    if W0 is None:
        W = _mrt_sdma_W(h, Ptx)
    else:
        W = np.asarray(W0, dtype=complex).copy()
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0.sum(axis=1) - np.diag(S0) + float(sigma2)
    gamma = _floors(np.diag(S0) / alpha)
    ev0 = evaluate_sdma(h, W, rho, p, sigma2)
    history = [_metric_row(0, ev0, None, "init", 0.0, W=W)]
    best, best_W, best_row = (dict(ev0), W.copy(), history[0])
    converged, small = (False, 0)
    prev_surr = prev_exact = None
    n_proj = 0
    last_status = None
    solve_wall = 0.0
    for it in range(1, int(max_iter) + 1):
        problem.set_params(
            W,
            h,
            rho,
            Ptx,
            cmin_mbps,
            alpha,
            gamma,
            margin_mbps=margin_bps / 1000000.0,
            cmin_margin_mbps=cmin_margin_bps / 1000000.0,
        )
        status, err, wall = problem.solve(
            solver=solver, solver_tol=solver_tol, solver_opts=solver_opts
        )
        solve_wall += wall
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        Wnew = sol["W"]
        Wnew, _proj = _project_power(Wnew, Ptx)
        n_proj += int(_proj)
        ev = evaluate_sdma(h, Wnew, rho, p, sigma2)
        surr = (
            float(problem.prob.value)
            if problem.prob.value is not None
            else float("nan")
        )
        row = _metric_row(
            it, ev, surr, status, wall, W=Wnew, solver_iters=_solver_iters(problem.prob)
        )
        history.append(row)
        if verbose:
            print(
                f"[sdma] it {it:2d} surr={surr:8.3f} exact={ev['sum_c_mbps']:8.2f} feas={ev['feasible']} cmin={ev['c_min_ok']} {wall * 1000.0:.1f}ms",
                flush=True,
            )
        if ev["feasible"] and (
            not best["feasible"] or ev["sum_c_mbps"] > best["sum_c_mbps"]
        ):
            best, best_W, best_row = (dict(ev), Wnew.copy(), row)
        W = Wnew
        alpha, gamma = (sol["alpha"], sol["gamma"])
        if prev_surr is not None and np.isfinite(surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            if rel_s < tol and rel_e < tol:
                small += 1
            else:
                small = 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = (surr, ev["sum_c_mbps"])
    final_eval = evaluate_sdma(h, best_W, rho, p, sigma2)
    out = dict(final_eval)
    out.update(
        {
            "method": "sdma_sca",
            "sum_c_bps": final_eval["sum_c"],
            "sum_c_mbps": final_eval["sum_c_mbps"],
            "n_iter": int(len(history) - 1),
            "converged": bool(converged),
            "n_power_projected": int(n_proj),
            "tol": float(tol),
            "patience": int(patience),
            "margin_bps": float(margin_bps),
            "cmin_margin_bps": float(cmin_margin_bps),
            "solver": solver,
            "solver_tol": float(solver_tol),
            "is_dcp": bool(problem.is_dcp),
            "is_dpp": bool(problem.is_dpp),
            "Pcomp_w": float(Pcomp_),
            "Ptx_w": float(Ptx),
            "sigma2": float(sigma2),
            "W_sca": best_W,
            "W_init": history[0]["W"],
            "best_iter": int(best_row["iter"]),
            "history": history,
            "last_status": last_status,
            "solve_wall_s": float(solve_wall),
            "time_s": float(time.time() - t_start),
        }
    )
    return out


def noma_sca_solve(
    h,
    rho,
    B=None,
    sigma2=1.0,
    Pmax=None,
    Pcomp=None,
    cmin=None,
    *,
    params: SystemParams | None = None,
    W0=None,
    max_iter: int = 30,
    tol: float = 0.0001,
    patience: int = 2,
    margin_bps: float = 1000.0,
    cmin_margin_bps: float = 0.0,
    solver_tol: float = 1e-06,
    solver: str = "CLARABEL",
    solver_opts: dict | None = None,
    problem: NOMASCAProblem | None = None,
    verbose: bool = False,
) -> dict:
    """Solve the NOMA SCA problem for a fixed rho vector."""
    t_start = time.time()
    p = _resolve_params(params, B, Pmax, cmin)
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    Pcomp_, Ptx = _ptx(p, rho, Pcomp)
    cmin_mbps = float(p.c_min) / 1000000.0
    if problem is None:
        problem = NOMASCAProblem(K, M, p.B_hz, sigma2)
    assert problem.K == K and problem.M == M
    if W0 is None:
        w0, _ = _mrt_noma_init(h, rho, p, Ptx, sigma2)
    else:
        w0 = np.asarray(W0, dtype=complex).reshape(-1).copy()
    beta = np.full(K, float(sigma2))
    delta = _floors(np.abs(h.conj() @ w0) ** 2 / beta)
    ev0 = evaluate_noma(h, w0, rho, p, sigma2)
    history = [_metric_row(0, ev0, None, "init", 0.0, W=ev0["W"])]
    best, best_w0, best_row = (dict(ev0), w0.copy(), history[0])
    converged, small = (False, 0)
    prev_surr = prev_exact = None
    n_proj = 0
    last_status = None
    solve_wall = 0.0
    for it in range(1, int(max_iter) + 1):
        problem.set_params(
            w0,
            h,
            rho,
            Ptx,
            cmin_mbps,
            beta,
            delta,
            margin_mbps=margin_bps / 1000000.0,
            cmin_margin_mbps=cmin_margin_bps / 1000000.0,
        )
        status, err, wall = problem.solve(
            solver=solver, solver_tol=solver_tol, solver_opts=solver_opts
        )
        solve_wall += wall
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        wnew = sol["w0"]
        wnew, _proj = _project_power(wnew, Ptx)
        n_proj += int(_proj)
        ev = evaluate_noma(h, wnew, rho, p, sigma2)
        surr = (
            float(problem.prob.value)
            if problem.prob.value is not None
            else float("nan")
        )
        row = _metric_row(
            it,
            ev,
            surr,
            status,
            wall,
            a_sca=sol["a_sca"],
            W=ev["W"],
            solver_iters=_solver_iters(problem.prob),
        )
        history.append(row)
        if verbose:
            print(
                f"[noma] it {it:2d} surr={surr:8.3f} exact={ev['sum_c_mbps']:8.2f} feas={ev['feasible']} cmin={ev['c_min_ok']} {wall * 1000.0:.1f}ms",
                flush=True,
            )
        if ev["feasible"] and (
            not best["feasible"] or ev["sum_c_mbps"] > best["sum_c_mbps"]
        ):
            best, best_w0, best_row = (dict(ev), wnew.copy(), row)
        w0 = wnew
        beta, delta = (sol["beta"], sol["delta"])
        if prev_surr is not None and np.isfinite(surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            if rel_s < tol and rel_e < tol:
                small += 1
            else:
                small = 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = (surr, ev["sum_c_mbps"])
    final_eval = evaluate_noma(h, best_w0, rho, p, sigma2)
    out = dict(final_eval)
    out.update(
        {
            "method": "noma_sca",
            "sum_c_bps": final_eval["sum_c"],
            "sum_c_mbps": final_eval["sum_c_mbps"],
            "n_iter": int(len(history) - 1),
            "converged": bool(converged),
            "n_power_projected": int(n_proj),
            "tol": float(tol),
            "patience": int(patience),
            "margin_bps": float(margin_bps),
            "cmin_margin_bps": float(cmin_margin_bps),
            "solver": solver,
            "solver_tol": float(solver_tol),
            "is_dcp": bool(problem.is_dcp),
            "is_dpp": bool(problem.is_dpp),
            "Pcomp_w": float(Pcomp_),
            "Ptx_w": float(Ptx),
            "sigma2": float(sigma2),
            "W_sca": best_w0.reshape(1, M),
            "W_init": history[0]["W"],
            "best_iter": int(best_row["iter"]),
            "history": history,
            "last_status": last_status,
            "solve_wall_s": float(solve_wall),
            "time_s": float(time.time() - t_start),
        }
    )
    return out


def sca_solve_rho_coord(
    gamma0,
    rho_init=None,
    rho_c: float = 0.2,
    *,
    grid=(1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25),
    n_pass: int = 1,
    params: SystemParams | None = None,
    h=None,
    rng=None,
    seed: int = 0,
    M: int | None = None,
    sca_kwargs: dict | None = None,
    verbose: bool = False,
) -> dict:
    """Optimize rho by coordinate search with an inner SCA solve per candidate."""
    p = params or SystemParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    K = g.size
    M = int(p.M if M is None else M)
    if h is None:
        h = channel_real(g, rng=rng, seed=seed, M=M)
    h = np.asarray(h, dtype=complex)
    kw = dict(sca_kwargs or {})
    if rho_init is None:
        rho_init = np.full(K, max(float(p.rho_min), 0.25))
    rho = np.asarray(rho_init, dtype=float).copy()
    best = sca_solve(h, rho, params=p, verbose=False, **kw)
    best_rho = rho.copy()
    hist = [{"pass": 0, "k": -1, "rho_k": None, "sum_c_mbps": best["sum_c_mbps"]}]
    for pa in range(int(n_pass)):
        improved = False
        for k in range(K):
            for r in grid:
                if abs(float(r) - best_rho[k]) < 1e-12:
                    continue
                trial = best_rho.copy()
                trial[k] = float(r)
                cand = sca_solve(h, trial, params=p, verbose=False, **kw)
                if cand["feasible"] and (
                    not best["feasible"]
                    or cand["sum_c_mbps"] > best["sum_c_mbps"] + 1e-09
                ):
                    best, best_rho, improved = (cand, trial.copy(), True)
                    hist.append(
                        {
                            "pass": pa + 1,
                            "k": int(k),
                            "rho_k": float(r),
                            "sum_c_mbps": cand["sum_c_mbps"],
                        }
                    )
                    if verbose:
                        print(
                            f"[rho-coord] k={k} rho_k={r:.2f} sum_c={cand['sum_c_mbps']:.2f} Mbps",
                            flush=True,
                        )
        if not improved:
            break
    out = dict(best)
    out.update(
        {
            "rho_final": best_rho,
            "rho_init": np.asarray(rho_init, float),
            "coordinate_history": hist,
            "method": "rsma_sca_rho_coord",
        }
    )
    return out
