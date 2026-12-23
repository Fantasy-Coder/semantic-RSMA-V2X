"""Core system model: RSMA semantic rates, piecewise computation load, and power accounting."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SystemParams:
    """Parameters and closed-form rate/computation helpers for the RSMA system model."""

    B_hz: float = 10000000.0
    P_max: float = 1.0
    p0: float = 0.005
    rho_min: float = 0.25
    c_min: float = 200000.0
    C: tuple = (1.0, 0.7, 0.4, 0.25)
    A: tuple = (-1.0, -3.0, -6.0)
    rho_c_min: float = 0.0
    rho_c_max: float = 1.0
    M: int = 4
    interference_exact: bool = True
    repair_cmin: bool = False
    dist_power: bool = False
    B_seg: np.ndarray = field(init=False)

    def __post_init__(self):
        """Precompute the intercepts of the piecewise-linear computation load."""
        B = np.zeros(len(self.A))
        # Intercepts follow from f(1) = 1 and continuity at segment boundaries.
        B[0] = 1.0 - self.A[0] * self.C[0]
        for d in range(1, len(self.A)):
            B[d] = self.A[d - 1] * self.C[d] + B[d - 1] - self.A[d] * self.C[d]
        self.B_seg = B

    def load(self, rho: np.ndarray) -> np.ndarray:
        """Evaluate the piecewise-linear computation load f(rho)."""
        r = np.asarray(rho, dtype=float)
        out = np.empty_like(r)
        for i, rk in enumerate(np.atleast_1d(r)):
            d = self.segment(rk)
            out.flat[i] = self.A[d] * rk + self.B_seg[d]
        return out.reshape(np.shape(r))

    def segment(self, rho: float) -> int:
        """Return the segment index containing rho."""
        for d in range(len(self.A)):
            if self.C[d + 1] < rho <= self.C[d]:
                return d
        return len(self.A) - 1

    def rsma_rates(self, gamma0: np.ndarray, p_c: float, p_k: np.ndarray):
        """Return per-user common rates, private rates, and the minimum common rate in bps."""
        g = np.asarray(gamma0, dtype=float)
        p = np.asarray(p_k, dtype=float)
        im = float(self.M) if self.interference_exact else 1.0
        # The common stream is decoded first, with all private streams treated as interference.
        intr_all = float(np.sum(p)) * g / im
        r_c = self.B_hz * np.log2(1.0 + p_c * g / (intr_all + 1.0))
        # Each private stream sees only the other private streams as interference.
        others = float(np.sum(p)) - p
        r_p = self.B_hz * np.log2(1.0 + p * g / (others * g / im + 1.0))
        return (r_c, r_p, float(np.min(r_c)))

    def semantic_rate(
        self, a: np.ndarray, r_p: np.ndarray, rho: np.ndarray
    ) -> np.ndarray:
        """Return semantic rates (a + r_p) / rho."""
        return (np.asarray(a, dtype=float) + np.asarray(r_p, dtype=float)) / np.asarray(
            rho, dtype=float
        )

    def power_used(self, p_c: float, p_k: np.ndarray, rho: np.ndarray) -> float:
        """Return total transmit power plus computation power."""
        return float(p_c + np.sum(p_k) + self.p0 * np.sum(self.load(rho)))

    def greedy_rho(self, a: np.ndarray, r_p: np.ndarray, p_tx: float) -> np.ndarray:
        """Run one greedy compression-ratio update for the given rate allocation."""
        a = np.asarray(a, dtype=float)
        r_p = np.asarray(r_p, dtype=float)
        K = len(a)
        rho0 = np.clip(
            np.minimum((a + r_p) / max(self.c_min, 1e-09), 1.0), self.rho_min, 1.0
        )
        d_of = np.array([self.segment(float(x)) for x in rho0])
        rho = np.array([min(float(rho0[k]), self.C[int(d_of[k])]) for k in range(K)])
        rho = np.clip(rho, self.rho_min, 1.0)
        # Available computation budget is total power minus transmit power.
        budget = max(self.P_max - float(p_tx), 0.0)
        # Update compression ratios from the strongest user to the weakest.
        order = np.argsort(-(a + r_p))
        for k in order:
            d = int(d_of[k])
            comp_others = self.p0 * float(
                sum(
                    (
                        self.A[int(d_of[i])] * rho[i] + self.B_seg[int(d_of[i])]
                        for i in range(K)
                        if i != k
                    )
                )
            )
            P_k = budget - comp_others
            need_hi = self.p0 * (self.A[d] * self.C[d + 1] + self.B_seg[d])
            if P_k >= need_hi:
                rho_k = self.C[d + 1]
            else:
                rho_k = (P_k / self.p0 - self.B_seg[d]) / self.A[d]
            rho_k = min(rho_k, (a[k] + r_p[k]) / max(self.c_min, 1e-09))
            rho[k] = float(np.clip(rho_k, self.C[d + 1], self.C[d]))
        return rho

    def optimal_a(self, rho: np.ndarray, r_p: np.ndarray, r_0c: float) -> np.ndarray:
        """Allocate common-stream rates: satisfy per-user lower bounds, then favor the smallest rho."""
        rho = np.asarray(rho, dtype=float)
        r_p = np.asarray(r_p, dtype=float)
        a_lo = np.maximum(0.0, self.c_min * rho - r_p)
        if float(np.sum(a_lo)) > r_0c + 1e-06:
            return None
        a = a_lo.copy()
        k_best = int(np.argmax(1.0 / rho))
        a[k_best] += r_0c - float(np.sum(a_lo))
        return a

    def _rates_for(self, g, rho_c, p_tx):
        K = len(g)
        p_c = rho_c * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = self.rsma_rates(g, p_c, p_k)
        return (p_c, p_k, r_c, r_p, r_0c)

    def _pack(self, g, rho, rho_c):
        p_comp = self.p0 * float(np.sum(self.load(rho)))
        p_tx = max(self.P_max - p_comp, 1e-09)
        p_c, p_k, r_c, r_p, r_0c = self._rates_for(g, rho_c, p_tx)
        a = self.optimal_a(rho, r_p, r_0c)
        if a is None:
            return None
        c = self.semantic_rate(a, r_p, rho)
        return {
            "a": a,
            "rho": np.asarray(rho, dtype=float),
            "p_c": p_c,
            "p_k": p_k,
            "r_c": r_c,
            "r_p": r_p,
            "r_0c": r_0c,
            "c": c,
            "sum_c": float(np.sum(c)),
            "power": self.power_used(p_c, p_k, rho),
            "c_min_ok": bool(np.all(c >= self.c_min - 1e-06)),
        }

    def solve(self, gamma0: np.ndarray, rho_c: float = 0.2, n_iter: int = 8):
        """Solve by alternating greedy rho updates and closed-form rate allocation."""
        g = np.asarray(gamma0, dtype=float)
        K = len(g)
        rho = np.ones(K)
        p_tx = max(self.P_max - self.p0 * K * float(self.load(np.ones(1))[0]), 1e-09)
        a = None
        for _ in range(n_iter):
            p_c, p_k, r_c, r_p, r_0c = self._rates_for(g, rho_c, p_tx)
            a = self.optimal_a(rho, r_p, r_0c)
            if a is None:
                a = np.full(K, r_0c / K)
            rho = self.greedy_rho(a, r_p, p_tx)
            p_comp = self.p0 * float(np.sum(self.load(rho)))
            p_tx = max(self.P_max - p_comp, 1e-09)
        out = self._pack(g, rho, rho_c)
        if out is None:
            out = self._pack(g, np.ones(K), rho_c) or {
                "a": np.zeros(K),
                "rho": np.ones(K),
                "p_c": 0.0,
                "p_k": np.zeros(K),
                "r_c": np.zeros(K),
                "r_p": np.zeros(K),
                "r_0c": 0.0,
                "c": np.zeros(K),
                "sum_c": 0.0,
                "power": 0.0,
                "c_min_ok": False,
            }
        return out

    def solve_coord(self, gamma0: np.ndarray, rho_c: float = 0.2, n_pass: int = 2):
        """Solve by coordinate grid search over rho."""
        g = np.asarray(gamma0, dtype=float)
        K = len(g)
        grid = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
        best = None
        for r in grid:
            cand = self._pack(g, np.full(K, r), rho_c)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
        if best is None:
            return None
        rho = best["rho"].copy()
        for _ in range(n_pass):
            for k in range(K):
                cur = best
                for r in grid:
                    trial = rho.copy()
                    trial[k] = r
                    cand = self._pack(g, trial, rho_c)
                    if cand is not None and cand["sum_c"] > cur["sum_c"]:
                        cur = cand
                if cur is not best:
                    best = cur
                    rho = best["rho"].copy()
        return best
