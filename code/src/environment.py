"""Semantic communication environment wrapper with seeded V2X channel generation."""

from __future__ import annotations
import numpy as np
from .channel import V2XChannel
from .model import SystemParams


class SemanticEnvironment:
    """Lightweight semantic communication environment with seeded channel generation."""

    def __init__(self, cfg, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.channel = V2XChannel(cfg, self.rng)
        self.p = SystemParams()
        self.rho_c_min = self.p.rho_c_min
        self.rho_c_max = self.p.rho_c_max
        self.episode_len = int(cfg.get("resource", {}).get("episode_len", 30))
        self.slot_s = float(cfg.get("resource", {}).get("slot_ms", 5.0)) / 1000.0
        self.K = 0
        self.t = 0
        self.a_prev = None
        self.rho_prev = None
        self.r_0c_prev = 1.0

    @property
    def obs_dim(self) -> int:
        return 3 * self.K + 3

    @property
    def act_dim(self) -> int:
        return (
            3 * self.K + 1 if getattr(self.p, "dist_power", False) else 2 * self.K + 1
        )

    def _obs(self) -> np.ndarray:
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        feat = np.log10(g0) / 10.0
        a_prev = (
            np.zeros(self.K)
            if self.a_prev is None
            else np.asarray(self.a_prev) / max(self.r_0c_prev, 1e-09)
        )
        rho_prev = (
            np.ones(self.K) if self.rho_prev is None else np.asarray(self.rho_prev)
        )
        glob = np.array(
            [float(np.mean(feat)), float(np.mean(a_prev)), float(np.mean(rho_prev))]
        )
        return np.concatenate([feat, a_prev, rho_prev, glob]).astype(np.float32)

    def reset(
        self,
        K: int | None = None,
        speed_kmh: float | None = None,
        override: dict | None = None,
    ) -> np.ndarray:
        """Reset the channel and observation state for K users."""
        self.K = int(
            K if K is not None else self.cfg["experiment"]["num_users_default"]
        )
        self.channel.reset(self.K, speed_kmh, override=override)
        self.t = 0
        self.a_prev = None
        self.rho_prev = None
        self.r_0c_prev = 1.0
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        ref = self._rates_of(
            g0, 0.31, np.full(self.K, 1.0 / self.K), np.full(self.K, 0.9)
        )
        self.c_scale = max(ref[0], 1e-09)
        return self._obs()

    def _rates_of(
        self, g0: np.ndarray, p_c_frac: float, a_frac: np.ndarray, rho: np.ndarray
    ):
        """Return sum semantic rate, total power, and minimum semantic rate for a decoded action."""
        p_comp = self.p.p0 * float(np.sum(self.p.load(rho)))
        P_tx = max(self.p.P_max - p_comp, 1e-06)
        p_c = float(p_c_frac) * P_tx
        p_k = (P_tx - p_c) / max(self.K, 1)
        r_c, r_p, r_0c = self.p.rsma_rates(g0, p_c, np.full(self.K, p_k))
        a = np.asarray(a_frac, dtype=float) * r_0c
        c = self.p.semantic_rate(a, r_p, rho)
        return (
            float(np.sum(c)),
            self.p.power_used(p_c, np.full(self.K, p_k), rho),
            float(np.min(c)),
        )

    def step(self, a_raw: np.ndarray):
        """Apply one environment step and return observation, reward, done, and metrics."""
        par = self.decode_action(a_raw)
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        p_comp = self.p.p0 * float(np.sum(self.p.load(par["rho"])))
        P_tx = max(self.p.P_max - p_comp, 1e-06)
        p_c = par["p_c_frac"] * P_tx
        if "beta" in par:
            p_k_arr = (P_tx - p_c) * par["beta"]
        else:
            p_k_arr = np.full(self.K, (P_tx - p_c) / max(self.K, 1))
        r_c, r_p, r_0c = self.p.rsma_rates(g0, p_c, p_k_arr)
        a = par["a_frac"] * r_0c
        if getattr(self.p, "repair_cmin", False):
            a_lo = np.maximum(0.0, self.p.c_min * par["rho"] - r_p)
            if float(np.sum(a_lo)) <= r_0c + 1e-09:
                a = a_lo + (r_0c - float(np.sum(a_lo))) * par["a_frac"]
        c = self.p.semantic_rate(a, r_p, par["rho"])
        pen_c = 5.0 * max(0.0, self.p.c_min - float(np.min(c))) / self.p.c_min
        pen_p = (
            5.0
            * max(0.0, self.p.power_used(p_c, p_k_arr, par["rho"]) - self.p.P_max)
            / self.p.P_max
        )
        reward = float(np.sum(c)) / self.c_scale - 1.0 - pen_c - pen_p
        self.channel.step(self.slot_s)
        self.t += 1
        self.a_prev = a
        self.rho_prev = par["rho"]
        self.r_0c_prev = max(r_0c, 1e-09)
        done = self.t >= self.episode_len
        info = {
            "sum_c": float(np.sum(c)),
            "c": c,
            "c_min": float(np.min(c)),
            "c_min_ok": bool(np.all(c >= self.p.c_min - 1e-06)),
            "power": self.p.power_used(p_c, p_k_arr, par["rho"]),
            "r_0c": r_0c,
            "a": a,
            "rho": par["rho"],
            "p_c_frac": par["p_c_frac"],
            "reward": reward,
        }
        return (self._obs(), reward, done, info)

    def decode_action(self, a_raw: np.ndarray) -> dict:
        """Decode a raw action vector into power fraction, common-rate split, and rho."""
        a = np.asarray(a_raw, dtype=float).reshape(-1)
        if a.size != self.act_dim:
            raise ValueError(f"Expected action dimension {self.act_dim}, got {a.size}")
        a = np.nan_to_num(a, nan=0.0, posinf=3.0, neginf=-3.0)
        a = np.clip(a, -8.0, 8.0)
        p_c_frac = self.rho_c_min + (self.rho_c_max - self.rho_c_min) / (
            1.0 + np.exp(-a[0])
        )
        a_logit = a[1 : 1 + self.K]
        rho_logit = a[1 + self.K : 1 + 2 * self.K]
        a_frac = np.exp(a_logit - np.max(a_logit))
        a_frac = a_frac / max(float(np.sum(a_frac)), 1e-09)
        rho = self.p.rho_min + (1.0 - self.p.rho_min) / (1.0 + np.exp(-rho_logit))
        out = {"p_c_frac": float(p_c_frac), "a_frac": a_frac, "rho": rho}
        if getattr(self.p, "dist_power", False):
            b_logit = a[1 + 2 * self.K : 1 + 3 * self.K]
            b = np.exp(b_logit - np.max(b_logit))
            out["beta"] = b / max(float(np.sum(b)), 1e-12)
        return out
