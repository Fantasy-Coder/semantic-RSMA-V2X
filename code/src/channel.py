"""V2X downlink channel model: path loss, shadowing, small-scale fading, and mobility updates."""

from __future__ import annotations
from typing import Dict
import numpy as np
from scipy.special import erfinv


class V2XChannel:
    """Single-cell downlink channel serving K vehicles."""

    def __init__(self, cfg: Dict, rng: np.random.Generator):
        """Initialize the channel from the scenario configuration."""
        sc = cfg["scenario"]
        self.cfg = cfg
        self.rng = rng
        self.K: int = 0
        self.area = float(sc["area_size"])
        self.fc_ghz = float(sc["fc_ghz"])
        self.bw_hz = float(sc["bandwidth_mhz"]) * 1000000.0
        self.alpha = float(sc["pathloss_alpha"])
        self.pl_ref_db = float(sc.get("pathloss_ref_db", 107.1))
        self.pl_ref_m = float(sc.get("pathloss_ref_m", 100.0))
        self.shadow_std = float(sc["shadow_std_db"])
        self.n_ant = int(sc["n_antennas"])
        n0_dbm_hz = float(sc["noise_psd_dbm_hz"])
        noise_fig = float(sc["noise_figure_db"])
        self.n0_w_per_hz = 10 ** ((n0_dbm_hz + noise_fig - 30) / 10.0)
        self.noise_w = self.n0_w_per_hz * self.bw_hz
        self.pos: np.ndarray | None = None
        self.vel: np.ndarray | None = None
        self.shadow_db: np.ndarray | None = None
        self.corr_dist = 50.0
        self.time = 0

    def reset(
        self,
        num_users: int,
        speed_kmh: float | None = None,
        override: Dict | None = None,
    ) -> None:
        """Resample vehicle positions, velocities, and shadowing."""
        self.K = num_users
        sc = dict(self.cfg["scenario"])
        if override:
            sc.update({k: v for (k, v) in override.items() if k in sc})
        lo = float(sc["car_speed_min_kmh"])
        hi = float(sc["car_speed_max_kmh"])
        speed_kmh = hi if speed_kmh is None else float(speed_kmh)
        self.target_speed = max(min(speed_kmh, max(hi, lo)), min(lo, hi))
        d_lo = float(sc.get("d_min_m", 0.05 * self.area))
        d_hi = float(sc.get("d_max_m", 0.45 * self.area))
        r = self.rng.uniform(d_lo, d_hi, size=num_users)
        theta = self.rng.uniform(0, 2 * np.pi, size=num_users)
        self.pos = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
        spd = self.target_speed / 3.6
        ang = self.rng.uniform(0, 2 * np.pi, size=num_users)
        self.vel = np.stack([spd * np.cos(ang), spd * np.sin(ang)], axis=1)
        self.shadow_db = self.rng.normal(0, self.shadow_std, size=num_users)
        self.time = 0

    def snapshot(self) -> Dict:
        """Return a restorable snapshot of the channel state."""
        return {
            "pos": None if self.pos is None else self.pos.copy(),
            "vel": None if self.vel is None else self.vel.copy(),
            "shadow_db": None if self.shadow_db is None else self.shadow_db.copy(),
            "time": self.time,
            "rng_state": self.rng.bit_generator.state,
        }

    def restore(self, snap: Dict) -> None:
        """Restore the channel state from a snapshot."""
        self.pos = None if snap["pos"] is None else snap["pos"].copy()
        self.vel = None if snap["vel"] is None else snap["vel"].copy()
        self.shadow_db = None if snap["shadow_db"] is None else snap["shadow_db"].copy()
        self.time = snap["time"]

    def step(self, dt_s: float) -> None:
        """Advance vehicle positions and shadowing by a time step."""
        assert self.pos is not None
        self.pos = self.pos + self.vel * dt_s
        half = 0.5 * self.area
        for i in range(self.K):
            for d in range(2):
                if self.pos[i, d] > half:
                    self.pos[i, d] = 2 * half - self.pos[i, d]
                    self.vel[i, d] *= -1
                elif self.pos[i, d] < -half:
                    self.pos[i, d] = -2 * half - self.pos[i, d]
                    self.vel[i, d] *= -1
        move = np.linalg.norm(self.vel, axis=1) * dt_s
        rho = np.exp(-move / self.corr_dist)
        innov_std = self.shadow_std * np.sqrt(np.maximum(1e-06, 1 - rho**2))
        self.shadow_db = rho * self.shadow_db + innov_std * self.rng.normal(size=self.K)
        self.time += 1

    def pathloss_db(self) -> np.ndarray:
        """Return UMa-NLOS path loss in dB."""
        d = np.maximum(np.linalg.norm(self.pos, axis=1), 10.0)
        return self.pl_ref_db + 10.0 * self.alpha * np.log10(d / self.pl_ref_m)

    def snr_linear(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        """Return per-user receive SNR for a given transmit power."""
        pl_db = self.pathloss_db() + self.shadow_db
        pl_lin = 10 ** (pl_db / 10.0)
        beam_gain = float(self.n_ant)
        noise_total = self.n0_w_per_hz * self.bw_hz
        p = np.asarray(tx_power_w, dtype=float)
        if p.ndim == 0:
            p = np.full(self.K, float(p))
        return p * beam_gain / (pl_lin * noise_total)

    def snr_db(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        """Return per-user receive SNR in dB."""
        return 10 * np.log10(np.maximum(self.snr_linear(tx_power_w), 1e-12))

    def state_features(self) -> np.ndarray:
        """Return normalized distance and shadowing features for DRL states."""
        d = np.linalg.norm(self.pos, axis=1)
        c0 = np.log10(np.maximum(d, 1.0)) / np.log10(self.area)
        c1 = self.shadow_db / max(self.shadow_std, 1e-06)
        vmax = max(float(self.cfg["scenario"]["car_speed_max_kmh"]) / 3.6, 1e-06)
        c2 = np.linalg.norm(self.vel, axis=1) / vmax
        return np.stack([c0, c1, c2], axis=1)


def relative_headway(state_feat: np.ndarray) -> np.ndarray:
    """Return relative gaps between vehicles sorted by distance."""
    d = 10 ** (state_feat[:, 0] * np.log10(1000.0))
    return np.sort(d)
