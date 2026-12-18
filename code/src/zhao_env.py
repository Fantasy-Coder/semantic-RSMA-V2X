# -*- coding: utf-8 -*-
"""zhao_env.py —— 把 Zhao 2025 的式 (12) 做成一个 MDP（照抄主干 + MRT 简化）。

状态 obs（2K+3 维）：
    · log10(γ0_k)（K）          —— 信道强弱
    · a_prev,k / r_0c,prev（K）   —— 上一拍公共速率分配
    · ρ_prev,k（K）               —— 上一拍压缩比
    · 全局 3 维：mean log10 γ0、mean a_prev 比、mean ρ_prev
动作 act（2K+1 维）：
    · p_c 占比（1 维，sigmoid 到 [ρ_c_min, ρ_c_max]）
    · a 的 softmax logits（K 维）→ a_k = softmax(logits)·r_0c（自动满足 Σa_k=r_0c、a_k≥0）
    · ρ 的 logits（K 维）→ ρ_k = ρ_min + (1−ρ_min)·sigmoid(·)
约束（与式 (12) 一致）：
    Σ_k a_k ≤ r_0c（按构造满足）、a_k≥0（按构造满足）、ρ_k∈[ρ_min,1]（按构造满足）、
    Σ|w_k|²+Σp_k^c ≤ P_max（罚项）、c_k ≥ c_min（罚项）。
奖励：Σ c_k / c_scale − 5·max(0, c_min−min c)/c_min − 5·max(0, power−P_max)/P_max
      c_scale = K·B·log2(1+10)（10 dB 参考，本文设定）。
"""
from __future__ import annotations

import numpy as np

from .channel import V2XChannel
from .zhao import ZhaoParams


class ZhaoSemanticEnv:
    """Zhao 2025 (12) 的 MDP 版本；只训练 a、p_c 占比、ρ。"""

    def __init__(self, cfg, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.channel = V2XChannel(cfg, self.rng)
        self.p = ZhaoParams()
        self.rho_c_min = self.p.rho_c_min
        self.rho_c_max = self.p.rho_c_max
        self.episode_len = int(cfg.get("resource", {}).get("episode_len", 30))
        self.slot_s = float(cfg.get("resource", {}).get("slot_ms", 5.0)) / 1e3
        self.K = 0
        self.t = 0
        self.a_prev = None
        self.rho_prev = None
        self.r_0c_prev = 1.0

    # ---------------- 维度 ----------------
    @property
    def obs_dim(self) -> int:
        # 实际 _obs() = feat(K)+a_prev(K)+rho_prev(K)+glob(3) = 3K+3
        return 3 * self.K + 3

    @property
    def act_dim(self) -> int:
        return (3 * self.K + 1) if getattr(self.p, "dist_power", False) else (2 * self.K + 1)

    # ---------------- 观测 ----------------
    def _obs(self) -> np.ndarray:
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        feat = np.log10(g0) / 10.0
        a_prev = (np.zeros(self.K) if self.a_prev is None
                  else np.asarray(self.a_prev) / max(self.r_0c_prev, 1e-9))
        rho_prev = (np.ones(self.K) if self.rho_prev is None
                    else np.asarray(self.rho_prev))
        glob = np.array([float(np.mean(feat)), float(np.mean(a_prev)), float(np.mean(rho_prev))])
        return np.concatenate([feat, a_prev, rho_prev, glob]).astype(np.float32)

    # ---------------- 重置 / 推进 ----------------
    def reset(self, K: int | None = None, speed_kmh: float | None = None,
              override: dict | None = None) -> np.ndarray:
        self.K = int(K if K is not None else self.cfg["experiment"]["num_users_default"])
        self.channel.reset(self.K, speed_kmh, override=override)
        self.t = 0
        self.a_prev = None
        self.rho_prev = None
        self.r_0c_prev = 1.0
        # 奖励归一化基准：同一拍 Even（p_c 中点、a 均匀、ρ=0.9）的 Σc_k。
        # 这样奖励 = Σc_k/Σc_k,Even − 1 − 罚项，与"相对 Even 提升多少"同量级，
        # 不会像 c_scale=K·B·log2(11) 那样把目标项压到 0.06、让罚项独占。
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        ref = self._rates_of(g0, 0.31, np.full(self.K, 1.0 / self.K),
                            np.full(self.K, 0.9))
        self.c_scale = max(ref[0], 1e-9)
        return self._obs()

    def _rates_of(self, g0: np.ndarray, p_c_frac: float, a_frac: np.ndarray,
                  rho: np.ndarray):
        """给定动作三个分量，返回 (Σc_k, power, c_min)。"""
        p_comp = self.p.p0 * float(np.sum(self.p.load(rho)))
        P_tx = max(self.p.P_max - p_comp, 1e-6)
        p_c = float(p_c_frac) * P_tx
        p_k = (P_tx - p_c) / max(self.K, 1)
        r_c, r_p, r_0c = self.p.rsma_rates(g0, p_c, np.full(self.K, p_k))
        a = np.asarray(a_frac, dtype=float) * r_0c
        c = self.p.semantic_rate(a, r_p, rho)
        return float(np.sum(c)), self.p.power_used(p_c, np.full(self.K, p_k), rho), float(np.min(c))

    def step(self, a_raw: np.ndarray):
        par = self.decode_action(a_raw)
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        # 计算功耗占掉发射功率（式 (11)(12a)）
        p_comp = self.p.p0 * float(np.sum(self.p.load(par["rho"])))
        P_tx = max(self.p.P_max - p_comp, 1e-6)
        p_c = par["p_c_frac"] * P_tx
        if "beta" in par:
            p_k_arr = (P_tx - p_c) * par["beta"]          # β 功率分配（dist_power=True）
        else:
            p_k_arr = np.full(self.K, (P_tx - p_c) / max(self.K, 1))
        r_c, r_p, r_0c = self.p.rsma_rates(g0, p_c, p_k_arr)
        # 公共速率分配：按构造 Σa_k = r_0c，a_k≥0
        a = par["a_frac"] * r_0c
        # c_min 可行性投影（可选，ZhaoParams.repair_cmin）：把 a 投影到 c_k≥c_min 的可行单纯形。
        # 若 Σ_k[c_min·ρ_k − r_k^p]_+ > r_0c 则该拍不可行，保持原 a（由罚项处理）。
        if getattr(self.p, "repair_cmin", False):
            a_lo = np.maximum(0.0, self.p.c_min * par["rho"] - r_p)
            if float(np.sum(a_lo)) <= r_0c + 1e-9:
                a = a_lo + (r_0c - float(np.sum(a_lo))) * par["a_frac"]
        c = self.p.semantic_rate(a, r_p, par["rho"])
        pen_c = 5.0 * max(0.0, self.p.c_min - float(np.min(c))) / self.p.c_min
        pen_p = 5.0 * max(0.0, self.p.power_used(p_c, p_k_arr, par["rho"])
                         - self.p.P_max) / self.p.P_max
        reward = float(np.sum(c)) / self.c_scale - 1.0 - pen_c - pen_p
        self.channel.step(self.slot_s)
        self.t += 1
        self.a_prev = a
        self.rho_prev = par["rho"]
        self.r_0c_prev = max(r_0c, 1e-9)
        done = self.t >= self.episode_len
        info = {
            "sum_c": float(np.sum(c)),
            "c": c,
            "c_min": float(np.min(c)),
            "c_min_ok": bool(np.all(c >= self.p.c_min - 1e-6)),
            "power": self.p.power_used(p_c, p_k_arr, par["rho"]),
            "r_0c": r_0c, "a": a, "rho": par["rho"],
            "p_c_frac": par["p_c_frac"], "reward": reward,
        }
        return self._obs(), reward, done, info

    # ---------------- 动作解码 ----------------
    def decode_action(self, a_raw: np.ndarray) -> dict:
        a = np.asarray(a_raw, dtype=float).reshape(-1)
        if a.size != self.act_dim:
            raise ValueError(f"动作维度应为 {self.act_dim}，收到 {a.size}")
        a = np.nan_to_num(a, nan=0.0, posinf=3.0, neginf=-3.0)
        a = np.clip(a, -8.0, 8.0)   # 2026-12-19 放宽：±3 会把 ρ 截到 [0.2856,0.9644]、a 的 one-hot 变成 3.7% 泄漏
        p_c_frac = self.rho_c_min + (self.rho_c_max - self.rho_c_min) / (1.0 + np.exp(-a[0]))
        a_logit = a[1:1 + self.K]
        rho_logit = a[1 + self.K:1 + 2 * self.K]
        a_frac = np.exp(a_logit - np.max(a_logit))
        a_frac = a_frac / max(float(np.sum(a_frac)), 1e-9)
        rho = self.p.rho_min + (1.0 - self.p.rho_min) / (1.0 + np.exp(-rho_logit))
        out = {"p_c_frac": float(p_c_frac), "a_frac": a_frac, "rho": rho}
        if getattr(self.p, "dist_power", False):
            b_logit = a[1 + 2 * self.K:1 + 3 * self.K]
            b = np.exp(b_logit - np.max(b_logit))
            out["beta"] = b / max(float(np.sum(b)), 1e-12)
        return out
