# -*- coding: utf-8 -*-
"""hdrl.env —— v2问题（方案 B 口径）的分层双智能体环境。

一个 episode = 一个信道实现（静态、单步、无时序状态转移；v2的每个 seed
任务本身就是这种一次性联合优化，因此这是对该问题的诚实 MDP 化）。

上层语义智能体动作：ρ̃ (K,) → ρ = ρ_min + (1−ρ_min)·sigmoid(ρ̃)
下层通信智能体动作 (1+3K 维，全部经**固定的参数无关变换**进入环境)：
    [0]        p_c   = 0.95·sigmoid(·)      公共流功率占比
    [1:1+K]    β     = softmax(·)           私有流功率分配
    [1+K:1+2K] α     = softmax(·)           公共波束 MRT 方向混合
    [1+2K:1+3K] γ    = sigmoid(·)            每用户 MRT↔RZF 方向插值
执行链：P_comp（B 口径）→ 功率拆分构造 W → 闭式 a（evaluate_rsma_b 内嵌
optimal_a_b）→ evaluate_rsma_b 精确评估 → 奖励。
功率约束按构造满足：Σ|w_i|² = Ptx = P_max − P_comp 精确成立。
log-prob 在原始动作空间计算，变换 Jacobian 在 PPO 新旧策略比值中精确相消。
"""

from __future__ import annotations

import numpy as np

from .common import (
    CellSpec,
    build_params,
    make_channel,
    build_W,
    unit_directions,
    evaluate,
    semantic_solver,
)

_DEFAULT_REWARD = {
    "scale_mbps": 1000.0,
    "infeasible_penalty": 0.5,
    "violation_coef": 0.02,
    "violation_cap": 50.0,
}

# 仿射+裁剪变换参数（2026-12-22 冒烟后定稿）：
#   ρ 用 sigmoid 时最优解 ρ=ρ_min 在边界（raw→−∞，梯度饱和学不动），
#   故改为仿射 clip：ρ = clip(ρ_min + 0.30·raw, ρ_min, 1)，
#   init μ=0 → ρ≈0.25±0.15（与 v2实测最优"全员贴 ρ_min"一致）；
#   p_c 同理居中于专家区间 [0.14,0.37] 的中心：clip(0.20 + 0.25·raw, 0, 0.95)。
RHO_SCALE = 0.30
PC_CENTER = 0.20
PC_SCALE = 0.25
PC_MAX = 0.95


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / max(float(np.sum(e)), 1e-30)


def upper_transform(raw, rho_min: float = 0.25) -> np.ndarray:
    """上层原始动作 ρ̃ → ρ ∈ [ρ_min, 1]^K（仿射 + 裁剪）。"""
    raw = np.asarray(raw, dtype=float)
    return np.clip(float(rho_min) + RHO_SCALE * raw, float(rho_min), 1.0)


def lower_transform(
    raw, K: int, M: int | None = None, beam_residual_scale: float = 0.0
):
    """下层原始动作 → (p_c, beta, alpha_mix, mrt_rzf_mix, residual)。

    p_c = clip(0.20 + 0.25·raw, 0, 0.95)   公共流功率占比（居中专家区间）
    β   = softmax(·)                        私有流功率分配
    α   = softmax(·)                        公共波束 MRT 方向混合
    γ   = sigmoid(·)                        每用户 MRT↔RZF 方向插值（内点最优，sigmoid 无碍）
    若 beam_residual_scale>0，末尾追加 2*(K+1)*M 维残差原始动作，
    解码为 (K+1,M) 复数方向修正（共用现有功率/归一化，不增功率）。
    默认 0 → 与旧动作空间完全一致，residual=None。
    """
    K = int(K)
    raw = np.asarray(raw, dtype=float).reshape(-1)
    base_dim = 1 + 3 * K
    use_res = float(beam_residual_scale) != 0.0
    if use_res:
        if M is None:
            raise ValueError("M required when beam_residual_scale>0")
        n_res = 2 * (K + 1) * int(M)
        if raw.size != base_dim + n_res:
            raise ValueError(f"lower raw size {raw.size} != {base_dim + n_res}")
    elif raw.size != base_dim:
        raise ValueError(f"lower raw size {raw.size} != {base_dim}")
    p_c = float(np.clip(PC_CENTER + PC_SCALE * raw[0], 0.0, PC_MAX))
    beta = _softmax(raw[1 : 1 + K])
    alpha = _softmax(raw[1 + K : 1 + 2 * K])
    mix = _sigmoid(raw[1 + 2 * K : 1 + 3 * K])
    residual = None
    if use_res:
        r = raw[base_dim:].reshape(K + 1, 2, int(M))
        residual = r[:, 0, :] + 1j * r[:, 1, :]
    return p_c, beta, alpha, mix, residual


def feats_of(g0, h, mrt, spec: CellSpec, obs_mode: str = "v1") -> np.ndarray:
    """观测特征（与用户顺序对齐；K 固定时维度固定）。

    每用户 3 维：log10(γ0)/10（信道强弱）、mean/max |⟨ĥ_i,ĥ_k⟩|²（干扰结构）；
    全局 5 维：κ、s̄/50M、η、K/12、M/8。
    obs_mode="channel"（2026-12-22 下午新增，可选）：每用户再拼接归一化复数
    信道方向的实部/虚部（2M 维）——让网络能看到相位/方向结构，而不仅是
    幅度和相关性；默认 "v1" 与旧结果逐位一致。
    """
    Gm = np.abs(mrt @ mrt.conj().T) ** 2
    off = Gm - np.diag(np.diag(Gm))
    per_k = np.stack(
        [
            np.log10(np.maximum(g0, 1e-12)) / 10.0,
            off.mean(axis=1),
            off.max(axis=1),
        ],
        axis=1,
    )
    if obs_mode == "channel":
        per_k = np.concatenate([per_k, mrt.real, mrt.imag], axis=1)
    elif obs_mode != "v1":
        raise ValueError(f"unknown obs_mode: {obs_mode}")
    scal = np.array(
        [spec.kappa, spec.s_bar / 5.0e7, spec.eta, spec.K / 12.0, spec.M / 8.0],
        dtype=np.float64,
    )
    return np.concatenate([per_k.reshape(-1), scal]).astype(np.float32)


class HybridRSMAEnv:
    """分层双智能体环境（episode = 一个信道实现）。"""

    def __init__(
        self,
        spec: CellSpec,
        speed_kmh: float = 50.0,
        env_seed_base: int = 5000,
        h_seed_base: int = 710000,
        reward_cfg: dict | None = None,
        obs_mode: str = "v1",
        beam_residual_scale: float = 0.0,
    ):
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        self.speed = float(speed_kmh)
        self.env_seed_base = int(env_seed_base)
        self.h_seed_base = int(h_seed_base)
        self.p = build_params(spec)
        self.reward_cfg = {**_DEFAULT_REWARD, **(reward_cfg or {})}
        self.obs_mode = str(obs_mode)
        self.beam_residual_scale = float(beam_residual_scale)
        self._n = 0
        self.per_user_dim = 3 + (2 * self.M if self.obs_mode == "channel" else 0)
        if self.obs_mode not in ("v1", "channel"):
            raise ValueError(f"unknown obs_mode: {self.obs_mode}")
        self.state_dim = self.per_user_dim * self.K + 5
        self.lower_in_dim = self.state_dim + self.K
        self.upper_dim = self.K
        self.n_res_dims = (
            2 * (self.K + 1) * self.M if self.beam_residual_scale != 0.0 else 0
        )
        self.lower_dim = 1 + 3 * self.K + self.n_res_dims

    # ---------------- episode 管理 ----------------
    def ctx_from_channel(self, g0, h) -> dict:
        mrt, rzf = unit_directions(h)
        return {
            "g0": np.asarray(g0, dtype=float),
            "h": np.asarray(h, dtype=complex),
            "mrt": mrt,
            "rzf": rzf,
            "state": feats_of(g0, h, mrt, self.spec, self.obs_mode),
        }

    def new_episode(self) -> dict:
        i = self._n
        self._n += 1
        g0, h, _ = make_channel(
            self.env_seed_base + i, self.h_seed_base + i, self.spec, self.speed
        )
        return self.ctx_from_channel(g0, h)

    def lower_obs(self, ctx: dict, rho) -> np.ndarray:
        return np.concatenate([ctx["state"], np.asarray(rho, dtype=np.float32)]).astype(
            np.float32
        )

    # ---------------- 执行一步 ----------------
    def step_ctx(self, ctx: dict, rho, p_c, beta, alpha_mix, mix, residual=None):
        spec, p = self.spec, self.p
        rho = np.asarray(rho, dtype=float).reshape(-1)
        Pcomp = semantic_solver.pcomp_b(p, rho, float(spec.kappa), float(spec.rho_c))
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        W = build_W(
            ctx["mrt"],
            ctx["rzf"],
            p_c,
            beta,
            alpha_mix,
            mix,
            Ptx,
            residual=residual,
            residual_scale=self.beam_residual_scale,
        )
        ev = evaluate(ctx["h"], W, rho, p, spec)
        rc = self.reward_cfg
        r = float(ev["sum_c_mbps"]) / float(rc["scale_mbps"])
        if not ev["feasible"]:
            # 诊断性罚项：公共容量预算缺口 + QoS 缺口（Mbps）
            budget = float(ev["r_0c"]) - float(ev.get("rc0", 0.0))
            a_sum = float(np.sum(np.maximum(np.asarray(ev["a"]), 0.0)))
            short_a = max(0.0, a_sum - budget) / 1e6
            short_c = (
                float(
                    np.sum(
                        np.maximum(
                            float(p.c_min) - np.asarray(ev["c"], dtype=float), 0.0
                        )
                    )
                )
                / 1e6
            )
            r -= float(rc["infeasible_penalty"]) + float(rc["violation_coef"]) * min(
                short_a + short_c, float(rc["violation_cap"])
            )
        info = {
            "sum_c_mbps": float(ev["sum_c_mbps"]),
            "feasible": bool(ev["feasible"]),
            "pcf": float(ev["p_c"]) / max(float(ev["tx_power"]), 1e-30),
            "rho_mean": float(np.mean(rho)),
            "P_comp_w": float(Pcomp),
            "tx_power_w": float(ev["tx_power"]),
            "W": W,
            "ev": ev,
        }
        return float(r), info

    def act(self, rho_raw, u_raw, ctx: dict | None = None):
        """单 episode 便捷接口：原始动作 → 变换 → 执行。"""
        if ctx is None:
            ctx = self.new_episode()
        rho = upper_transform(rho_raw, float(self.p.rho_min))
        p_c, beta, alpha, mix, residual = lower_transform(
            u_raw, self.K, self.M, self.beam_residual_scale
        )
        return self.step_ctx(ctx, rho, p_c, beta, alpha, mix, residual)
