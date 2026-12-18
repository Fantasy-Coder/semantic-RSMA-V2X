# -*- coding: utf-8 -*-
"""zhao_mask_env.py —— CoSC 式语义掩码 + SNR 自适应阈值（Zhao 口径的扩展环境）。

设计稿：docs/掩码-方案.md。本模块只做掩码层扩展，物理层（1-layer RSMA、
计算功率、Zhao 式 (8)(9)）与 Even 参考基准 c_scale 全部沿用
src/zhao_env.py；不修改任何旧基线文件。

掩码与语义质量（N=8 个语义单元/用户，w 固定 seed=2026）：
    w = default_rng(2026).beta(2, 2, (K, N)) 逐行降序，W_k=sum_i w_{k,i}
    theta_k in [w_{k,(N)}, w_{k,(1)}]，m_{k,i}=1[w_{k,i} >= theta_k]
    q_k = sum_i m_{k,i} w_{k,i} / W_k，f_k = M_k / N，N_eff,k = N q_k
    c_k^mask = c_k q_k
    gamma_eff,dB = gamma_dB - 10 log10 f_k
    Q_k = A1 + (A2-A1) / (1 + exp(-(C1 gamma_eff,dB + C2)))
动作（3K+1 维）：
    [0] p_c 占比；[1:1+K] a 的 softmax logits；[1+K:1+2K] rho logits；
    [1+2K:1+3K] u_theta -> theta = clip(theta_R + u_theta/3, w_(N), w_(1))
    兼容旧版 2K+1 动作：自动补 u_theta=-3（theta=w_(N)，无掩码）。
    theta_R 是 R-SNR 规则锚点：
        f* = min(1, gamma_lin/gamma_sem_lin)
        M* = min(N, max(1, floor(N f*)))；theta_R = w_{k,(M*)}
    注意到 u=-3（delta=-1）即无掩码，u=+3（delta=+1）只留 top1，u=0 即规则。
状态（5K+3 维）：
    [feat(K), a_prev(K), rho_prev(K), gap(K), q_prev(K), glob(3)]
    feat=log10(g0)/10（沿用旧环境），gap=clip((gamma_sem_dB-gamma_dB)/20, 0, 1)，
    reset 时 q_prev=1；glob 仍是旧环境那 3 个均值，只是移到了末尾。
奖励：
    sum(c_mask)/c_scale - 1 - 5(c_min - min c_mask)_+/c_min
    - 5(power - P_max)_+/P_max - lambda_Q * sum_k (S* - Q_k)_+ / (K S*)
    其中 lambda_Q=1；c_scale 保持旧环境 reset 里的 q=1 Even 参考值不动。
info 在旧字段上增加 q, f, M, theta, theta_R, N_eff, Q, Q_ok, c_mask,
gamma_db, gamma_eff_db, sum_c_base, c_min_base, pen_c, pen_p, pen_q；
其中 sum_c / c_min / c_min_ok 均按 c^mask 口径（设计稿 §4）。
"""
from __future__ import annotations

import numpy as np

from .zhao_env import ZhaoSemanticEnv

# ---- 设计稿 §2/§3 的固定设定 ----
N_UNITS = 8                    # 每用户语义单元数 N
WEIGHT_SEED = 2026             # w 的固定种子
S_STAR = 0.8                   # 目标保真度 S*
LAMBDA_Q = 1.0                 # 质量软罚系数 lambda_Q
A1, A2 = 0.2, 1.0              # Liu logistic 保真度下/上界
C1, C2 = 0.35, -3.5            # Liu logistic 斜率/偏置（C1 单位 dB^-1）
# 由 Liu 式 (3) 反解的目标语义 SNR（约 13.14 dB）
GAMMA_SEM_DB = float(-(1.0 / C1) * (C2 + np.log((A2 - A1) / (S_STAR - A1) - 1.0)))
GAMMA_SEM_LIN = float(10.0 ** (GAMMA_SEM_DB / 10.0))
# 分数部分留 3 位，便于对照设计稿；实际计算全部用上面高精度常量
GAMMA_SEM_DB_DISPLAY = 13.14


def make_weights(K: int, N: int = N_UNITS, seed: int = WEIGHT_SEED) -> np.ndarray:
    """生成固定语义权重并逐行降序。

    `default_rng(2026).beta(2, 2, (K, N))` 后逐行降序；返回 (K, N)。
    仅依赖 K/N/seed，与评测 seed 无关，也不消耗 env 的信道 RNG。
    """
    raw = np.random.default_rng(seed).beta(2.0, 2.0, size=(int(K), int(N)))
    order = np.argsort(-raw, axis=1, kind="stable")   # 并列时按下标定序
    return np.take_along_axis(raw, order, axis=1)


def logistic_fidelity(gamma_db: np.ndarray) -> np.ndarray:
    """Liu logistic 保真度 epsilon(gamma_dB)（设计稿 §2）。"""
    g = np.asarray(gamma_db, dtype=float)
    return A1 + (A2 - A1) / (1.0 + np.exp(-(C1 * g + C2)))


class ZhaoMaskEnv(ZhaoSemanticEnv):
    """ZhaoSemanticEnv 的掩码扩展：接口同名（reset/step/obs_dim/act_dim/decode_action）。"""

    def __init__(self, cfg, seed: int = 0):
        super().__init__(cfg, seed=seed)
        self.N = int(N_UNITS)
        self.S_star = float(S_STAR)
        self.lambda_Q = float(LAMBDA_Q)
        # 权重在 reset(K) 时按 K 生成；与信道 RNG 独立（单独 default_rng(2026)）
        self.w = None
        self.W = None
        self.w_tilde = None
        self.w_min = None
        self.w_max = None
        # 上一拍保留下来的语义质量占比 q；reset 时视为 1（无掩码）
        self.q_prev = None

    # ---------------- 维度 ----------------
    @property
    def obs_dim(self) -> int:
        # feat(K)+a_prev(K)+rho_prev(K)+gap(K)+q_prev(K)+glob(3) = 5K+3
        return 5 * self.K + 3

    @property
    def act_dim(self) -> int:
        return 3 * self.K + 1

    # ---------------- 权重 / 掩码 / 质量 / R-SNR ----------------
    def _build_weights(self, K: int) -> None:
        """按当前 K 生成固定 w（行降序）并缓存 W、归一化权重与阈值上下界。"""
        self.w = make_weights(K, self.N, WEIGHT_SEED)
        self.W = self.w.sum(axis=1)
        self.w_tilde = self.w / self.W[:, None]
        self.w_min = self.w[:, -1].copy()    # w_(N)：无掩码阈值下界
        self.w_max = self.w[:, 0].copy()     # w_(1)：只留 top1 的阈值上界

    def rule_info(self, g0: np.ndarray | None = None) -> dict:
        """R-SNR 规则：返回 theta_R、f*、M* 与 gamma_dB（设计稿 §3）。"""
        if g0 is None:
            g0 = self.channel.snr_linear(1.0)
        g0 = np.broadcast_to(np.maximum(np.asarray(g0, dtype=float), 1e-12), (self.K,))
        gamma_db = 10.0 * np.log10(g0)
        # f* = min(1, 10^((gamma_dB-gamma_sem)/10)) = min(1, gamma_lin/gamma_sem_lin)
        f_star = np.minimum(1.0, 10.0 ** ((gamma_db - GAMMA_SEM_DB) / 10.0))
        # 取保留单元数 M* = min(N, max(1, floor(N f*)))；theta_R = w_(M*)
        M_star = np.clip(np.floor(self.N * f_star).astype(int), 1, self.N)
        theta_R = self.w[np.arange(self.K), M_star - 1]
        return {
            "theta": theta_R.copy(),
            "f_star": f_star,
            "M_star": M_star,
            "gamma_db": gamma_db,
        }

    def theta_rule(self, g0: np.ndarray | None = None) -> np.ndarray:
        """R-SNR 自适应阈值 theta^R（K 维）。"""
        return self.rule_info(g0)["theta"]

    def mask_from_theta(self, theta: np.ndarray) -> dict:
        """阈值 theta(K) -> 掩码 m、q、f、M、N_eff；theta 先按用户 clip 到上下界。"""
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if theta.size != self.K:
            raise ValueError(f"theta 维度应为 {self.K}，收到 {theta.size}")
        theta = np.clip(theta, self.w_min, self.w_max)
        m = self.w >= theta[:, None]                 # (K,N) bool
        M = m.sum(axis=1).astype(int)
        q = (m * self.w).sum(axis=1) / self.W
        f = M.astype(float) / self.N
        return {
            "m": m, "q": q, "f": f, "M": M,
            "N_eff": self.N * q, "theta": theta,
        }

    def fidelity(self, gamma_db: np.ndarray, f: np.ndarray):
        """由 gamma_dB 与保留比例 f 算 (Q, gamma_eff,dB)（设计稿 §2）。"""
        gamma_db = np.asarray(gamma_db, dtype=float)
        f = np.asarray(f, dtype=float)
        gamma_eff_db = gamma_db - 10.0 * np.log10(f)   # 保留下来的符号功率升 1/f
        Q = logistic_fidelity(gamma_eff_db)
        return Q, gamma_eff_db

    # ---------------- 观测 ----------------
    def _obs(self) -> np.ndarray:
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        gamma_db = 10.0 * np.log10(g0)
        feat = np.log10(g0) / 10.0
        a_prev = (np.zeros(self.K) if self.a_prev is None
                  else np.asarray(self.a_prev) / max(self.r_0c_prev, 1e-9))
        rho_prev = (np.ones(self.K) if self.rho_prev is None
                    else np.asarray(self.rho_prev))
        # 新增：SNR 缺口（0~1）与上一拍保留质量占比
        gap = np.clip((GAMMA_SEM_DB - gamma_db) / 20.0, 0.0, 1.0)
        q_prev = (np.ones(self.K) if self.q_prev is None
                  else np.asarray(self.q_prev, dtype=float))
        # 原全局 3 维：仍为 feat / a_prev / rho_prev 的均值，移到末尾
        glob = np.array([float(np.mean(feat)), float(np.mean(a_prev)),
                         float(np.mean(rho_prev))])
        return np.concatenate([feat, a_prev, rho_prev, gap, q_prev,
                               glob]).astype(np.float32)

    # ---------------- 重置 / 推进 ----------------
    def reset(self, K: int | None = None, speed_kmh: float | None = None,
              override: dict | None = None) -> np.ndarray:
        Kk = int(K if K is not None else self.cfg["experiment"]["num_users_default"])
        self._build_weights(Kk)      # 先按 K 建 w，旧环境 reset 会调用本类 _obs
        self.q_prev = None            # reset 时 q_prev = 1（_obs 中按 ones 处理）
        return super().reset(Kk, speed_kmh, override=override)

    def step(self, a_raw: np.ndarray):
        par = self.decode_action(a_raw)
        g0 = np.maximum(self.channel.snr_linear(1.0), 1e-12)
        gamma_db = 10.0 * np.log10(g0)

        # 计算负载与 RSMA 速率：与旧环境逐行一致（式 (10)(11)(4)(5)(6)）
        p_comp = self.p.p0 * float(np.sum(self.p.load(par["rho"])))
        P_tx = max(self.p.P_max - p_comp, 1e-6)
        p_c = par["p_c_frac"] * P_tx
        p_k = (P_tx - p_c) / max(self.K, 1)
        r_c, r_p, r_0c = self.p.rsma_rates(g0, p_c, np.full(self.K, p_k))
        a = par["a_frac"] * r_0c
        c = self.p.semantic_rate(a, r_p, par["rho"])

        # 掩码层：m -> q,f -> c^mask；Q 由 gamma_eff,dB = gamma_dB - 10log10(f)
        mask = self.mask_from_theta(par["theta"])
        q, f = mask["q"], mask["f"]
        c_mask = c * q
        Q, gamma_eff_db = self.fidelity(gamma_db, f)

        power = self.p.power_used(p_c, np.full(self.K, p_k), par["rho"])
        cmin_masked = float(np.min(c_mask))
        pen_c = 5.0 * max(0.0, self.p.c_min - cmin_masked) / self.p.c_min
        pen_p = 5.0 * max(0.0, power - self.p.P_max) / self.p.P_max
        pen_q = self.lambda_Q * float(np.sum(np.maximum(self.S_star - Q, 0.0))) \
            / (self.K * self.S_star)
        reward = float(np.sum(c_mask)) / self.c_scale - 1.0 - pen_c - pen_p - pen_q

        self.channel.step(self.slot_s)
        self.t += 1
        self.a_prev = a
        self.rho_prev = par["rho"]
        self.r_0c_prev = max(r_0c, 1e-9)
        self.q_prev = q.copy()      # 下一拍观测的 q_prev
        done = self.t >= self.episode_len
        q_ok_users = Q >= self.S_star - 1e-9
        info = {
            # 掩码口径的速率指标（设计稿 §4：sum_c / c_min / c_min_ok 按 c^mask）
            "sum_c": float(np.sum(c_mask)),
            "sum_c_base": float(np.sum(c)),
            "c": c,
            "c_mask": c_mask,
            "c_min": cmin_masked,
            "c_min_base": float(np.min(c)),
            "c_min_ok": bool(np.all(c_mask >= self.p.c_min - 1e-6)),
            # 掩码/质量字段
            "q": q,
            "f": f,
            "M": mask["M"],
            "N_eff": mask["N_eff"],
            "theta": par["theta"],
            "theta_R": par["theta_R"],
            "u_theta": par["u_theta"],
            "Q": Q,
            "Q_ok": bool(np.all(q_ok_users)),
            "Q_ok_user": q_ok_users,
            "gamma_db": gamma_db,
            "gamma_eff_db": gamma_eff_db,
            # 旧字段（保持同名；power 等物理量与旧环境一致）
            "power": power,
            "r_0c": r_0c,
            "a": a,
            "rho": par["rho"],
            "p_c_frac": par["p_c_frac"],
            "reward": float(reward),
            "pen_c": float(pen_c),
            "pen_p": float(pen_p),
            "pen_q": float(pen_q),
        }
        return self._obs(), float(reward), done, info

    # ---------------- 动作解码 ----------------
    def decode_action(self, a_raw: np.ndarray) -> dict:
        """3K+1 动作解码；2K+1 旧动作自动补 u_theta=-3（无掩码）。

        动作布局与旧环境前 2K+1 维完全一致：
            a[0]              -> p_c_frac（sigmoid 映射到 [rho_c_min, rho_c_max]）
            a[1:1+K]          -> a 的 softmax logits（a_k = softmax·r_0c）
            a[1+K:1+2K]       -> rho 的 logits（rho_k in [rho_min, 1]）
            a[1+2K:1+3K]      -> u_theta（裁剪到 [-3,3]）
        theta = clip(theta_R + u_theta/3, w_(N), w_(1))；u=-3 无掩码、u=0 即 R-SNR。
        """
        K = self.K
        if self.w is None or K <= 0:
            raise RuntimeError("ZhaoMaskEnv 需先 reset(K, speed) 再 decode_action/step")
        a_in = np.asarray(a_raw, dtype=float).reshape(-1)
        if a_in.size == 2 * K + 1:
            # 旧基线（Even、Zhao-Ref+、旧 DDPG）的 2K+1 动作：补 u=-3 → 无掩码
            a = np.concatenate([a_in, np.full(K, -3.0)])
        elif a_in.size == 3 * K + 1:
            a = a_in.copy()
        else:
            raise ValueError(
                f"动作维度应为 {self.act_dim}=3K+1（或旧版 2K+1={2 * K + 1}，"
                f"自动补 u_theta=-3），收到 {a_in.size}")
        a = np.nan_to_num(a, nan=0.0, posinf=3.0, neginf=-3.0)
        a = np.clip(a, -3.0, 3.0)

        p_c_frac = self.rho_c_min + (self.rho_c_max - self.rho_c_min) / (
            1.0 + np.exp(-a[0]))
        a_logit = a[1:1 + K]
        rho_logit = a[1 + K:1 + 2 * K]
        a_frac = np.exp(a_logit - np.max(a_logit))
        a_frac = a_frac / max(float(np.sum(a_frac)), 1e-9)
        rho = self.p.rho_min + (1.0 - self.p.rho_min) / (1.0 + np.exp(-rho_logit))

        u_theta = a[1 + 2 * K:1 + 3 * K]
        theta_R = self.theta_rule()                     # 当前拍的 R-SNR 锚点
        theta = np.clip(theta_R + u_theta / 3.0, self.w_min, self.w_max)
        return {
            "p_c_frac": float(p_c_frac),
            "a_frac": a_frac,
            "rho": rho,
            "u_theta": u_theta,
            "theta_R": theta_R,
            "theta": theta,
        }
