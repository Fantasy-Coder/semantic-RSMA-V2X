# -*- coding: utf-8 -*-
"""zhao.py —— 照抄 Zhao 2025 (TCOM, CR-RSMA) 的主干模型。

对应原文：
  · 1-layer RSMA 信号/速率：式 (2)(3)(4)(5)(6)(7)
  · 语义压缩比与语义速率：式 (8)(9)
  · 计算负载与计算功率：式 (10)(11)
  · 优化问题：式 (12a)–(12e)
  · 求解：Algorithm 1 + Theorem 1（式 (24)(26)），速率分配子问题在 MRT
    等功率下的闭式退化（式 (31)–(43)）

与原文的差异（论文必须写"本文设定/简化"）：
  1. 信道换成 V2X：3GPP UMa-NLOS + 车速 + 4 天线 MRT；MRT 下
     |h_k^H w_i|² = p_i·γ0_k（等增益近似），故
        r_k^c = B·log2(1 + p_c·γ0_k / (Σ_i p_i·γ0_k + 1))
        r_k^p = B·log2(1 + p_k·γ0_k / (Σ_{i≠k} p_i·γ0_k + 1))
     γ0_k 由 channel.snr_linear(1.0) 给出（发射 1 W、独占全带宽的 SNR）。
  2. 波束 W 用 MRT + 等功率（Zhao §III-B 的 SCA 波束优化留作后续工作）；
     公共流功率占比 ρ_c 作为决策变量（对应 |w_0|² 的相对大小）。
  3. 原文未给的数值（p0、D、C_d、A_d、ρ_min、c_min）在 PARAMS 中标注"本文设定"。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ZhaoParams:
    """Zhao 2025 式 (12) 的全部参数。数值为原文未给时的"本文设定"。"""

    B_hz: float = 10e6            # 带宽（本文设定：C-V2X 10 MHz）
    P_max: float = 1.0            # 总功率上限 W（本文设定）
    p0: float = 0.005             # 计算功率系数 W（本文设定，原文只写 p0>0）
    #   取 0.005 的依据：K=8、ρ=ρ_min=0.25 时 p0·Σf(ρ)=0.124 W，约占总功率 12%，
    #   与式 (12a) 的"计算—通信功率挤占"量级一致；取 0.02 时该值 0.496 W（50%），
    #   压缩几乎吃掉一半发射功率，贪婪压缩反而把 r_0^c 压低（实测 sum_c 低于 Even）。
    rho_min: float = 0.25         # 压缩比下界（本文设定）
    c_min: float = 2.0e5          # 每用户最小语义速率 bps（本文设定，0.2 Mbps）
    # 计算负载 f(ρ) 的 D 段分段线性（式 (10)）：
    #   C = [C0=1, C1, ..., CD]，f(ρ)=A_d ρ+B_d for C_d < ρ <= C_{d-1}
    #   取 f(1)=1、段间连续 ⇒ B_d 由 A_d 与 C_d 反解（见 __post_init__）
    C: tuple = (1.0, 0.70, 0.40, 0.25)      # 本文设定（D=3 段）
    A: tuple = (-1.0, -3.0, -6.0)           # 本文设定（A_d<0，越压越陡）
    # 公共流功率占比（对应 |w_0|²/P）的搜索范围
    rho_c_min: float = 0.02
    rho_c_max: float = 0.60
    B_seg: np.ndarray = field(init=False)

    def __post_init__(self):
        # 由 f(1)=1 与段间连续反解 B_d（保证与式 (10) 的 B_d>0、连续连接一致）
        B = np.zeros(len(self.A))
        B[0] = 1.0 - self.A[0] * self.C[0]
        for d in range(1, len(self.A)):
            B[d] = self.A[d - 1] * self.C[d] + B[d - 1] - self.A[d] * self.C[d]
        self.B_seg = B

    # ---------------- 式 (10)：计算负载 ----------------
    def load(self, rho: np.ndarray) -> np.ndarray:
        """分段线性 f(ρ)（逐段取 A_d ρ + B_d）。"""
        r = np.asarray(rho, dtype=float)
        out = np.empty_like(r)
        for i, rk in enumerate(np.atleast_1d(r)):
            d = self.segment(rk)
            out.flat[i] = self.A[d] * rk + self.B_seg[d]
        return out.reshape(np.shape(r))

    def segment(self, rho: float) -> int:
        """返回 ρ 所在的段号 d（0-based，对应 A[d]/B[d]）。"""
        for d in range(len(self.A)):
            if self.C[d + 1] < rho <= self.C[d]:
                return d
        return len(self.A) - 1

    # ---------------- 式 (4)(5)(6)：RSMA 速率 ----------------
    def rsma_rates(self, gamma0: np.ndarray, p_c: float, p_k: np.ndarray):
        """返回 (r_c 公共流逐用户速率, r_p 私有流速率, r_0c=min_k r_c)，单位 bps。"""
        g = np.asarray(gamma0, dtype=float)
        p = np.asarray(p_k, dtype=float)
        intr_all = float(np.sum(p)) * g            # 公共流译码时的全部私有干扰
        r_c = self.B_hz * np.log2(1.0 + p_c * g / (intr_all + 1.0))
        others = float(np.sum(p)) - p              # 私有流译码时的其他用户干扰
        r_p = self.B_hz * np.log2(1.0 + p * g / (others * g + 1.0))
        return r_c, r_p, float(np.min(r_c))

    # ---------------- 式 (9)：语义速率 ----------------
    def semantic_rate(self, a: np.ndarray, r_p: np.ndarray, rho: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=float) + np.asarray(r_p, dtype=float)) / np.asarray(rho, dtype=float)

    # ---------------- 功率核算（式 (12a)） ----------------
    def power_used(self, p_c: float, p_k: np.ndarray, rho: np.ndarray) -> float:
        return float(p_c + np.sum(p_k) + self.p0 * np.sum(self.load(rho)))

    # ---------------- 式 (24)(26)：算法 1 的贪婪压缩比 ----------------
    def greedy_rho(self, a: np.ndarray, r_p: np.ndarray, p_c: float,
                   p_k: np.ndarray, n_pass: int = 3) -> np.ndarray:
        """照抄 Algorithm 1：按 R_k=a_k+r_k^p 从强到弱，逐用户用定理 1 定 ρ_k。"""
        a = np.asarray(a, dtype=float)
        r_p = np.asarray(r_p, dtype=float)
        p_tx = float(p_c + np.sum(p_k))
        # 式 (23) 初始化：ρ_k = min{(a_k+r_p,k)/c_min, C_{D-1}=1}
        rho = np.clip(np.minimum((a + r_p) / max(self.c_min, 1e-9), 1.0),
                      self.rho_min, 1.0)
        order = np.argsort(-(a + r_p))                # 强 → 弱
        for _ in range(n_pass):
            for k in order:
                d = self.segment(rho[k])              # 式 (17)(19)：段由当前 ρ 定
                # 式 (26)：留给用户 k 的计算功率
                comp_others = self.p0 * float(
                    np.sum([self.A[self.segment(rho[i])] * rho[i] + self.B_seg[self.segment(rho[i])]
                            for i in range(len(rho)) if i != k]))
                P_k = self.P_max - p_tx - comp_others
                # 定理 1（式 (24)）
                need_hi = self.p0 * (self.A[d] * self.C[d + 1] + self.B_seg[d])
                if P_k >= need_hi:
                    rho_k = self.C[d + 1]
                else:
                    rho_k = (P_k / self.p0 - self.B_seg[d]) / self.A[d]
                # 式 (20b)：c_k ≥ c_min ⇒ ρ_k ≤ (a_k+r_k^p)/c_min
                rho_k = min(rho_k, (a[k] + r_p[k]) / max(self.c_min, 1e-9))
                rho[k] = float(np.clip(rho_k, self.rho_min, 1.0))
        return rho

    # ---------------- 式 (31)–(43) 的 MRT 退化：最优公共速率分配 ----------------
    def optimal_a(self, rho: np.ndarray, r_p: np.ndarray, r_0c: float) -> np.ndarray:
        """给定 ρ、r_p、r_0c：a_k 下界由式 (12e) 定，余额给 1/ρ_k 最大者。"""
        rho = np.asarray(rho, dtype=float)
        r_p = np.asarray(r_p, dtype=float)
        a_lo = np.maximum(0.0, self.c_min * rho - r_p)
        if float(np.sum(a_lo)) > r_0c + 1e-6:
            return None                                # 不可行
        a = a_lo.copy()
        k_best = int(np.argmax(1.0 / rho))
        a[k_best] += r_0c - float(np.sum(a_lo))
        return a

    # ---------------- 交替优化（本文的参照解，照 Zhao 的两子问题交替） ----------------
    def solve(self, gamma0: np.ndarray, rho_c: float = 0.2, n_iter: int = 6):
        """参照解：固定 MRT 等功率，交替 {ρ 用算法 1} 与 {a 用闭式}。"""
        g = np.asarray(gamma0, dtype=float)
        K = len(g)
        P_avail = self.P_max
        p_c = rho_c * P_avail
        p_k = np.full(K, (P_avail - p_c) / K)
        r_c, r_p, r_0c = self.rsma_rates(g, p_c, p_k)
        a = np.full(K, r_0c / K)
        rho = np.ones(K)
        for _ in range(n_iter):
            rho = self.greedy_rho(a, r_p, p_c, p_k)
            # 压缩功耗占掉发射功率后，重新均分（与 Eq.(12a) 一致）
            p_comp = self.p0 * float(np.sum(self.load(rho)))
            P_tx = max(self.P_max - p_comp, 1e-6)
            p_c = rho_c * P_tx
            p_k = np.full(K, (P_tx - p_c) / K)
            r_c, r_p, r_0c = self.rsma_rates(g, p_c, p_k)
            a_new = self.optimal_a(rho, r_p, r_0c)
            if a_new is None:
                # 不可行：把 ρ 抬到可行（c_k≥c_min 的下界），再试一次
                rho = np.clip((r_p + r_0c / K) / max(self.c_min, 1e-9), self.rho_min, 1.0)
                a_new = self.optimal_a(rho, r_p, r_0c)
                if a_new is None:
                    a_new = np.full(K, r_0c / K)
            a = a_new
        c = self.semantic_rate(a, r_p, rho)
        return {
            "a": a, "rho": rho, "p_c": p_c, "p_k": p_k,
            "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
            "c": c, "sum_c": float(np.sum(c)),
            "power": self.power_used(p_c, p_k, rho),
            "c_min_ok": bool(np.all(c >= self.c_min - 1e-6)),
        }
