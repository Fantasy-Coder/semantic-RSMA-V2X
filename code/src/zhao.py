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
    # 公共流功率占比 p_c/P_tx 的可取值范围。
    # 2026-12-18 起放宽为 [0,1]：Zhao 原文的公共/私有功率分配由 W 决定，p_c 可在 [0,P_tx] 内任取；
    # 旧版 [0.02,0.60] 是把 p_c 上限压到 0.60（再被 ±3 logit clip 压到 0.5725），
    # 导致高 SNR 场景下 RSMA 的最优解（常 p_c→0.8–0.95 或 →1=NOMA）被截断。
    rho_c_min: float = 0.0
    rho_c_max: float = 1.0
    # 天线数 M：用于 MRT 独立瑞利下的干扰期望修正。
    #   MRT 波束 w_i = sqrt(p_i) h_i/||h_i||：|h_k^H w_i|² = p_i |h_k^H h_i|²/||h_i||²，
    #   独立瑞利 h 下 E|h_k^H h_i|²/||h_i||² = 1，而 γ0_k = ||h_k||²/σ² = M·(PL·N0B)⁻¹，
    #   故按 γ0 归一后，其他用户的私有流干扰 = p_i·γ0_k / M。
    #   `interference_exact=False` 时退回中期"等增益最坏假设" p_i·γ0_k（用于对照）。
    M: int = 4
    interference_exact: bool = True
    # c_min 可行性投影（2026-12-19）：给定 ρ 与当前信道，若 Σ_k[c_min·ρ_k − r_k^p]_+ ≤ r_0^c，
    #   把动作给出的 a 投影为 a_k = a_lo,k + (r_0^c − Σa_lo)·a_frac,k，从而**硬满足**式(12e)。
    #   默认关闭（不改变已有实验）；开时 zhao_env.step 内生效。
    repair_cmin: bool = False
    # 私有流功率分配 β：False = 等功率（P_tx−p_c)/K（动作 2K+1，历史口径）；
    #   True = β 为动作（softmax 归一，动作 3K+1）—— 扩展实验（2026-12-19）。
    dist_power: bool = False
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
        im = float(self.M) if self.interference_exact else 1.0
        intr_all = float(np.sum(p)) * g / im       # 公共流译码时的全部私有干扰
        r_c = self.B_hz * np.log2(1.0 + p_c * g / (intr_all + 1.0))
        others = float(np.sum(p)) - p              # 私有流译码时的其他用户干扰
        r_p = self.B_hz * np.log2(1.0 + p * g / (others * g / im + 1.0))
        return r_c, r_p, float(np.min(r_c))

    # ---------------- 式 (9)：语义速率 ----------------
    def semantic_rate(self, a: np.ndarray, r_p: np.ndarray, rho: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=float) + np.asarray(r_p, dtype=float)) / np.asarray(rho, dtype=float)

    # ---------------- 功率核算（式 (12a)） ----------------
    def power_used(self, p_c: float, p_k: np.ndarray, rho: np.ndarray) -> float:
        return float(p_c + np.sum(p_k) + self.p0 * np.sum(self.load(rho)))

    # ---------------- 式 (24)(26)：算法 1 的贪婪压缩比 ----------------
    def greedy_rho(self, a: np.ndarray, r_p: np.ndarray, p_tx: float) -> np.ndarray:
        """照抄 Algorithm 1（单趟）。与 2026-12-18 首版的差异（按审计结论修）：

        1) 传入的 `p_tx` 是**给定的发射功率**（不含计算功耗），可用计算功率
           预算 = P_max − p_tx；不再在函数内由 p_comp 反推 p_tx（旧版代入后
           P_k ≡ 自己的计算功耗，定理 1 条件恒成立 ⇒ ρ 被一路压到 ρ_min）。
        2) 按式 (17)(18)(19) 先由初始 ρ 定段 D_k，并**在该段内**用式 (24) 更新
           （单趟，强→弱），不再每趟重判段（旧版会跨段、A_d/B_d 与 ρ 不匹配）。
        3) 式 (23) 的初始化用 C_{D_k−1}（段上界），不是常数 1.0。
        """
        a = np.asarray(a, dtype=float)
        r_p = np.asarray(r_p, dtype=float)
        K = len(a)
        # 式 (23) 初始化：ρ_k = min{(a_k+r_p,k)/c_min, C_{D_k−1}}
        rho0 = np.clip(np.minimum((a + r_p) / max(self.c_min, 1e-9), 1.0),
                       self.rho_min, 1.0)
        d_of = np.array([self.segment(float(x)) for x in rho0])
        rho = np.array([min(float(rho0[k]), self.C[int(d_of[k])]) for k in range(K)])
        rho = np.clip(rho, self.rho_min, 1.0)
        budget = max(self.P_max - float(p_tx), 0.0)
        order = np.argsort(-(a + r_p))                 # 式 (21)(22)：强 → 弱
        for k in order:
            d = int(d_of[k])
            comp_others = self.p0 * float(sum(
                self.A[int(d_of[i])] * rho[i] + self.B_seg[int(d_of[i])]
                for i in range(K) if i != k))               # 式 (26)
            P_k = budget - comp_others
            need_hi = self.p0 * (self.A[d] * self.C[d + 1] + self.B_seg[d])
            if P_k >= need_hi:                              # 式 (24) 第一分支
                rho_k = self.C[d + 1]
            else:                                           # 式 (24) 第二分支
                rho_k = (P_k / self.p0 - self.B_seg[d]) / self.A[d]
            # 式 (20b)：c_k ≥ c_min ⇒ ρ_k ≤ (a_k+r_k^p)/c_min
            rho_k = min(rho_k, (a[k] + r_p[k]) / max(self.c_min, 1e-9))
            rho[k] = float(np.clip(rho_k, self.C[d + 1], self.C[d]))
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

    # ---------------- 单拍：给定 ρ 与发射功率，算 (p_c,p_k,rates) ----------------
    def _rates_for(self, g, rho_c, p_tx):
        K = len(g)
        p_c = rho_c * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = self.rsma_rates(g, p_c, p_k)
        return p_c, p_k, r_c, r_p, r_0c

    def _pack(self, g, rho, rho_c):
        """给定 ρ：先由功率约束定 p_tx=P_max−P_comp，再定 a 与 c。"""
        p_comp = self.p0 * float(np.sum(self.load(rho)))
        p_tx = max(self.P_max - p_comp, 1e-9)
        p_c, p_k, r_c, r_p, r_0c = self._rates_for(g, rho_c, p_tx)
        a = self.optimal_a(rho, r_p, r_0c)
        if a is None:
            return None
        c = self.semantic_rate(a, r_p, rho)
        return {
            "a": a, "rho": np.asarray(rho, dtype=float), "p_c": p_c, "p_k": p_k,
            "r_c": r_c, "r_p": r_p, "r_0c": r_0c, "c": c,
            "sum_c": float(np.sum(c)),
            "power": self.power_used(p_c, p_k, rho),
            "c_min_ok": bool(np.all(c >= self.c_min - 1e-6)),
        }

    # ---------------- 照 Zhao 的两子问题交替（算法 1 + 闭式 a） ----------------
    def solve(self, gamma0: np.ndarray, rho_c: float = 0.2, n_iter: int = 8):
        """参照解 1：照 Zhao 的两子问题交替（Algorithm 1 定 ρ + 式(31)–(43) 退化的闭式 a）。"""
        g = np.asarray(gamma0, dtype=float)
        K = len(g)
        rho = np.ones(K)
        p_tx = max(self.P_max - self.p0 * K * float(self.load(np.ones(1))[0]), 1e-9)
        a = None
        for _ in range(n_iter):
            p_c, p_k, r_c, r_p, r_0c = self._rates_for(g, rho_c, p_tx)
            a = self.optimal_a(rho, r_p, r_0c)
            if a is None:
                a = np.full(K, r_0c / K)
            rho = self.greedy_rho(a, r_p, p_tx)
            p_comp = self.p0 * float(np.sum(self.load(rho)))
            p_tx = max(self.P_max - p_comp, 1e-9)
        out = self._pack(g, rho, rho_c)
        if out is None:                     # 兜底：均匀 ρ=1，保证有解
            out = self._pack(g, np.ones(K), rho_c) or {
                "a": np.zeros(K), "rho": np.ones(K), "p_c": 0.0, "p_k": np.zeros(K),
                "r_c": np.zeros(K), "r_p": np.zeros(K), "r_0c": 0.0, "c": np.zeros(K),
                "sum_c": 0.0, "power": 0.0, "c_min_ok": False}
        return out

    # ---------------- 更强的数值参照解：ρ 坐标搜索 + 闭式 a ----------------
    def solve_coord(self, gamma0: np.ndarray, rho_c: float = 0.2, n_pass: int = 2):
        """参照解 2（本文数值求解，非 Zhao 原文算法）：逐用户在小网格上搜 ρ_k，
        其余用户固定、a 每次都用闭式最优；用于检查"算法 1 是否已接近最优"。
        """
        g = np.asarray(gamma0, dtype=float)
        K = len(g)
        grid = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)
        # 起点：均匀 ρ 里可行且最好的
        best = None
        for r in grid:
            cand = self._pack(g, np.full(K, r), rho_c)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
        if best is None:                      # 全部候选不可行（如 c_min 过大）：返回 None 由调用方回退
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
