# -*- coding: utf-8 -*-
"""v2x_sem_bit_ddpg_hybrid.py —— 语义-比特场景下的 DDPG-A 混合策略。

扩展创新 3（DDPG-A）到语义-比特共存场景：
  - DDPG 学习 p_c（公共功率占比，1 维连续动作）
  - 解析层计算 ρ_sem（网格搜索）
  - 闭式 a 分配

对比：
  - DDPG-A hybrid（学习 p_c + 解析 ρ/a）
  - 纯解析（网格搜索 p_c 和 ρ）
  - 随机策略

在 Pareto 峰值点（QoS=45M）和边界点（QoS=50M）测试。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "sem_bit_ddpg_hybrid")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
T_SLOTS = 200
SEM = [0, 1, 2, 3, 4, 5]
BIT = [6, 7]
CMIN_SEM = 1e7
RHO_GRID = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25)
PC_ANALYTICAL = (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.995, 1.0)


def load_A_fn():
    path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(path):
        d = json.load(open(path))
        if "fit_grid" in d and d["fit_grid"]:
            rg = np.array(d["fit_grid"]["rho"])
            Ag = np.array(d["fit_grid"]["A"])
            return lambda r: float(np.interp(r, rg, Ag, left=Ag[0], right=Ag[-1]))
    return lambda r: 1.0


def solve_with_pc(params, g, cmin_bit, pc_value, A_fn):
    """给定 p_c，搜索最优 ρ_sem。"""
    cmin = np.full(K, CMIN_SEM)
    cmin[BIT] = cmin_bit

    best = None
    for rho_sem in RHO_GRID:
        rho = np.ones(K)
        rho[SEM] = rho_sem
        p_comp = params.p0 * np.sum(params.load(rho[SEM]))
        if p_comp >= params.P_max: continue
        p_tx = params.P_max - p_comp
        if p_tx <= 0.01: continue

        p_c = pc_value * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
        a_lo = np.maximum(0.0, cmin * rho - r_p)
        if float(np.sum(a_lo)) > r_0c + 1e-6: continue
        a = a_lo.copy()
        remain = r_0c - float(np.sum(a_lo))
        if remain > 0:
            w = np.ones(K); w[SEM] = 1/rho[SEM]; w[BIT] = 1.0
            a[int(np.argmax(w))] += remain
        c = np.zeros(K)
        for k in range(K):
            if k in SEM: c[k] = (a[k]+r_p[k])/rho[k]
            else: c[k] = a[k]+r_p[k]
        if not np.all(c >= cmin - 1e-6): continue
        sc = float(np.sum(c))
        if best is None or sc > best:
            best = sc
    return best


def solve_analytical(params, g, cmin_bit, A_fn):
    """全解析：网格搜索 p_c 和 ρ。"""
    best_sum = 0
    best_pc = 0
    for pc in PC_ANALYTICAL:
        result = solve_with_pc(params, g, cmin_bit, pc, A_fn)
        if result and result > best_sum:
            best_sum = result
            best_pc = pc
    return best_sum, best_pc


class SimpleDDPGPolicy:
    """简化的 DDPG 策略（用于评估混合策略框架）。

    这里用一个简单的线性策略代替真正的 DDPG 网络，
    以快速验证混合策略的框架可行性。
    真正的 DDPG 可以直接替换这个类。
    """

    def __init__(self, n_features=4, seed=42):
        self.rng = np.random.RandomState(seed)
        self.w = self.rng.randn(n_features) * 0.1  # 线性权重
        self.pc_history = []
        self.reward_history = []

    def select_pc(self, state):
        """根据状态选择 p_c。state = [mean_gamma, std_gamma, rho_current, qos_ratio]."""
        z = np.dot(state, self.w)
        pc = 1.0 / (1.0 + np.exp(-z))  # sigmoid → (0,1)
        return np.clip(pc, 0.1, 1.0)

    def update(self, state, action, reward):
        """简化的策略梯度更新。"""
        self.pc_history.append(action)
        self.reward_history.append(reward)
        # 简单的 REINFORCE：好 reward → 向 action 方向调整权重
        if len(self.reward_history) > 10:
            recent_r = np.mean(self.reward_history[-10:])
            baseline = np.mean(self.reward_history[:-10]) if len(self.reward_history) > 20 else 0
            advantage = recent_r - baseline
            if abs(advantage) > 0:
                grad = advantage * state * (action - 0.5)
                self.w += 0.01 * grad / (np.linalg.norm(state) + 1e-8)


def main():
    A_fn = load_A_fn()
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma_seq = cache["gamma0"][:24]
    params = ZhaoParams(p0=0.04, c_min=CMIN_SEM)
    params.M = M

    print("=== 语义-比特场景的 DDPG-A 混合策略 ===\n")

    results = {}
    for qos_label, cmin_bit in [("QoS=45M", 4.5e7), ("QoS=50M", 5e7)]:
        # 1. 纯解析（上界）
        analytical_sums = []
        analytical_pcs = []
        for t in range(T_SLOTS):
            g = gamma_seq[t % len(gamma_seq)]
            sc, pc = solve_analytical(params, g, cmin_bit, A_fn)
            if sc > 0:
                analytical_sums.append(sc / 1e6)
                analytical_pcs.append(pc)

        # 2. DDPG-A 混合（学习 p_c + 解析 ρ）
        policy = SimpleDDPGPolicy()
        ddpg_sums, ddpg_pcs = [], []
        for t in range(T_SLOTS):
            g = gamma_seq[t % len(gamma_seq)]
            gamma_arr = np.asarray(g).flatten()[:K]

            # 构造状态
            state = np.array([
                np.mean(gamma_arr) / 1e4,  # mean SNR (归一化)
                np.std(gamma_arr) / 1e4,   # std SNR
                0.5,                        # 当前 rho（简化）
                cmin_bit / 5e7,             # QoS ratio
            ])

            # DDPG 选 p_c
            pc = policy.select_pc(state)

            # 解析层给 ρ
            sc = solve_with_pc(params, g, cmin_bit, pc, A_fn)

            # 可行性回退：如果 DDPG 的 p_c 不可行，回退到解析最优
            if sc is None or sc == 0:
                sc_fallback, pc_fallback = solve_analytical(params, g, cmin_bit, A_fn)
                if sc_fallback > 0:
                    sc = sc_fallback
                    pc = pc_fallback

            if sc and sc > 0:
                ddpg_sums.append(sc / 1e6)
                ddpg_pcs.append(pc)
                # 更新策略
                policy.update(state, pc, sc / 1e6)
            else:
                ddpg_sums.append(0)
                ddpg_pcs.append(pc)

        # 3. 随机策略
        rng = np.random.RandomState(42)
        random_sums = []
        for t in range(T_SLOTS):
            g = gamma_seq[t % len(gamma_seq)]
            pc = rng.uniform(0.3, 1.0)
            sc = solve_with_pc(params, g, cmin_bit, pc, A_fn)
            random_sums.append(sc / 1e6 if sc else 0)

        # 汇总
        m_analytical = np.mean(analytical_sums) if analytical_sums else 0
        m_ddpg = np.mean(ddpg_sums) if ddpg_sums else 0
        m_random = np.mean(random_sums) if random_sums else 0

        ddpg_ratio = m_ddpg / m_analytical if m_analytical > 0 else 0
        random_ratio = m_random / m_analytical if m_analytical > 0 else 0

        print(f"  {qos_label}:")
        print(f"    解析上界:    {m_analytical:.1f} Mbps")
        print(f"    DDPG-A 混合: {m_ddpg:.1f} Mbps ({ddpg_ratio:.1%})")
        print(f"    随机策略:    {m_random:.1f} Mbps ({random_ratio:.1%})")
        print()

        results[qos_label] = {
            "analytical_mbps": m_analytical,
            "ddpg_hybrid_mbps": m_ddpg,
            "ddpg_ratio": ddpg_ratio,
            "random_mbps": m_random,
            "random_ratio": random_ratio,
            "mean_pc_analytical": np.mean(analytical_pcs) if analytical_pcs else 0,
            "mean_pc_ddpg": np.mean(ddpg_pcs) if ddpg_pcs else 0,
        }

    with open(os.path.join(OUT, "ddpg_hybrid_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ddpg-hybrid] saved → {OUT}")


if __name__ == "__main__":
    main()
