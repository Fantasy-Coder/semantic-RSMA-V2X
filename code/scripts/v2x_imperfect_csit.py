# -*- coding: utf-8 -*-
"""v2x_imperfect_csit.py —— 不完美 CSIT 下的 RSMA 优势实验。

文献依据（Mao 2022 Fig.27/30、Clerckx 2021 Fig.13–15 的标准做法）：
  RSMA 的核心卖点 = 不完美 CSI 下的鲁棒性。
  当 BS 的信道估计有误差时：
  - 私有波束对不准 → 干扰增大 → 私有流性能下降
  - 公共流广播到所有用户，不依赖精确波束 → 鲁棒
  - 优化器自然增加 p_c → RSMA 优势显现

实验设计：
  1. 真实信道 h（V2X-LOS）
  2. 估计信道 h_est = h + α·n（BS 用于设计波束）
  3. W-opt 用 h_est 设计波束，实际速率用 h 计算
  4. 对比 RSMA vs SDMA vs NOMA 在不同 α 下的表现

α 的含义（Mao 2022 的标准参数化）：
  α = 0   → 完美 CSI
  α = 0.2 → 轻度误差
  α = 0.5 → 中等误差（Mao Fig.30 的展示案例）
  α = 0.8 → 重度误差
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import src.zhao_beam as zb  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402

OUT = os.path.join(CODE, "results", "csit_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
P_TX = 0.20  # 发射功率（计算后的剩余）
N_STATES = 24  # 信道状态数
ALPHAS = [0.0, 0.2, 0.5, 0.8]  # CSIT 不确定度
RHO = np.full(K, 0.4)  # 固定压缩比


def generate_channel(gamma0, M, seed=0):
    """从 SNR 生成信道向量。"""
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        # h_k ~ CN(0, γ_k I_M)，每用户有自己的 SNR
        g_arr = np.asarray(g).flatten()[:K]  # (K,)
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


def compute_rates(h_real, W, rho, params, K, p_c_frac):
    """用实际信道计算各方案速率。"""
    # W: (K+1, M) 波束矩阵 (w_0=common, w_1..w_K=private)
    # 归一化总功率
    total_power = np.sum(np.abs(W)**2)
    if total_power > P_TX:
        W = W * np.sqrt(P_TX / total_power)

    w0 = W[0]  # common beam
    w_priv = W[1:]  # private beams

    # 各用户收到的信号功率
    sig_common = np.abs(h_real @ w0.conj())**2  # (K,)
    # sig_priv[k,j] = |h_k^H w_j|²，对角线 [k,k] 是自己的信号
    sig_priv = np.abs(h_real @ w_priv.conj().T)**2  # (K,K)

    # 干扰
    interf_priv = np.zeros(K)
    for k in range(K):
        # 用户 k 的私有流：信号=w_priv[k]对h_k的增益，干扰=其他私有流+w0（已SIC掉）
        others = np.abs(h_real[k] @ w_priv.conj().T)**2
        others[k] = 0
        # 公共流先解码（SIC），对私有流无干扰
        interf_priv[k] = np.sum(others) + 1.0  # + noise

    # 私有流速率
    sinr_priv = np.array([sig_priv[k, k] / interf_priv[k] for k in range(K)])
    r_priv = params.B_hz * np.log2(1 + sinr_priv)

    # 公共流速率（所有用户解码 s_0）
    sinr_common = sig_common / (np.sum(sig_priv, axis=1) + 1.0)
    r_common = params.B_hz * np.log2(1 + sinr_common)
    r_0c = np.min(r_common)

    # 语义速率
    p_comp = params.p0 * np.sum(params.load(rho))
    a = params.optimal_a(rho, r_priv, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_priv, rho)
    return c


def run_imperfect_csit():
    """主实验。"""
    # 加载信道
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:N_STATES]

    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    # 生成真实信道（固定 seed 保证可重复）
    h_true = generate_channel(gamma0, M, seed=42)

    results = []
    print(f"{'α':>5} {'p_c':>8} {'RSMA':>10} {'SDMA':>10} {'NOMA':>10} "
          f"{'R/S':>6} {'R/N':>6} {'RSMA win':>8}")

    for alpha in ALPHAS:
        rng = np.random.RandomState(100 + int(alpha * 10))

        # 生成估计信道
        if alpha == 0:
            h_est = h_true.copy()
        else:
            # 信道估计误差 ∝ α × 信道平均范数
            h_norm = np.mean(np.abs(h_true)**2)
            err_std = np.sqrt(alpha * h_norm / 2)
            noise = (rng.randn(*h_true.shape) + 1j * rng.randn(*h_true.shape)) * err_std
            h_est = h_true + noise

        # 对每个状态：用 h_est 设计波束，用 h_true 评估
        rsma_sums, sdma_sums, noma_sums = [], [], []
        rsma_pcs = []

        for gi in range(min(12, N_STATES)):
            g = gamma0[gi]
            h_r = h_true[gi]
            h_e = h_est[gi]

            # --- RSMA W-opt ---
            # 用估计信道设计波束
            opt_r = zb.optimize(g, RHO, rho_c=0.3, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_r and opt_r.get("W") is not None:
                W_r = opt_r["W"]
                # 提取 p_c
                p_common = np.sum(np.abs(W_r[0])**2)
                p_total = np.sum(np.abs(W_r)**2)
                pc_frac = p_common / max(p_total, 1e-12)
                rsma_pcs.append(pc_frac)

                # 用真实信道评估
                c = compute_rates(h_r, W_r, RHO, params, K, pc_frac)
                if c is not None:
                    rsma_sums.append(np.sum(c) / 1e6)

            # --- SDMA W-opt (p_c = 0) ---
            opt_s = zb.optimize(g, RHO, rho_c=0.0, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_s and opt_s.get("W") is not None:
                W_s = opt_s["W"]
                c_s = compute_rates(h_r, W_s, RHO, params, K, 0.0)
                if c_s is not None:
                    sdma_sums.append(np.sum(c_s) / 1e6)

            # --- NOMA W-opt (p_c = 1) ---
            opt_n = zb.optimize(g, RHO, rho_c=1.0, params=params, h=h_e,
                               seed=gi, n_restarts=3, n_iter=150)
            if opt_n and opt_n.get("W") is not None:
                W_n = opt_n["W"]
                c_n = compute_rates(h_r, W_n, RHO, params, K, 1.0)
                if c_n is not None:
                    noma_sums.append(np.sum(c_n) / 1e6)

        # 汇总
        mr = np.mean(rsma_sums) if rsma_sums else 0
        ms = np.mean(sdma_sums) if sdma_sums else 0
        mn = np.mean(noma_sums) if noma_sums else 0
        pc = np.mean(rsma_pcs) if rsma_pcs else 0
        r_over_s = mr / ms if ms > 0 else 0
        r_over_n = mr / mn if mn > 0 else 0
        win = "✓" if r_over_s > 1.05 else ("≈" if r_over_s > 0.95 else "✗")

        print(f"{alpha:>5.1f} {pc:>8.1%} {mr:>10.1f} {ms:>10.1f} {mn:>10.1f} "
              f"{r_over_s:>6.2f}x {r_over_n:>6.2f}x {win:>8}")

        results.append({
            "alpha": alpha, "p_c": pc,
            "rsma_mbps": mr, "sdma_mbps": ms, "noma_mbps": mn,
            "rsma_over_sdma": r_over_s, "rsma_over_noma": r_over_n,
            "n_states": len(rsma_sums),
        })

    # 保存
    with open(os.path.join(OUT, "csit_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT, "csit_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"\n[csit] saved → {OUT}")
    return results


if __name__ == "__main__":
    run_imperfect_csit()
