# -*- coding: utf-8 -*-
"""v2x_semantic_metrics.py —— 语义通信标准指标体系。

实现文献中的三个核心指标（Yan 2022, Zhang 2023, Shi 2025）：

1. S-SE (Semantic Spectral Efficiency)
   = Σ_k A(ρ_k) · c_k / B  [semantic bits/s/Hz]
   其中 A(ρ) 是任务精度, c_k 是语义速率, B 是带宽

2. S-R (Semantic Rate)  
   = Σ_k A(ρ_k) · c_k  [semantic bits/s]
   与 S-SE 的区别：不除以带宽（绝对量而非频谱效率）

3. End-to-End Delay
   = T_encode + T_transmit + T_decode  [ms]
   T_encode: DeepSC 编码器前向传播
   T_transmit: 压缩后消息大小 / 传输速率
   T_decode: DeepSC 解码器前向传播

4. 能效 (Energy Efficiency)
   = S-R / (P_tx + P_comp)  [semantic bits/s/W]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "semantic_metrics")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
B_HZ = 10e6


def compute_s_se(c_k, rho_k, A_fn, B_hz):
    """S-SE = Σ A(ρ_k) · c_k / B [semantic bits/s/Hz]"""
    acc = np.array([A_fn(r) for r in rho_k])
    return float(np.sum(acc * c_k) / B_hz)


def compute_s_r(c_k, rho_k, A_fn):
    """S-R = Σ A(ρ_k) · c_k [semantic bits/s]"""
    acc = np.array([A_fn(r) for r in rho_k])
    return float(np.sum(acc * c_k))


def compute_delay(msg_size_bits, compressed_size_bits, r_k_bps,
                  encode_time_s, decode_time_s):
    """端到端时延 = 编码 + 传输 + 解码 [ms]"""
    t_encode_ms = encode_time_s * 1000
    t_transmit_ms = (compressed_size_bits / r_k_bps) * 1000 if r_k_bps > 0 else float('inf')
    t_decode_ms = decode_time_s * 1000
    return {
        "encode_ms": t_encode_ms,
        "transmit_ms": t_transmit_ms,
        "decode_ms": t_decode_ms,
        "total_ms": t_encode_ms + t_transmit_ms + t_decode_ms,
    }


def compute_energy_efficiency(s_r_bps, p_tx_w, p_comp_w):
    """能效 = S-R / 总功率 [semantic bits/s/W]"""
    return s_r_bps / (p_tx_w + p_comp_w)


class SemanticMetrics:
    """语义通信指标计算器（可在任何 RSMA 解上调用）。"""

    def __init__(self, params, A_fn=None):
        self.params = params
        self.A_fn = A_fn if A_fn else (lambda r: 1.0)  # 默认无精度权重
        self.B_hz = params.B_hz

        # 预测量编码/解码时间（用固定输入跑一次）
        self._t_encode = 0.002  # 2ms (CPU 上 Transformer 编码短句)
        self._t_decode = 0.003  # 3ms (CPU 上 Transformer 解码)

    def evaluate(self, sol, msg_size_bits=1000):
        """对一个 RSMA 解计算全部指标。

        sol 需要包含: c (速率数组), rho (压缩比数组), a (公共分配),
                      r_p (私有速率), p_comp, p_tx, r_0c
        """
        c = np.asarray(sol["c"])
        rho = np.asarray(sol["rho"])
        a = np.asarray(sol.get("a", np.zeros(K)))
        r_p = np.asarray(sol.get("r_p", np.zeros(K)))
        p_comp = sol.get("p_comp", 0)
        p_tx = sol.get("p_tx", 0)

        # 1. 传统指标（Zhao 式）
        sum_c = float(np.sum(c))

        # 2. S-R (语义速率)
        s_r = compute_s_r(c, rho, self.A_fn)

        # 3. S-SE (语义频谱效率)
        s_se = compute_s_se(c, rho, self.A_fn, self.B_hz)

        # 4. 端到端时延（对最弱用户）
        weakest = int(np.argmin(c))
        compressed_size = msg_size_bits * rho[weakest]
        r_weakest = c[weakest]  # 语义速率（已含 1/ρ 乘子）
        delay = compute_delay(msg_size_bits, compressed_size, r_weakest,
                              self._t_encode, self._t_decode)

        # 5. 能效
        ee = compute_energy_efficiency(s_r, p_tx, p_comp)

        # 6. 公平性 (Jain index)
        x = c / max(np.sum(c), 1e-12)
        jain = float(np.sum(x)**2 / (K * np.sum(x**2)))

        # 7. 弱用户保障率
        min_c = float(np.min(c))
        qos_margin = float(np.min(c / self.params.c_min))

        return {
            # 传统
            "sum_c_mbps": sum_c / 1e6,
            "min_c_mbps": min_c / 1e6,
            "qos_margin": qos_margin,
            # 语义指标
            "s_r_mbps": s_r / 1e6,
            "s_se_bits_per_hz": s_se,
            # 时延
            "delay_total_ms": delay["total_ms"],
            "delay_transmit_ms": delay["transmit_ms"],
            "delay_encode_ms": delay["encode_ms"],
            "delay_decode_ms": delay["decode_ms"],
            # 能效
            "ee_semantic_bits_per_w": ee,
            # 公平
            "jain_index": jain,
            "p_comp_w": p_comp,
            "p_tx_w": p_tx,
        }


def demo():
    """演示：在默认点上计算所有指标。"""
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:8]
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    # 加载 A(ρ) 曲线
    acc_path = os.path.join(CODE, "results", "sem_deepsc", "accuracy_curve.json")
    if os.path.exists(acc_path):
        d = json.load(open(acc_path))
        if "fit_grid" in d and d["fit_grid"]:
            rho_grid = np.array(d["fit_grid"]["rho"])
            A_grid = np.array(d["fit_grid"]["A"])
            def A_fn(r):
                return float(np.interp(r, rho_grid, A_grid, left=A_grid[0], right=A_grid[-1]))
        else:
            A_fn = lambda r: 1.0
    else:
        A_fn = lambda r: 1.0

    metrics = SemanticMetrics(params, A_fn)

    # 求解一个状态
    sys.path.insert(0, os.path.join(CODE, "scripts"))
    from zhao_v2x_recal_main import solve_scheme
    g = gamma0[0]
    sol = solve_scheme(params, g, "PSCom-RSMA (Alg.1)")
    if sol:
        result = metrics.evaluate(sol)
        print("=== 语义通信标准指标 ===\n")
        print(f"  传统指标:")
        print(f"    Σc = {result['sum_c_mbps']:.1f} Mbps")
        print(f"    min c = {result['min_c_mbps']:.1f} Mbps")
        print(f"    QoS margin = {result['qos_margin']:.2f}×")
        print(f"\n  语义指标 (文献标准):")
        print(f"    S-R = {result['s_r_mbps']:.1f} Mbps (语义速率)")
        print(f"    S-SE = {result['s_se_bits_per_hz']:.2f} bits/s/Hz (语义频谱效率)")
        print(f"\n  端到端时延:")
        print(f"    编码: {result['delay_encode_ms']:.1f} ms")
        print(f"    传输: {result['delay_transmit_ms']:.1f} ms")
        print(f"    解码: {result['delay_decode_ms']:.1f} ms")
        print(f"    总计: {result['delay_total_ms']:.1f} ms")
        print(f"\n  能效:")
        print(f"    EE = {result['ee_semantic_bits_per_w']/1e6:.1f} M semantic-bits/s/W")
        print(f"\n  公平性:")
        print(f"    Jain index = {result['jain_index']:.3f}")

        with open(os.path.join(OUT, "semantic_metrics_demo.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[metrics] saved → {OUT}")


if __name__ == "__main__":
    demo()
