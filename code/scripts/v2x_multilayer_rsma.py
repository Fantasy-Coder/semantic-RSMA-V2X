# -*- coding: utf-8 -*-
"""v2x_multilayer_rsma.py —— 多层级 RSMA：V2X 信息结构 → 流层级映射。

核心建模创新（文献空白 + 用户车道直觉的形式化）：
  传统 1-layer RSMA 只有一个公共流（广播给所有人）+ K 个私有流。
  但 V2X 的信息有天然的层级结构：
    Layer 0（全广播）：限速、红绿灯、天气 → 所有 K 辆车都需要
    Layer 1（组多播）：左车道前车减速 → 只有左车道的车需要
    Layer 2（点对点）：特定车辆的运动数据 → 只有后车需要

  多层级 RSMA 的数学：
    发送信号 x = Σ_{l=0}^{L} w_l s_l + Σ_{k=1}^{K} v_k u_k
    其中 s_l 是第 l 层公共消息（服务用户子集 G_l），u_k 是用户 k 的私有消息

    Layer l 的速率：r_l = min_{k ∈ G_l} B log₂(1 + |h_k^H w_l|²/interference)
    私有流速率：r_k^p = B log₂(1 + |h_k^H v_k|²/interference)

    SIC 顺序：先解 Layer 0（所有人）→ Layer 1（组成员）→ 私有流

  与 1-layer RSMA 的区别：
    1-layer: 公共流速率 = min over ALL users（被最差用户钳住）
    multi-layer: Layer 0 速率 = min over ALL，Layer 1 速率 = min over GROUP
    → 组内最差用户可能比全局最差用户好得多 → Layer 1 速率更高

  实验设计：
    对比 1-layer RSMA vs 2-layer RSMA（全广播+车道组播）vs SDMA
    在不同信息负载下的性能
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402

OUT = os.path.join(CODE, "results", "multilayer_rsma")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
B_HZ = 10e6
NOISE = 1.0


# ======================================================================
# 信道模型
# ======================================================================
def make_channel_h(gamma0, M, K, seed=0):
    rng = np.random.RandomState(seed)
    channels = []
    for g in gamma0:
        g_arr = np.asarray(g).flatten()[:K]
        h = (rng.randn(K, M) + 1j * rng.randn(K, M)) * np.sqrt(g_arr[:, None] / 2)
        channels.append(h)
    return np.array(channels)


# ======================================================================
# 多层级 RSMA 速率计算
# ======================================================================
def multilayer_rates(h, W_layers, W_priv, groups, K):
    """计算多层 RSMA 的速率。

    参数：
      h: (K, M) 信道
      W_layers: list of (M,) 各层公共波束
      W_priv: (K, M) 私有波束
      groups: list of list, groups[l] 是第 l 层的用户子集

    SIC 顺序：Layer 0 → Layer 1 → ... → 私有流
    """
    L = len(W_layers)
    r_layers = []

    for l in range(L):
        w_l = W_layers[l]
        G_l = groups[l]
        # 层 l 的信号功率（对组内每个用户）
        sig_l = np.array([np.abs(h[k] @ w_l.conj())**2 for k in G_l])

        # 层 l 的干扰：更高层（l+1..L-1）+ 私有流（还没被 SIC 掉）
        # 层 l 先被解码，所以只有 l+1 之后的层和私有流是干扰
        interference = np.zeros(len(G_l))
        for i, k in enumerate(G_l):
            interf = NOISE
            # 更高层的公共流
            for l2 in range(l + 1, L):
                w_l2 = W_layers[l2]
                interf += np.abs(h[k] @ w_l2.conj())**2
            # 私有流
            for j in range(K):
                interf += np.abs(h[k] @ W_priv[j].conj())**2
            interference[i] = interf

        # 层 l 速率 = min over 组内用户
        sinr_l = sig_l / interference
        r_l = B_HZ * np.log2(1 + np.min(sinr_l))
        r_layers.append(r_l)

    # 私有流速率（SIC 掉所有公共层后）
    r_priv = np.zeros(K)
    for k in range(K):
        sig_k = np.abs(h[k] @ W_priv[k].conj())**2
        interf_k = NOISE
        for j in range(K):
            if j != k:
                interf_k += np.abs(h[k] @ W_priv[j].conj())**2
        r_priv[k] = B_HZ * np.log2(1 + sig_k / interf_k)

    return r_layers, r_priv


# ======================================================================
# 车道分组模型
# ======================================================================
def make_lane_groups(K=8):
    """V2X 车道分组（用户的车道例子）。

    8 辆车，3 条车道：
      左车道: 车辆 0, 1
      中间车道: 车辆 2, 3
      右车道: 车辆 4, 5
      路肩/汇入: 车辆 6, 7
    """
    groups = [
        list(range(K)),          # Layer 0: 全广播（限速、红绿灯）
        [0, 1, 2, 3],            # Layer 1a: 左+中间车道（前车减速影响）
        [4, 5, 6, 7],            # Layer 1b: 右+路肩车道
    ]
    return groups


# ======================================================================
# 功率分配优化（简化版：网格搜索）
# ======================================================================
def optimize_multilayer(h, params, groups, K, M, P_tx=0.2, n_grid=10):
    """简化版多层功率优化：在波束固定（MRT）的假设下搜索功率分配。

    波束：Layer 0 用 MRT 对准组内最差用户，Layer 1 用 MRT 对准组内最差用户，
    私有流用 MRT 对准各用户。
    """
    L = len(groups)

    # MRT 波束
    W_layers = []
    for l in range(L):
        G_l = groups[l]
        # 对准组内最差用户的 MRT
        worst = G_l[np.argmin([np.sum(np.abs(h[k])**2) for k in G_l])]
        w = h[worst].conj() / np.linalg.norm(h[worst])
        W_layers.append(w)

    W_priv = np.zeros((K, M), dtype=complex)
    for k in range(K):
        W_priv[k] = h[k].conj() / np.linalg.norm(h[k])

    # 功率分配网格搜索
    best_sum = 0
    best_alloc = None

    # Layer 0 功率比例
    for p0_frac in np.linspace(0.05, 0.5, n_grid):
        # Layer 1 功率比例（平均分给各子层）
        remaining = 1.0 - p0_frac
        for p1_frac in np.linspace(0.05, remaining * 0.8, n_grid):
            # 私有流功率
            p_priv_frac = 1.0 - p0_frac - p1_frac
            if p_priv_frac < 0.05:
                continue

            # 分配功率
            W_layers_scaled = [w * np.sqrt(p0_frac * P_tx / L) if l == 0
                              else w * np.sqrt(p1_frac * P_tx / (L - 1))
                              for l, w in enumerate(W_layers)]
            W_priv_scaled = W_priv * np.sqrt(p_priv_frac * P_tx / K)

            # 计算速率
            r_layers, r_priv = multilayer_rates(h, W_layers_scaled, W_priv_scaled,
                                                groups, K)

            # 语义速率（简化：c_k = r_total_k / rho_k, rho=0.4）
            rho = 0.4
            # 用户 k 的总速率：来自所有包含 k 的层的份额 + 私有流
            c_sum = 0
            for k in range(K):
                r_k = r_priv[k]  # 私有流
                for l in range(L):
                    if k in groups[l]:
                        # 层 l 的速率按组内人数均分
                        r_k += r_layers[l] / len(groups[l])
                c_sum += r_k / rho

            if c_sum > best_sum:
                best_sum = c_sum
                best_alloc = {
                    "p_layer0": p0_frac, "p_layer1": p1_frac,
                    "p_priv": p_priv_frac,
                    "r_layers": [r / 1e6 for r in r_layers],
                    "r_priv_mbps": r_priv / 1e6,
                    "sum_c_mbps": c_sum / 1e6,
                }

    return best_alloc


# ======================================================================
# 1-layer RSMA 基线（对比用）
# ======================================================================
def optimize_1layer(h, params, K, M, P_tx=0.2, n_grid=10):
    """1-layer RSMA：只有一个全广播公共流 + K 个私有流。"""
    groups = [list(range(K))]  # 只有一个层：所有人

    W_common = h[np.argmin([np.sum(np.abs(h[k])**2) for k in range(K)])].conj()
    W_common = W_common / np.linalg.norm(W_common)

    W_priv = np.zeros((K, M), dtype=complex)
    for k in range(K):
        W_priv[k] = h[k].conj() / np.linalg.norm(h[k])

    best_sum = 0
    best_alloc = None
    for p_c_frac in np.linspace(0.05, 0.95, n_grid * 2):
        p_priv_frac = 1.0 - p_c_frac
        if p_priv_frac < 0.05:
            continue

        w0 = W_common * np.sqrt(p_c_frac * P_tx)
        W_priv_s = W_priv * np.sqrt(p_priv_frac * P_tx / K)

        # 计算速率
        W_layers = [w0]
        r_layers, r_priv = multilayer_rates(h, W_layers, W_priv_s, groups, K)

        rho = 0.4
        c_sum = 0
        for k in range(K):
            r_k = r_priv[k] + r_layers[0] / K  # 公共流均分
            c_sum += r_k / rho

        if c_sum > best_sum:
            best_sum = c_sum
            best_alloc = {
                "p_c": p_c_frac, "p_priv": p_priv_frac,
                "r_common_mbps": r_layers[0] / 1e6,
                "r_priv_mbps": r_priv / 1e6,
                "sum_c_mbps": c_sum / 1e6,
            }
    return best_alloc


# ======================================================================
# SDMA 基线
# ======================================================================
def optimize_sdma(h, K, M, P_tx=0.2):
    """SDMA：无公共流，全私有。"""
    W_priv = np.zeros((K, M), dtype=complex)
    for k in range(K):
        W_priv[k] = h[k].conj() / np.linalg.norm(h[k])
    W_priv = W_priv * np.sqrt(P_tx / K)

    r_priv = np.zeros(K)
    for k in range(K):
        sig = np.abs(h[k] @ W_priv[k].conj())**2
        interf = NOISE
        for j in range(K):
            if j != k:
                interf += np.abs(h[k] @ W_priv[j].conj())**2
        r_priv[k] = B_HZ * np.log2(1 + sig / interf)

    rho = 0.4
    c_sum = np.sum(r_priv / rho)
    return {"sum_c_mbps": c_sum / 1e6, "r_priv_mbps": r_priv / 1e6}


# ======================================================================
# 主实验
# ======================================================================
def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:24]
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    h_all = make_channel_h(gamma0, M, K, seed=42)
    groups = make_lane_groups(K)

    print("=== 多层级 RSMA vs 1-layer RSMA vs SDMA ===")
    print(f"分组: Layer 0 = all {K}, Layer 1a = {[0,1,2,3]}, Layer 1b = {[4,5,6,7]}")
    print()

    results = {"multilayer": [], "1layer": [], "sdma": []}

    for gi in range(min(16, len(gamma0))):
        h = h_all[gi]

        # 多层 RSMA
        ml = optimize_multilayer(h, params, groups, K, M)
        # 1-layer RSMA
        ol = optimize_1layer(h, params, K, M)
        # SDMA
        sd = optimize_sdma(h, K, M)

        if ml and ol and sd:
            results["multilayer"].append(ml["sum_c_mbps"])
            results["1layer"].append(ol["sum_c_mbps"])
            results["sdma"].append(sd["sum_c_mbps"])

    ml_m = np.mean(results["multilayer"])
    ol_m = np.mean(results["1layer"])
    sd_m = np.mean(results["sdma"])

    print(f"{'方案':<15} {'Σc (Mbps)':>12} {'vs SDMA':>10} {'vs 1-layer':>12}")
    print(f"{'-'*50}")
    print(f"{'多层 RSMA':<15} {ml_m:>12.1f} {ml_m/sd_m:>10.2f}x {ml_m/ol_m:>12.2f}x")
    print(f"{'1-layer RSMA':<15} {ol_m:>12.1f} {ol_m/sd_m:>10.2f}x {'—':>12}")
    print(f"{'SDMA':<15} {sd_m:>12.1f} {'—':>10} {'—':>12}")

    # 保存
    out = {
        "multilayer_mbps": ml_m, "1layer_mbps": ol_m, "sdma_mbps": sd_m,
        "multilayer_over_1layer": ml_m / ol_m,
        "multilayer_over_sdma": ml_m / sd_m,
        "n_states": len(results["multilayer"]),
        "groups": groups,
    }
    with open(os.path.join(OUT, "multilayer_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[multilayer] saved → {OUT}")


if __name__ == "__main__":
    main()
