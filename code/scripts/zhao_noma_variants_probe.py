# -*- coding: utf-8 -*-
"""zhao_noma_variants_probe.py —— NOMA 定义变体对照探针。

背景：V2X smoke 发现"每用户 MRT 波束 + SIC"（变体 A）在 K=8>M=4 下达到
RSMA 的 1.6–1.8 倍，且该实现未强制交叉可解码性（M 因子），过于乐观。
本探针实现**经典功率域 NOMA（共享单束）**（变体 B）并对照：

  变体 B（经典，共享束 MRT 对准最强用户）：
    束增益 G：最强用户 = γ_max（满增益），其余 = γ_k/M（交叉）。
    所有消息经同一束到达：各接收机 y_k = G_k·(Σ_j p_j s_j) + 1。
    解码按增益降序（弱消息先解）；消息 j 的速率受"所有更强接收机 + 自身"
    的 SINR 约束：SINR = p_j/(Σ_{i<j} p_i + 1/G_k)；自身 G 最小 → 自身绑定：
      r_0 = B log2(1 + p_0·γ_max)（消干净后无干扰）
      r_j = B log2(1 + p_j/(Σ_{i<j} p_i + M/γ_j))   (j ≥ 1)
    功率序 q（q>1 = 弱用户更多功率），语义压缩同其它方案。

在 V2X（K=8/M=4，重校准候选点）与原设置（K=4/M=8）下对照 RSMA。
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.zhao import ZhaoParams                      # noqa: E402
from zhao_v2x_recal_smoke import (                   # noqa: E402
    RHO_GRID, PC_GRID, NOMA_Q, nomad_powers,
    pack_rsma, coord_search, solve_rsma,
)

CACHE_V2X = os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz")
CACHE_ORIG = os.path.join(CODE, "results", "zhao_orig_fixed", "cache.npz")


def noma_shared_beam_rates(params: ZhaoParams, g, p_k):
    """经典功率域 NOMA（共享束，MRT 对准最强用户）。"""
    K = len(g)
    order = np.argsort(-g)                     # 强 → 弱
    r = np.zeros(K)
    for rank in range(K):
        k = order[rank]
        if rank == 0:
            # 最强用户：消干净全部更弱消息后无干扰，满束增益 γ_max
            r[k] = params.B_hz * np.log2(1.0 + p_k[k] * g[k])
        else:
            # 自身束增益 G_k = γ_k/M（共享束的交叉增益）
            # 干扰 = 更强用户（同束）+ 噪声（按 G_k 缩放）
            intr_p = float(np.sum([p_k[order[i]] for i in range(rank)]))
            noise_eff = params.M / g[k]       # 1/G_k
            r[k] = params.B_hz * np.log2(1.0 + p_k[k] / (intr_p + noise_eff))
    return r


def pack_noma_b(params: ZhaoParams, g, rho, q):
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_k = nomad_powers(g, p_tx, q) if q != 1.0 else np.full(len(g), p_tx / len(g))
    r = noma_shared_beam_rates(params, g, p_k)
    c = r / np.asarray(rho)
    if not np.all(c >= params.c_min - 1e-6):
        return None
    return {"sum_c": float(np.sum(c)), "c": c, "rho": np.array(rho)}


def probe(tag, cache, K, M, combos):
    d = np.load(cache)
    g_all = d["gamma0"][::30] if tag == "orig" else d["gamma0"][:24]
    print(f"\n===== {tag}: states={len(g_all)} K={K} M={M} "
          f"gamma dB {10*np.log10(g_all.min()):.1f}/{10*np.log10(np.median(g_all)):.1f}/"
          f"{10*np.log10(g_all.max()):.1f} =====")
    for p0, cmin in combos:
        params = ZhaoParams(p0=p0, c_min=cmin)
        params.M = M
        rsma_l, nomA, nomB = [], {q: [] for q in NOMA_Q}, {q: [] for q in NOMA_Q}
        infeasB = {q: 0 for q in NOMA_Q}
        for g in g_all:
            b = solve_rsma(params, g)
            if b is None:
                continue
            rsma_l.append(b["sum_c"])
            for q in NOMA_Q:
                nb = coord_search(lambda rho: pack_noma_b(params, g, rho, q), K)
                if nb is None:
                    infeasB[q] += 1
                else:
                    nomB[q].append(nb["sum_c"])
        rs = float(np.mean(rsma_l)) if rsma_l else float("nan")
        print(f"p0={p0} cmin={cmin/1e6:.1f}M | RSMA {rs/1e6:7.1f} |", end="")
        for q in NOMA_Q:
            nb = float(np.mean(nomB[q])) if nomB[q] else float("nan")
            ratio = nb / rs if rs and nomB[q] else float("nan")
            print(f"  NOMA-B(q{q}) {nb/1e6:7.1f} r {ratio:.2f} inf {infeasB[q]}/{len(g_all)}", end="")
        print()


def main() -> int:
    # V2X（K=8/M=4）：现状参照 + 两个重校准候选点
    probe("V2X", CACHE_V2X, 8, 4,
          [(0.005, 2e5), (0.05, 5e6), (0.04, 1e7)])
    # 原设置（K=4/M=8）：Zhao 默认语义参数
    probe("orig", CACHE_ORIG, 4, 8, [(0.005, 2e5)])
    print("\n[对照] Zhao Fig.7@30dBm: NOMA/RSMA = 0.916（原文口径）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
