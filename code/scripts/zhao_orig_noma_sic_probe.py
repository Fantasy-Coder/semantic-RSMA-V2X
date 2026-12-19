# -*- coding: utf-8 -*-
"""zhao_orig_noma_sic_probe.py —— 原设置（K=4/M=8）下 NOMA-SIC 快速验证。

问题：V2X smoke 发现功率域 NOMA-SIC 在 K=8>M=4（空间过载）下达到 RSMA 的
1.6–1.8 倍（与原文 RSMA>NOMA 相反）。本探针回答：在 Zhao 原设置 K=4<M=8
（天线富余）下，NOMA-SIC/RSMA 比值是多少——若落在 ~0.9（原文水平），则
"排序随 K/M 翻转"是场景效应而非实现错误。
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
    RHO_GRID, PC_GRID, NOMA_Q,
    noma_sic_rates, nomad_powers,
    pack_rsma, coord_search, solve_rsma,
)

CACHE_ORIG = os.path.join(CODE, "results", "zhao_orig_fixed", "cache.npz")


def pack_noma(params, g, rho, q):
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_k = nomad_powers(g, p_tx, q) if q != 1.0 else np.full(len(g), p_tx / len(g))
    r = noma_sic_rates(params, g, p_k)
    c = r / np.asarray(rho)
    if not np.all(c >= params.c_min - 1e-6):
        return None
    return {"sum_c": float(np.sum(c)), "c": c, "rho": np.array(rho)}


def main() -> int:
    d = np.load(CACHE_ORIG)
    g_all = d["gamma0"][::30]                 # 16 个独立 episode 状态
    K = g_all.shape[1]
    params = ZhaoParams(p0=0.005, c_min=2e5)  # 原设置默认语义参数
    params.M = 8                              # Zhao 原设置 M=8
    print(f"[orig-probe] states={len(g_all)} K={K} M={params.M} "
          f"gamma dB: min {10*np.log10(g_all.min()):.1f} "
          f"med {10*np.log10(np.median(g_all)):.1f} max {10*np.log10(g_all.max()):.1f}")

    rsma, noma = [], {q: [] for q in NOMA_Q}
    for g in g_all:
        b = solve_rsma(params, g)
        if b is None:
            continue
        rsma.append(b["sum_c"])
        for q in NOMA_Q:
            nb = coord_search(lambda rho: pack_noma(params, g, rho, q), K)
            if nb is not None:
                noma[q].append(nb["sum_c"])

    r = float(np.mean(rsma))
    print(f"\n[orig-probe] RSMA(标量)          = {r/1e6:8.1f} Mbps")
    for q in NOMA_Q:
        n = float(np.mean(noma[q]))
        print(f"[orig-probe] NOMA-SIC(q={q})     = {n/1e6:8.1f} Mbps  "
              f"ratio {n/r:.3f}")
    print("\n[orig-probe] 对照 Zhao Fig.7@30dBm: NOMA/RSMA = 100.3/109.5 = 0.916")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
