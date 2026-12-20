# -*- coding: utf-8 -*-
"""zhao_acc.py —— 实测 A(ρ, γ) 精度面与逐用户压缩比动态下界（修正版方案 A）。

数据源：results/sem_deepsc_big/multimetric.json（DeepSC 4 层实测：7 ρ × 5 SNR 的 BLEU-1）。

机制（审阅修正后）：不做"非单调内点"的指望，把语义精度写成**逐用户门槛**
    A(ρ_k, γ_k) ≥ A_min   ⇔   ρ_k ≥ floor(γ_k; A_min)
（A 对 ρ、γ 均单调升 ⇒ 等价于逐用户动态下界）。

γ 的口径：该用户**承载层** SINR 的最小值——
  - 私有层（解码公共后）：SINR_p,k = |h_k^H w_k|² / (Σ_{j≠k}|h_k^H w_j|² + 1)；
  - 公共层（私有当干扰，先解）：SINR_c,k = |h_k^H w_0|² / (Σ_{j=1..K}|h_k^H w_j|² + 1)；
  - 用户语义骑哪些层（r_k^p>0 / a_k>0）就取哪些层的最差。
DeepSC 的 SNR 轴按"有效 SINR ≈ AWGN SNR"近似映射（局限：训练信道为 AWGN、按符号功率归一）。
γ 超出 20 dB 时按 20 dB 曲线取值（保守，A 被低估 ⇒ floor 偏高，方向安全）。
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MULT = os.path.join(CODE, "results", "sem_deepsc_big", "multimetric.json")

_cache = None


def load_surface():
    """返回 (rhos 升序, snrs 升序, A[nρ,nSnr])，A[i,j]=bleu1(rhos[i], snrs[j])。"""
    global _cache
    if _cache is not None:
        return _cache
    d = json.load(open(_MULT, encoding="utf-8"))
    entries = {}
    for k, v in d.items():
        m = re.match(r"rho=([\d.]+)_snr=(-?\d+)dB", k)
        if m and isinstance(v, dict) and "bleu1" in v:
            entries[(float(m.group(1)), float(m.group(2)))] = float(v["bleu1"])
    rhos = sorted({r for r, _ in entries})
    snrs = sorted({s for _, s in entries})
    A = np.array([[entries[(r, s)] for s in snrs] for r in rhos], dtype=float)
    _cache = (rhos, snrs, A)
    return _cache


def rho_floor(gamma_db: float, acc_min: float):
    """给定用户有效 SINR（dB）与精度门槛 A_min，返回 ρ 的动态下界；
    A(ρ=1)<A_min 时返回 None（该用户在任何压缩比下都达不到门槛 → 上限 ρ=1 并标记违约）。"""
    rhos, snrs, A = load_surface()
    g = float(np.clip(gamma_db, snrs[0], snrs[-1]))
    A_curve = np.array([float(np.interp(g, snrs, A[i, :])) for i in range(len(rhos))])
    if A_curve[-1] < acc_min:          # ρ=1（不压缩）也不达标
        return None
    if A_curve[0] >= acc_min:          # 最深压缩档已达标
        return float(rhos[0])
    for i in range(1, len(rhos)):
        if A_curve[i] >= acc_min:
            t = (acc_min - A_curve[i - 1]) / max(A_curve[i] - A_curve[i - 1], 1e-12)
            return float(rhos[i - 1] + t * (rhos[i] - rhos[i - 1]))
    return None


def layer_sinrs(h, W):
    """给定 h (K,M) 与 W（RSMA: (K+1,M) / SDMA: (K,M)），返回 (S_c, S_p)。
    S_c 仅对 RSMA 有意义（SDMA 无公共流时返回全 +inf）。噪声归一化为 1。"""
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    K = h.shape[0]
    G = np.abs(h.conj() @ W.T) ** 2                     # (K, n_streams)
    if W.shape[0] == K + 1:                            # RSMA
        priv = G[:, 1:]
        S_c = G[:, 0] / (priv.sum(axis=1) + 1.0)
        int_p = priv.sum(axis=1) - np.diag(priv)
        S_p = np.diag(priv) / (int_p + 1.0)
        return S_c, S_p
    else:                                              # SDMA
        int_p = G.sum(axis=1) - np.diag(G)
        S_p = np.diag(G) / (int_p + 1.0)
        return np.full(K, np.inf), S_p


def user_gamma_db(h, W, r_p, a):
    """逐用户有效 SINR（dB）：承载层（r_k^p>0 与/或 a_k>0）的最差 SINR；
    两者皆无（饿死用户，语义量≈0）时取公共层 SINR（其解码公共流的质量）。"""
    S_c, S_p = layer_sinrs(h, W)
    r_p = np.asarray(r_p, dtype=float)
    a = np.asarray(a, dtype=float) if a is not None else np.zeros_like(r_p)
    priv = r_p > 1e3      # bps
    comm = a > 1e3
    gamma = np.where(priv & comm, np.minimum(S_p, S_c),
                     np.where(priv, S_p, S_c))
    return 10.0 * np.log10(np.maximum(gamma, 1e-12))


def floors_for(h, W, r_p, a, acc_min, rho_min=0.25):
    """返回 (lo_k 数组, n_viol)：lo_k=max(ρ_min, floor(γ_k))；floor=None 时 lo=1.0 且计违约。"""
    g_db = user_gamma_db(h, W, r_p, a)
    lo = np.empty(len(g_db))
    n_viol = 0
    for k, g in enumerate(g_db):
        f = rho_floor(float(g), acc_min)
        if f is None:
            lo[k] = 1.0
            n_viol += 1
        else:
            lo[k] = max(float(rho_min), f)
    return lo, n_viol, g_db
