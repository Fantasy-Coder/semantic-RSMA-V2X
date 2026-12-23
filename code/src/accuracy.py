"""Accuracy-floor helpers mapping measured semantic accuracy to a minimum compression ratio."""

from __future__ import annotations
import json
import os
import re
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MULT = os.path.join(CODE, "results", "sem_deepsc_big", "multimetric.json")
_cache = None


def load_surface():
    """Load the measured accuracy surface as sorted rho values, SNR values, and a BLEU-1 matrix."""
    global _cache
    if _cache is not None:
        return _cache
    d = json.load(open(_MULT, encoding="utf-8"))
    entries = {}
    for k, v in d.items():
        m = re.match("rho=([\\d.]+)_snr=(-?\\d+)dB", k)
        if m and isinstance(v, dict) and ("bleu1" in v):
            entries[float(m.group(1)), float(m.group(2))] = float(v["bleu1"])
    rhos = sorted({r for (r, _) in entries})
    snrs = sorted({s for (_, s) in entries})
    A = np.array([[entries[r, s] for s in snrs] for r in rhos], dtype=float)
    _cache = (rhos, snrs, A)
    return _cache


def rho_floor(gamma_db: float, acc_min: float):
    """Return the minimum compression ratio meeting the accuracy threshold, or None if unreachable."""
    rhos, snrs, A = load_surface()
    g = float(np.clip(gamma_db, snrs[0], snrs[-1]))
    A_curve = np.array([float(np.interp(g, snrs, A[i, :])) for i in range(len(rhos))])
    if A_curve[-1] < acc_min:
        return None
    if A_curve[0] >= acc_min:
        return float(rhos[0])
    for i in range(1, len(rhos)):
        if A_curve[i] >= acc_min:
            t = (acc_min - A_curve[i - 1]) / max(A_curve[i] - A_curve[i - 1], 1e-12)
            return float(rhos[i - 1] + t * (rhos[i] - rhos[i - 1]))
    return None


def layer_sinrs(h, W):
    """Return common-layer and private-layer SINRs for each user."""
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    K = h.shape[0]
    G = np.abs(h.conj() @ W.T) ** 2
    if W.shape[0] == K + 1:
        priv = G[:, 1:]
        S_c = G[:, 0] / (priv.sum(axis=1) + 1.0)
        int_p = priv.sum(axis=1) - np.diag(priv)
        S_p = np.diag(priv) / (int_p + 1.0)
        return (S_c, S_p)
    else:
        int_p = G.sum(axis=1) - np.diag(G)
        S_p = np.diag(G) / (int_p + 1.0)
        return (np.full(K, np.inf), S_p)


def user_gamma_db(h, W, r_p, a):
    """Return the effective per-user SINR in dB from the layers carrying its semantics."""
    S_c, S_p = layer_sinrs(h, W)
    r_p = np.asarray(r_p, dtype=float)
    a = np.asarray(a, dtype=float) if a is not None else np.zeros_like(r_p)
    priv = r_p > 1000.0
    comm = a > 1000.0
    gamma = np.where(priv & comm, np.minimum(S_p, S_c), np.where(priv, S_p, S_c))
    return 10.0 * np.log10(np.maximum(gamma, 1e-12))


def floors_for(h, W, r_p, a, acc_min, rho_min=0.25):
    """Return per-user compression floors and the number of unreachable users."""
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
    return (lo, n_viol, g_db)
