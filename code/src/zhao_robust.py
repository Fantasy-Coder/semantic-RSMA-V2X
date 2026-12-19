# -*- coding: utf-8 -*-
"""zhao_robust.py —— 不完美 CSIT 的期望速率（SAA）鲁棒波束设计。

形式化（给定估计信道 ĥ 与误差水平 α）：
    h = ĥ + e,  e_k ~ CN(0, α² · mean|ĥ_k|² · I_M)   （与 v2x_csit_main_setting 同模型）
    max_W  E_e[ Σ_k c_k(W; h) ]   s.t.  E_e[ violation ] 小（penalty）
SAA：对误差抽 n_err 个样本，目标 = (1/n_err) Σ_s Σc(W; ĥ+e_s) − pen·mean(violation_s)，
用与 zhao_beam.optimize 同结构的 torch Adam（n_restarts × n_iter），**预算相同**。

与 `zhao_beam.optimize` 的差别只在把 forward 的单个 H 换成误差样本集合（SAA）。
"""
from __future__ import annotations

import time

import numpy as np

from .zhao import ZhaoParams
from . import zhao_beam as zb
from . import zhao_beam_baselines as zbb


def _torch():
    import torch
    return torch


def make_error_samples(h_hat, alpha, n_samples, seed=0):
    """h_s = ĥ + e_s，e_s,k ~ CN(0, α²·mean|ĥ_k|²·I_M)。返回 (n_samples,K,M)。"""
    h_hat = np.asarray(h_hat, dtype=complex)
    K, M = h_hat.shape
    rng = np.random.default_rng(int(seed))
    p_k = np.mean(np.abs(h_hat) ** 2, axis=1)
    std = float(alpha) * np.sqrt(p_k / 2.0)
    E = ((rng.standard_normal((n_samples, K, M)) + 1j * rng.standard_normal((n_samples, K, M)))
         * std[None, :, None])
    return h_hat[None, :, :] + E


def make_hat(h_true, alpha, seed):
    """给定真信道，生成一次估计信道 ĥ = h + e（design 用）。"""
    return make_error_samples(h_true, alpha, 1, seed=seed)[0]


def _finalize_rsma(Wc, P_tx_t, fixed_rho_c, rho_c):
    torch = _torch()
    if fixed_rho_c:
        return Wc
    pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
    return Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]


def optimize_expected_rsma(gamma0, rho, h_hat, alpha, *, params: ZhaoParams | None = None,
                           seed: int = 0, n_restarts: int = 4, n_iter: int = 300,
                           lr: float = 0.02, pen: float = 300.0, margin: float = 2e-4,
                           n_err: int = 8, rho_c: float = 0.5) -> dict:
    """SAA 期望速率 RSMA 波束优化（预算/结构同 zhao_beam.optimize）。"""
    torch = _torch()
    p = params or ZhaoParams()
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h_hat = np.asarray(h_hat, dtype=complex)
    K, M = h_hat.shape
    t0 = time.time()
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    Bmhz = p.B_hz / 1e6
    cm = p.c_min / 1e6
    Hs = torch.tensor(make_error_samples(h_hat, alpha, n_err, seed=seed + 7919),
                      dtype=torch.complex128)
    inits = zb._init_batch(gamma0, h_hat, rho, p, rho_c, n_restarts, seed, W_init=None)
    Bn = inits.shape[0]
    rho_t = torch.tensor(rho, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    kb = int(np.argmax(1.0 / rho))
    x0 = np.concatenate([inits.real, inits.imag], axis=2).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
        A = torch.einsum("skm,bim->bski", Hs.conj(), Wc)          # (B,S,K,K+1)
        S = A.real ** 2 + A.imag ** 2
        sig_c = S[..., 0]
        int_c = S[..., 1:].sum(dim=-1)
        r_c = Bmhz * torch.log2(1.0 + sig_c / (int_c + 1.0))
        diag = torch.diagonal(S[..., 1:], dim1=2, dim2=3)          # (B,S,K)
        int_p = S[..., 1:].sum(dim=-1) - diag
        r_p = Bmhz * torch.log2(1.0 + diag / (int_p + 1.0))
        # ---- 文献口径（Joudeh & Clerckx 2016, 式(10)-(11); Mao 2022, P3）：
        # 先对误差样本平均（E[R_c,k], E[R_p,k]），再取 min_k / 分配 a —— 不是 E[min_k R_c]。
        r_c_bar = r_c.mean(dim=1)                                  # (B,K)
        r_p_bar = r_p.mean(dim=1)                                  # (B,K)
        r0c = r_c_bar.min(dim=-1).values                           # (B,)
        a_lo = torch.clamp(cm * rho_t - r_p_bar, min=0.0)
        sum_alo = a_lo.sum(dim=-1)
        sum_c = ((a_lo + r_p_bar) / rho_t).sum(dim=-1) + (r0c - sum_alo) / rho_t[kb]
        viol = torch.clamp(sum_alo - (r0c - margin), min=0.0)
        return sum_c, viol

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sc, vi = forward(x)
        loss = (-sc + pen * vi).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        xx = x.detach()
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
    Ws = Wc.numpy().astype(np.complex128)
    return {"Ws": Ws, "n_restarts": int(Bn), "n_iter": int(n_iter), "n_err": int(n_err),
            "time_s": float(time.time() - t0)}


def optimize_expected_sdma(gamma0, rho, h_hat, alpha, *, params: ZhaoParams | None = None,
                           seed: int = 0, n_restarts: int = 4, n_iter: int = 300,
                           lr: float = 0.02, pen: float = 300.0, margin: float = 2e-4,
                           n_err: int = 8) -> dict:
    """SAA 期望速率 SDMA 波束优化（预算同 optimize_sdma）。"""
    torch = _torch()
    p = params or ZhaoParams()
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h_hat = np.asarray(h_hat, dtype=complex)
    K, M = h_hat.shape
    t0 = time.time()
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    Bmhz = p.B_hz / 1e6
    cm = p.c_min / 1e6
    Hs = torch.tensor(make_error_samples(h_hat, alpha, n_err, seed=seed + 7919),
                      dtype=torch.complex128)
    inits = zbb._init_batch_sdma(gamma0, h_hat, rho, p, n_restarts, seed, W_init=None)
    Bn = inits.shape[0]
    rho_t = torch.tensor(rho, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    x0 = np.concatenate([inits.real, inits.imag], axis=2).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
        A = torch.einsum("skm,bim->bski", Hs.conj(), Wc)          # (B,S,K,K)
        S = A.real ** 2 + A.imag ** 2
        diag = torch.diagonal(S, dim1=2, dim2=3)                  # (B,S,K)
        int_p = S.sum(dim=-1) - diag
        r_p = Bmhz * torch.log2(1.0 + diag / (int_p + 1.0))
        r_p_bar = r_p.mean(dim=1)                                  # (B,K) —— 先平均
        sum_c = (r_p_bar / rho_t).sum(dim=-1)                      # (B,)
        a_lo = torch.clamp(cm * rho_t - r_p_bar, min=0.0)
        viol = a_lo.sum(dim=-1)
        return sum_c, viol

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sc, vi = forward(x)
        loss = (-sc + pen * vi).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        xx = x.detach()
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
    Ws = Wc.numpy().astype(np.complex128)
    return {"Ws": Ws, "n_restarts": int(Bn), "n_iter": int(n_iter), "n_err": int(n_err),
            "time_s": float(time.time() - t0)}


def evaluate_candidates(scheme, h_hat, rho, Ws, alpha, n_eval, seed, params):
    """用独立误差样本评估候选 W：mean Σc、可行率、p_c。"""
    K = h_hat.shape[0]
    H_ev = make_error_samples(h_hat, alpha, n_eval, seed=seed + 104729)
    out_sum = np.zeros(len(Ws))
    out_erg = np.zeros(len(Ws))
    out_feas = np.zeros(len(Ws))
    cm = params.c_min / 1e6
    kb = int(np.argmax(1.0 / rho))
    for j, W in enumerate(Ws):
        vals, feas, rc_list, rp_list = [], [], [], []
        for h in H_ev:
            g = np.sum(np.abs(h) ** 2, axis=1)
            if scheme == "rsma":
                ev = zb.evaluate_W(g, h, W, rho, params)
            elif scheme == "noma":
                ev = zbb.evaluate_W_noma(g, h, W, rho, params)
            else:
                ev = zbb.evaluate_W_sdma(g, h, W, rho, params)
            vals.append(ev["sum_c_mbps"])
            feas.append(bool(ev["feasible"]))
            rc_list.append(np.asarray(ev["r_c"]) / 1e6)
            rp_list.append(np.asarray(ev["r_p"]) / 1e6)
        out_sum[j] = float(np.mean(vals))
        out_feas[j] = float(np.mean(feas))
        rc_bar = np.mean(rc_list, axis=0)
        rp_bar = np.mean(rp_list, axis=0)
        if scheme == "rsma":
            r0c = float(rc_bar.min())
            a_lo = np.maximum(0.0, cm * rho - rp_bar)
            out_erg[j] = float(((a_lo + rp_bar) / rho).sum() + (r0c - a_lo.sum()) / rho[kb])
        elif scheme == "sdma":
            out_erg[j] = float((rp_bar / rho).sum())
        else:
            r0c = float(rc_bar.min())
            a_lo = cm * rho
            out_erg[j] = float((a_lo / rho).sum() + (r0c - a_lo.sum()) / rho[kb])
    if scheme == "rsma":
        p_c = np.array([float(np.sum(np.abs(W[0]) ** 2)) / max(float(np.sum(np.abs(W) ** 2)), 1e-30)
                        for W in Ws])
    elif scheme == "sdma":
        p_c = np.zeros(len(Ws))       # 无公共流
    else:                             # noma：全部功率在公共波束
        p_c = np.ones(len(Ws))
    return {"mean_sum_c": out_sum, "ergodic_sum_c": out_erg,
            "feasible_rate": out_feas, "p_c": p_c}


def optimize_expected_noma(gamma0, rho, h_hat, alpha, *, params: ZhaoParams | None = None,
                            seed: int = 0, n_restarts: int = 4, n_iter: int = 300,
                            lr: float = 0.02, pen: float = 300.0, margin: float = 2e-4,
                            n_err: int = 8) -> dict:
    """SAA 期望速率 NOMA 波束优化（只有公共波束 w0；预算同 optimize_noma）。"""
    torch = _torch()
    p = params or ZhaoParams()
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h_hat = np.asarray(h_hat, dtype=complex)
    K, M = h_hat.shape
    t0 = time.time()
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    Bmhz = p.B_hz / 1e6
    cm = p.c_min / 1e6
    Hs = torch.tensor(make_error_samples(h_hat, alpha, n_err, seed=seed + 7919),
                      dtype=torch.complex128)
    inits = zbb._init_batch_noma(gamma0, h_hat, rho, p, n_restarts, seed, W_init=None)
    Bn = inits.shape[0]
    rho_t = torch.tensor(rho, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    kb = int(np.argmax(1.0 / rho))
    x0 = np.concatenate([inits.real, inits.imag], axis=1).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        w0 = torch.complex(xx[:, :M], xx[:, M:])
        pw = (w0.real ** 2 + w0.imag ** 2).sum(dim=1)
        w0 = w0 * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None]
        A = torch.einsum("skm,bm->bsk", Hs.conj(), w0)
        S = A.real ** 2 + A.imag ** 2
        r_c = Bmhz * torch.log2(1.0 + S)
        r_c_bar = r_c.mean(dim=1)                                  # (B,K) —— 先平均
        r0c = r_c_bar.min(dim=-1).values                           # (B,)
        sum_alo = float((cm * rho_t).sum())
        sum_c = float((cm * rho_t / rho_t).sum()) + (r0c - sum_alo) / rho_t[kb]
        viol = torch.clamp(sum_alo - (r0c - margin), min=0.0)
        return sum_c, viol

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sc, vi = forward(x)
        loss = (-sc + pen * vi).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        xx = x.detach()
        w0 = torch.complex(xx[:, :M], xx[:, M:])
        pw = (w0.real ** 2 + w0.imag ** 2).sum(dim=1)
        w0 = w0 * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None]
    Ws = w0.numpy().astype(np.complex128)
    return {"Ws": Ws, "n_restarts": int(Bn), "n_iter": int(n_iter), "n_err": int(n_err),
            "time_s": float(time.time() - t0)}
