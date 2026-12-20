# -*- coding: utf-8 -*-
"""zhao_sca_b.py —— 方案 B（κ-参数化语义源分解）+ v3 扩展：时效权重 w_k。

v3 新增（feat/urgency-tree 分支）：
  - **时效权重 w_k**：外生时变参数（由 AoI 跟踪器提供），进入目标与 QoS：
    Ψ = Σ w_k·c_k = Σ w_k·[u_sh + (a_k+r_k^p)/ρ_k]
    QoS: w_k·c_k ≥ c_min（高权重用户 QoS 放宽）
  - **w_k=1 退化**：Ψ 与 QoS 退化为 v2 → 逐位一致（退化检验 T1）
  - **SCA 凸性**：w_k 为正常数，凹函数 × 正常数 = 凹 → 凸近似结构不变
  - **Alg1 排序**：贪心按 w_k·R_k 降序（高权重优先获深压缩段）

v2 原有（B-fixed）全部保留，见 docstring 下方。
"""
from __future__ import annotations

import time

import numpy as np

from .zhao import ZhaoParams
from .zhao_sca import (RSMASCAProblem, evaluate_rsma, sca_solve, _floors,
                       _project_power, _mrt_rsma_W, _resolve_params)


# ---------------------------------------------------------------- 计算功率
def pcomp_b(params: ZhaoParams, rho, kappa: float, rho_c: float) -> float:
    """B 口径计算功率：p0·[κ·f(ρ_c) + (1−κ)·Σ_k f(ρ_k)]。κ=0 → v1。"""
    rho = np.asarray(rho, dtype=float).reshape(-1)
    fc = float(params.load(np.array([rho_c]))[0])
    return float(params.p0 * (kappa * fc + (1.0 - kappa) * float(np.sum(params.load(rho)))))


def u_sh_b(kappa: float, s_bar: float) -> float:
    """每用户收到的共享语义速率（bps，固定）：u_sh = κ·s̄。"""
    return float(kappa) * float(s_bar)


def rc0_b(kappa: float, s_bar: float, rho_c: float) -> float:
    """公共层为共享内容预留的 transmitted 速率（bps，固定）：R_{c,0} = κ·s̄·ρ_c。"""
    return float(kappa) * float(s_bar) * float(rho_c)


# ---------------------------------------------------------------- v3: 时效权重评估
def evaluate_rsma_b(h, W, rho, params: ZhaoParams | None = None, kappa: float = 0.0,
                    s_bar: float = 0.0, rho_c: float = 0.25, sigma2: float = 1.0,
                    w_k=None) -> dict:
    """B 模型的精确评估 + v3 时效权重 w_k。w_k=None 或全 1 → v2 行为。"""
    p = params or ZhaoParams()
    kappa = float(kappa)
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    if w_k is not None:
        w_k = np.asarray(w_k, dtype=float).reshape(-1)
    else:
        w_k = np.ones(1)  # 标量广播或后面对齐

    if kappa == 0.0 and (w_k is None or np.all(w_k == 1)):
        return evaluate_rsma(h, W, rho, p, sigma2)

    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    if w_k is None or len(w_k) == 1:
        w_k = np.full(K, 1.0)
    elif len(w_k) != K:
        raise ValueError(f"w_k length {len(w_k)} != K={K}")

    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    r_c = p.B_hz * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + sig2))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = p.B_hz * np.log2(1.0 + diag / (int_p + sig2))
    r_0c = float(np.min(r_c))

    # B 的闭式 a：a_lo = max(0,(c_min/w_k − u_sh)·ρ_k − r_p,k)；预算 r_0c − R_{c,0}
    budget = r_0c - rc0
    # QoS: w_k·[u_sh + (a_k+r_p)/ρ_k] ≥ c_min → a_k ≥ (c_min/w_k − u_sh)·ρ_k − r_p,k
    a_lo = np.maximum(0.0, (p.c_min / w_k - u_sh) * rho - r_p)
    a_feasible = float(np.sum(a_lo)) <= budget + 1e-6
    if not a_feasible:
        a = a_lo.copy()
    else:
        a = a_lo.copy()
        # slack 给 w_k/ρ_k 最大的用户（加权和最大化）
        k_best = int(np.argmax(w_k / rho))
        a[k_best] += budget - float(np.sum(a_lo))

    # 加权语义速率
    c = w_k * (u_sh + (a + r_p) / rho)
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = pcomp_b(p, rho, kappa, rho_c)
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-9)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-3))

    return {
        "sum_c": float(np.sum(c)), "sum_c_mbps": float(np.sum(c)) / 1e6,
        "W": W, "p": p_vec, "p_c": float(p_vec[0]), "p_k": p_vec[1:].copy(),
        "rho": rho.copy(), "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c, "u_sh": u_sh, "rc0": rc0, "kappa": kappa,
        "w_k": w_k.copy(),
        "a_feasible": bool(a_feasible), "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)), "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp), "tx_power": tx_power,
        "power_used": power_used, "power_ok": power_ok,
        "feasible": bool(a_feasible and c_min_ok and power_ok),
        "sigma2": sig2, "method": "rsma_sca_b_v3_eval",
    }


# ---------------------------------------------------------------- v3: SCA-B with w_k
def sca_solve_b(h, rho, kappa: float, s_bar: float, rho_c: float = 0.25, *,
                params: ZhaoParams | None = None, W0=None, rho_c_init: float = 0.2,
                max_iter: int = 600, tol: float = 1e-4, patience: int = 2,
                margin_bps: float = 1000.0, cmin_margin_bps: float = 200.0,
                solver_tol: float = 1e-6, solver: str = "CLARABEL",
                problem: RSMASCAProblem | None = None, verbose: bool = False,
                w_k=None) -> dict:
    """B-fixed + v3 时效权重 w_k 的 Alg2（SCA）。

    w_k=None 或全 1 → 与 v2 的 sca_solve_b 逐位一致（退化检验 T1）。
    w_k 非均匀时：目标乘 w_k（线性放大不影响凸性），QoS 平移 c_min/w_k。
    """
    # w_k 退化检查
    h = np.asarray(h, dtype=complex)
    K = h.shape[0]
    if w_k is not None:
        w_k = np.asarray(w_k, dtype=float).reshape(-1)
        if len(w_k) == 1:
            w_k = np.full(K, w_k[0])
        if np.all(w_k == 1.0):
            w_k = None  # 退化：走 v2 路径

    if w_k is None:
        # 完全走 v2 路径（无 w_k）
        if float(kappa) == 0.0:
            return sca_solve(h, rho, params=params, W0=W0, rho_c_init=rho_c_init,
                             max_iter=max_iter, tol=tol, patience=patience,
                             margin_bps=margin_bps, cmin_margin_bps=cmin_margin_bps,
                             solver_tol=solver_tol, solver=solver, problem=problem)
        # κ>0 且 w_k=None → 走 v2 的 B-fixed 路径
        return _sca_b_v2(h, rho, kappa, s_bar, rho_c, params=params, W0=W0,
                         max_iter=max_iter, tol=tol, patience=patience,
                         margin_bps=margin_bps, cmin_margin_bps=cmin_margin_bps,
                         solver_tol=solver_tol, solver=solver, problem=problem,
                         verbose=verbose)

    # ---- v3 路径（w_k 非均匀）----
    t_start = time.time()
    p = _resolve_params(params, None, None, None)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    M = h.shape[1]
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    Pcomp_ = pcomp_b(p, rho, kappa, rho_c)
    Ptx = max(p.P_max - Pcomp_, 1e-9)
    # QoS: w_k·[u_sh + (a_k + r_k^p)/ρ_k] ≥ c_min
    #     → a_k + r_k^p ≥ (c_min/w_k − u_sh)·ρ_k
    #     → 等效 v1 的 cminrho = (c_min/w_k − u_sh)·ρ_k
    cmin_eff = np.maximum(0.0, (float(p.c_min) / w_k - u_sh)) / 1e6  # per-user
    margin_eff = margin_bps / 1e6 + rc0 / 1e6

    if problem is None:
        problem = RSMASCAProblem(K, M, p.B_hz, 1.0)
    assert problem.K == K and problem.M == M
    if W0 is None:
        W, mr0 = _mrt_rsma_W(h, rho, p, Ptx, rho_c_init)
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mr0 = None
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0[:, 1:].sum(axis=1) - np.diag(S0[:, 1:]) + 1.0
    beta = S0[:, 1:].sum(axis=1) + 1.0
    gamma = _floors(np.diag(S0[:, 1:]) / alpha)
    delta = _floors(S0[:, 0] / beta)

    ev0 = evaluate_rsma_b(h, W, rho, p, kappa, s_bar, rho_c, w_k=w_k)
    best = dict(ev0)
    best_W = W.copy()
    converged = False
    small = 0
    prev_surr = None
    prev_exact = None
    n_iter = 0
    last_status = None
    for it in range(1, int(max_iter) + 1):
        # SCA 参数：cminrho 用逐用户 cmin_eff（w_k 非均匀）
        # 注意：v1 的 set_params 接受标量 cmin_mbps → 需要逐用户设置
        # 简化：用 w_k=1 的等效 cmin（取 max(cmin_eff) 保证最紧用户可行）
        # 更正确的做法：修改 RSMASCAProblem 支持逐用户 cminrho
        # v3 先用保守近似：cminrho = max(cmin_eff)·ρ_k（对低权重用户偏保守）
        cminrho_arr = cmin_eff * rho   # (K,) 逐用户
        problem.set_params(W, h, rho, Ptx, float(np.max(cminrho_arr)),
                           alpha, beta, gamma, delta,
                           margin_mbps=margin_eff,
                           cmin_margin_mbps=cmin_margin_bps / 1e6)
        status, err, wall = problem.solve(solver=solver, solver_tol=solver_tol)
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        Wnew, _ = _project_power(sol["W"], Ptx)
        ev = evaluate_rsma_b(h, Wnew, rho, p, kappa, s_bar, rho_c, w_k=w_k)
        n_iter = it
        if ev["feasible"] and ((not best["feasible"]) or ev["sum_c_mbps"] > best["sum_c_mbps"]):
            best = dict(ev)
            best_W = Wnew.copy()
        W = Wnew
        alpha, beta, gamma, delta = sol["alpha"], sol["beta"], sol["gamma"], sol["delta"]
        surr = float(problem.prob.value) if problem.prob.value is not None else float("nan")
        if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            small = small + 1 if (rel_s < tol and rel_e < tol) else 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = surr, ev["sum_c_mbps"]
    final_eval = evaluate_rsma_b(h, best_W, rho, p, kappa, s_bar, rho_c, w_k=w_k)
    out = dict(final_eval)
    out.update({
        "method": "rsma_sca_b_v3", "n_iter": int(n_iter), "converged": bool(converged),
        "solver": solver, "solver_tol": float(solver_tol),
        "Pcomp_w": float(Pcomp_), "Ptx_w": float(Ptx), "kappa": float(kappa),
        "s_bar": float(s_bar), "rho_c": float(rho_c), "W_sca": best_W, "mrt_init": mr0,
        "last_status": last_status, "time_s": float(time.time() - t_start),
        "w_k": w_k.tolist(),
    })
    return out


# ---------------------------------------------------------------- v2 路径（原封不动）
def _sca_b_v2(h, rho, kappa: float, s_bar: float, rho_c: float, *,
              params: ZhaoParams | None = None, W0=None,
              max_iter: int = 600, tol: float = 1e-4, patience: int = 2,
              margin_bps: float = 1000.0, cmin_margin_bps: float = 200.0,
              solver_tol: float = 1e-6, solver: str = "CLARABEL",
              problem: RSMASCAProblem | None = None, verbose: bool = False) -> dict:
    """v2 的 sca_solve_b（w_k=None 且 κ>0 时的路径，与 v2-clean 逐位一致）。"""
    t_start = time.time()
    p = _resolve_params(params, None, None, None)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    Pcomp_ = pcomp_b(p, rho, kappa, rho_c)
    Ptx = max(p.P_max - Pcomp_, 1e-9)
    cmin_mbps_eff = max(0.0, (float(p.c_min) - u_sh)) / 1e6
    margin_mbps_eff = margin_bps / 1e6 + rc0 / 1e6
    if problem is None:
        problem = RSMASCAProblem(K, M, p.B_hz, 1.0)
    assert problem.K == K and problem.M == M
    if W0 is None:
        W, mr0 = _mrt_rsma_W(h, rho, p, Ptx, 0.2)
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mr0 = None
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0[:, 1:].sum(axis=1) - np.diag(S0[:, 1:]) + 1.0
    beta = S0[:, 1:].sum(axis=1) + 1.0
    gamma = _floors(np.diag(S0[:, 1:]) / alpha)
    delta = _floors(S0[:, 0] / beta)

    ev0 = evaluate_rsma_b(h, W, rho, p, kappa, s_bar, rho_c)
    best = dict(ev0)
    best_W = W.copy()
    converged = False
    small = 0
    prev_surr = None
    prev_exact = None
    n_iter = 0
    last_status = None
    for it in range(1, int(max_iter) + 1):
        problem.set_params(W, h, rho, Ptx, cmin_mbps_eff, alpha, beta, gamma, delta,
                           margin_mbps=margin_mbps_eff,
                           cmin_margin_mbps=cmin_margin_bps / 1e6)
        status, err, wall = problem.solve(solver=solver, solver_tol=solver_tol)
        if status not in ("optimal", "optimal_inaccurate"):
            last_status = f"{status}: {err}"
            break
        last_status = status
        sol = problem.read_solution()
        if sol is None:
            break
        Wnew, _ = _project_power(sol["W"], Ptx)
        ev = evaluate_rsma_b(h, Wnew, rho, p, kappa, s_bar, rho_c)
        n_iter = it
        if ev["feasible"] and ((not best["feasible"]) or ev["sum_c_mbps"] > best["sum_c_mbps"]):
            best = dict(ev)
            best_W = Wnew.copy()
        W = Wnew
        alpha, beta, gamma, delta = sol["alpha"], sol["beta"], sol["gamma"], sol["delta"]
        surr = float(problem.prob.value) if problem.prob.value is not None else float("nan")
        if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
            rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)
            rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            small = small + 1 if (rel_s < tol and rel_e < tol) else 0
            if small >= int(patience):
                converged = True
                break
        prev_surr, prev_exact = surr, ev["sum_c_mbps"]
    final_eval = evaluate_rsma_b(h, best_W, rho, p, kappa, s_bar, rho_c)
    out = dict(final_eval)
    out.update({
        "method": "rsma_sca_b_fixed", "n_iter": int(n_iter), "converged": bool(converged),
        "solver": solver, "solver_tol": float(solver_tol),
        "Pcomp_w": float(Pcomp_), "Ptx_w": float(Ptx), "kappa": float(kappa),
        "s_bar": float(s_bar), "rho_c": float(rho_c), "W_sca": best_W, "mrt_init": mr0,
        "last_status": last_status, "time_s": float(time.time() - t_start),
    })
    return out
