# -*- coding: utf-8 -*-
"""zhao_sca_b.py —— 方案 B（κ-参数化语义源分解，B-fixed：按审阅修正稿的字面版本）。

模型（每用户内容 = κ 共享 + (1−κ) 私有；共享内容尺寸固定 D_c(κ)=κ·s̄·T）：
  - **R_{c,0} = κ·s̄·ρ_c**（ transmitted bps，固定：内容就这么大，上界=下界=D_c/T）；
  - 公共层瓶颈：R_{c,0} + Σ a_k ≤ r_0^c（等效 v1 (43b) 的 margin 平移 +R_{c,0}）；
  - 每用户语义速率 c_k = u_sh + (a_k + r_k^p)/ρ_k，**u_sh = κ·s̄（固定）**；
    QoS 被 u_sh 减免（等效 v1 (43c) 的 c_min 平移 −u_sh）；
  - 计算功率 p_comp = p0·[κ·f(ρ_c) + (1−κ)·Σ_k f(ρ_k)]（共享内容只压一次——计算侧协同）；
  - 目标的共享贡献 K·u_sh 为常数（不进 SCA；报告口径计入 sum_c）。
  **κ=0 退化**：u_sh=0、R_{c,0}=0、p_comp=p0Σf、margin/c_min 无平移 → 与 v1 的
  RSMASCAProblem + sca_solve 完全同参数同路径（逐位等价）。
SDMA-B = v1 SDMA（无公共流 ⇒ 共享内容需 K 次单播，无计算/容量/QoS 减免，模型不变）。

被否掉的变体（B-frac，R_{c,0}=κ·min r_c 占容量比例）：κ=0.5 时 Kκ/ρ_c=16 vs 私有 1/ρ≈4
→ 公共层每 bit 4 倍目标价值 → p_c→0.998（自膨胀退化解）。B-fixed 的共享项是常数，
不允许优化器靠“多算共享”刷目标——与审阅修正稿“上界=内容尺寸”一致。

局限（记录）：ρ_c 固定（不优化共享压缩比）；s̄（每用户内容速率尺度）为扫描参数；
计算按内容比例线性折算（与 v1 的“codec 固定成本”哲学一致）。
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


# ---------------------------------------------------------------- 精确评估
def optimal_a_b(rho, r_p, r0c, u_sh, rc0, kappa, c_min):
    """B 的闭式 a：a_lo = max(0,(c_min−u_sh)ρ_k − r_p,k)；预算 r_0c − R_{c,0}。"""
    rho = np.asarray(rho, dtype=float)
    r_p = np.asarray(r_p, dtype=float)
    budget = float(r0c) - float(rc0)
    a_lo = np.maximum(0.0, (c_min - u_sh) * rho - r_p)
    if float(np.sum(a_lo)) > budget + 1e-6:
        return None
    a = a_lo.copy()
    k_best = int(np.argmax(1.0 / rho))
    a[k_best] += budget - float(np.sum(a_lo))
    return a


def evaluate_rsma_b(h, W, rho, params: ZhaoParams | None = None, kappa: float = 0.0,
                    s_bar: float = 0.0, rho_c: float = 0.25, sigma2: float = 1.0,
                    pcomp_override: float | None = None) -> dict:
    """B 模型的精确评估（镜像 evaluate_rsma + 固定共享项）。
    pcomp_override：非 None 时用该值作为 P_comp（用于增益分解实验：锁回 v1 口径）。"""
    p = params or ZhaoParams()
    kappa = float(kappa)
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    if kappa == 0.0:
        return evaluate_rsma(h, W, rho, p, sigma2)
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    sig2 = float(sigma2)
    r_c = p.B_hz * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + sig2))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = p.B_hz * np.log2(1.0 + diag / (int_p + sig2))
    r_0c = float(np.min(r_c))
    a = optimal_a_b(rho, r_p, r_0c, u_sh, rc0, kappa, p.c_min)
    a_feasible = a is not None
    if not a_feasible:
        a = np.maximum(0.0, (p.c_min - u_sh) * rho - r_p)
    c = u_sh + (a + r_p) / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = pcomp_override if pcomp_override is not None else pcomp_b(p, rho, kappa, rho_c)
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-9)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-3))
    return {
        "sum_c": float(np.sum(c)), "sum_c_mbps": float(np.sum(c)) / 1e6,
        "W": W, "p": p_vec, "p_c": float(p_vec[0]), "p_k": p_vec[1:].copy(),
        "rho": rho.copy(), "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c, "u_sh": u_sh, "rc0": rc0, "kappa": kappa,
        "a_feasible": bool(a_feasible), "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)), "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp), "tx_power": tx_power,
        "power_used": power_used, "power_ok": power_ok,
        "feasible": bool(a_feasible and c_min_ok and power_ok),
        "sigma2": sig2, "method": "rsma_sca_b_fixed_eval",
    }


# ---------------------------------------------------------------- 求解器
def sca_solve_b(h, rho, kappa: float, s_bar: float, rho_c: float = 0.25, *,
                params: ZhaoParams | None = None, W0=None, rho_c_init: float = 0.2,
                max_iter: int = 600, tol: float = 1e-4, patience: int = 2,
                margin_bps: float = 1000.0, cmin_margin_bps: float = 200.0,
                solver_tol: float = 1e-6, solver: str = "CLARABEL",
                problem: RSMASCAProblem | None = None, verbose: bool = False,
                sigma2: float = 1.0) -> dict:
    """B-fixed 的 Alg2：**复用 v1 的 RSMASCAProblem**，仅三处参数平移——
    (43b) margin += R_{c,0}；c_min −= u_sh；Pcomp 换 B 口径。κ=0 与 sca_solve 逐位一致。

    sigma2 : 噪声方差（归一化口径，默认 1.0 = 基线热噪声）。与 v1 的 sca_solve 一致：
             所有精确评估与 SCA 问题的噪声项都用同一 sigma2；调用方若传入复用
             `problem`，该 problem 也须以同一 sigma2 构造。默认 1.0 时与 v2 逐位一致。
    """
    if float(kappa) == 0.0:
        return sca_solve(h, rho, params=params, W0=W0, rho_c_init=rho_c_init,
                         max_iter=max_iter, tol=tol, patience=patience,
                         margin_bps=margin_bps, cmin_margin_bps=cmin_margin_bps,
                         solver_tol=solver_tol, solver=solver, problem=problem,
                         sigma2=sigma2)
    t_start = time.time()
    p = _resolve_params(params, None, None, None)
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    u_sh = u_sh_b(kappa, s_bar)
    rc0 = rc0_b(kappa, s_bar, rho_c)
    Pcomp_ = pcomp_b(p, rho, kappa, rho_c)
    Ptx = max(p.P_max - Pcomp_, 1e-9)
    cmin_mbps_eff = max(0.0, (float(p.c_min) - u_sh)) / 1e6   # QoS 减免（共享内容已覆盖则约束平凡）
    margin_mbps_eff = margin_bps / 1e6 + rc0 / 1e6          # 容量预留
    if problem is None:
        problem = RSMASCAProblem(K, M, p.B_hz, sigma2)
    assert problem.K == K and problem.M == M
    if W0 is None:
        W, mr0 = _mrt_rsma_W(h, rho, p, Ptx, rho_c_init)
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mr0 = None
    A0 = h.conj() @ W.T
    S0 = np.abs(A0) ** 2
    alpha = S0[:, 1:].sum(axis=1) - np.diag(S0[:, 1:]) + float(sigma2)
    beta = S0[:, 1:].sum(axis=1) + float(sigma2)
    gamma = _floors(np.diag(S0[:, 1:]) / alpha)
    delta = _floors(S0[:, 0] / beta)

    ev0 = evaluate_rsma_b(h, W, rho, p, kappa, s_bar, rho_c, sigma2)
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
        ev = evaluate_rsma_b(h, Wnew, rho, p, kappa, s_bar, rho_c, sigma2)
        n_iter = it
        if verbose:
            print(f"[sca-b] it {it:2d} exact={ev['sum_c_mbps']:8.2f} feas={ev['feasible']} "
                  f"pcf={ev['p_c']/max(ev['tx_power'],1e-30):.3f}", flush=True)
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
    final_eval = evaluate_rsma_b(h, best_W, rho, p, kappa, s_bar, rho_c, sigma2)
    out = dict(final_eval)
    out.update({
        "method": "rsma_sca_b_fixed", "n_iter": int(n_iter), "converged": bool(converged),
        "solver": solver, "solver_tol": float(solver_tol),
        "Pcomp_w": float(Pcomp_), "Ptx_w": float(Ptx), "kappa": float(kappa),
        "s_bar": float(s_bar), "rho_c": float(rho_c), "sigma2": float(sigma2),
        "W_sca": best_W, "mrt_init": mr0,
        "last_status": last_status, "time_s": float(time.time() - t_start),
    })
    return out
