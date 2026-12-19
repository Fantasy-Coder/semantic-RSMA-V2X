# -*- coding: utf-8 -*-
"""zhao_beam_baselines.py —— SDMA / NOMA 的 W 波束数值优化（与 zhao_beam.py 同信道、同约束、同预算）。

只新增本文件；不改 zhao.py / zhao_beam.py / zhao_baselines.py / zhao_env.py。

背景
----
`zhao_baselines.py` 实现的是 **MRT + 等功率** 的 PSCom-SDMA / PSCom-NOMA
（与主表一致：p_c=0 或 p_k=0，私有波束/公共波束固定为归一化 MRT，等功率）。
`zhao_beam.py` 对 RSMA 做了完整 h 上的 W 数值优化（free power split）。
要与 RSMA+ 的 W-opt 公平比较，必须给 SDMA / NOMA 同样的波束自由度与优化预算。
本文件在**同一完整 h、同一 rho、同一功率约束**下：

  PSCom-SDMA W-opt（p_c=0，w0=0，a=0）:
      max_{W_priv}  sum_k r_k^p / rho_k
      s.t.  sum_k ||w_k||^2 + p0*sum_k f(rho_k) <= Pmax,
            r_k^p / rho_k >= c_min  (k=1..K)
      r_k^p = B log2(1 + |h_k^H w_k|^2 / (sum_{i!=k}|h_k^H w_i|^2 + 1))
  （SDMA 无公共流、无 a，可行性就是逐用户 c_k=r_k^p/rho_k >= c_min；总功率用满。）

  PSCom-NOMA W-opt（p_k=0，只有 w0，a 取闭式 optimal_a）:
      max_{w0}  sum_k c_k,  c_k = (a_k + 0)/rho_k,
      a = optimal_a(rho, r_p=0, r_0c=min_k r_k^c),
      r_k^c = B log2(1 + |h_k^H w_0|^2),  ||w0||^2 + Pcomp <= Pmax
      由于 r_p=0，a_lo,k = c_min*rho_k，余额给 1/rho_k 最大者，
      sum_c = K*c_min + (r_0c - c_min*sum rho)/max_k(1/rho_k) —— 单调于 r_0c，
      故 NOMA 的 W 优化就是**单波束 max-min 波束成形**（最大化最弱用户的公共速率）。
      另提供 `noma_rho_coord`：方向固定后 rho 的坐标搜索（无内层 W 优化，很便宜；
      w0 只按 P_tx(rho) 缩放，max-min 方向与 P_tx 无关），用于 W-opt + rho 搜索口径。

数值优化器与 zhao_beam.py 完全同构
----------------------------------
torch autograd（CPU、float64、单线程）+ Adam 多起点；每个起点同一个预算：
  n_restarts=4（1 个 MRT 等功率/最优 MRT 目标初始化 + 3 个复高斯随机方向），
  n_iter=300，lr=0.02，余弦退火到 0.02*lr，pen=300（Mbps 尺度）。
  总功率在 forward 里归一化到 P_tx=Pmax-Pcomp(rho)（严格满足功率约束）。
  SDMA 的可行性罚项：sum_k [c_min*rho_k - r_k^p]_+；
  NOMA 的可行性罚项：[sum_k c_min*rho_k - (r_0c - margin)]_+。
  若全部起点不可行，则用更大罚权（20x）/更小 lr 从末态 repair 一轮。
所有对外数字都由 numpy 精确重算（evaluate_W_sdma / evaluate_W_noma），不用 torch 数值。
不修改任何已有文件，不 commit。
"""
from __future__ import annotations

import time

import numpy as np

from .zhao import ZhaoParams
from .zhao_beam import make_channel

_TORCH = None


def _torch():
    global _TORCH
    if _TORCH is None:
        import torch  # noqa: F401
        _TORCH = torch
        torch.set_num_threads(1)
    return _TORCH


# ======================================================================
# 通用：与 zhao_beam._is_better 同序（可行优先；都可行比 sum_c；不可行比违约量）
# ======================================================================
def _is_better(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    if cand["feasible"] != best["feasible"]:
        return bool(cand["feasible"])
    if cand["feasible"]:
        return cand["sum_c"] > best["sum_c"]
    if abs(cand["a_violation"] - best["a_violation"]) > 1e-9:
        return cand["a_violation"] < best["a_violation"]
    return cand["sum_c"] > best["sum_c"]


# ======================================================================
# 1. PSCom-SDMA：仅私有波束 W_priv (K,M)，p_c=0, a=0
# ======================================================================
def _rates_from_W_priv(h, W_priv, params):
    """由完整 h 与 K 条私有波束精确计算 r_k^p（bps）。"""
    h = np.asarray(h, dtype=complex)
    Wp = np.asarray(W_priv, dtype=complex)
    A = h.conj() @ Wp.T                     # A[k,i] = h_k^H w_i  (i=0..K-1 对应用户 i 的私有波束)
    S = np.abs(A) ** 2
    diag = np.diag(S).copy()
    int_p = S.sum(axis=1) - diag
    return params.B_hz * np.log2(1.0 + diag / (int_p + 1.0))


def evaluate_W_sdma(gamma0, h, W_priv, rho, params: ZhaoParams | None = None) -> dict:
    """给定完整 h、K 条私有波束 W_priv (K,M) 与 rho，精确评估 SDMA 的 sum_c。

    c_k = r_k^p / rho_k；a=0；可行 ⇔ (所有 c_k >= c_min - 1e-6) 且功率 <= Pmax。
    `a_violation` = sum_k [c_min*rho_k - r_k^p]_+（bps），供不可行候选比较。
    """
    p = params or ZhaoParams()
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    Wp = np.asarray(W_priv, dtype=complex)
    K, M = h.shape
    if Wp.shape != (K, M):
        raise ValueError(f"W_priv 形状应为 {(K, M)}，收到 {Wp.shape}")
    if rho.size != K:
        raise ValueError("rho 长度必须等于 K")

    r_p = _rates_from_W_priv(h, Wp, p)
    r_c = np.zeros(K, dtype=float)
    r_0c = 0.0
    c = r_p / rho
    a = np.zeros(K, dtype=float)
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    p_k = np.sum(np.abs(Wp) ** 2, axis=1)
    tx_power = float(np.sum(p_k))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-9)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-6))
    feasible = bool(sum_alo <= 1e-6 and c_min_ok and power_ok)
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1e6,
        "W_priv": Wp,
        "W": np.vstack([np.zeros((1, M), dtype=complex), Wp]),
        "p": np.concatenate([[0.0], p_k]),
        "p_c": 0.0,
        "p_k": p_k,
        "rho": rho.copy(),
        "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(-sum_alo),
        "a_violation": float(sum_alo),
        "a_feasible": bool(sum_alo <= 1e-6),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": tx_power,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": feasible,
        "method": "sdma_eval",
    }


def mrt_sdma(gamma0, h, rho, params: ZhaoParams | None = None) -> dict:
    """真实 h 上的 MRT 等功率 SDMA：w_k = sqrt(P_tx/K) h_k/||h_k||，p_c=0。"""
    p = params or ZhaoParams()
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = h.shape[0]
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    p_k = np.full(K, P_tx / K)
    Wp = np.sqrt(p_k)[:, None] * h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    ev = evaluate_W_sdma(gamma0, h, Wp, rho, p)
    ev = dict(ev)
    ev["method"] = "mrt_sdma"
    return ev


def _init_batch_sdma(gamma0, h, rho, params, n_restarts, seed, W_init=None):
    """多起点初始化 (R,K,M)：W_init? + MRT 等功率 + (R-...) 个复高斯随机方向。"""
    p = params
    K, M = h.shape
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    inits = []
    if W_init is not None:
        inits.append(np.asarray(W_init, dtype=complex).copy())
    # MRT 等功率（与 zhao_beam._init_batch 的 MRT 起点对应）
    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    inits.append(np.sqrt(P_tx / max(K, 1)) * h / np.maximum(hnorm, 1e-30))
    rng = np.random.default_rng(int(seed) + 104729)
    while len(inits) < n_restarts:
        W = (rng.standard_normal((K, M)) + 1j * rng.standard_normal((K, M))) / np.sqrt(2.0)
        W = W * np.sqrt(P_tx / max(float(np.sum(np.abs(W) ** 2)), 1e-30))
        inits.append(W)
    return np.stack(inits[:n_restarts])


def _run_batch_sdma(h, rho_batch, W_init_batch, params, *, n_iter=300, lr=0.02,
                    pen=300.0, margin=2e-4, verbose=False):
    """对 B 个 SDMA 候选并行 Adam；返回 (evals, Ws, P_tx)。"""
    torch = _torch()
    h = np.asarray(h, dtype=complex)
    rho_batch = np.asarray(rho_batch, dtype=float)
    W_init_batch = np.asarray(W_init_batch, dtype=complex)
    Bn, K, M = W_init_batch.shape
    assert h.shape == (K, M) and rho_batch.shape == (Bn, K)

    P_comp = params.p0 * np.array([float(np.sum(params.load(r))) for r in rho_batch])
    P_tx = np.maximum(params.P_max - P_comp, 1e-9)
    Bmhz = params.B_hz / 1e6
    cm = params.c_min / 1e6

    H = torch.tensor(h, dtype=torch.complex128)
    rho_t = torch.tensor(rho_batch, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    x0 = np.concatenate([W_init_batch.real, W_init_batch.imag], axis=2).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
        A = torch.einsum("km,bim->bki", H.conj(), Wc)       # (B,K,K)
        S = A.real ** 2 + A.imag ** 2
        diag = torch.diagonal(S, dim1=1, dim2=2)            # (B,K)
        int_p = S.sum(dim=2) - diag
        r_p = Bmhz * torch.log2(1.0 + diag / (int_p + 1.0))
        sum_c = (r_p / rho_t).sum(dim=1)
        a_lo = torch.clamp(cm * rho_t - r_p, min=0.0)       # Mbps
        viol = a_lo.sum(dim=1)                              # Mbps；SDMA 可行 ⇔ sum_alo=0
        return sum_c, viol

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sum_c, viol = forward(x)
        loss = (-sum_c + pen * viol).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        xx = x.detach()
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
        Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
    Ws = Wc.numpy().astype(np.complex128)

    g_eval = np.sum(np.abs(h) ** 2, axis=1)
    evals = [evaluate_W_sdma(g_eval, h, Ws[i], rho_batch[i], params) for i in range(Bn)]
    if verbose:
        for i, ev in enumerate(evals):
            print(f"    cand {i}: sum_c={ev['sum_c_mbps']:.4f} Mbps feasible={ev['feasible']} "
                  f"viol={ev['a_violation']:.4g} bps")
    return evals, Ws, P_tx


def optimize_sdma(gamma0, rho, *, params: ZhaoParams | None = None, h=None, rng=None,
                  seed: int = 0, n_restarts: int = 4, n_iter: int = 300, lr: float = 0.02,
                  pen: float = 300.0, margin: float = 2e-4, W_init=None,
                  repair: bool = True, verbose: bool = False) -> dict:
    """固定 rho 的 SDMA W 优化（预算/优化器与 zhao_beam.optimize 完全相同）。"""
    t0 = time.time()
    p = params or ZhaoParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = g.size
    if h is None:
        h = make_channel(g, rng=rng, seed=seed, M=int(getattr(p, "M", 4)))
    h = np.asarray(h, dtype=complex)
    if h.shape[0] != K:
        raise ValueError("h 与 gamma0 的 K 不一致")

    inits = _init_batch_sdma(g, h, rho, p, n_restarts, seed, W_init=W_init)
    rho_batch = np.tile(rho, (inits.shape[0], 1))
    evals, Ws, _ = _run_batch_sdma(h, rho_batch, inits, p, n_iter=n_iter, lr=lr,
                                   pen=pen, margin=margin, verbose=False)

    best_idx = 0
    for i in range(1, len(evals)):
        if _is_better(evals[i], evals[best_idx]):
            best_idx = i
    used_repair = False
    if repair and not evals[best_idx]["feasible"]:
        used_repair = True
        inits2 = np.stack([e["W_priv"] for e in evals])
        rho_batch2 = np.tile(rho, (inits2.shape[0], 1))
        ev2, Ws2, _ = _run_batch_sdma(h, rho_batch2, inits2, p,
                                      n_iter=max(300, n_iter // 2), lr=max(lr * 0.3, 0.002),
                                      pen=max(pen * 20.0, 5000.0), margin=margin)
        evals = evals + ev2
        Ws = np.concatenate([Ws, Ws2], axis=0)
        best_idx = 0
        for i in range(1, len(evals)):
            if _is_better(evals[i], evals[best_idx]):
                best_idx = i

    best = dict(evals[best_idx])
    best.update({
        "method": "sdma_w_opt",
        "n_restarts": int(inits.shape[0]),
        "n_iter": int(n_iter),
        "seed": int(seed),
        "repair_used": bool(used_repair),
        "all_feasible": [bool(e["feasible"]) for e in evals],
        "all_sum_c": [float(e["sum_c"]) for e in evals],
        "time_s": float(time.time() - t0),
        "channel_model": "h_k=sqrt(gamma0_k)*u_k/||u_k||, u_k~CN(0,I_M)",
    })
    if verbose:
        print(f"[optimize_sdma] sum_c={best['sum_c_mbps']:.4f} Mbps feasible={best['feasible']} "
              f"time={best['time_s']:.2f}s")
    return best


# ======================================================================
# 2. PSCom-NOMA：仅公共波束 w0 (M,)，p_k=0，a 闭式 optimal_a
# ======================================================================
def _rates_from_w0(h, w0, params):
    h = np.asarray(h, dtype=complex)
    w0 = np.asarray(w0, dtype=complex).reshape(-1)
    S = np.abs(h.conj() @ w0) ** 2
    return params.B_hz * np.log2(1.0 + S)


def evaluate_W_noma(gamma0, h, w0, rho, params: ZhaoParams | None = None) -> dict:
    """给定完整 h、公共波束 w0 (M,) 与 rho，精确评估 NOMA（p_k=0，a=闭式）。"""
    p = params or ZhaoParams()
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    w0 = np.asarray(w0, dtype=complex).reshape(-1)
    K, M = h.shape
    if w0.size != M:
        raise ValueError(f"w0 长度应为 {M}，收到 {w0.size}")
    if rho.size != K:
        raise ValueError("rho 长度必须等于 K")

    r_c = _rates_from_w0(h, w0, p)
    r_p = np.zeros(K, dtype=float)
    r_0c = float(np.min(r_c))
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    slack = r_0c - sum_alo
    a = p.optimal_a(rho, r_p, r_0c)
    a_feasible = a is not None
    if not a_feasible:
        a = a_lo.copy()
    c = (a + r_p) / rho
    w0_pow = float(np.sum(np.abs(w0) ** 2))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = w0_pow + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-9)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-6))
    feasible = bool(a_feasible and c_min_ok and power_ok)
    W = np.zeros((K + 1, M), dtype=complex)
    W[0] = w0
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1e6,
        "W": W,
        "w0": w0,
        "p": np.concatenate([[w0_pow], np.zeros(K)]),
        "p_c": w0_pow,
        "p_k": np.zeros(K, dtype=float),
        "rho": rho.copy(),
        "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(slack),
        "a_violation": float(max(0.0, -slack)),
        "a_feasible": bool(a_feasible),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": w0_pow,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": feasible,
        "method": "noma_eval",
    }


def mrt_noma(gamma0, h, rho, params: ZhaoParams | None = None) -> dict:
    """真实 h 上的 MRT 等功率 NOMA：w0=sqrt(P_tx) h_j/||h_j||，取 K 个目标中最优者。"""
    p = params or ZhaoParams()
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = h.shape[0]
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    best, target = None, -1
    for j in range(K):
        w0 = np.sqrt(P_tx) * h[j] / max(float(np.linalg.norm(h[j])), 1e-30)
        ev = evaluate_W_noma(gamma0, h, w0, rho, p)
        if _is_better(ev, best):
            best, target = ev, j
    out = dict(best)
    out["mrt_target"] = int(target)
    out["method"] = "mrt_noma"
    return out


def _init_batch_noma(gamma0, h, rho, params, n_restarts, seed, W_init=None):
    """多起点初始化 (R,M)：W_init? + K 个 MRT 目标中最优者 + 复高斯随机方向。"""
    p = params
    K, M = h.shape
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    inits = []
    if W_init is not None:
        inits.append(np.asarray(W_init, dtype=complex).reshape(-1).copy())
    # MRT 初始化：在 K 个 MRT 目标里按真实 h 的 evaluate 选最优（与 mrt_noma 相同）
    best, best_j = None, 0
    for j in range(K):
        wj = np.sqrt(P_tx) * h[j] / max(float(np.linalg.norm(h[j])), 1e-30)
        ev = evaluate_W_noma(gamma0, h, wj, rho, p)
        if _is_better(ev, best):
            best, best_j = ev, j
    inits.append(np.sqrt(P_tx) * h[best_j] / max(float(np.linalg.norm(h[best_j])), 1e-30))
    rng = np.random.default_rng(int(seed) + 104729)
    while len(inits) < n_restarts:
        w = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2.0)
        w = np.sqrt(P_tx) * w / max(float(np.linalg.norm(w)), 1e-30)
        inits.append(w)
    return np.stack(inits[:n_restarts])


def _run_batch_noma(h, rho_batch, w_init_batch, params, *, n_iter=300, lr=0.02,
                    pen=300.0, margin=2e-4, verbose=False):
    """对 B 个 NOMA 候选并行 Adam；返回 (evals, Ws, P_tx)。"""
    torch = _torch()
    h = np.asarray(h, dtype=complex)
    rho_batch = np.asarray(rho_batch, dtype=float)
    w_init_batch = np.asarray(w_init_batch, dtype=complex)
    Bn, K = rho_batch.shape
    M = w_init_batch.shape[1]
    assert h.shape == (K, M) and w_init_batch.shape == (Bn, M)

    P_comp = params.p0 * np.array([float(np.sum(params.load(r))) for r in rho_batch])
    P_tx = np.maximum(params.P_max - P_comp, 1e-9)
    Bmhz = params.B_hz / 1e6
    cm = params.c_min / 1e6
    kb = np.argmax(1.0 / rho_batch, axis=1)

    H = torch.tensor(h, dtype=torch.complex128)
    rho_t = torch.tensor(rho_batch, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    kb_t = torch.tensor(kb, dtype=torch.long)
    x0 = np.concatenate([w_init_batch.real, w_init_batch.imag], axis=1).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        w0 = torch.complex(xx[:, :M], xx[:, M:])
        pw = (w0.real ** 2 + w0.imag ** 2).sum(dim=1)
        w0 = w0 * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None]
        A = torch.einsum("km,bm->bk", H.conj(), w0)
        S = A.real ** 2 + A.imag ** 2
        r_c = Bmhz * torch.log2(1.0 + S)
        r0c = r_c.min(dim=1).values
        a_lo = cm * rho_t                               # r_p = 0
        sum_alo = a_lo.sum(dim=1)
        extra = r0c - sum_alo
        rho_kb = rho_t.gather(1, kb_t[:, None]).squeeze(1)
        sum_c = (a_lo / rho_t).sum(dim=1) + extra / rho_kb
        viol = torch.clamp(sum_alo - (r0c - margin), min=0.0)   # Mbps
        return sum_c, viol, r0c

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sum_c, viol, _ = forward(x)
        loss = (-sum_c + pen * viol).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        xx = x.detach()
        w0 = torch.complex(xx[:, :M], xx[:, M:])
        pw = (w0.real ** 2 + w0.imag ** 2).sum(dim=1)
        w0 = w0 * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None]
    Ws = w0.numpy().astype(np.complex128)

    g_eval = np.sum(np.abs(h) ** 2, axis=1)
    evals = [evaluate_W_noma(g_eval, h, Ws[i], rho_batch[i], params) for i in range(Bn)]
    if verbose:
        for i, ev in enumerate(evals):
            print(f"    cand {i}: sum_c={ev['sum_c_mbps']:.4f} Mbps feasible={ev['feasible']} "
                  f"viol={ev['a_violation']:.4g} bps")
    return evals, Ws, P_tx


def optimize_noma(gamma0, rho, *, params: ZhaoParams | None = None, h=None, rng=None,
                  seed: int = 0, n_restarts: int = 4, n_iter: int = 300, lr: float = 0.02,
                  pen: float = 300.0, margin: float = 2e-4, W_init=None,
                  repair: bool = True, verbose: bool = False) -> dict:
    """固定 rho 的 NOMA W 优化（单波束 max-min；预算/优化器同 zhao_beam.optimize）。"""
    t0 = time.time()
    p = params or ZhaoParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = g.size
    if h is None:
        h = make_channel(g, rng=rng, seed=seed, M=int(getattr(p, "M", 4)))
    h = np.asarray(h, dtype=complex)
    if h.shape[0] != K:
        raise ValueError("h 与 gamma0 的 K 不一致")

    inits = _init_batch_noma(g, h, rho, p, n_restarts, seed, W_init=W_init)
    rho_batch = np.tile(rho, (inits.shape[0], 1))
    evals, Ws, _ = _run_batch_noma(h, rho_batch, inits, p, n_iter=n_iter, lr=lr,
                                   pen=pen, margin=margin, verbose=False)

    best_idx = 0
    for i in range(1, len(evals)):
        if _is_better(evals[i], evals[best_idx]):
            best_idx = i
    used_repair = False
    if repair and not evals[best_idx]["feasible"]:
        used_repair = True
        inits2 = np.stack([e["w0"] for e in evals])
        rho_batch2 = np.tile(rho, (inits2.shape[0], 1))
        ev2, Ws2, _ = _run_batch_noma(h, rho_batch2, inits2, p,
                                      n_iter=max(300, n_iter // 2), lr=max(lr * 0.3, 0.002),
                                      pen=max(pen * 20.0, 5000.0), margin=margin)
        evals = evals + ev2
        Ws = np.concatenate([Ws, Ws2], axis=0)
        best_idx = 0
        for i in range(1, len(evals)):
            if _is_better(evals[i], evals[best_idx]):
                best_idx = i

    best = dict(evals[best_idx])
    w0 = np.asarray(best["w0"], dtype=complex)
    n0 = max(float(np.linalg.norm(w0)), 1e-30)
    best.update({
        "method": "noma_w_opt",
        "n_restarts": int(inits.shape[0]),
        "n_iter": int(n_iter),
        "seed": int(seed),
        "repair_used": bool(used_repair),
        "all_feasible": [bool(e["feasible"]) for e in evals],
        "all_sum_c": [float(e["sum_c"]) for e in evals],
        "time_s": float(time.time() - t0),
        "unit_dir": (w0 / n0).copy(),
        "channel_model": "h_k=sqrt(gamma0_k)*u_k/||u_k||, u_k~CN(0,I_M)",
    })
    if verbose:
        print(f"[optimize_noma] sum_c={best['sum_c_mbps']:.4f} Mbps feasible={best['feasible']} "
              f"time={best['time_s']:.2f}s")
    return best


# ======================================================================
# 3. NOMA W-opt 的 rho 坐标搜索（方向固定，仅 rho 变；无内层 W 优化）
# ======================================================================
NOMA_RHO_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)


def _noma_with_unit(p, h, unit, rho):
    """给定单位方向 unit 与 rho：按 P_tx(rho) 缩放 w0 后精确评估。"""
    unit = np.asarray(unit, dtype=complex).reshape(-1)
    unit = unit / max(float(np.linalg.norm(unit)), 1e-30)
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    return evaluate_W_noma(None, h, np.sqrt(P_tx) * unit, rho, p)


def noma_rho_coord(p, h, unit, grid=NOMA_RHO_GRID, n_pass: int = 2) -> dict:
    """固定已优化的波束方向，对 rho 做与 zhao_baselines 同网格/同趟数的坐标搜索。

    注：w0 的 max-min 方向与 P_tx 无关，故方向可先由 W-opt 定；rho 只改变 P_tx(rho)
    与 1/rho 权重，可直接用 numpy 精算（无需再跑 Adam）。
    """
    h = np.asarray(h, dtype=complex)
    K = h.shape[0]
    best = None
    for r in grid:
        cand = _noma_with_unit(p, h, unit, np.full(K, float(r)))
        if _is_better(cand, best):
            best = cand
    rho = best["rho"].copy()
    for _ in range(n_pass):
        improved = False
        for k in range(K):
            for r in grid:
                trial = rho.copy()
                trial[k] = float(r)
                cand = _noma_with_unit(p, h, unit, trial)
                if _is_better(cand, best):
                    best = cand
                    rho = best["rho"].copy()
                    improved = True
        if not improved:
            break
    out = dict(best)
    out["method"] = "noma_w_opt_rho_coord"
    out["rho_final"] = rho.copy()
    out["n_pass"] = int(n_pass)
    return out


__all__ = [
    "evaluate_W_sdma", "mrt_sdma", "optimize_sdma",
    "evaluate_W_noma", "mrt_noma", "optimize_noma", "noma_rho_coord",
    "NOMA_RHO_GRID",
]
