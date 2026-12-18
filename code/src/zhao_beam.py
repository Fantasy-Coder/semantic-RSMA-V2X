# -*- coding: utf-8 -*-
"""zhao_beam.py —— Zhao 2025 (TCOM) §III-B 式(29)–(43) 的波束/功率优化 W。

只新增本文件；不改 `src/zhao.py`、`src/zhao_env.py` 与现有脚本。

一、为什么需要完整信道
----------------------
现有 `V2XChannel.snr_linear(1.0)` 只给标量
    gamma0_k = M / (PL_k * N0 * B)          （M=4，N0*B 是整带噪声，sigma^2=1）
即"1 W、MRT、独占全带"的接收 SNR。`ZhaoParams.rsma_rates` 在 MRT 等功率下
进一步把所有波束间干扰写成等增益：|h_k^H w_i|^2 = p_i * gamma0_k（旧版），
或按独立瑞利取期望：E|h_k^H w_i|^2 = p_i * gamma0_k / M（新版
`interference_exact=True`）。要做式(29)的 W 优化，必须有完整 h_k ∈ C^M。

本文件采用的信道（与 gamma0 的尺度严格一致）：
    u_k ~ CN(0, I_M) i.i.d.，h_k = sqrt(gamma0_k) * u_k / ||u_k||。
于是逐实现有
    ||h_k||^2 = gamma0_k          （sigma^2=1）
    w_k = sqrt(p_k) h_k / ||h_k||  =>  |h_k^H w_k|^2 = p_k * gamma0_k
    E|h_k^H w_i|^2 = p_i * gamma0_k / M   （i != k，独立瑞利方向）
最后一条正是 `ZhaoParams(interference_exact=True)` 的干扰项。

注意：题目里写的 `h_k = sqrt(gamma0_k) * u_k / ||u_k|| * sqrt(M)` 会得到
||h_k||^2 = M * gamma0_k，把 gamma0 里已经含的天线阵增益 M 又乘了一次，
MRT 期望信号会比现有模型大 10*log10(M) ≈ 6 dB。正确做法是**不要**再乘
sqrt(M)：gamma0_k = M/(PL*N0B) 中的 M 已经对应 ||h||^2 的期望；逐实现
归一（去掉 ||u_k||^2/M 的波动）后恰好 ||h_k||^2 = gamma0_k。
若想保留 ||u_k||^2 的随机幅度，可用 `make_channel(..., normalize=False)`，
此时 h = sqrt(gamma0/M) u，E||h||^2 = gamma0，但 MRT 期望信号会有
||u_k||^2/M 的波动，与现有标量模型对不齐。

二、固定 rho 后的优化问题（式(29)）
----------------------------------
    max_{a,W} sum_k (a_k + r_k^p) / rho_k
    s.t. sum_{k=0}^K ||w_k||^2 + p0*sum_k f(rho_k) <= P_max
         sum_k a_k <= r_0^c = min_k r_k^c
         a_k >= 0,  (a_k + r_k^p)/rho_k >= c_min
其中
    r_k^c = B log2(1 + |h_k^H w_0|^2 / (sum_{i>=1} |h_k^H w_i|^2 + 1))
    r_k^p = B log2(1 + |h_k^H w_k|^2 / (sum_{i!=k} |h_k^H w_i|^2 + 1))

给定 W 后 a 有闭式最优（与 `ZhaoParams.optimal_a` 相同）：
    a_lo,k = max(0, c_min*rho_k - r_k^p)
    extra = r_0^c - sum a_lo >= 0 时，把 extra 全给 1/rho 最大的用户；
    若 sum a_lo > r_0^c 则该 W 不可行（c_min 无法全部满足）。
因为 c_k=(a_k+r_k^p)/rho_k，所以只要 a 取最优闭式且可行，c_k>=c_min 自动成立。

三、数值优化器
--------------
用 torch autograd（CPU、float64、单线程）+ Adam 多起点：
  * 变量：W=[w_0,...,w_K] 的实部/虚部，共 (K+1)*2M 个实变量。
  * 功率：前向里把 W 归一化到总发射功率 P_tx = P_max - P_comp，严格满足
    (29a)（固定 rho 时 P_comp 为常数；最优解必用满功率）。
  * 目标：-sum_c + pen * [sum a_lo - (r_0^c - margin)]_+  （Mbps 尺度）。
  * 初始化：MRT 等功率（w_0 对准 K 个用户中 sum_c 最大者）+ 随机复高斯
    方向（公共功率占比在 [rho_c_min, rho_c_max] 对数均匀抽）。
  * 多起点同一批并行 Adam（R×... 张量），余弦退火 lr，取可行解中 sum_c 最大。
  * 返回 numpy 精确重算的 sum_c，不用 torch 的数值做最终结果。
  * `fixed_rho_c=True` 时额外固定 ||w_0||^2 = rho_c P_tx（只优化方向），
    用来区分"方向/干扰优化"与"公共/私有功率重新分配"的贡献。

四、公开接口
------------
    make_channel(gamma0, rng=None, seed=..., M=4, normalize=True) -> h (K,M) complex
    evaluate_W(gamma0, h, W, rho, params=None) -> dict（精确速率、a、sum_c、可行性）
    mrt_legacy(gamma0, rho, rho_c=0.2, params=None) -> dict（当前标量模型，MRT 等功率）
    mrt_realized(gamma0, h, rho, rho_c=0.2, params=None) -> dict（真实 h 的 MRT 等功率）
    optimize(gamma0, rho, rho_c=0.2, **kw) -> dict（核心；含 sum_c, W, p, p_c, p_k ...）
    optimize_rho_coord(gamma0, rho_init=None, rho_c=0.2, **kw) -> dict（坐标搜索 rho + W 优化）

说明：`rho_c` 在 `optimize` 里只是**初始**公共功率占比（以及 fixed_rho_c=True 时
的硬约束）；自由 W 优化按式(29)不固定公共/私有功率之比，由优化器自己定。
"""
from __future__ import annotations

import time

import numpy as np

from .zhao import ZhaoParams

# torch 延迟导入：本模块的 numpy 工具（evaluate/mrt）不依赖 torch。
_TORCH = None


def _torch():
    global _TORCH
    if _TORCH is None:
        import torch  # noqa: F401
        _TORCH = torch
        # 只占 1 个 CPU 线程，避免和主线程的 DDPG 训练抢核
        torch.set_num_threads(1)
    return _TORCH


# ======================================================================
# 1. 完整信道生成
# ======================================================================
def make_channel(gamma0, rng=None, seed=0, M: int = 4, normalize: bool = True):
    """生成完整信道 h_k ∈ C^M。

    参数
    ----
    gamma0 : (K,) 数组，`V2XChannel.snr_linear(1.0)` 给出的 1 W 独占全带 SNR；
             它已经含 M 天线 MRT 阵增益（gamma0 = M/(PL*N0B)）。
    rng    : numpy Generator；None 时用 seed 新建。
    M      : 天线数（默认 4，与 `ZhaoParams.M` 一致）。
    normalize : True（默认）→ h_k = sqrt(gamma0_k) u_k/||u_k||，逐实现 ||h_k||^2=gamma0_k；
                False → h_k = sqrt(gamma0_k/M) u_k（E||h_k||^2=gamma0_k，幅度有随机波动）。

    返回 h: (K,M) complex128。
    """
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    if rng is None:
        rng = np.random.default_rng(seed)
    u = (rng.standard_normal((g.size, M)) + 1j * rng.standard_normal((g.size, M))) / np.sqrt(2.0)
    if normalize:
        norm = np.linalg.norm(u, axis=1, keepdims=True)
        direction = u / np.maximum(norm, 1e-30)
        return np.sqrt(np.maximum(g, 0.0))[:, None] * direction
    return np.sqrt(np.maximum(g, 0.0) / M)[:, None] * u


# ======================================================================
# 2. 精确评估（numpy；所有对外数字都从这里来）
# ======================================================================
def _rates_from_W(h, W, params):
    """由 h、W 精确计算 r_c, r_p（bps），不施加任何近似。"""
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    A = h.conj() @ W.T                       # (K, K+1): A[k,i] = h_k^H w_i
    S = np.abs(A) ** 2
    B = params.B_hz
    r_c = B * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + 1.0))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = B * np.log2(1.0 + diag / (int_p + 1.0))
    return r_c, r_p


def evaluate_W(gamma0, h, W, rho, params: ZhaoParams | None = None) -> dict:
    """给定完整 h、波束矩阵 W（(K+1,M)）与 rho，按式(29)精确评估。

    a 用 `ZhaoParams.optimal_a` 闭式；若 sum a_lo > r_0^c 则 `feasible=False`
    （此时 a 取 a_lo 仅作违约量诊断，`a_violation` 给出超出量，单位 bps）。
    返回的所有速率/sum_c 单位均为 bps（与 zhao.py 口径一致）。
    """
    p = params or ZhaoParams()
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    K = h.shape[0]
    if W.shape != (K + 1, h.shape[1]):
        raise ValueError(f"W 形状应为 {(K + 1, h.shape[1])}，收到 {W.shape}")
    if rho.size != K or gamma0.size != K:
        raise ValueError("gamma0 / rho 的长度必须等于 K")

    r_c, r_p = _rates_from_W(h, W, p)
    r_0c = float(np.min(r_c))
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    a = p.optimal_a(rho, r_p, r_0c)
    a_feasible = a is not None
    if not a_feasible:
        a = a_lo.copy()
    c = (a + r_p) / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-9)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-6))
    slack = r_0c - sum_alo
    feasible = bool(a_feasible and c_min_ok and power_ok)
    out = {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1e6,
        "W": W,
        "p": p_vec,                       # [||w_0||^2, ||w_1||^2, ..., ||w_K||^2]
        "p_c": float(p_vec[0]),
        "p_k": p_vec[1:].copy(),
        "rho": rho.copy(),
        "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(slack),          # r_0c - sum a_lo (>=0 可行)
        "a_violation": float(max(0.0, -slack)),
        "a_feasible": bool(a_feasible),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": tx_power,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": feasible,
    }
    return out


def _is_better(cand: dict, best: dict | None) -> bool:
    """可行优先；都可行比 sum_c；都不可行比违约量（小者优，再比 sum_c）。"""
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
# 3. 两个 MRT 等功率参照解（a 基线）
# ======================================================================
def mrt_legacy(gamma0, rho, rho_c: float = 0.2, params: ZhaoParams | None = None) -> dict:
    """当前（标量/等增益）模型下的 MRT 等功率解：p_c=rho_c P_tx，p_k 等分。

    直接调用 `ZhaoParams.rsma_rates`（默认 interference_exact=True；
    传入 `ZhaoParams(interference_exact=False)` 可得旧"最坏干扰"口径）。
    """
    p = params or ZhaoParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = g.size
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    p_c = float(rho_c) * P_tx
    p_k = np.full(K, (P_tx - p_c) / K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)
    a = p.optimal_a(rho, r_p, r_0c)
    feasible = a is not None
    if a is None:
        a_lo = np.maximum(0.0, p.c_min * rho - r_p)
        a = a_lo.copy()
        a_violation = max(0.0, float(np.sum(a_lo) - r_0c))
    else:
        a_violation = 0.0
    c = (a + r_p) / rho
    p_vec = np.concatenate([[p_c], p_k])
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1e6,
        "p": p_vec, "p_c": p_c, "p_k": p_k,
        "rho": rho.copy(),
        "r_c": r_c, "r_p": r_p, "r_0c": r_0c,
        "a": a, "c": c,
        "a_violation": a_violation,
        "a_feasible": bool(feasible),
        "c_min_ok": bool(np.all(c >= p.c_min - 1e-6)),
        "P_comp": P_comp, "tx_power": float(np.sum(p_vec)),
        "power_used": P_comp + float(np.sum(p_vec)),
        "power_ok": bool(P_comp + float(np.sum(p_vec)) <= p.P_max + 1e-9),
        "feasible": bool(feasible and np.all(c >= p.c_min - 1e-6)),
        "interference_exact": bool(getattr(p, "interference_exact", True)),
        "method": "mrt_legacy",
    }


def mrt_realized(gamma0, h, rho, rho_c: float = 0.2,
                 params: ZhaoParams | None = None) -> dict:
    """真实完整信道上的 MRT 等功率解（与 mrt_legacy 同功率分配）。

    w_k = sqrt(p_k) h_k/||h_k||  (k=1..K)，p_c=rho_c P_tx，p_k 等分；
    公共波束 w_0 在 K 个"MRT 对准用户 j"候选中选 Σc 最大者。这是在真实
    信道下能实际达到的 MRT 等功率基线（单个 w_0 不可能同时对准所有 h_k）。
    返回 dict 额外带 `mrt_target`（w_0 对准的用户下标）。
    """
    p = params or ZhaoParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    K = h.shape[0]
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    p_c = float(rho_c) * P_tx
    p_k = np.full(K, (P_tx - p_c) / K)
    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    Wpriv = np.sqrt(p_k)[:, None] * h / np.maximum(hnorm, 1e-30)
    best, target = None, -1
    for j in range(K):
        w0 = np.sqrt(p_c) * h[j] / max(float(np.linalg.norm(h[j])), 1e-30)
        W = np.vstack([w0[None, :], Wpriv])
        ev = evaluate_W(g, h, W, rho, p)
        if _is_better(ev, best):
            best, target = ev, j
    best = dict(best)
    best["mrt_target"] = int(target)
    best["method"] = "mrt_realized"
    return best


# ======================================================================
# 4. 核心：torch 批量 Adam 优化
# ======================================================================
def _init_batch(gamma0, h, rho, params, rho_c, n_restarts, seed, W_init=None):
    """构造多起点初始 W 批次 (R,K+1,M)。"""
    p = params
    K, M = h.shape
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    inits = []
    if W_init is not None:
        inits.append(np.asarray(W_init, dtype=complex).copy())
    # MRT 等功率，w_0 取 K 个目标里 Σc 最大者
    mrt = mrt_realized(gamma0, h, rho, rho_c=rho_c, params=p)
    inits.append(np.asarray(mrt["W"]).copy())
    rng = np.random.default_rng(int(seed) + 104729)
    lo = max(float(getattr(p, "rho_c_min", 0.02)), 0.01)
    hi = max(float(getattr(p, "rho_c_max", 0.60)), lo + 0.01)
    while len(inits) < n_restarts:
        W = (rng.standard_normal((K + 1, M)) + 1j * rng.standard_normal((K + 1, M))) / np.sqrt(2.0)
        frac = float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))   # 目标公共功率占比
        scale = np.ones(K + 1)
        # 私有方向共 K*M 个复元素、公共 M 个：令期望能量比 = frac/(1-frac)
        scale[0] = np.sqrt(frac / max(1.0 - frac, 1e-9) * K)
        W = W * scale[:, None]
        W = W * np.sqrt(P_tx / max(float(np.sum(np.abs(W) ** 2)), 1e-30))
        inits.append(W)
    return np.stack(inits[:n_restarts])


def _run_batch(h, rho_batch, W_init_batch, params, *, fixed_rho_c: bool = False,
               rho_c: float = 0.2, n_iter: int = 600, lr: float = 0.02,
               pen: float = 300.0, margin: float = 2e-4, verbose: bool = False):
    """对 B 个候选（可各自不同 rho、不同初始 W）并行 Adam；返回 (evals, Ws)。"""
    torch = _torch()
    h = np.asarray(h, dtype=complex)
    rho_batch = np.asarray(rho_batch, dtype=float)
    W_init_batch = np.asarray(W_init_batch, dtype=complex)
    Bn, Kp1, M = W_init_batch.shape
    K = Kp1 - 1
    assert h.shape == (K, M) and rho_batch.shape == (Bn, K)

    rho_np = rho_batch
    P_comp = params.p0 * np.array([float(np.sum(params.load(r))) for r in rho_np])
    P_tx = np.maximum(params.P_max - P_comp, 1e-9)
    Bmhz = params.B_hz / 1e6
    cm = params.c_min / 1e6
    kb = np.argmax(1.0 / rho_np, axis=1)

    H = torch.tensor(h, dtype=torch.complex128)
    rho_t = torch.tensor(rho_np, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    kb_t = torch.tensor(kb, dtype=torch.long)
    x0 = np.concatenate([W_init_batch.real, W_init_batch.imag], axis=2).astype(np.float64)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        if fixed_rho_c:
            n0 = torch.sqrt((Wc[:, 0, :].real ** 2 + Wc[:, 0, :].imag ** 2).sum(dim=1) + 1e-30)
            npriv = torch.sqrt((Wc[:, 1:, :].real ** 2 + Wc[:, 1:, :].imag ** 2).sum(dim=(1, 2)) + 1e-30)
            w0 = Wc[:, 0:1, :] * (torch.sqrt(rho_c * P_tx_t) / n0)[:, None, None]
            wp = Wc[:, 1:, :] * (torch.sqrt((1.0 - rho_c) * P_tx_t) / npriv)[:, None, None]
            Wc = torch.cat([w0, wp], dim=1)
        else:
            pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
            Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
        A = torch.einsum("km,bim->bki", H.conj(), Wc)       # (B,K,K+1)
        S = A.real ** 2 + A.imag ** 2
        sig_c = S[:, :, 0]
        int_c = S[:, :, 1:].sum(dim=2)
        r_c = Bmhz * torch.log2(1.0 + sig_c / (int_c + 1.0))
        diag = torch.diagonal(S[:, :, 1:], dim1=1, dim2=2)  # (B,K)
        int_p = S[:, :, 1:].sum(dim=2) - diag
        r_p = Bmhz * torch.log2(1.0 + diag / (int_p + 1.0))
        r0c = r_c.min(dim=1).values
        a_lo = torch.clamp(cm * rho_t - r_p, min=0.0)
        sum_alo = a_lo.sum(dim=1)
        extra = r0c - sum_alo
        rho_kb = rho_t.gather(1, kb_t[:, None]).squeeze(1)
        sum_c = ((a_lo + r_p) / rho_t).sum(dim=1) + extra / rho_kb
        viol = torch.clamp(sum_alo - (r0c - margin), min=0.0)   # Mbps
        return sum_c, viol, r0c, r_p, r_c

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.02)
    for _ in range(n_iter):
        opt.zero_grad()
        sum_c, viol, _, _, _ = forward(x)
        loss = (-sum_c + pen * viol).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        _, _, _, _, _ = forward(x)
        xx = x.detach()
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        if fixed_rho_c:
            n0 = torch.sqrt((Wc[:, 0, :].real ** 2 + Wc[:, 0, :].imag ** 2).sum(dim=1) + 1e-30)
            npriv = torch.sqrt((Wc[:, 1:, :].real ** 2 + Wc[:, 1:, :].imag ** 2).sum(dim=(1, 2)) + 1e-30)
            w0 = Wc[:, 0:1, :] * (torch.sqrt(rho_c * P_tx_t) / n0)[:, None, None]
            wp = Wc[:, 1:, :] * (torch.sqrt((1.0 - rho_c) * P_tx_t) / npriv)[:, None, None]
            Wc = torch.cat([w0, wp], dim=1)
        else:
            pw = (Wc.real ** 2 + Wc.imag ** 2).sum(dim=(1, 2))
            Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
    Ws = Wc.numpy().astype(np.complex128)

    g_eval = np.sum(np.abs(h) ** 2, axis=1)   # 逐实现 ||h_k||^2；归一化信道下即 gamma0
    evals = [evaluate_W(g_eval, h, Ws[i], rho_np[i], params) for i in range(Bn)]
    if verbose:
        for i, ev in enumerate(evals):
            print(f"    cand {i}: sum_c={ev['sum_c_mbps']:.4f} Mbps feasible={ev['feasible']} "
                  f"viol={ev['a_violation']:.4g} bps")
    return evals, Ws, P_tx


def optimize(gamma0, rho, rho_c: float = 0.2, *, params: ZhaoParams | None = None,
             h=None, rng=None, seed: int = 0, n_restarts: int = 8,
             n_iter: int = 600, lr: float = 0.02, pen: float = 300.0,
             margin: float = 2e-4, fixed_rho_c: bool = False,
             W_init=None, repair: bool = True, verbose: bool = False) -> dict:
    """固定 rho 的波束/功率优化（式(29)）；返回 sum_c 与 W/p。

    参数
    ----
    gamma0 : (K,) 线性 SNR（1 W 独占全带，含 M 阵增益）。
    rho    : (K,) 给定语义压缩比（本函数不优化 rho）。
    rho_c  : 仅用作 MRT/随机初始化的公共功率占比（fixed_rho_c=True 时为硬约束）。
    h      : 可选完整信道 (K,M)；不给时用 make_channel(gamma0, rng/seed, M=params.M)。
             做基线对比时**必须**传同一 h 给 a)/b)。
    seed   : 随机起点种子（同 seed 结果可复现）。
    n_restarts : 起点个数（MRT 1 个 + 随机若干；W_init 另占 1 个）。
    n_iter : Adam 迭代数；lr/pen/margin 见 `_run_batch`。
    fixed_rho_c : True 时固定 ||w_0||^2 = rho_c*P_tx（只优化方向，隔离功率重分配）。
    repair : 若全部起点不可行，再用更大罚权从末态修一轮。
    """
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

    inits = _init_batch(g, h, rho, p, rho_c, n_restarts, seed, W_init=W_init)
    rho_batch = np.tile(rho, (inits.shape[0], 1))
    evals, Ws, _ = _run_batch(h, rho_batch, inits, p, fixed_rho_c=fixed_rho_c,
                              rho_c=rho_c, n_iter=n_iter, lr=lr, pen=pen,
                              margin=margin, verbose=False)

    best_idx = 0
    for i in range(1, len(evals)):
        if _is_better(evals[i], evals[best_idx]):
            best_idx = i
    used_repair = False
    if repair and not evals[best_idx]["feasible"]:
        used_repair = True
        inits2 = np.stack([e["W"] for e in evals])
        rho_batch2 = np.tile(rho, (inits2.shape[0], 1))
        ev2, Ws2, _ = _run_batch(h, rho_batch2, inits2, p, fixed_rho_c=fixed_rho_c,
                                 rho_c=rho_c, n_iter=max(300, n_iter // 2), lr=max(lr * 0.3, 0.002),
                                 pen=max(pen * 20.0, 5000.0), margin=margin, verbose=False)
        evals = evals + ev2
        Ws = np.concatenate([Ws, Ws2], axis=0)
        best_idx = 0
        for i in range(1, len(evals)):
            if _is_better(evals[i], evals[best_idx]):
                best_idx = i

    best = dict(evals[best_idx])
    best.update({
        "method": "w_opt_fixed_rhoc" if fixed_rho_c else "w_opt",
        "rho_c_init": float(rho_c),
        "fixed_rho_c": bool(fixed_rho_c),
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
        print(f"[optimize] sum_c={best['sum_c_mbps']:.4f} Mbps feasible={best['feasible']} "
              f"rho_c_init={rho_c} fixed={fixed_rho_c} time={best['time_s']:.2f}s")
    return best


# ======================================================================
# 5. rho 坐标搜索（W 优化作为内层）
# ======================================================================
def optimize_rho_coord(gamma0, rho_init=None, rho_c: float = 0.2, *,
                       params: ZhaoParams | None = None, h=None, seed: int = 0,
                       rng=None, grid=(1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25),
                       n_pass: int = 1, n_restarts: int = 8, n_iter: int = 600,
                       n_iter_coord: int = 250, lr: float = 0.02,
                       lr_coord: float = 0.015, pen: float = 300.0,
                       margin: float = 2e-4, fixed_rho_c: bool = False,
                       init_result: dict | None = None,
                       verbose: bool = True) -> dict:
    """坐标搜索 rho（内层：给定 rho 做 W 优化）+ 末次多起点 W 优化。

    流程
    ----
    1) rho_init 若未给：用现有 `ZhaoParams.solve_coord(gamma0, rho_c)` 的 rho
       （旧 MRT 标量模型下的坐标搜索解），作为"相同 rho"的起点。
    2) 在 rho_init 上做完整 `optimize` 得 best。
    3) 逐用户 k 把 rho_k 依次换成 grid 中各值（其余固定），以 best['W'] 为初值
       批量 warm-start 优化（n_iter_coord 步），取可行且 sum_c 更大者；扫 n_pass 遍。
    4) 在最优点 rho 上再做一次完整多起点 `optimize`（初值含 warm start）作为最终解。
    返回 dict 同 optimize，另含 rho_init/rho_final/sum_c_rho_init_wopt/
    coordinate_history/legacy_solve_coord_sum_c 等。
    """
    t0 = time.time()
    p = params or ZhaoParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    K = g.size
    if h is None:
        h = make_channel(g, rng=rng, seed=seed, M=int(getattr(p, "M", 4)))
    h = np.asarray(h, dtype=complex)
    legacy = p.solve_coord(g, rho_c=rho_c)
    if rho_init is None:
        rho_init = legacy["rho"].copy() if legacy is not None else np.full(K, p.rho_min)
    rho_init = np.asarray(rho_init, dtype=float).copy()
    legacy_sum = None if legacy is None else float(legacy["sum_c"])

    if init_result is not None:
        best = dict(init_result)
    else:
        best = optimize(g, rho_init, rho_c=rho_c, params=p, h=h, seed=seed,
                        n_restarts=n_restarts, n_iter=n_iter, lr=lr, pen=pen,
                        margin=margin, fixed_rho_c=fixed_rho_c)
    sum_c_at_rho_init = best["sum_c"]
    best_rho = rho_init.copy()
    history = [{"pass": 0, "k": -1, "rho_k": None, "sum_c": best["sum_c"]}]

    for pa in range(n_pass):
        improved_any = False
        for k in range(K):
            cand_vals = [float(r) for r in grid if abs(float(r) - best_rho[k]) > 1e-9]
            if not cand_vals:
                continue
            rows = np.tile(best_rho, (len(cand_vals), 1))
            for r, row in zip(cand_vals, rows):
                row[k] = r
            W_b = np.tile(best["W"], (len(cand_vals), 1, 1))
            ev_c, _, _ = _run_batch(h, rows, W_b, p, fixed_rho_c=fixed_rho_c,
                                    rho_c=rho_c, n_iter=n_iter_coord, lr=lr_coord,
                                    pen=pen, margin=margin, verbose=False)
            # 在当前最佳相同 rho 下同样 warm-start 再跑一次（公平：候选与现状同预算）
            cur_ev, _, _ = _run_batch(h, best_rho[None, :], best["W"][None, :, :], p,
                                      fixed_rho_c=fixed_rho_c, rho_c=rho_c,
                                      n_iter=n_iter_coord, lr=lr_coord, pen=pen,
                                      margin=margin, verbose=False)
            if _is_better(cur_ev[0], best) and cur_ev[0]["sum_c"] > best["sum_c"] + 1e-9:
                best = dict(cur_ev[0])
                history.append({"pass": pa + 1, "k": int(k), "rho_k": float(best_rho[k]),
                                "sum_c": best["sum_c"], "note": "warm refresh"})
            bi = -1
            for i, ev in enumerate(ev_c):
                if _is_better(ev, best) and ev["sum_c"] > best["sum_c"] + 1e-9:
                    if bi < 0 or _is_better(ev, ev_c[bi]):
                        bi = i
            if bi >= 0:
                best = dict(ev_c[bi])
                best_rho = rows[bi].copy()
                improved_any = True
                history.append({"pass": pa + 1, "k": int(k), "rho_k": float(best_rho[k]),
                                "sum_c": best["sum_c"]})
                if verbose:
                    print(f"  [rho-coord] pass {pa + 1} k={k} -> rho_k={best_rho[k]:.2f} "
                          f"sum_c={best['sum_c'] / 1e6:.4f} Mbps", flush=True)
        if not improved_any:
            break

    final = optimize(g, best_rho, rho_c=rho_c, params=p, h=h, seed=seed,
                     n_restarts=n_restarts, n_iter=n_iter, lr=lr, pen=pen,
                     margin=margin, fixed_rho_c=fixed_rho_c, W_init=best["W"])
    final = dict(final)
    final.update({
        "method": "w_opt_rho_coord",
        "rho_init": rho_init.copy(),
        "rho_final": best_rho.copy(),
        "sum_c_rho_init_wopt": float(sum_c_at_rho_init),
        "sum_c_rho_coord_warm": float(best["sum_c"]),
        "legacy_solve_coord_sum_c": legacy_sum,
        "coordinate_history": history,
        "n_pass": int(n_pass),
        "grid": tuple(float(x) for x in grid),
        "n_rho_changed": int(np.sum(np.abs(np.asarray(best_rho) - np.asarray(rho_init)) > 1e-9)),
        "time_s_total": float(time.time() - t0),
    })
    if verbose:
        print(f"[optimize_rho_coord] sum_c={final['sum_c_mbps']:.4f} Mbps "
              f"rho_init={np.round(rho_init, 2)} -> rho_final={np.round(best_rho, 2)} "
              f"time={final['time_s_total']:.2f}s")
    return final
