# -*- coding: utf-8 -*-
"""zhao_baselines.py —— Zhao 2025 §IV 的三个基线（本文件只新建，不改 zhao*.py）。

Zhao 原文 §IV (L1160–1169) 只点名了三个 benchmark，**没有给出它们的速率公式**：
    PSCom-RSMA / PSCom-NOMA / PSCom-SDMA / Non-semantic-RSMA
本文件按 RSMA 的**标准特例**实现（论文/报告里必须声明这是本文的显式化，不是原文逐字公式）：

1) PSCom-SDMA（仅私有流）：
       p_c = 0,  p_k = P_tx / K,  a = 0
       r_k^p = B log2(1 + p_k γ0_k / (Σ_{i≠k} p_i γ0_k / M + 1))
       c_k = r_k^p / ρ_k
   仍是 PSCom：保留语义压缩与计算功耗 p_comp = p0·Σ_k f(ρ_k)，P_tx = P_max − p_comp。
   ρ 用与 Zhao-Ref+ 相同的坐标搜索（网格 {1,.85,.7,.55,.4,.3,.25}，2 趟）。
   c_min 可行性判据与 `ZhaoParams._pack` 同构：`_pack` 里 `optimal_a` 不可行 ⇔
   Σ_k [c_min·ρ_k − r_k^p]_+ > r_0c（r_0c = 0 对 SDMA）；SDMA 没有 `a` 可补，
   故候选可行 ⇔ Σ_k [c_min·ρ_k − r_k^p]_+ ≤ 1e-6（且总功率不超 P_max）。

2) PSCom-NOMA（仅公共流）：
       p_k = 0,  p_c = P_tx,  r_c = rsma_rates(γ0, P_tx, 0)[0],  r_0c = min_k r_c,k
       a_k ≥ c_min·ρ_k,  Σ_k a_k ≤ r_0c
   目标 Σ (a_k + r_k^p)/ρ_k 在 r_k^p = 0 时退化为 Σ a_k/ρ_k；与 `optimal_a` 完全同逻辑：
   先满足全部下界 a_lo = c_min·ρ，余额全给 1/ρ_k 最大者。c_k = a_k/ρ_k。
   ρ 坐标搜索同上。`_pack` 的可行性规则：Σ a_lo ≤ r_0c + 1e-6。

3) Non-semantic-RSMA（无语义压缩的 RSMA）：
       ρ_k = 1, p_comp = 0, P_tx = P_max；p_c = p_c_frac·P_max，
       p_k = (P_max − p_c)/K（等功率），r_c/r_p/r_0c 用 ZhaoParams.rsma_rates 同口径。
       a_lo,k = max(0, c_min − r_k^p)，Σ a_lo ≤ r_0c 时把余额均分（ρ≡1 时各用户权重相同，
       均分与 `optimal_a` 的"给 1/ρ 最大者"同为最优：Σc = r_0c + Σr_p 与 a 分配无关）；
       c_k = a_k + r_k^p。
       p_c_frac 在 {0.1,0.2,0.3,0.4} 上取 Σc 最大者（小网格搜索，见 solve_nonsemantic）；
       原文未给 p_c 取值，固定 0.2 会人为压低非语义基线，故用同口径小网格搜索。

不可行兜底（低 P_max / 高噪声时可能整点不可行）：
   若某拍所有候选都不满足 c_min（或功率），不返回 None，也不退化成 Even；按
   "可行优先 → 可行时 Σc 最大 → 不可行时 min_k c_k/c_min 最大（最小违反）→ Σc 最大"
   的字典序继续坐标搜索/选点。不可行拍 c_min_ok=False，由环境罚项计入 reward。
   （NOMA/SDMA 的兜底分配同样取最小违反：NOMA 令 a_k = r_0c·ρ_k/Σρ 使各 c_k 相等；
    SDMA 无可分配变量，只能选 min_k c_k/c_min 最大的 ρ 候选。）

★ 环境对齐（必须透明声明；不改环境源码，只在策略 `act()` 里设置 env 实例属性）：
   `ZhaoSemanticEnv` 的默认动作空间把 p_c_frac 限制在 [0.02, 0.6]，且 logit 被 clip
   到 ±3 ⇒ 实际只能取 [0.0475, 0.5725]，rho 只能取 [0.2856, 0.9644]。
   若直接把 SDMA 的 p_c=0 / NOMA 的 p_c=1 交给 `_encode_solver_action`，会被静默截断
   （SDMA 实际 p_c_frac=0.0475；NOMA 实际只有 0.5725，变成 57% 公共流的 RSMA），
   不再是 NOMA/SDMA。为使基线在**评测环境里**真正按定义执行：
     · SDMA：把 env.rho_c_min/max 设为 [-1e-4, +1e-4]（原实例属性），再调
       `_encode_solver_action(env, sol, rho_c=0.0)` → 解码 p_c_frac ≡ 0.0；
     · NOMA：设为 [1−1e-4, 1+1e-4]，再以 rho_c=1.0 编码 → 解码 p_c_frac ≡ 1.0；
     · Non-semantic-RSMA：把 env.p.p0 临时置 0（无语义压缩 ⇒ p_comp=0、P_tx=P_max），
       把 env.p.rho_min 置 1−1e-6 使 ρ 解码 ≈1.0（否则 rho=1 被截成 0.9644，白得 3.7%
       语义速率膨胀）；每集开始（env.t==0）先用原始 p0 按 `reset` 同式重算 c_scale，
       使 reward 归一化基准与其他策略完全一致。
   rho 的编码仍统一走 `zhao_bench._encode_solver_action`（ρ=1→0.9644、ρ=0.25→0.2856
   的 clip 对所有策略一视同仁，包含 Ref+）。`zhao_bench.evaluate` 对每个策略新建 env，
   故本文件的实例属性修改不会串到其他策略。
"""
from __future__ import annotations

import os
import sys

import numpy as np

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:  # zhao_bench.py 已在 2026-12-20 清理中移除；仅 env-rollout 的编码路径需要它
    from zhao_bench import _encode_solver_action  # noqa: E402
except ImportError:  # pragma: no cover - 保留 solve_* 求解器可用，编码路径按需恢复
    def _encode_solver_action(*args, **kwargs):  # type: ignore[misc]
        raise ImportError(
            "zhao_bench.py was removed in the 2026-12-20 cleanup; restore it via "
            "`git checkout pre-cleanup-v5 -- code/scripts/zhao_bench.py` if you need "
            "the env-rollout encoding path."
        )

# 与 ZhaoParams.solve_coord 相同的网格 / 趟数
RHO_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)
N_PASS = 2
# Non-semantic-RSMA 的公共流功率占比小网格
NONSEM_PC_GRID = (0.10, 0.20, 0.30, 0.40)
_CMIN_TOL = 1e-6     # 与 ZhaoParams._pack / optimal_a 的可行性容差一致
_POWER_TOL = 1e-6
_PC_EPS = 1e-4       # 退化 p_c 区间：target±eps，使 _encode_solver_action 的 logit=0


# ---------------------------------------------------------------------------
# 通用候选构造 / 排序
# ---------------------------------------------------------------------------
def _candidate(p, rho, p_c_frac, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp):
    """打包一个基线候选，返回与 `_encode_solver_action` 兼容的 sol dict。

    sol 至少含 "a" 与 "rho"（编码器用）；其余键供诊断/报告。
    """
    rho = np.asarray(rho, dtype=float)
    a = np.asarray(a, dtype=float)
    p_k = np.asarray(p_k, dtype=float)
    c = p.semantic_rate(a, r_p, rho)
    power = float(p_c + np.sum(p_k) + p_comp)
    feasible = bool(feasible and power <= p.P_max + _POWER_TOL)
    min_ratio = float(np.min(c) / max(p.c_min, 1e-12))
    return {
        "a": a, "rho": rho, "p_c_frac": float(p_c_frac),
        "p_c": float(p_c), "p_k": p_k, "p_comp": float(p_comp),
        "r_c": np.asarray(r_c, dtype=float),
        "r_p": np.asarray(r_p, dtype=float),
        "r_0c": float(r_0c), "c": c,
        "sum_c": float(np.sum(c)),
        "power": power,
        "feasible": feasible,
        "min_ratio": min_ratio,
        "c_min_ok": bool(np.all(c >= p.c_min - 1e-6)),
    }


def _better(cand, best) -> bool:
    """字典序：可行优先；可行比 Σc；不可行比最小违反 min_k c_k/c_min，再比 Σc。"""
    if best is None:
        return True
    if cand["feasible"] != best["feasible"]:
        return cand["feasible"]
    if cand["feasible"]:
        return cand["sum_c"] > best["sum_c"]
    if cand["min_ratio"] != best["min_ratio"]:
        return cand["min_ratio"] > best["min_ratio"]
    return cand["sum_c"] > best["sum_c"]


def _coord_search(g, pack_fn, grid=RHO_GRID, n_pass=N_PASS):
    """逐用户坐标搜索（同 ZhaoParams.solve_coord 的网格/两趟），候选不可行即被跳过
    （仅当所有候选都不可行时才按最小违反兜底，见模块说明）。"""
    g = np.asarray(g, dtype=float)
    K = len(g)
    best = None
    for r in grid:
        cand = pack_fn(g, np.full(K, float(r)))
        if _better(cand, best):
            best = cand
    if best is None:
        raise RuntimeError("empty rho grid")
    rho = best["rho"].copy()
    for _ in range(n_pass):
        for k in range(K):
            for r in grid:
                trial = rho.copy()
                trial[k] = float(r)
                cand = pack_fn(g, trial)
                if _better(cand, best):
                    best = cand
                    rho = best["rho"].copy()
    return best


# ---------------------------------------------------------------------------
# 1) PSCom-SDMA
# ---------------------------------------------------------------------------
def sdma_pack(p, g, rho):
    """给定 ρ：SDMA（无公共流、等功率私有流、a=0）的速率/语义速率与可行性。"""
    g = np.asarray(g, dtype=float)
    rho = np.asarray(rho, dtype=float)
    K = len(g)
    p_comp = p.p0 * float(np.sum(p.load(rho)))
    p_tx = max(p.P_max - p_comp, 1e-9)
    p_c = 0.0
    p_k = np.full(K, p_tx / K)
    r_c, r_p, r_0c = p.rsma_rates(g, 0.0, p_k)
    a = np.zeros(K)
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    feasible = bool(float(np.sum(a_lo)) <= _CMIN_TOL)   # `_pack` with r_0c=0
    return _candidate(p, rho, 0.0, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp)


def solve_sdma(p, gamma0, grid=RHO_GRID, n_pass=N_PASS):
    g = np.asarray(gamma0, dtype=float)
    return _coord_search(g, lambda gg, rr: sdma_pack(p, gg, rr), grid=grid, n_pass=n_pass)


# ---------------------------------------------------------------------------
# 2) PSCom-NOMA
# ---------------------------------------------------------------------------
def _waterfill_equalize(r_p, r_0c):
    """给 r_p，用 Σa ≤ r_0c 把各 c_k=r_p,k+a_k 抬到同一水位（max-min，兜底用）。"""
    r = np.asarray(r_p, dtype=float)
    K = len(r)
    order = np.argsort(r)
    rs = r[order]
    a = np.zeros(K)
    cum = 0.0
    m = 0
    t = 0.0
    for m in range(1, K + 1):
        cum += float(rs[m - 1])
        t = (r_0c + cum) / m
        if m == K or t <= float(rs[m]):
            break
    a[order[:m]] = np.maximum(0.0, t - rs[:m])
    return a


def noma_pack(p, g, rho):
    """给定 ρ：NOMA（无私有流、p_c=P_tx、闭式 a、c=a/ρ）的速率/语义速率与可行性。"""
    g = np.asarray(g, dtype=float)
    rho = np.asarray(rho, dtype=float)
    K = len(g)
    p_comp = p.p0 * float(np.sum(p.load(rho)))
    p_tx = max(p.P_max - p_comp, 1e-9)
    p_c = float(p_tx)
    p_k = np.zeros(K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)   # p_k=0 ⇒ r_p 恒 0（数值上精确 0）
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    power_probe = float(p_c + np.sum(p_k) + p_comp)
    if float(np.sum(a_lo)) <= r_0c + _CMIN_TOL and power_probe <= p.P_max + _POWER_TOL:
        a = p.optimal_a(rho, r_p, r_0c)            # 与 Ref+ 完全同逻辑（r_p=0）
        if a is None:                              # 理论不会到；保守兜底
            a = _waterfill_equalize(r_p, r_0c)
        feasible = True
    else:
        # 最小违反兜底：a_k ∝ ρ_k ⇒ c_k = r_0c/Σρ 全相等（max-min 等水位）
        s = float(np.sum(rho))
        a = r_0c * rho / max(s, 1e-12) if s > 0 else np.zeros(K)
        feasible = False
    return _candidate(p, rho, 1.0, p_c, p_k, r_c, r_p, r_0c, a, feasible, p_comp)


def solve_noma(p, gamma0, grid=RHO_GRID, n_pass=N_PASS):
    g = np.asarray(gamma0, dtype=float)
    return _coord_search(g, lambda gg, rr: noma_pack(p, gg, rr), grid=grid, n_pass=n_pass)


# ---------------------------------------------------------------------------
# 3) Non-semantic-RSMA
# ---------------------------------------------------------------------------
def nonsemantic_pack(p, g, p_c_frac):
    """给定 p_c_frac：ρ=1、p_comp=0、P_tx=P_max 的标准 1-layer RSMA 速率与闭式 a。"""
    g = np.asarray(g, dtype=float)
    K = len(g)
    rho = np.ones(K)
    p_tx = float(p.P_max)
    p_c = float(p_c_frac) * p_tx
    p_k = np.full(K, (p_tx - p_c) / K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)
    a_lo = np.maximum(0.0, p.c_min - r_p)          # rho≡1 ⇒ c_min·ρ−r_p = c_min−r_p
    power_probe = float(p_c + np.sum(p_k))         # p_comp=0（无语义压缩）
    s_lo = float(np.sum(a_lo))
    if s_lo <= r_0c + _CMIN_TOL and power_probe <= p.P_max + _POWER_TOL:
        a = a_lo.copy()
        a += (r_0c - s_lo) / K                     # 余额均分（ρ≡1 时与最优等价）
        feasible = True
    else:
        a = _waterfill_equalize(r_p, r_0c)         # 不可行：max-min 兜底
        feasible = False
    return _candidate(p, rho, p_c_frac, p_c, p_k, r_c, r_p, r_0c, a, feasible, 0.0)


def solve_nonsemantic(p, gamma0, pc_grid=NONSEM_PC_GRID):
    g = np.asarray(gamma0, dtype=float)
    best = None
    for frac in pc_grid:
        cand = nonsemantic_pack(p, g, float(frac))
        if _better(cand, best):
            best = cand
    if best is None:
        raise RuntimeError("empty p_c grid")
    return best


# ---------------------------------------------------------------------------
# 策略类（接口同 zhao_bench：act(obs, env) → env.act_dim 动作）
# ---------------------------------------------------------------------------
def _remember_env(env):
    """首次见到 env 时记下原始属性（便于 Non-semantic 在每集开头恢复 c_scale 口径）。"""
    if not hasattr(env, "_zhao_baseline_orig"):
        env._zhao_baseline_orig = {
            "p0": float(env.p.p0),
            "rho_min": float(env.p.rho_min),
            "rho_c_min": float(env.rho_c_min),
            "rho_c_max": float(env.rho_c_max),
        }
    return env._zhao_baseline_orig


def _pin_pc_range(env, target: float) -> None:
    """将 env 的 p_c_frac 仿射映射缩到 target±eps，使 helper 的仿射反解在 target 处解码为精确 target。"""
    env.rho_c_min = float(target - _PC_EPS)
    env.rho_c_max = float(target + _PC_EPS)


class PSComSDMAPolicy:
    """PSCom-SDMA：p_c=0、等功率私有流、a=0、语义压缩 ρ 坐标搜索。"""

    name = "PSCom-SDMA"

    def reset(self):
        pass

    def act(self, obs, env):
        _remember_env(env)
        _pin_pc_range(env, 0.0)
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = solve_sdma(env.p, g0)
        return _encode_solver_action(env, sol, rho_c=0.0)


class PSComNOMAPolicy:
    """PSCom-NOMA：p_c=P_tx、无私有流、闭式 a、c=a/ρ、ρ 坐标搜索。"""

    name = "PSCom-NOMA"

    def reset(self):
        pass

    def act(self, obs, env):
        _remember_env(env)
        _pin_pc_range(env, 1.0)
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = solve_noma(env.p, g0)
        return _encode_solver_action(env, sol, rho_c=1.0)


class NonSemanticRSMAPolicy:
    """Non-semantic-RSMA：ρ=1、p_comp=0、P_tx=P_max；p_c_frac 小网格搜索最优。"""

    name = "Non-semantic-RSMA"

    def reset(self):
        pass

    def act(self, obs, env):
        orig = _remember_env(env)
        if int(getattr(env, "t", 0)) == 0:
            # 上一集我们把 p0 置 0；env.reset 会在 t==0 时用它算 c_scale。
            # 这里先恢复原始 p0 并按 reset 同式重算 c_scale，使 reward 基准与其余策略一致。
            env.p.p0 = orig["p0"]
            env.p.rho_min = orig["rho_min"]
            env.rho_c_min = orig["rho_c_min"]
            env.rho_c_max = orig["rho_c_max"]
            g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
            ref = env._rates_of(g0, 0.31, np.full(env.K, 1.0 / env.K),
                                np.full(env.K, 0.9))
            env.c_scale = max(float(ref[0]), 1e-9)
        # 非语义：不压缩 ⇒ 无计算功耗；ρ 精确置 1（rho_min→1−1e-6，解码≈1）
        env.p.p0 = 0.0
        env.p.rho_min = 1.0 - 1e-6
        env.rho_c_min = orig["rho_c_min"]
        env.rho_c_max = orig["rho_c_max"]
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = solve_nonsemantic(env.p, g0)
        return _encode_solver_action(env, sol, rho_c=sol["p_c_frac"])


__all__ = [
    "RHO_GRID", "NONSEM_PC_GRID",
    "sdma_pack", "noma_pack", "nonsemantic_pack",
    "solve_sdma", "solve_noma", "solve_nonsemantic",
    "PSComSDMAPolicy", "PSComNOMAPolicy", "NonSemanticRSMAPolicy",
    "_encode_solver_action",
]
