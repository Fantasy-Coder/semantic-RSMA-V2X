# -*- coding: utf-8 -*-
"""verify_base_numeric.py —— 不依赖 solver 自身的基础实验独立数值复核。

对 `docs/论文-第2章-Zhao口径.md` 式 (4)(5)(9)(10)(11) 重新写一份 numpy 实现
（不复用 ZhaoParams.rsma_rates / load / semantic_rate），并核对：
  S1 公式独立复算 vs ZhaoParams（max 相对误差）
  S2 f(ρ) 三段性质：f(1)=1、段间连续、单调递减、f(ρ_min)、p_comp 与 P_tx
  S3 闭式 optimal_a 最优性：随机可行 a + scipy.optimize.linprog 同一 LP
  S4 solve_coord 解质量：可行性、独立重算、细网格/随机重启/随机扰动 ρ 搜索
  S5 RSMA+ / NOMA / SDMA 关系：solve_coord(pc=0)==solve_sdma 等
  S6 约束/功率（20 个随机真实 env 步）
  S7 主表默认点 5 条解析线统计复算（per_seed 重算 + 从零重放）
  S8 p_c 端点 pin / ρ logit ±3 截断（0.25→0.2856、1.0→0.9644）的数值影响

用法（在 code/ 下）：
    $env:PYTHONIOENCODING='utf-8'
    ..\envs\rsma_sem\python.exe scripts\verify_base_numeric.py
    ..\envs\rsma_sem\python.exe scripts\verify_base_numeric.py --no-replay

输出：`results/audit_base_numeric/verify_base_numeric.json`（全部数值）+ 控制台表。
只读 src/、configs/、results/；只写 results/audit_base_numeric/ 与本脚本。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS, PSComRSMAPlusPolicy  # noqa: E402
from src.zhao_baselines import (  # noqa: E402
    NonSemanticRSMAPolicy,
    PSComNOMAPolicy,
    PSComSDMAPolicy,
    solve_noma,
    solve_sdma,
)
from zhao_bench import ZhaoCoordPolicy, _encode_solver_action  # noqa: E402


# ===========================================================================
# 0. 独立实现：参数与公式只抄 docs/论文-第2章-Zhao口径.md
#    (4)(5)(9)(10)(11) + 2.6 节 1/M 修正 + 2.7 节参数表 + 2.6 节闭式 a
# ===========================================================================
B_HZ = 10.0e6          # 2.7 节表：B = 10 MHz
P_MAX = 1.0            # 2.7 节表：P_max = 1 W
P0 = 0.005             # 2.7 节表：p_0 = 0.005 W
M_ANT = 4              # 2.7 节表：M = 4；1/M 干扰修正（2.6 节）
K_USERS = 8
RHO_MIN = 0.25         # 2.7 节表：rho_min = 0.25
C_MIN = 2.0e5          # 2.7 节表：c_min = 2e5 bps
C_BOUNDS = (1.0, 0.70, 0.40, 0.25)     # 2.7 节表：C = (1.0, 0.70, 0.40, 0.25)
A_SEG = (-1.0, -3.0, -6.0)             # 2.7 节表：A = (-1, -3, -6)
B_SEG_DOC = (2.0, 3.4, 4.6)            # 2.7 节表：B = (2.0, 3.4, 4.6)

SEEDS = (2000, 2001, 2002, 2003)
EPISODES = 4
EP_LEN = 30
SPEED = 50.0
CONFIG = "configs/v2x_los.yaml"
OUT_DIR = ROOT / "results" / "audit_base_numeric"


def derive_b_segments():
    """由 f(1)=1 与段间连续反解 B_d（与 2.7 节表互校）。"""
    b = [1.0 - A_SEG[0] * C_BOUNDS[0]]
    for d in range(1, len(A_SEG)):
        # A_{d-1} C_d + B_{d-1} = A_d C_d + B_d
        b.append(A_SEG[d - 1] * C_BOUNDS[d] + b[d - 1] - A_SEG[d] * C_BOUNDS[d])
    return tuple(float(x) for x in b)


def f_ind(rho):
    """式 (10)：三段分段线性 f(ρ) = A_d ρ + B_d，C_d < ρ ≤ C_{d-1}（末段 C_D ≤ ρ ≤ C_{D-1}）。"""
    r = np.asarray(rho, dtype=float)
    scalar = (r.ndim == 0)
    r1 = np.atleast_1d(r).astype(float)
    out = np.full(r1.shape, np.nan, dtype=float)
    m1 = (r1 > C_BOUNDS[1]) & (r1 <= C_BOUNDS[0])
    m2 = (r1 > C_BOUNDS[2]) & (r1 <= C_BOUNDS[1])
    m3 = (r1 >= C_BOUNDS[3]) & (r1 <= C_BOUNDS[2])
    out[m1] = A_SEG[0] * r1[m1] + B_SEG_DOC[0]
    out[m2] = A_SEG[1] * r1[m2] + B_SEG_DOC[1]
    out[m3] = A_SEG[2] * r1[m3] + B_SEG_DOC[2]
    if np.any(~np.isfinite(out)):
        bad = r1[~np.isfinite(out)]
        raise ValueError(f"f_ind: rho outside [0.25,1]: {bad[:5]}")
    return float(out[0]) if scalar else out.reshape(np.shape(rho))


def rsma_rates_ind(gamma0, p_c, p_k):
    """式 (4)(5)(6) + 1/M 修正（docs 2.6 节）：

        r_k^c = B log2(1 + p_c γ0_k / ((1/M) Σ_i p_i γ0_k + 1))
        r_k^p = B log2(1 + p_k γ0_k / ((1/M) Σ_{i≠k} p_i γ0_k + 1))
        r_0^c = min_k r_k^c
    支持 (K,) 或 (N,K) 的 p_k/gamma0（p_c 标量或 (N,)）。
    """
    g = np.asarray(gamma0, dtype=float)
    pk = np.asarray(p_k, dtype=float)
    pc = np.asarray(p_c, dtype=float)
    total = np.sum(pk, axis=-1)                          # (...,) 或标量
    total_e = np.expand_dims(total, axis=-1)             # (...,1)
    if pk.ndim == 2 and g.ndim == 1:
        g = g[None, :]
    if pk.ndim == 2 and pc.ndim == 1:
        pc_e = pc[:, None]
    elif pc.ndim > 0:
        pc_e = np.expand_dims(pc, axis=-1)
    else:
        pc_e = pc
    r_c = B_HZ * np.log2(1.0 + pc_e * g / (total_e * g / float(M_ANT) + 1.0))
    others = total_e - pk
    r_p = B_HZ * np.log2(1.0 + pk * g / (others * g / float(M_ANT) + 1.0))
    r_0c = np.min(r_c, axis=-1)
    return r_c, r_p, r_0c


def semantic_rate_ind(a, r_p, rho):
    """式 (9)：c_k = (a_k + r_k^p) / ρ_k。"""
    return (np.asarray(a, dtype=float) + np.asarray(r_p, dtype=float)) / np.asarray(rho, dtype=float)


def p_comp_ind(rho):
    """式 (11)：p_comp = p_0 Σ_k f(ρ_k)。rho 形状 (...,K)。"""
    r = np.asarray(rho, dtype=float)
    return P0 * np.sum(f_ind(r), axis=-1)


def p_tx_ind(rho, clamp=1e-9):
    """2.6 节：P_tx = max(P_max − p_0 Σ f(ρ_k), clamp)（zhao.py `_pack` 用 1e-9；env 用 1e-6）。"""
    return np.maximum(P_MAX - p_comp_ind(rho), clamp)


def pack_ind_batch(g, rhos, rho_c, cmin=C_MIN):
    """对 (N,K) 组 ρ 做与 `ZhaoParams._pack` 同构的独立打包（用于批量搜索/复算）。

    返回 dict，各数组为 (N,) 或 (N,K)：
      f, p_comp, p_tx, p_c, p_k, r_c, r_p, r_0c, a_lo, a, c, sum_c,
      power, sum_a, min_c, ok（Σa_lo ≤ r_0c+1e-6；与 optimal_a 的可行性判据一致）
    """
    g = np.asarray(g, dtype=float)
    rhos = np.atleast_2d(np.asarray(rhos, dtype=float))
    n, K = rhos.shape
    f = f_ind(rhos)
    p_comp = P0 * f.sum(axis=1)
    p_tx = np.maximum(P_MAX - p_comp, 1e-9)
    p_c = float(rho_c) * p_tx
    p_k = (p_tx - p_c)[:, None] / float(K) * np.ones((1, K))
    r_c, r_p, r_0c = rsma_rates_ind(g, p_c, p_k)
    a_lo = np.maximum(0.0, float(cmin) * rhos - r_p)
    s_lo = a_lo.sum(axis=1)
    ok = s_lo <= r_0c + 1e-6
    a = a_lo.copy()
    idx = np.argmax(1.0 / rhos, axis=1)
    a[np.arange(n), idx] += r_0c - s_lo
    c = (a + r_p) / rhos
    sum_c = c.sum(axis=1)
    power = p_c + p_k.sum(axis=1) + p_comp
    return {
        "f": f, "p_comp": p_comp, "p_tx": p_tx, "p_c": p_c, "p_k": p_k,
        "r_c": r_c, "r_p": r_p, "r_0c": r_0c, "a_lo": a_lo, "a": a,
        "c": c, "sum_c": sum_c, "power": power, "sum_a": a.sum(axis=1),
        "min_c": c.min(axis=1), "ok": ok,
    }


def pack_ind(g, rho, rho_c, cmin=C_MIN):
    """单组 ρ 的独立打包（返回标量/向量，与 ZhaoParams._pack 的键同名）。"""
    out = pack_ind_batch(g, np.asarray(rho, dtype=float)[None, :], rho_c, cmin)
    res = {}
    for k, v in out.items():
        if isinstance(v, np.ndarray):
            res[k] = v[0] if v.ndim >= 1 and v.shape[0] == 1 else v
        else:
            res[k] = v
    return res


# ---- 编码/解码的独立复写（只用于 S6/S8 的“实际执行值”核算） ----
def rho_decode(rho):
    """zhao_env.decode_action 的 ρ 映射：ρ = 0.25 + 0.75·σ(clip(logit, ±3))。
    encode 端：t=(ρ−0.25)/0.75 clip 到 [1e-4,1−1e-4] → logit=ln(t/(1−t)) clip ±3。
    """
    t = np.clip((np.asarray(rho, dtype=float) - RHO_MIN) / (1.0 - RHO_MIN), 1e-4, 1.0 - 1e-4)
    logit = np.clip(np.log(t / (1.0 - t)), -3.0, 3.0)
    return RHO_MIN + (1.0 - RHO_MIN) / (1.0 + np.exp(-logit))


def _pin_range(pc):
    """PSComRSMAPlusPolicy 对 p_c 端点的 pin 区间；内部点用 [0,1]。"""
    if pc <= 1e-12:
        return -1e-4, 1e-4
    if pc >= 1.0 - 1e-12:
        return 1.0 - 1e-4, 1.0 + 1e-4
    return 0.0, 1.0


def pc_decode(pc):
    """按 _encode_solver_action 的仿射反解 + decode_action 的 σ 映射，返回实际 p_c_frac。"""
    lo, hi = _pin_range(float(pc))
    t = (float(pc) - lo) / (hi - lo)
    t = float(np.clip(t, 1e-4, 1.0 - 1e-4))
    logit = float(np.clip(np.log(t / (1.0 - t)), -3.0, 3.0))
    return lo + (hi - lo) / (1.0 + np.exp(-logit))


def a_frac_exec(a):
    """用 _encode_solver_action 的 a 编码 + decode_action 的全局 ±3 clip + softmax，
    得到 env 实际执行的 a 占比（与 solver 的 a/sum(a) 可能不同！）。"""
    af = np.asarray(a, dtype=float) / max(float(np.sum(a)), 1e-9)
    af = np.maximum(af, 1e-9)
    logit = np.clip(np.log(af), -3.0, 3.0)
    w = np.exp(logit - np.max(logit))
    return w / float(np.sum(w))


def simulate_exec(g, rho, a, pc, cmin=C_MIN):
    """严格按 zhao_env.step 的执行链（encode 反解 → ±3 clip → decode → repair_cmin）
    复算一个 solver 解在 env 中实际得到的 sum_c。返回 dict。
    """
    rho_d = rho_decode(rho)
    pcf = pc_decode(pc)
    p_comp = float(p_comp_ind(rho_d))
    p_tx = float(max(P_MAX - p_comp, 1e-6))        # zhao_env.step 用 1e-6
    p_c = pcf * p_tx
    p_k = np.full(len(rho_d), (p_tx - p_c) / float(len(rho_d)))
    r_c, r_p, r_0c = rsma_rates_ind(g, p_c, p_k)
    w = a_frac_exec(a)
    a_lo = np.maximum(0.0, float(cmin) * rho_d - r_p)
    a_env = w * r_0c
    if float(np.sum(a_lo)) <= r_0c + 1e-9:         # repair_cmin（评测协议开启）
        a_env = a_lo + (r_0c - float(np.sum(a_lo))) * w
    c = (a_env + r_p) / rho_d
    return {
        "rho_dec": rho_d, "p_c_frac_dec": pcf, "p_comp": p_comp, "p_tx": p_tx,
        "p_c": p_c, "p_k": p_k, "a_env": a_env, "r_c": r_c, "r_p": r_p,
        "r_0c": r_0c, "c": c, "sum_c": float(np.sum(c)),
        "min_c": float(np.min(c)), "a_frac": w,
    }


# ===========================================================================
# 工具函数
# ===========================================================================
def _max_rel(a, b, floor=1e-12):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0:
        return 0.0
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), float(floor))
    return float(np.max(np.abs(a - b) / denom))


def _max_abs(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def build_cfg():
    return load_config(str(ROOT / CONFIG))


def collect_states():
    """按评测协议走一遍环境（seed×episode×30 步），记录每步的 γ0。

    env.channel 的演化只依赖 seed 与步数、与动作无关，因此任意动作（这里用全 0）
    得到的 γ0 序列与各策略评测时相同；S7 的重放还会再逐位核对一次。
    """
    cfg = build_cfg()
    states = []
    gs = []
    for si, seed in enumerate(SEEDS):
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.repair_cmin = True
        for ep in range(EPISODES):
            env.reset(K_USERS, SPEED)
            for t in range(EP_LEN):
                g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12).astype(float)
                states.append({"idx": len(states), "seed": seed, "seed_idx": si,
                               "ep": ep, "step": t, "g": g0.copy()})
                gs.append(g0.copy())
                env.step(np.zeros(env.act_dim, dtype=float))
    return states, np.stack(gs, axis=0)


def _state_tag(st):
    return f"seed{st['seed']}/ep{st['ep']}/t{st['step']}"


# ===========================================================================
# S1 公式独立复算
# ===========================================================================
def section1(states, G, rng, n_samples=2000, n_pack=600):
    p = ZhaoParams()
    K = K_USERS
    # --- 常数表与 docs 一致性 ---
    consts = {
        "B_hz": [B_HZ, float(p.B_hz)], "P_max": [P_MAX, float(p.P_max)],
        "p0": [P0, float(p.p0)], "M": [M_ANT, int(p.M)],
        "rho_min": [RHO_MIN, float(p.rho_min)], "c_min": [C_MIN, float(p.c_min)],
        "A": [list(A_SEG), [float(x) for x in p.A]],
        "C": [list(C_BOUNDS), [float(x) for x in p.C]],
    }
    consts_ok = all(
        (np.allclose(v[0], v[1]) if isinstance(v[0], list) else v[0] == v[1])
        for v in consts.values())
    b_derived = derive_b_segments()
    b_ok = bool(np.allclose(b_derived, B_SEG_DOC) and
                np.allclose(b_derived, np.asarray(p.B_seg, dtype=float), atol=0, rtol=0))

    # --- 随机样本：γ0 从 env 的 480 个真实状态里抽；ρ、p_c、p_k、a 随机 ---
    idx = rng.integers(0, len(states), size=n_samples)
    g = G[idx]
    rho = rng.uniform(RHO_MIN, 1.0, size=(n_samples, K))
    p_comp = p_comp_ind(rho)                                # 独立 p_comp
    p_tx = np.maximum(P_MAX - p_comp, 1e-9)                 # 独立 P_tx
    p_c = rng.uniform(0.0, 1.0, size=n_samples) * p_tx
    p_k = rng.dirichlet(np.ones(K), size=n_samples) * (p_tx - p_c)[:, None]
    a = rng.uniform(0.0, 2.0e7, size=(n_samples, K))

    r_c_i, r_p_i, r0c_i = rsma_rates_ind(g, p_c, p_k)
    c_i = semantic_rate_ind(a, r_p_i, rho)
    # 参考端：逐样本调用 ZhaoParams 原函数
    r_c_r = np.empty((n_samples, K)); r_p_r = np.empty((n_samples, K))
    r0c_r = np.empty(n_samples); f_r = np.empty((n_samples, K))
    c_r = np.empty((n_samples, K)); pcomp_r = np.empty(n_samples)
    for i in range(n_samples):
        r_c_r[i], r_p_r[i], r0c_r[i] = p.rsma_rates(g[i], float(p_c[i]), p_k[i])
        f_r[i] = p.load(rho[i])
        c_r[i] = p.semantic_rate(a[i], r_p_r[i], rho[i])
        pcomp_r[i] = p.p0 * float(np.sum(p.load(rho[i])))
    # 独立 P_tx 与参考功率核算互校
    pwr_ref = np.array([p.power_used(float(p_c[i]), p_k[i], rho[i]) for i in range(n_samples)])
    ptx_from_ref = pwr_ref - pcomp_r                   # = p_c + Σp_k
    # 注意：随机 p_c,p_k 不保证 p_c+Σp_k=P_tx；这里只比 p_comp 与 P_max−p_comp
    ptx_expected = P_MAX - p_comp
    errs = {
        "r_c": _max_rel(r_c_i, r_c_r),
        "r_p": _max_rel(r_p_i, r_p_r),
        "r_0c": _max_rel(r0c_i, r0c_r),
        "f_rho": _max_rel(f_ind(rho), f_r),
        "c": _max_rel(c_i, c_r),
        "p_comp": _max_rel(p_comp, pcomp_r),
        "P_tx": _max_rel(p_tx, np.maximum(P_MAX - pcomp_r, 1e-9)),
    }
    # 参考端 p_comp + (P_max−p_comp) = P_max（无 clamp 时）
    ptx_sum_err = float(np.max(np.abs((P_MAX - pcomp_r) + pcomp_r - P_MAX)))

    # --- `_pack` 对照：独立 pack 全字段 vs ZhaoParams._pack ---
    idx2 = rng.integers(0, len(states), size=n_pack)
    g2 = G[idx2]
    rho2 = rng.uniform(RHO_MIN, 1.0, size=(n_pack, K))
    pcfrac2 = rng.uniform(0.0, 1.0, size=n_pack)
    keys = ["p_c", "p_k", "r_c", "r_p", "r_0c", "a", "c", "power"]
    pack_errs = {k: 0.0 for k in keys}
    pack_errs["sum_c"] = 0.0
    pack_none = 0
    pack_power_err = 0.0
    pack_ptx_err = 0.0
    for i in range(n_pack):
        sol = p._pack(g2[i], rho2[i], float(pcfrac2[i]))
        if sol is None:
            pack_none += 1
            continue
        ind = pack_ind(g2[i], rho2[i], float(pcfrac2[i]))
        for k in keys:
            pack_errs[k] = max(pack_errs[k], _max_rel(sol[k], ind[k]))
        pack_errs["sum_c"] = max(pack_errs["sum_c"], _max_rel(sol["sum_c"], ind["sum_c"]))
        pack_power_err = max(pack_power_err,
                             abs((sol["p_c"] + float(np.sum(sol["p_k"]))
                                  + float(p_comp_ind(rho2[i]))) - P_MAX))
        pack_ptx_err = max(pack_ptx_err,
                           _max_rel(sol["p_c"] + float(np.sum(sol["p_k"])),
                                    P_MAX - float(p_comp_ind(rho2[i]))))

    max_all = max(list(errs.values()) + list(pack_errs.values()))
    res = {
        "n_samples": n_samples, "n_pack": n_pack,
        "constants": {k: {"docs": v[0], "ZhaoParams": v[1]} for k, v in consts.items()},
        "constants_match": bool(consts_ok),
        "B_derived": list(b_derived), "B_docs": list(B_SEG_DOC),
        "B_matches_ZhaoParams": b_ok,
        "max_rel_err": errs,
        "pack_max_rel_err": pack_errs,
        "pack_none": pack_none,
        "pack_power_max_abs_err": pack_power_err,
        "pack_ptx_max_rel_err": pack_ptx_err,
        "max_rel_err_overall": max_all,
        "ptx_plus_pcomp_err": ptx_sum_err,
    }
    print("[S1] 独立实现 vs ZhaoParams：")
    print("     公式:", {k: f"{v:.2e}" for k, v in errs.items()})
    print("     _pack:", {k: f"{v:.2e}" for k, v in pack_errs.items()},
          f"| none={pack_none} power_err={pack_power_err:.2e}")
    print(f"     常数一致={consts_ok} B={b_derived} 与 docs/源码一致={b_ok} "
          f"| overall max rel={max_all:.2e}")
    return res


# ===========================================================================
# S2 f(ρ) 性质
# ===========================================================================
def section2(rng):
    p = ZhaoParams()
    dense = np.linspace(RHO_MIN, 1.0, 3001)
    f_dense = f_ind(dense)
    f_dense_ref = p.load(dense)                 # ZhaoParams.load 支持 1D 向量
    diffs = np.diff(f_dense)

    def seg_val(d, r):
        return float(A_SEG[d] * r + B_SEG_DOC[d])

    # 段内边界左右极限（按公式直接取值）
    left = {"c1": {"seg1": seg_val(0, 0.70), "seg2": seg_val(1, 0.70)},
            "c2": {"seg2": seg_val(1, 0.40), "seg3": seg_val(2, 0.40)}}
    f1 = float(f_ind(1.0))
    f25 = float(f_ind(RHO_MIN))
    f1_ref = float(p.load(np.array([1.0]))[0])
    f25_ref = float(p.load(np.array([RHO_MIN]))[0])
    f1_shift = float(f_ind(1.0 - 1e-12))

    # 三段在代表点上的公式值（报告用）
    rep = {
        "seg1": {"range": "0.70 < rho <= 1.0", "formula": "f = -1*rho + 2.0",
                 "points": {"rho=1.0": seg_val(0, 1.0), "rho=0.85": seg_val(0, 0.85),
                            "rho=0.70+": seg_val(0, 0.70)}},
        "seg2": {"range": "0.40 < rho <= 0.70", "formula": "f = -3*rho + 3.4",
                 "points": {"rho=0.70": seg_val(1, 0.70), "rho=0.55": seg_val(1, 0.55),
                            "rho=0.40+": seg_val(1, 0.40)}},
        "seg3": {"range": "0.25 <= rho <= 0.40", "formula": "f = -6*rho + 4.6",
                 "points": {"rho=0.40": seg_val(2, 0.40), "rho=0.30": seg_val(2, 0.30),
                            "rho=0.25": seg_val(2, 0.25)}},
    }

    # p_comp / P_tx 关系（默认参数下 p_comp 最大值 = 8*0.005*3.1 = 0.124 W < P_max）
    rho_random = rng.uniform(RHO_MIN, 1.0, size=(1000, K_USERS))
    pcomp_rand = p_comp_ind(rho_random)
    ptx_rand = np.maximum(P_MAX - pcomp_rand, 1e-9)
    pcomp_ref = np.array([p.p0 * float(np.sum(p.load(rr))) for rr in rho_random])
    pcomp_relation_err = _max_rel(pcomp_rand, pcomp_ref)
    ptx_relation_err = float(np.max(np.abs((pcomp_rand + ptx_rand) - P_MAX)))
    rho_all_min = np.full(K_USERS, RHO_MIN)
    rho_all_one = np.full(K_USERS, 1.0)
    pcomp_min = float(p_comp_ind(rho_all_min))
    ptx_min = float(P_MAX - pcomp_min)
    pcomp_one = float(p_comp_ind(rho_all_one))
    ptx_one = float(P_MAX - pcomp_one)
    # 与 ZhaoParams.power_used 的关系：power_used = p_c + Σp_k + p_comp
    rho_test = rng.uniform(RHO_MIN, 1.0, size=K_USERS)
    pc_test = 0.3 * float(p_tx_ind(rho_test))
    pk_test = np.full(K_USERS, (float(p_tx_ind(rho_test)) - pc_test) / K_USERS)
    power_used_ref = float(p.power_used(pc_test, pk_test, rho_test))
    power_ind = float(pc_test + np.sum(pk_test) + p_comp_ind(rho_test))

    out = {
        "f_1": f1, "f_1_ZhaoParams": f1_ref, "f_1_minus_eps": f1_shift,
        "f_rho_min": f25, "f_rho_min_ZhaoParams": f25_ref,
        "continuity": {"C1=0.70": left["c1"], "C2=0.40": left["c2"],
                       "max_jump": max(abs(left["c1"]["seg1"] - left["c1"]["seg2"]),
                                       abs(left["c2"]["seg2"] - left["c2"]["seg3"]))},
        "monotone_dense": {"n_grid": len(dense), "max_diff": float(np.max(diffs)),
                           "min_diff": float(np.min(diffs)),
                           "n_non_decreasing_steps": int(np.sum(diffs >= 0.0)),
                           "strictly_decreasing": bool(np.all(diffs < 0.0))},
        "f_dense_vs_ZhaoParams_max_rel": _max_rel(f_dense, f_dense_ref),
        "three_segments": rep,
        "B_derived": list(derive_b_segments()), "B_ZhaoParams": [float(x) for x in p.B_seg],
        "p_comp_relation": {
            "p_comp_rho_all_0.25": pcomp_min, "P_tx_rho_all_0.25": ptx_min,
            "p_comp_rho_all_1.0": pcomp_one, "P_tx_rho_all_1.0": ptx_one,
            "p_comp_max_possible": pcomp_min,
            "p_comp_plus_P_tx": float(pcomp_min + ptx_min),
            "random_max_rel_err_vs_ZhaoParams": pcomp_relation_err,
            "random_P_tx_plus_pcomp_max_abs_err": ptx_relation_err,
            "max_P_comp_over_P_max": pcomp_min / P_MAX,
            "power_used_test": {"power_used_ZhaoParams": power_used_ref,
                                "p_c_plus_pk_plus_pcomp_ind": power_ind,
                                "abs_err": abs(power_used_ref - power_ind)},
        },
    }
    print("[S2] f(1)=", f1, " f(0.25)=", f25, " 连续 jump=", out["continuity"]["max_jump"],
          " strict↓=", out["monotone_dense"]["strictly_decreasing"],
          " max Δ=", out["monotone_dense"]["max_diff"])
    print("     三段:", {k: v["points"] for k, v in rep.items()})
    print(f"     p_comp(ρ=0.25 全集)={pcomp_min:.6f} W, P_tx={ptx_min:.6f} W; "
          f"p_comp(ρ=1)={pcomp_one:.6f}, P_tx={ptx_one:.6f}; "
          f"random p_comp rel err={pcomp_relation_err:.2e}")
    return out


# ===========================================================================
# S3 闭式 a 最优性 vs 随机可行 a + LP
# ===========================================================================
def section3(states, rng, n_trials=400):
    K = K_USERS
    cmin_choices = [2.0e5, 2.0e5, 1.0e6, 3.0e6, 6.0e6, 1.0e7]
    n_feasible = 0
    n_infeasible = 0
    n_pos_lo = 0
    lp_success = 0
    lp_fail = 0
    max_rel_lp_vs_closed = 0.0
    max_abs_lp_vs_closed = 0.0
    max_abs_a_lp_vs_star = 0.0
    max_a_feas_viol = 0.0
    n_star_infeasible = 0
    n_rand_feas_viol = 0
    max_rand_minus_star = 0.0          # should be ≤ 0
    rand_rel_gaps = []
    uniform_rel_gaps = []
    lp_rel_gaps_random = []            # LP 相对随机可行 a 的提升
    n_ties = 0
    attempts = 0
    # 按 c_min 分组计数（默认 c_min 下 a_lo 通常为 0，需要较大 c_min 才触发下界）
    by_cmin = {}
    while n_feasible < n_trials and attempts < 20 * n_trials:
        attempts += 1
        cmin = float(rng.choice(cmin_choices))
        pp = ZhaoParams(c_min=cmin)
        g = states[int(rng.integers(0, len(states)))]["g"]
        rho = rng.uniform(RHO_MIN, 1.0, size=K)
        p_comp = float(p_comp_ind(rho))
        ptx = max(P_MAX - p_comp, 1e-9)
        pc = float(rng.uniform(0.0, ptx))
        pk = rng.dirichlet(np.ones(K)) * (ptx - pc)
        r_c, r_p, r0c = rsma_rates_ind(g, pc, pk)
        a_star = pp.optimal_a(rho, r_p, r0c)
        if a_star is None:
            n_infeasible += 1
            continue
        a_star = np.asarray(a_star, dtype=float)
        n_feasible += 1
        a_lo = np.maximum(0.0, cmin * rho - r_p)
        rec = by_cmin.setdefault(str(cmin), {"n": 0, "n_pos_lo": 0})
        rec["n"] += 1
        if float(np.sum(a_lo)) > 1e-9:
            n_pos_lo += 1
            rec["n_pos_lo"] += 1
        # --- (i) 闭式 a 的可行性/目标 ---
        feas = (np.all(a_star >= a_lo - 1e-9) and np.all(a_star >= -1e-12)
                and float(np.sum(a_star)) <= r0c + 1e-6)
        if not feas:
            n_star_infeasible += 1
        max_a_feas_viol = max(max_a_feas_viol,
                              float(np.max(a_lo - a_star)),
                              float(np.sum(a_star) - r0c))
        F_star = float(np.sum((a_star + r_p) / rho))
        # --- (ii) scipy linprog 解同一 LP ---
        #   max Σ a_k/ρ_k  s.t. Σa_k ≤ r0c, a_k ≥ a_lo,k
        res = linprog(c=-1.0 / rho, A_ub=np.ones((1, K)), b_ub=np.array([r0c]),
                      bounds=[(float(lo), None) for lo in a_lo], method="highs")
        if res.success and res.x is not None:
            lp_success += 1
            F_lp = float(-res.fun + np.sum(r_p / rho))
            d = abs(F_lp - F_star)
            max_abs_lp_vs_closed = max(max_abs_lp_vs_closed, d)
            max_rel_lp_vs_closed = max(max_rel_lp_vs_closed, d / max(abs(F_star), 1e-12))
            da = float(np.max(np.abs(res.x - a_star)))
            max_abs_a_lp_vs_star = max(max_abs_a_lp_vs_star, da)
            if da > 1e-6 * max(r0c, 1e-12):
                n_ties += 1
        else:
            lp_fail += 1
            F_lp = float("nan")
        # --- (i) 随机可行 a ---
        rem = r0c - float(np.sum(a_lo))
        if rem < 0:
            # 允许到 r0c+1e-6 的容差边界，仍按公式构造
            rem = max(rem, 0.0)
        for _ in range(20):
            u = float(rng.uniform(0.0, 1.0))
            w = rng.dirichlet(np.ones(K))
            a_r = a_lo + w * rem * u
            # 可行性：a ≥ a_lo，Σa ≤ r0c
            viol = max(float(np.max(a_lo - a_r)), float(np.sum(a_r) - r0c), 0.0)
            if viol > 1e-7 * max(r0c, 1.0):
                n_rand_feas_viol += 1
            F_r = float(np.sum((a_r + r_p) / rho))
            max_rand_minus_star = max(max_rand_minus_star, F_r - F_star)
            rand_rel_gaps.append((F_star - F_r) / max(abs(F_star), 1e-12))
            lp_rand_gap = (F_lp - F_r) / max(abs(F_lp), 1e-12) if np.isfinite(F_lp) else np.nan
            lp_rel_gaps_random.append(lp_rand_gap)
        # 均匀分余额（非最优，但可作随机可行点的参照）
        a_u = a_lo + rem / K
        F_u = float(np.sum((a_u + r_p) / rho))
        uniform_rel_gaps.append((F_star - F_u) / max(abs(F_star), 1e-12))

    rand_rel_gaps = np.asarray(rand_rel_gaps)
    out = {
        "n_trials": n_feasible, "attempts": attempts, "n_infeasible_skipped": n_infeasible,
        "n_trials_with_positive_a_lo": n_pos_lo,
        "n_trials_a_lo_all_zero": n_feasible - n_pos_lo,
        "by_cmin": by_cmin,
        "closed_form": {
            "n_infeasible_a_star": n_star_infeasible,
            "max_feasibility_violation": max_a_feas_viol,
        },
        "lp": {
            "n_success": lp_success, "n_fail": lp_fail,
            "max_abs_diff_objective": max_abs_lp_vs_closed,
            "max_rel_diff_objective": max_rel_lp_vs_closed,
            "max_abs_diff_a_lp_vs_star": max_abs_a_lp_vs_star,
            "n_argmin_a_diff_gt_1e-6r0c": n_ties,
        },
        "random_feasible": {
            "n_draws": int(len(rand_rel_gaps)),
            "n_feasibility_violations": n_rand_feas_viol,
            "max_F_random_minus_F_star": max_rand_minus_star,
            "mean_rel_gap_to_star": float(np.mean(rand_rel_gaps)),
            "max_rel_gap_to_star": float(np.max(rand_rel_gaps)),
            "min_rel_gap_to_star": float(np.min(rand_rel_gaps)),
            "uniform_remainder_mean_rel_gap": float(np.mean(uniform_rel_gaps)),
            "lp_minus_random_mean_rel_gap": float(np.nanmean(lp_rel_gaps_random)),
        },
    }
    print(f"[S3] n={n_feasible} (attempts={attempts}, skip={n_infeasible}), "
          f"a_lo>0 in {n_pos_lo} trials; LP success={lp_success}/{lp_success+lp_fail}")
    print(f"     LP obj vs 闭式 obj: max_abs={max_abs_lp_vs_closed:.2e}, "
          f"max_rel={max_rel_lp_vs_closed:.2e}; max|a_LP−a*|={max_abs_a_lp_vs_star:.2e}")
    print(f"     随机可行 a (n={len(rand_rel_gaps)}): max(F_rand−F*)={max_rand_minus_star:.2e}, "
          f"mean gap={np.mean(rand_rel_gaps):.2e}, violations={n_rand_feas_viol}")
    return out


# ===========================================================================
# S4/S5 的 13 点 p_c 网格 × solve_coord 缓存
# ===========================================================================
def evaluate_grid(states, G, p):
    grid = tuple(float(np.round(float(x), 2)) for x in PC_FRAC_GRID_RSMAPLUS)
    cache = {}
    best = []
    t0 = time.time()
    for i in range(len(states)):
        g = G[i]
        best_sum = -np.inf
        best_pc = None
        best_sol = None
        for pc in grid:
            sol = p.solve_coord(g, rho_c=float(pc))
            cache[(i, float(pc))] = sol
            if sol is not None and float(sol["sum_c"]) > best_sum:
                best_sum = float(sol["sum_c"])
                best_pc = float(pc)
                best_sol = sol
        best.append({"pc": best_pc, "sol": best_sol})
    return cache, best, grid, time.time() - t0


# ===========================================================================
# S4 solve_coord 解质量
# ===========================================================================
RHOS_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)  # solver 的 ρ 网格（仅报告用）
GRID_FINE = np.unique(np.round(np.linspace(RHO_MIN, 1.0, 61), 12))  # 0.0125 步长，含 .4/.7


def section4_validate(states, G, cache, pcs=(0.95, 1.0)):
    """对抽样的 solve_coord(g0, rho_c=0.95/1.0) 解做可行性 + 独立重算。"""
    per_pc = {}
    all_rows = []
    for pc in pcs:
        acc = {
            "n": 0, "n_none": 0, "n_power_viol": 0, "n_sum_a_viol": 0,
            "n_cmin_viol": 0, "n_rho_viol": 0, "n_a_neg_viol": 0,
            "n_c_min_ok_false": 0,
            "max_power_excess": 0.0, "max_abs_power_minus_Pmax": 0.0,
            "max_sum_a_excess": 0.0, "max_rel_sum_a_err": 0.0,
            "min_cmin_slack": float("inf"), "min_rho": 1.0, "max_rho": 0.25,
            "n_rho25": 0, "n_rho1": 0, "n_any_endpoint": 0,
            "solver_mean_sum_c": 0.0,
        }
        rel_keys = ["sum_c", "r_p", "r_c", "r_0c", "p_c", "p_k", "c"]
        max_rel = {k: 0.0 for k in rel_keys}
        max_a_abs = 0.0
        max_a_rel = 0.0
        sums = []
        for i in range(len(states)):
            sol = cache[(i, float(pc))]
            if sol is None:
                acc["n_none"] += 1
                continue
            acc["n"] += 1
            g = G[i]
            rho = np.asarray(sol["rho"], dtype=float)
            a = np.asarray(sol["a"], dtype=float)
            a_lo = np.maximum(0.0, C_MIN * rho - np.asarray(sol["r_p"], dtype=float))
            ind = pack_ind(g, rho, pc)
            power = float(sol["power"])
            sum_a = float(np.sum(a))
            r0c = float(sol["r_0c"])
            min_c = float(np.min(sol["c"]))
            # feasibility
            acc["n_power_viol"] += int(power > P_MAX + 1e-7)
            acc["max_power_excess"] = max(acc["max_power_excess"], power - P_MAX)
            acc["max_abs_power_minus_Pmax"] = max(acc["max_abs_power_minus_Pmax"],
                                                   abs(power - P_MAX))
            sum_a_viol = (sum_a > r0c + 1e-6) or (float(np.min(a)) < -1e-12) \
                or (float(np.max(a_lo - a)) > 1e-6)
            acc["n_sum_a_viol"] += int(sum_a_viol)
            acc["max_sum_a_excess"] = max(acc["max_sum_a_excess"], sum_a - r0c)
            acc["max_rel_sum_a_err"] = max(acc["max_rel_sum_a_err"],
                                            abs(sum_a - r0c) / max(abs(r0c), 1.0))
            acc["n_cmin_viol"] += int(min_c < C_MIN - 1e-6)
            acc["min_cmin_slack"] = min(acc["min_cmin_slack"], min_c - C_MIN)
            acc["n_rho_viol"] += int((rho.min() < RHO_MIN - 1e-12)
                                     or (rho.max() > 1.0 + 1e-12))
            acc["min_rho"] = min(acc["min_rho"], float(rho.min()))
            acc["max_rho"] = max(acc["max_rho"], float(rho.max()))
            acc["n_a_neg_viol"] += int(np.min(a) < -1e-12)
            acc["n_c_min_ok_false"] += int(not bool(sol["c_min_ok"]))
            acc["n_rho25"] += int(np.any(np.abs(rho - RHO_MIN) < 1e-12))
            acc["n_rho1"] += int(np.any(np.abs(rho - 1.0) < 1e-12))
            acc["n_any_endpoint"] += int(np.any(np.abs(rho - RHO_MIN) < 1e-12)
                                         or np.any(np.abs(rho - 1.0) < 1e-12))
            # independent recompute
            for k in rel_keys:
                src = ind[k] if k in ind else sol[k]
                max_rel[k] = max(max_rel[k], _max_rel(sol[k], src))
            max_a_abs = max(max_a_abs, _max_abs(a, ind["a"]))
            max_a_rel = max(max_a_rel, _max_rel(a, ind["a"], floor=1.0))
            sums.append(float(sol["sum_c"]))
        acc["solver_mean_sum_c"] = float(np.mean(sums)) if sums else float("nan")
        acc["max_rel_recompute"] = max_rel
        acc["max_abs_a_diff"] = max_a_abs
        acc["max_rel_a_diff_floor1"] = max_a_rel
        per_pc[str(pc)] = acc
        all_rows.extend(sums)
    result = {"pcs": [float(x) for x in pcs], "per_pc": per_pc,
              "n_solutions": sum(v["n"] for v in per_pc.values()),
              "n_none": sum(v["n_none"] for v in per_pc.values()),
              "total_power_viol": sum(v["n_power_viol"] for v in per_pc.values()),
              "total_sum_a_viol": sum(v["n_sum_a_viol"] for v in per_pc.values()),
              "total_cmin_viol": sum(v["n_cmin_viol"] for v in per_pc.values()),
              "total_rho_viol": sum(v["n_rho_viol"] for v in per_pc.values())}
    for k, v in result["per_pc"].items():
        print(f"[S4-val pc={k}] n={v['n']} none={v['n_none']} pow_viol={v['n_power_viol']} "
              f"sum_a_viol={v['n_sum_a_viol']} cmin_viol={v['n_cmin_viol']} "
              f"rho_viol={v['n_rho_viol']} | max|power-Pmax|={v['max_abs_power_minus_Pmax']:.2e} "
              f"min cmin slack={v['min_cmin_slack']:.3e} | "
              f"max rel sum_c={v['max_rel_recompute']['sum_c']:.2e}")
    return result


def coord_search_ind(g, starts, rho_c, grid=GRID_FINE, cmin=C_MIN, max_pass=4, tol=1e-9):
    """独立实现的多起点细网格坐标下降（仅用独立 pack_ind_batch）。
    返回 (best_sum_c, best_rho)。starts: (R,K)。"""
    rho = np.array(starts, dtype=float, copy=True)
    rho = np.clip(rho, RHO_MIN, 1.0)
    R, K = rho.shape
    C = len(grid)

    def valid_vals(rr):
        pk = pack_ind_batch(g, rr, rho_c, cmin)
        valid = (pk["ok"] & (pk["power"] <= P_MAX + 1e-6)
                 & (pk["a"].min(axis=1) >= -1e-12))
        return np.where(valid, pk["sum_c"], -np.inf)

    val = valid_vals(rho)
    for _ in range(max_pass):
        improved = False
        for k in range(K):
            trials = np.repeat(rho[:, None, :], C, axis=1)   # (R,C,K)
            trials[:, :, k] = grid[None, :]
            vv = valid_vals(trials.reshape(R * C, K)).reshape(R, C)
            j = np.argmax(vv, axis=1)
            bv = vv[np.arange(R), j]
            imp = bv > val + tol
            if np.any(imp):
                rho[imp, k] = grid[j[imp]]
                val[imp] = bv[imp]
                improved = True
        if not improved:
            break
    ib = int(np.argmax(val))
    return float(val[ib]), rho[ib].copy()


def _restart_subset(n_states):
    """4 个 seed 各自的 episode 0 的全部 30 步（完整 480 态时为 120 态）。"""
    return [i for i in range(n_states) if (i % 120) < 30]


def section4_search(states, G, cache, best, rng, n_restarts=40, n_pert=12):
    """多次随机重启坐标搜索 + 从 solve_coord 解出发的细网格细化 + 随机扰动 ρ。
    对 RHO grid 的 ρ 用 61 点细网格（0.0125 步）独立重优化；p_c 固定为 0.95/1.0。"""
    subset = _restart_subset(len(states))
    res = {}
    all_rows = {}
    for pc in (0.95, 1.0):
        rows = []
        for i in subset:
            g = G[i]
            sol = cache[(i, float(pc))]
            sol_sum = float(sol["sum_c"])
            rho0 = np.asarray(sol["rho"], dtype=float)
            # starts: 1 个 solver 解 + 7 个均匀常数 + n_restarts 个均匀随机 + 3×n_pert 个扰动
            starts = [rho0[None, :]]
            for c in (0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.0):
                starts.append(np.full((1, K_USERS), c, dtype=float))
            starts.append(rng.uniform(RHO_MIN, 1.0, size=(n_restarts, K_USERS)))
            for sigma in (0.03, 0.08, 0.15):
                pert = np.clip(rho0[None, :] + rng.normal(0.0, sigma, size=(n_pert, K_USERS)),
                               RHO_MIN, 1.0)
                starts.append(pert)
            starts = np.vstack(starts).astype(float)
            val_best, rho_best = coord_search_ind(g, starts, float(pc), GRID_FINE, max_pass=4)
            val_from_sol, _ = coord_search_ind(g, rho0[None, :], float(pc), GRID_FINE, max_pass=6)
            pk = pack_ind(g, rho_best, float(pc))
            feas_ok = bool(pk["ok"] and pk["power"] <= P_MAX + 1e-6
                           and pk["min_c"] >= C_MIN - 1e-5 and pk["a"].min() >= -1e-12)
            gap = val_best - sol_sum
            rel = gap / max(sol_sum, 1.0)
            rows.append({"i": int(i), "tag": _state_tag(states[i]), "pc": float(pc),
                         "sol_sum_c": sol_sum, "best_sum_c": float(val_best),
                         "gap": float(gap), "rel_gap": float(rel),
                         "from_sol_sum_c": float(val_from_sol),
                         "from_sol_gap": float(val_from_sol - sol_sum),
                         "sol_rho": rho0.tolist(), "best_rho": rho_best.tolist(),
                         "best_feasible": feas_ok,
                         "best_min_c_margin": float(pk["min_c"] - C_MIN),
                         "best_power": float(pk["power"]),
                         "n_starts": int(starts.shape[0])})
        gaps = np.array([r["rel_gap"] for r in rows])
        imp = gaps > 1e-8
        imp_sol = np.array([r["from_sol_gap"] > 1e-9 * r["sol_sum_c"] for r in rows])
        top = sorted(rows, key=lambda r: -r["rel_gap"])[:5]
        res[str(pc)] = {
            "n_states": len(rows), "n_starts": int(rows[0]["n_starts"]),
            "n_improved_over_solve_coord": int(np.sum(imp)),
            "n_improved_from_sol_only": int(np.sum(imp_sol)),
            "mean_rel_gap_all": float(np.mean(gaps)),
            "mean_rel_gap_improved": float(np.mean(gaps[imp])) if np.any(imp) else 0.0,
            "max_rel_gap": float(np.max(gaps)),
            "mean_abs_gap_all": float(np.mean([r["gap"] for r in rows])),
            "max_abs_gap": float(np.max([r["gap"] for r in rows])),
            "solver_mean_sum_c": float(np.mean([r["sol_sum_c"] for r in rows])),
            "best_mean_sum_c": float(np.mean([r["best_sum_c"] for r in rows])),
            "n_best_feasible": int(sum(1 for r in rows if r["best_feasible"])),
            "min_best_cmin_margin": float(min(r["best_min_c_margin"] for r in rows)),
            "top_examples": top,
        }
        all_rows[str(pc)] = rows

    # 两个 pc 合并：每个状态取 best(0.95) / best(1.0) 的较优者，与 RSMA+ 的 best13 比较
    rels, gaps_abs = [], []
    best13_pcs, n_best13_outside = [], 0
    for j, i in enumerate(subset):
        r95 = all_rows["0.95"][j]
        r1 = all_rows["1.0"][j]
        best_val = max(r95["best_sum_c"], r1["best_sum_c"])
        b13 = float(best[i]["sol"]["sum_c"])
        bpc = float(best[i]["pc"])
        best13_pcs.append(bpc)
        if abs(bpc - 0.95) > 1e-9 and abs(bpc - 1.0) > 1e-9:
            n_best13_outside += 1
        gap = best_val - b13
        gaps_abs.append(gap)
        rels.append(gap / max(b13, 1.0))
    rels = np.array(rels)
    gaps_abs = np.array(gaps_abs)
    imp = rels > 1e-8
    combined = {
        "n_states": len(subset),
        "n_best13_pc_outside_{0.95,1.0}": int(n_best13_outside),
        "n_improved_over_best13": int(np.sum(imp)),
        "mean_rel_gap_all": float(np.mean(rels)),
        "mean_rel_gap_improved": float(np.mean(rels[imp])) if np.any(imp) else 0.0,
        "max_rel_gap": float(np.max(rels)),
        "mean_abs_gap_all": float(np.mean(gaps_abs)),
        "max_abs_gap": float(np.max(gaps_abs)),
        "n_negative_gap": int(np.sum(gaps_abs < -1e-6)),
    }
    return {"per_pc": res, "combined": combined, "subset_indices": subset,
            "rows": all_rows}


def section4_fine(states, G, cache, best, grid, p, rng, fine_step=0.01, fine_n=60):
    """p_c 0.01 细网格 vs RSMA+ 13 点网格（在 60 个抽样状态上）。"""
    restart = _restart_subset(len(states))
    subset = restart[::2][:fine_n] if fine_n else restart[::2]
    fine_pcs = np.round(np.arange(0.0, 1.0 + 1e-9, fine_step), 2)
    rows = []
    fine_best_vals = []
    fine_best_abs_vals = []
    for i in subset:
        g = G[i]
        vals = []
        for pc in fine_pcs:
            key = (i, float(np.round(float(pc), 2)))
            if key in cache and abs(pc - round(float(pc), 2)) < 1e-12:
                sol = cache[key]
            else:
                sol = p.solve_coord(g, rho_c=float(pc))
            vals.append(float(sol["sum_c"]) if sol is not None else float("nan"))
        vals = np.asarray(vals, dtype=float)
        k = int(np.nanargmax(vals))
        b13 = float(best[i]["sol"]["sum_c"])
        bpc = float(best[i]["pc"])
        gap = float(vals[k] - b13)
        rel = gap / max(b13, 1.0)
        fine_best_vals.append(float(vals[k]))
        fine_best_abs_vals.append(gap)
        rows.append({"i": int(i), "tag": _state_tag(states[i]),
                     "best13_pc": bpc, "best13_sum_c": b13,
                     "fine_pc": float(fine_pcs[k]), "fine_sum_c": float(vals[k]),
                     "gap": gap, "rel_gap": rel,
                     "fine_pc_in_13grid": bool(any(abs(float(fine_pcs[k]) - q) < 1e-9
                                                   for q in grid)),
                     "n_fine_pc": int(len(fine_pcs))})
    rels = np.array([r["rel_gap"] for r in rows])
    gaps = np.array([r["gap"] for r in rows])
    imp = rels > 1e-8
    top = sorted(rows, key=lambda r: -r["rel_gap"])[:8]
    pc_counts = {}
    for r in rows:
        key = f"{r['fine_pc']:.2f}"
        pc_counts[key] = pc_counts.get(key, 0) + 1
    outside = sum(1 for r in rows if not r["fine_pc_in_13grid"])
    out = {
        "fine_step": float(fine_step), "n_fine_pc": int(len(fine_pcs)),
        "n_states": len(rows),
        "n_improved": int(np.sum(imp)),
        "mean_rel_gap_all": float(np.mean(rels)),
        "mean_rel_gap_improved": float(np.mean(rels[imp])) if np.any(imp) else 0.0,
        "max_rel_gap": float(np.max(rels)),
        "mean_abs_gap_all": float(np.mean(gaps)),
        "max_abs_gap": float(np.max(gaps)),
        "n_fine_opt_pc_outside_13grid": int(outside),
        "fine_opt_pc_distribution": pc_counts,
        "mean_best13_sum_c": float(np.mean([r["best13_sum_c"] for r in rows])),
        "mean_fine_sum_c": float(np.mean(fine_best_vals)),
        "top_examples": top,
    }
    # 补充：在 1 附近再加密（0.995/0.999/0.9999）看 0.01 网格的最佳点 0.99 是否还在边界
    near1_pcs = [0.96, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, 1.0]
    near_rows = []
    for i in subset:
        g = G[i]
        vv = []
        for pc in near1_pcs:
            kk = (i, float(np.round(float(pc), 2)))
            if abs(pc - round(float(pc), 2)) < 1e-12 and kk in cache:
                sol = cache[kk]
            else:
                sol = p.solve_coord(g, rho_c=float(pc))
            vv.append(float(sol["sum_c"]) if sol is not None else float("nan"))
        vv = np.asarray(vv)
        k = int(np.nanargmax(vv))
        b13 = float(best[i]["sol"]["sum_c"])
        near_rows.append({"i": int(i), "tag": _state_tag(states[i]),
                          "best13_sum_c": b13, "best_near1_pc": float(near1_pcs[k]),
                          "best_near1_sum_c": float(vv[k]),
                          "rel_gap_vs_best13": float((vv[k] - b13) / max(b13, 1.0)),
                          "all_pc_vals": {f"{pc:g}": float(x) for pc, x in zip(near1_pcs, vv)}})
    n_rel = np.array([r["rel_gap_vs_best13"] for r in near_rows])
    near_dist = {}
    for r in near_rows:
        key = f"{r['best_near1_pc']:.4f}".rstrip("0").rstrip(".")
        near_dist[key] = near_dist.get(key, 0) + 1
    out["near1_probe"] = {
        "pcs": [float(x) for x in near1_pcs],
        "n_states": len(near_rows),
        "mean_rel_gap_vs_best13": float(np.mean(n_rel)),
        "max_rel_gap_vs_best13": float(np.max(n_rel)),
        "min_rel_gap_vs_best13": float(np.min(n_rel)),
        "mean_best_near1_sum_c": float(np.mean([r["best_near1_sum_c"] for r in near_rows])),
        "mean_best13_sum_c": float(np.mean([r["best13_sum_c"] for r in near_rows])),
        "best_near1_pc_distribution": near_dist,
        "top_examples": sorted(near_rows, key=lambda r: -r["rel_gap_vs_best13"])[:5],
        "rows": near_rows,
    }
    print(f"[S4-near1] pcs={near1_pcs} best_pc_dist={near_dist} "
          f"mean_rel_gap={out['near1_probe']['mean_rel_gap_vs_best13']:.3e} "
          f"max_rel_gap={out['near1_probe']['max_rel_gap_vs_best13']:.3e}")
    print(f"[S4-fine] n={out['n_states']} fine_pcs={out['n_fine_pc']} "
          f"improved={out['n_improved']} mean_rel_gap={out['mean_rel_gap_all']:.3e} "
          f"max_rel_gap={out['max_rel_gap']:.3e} outside13={out['n_fine_opt_pc_outside_13grid']} "
          f"dist={pc_counts}")
    return out


# ===========================================================================
# S5 RSMA+ / NOMA / SDMA 关系
# ===========================================================================
def section5(states, G, cache, best, grid):
    p = ZhaoParams()
    n = len(states)
    out = {}
    for num, name in ((0.0, "sdma"), (1.0, "noma")):
        c = {"n": 0, "n_none": 0, "n_rho_exact": 0, "max_abs_rho": 0.0,
             "max_rel_sum_c": 0.0, "max_abs_a": 0.0, "max_abs_a_rel_r0c": 0.0,
             "max_rel_p_k": 0.0, "max_rel_r_p": 0.0, "max_rel_r_0c": 0.0,
             "n_sum_c_rel_gt_1e-12": 0, "n_rho_diff_gt_1e-12": 0}
        for i in range(n):
            g = G[i]
            coord = cache[(i, float(num))]
            ref = solve_sdma(p, g) if name == "sdma" else solve_noma(p, g)
            if coord is None:
                c["n_none"] += 1
                continue
            c["n"] += 1
            rho_eq = bool(np.array_equal(np.asarray(coord["rho"], float),
                                         np.asarray(ref["rho"], float)))
            c["n_rho_exact"] += int(rho_eq)
            c["max_abs_rho"] = max(c["max_abs_rho"],
                                   _max_abs(coord["rho"], ref["rho"]))
            rs = _max_rel(coord["sum_c"], ref["sum_c"])
            c["max_rel_sum_c"] = max(c["max_rel_sum_c"], rs)
            c["n_sum_c_rel_gt_1e-12"] += int(rs > 1e-12)
            c["n_rho_diff_gt_1e-12"] += int(_max_abs(coord["rho"], ref["rho"]) > 1e-12)
            c["max_abs_a"] = max(c["max_abs_a"], _max_abs(coord["a"], ref["a"]))
            c["max_abs_a_rel_r0c"] = max(
                c["max_abs_a_rel_r0c"],
                _max_abs(coord["a"], ref["a"]) / max(float(ref["r_0c"]), 1.0))
            c["max_rel_p_k"] = max(c["max_rel_p_k"], _max_rel(coord["p_k"], ref["p_k"]))
            c["max_rel_r_p"] = max(c["max_rel_r_p"], _max_rel(coord["r_p"], ref["r_p"]))
            c["max_rel_r_0c"] = max(c["max_rel_r_0c"],
                                    _max_rel(coord["r_0c"], ref["r_0c"]))
        out[name] = c

    # RSMA+ = 13 点 p_c 网格上的 argmax；端点 0/1 在网格内
    margins_abs, margins_rel = [], []
    n_viol = 0
    n_strict = 0
    n_equal = 0
    n_strict_over_noma = 0
    n_equal_noma = 0
    n_equal_sdma = 0
    pc_counts = {}
    n_all_feasible = 0
    min_feasible = 13
    for i in range(n):
        c0 = cache[(i, 0.0)]
        c1 = cache[(i, 1.0)]
        s0 = float(c0["sum_c"]) if c0 is not None else -np.inf
        s1 = float(c1["sum_c"]) if c1 is not None else -np.inf
        b = float(best[i]["sol"]["sum_c"])
        bpc = float(best[i]["pc"])
        pc_counts[f"{bpc:.2f}"] = pc_counts.get(f"{bpc:.2f}", 0) + 1
        mx = max(s0, s1)
        margin = b - mx
        margins_abs.append(margin)
        margins_rel.append(margin / max(abs(mx), 1.0))
        if margin < -1e-9 * max(abs(mx), 1.0):
            n_viol += 1
        elif margin > 1e-9 * max(abs(mx), 1.0):
            n_strict += 1
        else:
            n_equal += 1
        if b > s1 + 1e-9 * max(abs(s1), 1.0):
            n_strict_over_noma += 1
        elif abs(b - s1) <= 1e-9 * max(abs(s1), 1.0):
            n_equal_noma += 1
        if abs(b - s0) <= 1e-9 * max(abs(s0), 1.0):
            n_equal_sdma += 1
        nf = sum(1 for pc in grid if cache[(i, float(pc))] is not None)
        n_all_feasible += int(nf == len(grid))
        min_feasible = min(min_feasible, nf)

    # 与已存 rsmaplus_pc_choice.csv p0=0.005 行对照
    stored_counts = None
    stored_meta = None
    path = ROOT / "results" / "zhao_los_A" / "rsmaplus_pc_choice.csv"
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        hit = [r for r in rows if r["scan"] == "p0"
               and abs(float(r["param_value"]) - 0.005) < 1e-12]
        if hit:
            hr = hit[0]
            stored_counts = {f"{float(pc):.2f}": int(hr[f"pc_{float(pc):.2f}"])
                             for pc in grid}
            stored_meta = {"n_steps": int(hr["n_steps"]),
                           "fallback_steps": int(hr["fallback_steps"]),
                           "mean_feasible_pc": float(hr["mean_feasible_pc"])}
    pc_counts_full = {f"{float(pc):.2f}": int(pc_counts.get(f"{float(pc):.2f}", 0))
                      for pc in grid}
    counts_equal = (stored_counts == pc_counts_full) if stored_counts is not None else None

    out["best13_vs_endpoints"] = {
        "n_states": n,
        "n_viol_best13_lt_max_endpoint": n_viol,
        "n_strict_gt_endpoints": n_strict,
        "n_equal_endpoint": n_equal,
        "n_strict_gt_noma": n_strict_over_noma,
        "n_equal_noma": n_equal_noma,
        "n_equal_sdma": n_equal_sdma,
        "min_margin_abs": float(np.min(margins_abs)),
        "min_margin_rel": float(np.min(margins_rel)),
        "mean_margin_abs": float(np.mean(margins_abs)),
        "mean_margin_rel": float(np.mean(margins_rel)),
        "max_margin_rel": float(np.max(margins_rel)),
        "best_pc_counts": pc_counts,
        "best_pc_counts_full": pc_counts_full,
        "stored_pc_counts": stored_counts,
        "pc_counts_match_stored": counts_equal,
        "stored_meta": stored_meta,
        "n_states_all_13pc_feasible": int(n_all_feasible),
        "min_feasible_pc": int(min_feasible),
        "mean_best13_sum_c": float(np.mean([float(best[i]["sol"]["sum_c"]) for i in range(n)])),
        "mean_noma_sum_c": float(np.mean([float(cache[(i, 1.0)]["sum_c"]) for i in range(n)])),
        "mean_sdma_sum_c": float(np.mean([float(cache[(i, 0.0)]["sum_c"]) for i in range(n)])),
    }
    print(f"[S5] SDMA: n={out['sdma']['n']} rho_exact={out['sdma']['n_rho_exact']}/{out['sdma']['n']} "
          f"max_rel_sum={out['sdma']['max_rel_sum_c']:.2e} | "
          f"NOMA: n={out['noma']['n']} rho_exact={out['noma']['n_rho_exact']}/{out['noma']['n']} "
          f"max_rel_sum={out['noma']['max_rel_sum_c']:.2e}")
    print(f"     RSMA+ >= max(SDMA,NOMA): viol={n_viol}/{n}, strict={n_strict}, equal={n_equal}, "
          f"min_margin_rel={np.min(margins_rel):.2e}; pc_counts={pc_counts}, "
          f"match stored={counts_equal}")
    return out


# ===========================================================================
# S6 约束 / 功率（随机 20 个真实 env 步）
# ===========================================================================
def section6(states, G, best, replay_rsma, rng, n_check=20):
    steps = replay_rsma["steps"]
    n = len(steps)
    rep_G = np.array([s["g0"] for s in steps], dtype=float)
    g_match = _max_rel(rep_G, G) if rep_G.shape == G.shape else float("nan")
    rows = []
    for i, rec in enumerate(steps):
        g = rep_G[i]
        rho = np.asarray(rec["rho"], dtype=float)
        a = np.asarray(rec["a"], dtype=float)
        pcf = float(rec["p_c_frac"])
        p_comp = float(p_comp_ind(rho))
        p_x = float(P_MAX - p_comp)
        p_tx_env = float(max(p_x, 1e-6))
        p_c = pcf * p_tx_env
        pk = np.full(K_USERS, (p_tx_env - p_c) / K_USERS)
        r_c, r_p, r0c = rsma_rates_ind(g, p_c, pk)
        c_ind = (a + r_p) / rho
        rows.append({
            "i": int(i), "tag": _state_tag(states[i]) if i < len(states) else f"step{i}",
            "p_c_frac": pcf, "p_c": float(p_c), "p_comp": p_comp,
            "p_tx": p_tx_env, "sum_p_k": float(np.sum(pk)),
            "power_reported": float(rec["power"]),
            "a_sum": float(np.sum(a)), "r_0c_reported": float(rec["r_0c"]),
            "r_0c_ind": float(r0c),
            "sum_c_reported": float(rec["sum_c"]), "sum_c_ind": float(np.sum(c_ind)),
            "c_min_reported": float(rec["c_min"]), "c_min_ind": float(np.min(c_ind)),
            "err_ptx": abs(p_tx_env - p_x),
            "err_split": abs(p_c + float(np.sum(pk)) + p_comp - P_MAX),
            "err_power": abs(float(rec["power"]) - P_MAX),
            "err_sum_a_rel": abs(float(np.sum(a)) - float(rec["r_0c"]))
            / max(float(rec["r_0c"]), 1.0),
            "err_r0c_rel": abs(float(r0c) - float(rec["r_0c"]))
            / max(float(rec["r_0c"]), 1.0),
            "err_sum_c_rel": abs(float(np.sum(c_ind)) - float(rec["sum_c"]))
            / max(float(rec["sum_c"]), 1.0),
            "cmin_slack": float(np.min(c_ind) - C_MIN),
            "c_min_ok": bool(rec["c_min_ok"]),
            "ptx_clamped": bool(p_x <= 1e-6),
            "c_min_ok_ind": bool(np.all(c_ind >= C_MIN - 1e-6)),
        })
    a_arr = np.array([r["err_ptx"] for r in rows])
    sp_arr = np.array([r["err_split"] for r in rows])
    pw_arr = np.array([r["err_power"] for r in rows])
    sa_arr = np.array([r["err_sum_a_rel"] for r in rows])
    r0_arr = np.array([r["err_r0c_rel"] for r in rows])
    sc_arr = np.array([r["err_sum_c_rel"] for r in rows])
    cm_arr = np.array([r["cmin_slack"] for r in rows])
    agg_all = {
        "n_steps": n,
        "max_err_ptx": float(a_arr.max()),
        "max_err_split": float(sp_arr.max()),
        "max_err_power": float(pw_arr.max()),
        "max_err_sum_a_rel": float(sa_arr.max()),
        "max_err_r0c_rel": float(r0_arr.max()),
        "max_err_sum_c_rel": float(sc_arr.max()),
        "min_cmin_slack": float(cm_arr.min()),
        "n_cmin_viol": int(sum(1 for r in rows if not r["c_min_ok_ind"])),
        "n_power_viol": int(sum(1 for r in rows if r["power_reported"] > P_MAX + 1e-7)),
        "n_sum_a_viol": int(sum(1 for r in rows if r["err_sum_a_rel"] > 1e-9)),
        "n_ptx_clamped": int(sum(1 for r in rows if r["ptx_clamped"])),
        "max_power_minus_Pmax": float(max(r["power_reported"] - P_MAX for r in rows)),
        "min_power_minus_Pmax": float(min(r["power_reported"] - P_MAX for r in rows)),
    }
    # p_c 端点 pin 检查：实际 p_c_frac 与 solver 选中 pc 对比
    sel = np.array([float(best[i]["pc"]) for i in range(min(n, len(best)))])
    pcf = np.array([r["p_c_frac"] for r in rows[:len(sel)]])
    diffs = np.abs(pcf - sel)
    pc_pin = {
        "n_selected_0": int(np.sum(np.abs(sel) < 1e-12)),
        "n_selected_1": int(np.sum(np.abs(sel - 1.0) < 1e-12)),
        "n_selected_other": int(np.sum((np.abs(sel) > 1e-12) & (np.abs(sel - 1.0) >= 1e-12))),
        "n_exact_pcf_within_1e-12": int(np.sum(diffs < 1e-12)),
        "n_pcf_diff_gt_1e-12": int(np.sum(diffs >= 1e-12)),
        "max_abs_pcf_minus_selected": float(diffs.max()) if len(diffs) else 0.0,
        "max_abs_pcf_err_pc0": float(np.max(np.abs(pcf[np.abs(sel) < 1e-12]))) if np.any(np.abs(sel) < 1e-12) else None,
        "max_abs_pcf_err_pc1": float(np.max(np.abs(pcf[np.abs(sel - 1.0) < 1e-12] - 1.0))) if np.any(np.abs(sel - 1.0) < 1e-12) else None,
    }
    # 20 个随机步（用于报告表格）
    take = int(min(n_check, n))
    idx = sorted(rng.choice(n, size=take, replace=False).tolist())
    sample = [rows[i] for i in idx]
    out = {"g0_replay_vs_collected_max_rel": float(g_match), "n_steps": n,
           "aggregate_all_steps": agg_all, "pc_pin_check": pc_pin,
           "sample_n": take, "sample_rows": sample}
    print(f"[S6] n={n} max err: ptx={agg_all['max_err_ptx']:.2e} "
          f"split={agg_all['max_err_split']:.2e} power={agg_all['max_err_power']:.2e} "
          f"sum_a_rel={agg_all['max_err_sum_a_rel']:.2e} sum_c_rel={agg_all['max_err_sum_c_rel']:.2e} "
          f"min cmin slack={agg_all['min_cmin_slack']:.3e}; "
          f"viol(cmin/power/sum_a)={agg_all['n_cmin_viol']}/{agg_all['n_power_viol']}/{agg_all['n_sum_a_viol']}")
    print(f"     p_c pin: selected0={pc_pin['n_selected_0']} selected1={pc_pin['n_selected_1']} "
          f"selected_other={pc_pin['n_selected_other']} exact={pc_pin['n_exact_pcf_within_1e-12']} "
          f"max|pcf−sel|={pc_pin['max_abs_pcf_minus_selected']:.2e}")
    return out


# ===========================================================================
# S7 主表默认点 5 条解析线统计复算 + 从零重放
# ===========================================================================
LABELS_5 = ["PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-NOMA", "PSCom-SDMA",
            "Non-semantic-RSMA"]


def _read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def section7(replay_by_label, states, G):
    resdir = ROOT / "results" / "zhao_los_A"
    summary = _read_csv(resdir / "sweep_p0_summary.csv")
    perseed = _read_csv(resdir / "sweep_p0_per_seed.csv")
    rows005 = [r for r in summary if abs(float(r["param_value"]) - 0.005) < 1e-12]
    ps005 = [r for r in perseed if abs(float(r["param_value"]) - 0.005) < 1e-12]
    summary_by = {r["policy"]: r for r in rows005}
    per_by = {label: [r for r in ps005 if r["policy"] == label] for label in LABELS_5}

    out = {"p0": 0.005, "labels": LABELS_5, "summary_rows": rows005,
           "recompute_from_per_seed": {}, "replay": {}, "pc_choice": {}}
    max_rel_rec = 0.0
    max_abs_rec = 0.0
    for label in LABELS_5:
        srow = summary_by[label]
        prows = per_by[label]
        sc = np.array([float(r["sum_c_mean"]) for r in prows])
        ok = np.array([float(r["c_min_ok"]) for r in prows])
        rw = np.array([float(r["reward"]) for r in prows])
        pw = np.array([float(r["power_mean"]) for r in prows])
        psh = np.array([float(r["p_comp_share_mean"]) for r in prows])
        ns = np.array([int(float(r["n_steps"])) for r in prows])
        rec = {
            "sum_c_mean": float(np.mean(sc)),
            "sum_c_seed_std": float(np.std(sc, ddof=1)) if len(sc) > 1 else float("nan"),
            "c_min_ok": float(np.mean(ok)),
            "c_min_ok_seed_std": float(np.std(ok, ddof=1)) if len(ok) > 1 else float("nan"),
            "reward": float(np.mean(rw)),
            "reward_seed_std": float(np.std(rw, ddof=1)) if len(rw) > 1 else float("nan"),
            "power_mean": float(np.mean(pw)),
            "p_comp_share_mean": float(np.mean(psh)),
            "n_steps": int(np.sum(ns)),
            "n_seeds": int(len(prows)),
        }
        stored = {k: (int(float(srow[k])) if k in ("n_steps", "n_seeds") else float(srow[k]))
                  for k in rec}
        diffs = {}
        for k in rec:
            a = float(rec[k]); b = float(stored[k])
            ad = abs(a - b)
            rd = ad / max(abs(b), 1e-12)
            diffs[k] = {"stored": b, "recomputed": a, "abs_diff": ad, "rel_diff": rd}
            if k not in ("n_steps", "n_seeds"):
                max_abs_rec = max(max_abs_rec, ad)
                max_rel_rec = max(max_rel_rec, rd)
        out["recompute_from_per_seed"][label] = {"stored": stored, "recomputed": rec,
                                                 "diff": diffs}
    out["recompute_max_abs_diff"] = float(max_abs_rec)
    out["recompute_max_rel_diff"] = float(max_rel_rec)

    if replay_by_label:
        max_rel_replay = 0.0
        max_rel_perseed = 0.0
        for label in LABELS_5:
            rb = replay_by_label.get(label)
            if rb is None:
                continue
            # (a) 逐 seed 对照 CSV
            ps_cmp = []
            for pr in rb["per_seed"]:
                hit = [r for r in per_by[label] if int(float(r["seed"])) == int(pr["seed"])]
                if not hit:
                    continue
                hr = hit[0]
                d = {}
                for k in ("sum_c_mean", "c_min_ok", "reward", "n_steps",
                          "power_mean", "p_comp_share_mean"):
                    a = float(pr[k]); b = float(hr[k])
                    rd = abs(a - b) / max(abs(b), 1e-12)
                    max_rel_perseed = max(max_rel_perseed, rd)
                    d[k] = {"replay": a, "stored": b, "abs_diff": abs(a - b), "rel_diff": rd}
                ps_cmp.append({"seed": int(pr["seed"]), "diff": d})
            # (b) 重放 summary（由 per_seed 均值/seed std 计算）
            sc = np.array([float(p["sum_c_mean"]) for p in rb["per_seed"]])
            ok = np.array([float(p["c_min_ok"]) for p in rb["per_seed"]])
            rw = np.array([float(p["reward"]) for p in rb["per_seed"]])
            pw = np.array([float(p["power_mean"]) for p in rb["per_seed"]])
            psh = np.array([float(p["p_comp_share_mean"]) for p in rb["per_seed"]])
            ns = np.array([int(p["n_steps"]) for p in rb["per_seed"]])
            agg = {
                "sum_c_mean": float(np.mean(sc)),
                "sum_c_seed_std": float(np.std(sc, ddof=1)) if len(sc) > 1 else float("nan"),
                "c_min_ok": float(np.mean(ok)),
                "c_min_ok_seed_std": float(np.std(ok, ddof=1)) if len(ok) > 1 else float("nan"),
                "reward": float(np.mean(rw)),
                "reward_seed_std": float(np.std(rw, ddof=1)) if len(rw) > 1 else float("nan"),
                "power_mean": float(np.mean(pw)),
                "p_comp_share_mean": float(np.mean(psh)),
                "n_steps": int(np.sum(ns)), "n_seeds": int(len(rb["per_seed"])),
            }
            srow = summary_by[label]
            agg_diff = {}
            for k in agg:
                b = float(srow[k]) if k not in ("n_steps", "n_seeds") else int(float(srow[k]))
                a = float(agg[k])
                rd = abs(a - float(b)) / max(abs(float(b)), 1e-12)
                if k not in ("n_steps", "n_seeds"):
                    max_rel_replay = max(max_rel_replay, rd)
                agg_diff[k] = {"replay": a, "stored": b, "abs_diff": abs(a - float(b)),
                               "rel_diff": rd}
            out["replay"][label] = {
                "per_seed": ps_cmp, "summary_replay": agg, "summary_diff": agg_diff,
            }
        out["replay_max_rel_diff_summary"] = float(max_rel_replay)
        out["replay_max_rel_diff_per_seed"] = float(max_rel_perseed)
        # (c) g0 重放与预先采集一致
        g0_match = {}
        for label in LABELS_5:
            rb = replay_by_label.get(label)
            if rb and rb.get("steps"):
                gg = np.array([s["g0"] for s in rb["steps"]], dtype=float)
                if gg.shape == G.shape:
                    g0_match[label] = _max_rel(gg, G)
        out["g0_replay_vs_collected_max_rel"] = g0_match
        # (d) RSMA+ pc 计数与已存 rsmaplus_pc_choice.csv 对照
        rb = replay_by_label.get("PSCom-RSMA+")
        if rb:
            path = resdir / "rsmaplus_pc_choice.csv"
            if path.exists():
                rows = _read_csv(path)
                hit = [r for r in rows if r["scan"] == "p0"
                       and abs(float(r["param_value"]) - 0.005) < 1e-12]
                if hit:
                    hr = hit[0]
                    grid = [float(x) for x in PC_FRAC_GRID_RSMAPLUS]
                    stored_counts = {f"{float(pc):.2f}": int(hr[f"pc_{float(pc):.2f}"])
                                     for pc in grid}
                    pc_counts = {k: int(v) for k, v in rb.get("pc_counts", {}).items()
                                 if k != "fallback"}
                    pc_counts_full = {f"{float(pc):.2f}": int(pc_counts.get(f"{float(pc):.2f}", 0))
                                      for pc in grid}
                    fb = int(rb.get("pc_counts", {}).get("fallback", 0))
                    out["pc_choice"] = {
                        "stored": {"counts": stored_counts,
                                   "fallback_steps": int(hr["fallback_steps"]),
                                   "mean_feasible_pc": float(hr["mean_feasible_pc"]),
                                   "n_steps": int(hr["n_steps"])},
                        "replay": {"counts": pc_counts, "fallback_steps": fb,
                                   "mean_feasible_pc": float(rb.get("mean_feasible_pc", float("nan"))),
                                   "n_steps": int(len(rb.get("steps", [])))},
                    }
                    out["pc_choice"]["counts_match"] = bool(pc_counts_full == stored_counts)
                out["pc_choice"]["fallback_match"] = bool(fb == int(hr["fallback_steps"]))
    print("[S7] per_seed 重算 summary: max_abs_diff={:.2e}, max_rel_diff={:.2e}".format(
        out["recompute_max_abs_diff"], out["recompute_max_rel_diff"]))
    if replay_by_label:
        print("     从零重放 5 线 vs 已存: summary max_rel={:.2e}, per_seed max_rel={:.2e}; "
              "g0 match={}".format(out["replay_max_rel_diff_summary"],
                                   out["replay_max_rel_diff_per_seed"],
                                   out.get("g0_replay_vs_collected_max_rel")))
        if out.get("pc_choice"):
            print("     RSMA+ pc counts match={}, fallback match={}, counts={}".format(
                out["pc_choice"].get("counts_match"),
                out["pc_choice"].get("fallback_match"),
                out["pc_choice"]["replay"]["counts"]))
    return out


# ===========================================================================
# S8 ρ logit ±3 截断 / p_c 端点 pin 的数值影响
# ===========================================================================
def section8(states, G, cache, best, grid, replay_by_label, s7):
    N = len(states)
    summary_by = {r["policy"]: r for r in s7["summary_rows"]}
    targets = [
        ("best13", "PSCom-RSMA+", None),
        ("pc_0.0", "PSCom-SDMA", 0.0),
        ("pc_0.2", "PSCom-RSMA(0.2)", 0.2),
        ("pc_0.95", None, 0.95),
        ("pc_1.0", "PSCom-NOMA", 1.0),
    ]
    res = {}
    for name, label, pc_const in targets:
        orig, rep, ex, n_none = [], [], [], 0
        rho_changed, has25, has1, has_any = [], [], [], []
        a_clipped, a_distorted = [], []
        for i in range(N):
            g = G[i]
            if pc_const is None:
                sol = best[i]["sol"]
                pc_i = float(best[i]["pc"])
            else:
                sol = cache[(i, float(pc_const))]
                pc_i = float(pc_const)
            if sol is None:
                n_none += 1
                continue
            rho = np.asarray(sol["rho"], dtype=float)
            a = np.asarray(sol["a"], dtype=float)
            rd = rho_decode(rho)
            rep_i = float(pack_ind(g, rd, pc_i)["sum_c"])
            exd = simulate_exec(g, rho, a, pc_i)
            orig.append(float(sol["sum_c"]))
            rep.append(rep_i)
            ex.append(float(exd["sum_c"]))
            rho_changed.append(bool(np.any(np.abs(rd - rho) > 1e-10)))
            has25.append(bool(np.any(np.abs(rho - RHO_MIN) < 1e-12)))
            has1.append(bool(np.any(np.abs(rho - 1.0) < 1e-12)))
            has_any.append(bool(has25[-1] or has1[-1]))
            af = a / max(float(np.sum(a)), 1e-9)
            lo = 0.04742587317756678
            hi = 0.9525741268224334
            a_clipped.append(bool(np.any((af > hi) | ((af > 0.0) & (af < lo)))
                                  or np.any(af <= 0.0)))
            a_distorted.append(bool(np.max(np.abs(exd["a_frac"] - af)) > 1e-9))
        orig = np.asarray(orig); rep = np.asarray(rep); ex = np.asarray(ex)
        rel_rho = (orig - rep) / orig
        rel_tot = (orig - ex) / orig
        rel_a = (rep - ex) / rep
        d = {
            "n_states": int(len(orig)), "n_none": int(n_none),
            "mean_theoretical_sum_c": float(np.mean(orig)),
            "mean_after_rho_clip_repack_sum_c": float(np.mean(rep)),
            "mean_executed_sum_c": float(np.mean(ex)),
            "mean_rel_drop_rho_clip": float(np.mean(rel_rho)),
            "max_rel_drop_rho_clip": float(np.max(rel_rho)),
            "min_rel_drop_rho_clip": float(np.min(rel_rho)),
            "mean_rel_drop_total": float(np.mean(rel_tot)),
            "max_rel_drop_total": float(np.max(rel_tot)),
            "min_rel_drop_total": float(np.min(rel_tot)),
            "mean_rel_a_clip_loss": float(np.mean(rel_a)),
            "max_rel_a_clip_loss": float(np.max(rel_a)),
            "n_states_rho_changed_by_clip": int(sum(rho_changed)),
            "n_states_with_rho_0.25": int(sum(has25)),
            "n_states_with_rho_1.0": int(sum(has1)),
            "n_states_with_any_endpoint": int(sum(has_any)),
            "n_states_a_logit_clipped": int(sum(a_clipped)),
            "n_states_a_distorted": int(sum(a_distorted)),
            "n_states_total_drop_gt_1e-9": int(np.sum(rel_tot > 1e-9)),
            "n_states_rho_drop_gt_1e-9": int(np.sum(rel_rho > 1e-9)),
            "n_states_a_loss_gt_1e-9": int(np.sum(rel_a > 1e-9)),
            "sum_loss_rho": float(np.sum(orig - rep)),
            "sum_loss_a": float(np.sum(rep - ex)),
            "sum_loss_total": float(np.sum(orig - ex)),
            "loss_share_rho": float(np.sum(orig - rep) / np.sum(orig - ex))
            if float(np.sum(orig - ex)) != 0 else None,
            "loss_share_a": float(np.sum(rep - ex) / np.sum(orig - ex))
            if float(np.sum(orig - ex)) != 0 else None,
        }
        # 与真实重放对照
        if label is not None and replay_by_label and label in replay_by_label:
            actual = np.array([s["sum_c"] for s in replay_by_label[label]["steps"]],
                              dtype=float)
            if len(actual) == len(ex):
                d["actual_mean_sum_c"] = float(np.mean(actual))
                d["sim_vs_actual_max_rel_err"] = _max_rel(ex, actual)
                d["sim_vs_actual_mean_abs_diff"] = float(np.mean(np.abs(ex - actual)))
                d["actual_vs_theoretical_mean_rel_diff"] = float(
                    (float(np.mean(actual)) - float(np.mean(orig))) / float(np.mean(orig)))
            if label in summary_by:
                sm = float(summary_by[label]["sum_c_mean"])
                d["stored_summary_sum_c_mean"] = sm
                d["sim_mean_vs_stored_rel_diff"] = abs(float(np.mean(ex)) - sm) / sm
                d["theoretical_mean_vs_stored_rel_diff"] = abs(float(np.mean(orig)) - sm) / abs(sm)
        if name == "pc_0.95" and replay_by_label and "PSCom-RSMA+" in replay_by_label:
            steps = replay_by_label["PSCom-RSMA+"]["steps"]
            actual = np.array([s["sum_c"] for s in steps], dtype=float)
            mask = np.array([abs(float(s["p_c_frac"]) - 0.95) < 1e-9 for s in steps])
            if len(actual) == len(ex) and int(np.sum(mask)) > 0:
                d["actual_subset_n"] = int(np.sum(mask))
                d["actual_subset_mean"] = float(np.mean(actual[mask]))
                d["sim_subset_mean"] = float(np.mean(ex[mask]))
                d["subset_sim_vs_actual_max_rel_err"] = _max_rel(ex[mask], actual[mask])
                d["subset_mean_vs_theoretical_rel_diff"] = float(
                    (float(np.mean(ex[mask])) - float(np.mean(orig[mask])))
                    / float(np.mean(orig[mask])))
        res[name] = d
        print(f"[S8 {name:8s}] mean: theo={d['mean_theoretical_sum_c']:.4e} "
              f"after_rho_clip={d['mean_after_rho_clip_repack_sum_c']:.4e} "
              f"exec={d['mean_executed_sum_c']:.4e} | "
              f"rho_drop={d['mean_rel_drop_rho_clip']:.3%} total_drop={d['mean_rel_drop_total']:.3%} "
              f"| rho25={d['n_states_with_rho_0.25']} rho1={d['n_states_with_rho_1.0']} "
              f"a_dist={d['n_states_a_distorted']}"
              + (f" | sim_vs_actual={d.get('sim_vs_actual_max_rel_err', float('nan')):.2e}"
                 if 'sim_vs_actual_max_rel_err' in d else ""))
    rho_map = {f"{r:.2f}": float(rho_decode(r)) for r in RHOS_GRID}
    other = [r for r in RHOS_GRID if r not in (0.25, 1.0)]
    pc_map = {f"{pc:.2f}": {"decoded": float(pc_decode(pc)),
                            "abs_diff": abs(float(pc_decode(pc)) - float(pc))}
              for pc in grid}
    out = {
        "targets": res,
        "rho_decoded_map": rho_map,
        "rho_non_endpoint_values": [float(r) for r in other],
        "rho_non_endpoint_max_abs_diff": float(max(abs(float(rho_decode(r)) - r) for r in other)),
        "rho_endpoint_0.25_decoded": float(rho_decode(0.25)),
        "rho_endpoint_1.0_decoded": float(rho_decode(1.0)),
        "pc_decoded_map": pc_map,
        "pc_interior_max_abs_diff": float(max(v["abs_diff"] for k, v in pc_map.items()
                                              if k not in ("0.00", "1.00"))),
        "pc_endpoint_0.00_decoded": float(pc_decode(0.0)),
        "pc_endpoint_1.00_decoded": float(pc_decode(1.0)),
    }
    print(f"[S8] rho clip: 0.25→{out['rho_endpoint_0.25_decoded']:.10f}, "
          f"1.0→{out['rho_endpoint_1.0_decoded']:.10f}; 其它网格值 round-trip max err="
          f"{out['rho_non_endpoint_max_abs_diff']:.2e}")
    print(f"     pc decode: interior max err={out['pc_interior_max_abs_diff']:.2e}, "
          f"pc=0→{out['pc_endpoint_0.00_decoded']:.12f}, pc=1→{out['pc_endpoint_1.00_decoded']:.12f}")
    return out


# ===========================================================================
# 重放 worker（S7/S6/S8 用）
# ===========================================================================
def _make_policy(label):
    if label == "PSCom-RSMA+":
        return PSComRSMAPlusPolicy()
    if label == "PSCom-RSMA(0.2)":
        return ZhaoCoordPolicy()
    if label == "PSCom-NOMA":
        return PSComNOMAPolicy()
    if label == "PSCom-SDMA":
        return PSComSDMAPolicy()
    if label == "Non-semantic-RSMA":
        return NonSemanticRSMAPolicy()
    raise ValueError(label)


def _replay_one(task):
    """在独立的 env 上从零重放一条解析线（协议与 zhao_sweep_zhao.evaluate_policy 相同）。"""
    label, seeds, episodes, K, speed, cfg_path = task
    cfg = load_config(cfg_path)
    policy = _make_policy(label)
    per_seed = []
    steps = []
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=int(seed))
        env.p.repair_cmin = True
        sums, oks, rews, pows, pshares = [], [], [], [], []
        for ep in range(int(episodes)):
            obs = env.reset(int(K), float(speed))
            policy.reset()
            t = 0
            while True:
                g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                a_raw = policy.act(obs, env)
                obs, r, done, info = env.step(a_raw)
                rho = np.asarray(info["rho"], dtype=float)
                pshare = float(env.p.p0) * float(np.sum(env.p.load(rho))) / max(
                    float(env.p.P_max), 1e-12)
                sums.append(float(info["sum_c"]))
                oks.append(1.0 if info["c_min_ok"] else 0.0)
                rews.append(float(r))
                pows.append(float(info["power"]))
                pshares.append(float(pshare))
                steps.append({
                    "seed": int(seed), "ep": int(ep), "step": int(t),
                    "sum_c": float(info["sum_c"]), "c_min": float(info["c_min"]),
                    "c_min_ok": bool(info["c_min_ok"]), "power": float(info["power"]),
                    "reward": float(r),
                    "a": [float(x) for x in np.asarray(info["a"], dtype=float)],
                    "rho": [float(x) for x in rho],
                    "p_c_frac": float(info["p_c_frac"]),
                    "r_0c": float(info["r_0c"]),
                    "g0": [float(x) for x in np.asarray(g0, dtype=float)],
                })
                t += 1
                if done:
                    break
        per_seed.append({
            "seed": int(seed),
            "sum_c_mean": float(np.mean(sums)),
            "c_min_ok": float(np.mean(oks)),
            "reward": float(np.mean(rews)),
            "n_steps": int(len(sums)),
            "power_mean": float(np.mean(pows)),
            "p_comp_share_mean": float(np.mean(pshares)),
        })
    out = {"label": label, "per_seed": per_seed, "steps": steps}
    if label == "PSCom-RSMA+":
        sel = policy.pc_selected
        counts = {}
        for p in sel:
            key = "fallback" if p is None else f"{float(p):.2f}"
            counts[key] = counts.get(key, 0) + 1
        out["pc_counts"] = counts
        out["fallback"] = int(policy.fallback_count)
        out["mean_feasible_pc"] = float(np.mean(policy.feasible_pc_counts)) \
            if policy.feasible_pc_counts else float("nan")
        out["n_steps_policy"] = int(len(sel))
    return out


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="不依赖 solver 的基础实验独立数值复核")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-replay", action="store_true", help="跳过 5 线从零重放（S6/S7 重放部分）")
    ap.add_argument("--limit-states", type=int, default=0, help="调试用：只取前 N 个状态")
    ap.add_argument("--restarts", type=int, default=40, help="S4 随机均匀起点数")
    ap.add_argument("--pert", type=int, default=12, help="S4 每个 σ 的扰动起点数")
    ap.add_argument("--fine-states", type=int, default=60, help="S4 细 p_c 网格状态数")
    ap.add_argument("--fine-step", type=float, default=0.01)
    ap.add_argument("--s1-samples", type=int, default=2000)
    ap.add_argument("--s3-trials", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261219)
    states_all, G_all = collect_states()
    states, G = states_all, G_all
    limited = False
    if args.limit_states and args.limit_states < len(states_all):
        states = states_all[:args.limit_states]
        G = G_all[:args.limit_states]
        limited = True
    print(f"[setup] states={len(states)} (full {len(states_all)}), "
          f"replay={'OFF' if (args.no_replay or limited) else 'ON'}")

    # 先把重放（最慢的 RSMA+）丢到后台 worker，与 S1–S5 并行
    ex_pool = None
    futs = []
    if not args.no_replay and not limited:
        tasks = [(label, list(SEEDS), EPISODES, K_USERS, SPEED, str(ROOT / CONFIG))
                 for label in LABELS_5]
        ex_pool = ProcessPoolExecutor(max_workers=len(tasks))
        futs = [ex_pool.submit(_replay_one, t) for t in tasks]

    s1 = section1(states, G, rng, n_samples=args.s1_samples)
    s2 = section2(rng)
    s3 = section3(states, rng, n_trials=args.s3_trials)

    p = ZhaoParams()
    cache, best, grid, grid_sec = evaluate_grid(states, G, p)
    print(f"[grid] {len(states)} states × {len(grid)} pc = {len(states)*len(grid)} "
          f"solve_coord in {grid_sec:.1f}s; mean best13={np.mean([b['sol']['sum_c'] for b in best]):.4e}")

    s4_val = section4_validate(states, G, cache)
    s4_search = section4_search(states, G, cache, best, rng,
                                n_restarts=args.restarts, n_pert=args.pert)
    s4_fine = section4_fine(states, G, cache, best, grid, p, rng,
                            fine_step=args.fine_step, fine_n=args.fine_states)
    s4 = {"validate": s4_val, "search": s4_search, "fine_pc": s4_fine}
    for pc in ("0.95", "1.0"):
        v = s4_search["per_pc"][pc]
        print(f"[S4-search pc={pc}] n={v['n_states']} starts={v['n_starts']} "
              f"improved={v['n_improved_over_solve_coord']} "
              f"(from-sol-only={v['n_improved_from_sol_only']}) "
              f"mean_rel_gap={v['mean_rel_gap_all']:.3e} max_rel_gap={v['max_rel_gap']:.3e}")
    print(f"[S4-search combined] {s4_search['combined']}")

    s5 = section5(states, G, cache, best, grid)

    replay = {}
    if ex_pool is not None:
        for fut in futs:
            r = fut.result()
            replay[r["label"]] = r
        ex_pool.shutdown()
        print(f"[replay] done at {time.time()-t0:.1f}s")

    s7 = section7(replay, states_all, G_all)
    s6 = section6(states, G, best, replay["PSCom-RSMA+"], rng) \
        if "PSCom-RSMA+" in replay else {"skipped": True}
    s8 = section8(states, G, cache, best, grid, replay, s7)

    result = {
        "meta": {
            "script": "scripts/verify_base_numeric.py",
            "config": CONFIG, "K": K_USERS, "speed_kmh": SPEED,
            "seeds": list(SEEDS), "episodes": EPISODES, "episode_len": EP_LEN,
            "n_states_grid": len(states), "n_states_full": len(states_all),
            "replay_done": bool(replay), "limited": limited,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "S1_formula": s1,
        "S2_f_rho": s2,
        "S3_optimal_a": s3,
        "S4_solve_coord": s4,
        "S5_relations": s5,
        "S6_constraints": s6,
        "S7_stats": s7,
        "S8_endpoint_clip": s8,
    }
    out_path = out_dir / "verify_base_numeric.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=_json_default)
    print(f"[done] {time.time()-t0:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
