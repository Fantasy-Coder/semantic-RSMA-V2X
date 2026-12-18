# -*- coding: utf-8 -*-
"""diag_v2x_rsma.py —— 为什么当前 V2X 设置下 PSCom-RSMA+ 退化成 SDMA（只做诊断，不改任何既有代码）。

问题：默认 V2X 设置（K=8, v=50, d∈[75,600] m, α=3.9 UMa-NLOS, shadow 6 dB, M=4,
p0=0.005, Pmax=1 W, B=10 MHz, c_min=2e5, repair_cmin=True；4 seed×4 ep×30 step=480 步）
下 PSCom-RSMA+ 与 PSCom-SDMA 几乎相等（8.79e7 vs 8.86e7），而 NOMA 只有 1.04e7。

本脚本复算（全部使用现有 solver solve_coord / solve_sdma，不修改它们）：
  1. 逐用户 γ0 的分位数、逐拍最弱用户 γ0、r_0c（min_k r_c,k）中位数；
  2. 给定 γ0 样本，Σc 随 p_c∈[0,0.5] 的曲线（solver 原始值 + 经 env 编解码/repair 后的执行值）；
  3. 共享流边际收益 vs 私有流边际损失（p_c=0 处求导），必要条件与数值；
  4. 同均值但"均质化"的反事实（把所有用户 γ0 换成该拍几何均值）→ 检验异质性/最弱用户的作用；
  5. V2X 子设置扫描：d_max / shadow_std / M / K / LOS(α) / 组合；每点比较 SDMA 与 RSMA+*。

用法（在 code/ 下，$env:PYTHONIOENCODING='utf-8'）：
  & '...\envs\rsma_sem\python.exe' scripts\diag_v2x_rsma.py --mode default
  & '...\envs\rsma_sem\python.exe' scripts\diag_v2x_rsma.py --mode sweep --workers 10
  & '...\envs\rsma_sem\python.exe' scripts\diag_v2x_rsma.py --mode all --out "$env:TEMP\diag_v2x.json"

说明：
  * 主表里的 RSMA+* = 在 {0,0.02,0.05,0.10,0.15,0.20,0.30,0.40,0.50} 上取 solver sum_c 最大；
    p_c=0 与 p_c<0.0475 的点不在默认 env 可表示范围内，选中时用与 PSComSDMAPolicy 相同的
    "pin env.rho_c_min/max = target±1e-4" 方法编码（仅影响动作仿射映射，不改变物理模型）。
  * 原定义 RSMA+（网格 {0.05,...,0.50}，不 pin env）也一并复算，用于与第七批文档对锚。
  * "solver 值"指 env.p.solve_coord(...)['sum_c']；"执行值"指 encode→env.step 后 info['sum_c']
    （ρ 会被 env 的 logit ±3 截到 [0.285569, 0.964431]），两者都给出。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_baselines import solve_sdma, sdma_pack  # noqa: E402
from zhao_bench import _encode_solver_action  # noqa: E402

SEEDS = (2000, 2001, 2002, 2003)
EPISODES = 4
K_DEFAULT = 8
SPEED_KMH = 50.0
PC_GRID_CURVE = (0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075,
                 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
# 主扫描：含 0 边界；高 SNR 子设置下原 0.5 上界会 binding，故把网格延到 1.0 找真正最优。
PC_GRID_SWEEP = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                 0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
PC_GRID_ORIG = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)   # 第七批 RSMA+ 原网格
PC_EPS = 1e-4  # 与 zhao_baselines._PC_EPS 一致
RHO_LO = 0.25 + 0.75 / (1.0 + np.exp(3.0))    # env encode/decode 后的 ρ 下限 0.285569
RHO_HI = 0.25 + 0.75 / (1.0 + np.exp(-3.0))   # 上限 0.964431

SETTINGS = [
    # name, patch: scenario overrides / ZhaoParams overrides / K
    ("default", {"K": 8}),
    ("d_max=200m", {"scenario": {"d_max_m": 200.0}, "K": 8}),
    ("d_max=300m", {"scenario": {"d_max_m": 300.0}, "K": 8}),
    ("d_max=450m", {"scenario": {"d_max_m": 450.0}, "K": 8}),
    ("d_max=600m(默认)", {"scenario": {"d_max_m": 600.0}, "K": 8}),
    ("shadow=0dB", {"scenario": {"shadow_std_db": 0.0}, "K": 8}),
    ("shadow=2dB", {"scenario": {"shadow_std_db": 2.0}, "K": 8}),
    ("shadow=4dB", {"scenario": {"shadow_std_db": 4.0}, "K": 8}),
    ("shadow=6dB(默认)", {"scenario": {"shadow_std_db": 6.0}, "K": 8}),
    ("M=8(同时n_ant=8)", {"scenario": {"n_antennas": 8}, "p": {"M": 8}, "K": 8}),
    ("K=4", {"K": 4}),
    ("LOS α=2.0", {"scenario": {"pathloss_alpha": 2.0}, "K": 8}),
    ("组合:LOS+dmax450+M8+K4", {"scenario": {"pathloss_alpha": 2.0, "d_max_m": 450.0,
                                              "n_antennas": 8},
                                 "p": {"M": 8}, "K": 4}),
    ("组合:LOS+dmax450+M8+K8", {"scenario": {"pathloss_alpha": 2.0, "d_max_m": 450.0,
                                              "n_antennas": 8},
                                 "p": {"M": 8}, "K": 8}),
]


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _mean(a):
    a = np.asarray(a, dtype=float)
    return float(np.mean(a)) if a.size else float("nan")


def _median(a):
    a = np.asarray(a, dtype=float)
    return float(np.median(a)) if a.size else float("nan")


def _q(a, qs):
    a = np.asarray(a, dtype=float)
    return {f"p{int(q * 100):02d}": float(np.quantile(a, q)) for q in qs}


def make_env(base_cfg, patch, seed):
    """按 patch 复制 cfg 后建 env；repair_cmin 与评测协议一致设为 True。"""
    cfg = copy.deepcopy(base_cfg)
    for k, v in patch.get("scenario", {}).items():
        cfg["scenario"][k] = v
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p.repair_cmin = True
    for k, v in patch.get("p", {}).items():
        setattr(env.p, k, v)
    return env


def collect_g0(base_cfg, patch):
    """与评测完全相同的 4 seed×4 ep×30 step 信道序列；返回 (N,K) 的 γ0（线性）。"""
    K = int(patch.get("K", K_DEFAULT))
    rows = []
    for seed in SEEDS:
        env = make_env(base_cfg, patch, seed)
        for _ in range(EPISODES):
            env.reset(K, SPEED_KMH)
            for _t in range(env.episode_len):
                rows.append(np.maximum(env.channel.snr_linear(1.0), 1e-12).copy())
                env.channel.step(env.slot_s)
    return np.asarray(rows, dtype=float)


def _rho_encdec(rho, p):
    """完全复现 _encode_solver_action 的 ρ 反解 + env decode（logit clip ±3）。"""
    rho = np.asarray(rho, dtype=float)
    t2 = np.clip((rho - p.rho_min) / (1.0 - p.rho_min), 1e-4, 1 - 1e-4)
    logit = np.clip(np.log(t2 / (1 - t2)), -3.0, 3.0)
    return p.rho_min + (1.0 - p.rho_min) / (1.0 + np.exp(-logit))


def _a_frac_from_sol(sol_a):
    """完全复现 _encode_solver_action 的 a logits → softmax。"""
    a = np.asarray(sol_a, dtype=float)
    s = float(np.sum(a))
    if s <= 1e-15:
        return np.full(a.size, 1.0 / a.size)
    w = np.log(np.maximum(a / s, 1e-9))
    w = np.exp(w - np.max(w))
    return w / np.sum(w)


def exec_from_sol(p, g0, sol, pc_target, repair=True):
    """按 env 的编解码 + repair_cmin 复现执行值（不推进信道）。应与 env.step 的 info 一致。"""
    g0 = np.asarray(g0, dtype=float)
    K = g0.size
    rho = _rho_encdec(sol["rho"], p)
    p_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - p_comp, 1e-6)
    p_c = float(pc_target) * P_tx
    p_k = np.full(K, (P_tx - p_c) / max(K, 1))
    r_c, r_p, r_0c = p.rsma_rates(g0, p_c, p_k)
    a_frac = _a_frac_from_sol(sol["a"])
    a = a_frac * r_0c
    if repair:
        a_lo = np.maximum(0.0, p.c_min * rho - r_p)
        if float(np.sum(a_lo)) <= r_0c + 1e-9:
            a = a_lo + (r_0c - float(np.sum(a_lo))) * a_frac
    c = p.semantic_rate(a, r_p, rho)
    return {
        "sum_c": float(np.sum(c)), "c_min_ok": bool(np.all(c >= p.c_min - 1e-6)),
        "r_0c": float(r_0c), "rho": rho, "a": a, "r_p": r_p,
        "p_c_frac": float(pc_target), "P_tx": float(P_tx),
        "p_comp_share": float(p_comp / p.P_max),
        "power": float(p_c + np.sum(p_k) + p_comp),
    }


def encode_and_step(env, sol, pc_target):
    """像 PSComRSMAPlusBoundaryPolicy 一样编码（必要时 pin p_c 映射）再 env.step。"""
    orig = (float(env.rho_c_min), float(env.rho_c_max))
    need_pin = (pc_target < 0.02 + 0.58 * (1.0 / (1.0 + np.exp(3.0))) + 1e-9) or (pc_target > 0.02 + 0.58 * (1.0 / (1.0 + np.exp(-3.0))) - 1e-9)
    if need_pin:
        env.rho_c_min, env.rho_c_max = pc_target - PC_EPS, pc_target + PC_EPS
    a = _encode_solver_action(env, sol, rho_c=pc_target)
    out = env.step(a)          # 必须保持 pin 状态到 decode_action 完成
    env.rho_c_min, env.rho_c_max = orig
    return out


# ---------------------------------------------------------------------------
# 1) γ0 分布 + r_0c
# ---------------------------------------------------------------------------
def gamma_stats(g0_steps):
    gdb = 10.0 * np.log10(g0_steps)
    flat = gdb.reshape(-1)
    per_step_min = gdb.min(axis=1)
    per_step_max = gdb.max(axis=1)
    spread = per_step_max - per_step_min
    qs = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
    out = {
        "n_steps": int(gdb.shape[0]), "K": int(gdb.shape[1]),
        "user_g0_db": _q(flat, qs),
        "user_g0_db_mean": _mean(flat),
        "step_min_g0_db": {"median": _median(per_step_min), **_q(per_step_min, (0.05, 0.25, 0.75, 0.95))},
        "step_max_g0_db": {"median": _median(per_step_max)},
        "step_spread_db": {"median": _median(spread), **_q(spread, (0.05, 0.25, 0.75, 0.95))},
        "steps_min_below_-10dB": float(np.mean(per_step_min < -10.0)),
        "steps_min_below_-5dB": float(np.mean(per_step_min < -5.0)),
    }
    return out


def r0c_stats(g0_steps, p, pc_list=(0.05, 0.10, 0.20, 0.30, 0.50, 1.0)):
    """逐拍 solve_coord(pc) 的 r_0c（pc=1.0 即 NOMA 极限：p_k=0）。"""
    out = {}
    for pc in pc_list:
        vals, r0s, ptxs, rhos = [], [], [], []
        for g in g0_steps:
            sol = p.solve_coord(g, rho_c=pc)
            if sol is None:
                vals.append(0.0)
            else:
                vals.append(sol["r_0c"])
                ptxs.append(sol["p_c"] / max(pc, 1e-12))
                rhos.append(sol["rho"])
        out[f"pc={pc:.2f}"] = {
            "r0c_median_Mbps": _median(vals) / 1e6,
            "r0c_mean_Mbps": _mean(vals) / 1e6,
            "r0c_p05_Mbps": float(np.quantile(vals, 0.05)) / 1e6,
            "r0c_p95_Mbps": float(np.quantile(vals, 0.95)) / 1e6,
            "Ptx_median_W": _median(ptxs),
            "rho_median": _median(rhos) if rhos else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# 2) Σc(p_c) 曲线 + 分解 + 边际
# ---------------------------------------------------------------------------
def pc_curve(g0_steps, p, pc_grid=PC_GRID_CURVE):
    """逐拍逐 pc 调 solve_coord；同时保存 raw solver 与 env 执行后的 sum_c 及分解。"""
    N = len(g0_steps)
    G = len(pc_grid)
    raw = np.full((N, G), np.nan)
    exe = np.full((N, G), np.nan)
    r0c = np.zeros((N, G))
    ptx = np.zeros((N, G))
    rho = np.zeros((N, G, g0_steps.shape[1]))
    priv = np.zeros((N, G))
    comm = np.zeros((N, G))
    ok = np.zeros((N, G), dtype=bool)
    Mval = float(p.M)
    for i, g in enumerate(g0_steps):
        for j, pc in enumerate(pc_grid):
            sol = p.solve_coord(g, rho_c=float(pc))
            if sol is None:
                continue
            raw[i, j] = float(sol["sum_c"])
            rho[i, j] = sol["rho"]
            r0c[i, j] = sol["r_0c"]
            ptx[i, j] = sol["p_c"] / pc if pc > 0 else float(p.P_max - p.p0 * np.sum(p.load(sol["rho"])))
            priv[i, j] = float(np.sum(sol["r_p"] / sol["rho"]))
            comm[i, j] = float(np.sum(sol["a"] / sol["rho"]))
            e = exec_from_sol(p, g, sol, pc, repair=True)
            exe[i, j] = e["sum_c"]
            ok[i, j] = e["c_min_ok"]
    return {"pc_grid": list(pc_grid), "raw": raw, "exe": exe, "r0c": r0c, "ptx": ptx,
            "rho": rho, "priv": priv, "comm": comm, "ok": ok, "M": Mval}


def curve_summary(cur):
    pc = np.asarray(cur["pc_grid"])
    raw, exe, r0c = cur["raw"], cur["exe"], cur["r0c"]
    mean_raw = np.nanmean(raw, axis=0)
    mean_exe = np.nanmean(exe, axis=0)
    # 单调性：对每一拍，raw sum_c 是否随 pc 非增；允许 1e-6 相对容差
    dif = np.diff(raw, axis=1)
    tol = 1e-6 * np.maximum(np.nanmax(np.abs(raw), axis=1, keepdims=True), 1.0)
    inc = dif > tol
    n_mono = np.sum(~inc.any(axis=1))
    best_idx = np.nanargmax(raw, axis=1)
    best_pc = pc[best_idx]
    best_gain = np.nanmax(raw, axis=1) - raw[:, 0]
    # 仅看从 0 出发的前 2 个点，测试是否"一开始就上升"
    rise_from0 = (raw[:, 1] > raw[:, 0] + tol[:, 0]) if raw.shape[1] > 1 else np.zeros(len(raw), bool)
    # 每个 grid 点被选为最优的拍数
    choose = {f"{pc[j]:g}": int(np.sum(best_idx == j)) for j in range(len(pc))}
    return {
        "mean_raw_sum_c": mean_raw.tolist(),
        "mean_exe_sum_c": mean_exe.tolist(),
        "mean_raw_Mbps": (mean_raw / 1e6).tolist(),
        "mean_exe_Mbps": (mean_exe / 1e6).tolist(),
        "median_r0c_Mbps": (np.nanmedian(r0c, axis=0) / 1e6).tolist(),
        "choose_counts": choose,
        "n_steps": int(len(raw)),
        "n_monotone_noninc_steps": int(n_mono),
        "n_steps_any_increase": int(np.sum(inc.any(axis=1))),
        "n_steps_rise_from0": int(np.sum(rise_from0)),
        "n_steps_best_pc_gt0": int(np.sum(best_pc > 0)),
        "best_pc_counts": {f"{x:g}": int(np.sum(best_pc == x)) for x in sorted(set(best_pc))},
        "best_gain_over_pc0_mean_bps": float(np.mean(best_gain)),
        "best_gain_over_pc0_median_bps": float(np.median(best_gain)),
        "best_gain_over_pc0_rel_mean": float(np.mean(best_gain / np.maximum(raw[:, 0], 1.0))),
        "c_min_ok_rate": float(np.nanmean(cur["ok"])),
    }


def marginal_at_zero(g0_steps, p, cur, sdma_rho=None):
    """p_c=0 处右导数：每拍公共流边际收益 vs 私有流边际损失（按求解器最优 ρ 加权）。

    r_c,k 对 q=p_c/P_tx 在 q=0+ 的导数： B/ln2 · x_k/(1+x_k/M)
    r_p,k 对 q 的导数：              -B/ln2 · (x_k/K) / (D_k (D_k + x_k/K)),
        其中 x_k=P_tx γ0_k, D_k=1+(K-1)x_k/(K M)。
    语义速率目标 Φ=Σ r_p,k/ρ_k + r_0c/ρ_k*（c_min 不绑定时），k*=argmax 1/ρ_k。
    条件： (x_min/(1+x_min/M))/ρ_k*  >  Σ_k [(x_k/K)/(D_k(D_k+x_k/K))]/ρ_k
    """
    B = float(p.B_hz); ln2 = np.log(2.0)
    K = g0_steps.shape[1]; M = float(p.M)
    rows = []
    for i, g in enumerate(g0_steps):
        rho = cur["rho"][i, 0].copy()
        # 对应的 P_tx（由 pc=0 的解；pc=0 时 ptx 在 curve 里按 P_max-p_comp 记录）
        P_tx = float(cur["ptx"][i, 0])
        x = P_tx * np.asarray(g, dtype=float)
        xmin = float(np.min(x))
        kstar = int(np.argmax(1.0 / rho))
        D = 1.0 + (K - 1.0) * x / (K * M)
        common = (B / ln2) * (xmin / (1.0 + xmin / M)) / rho[kstar]
        priv = (B / ln2) * float(np.sum(((x / K) / (rho * D * (D + x / K)))))
        rows.append({"common": common, "private": priv, "ratio": common / max(priv, 1e-30),
                     "xmin": xmin, "xmin_db": 10 * np.log10(max(xmin, 1e-30)),
                     "rho_kstar": float(rho[kstar]), "rho_min": float(np.min(rho)),
                     "rho_mean": float(np.mean(rho))})
    out = {}
    for key in ("common", "private", "ratio"):
        v = np.array([r[key] for r in rows])
        out[key] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                    "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95)),
                    "min": float(np.min(v)), "max": float(np.max(v))}
    out["frac_common_gt_private"] = float(np.mean([r["ratio"] > 1.0 for r in rows]))
    out["n"] = len(rows)
    out["per_step"] = rows
    return out


def homogeneous_counterfactual(g0_steps, p, pc_grid=(0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)):
    """反事实：每拍把所有用户的 γ0 换成本拍几何均值（保持平均 dB 不变，消除用户间差异）。

    这里故意只用 0–0.5 网格（与第七批 RSMA+ 上界一致）：在该反事实下 0.5 已 binding，
    所以报告给出的 +12.75% 是下界。主扫描 PC_GRID_SWEEP 则延到 1.0 以找真正最优。
    """
    N = len(g0_steps); K = g0_steps.shape[1]
    gm = np.exp(np.mean(np.log(g0_steps), axis=1))
    gh = np.repeat(gm[:, None], K, axis=1)
    raw_h = np.zeros((N, len(pc_grid)))
    raw_sdma = np.zeros(N)
    for i in range(N):
        s0 = solve_sdma(p, gh[i])
        raw_sdma[i] = float(s0["sum_c"])
        for j, pc in enumerate(pc_grid):
            sol = p.solve_coord(gh[i], rho_c=float(pc))
            raw_h[i, j] = float(sol["sum_c"]) if sol is not None else np.nan
    best = np.nanargmax(raw_h, axis=1)
    return {
        "sdma_mean": float(np.mean(raw_sdma)),
        "rsma_best_mean": float(np.mean(np.nanmax(raw_h, axis=1))),
        "gain_rel": float(np.mean(np.nanmax(raw_h, axis=1) / raw_sdma - 1.0)),
        "best_pc_counts": {f"{pc_grid[j]:g}": int(np.sum(best == j)) for j in range(len(pc_grid))},
        "mean_raw": (np.nanmean(raw_h, axis=0) / 1e6).tolist(),
        "pc_grid": list(pc_grid),
        "n_steps_rsma_gt_sdma": int(np.sum(np.nanmax(raw_h, axis=1) > raw_sdma)),
    }


def validate_exec(base_cfg, p, g0_steps):
    """核对 exec_from_sol 与 env.step 的一致性；并核对 solve_coord(pc=0) ≡ solve_sdma。"""
    env = make_env(base_cfg, {"K": 8}, 2000)
    env.reset(8, SPEED_KMH)
    max_dc, max_dr, ok_bad = 0.0, 0.0, 0
    for t in range(30):
        g = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        for pc in (0.0, 0.05, 0.20, 0.50):
            sol = env.p.solve_coord(g, rho_c=pc)
            e = exec_from_sol(env.p, g, sol, pc, repair=True)
            orig = (float(env.rho_c_min), float(env.rho_c_max))
            if pc < 0.047507:
                env.rho_c_min, env.rho_c_max = pc - PC_EPS, pc + PC_EPS
            a = _encode_solver_action(env, sol, rho_c=pc)
            # 只算 rates，不推进信道：复制 env.step 的速率段
            par = env.decode_action(a)
            env.rho_c_min, env.rho_c_max = orig
            p_comp = env.p.p0 * float(np.sum(env.p.load(par["rho"])))
            P_tx = max(env.p.P_max - p_comp, 1e-6)
            p_c = par["p_c_frac"] * P_tx
            p_k = np.full(8, (P_tx - p_c) / 8)
            r_c, r_p, r_0c = env.p.rsma_rates(g, p_c, p_k)
            a_dec = par["a_frac"] * r_0c
            a_lo = np.maximum(0.0, env.p.c_min * par["rho"] - r_p)
            if float(np.sum(a_lo)) <= r_0c + 1e-9:
                a_dec = a_lo + (r_0c - float(np.sum(a_lo))) * par["a_frac"]
            c = env.p.semantic_rate(a_dec, r_p, par["rho"])
            dc = abs(float(np.sum(c)) - e["sum_c"])
            dr = abs(float(r_0c) - e["r_0c"])
            max_dc = max(max_dc, dc)
            max_dr = max(max_dr, dr)
            ok_bad += int(bool(np.all(c >= env.p.c_min - 1e-6)) != e["c_min_ok"])
        env.channel.step(env.slot_s)
        env.t += 1
    # solve_coord(pc=0) vs solve_sdma on all steps
    max_diff, max_drho, mism = 0.0, 0.0, 0
    for gg in g0_steps:
        s0 = p.solve_coord(gg, rho_c=0.0)
        ss = solve_sdma(p, gg)
        if s0 is None:
            mism += 1
            continue
        max_diff = max(max_diff, abs(float(s0["sum_c"]) - float(ss["sum_c"])))
        max_drho = max(max_drho, float(np.max(np.abs(s0["rho"] - ss["rho"]))))
        mism += int(bool(s0["c_min_ok"]) != bool(ss["c_min_ok"]))
    return {"exec_vs_env_max_sumc_diff": max_dc, "exec_vs_env_max_r0c_diff": max_dr,
            "exec_vs_env_cmin_mismatch": ok_bad,
            "solve_coord_pc0_vs_sdma_max_sumc_diff": max_diff,
            "solve_coord_pc0_vs_sdma_max_rho_diff": max_drho,
            "solve_coord_pc0_vs_sdma_mismatch_steps": mism}


# ---------------------------------------------------------------------------
# 3) 逐设置扫描（真实 env + repair + 编码；4 seed × 4 ep × 30 step）
# ---------------------------------------------------------------------------
def _setting_g0(args):
    name, patch, base_cfg = args
    g0 = collect_g0(base_cfg, patch)
    return name, g0


def _run_one_setting(args):
    """一个设置上跑：SDMA、RSMA+*(含0细网格)、RSMA+原网格（0.05–0.5）。"""
    name, patch, base_cfg = args
    K = int(patch.get("K", K_DEFAULT))
    t0 = time.time()

    def run_policy(kind):
        sums, r0cs, pcs, oks, rhos, ptxs, r005 = [], [], [], [], [], [], []
        for seed in SEEDS:
            env = make_env(base_cfg, patch, seed)
            for _ in range(EPISODES):
                env.reset(K, SPEED_KMH)
                while True:
                    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                    if kind == "sdma":
                        sol = solve_sdma(env.p, g0)
                        _, _, done, info = encode_and_step(env, sol, 0.0)
                    else:
                        grid = PC_GRID_SWEEP if kind == "rsma_star" else PC_GRID_ORIG
                        best, best_pc = None, None
                        r_at_005 = None
                        for pc in grid:
                            s = env.p.solve_coord(g0, rho_c=float(pc))
                            if s is None:
                                continue
                            if abs(float(pc) - 0.05) < 1e-12:
                                r_at_005 = float(s["r_0c"])
                            if best is None or float(s["sum_c"]) > float(best["sum_c"]):
                                best, best_pc = s, float(pc)
                        _, _, done, info = encode_and_step(env, best, best_pc)
                        pcs.append(best_pc)
                        r005.append(r_at_005 if r_at_005 is not None else float("nan"))
                    sums.append(float(info["sum_c"]))
                    r0cs.append(float(info["r_0c"]))
                    oks.append(1.0 if info["c_min_ok"] else 0.0)
                    rhos.append(np.asarray(info["rho"], dtype=float))
                    ptxs.append(float(env.p.P_max - env.p.p0 * float(np.sum(env.p.load(info["rho"])))))
                    if done:
                        break
        rho_arr = np.asarray(rhos)
        out = {
            "sum_c_mean": float(np.mean(sums)), "sum_c_seed_std": float(np.std(
                [np.mean(sums[i * 120:(i + 1) * 120]) for i in range(4)], ddof=1)) if len(sums) == 480 else float("nan"),
            "c_min_ok": float(np.mean(oks)),
            "r0c_median_Mbps": float(np.median(r0cs)) / 1e6,
            "r0c_mean_Mbps": float(np.mean(r0cs)) / 1e6,
            "rho_at_floor_frac": float(np.mean(np.isclose(rho_arr, RHO_LO, atol=2e-3))),
            "rho_mean": float(np.mean(rho_arr)),
            "Ptx_mean": float(np.mean(ptxs)),
            "n_steps": len(sums),
        }
        if kind == "sdma":
            out["pc_median"] = 0.0
            out["pc_mean"] = 0.0
            out["pc_counts"] = {"0": len(sums)}
        else:
            out["pc_median"] = float(np.median(pcs))
            out["pc_mean"] = float(np.mean(pcs))
            vals, cnt = np.unique(np.asarray(pcs), return_counts=True)
            out["pc_counts"] = {f"{v:g}": int(c) for v, c in zip(vals, cnt)}
            out["r0c_at_005_median_Mbps"] = float(np.nanmedian(r005)) / 1e6
            out["pc_gt0_frac"] = float(np.mean(np.asarray(pcs) > 0.0))
            pos_r = [r for r, p in zip(r0cs, pcs) if p > 0.0]
            out["r0c_pos_median_Mbps"] = float(np.median(pos_r)) / 1e6 if pos_r else float("nan")
            out["n_pos"] = int(len(pos_r))
        return out

    sdma = run_policy("sdma")
    rsma_star = run_policy("rsma_star")
    rsma_orig = run_policy("rsma_orig")
    return {
        "name": name, "K": K, "M": int(getattr_from_patch(patch, "M", base_cfg["scenario"]["n_antennas"])),
        "scenario": {k: (patch.get("scenario", {}).get(k, base_cfg["scenario"][k]))
                     for k in ("d_min_m", "d_max_m", "shadow_std_db", "pathloss_alpha", "n_antennas")},
        "sdma": sdma, "rsma_star": rsma_star, "rsma_orig": rsma_orig,
        "gain_star_over_sdma_rel": float(rsma_star["sum_c_mean"] / sdma["sum_c_mean"] - 1.0),
        "gain_orig_over_sdma_rel": float(rsma_orig["sum_c_mean"] / sdma["sum_c_mean"] - 1.0),
        "time_s": time.time() - t0,
    }


def getattr_from_patch(patch, key, default):
    return patch.get("p", {}).get(key, default)


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def print_default(res):
    gs = res["gamma"]
    print("\n== 1) 默认 V2X 设置的 γ0 分布（4 seed×4 ep×30 step=480 拍, K=8 → 3840 用户-拍）==")
    q = gs["user_g0_db"]
    print(f"逐用户 γ0 (dB): min={q['p00']:.2f} p05={q['p05']:.2f} p25={q['p25']:.2f} "
          f"中位={q['p50']:.2f} p75={q['p75']:.2f} p95={q['p95']:.2f} max={q['p100']:.2f} mean={gs['user_g0_db_mean']:.2f}")
    sm = gs["step_min_g0_db"]
    print(f"逐拍最弱用户 γ0: 中位={sm['median']:.2f} dB, p05={sm['p05']:.2f}, p25={sm['p25']:.2f}, "
          f"p75={sm['p75']:.2f}, p95={sm['p95']:.2f}; 逐拍极差中位={gs['step_spread_db']['median']:.2f} dB "
          f"(p05={gs['step_spread_db']['p05']:.2f}, p95={gs['step_spread_db']['p95']:.2f})")
    print(f"最弱 γ0 < −10 dB 的拍占比={gs['steps_min_below_-10dB']:.3f}; < −5 dB 占比={gs['steps_min_below_-5dB']:.3f}")
    print("r_0c=min_k r_c,k 中位数（逐拍 solve_coord；不同 p_c）:")
    for k, v in res["r0c"].items():
        print(f"  {k}: r0c 中位={v['r0c_median_Mbps']:.3f} Mbps, 均值={v['r0c_mean_Mbps']:.3f}, "
              f"P_tx中位={v['Ptx_median_W']:.3f} W, ρ中位={v['rho_median']:.3f}")
    cs = res["curve_summary"]
    ptx_arr = np.asarray(res["curve"]["ptx"], dtype=float)
    print("\n== 2) Σc 随 p_c 的曲线（480 拍均值；solver 原始 sum_c / env 执行 sum_c）==")
    print(" p_c     solver Σc(Mbps)  exec Σc(Mbps)  r0c中位(Mbps)  P_tx中位(W)")
    # P_tx cheap: use median of curve ptx
    for j, pc in enumerate(res["curve"]["pc_grid"]):
        print(f" {pc:<6g} {cs['mean_raw_Mbps'][j]:>12.3f} {cs['mean_exe_Mbps'][j]:>14.3f} "
              f"{cs['median_r0c_Mbps'][j]:>13.3f} {float(np.nanmedian(ptx_arr[:, j])):>12.3f}")
    print(f"最优 p_c 分布(raw 逐拍): {cs['best_pc_counts']}")
    print(f"最优 p_c>0 的拍数: {cs['n_steps_best_pc_gt0']}/480; 逐拍单调非增拍数: {cs['n_monotone_noninc_steps']}/480; "
          f"任意相邻上升拍数: {cs['n_steps_any_increase']}/480; 从0到0.005上升拍数: {cs['n_steps_rise_from0']}/480")
    print(f"选最优 p_c 相对 p_c=0 的平均增益: {cs['best_gain_over_pc0_mean_bps']:.1f} bps "
          f"({cs['best_gain_over_pc0_rel_mean']*100:.4f}%), 中位 {cs['best_gain_over_pc0_median_bps']:.1f} bps")
    mg = res["marginal"]
    print("\n== 3) p_c=0 处右导数（按 SDMA 最优 ρ；语义加权）==")
    for key in ("common", "private", "ratio"):
        d = mg[key]
        print(f" {key:8s}: 中位={d['median']:.4g} 均值={d['mean']:.4g} p05={d['p05']:.4g} p95={d['p95']:.4g}")
    print(f" common > private 的拍占比 = {mg['frac_common_gt_private']:.4f}")
    hc = res["homog"]
    print("\n== 4) 同均值均质化反事实（每拍把所有用户换成几何均值 γ0）==")
    print(f" SDMA 均值={hc['sdma_mean']/1e7:.4f}e7; RSMA+* 均值={hc['rsma_best_mean']/1e7:.4f}e7; "
          f"相对增益={hc['gain_rel']*100:+.2f}%; 最优 pc 分布={hc['best_pc_counts']}")
    print(f" 每 pc 的 solver Σc(Mbps): " + ", ".join(f"{pc:g}:{v:.2f}" for pc, v in zip(hc["pc_grid"], hc["mean_raw"])))
    va = res["validate"]
    print("\n== 4b) 一致性核对 ==")
    print(f" exec_from_sol vs env.step: max|ΔΣc|={va['exec_vs_env_max_sumc_diff']:.3e}, "
          f"max|Δr0c|={va['exec_vs_env_max_r0c_diff']:.3e}, c_min_ok 不一致={va['exec_vs_env_cmin_mismatch']}")
    print(f" solve_coord(pc=0) vs solve_sdma（480 拍）: max|ΔΣc|={va['solve_coord_pc0_vs_sdma_max_sumc_diff']:.3e}, "
          f"max|Δρ|={va['solve_coord_pc0_vs_sdma_max_rho_diff']:.3e}, 不一致拍数={va['solve_coord_pc0_vs_sdma_mismatch_steps']}")


def print_sweep(res):
    print("\n== 5) V2X 子设置扫描（4 seed×4 ep×30 step=480，repair_cmin=True，同一 solver）==")
    hdr = ("setting", "K", "M", "dmax", "shad", "alpha", "SDMA(e7)", "RSMA+*(e7)", "orig+(e7)",
           "gain*%", "pc均值", "pc众数", "pc>0拍%", "r0c中位@非0", "r0c中位@0.05", "cmin_ok")
    print(" | ".join(hdr))
    for r in res:
        sc = r["scenario"]; rs = r["rsma_star"]; sd = r["sdma"]; ro = r["rsma_orig"]
        mode_pc = max(rs["pc_counts"].items(), key=lambda kv: kv[1])[0]
        print(f"{r['name']} | {r['K']} | {r['M']} | {sc['d_max_m']:g} | {sc['shadow_std_db']:g} | "
              f"{sc['pathloss_alpha']:g} | {sd['sum_c_mean']/1e7:.4f} | {rs['sum_c_mean']/1e7:.4f} | "
              f"{ro['sum_c_mean']/1e7:.4f} | {r['gain_star_over_sdma_rel']*100:+.2f} | "
              f"{rs['pc_mean']:.3f} | {mode_pc} | {rs['pc_gt0_frac']*100:.1f} | "
              f"{rs['r0c_pos_median_Mbps']:.3f} | {rs['r0c_at_005_median_Mbps']:.3f} | {rs['c_min_ok']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["default", "sweep", "all"], default="all")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base_cfg = load_config()
    t0 = time.time()
    res = {}

    if args.mode in ("default", "all"):
        g0 = collect_g0(base_cfg, {"K": 8})
        print(f"[default] g0 steps={g0.shape}, time={time.time()-t0:.1f}s")
        p = make_env(base_cfg, {"K": 8}, 2000).p
        gam = gamma_stats(g0)
        r0s = r0c_stats(g0, p)
        print(f"[default] r0c stats done {time.time()-t0:.1f}s", flush=True)
        cur = pc_curve(g0, p)
        print(f"[default] pc curve done {time.time()-t0:.1f}s", flush=True)
        cs = curve_summary(cur)
        mg = marginal_at_zero(g0, p, cur)
        hc = homogeneous_counterfactual(g0, p)
        va = validate_exec(base_cfg, p, g0)
        res["gamma"] = gam
        res["r0c"] = r0s
        res["curve"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cur.items()}
        res["curve_summary"] = cs
        res["marginal"] = {k: v for k, v in mg.items() if k != "per_step"}
        res["marginal_per_step"] = mg["per_step"]
        res["homog"] = hc
        res["validate"] = va
        # 保存逐拍曲线供报告取代表步
        res["curve_per_step"] = {
            "raw": cur["raw"].tolist(), "exe": cur["exe"].tolist(),
            "r0c": cur["r0c"].tolist(), "ptx": cur["ptx"].tolist(),
            "rho": cur["rho"].tolist(), "priv": cur["priv"].tolist(), "comm": cur["comm"].tolist(),
        }
        print_default(res)
        print(f"[default] done {time.time()-t0:.1f}s")

    if args.mode in ("sweep", "all"):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        tasks = [(name, patch, base_cfg) for name, patch in SETTINGS]
        results = []
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one_setting, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                name = futs[fut]
                rr = fut.result()
                results.append(rr)
                print(f"[sweep] {name}: SDMA={rr['sdma']['sum_c_mean']/1e7:.4f}e7 "
                      f"RSMA+*={rr['rsma_star']['sum_c_mean']/1e7:.4f}e7 "
                      f"gain={rr['gain_star_over_sdma_rel']*100:+.2f}% "
                      f"({rr['time_s']:.1f}s)", flush=True)
        order = {n: i for i, (n, _) in enumerate(SETTINGS)}
        results.sort(key=lambda r: order[r["name"]])
        res["sweep"] = results
        print_sweep(results)
        print(f"[sweep] done {time.time()-t1:.1f}s")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f"[out] {args.out}")
    print(f"[total] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
