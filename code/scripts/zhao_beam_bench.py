# -*- coding: utf-8 -*-
"""zhao_beam_bench.py —— 在 K=8、4 个评测 seed 上比较 MRT 等功率 vs W 优化 vs rho 坐标搜索。

只新增本脚本 + `src/zhao_beam.py`；不改现有源码，不跑 DDPG 训练。

用法（在 code/ 目录下）：
    python scripts/zhao_beam_bench.py                 # 默认 K=8, seeds=2000..2003, 每 seed 4 个 episode 初态
    python scripts/zhao_beam_bench.py --no-rho-coord  # 只跑 a)/b)（更快）

评测协议（写入 results/<tag>/run_info.json）：
  * 4 个评测 seed = 2000..2003（与 zhao_bench.py / zhao_train.py 一致），K=8，车速 50 km/h。
  * 每个 seed 取前 `--episodes`（默认 4）个 episode 的 reset 初态（t=0）→ 共 16 个信道样本。
    同一样本上四个方法共用同一 γ0 和同一完整信道 h（h 由独立 RNG 按 h_seed 生成）。
  * 固定 rho 取现有 `ZhaoParams.solve_coord(γ0, rho_c=0.2)` 的 rho（旧 MRT 标量模型下
    当前最强的参照解）。a) / b) 用同一 rho 与同一套闭式最优 a（optimal_a）。
  * a) MRT 等功率：当前标量模型（`rsma_rates`，默认 interference_exact=True）+ rho_c=0.2；
        另报告旧"等增益最坏干扰"口径（interference_exact=False）作对照。
  * a') 真实 h 上的 MRT 等功率（w_k 对准 h_k，w_0 在 K 个对准候选中选 Σc 最大），
        代表实际可达到的 MRT 等功率基线（w_0 不可能同时对准所有用户）。
  * b) `zhao_beam.optimize(γ0, rho, rho_c=0.2, h=h)`：固定 rho，W 自由优化（式(29)）。
  * b-fix) 同上但 `fixed_rho_c=True`：固定 ||w_0||^2 = 0.2*P_tx，只优化方向，
        用于隔离"方向/干扰优化"与"公共/私有功率重分配"的贡献。
  * c) `zhao_beam.optimize_rho_coord(γ0, rho_init=rho, h=h)`：以 b) 为初值，
        逐用户网格搜索 rho，内层 warm-start W 优化；末次再用多起点 W 优化。
  * 另给"MRT 标量模型在 rho_final 下的 sum_c"作参考。

产物（results/<tag>/）：
  bench.csv             每个样本一行（sum_c 单位 bps；名字带 _bps；另有 _mbps 便于读）
  summary.csv           各方法均值/标准差/中位/可行率
  summary_by_seed.csv   4 个 seed 各自的均值
  paired_gains.csv     配对增益（%）
  sanity_mrt.csv        MRT 尺度/干扰项核对（关键：E|h_k^H w_i|²/(p_i γ0_k)=1/M）
  sanity_private_rates.csv  真实 h 的 MRT 私有速率 vs rsma_rates 两种口径
  run_info.json         协议、参数、环境
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402

H_SEED_BASE = 20261218


def _rho_str(rho) -> str:
    return ",".join(f"{float(x):g}" for x in np.asarray(rho).reshape(-1))


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ======================================================================
# 0. 尺度 / 干扰项核对
# ======================================================================
def run_sanity(g0, p, out_dir, n_draws=200, seed=424242):
    """核对 h 的尺度、MRT 期望信号、干扰项 1/M 以及 MRT 私有速率 vs rsma_rates。"""
    rng = np.random.default_rng(seed)
    K = g0.size
    cmin = p.c_min
    rho = np.full(K, p.rho_min)
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-9)
    p_k = np.full(K, P_tx / K)                 # 私有等功率，公共流关掉（只看干扰项）
    sub_cross = []        # |h_k^H u_i|² / gamma0_k  (i != k)
    sub_common = []       # |h_k^H u_j*|² / gamma0_k (k != j*)
    sub_desired = []      # |h_k^H u_k|² / gamma0_k
    sub_normerr = []
    rp_actual = []
    j_star = int(np.argmin(g0))                # 公共波束对准最弱用户

    for _ in range(n_draws):
        h = zb.make_channel(g0, rng=rng, M=int(p.M))
        hnorm2 = np.sum(np.abs(h) ** 2, axis=1)
        sub_normerr.append(float(np.max(np.abs(hnorm2 / g0 - 1.0))))
        u = h / np.linalg.norm(h, axis=1, keepdims=True)    # 单位 MRT 方向
        # 期望信号与交叉干扰比（除以 gamma0_k，即 p_i=1 时的归一化增益）
        G = np.abs(h.conj() @ u.T) ** 2                     # G[k,i] = |h_k^H u_i|²
        G_norm = G / g0[:, None]
        sub_desired.extend(np.diag(G_norm).tolist())
        for k in range(K):
            for i in range(K):
                if i == k:
                    continue
                sub_cross.append(float(G_norm[k, i]))
                if i == j_star:
                    sub_common.append(float(G_norm[k, i]))
        # 真实 h 上的 MRT 私有速率（w0=0，私有波束 w_i=sqrt(p_i) u_i）
        W = np.vstack([np.zeros((1, p.M), dtype=complex),
                       np.sqrt(p_k)[:, None] * u])
        ev = zb.evaluate_W(g0, h, W, rho, p)
        rp_actual.append(ev["r_p"])

    rp_actual = np.asarray(rp_actual)             # (n_draws, K)
    rp_mean = rp_actual.mean(axis=0)
    rp_exact = p.rsma_rates(g0, 0.0, p_k)[1]
    p_old = ZhaoParams(interference_exact=False)
    rp_old = p_old.rsma_rates(g0, 0.0, p_k)[1]
    rel_exact = np.abs(rp_mean - rp_exact) / np.maximum(rp_exact, 1e-9)
    rel_old = np.abs(rp_mean - rp_old) / np.maximum(rp_old, 1e-9)

    cross_mean = float(np.mean(sub_cross))
    cross_std = float(np.std(sub_cross, ddof=1))
    common_mean = float(np.mean(sub_common))
    common_std = float(np.std(sub_common, ddof=1))
    sanity_rows = [
        {"check": "h 的逐实现范数误差 max_k | ||h_k||^2/gamma0_k - 1 |",
         "value": float(np.max(sub_normerr)), "expected": 0.0, "n": n_draws,
         "note": "h_k=sqrt(gamma0_k)u_k/||u_k|| (u_k~CN(0,I_M))"},
        {"check": "MRT 期望信号 |h_k^H u_k|^2/gamma0_k (u_k=h_k/||h_k||)",
         "value": float(np.mean(sub_desired)), "expected": 1.0, "n": len(sub_desired),
         "note": "u_k 为单位功率 MRT 方向；p_k 倍后即 p_k*gamma0_k"},
        {"check": "非目标对交叉干扰 E|h_k^H u_i|^2/gamma0_k (i!=k)",
         "value": cross_mean, "expected": 1.0 / float(p.M), "n": len(sub_cross),
         "note": f"std={cross_std:.4f}; 旧等增益最坏假设=1.0；新 interference_exact=True 用 1/M"},
        {"check": "公共波束对准最弱用户 j* 时，非目标 k 的 E|h_k^H u_j*|^2/gamma0_k",
         "value": common_mean, "expected": 1.0 / float(p.M), "n": len(sub_common),
         "note": f"std={common_std:.4f}; 单个 w0 无法同时对所有 k 给 p_c*gamma0_k"},
        {"check": "MRT 私有速率：真实 h 均值 vs rsma_rates(interference_exact=True) 的平均相对误差",
         "value": float(np.mean(rel_exact)), "expected": 0.0, "n": n_draws,
         "note": "差异只来自有限样本的干扰实现涨落（期望干扰=p_i*gamma0_k/M）"},
        {"check": "MRT 私有速率：真实 h 均值 vs 旧最坏假设的的平均相对误差",
         "value": float(np.mean(rel_old)), "expected": None, "n": n_draws,
         "note": "旧假设把干扰写成 p_i*gamma0_k，明显低估"},
    ]
    _write_csv(os.path.join(out_dir, "sanity_mrt.csv"), sanity_rows)

    pr_rows = []
    for k in range(K):
        pr_rows.append({
            "k": k, "gamma0": float(g0[k]),
            "r_p_actual_mean_Mbps": float(rp_mean[k] / 1e6),
            "r_p_exact_model_Mbps": float(rp_exact[k] / 1e6),
            "r_p_old_worst_Mbps": float(rp_old[k] / 1e6),
            "rel_err_vs_exact": float(rel_exact[k]),
            "rel_err_vs_old_worst": float(rel_old[k]),
        })
    _write_csv(os.path.join(out_dir, "sanity_private_rates.csv"), pr_rows)

    print("\n[尺度/干扰核对]  n_draws=%d, 同一 gamma0 (seed 2000 ep0), M=%d" % (n_draws, p.M))
    print("  ||h_k||^2/gamma0_k 最大偏差 = %.3e" % float(np.max(sub_normerr)))
    print("  MRT 期望信号比 = %.6f (应=1)" % float(np.mean(sub_desired)))
    print("  非目标交叉干扰比 = %.4f ± %.4f (应=1/M=%.4f; 旧最坏假设=1)"
          % (cross_mean, cross_std, 1.0 / p.M))
    print("  公共波束非目标增益比 = %.4f ± %.4f (应≈1/M; 旧模型假设每个用户都得 p_c*gamma0_k)"
          % (common_mean, common_std))
    print("  MRT 私有速率平均相对误差: vs exact=%.3f, vs old-worst=%.3f"
          % (float(np.mean(rel_exact)), float(np.mean(rel_old))))
    for k in range(K):
        print("    k=%d gamma0=%9.3f actual=%8.3f Mbps exact=%8.3f old=%8.3f"
              % (k, g0[k], rp_mean[k] / 1e6, rp_exact[k] / 1e6, rp_old[k] / 1e6))
    return {"cross_mean": cross_mean, "cross_std": cross_std,
            "common_mean": common_mean, "norm_err": float(np.max(sub_normerr)),
            "rel_exact": float(np.mean(rel_exact)), "rel_old": float(np.mean(rel_old)),
            "M": int(p.M)}


# ======================================================================
# 1. 单样本评测
# ======================================================================
def evaluate_sample(g0, h, p, seed, ep, args):
    """在单个 (g0,h) 上跑 a)/b)/b-fix/c) 并返回一行 bench 记录。"""
    rho_c = args.rho_c
    # ---- 当前参照解：坐标搜索 rho（旧标量模型） ----
    sol_coord = p.solve_coord(g0, rho_c=rho_c)
    if sol_coord is None:
        rho = np.full(g0.size, p.rho_min)
        legacy_coord_sum = np.nan
    else:
        rho = np.asarray(sol_coord["rho"], dtype=float).copy()
        legacy_coord_sum = float(sol_coord["sum_c"])
    if args.rho_from == "solve":
        sol_a1 = p.solve(g0, rho_c=rho_c)
        rho = np.asarray(sol_a1["rho"], dtype=float).copy()

    # ---- a) 当前标量模型 MRT 等功率（新 exact / 旧 worst） ----
    leg = zb.mrt_legacy(g0, rho, rho_c=rho_c, params=p)
    p_old = ZhaoParams(interference_exact=False)
    leg_old = zb.mrt_legacy(g0, rho, rho_c=rho_c, params=p_old)
    # ---- a') 真实 h 上 MRT 等功率 ----
    real = zb.mrt_realized(g0, h, rho, rho_c=rho_c, params=p)

    opt_seed = int(1000 + seed * 100 + ep)
    n_rest = args.n_restarts
    n_iter = args.n_iter
    # ---- b) W 数值优化（同 rho） ----
    t0 = time.time()
    wopt = zb.optimize(g0, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                       n_restarts=n_rest, n_iter=n_iter)
    time_wopt = time.time() - t0
    # ---- b-fix) 固定公共功率占比，只优化方向 ----
    wfix = None
    time_fix = np.nan
    if not args.no_fixed_rhoc:
        t0 = time.time()
        wfix = zb.optimize(g0, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                           n_restarts=n_rest, n_iter=n_iter, fixed_rho_c=True)
        time_fix = time.time() - t0
    # ---- c) rho 坐标搜索 + W 优化 ----
    rco = None
    time_rco = np.nan
    if not args.no_rho_coord:
        t0 = time.time()
        rco = zb.optimize_rho_coord(
            g0, rho_init=rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
            grid=tuple(args.rho_grid), n_pass=args.rho_pass,
            n_restarts=n_rest, n_iter=n_iter, n_iter_coord=args.n_iter_coord,
            init_result=wopt, verbose=bool(args.verbose_coord))
        time_rco = time.time() - t0
        rho_final = np.asarray(rco["rho_final"], dtype=float)
        leg_final = zb.mrt_legacy(g0, rho_final, rho_c=rho_c, params=p)
    else:
        rho_final = rho
        leg_final = leg

    row = {
        "seed": int(seed), "episode": int(ep), "K": int(g0.size), "speed_kmh": float(args.speed),
        "rho_c": float(rho_c), "h_seed": int(H_SEED_BASE + seed * 100 + ep),
        "rho_from": args.rho_from,
        "rho_init": _rho_str(rho),
        "rho_final": _rho_str(rho_final),
        # a) 当前标量模型 MRT 等功率
        "sum_c_mrt_legacy_bps": leg["sum_c"],
        "sum_c_mrt_legacy_mbps": leg["sum_c"] / 1e6,
        "feasible_mrt_legacy": leg["feasible"],
        "c_min_ok_mrt_legacy": leg["c_min_ok"],
        "power_mrt_legacy_w": leg["power_used"],
        # a-old) 旧等增益最坏干扰口径
        "sum_c_mrt_legacy_worst_bps": leg_old["sum_c"],
        "sum_c_mrt_legacy_worst_mbps": leg_old["sum_c"] / 1e6,
        "feasible_mrt_legacy_worst": leg_old["feasible"],
        "c_min_ok_mrt_legacy_worst": leg_old["c_min_ok"],
        # a') 真实 h 上 MRT 等功率
        "sum_c_mrt_realized_bps": real["sum_c"],
        "sum_c_mrt_realized_mbps": real["sum_c"] / 1e6,
        "feasible_mrt_realized": real["feasible"],
        "c_min_ok_mrt_realized": real["c_min_ok"],
        "mrt_target": real.get("mrt_target"),
        # b) W 优化（同 rho）
        "sum_c_wopt_bps": wopt["sum_c"],
        "sum_c_wopt_mbps": wopt["sum_c"] / 1e6,
        "feasible_wopt": wopt["feasible"],
        "c_min_ok_wopt": wopt["c_min_ok"],
        "power_wopt_w": wopt["power_used"],
        "p_c_frac_wopt": wopt["p_c"] / max(wopt["tx_power"], 1e-12),
        "r0c_wopt_mbps": wopt["r_0c"] / 1e6,
        "min_c_wopt_mbps": wopt["c_min"] / 1e6,
        "repair_used_wopt": wopt["repair_used"],
        # b-fix) 固定 rho_c 只优化方向
        "sum_c_wopt_fixed_rhoc_bps": np.nan if wfix is None else wfix["sum_c"],
        "sum_c_wopt_fixed_rhoc_mbps": np.nan if wfix is None else wfix["sum_c"] / 1e6,
        "feasible_wopt_fixed_rhoc": np.nan if wfix is None else wfix["feasible"],
        "p_c_frac_wopt_fixed_rhoc": np.nan if wfix is None else wfix["p_c"] / max(wfix["tx_power"], 1e-12),
        # c) rho 坐标搜索 + W 优化
        "sum_c_rho_coord_wopt_bps": np.nan if rco is None else rco["sum_c"],
        "sum_c_rho_coord_wopt_mbps": np.nan if rco is None else rco["sum_c"] / 1e6,
        "feasible_rho_coord_wopt": np.nan if rco is None else rco["feasible"],
        "c_min_ok_rho_coord_wopt": np.nan if rco is None else rco["c_min_ok"],
        "power_rho_coord_wopt_w": np.nan if rco is None else rco["power_used"],
        "p_c_frac_rho_coord_wopt": np.nan if rco is None else rco["p_c"] / max(rco["tx_power"], 1e-12),
        "r0c_rho_coord_wopt_mbps": np.nan if rco is None else rco["r_0c"] / 1e6,
        "n_rho_changed": np.nan if rco is None else rco["n_rho_changed"],
        "sum_c_rho_init_wopt_bps": np.nan if rco is None else rco["sum_c_rho_init_wopt"],
        "sum_c_rho_coord_warm_bps": np.nan if rco is None else rco["sum_c_rho_coord_warm"],
        "sum_c_mrt_legacy_at_rho_final_bps": leg_final["sum_c"],
        "sum_c_mrt_legacy_at_rho_final_mbps": leg_final["sum_c"] / 1e6,
        "feasible_mrt_legacy_at_rho_final": leg_final["feasible"],
        "c_min_ok_mrt_legacy_at_rho_final": leg_final["c_min_ok"],
        # 旧 solve_coord（当前 rho 来源）的标量 sum_c，核对
        "sum_c_solve_coord_legacy_bps": legacy_coord_sum,
        # 配对增益
        "gain_wopt_vs_legacy_pct": (wopt["sum_c"] / leg["sum_c"] - 1.0) * 100.0,
        "gain_rho_vs_legacy_pct": (np.nan if rco is None else
                                   (rco["sum_c"] / leg["sum_c"] - 1.0) * 100.0),
        "gain_wopt_vs_realized_pct": (wopt["sum_c"] / real["sum_c"] - 1.0) * 100.0,
        "gain_fix_vs_legacy_pct": (np.nan if wfix is None else
                                   (wfix["sum_c"] / leg["sum_c"] - 1.0) * 100.0),
        "gain_rho_vs_wopt_pct": (np.nan if rco is None else
                                 (rco["sum_c"] / wopt["sum_c"] - 1.0) * 100.0),
        "time_wopt_s": time_wopt,
        "time_wopt_fixed_s": time_fix,
        "time_rho_coord_s": time_rco,
    }
    return row


# ======================================================================
# 2. 汇总
# ======================================================================
METHODS = [
    ("mrt_legacy", "MRT-legacy (current model, same rho, rho_c=0.2)", "sum_c_mrt_legacy_bps",
     "feasible_mrt_legacy", "c_min_ok_mrt_legacy"),
    ("mrt_legacy_worst", "MRT-legacy (old worst interference, same rho)", "sum_c_mrt_legacy_worst_bps",
     "feasible_mrt_legacy_worst", "c_min_ok_mrt_legacy_worst"),
    ("mrt_realized", "MRT-realized (full h, equal power, best w0 target)", "sum_c_mrt_realized_bps",
     "feasible_mrt_realized", "c_min_ok_mrt_realized"),
    ("wopt", "W-opt (same rho, free power split)", "sum_c_wopt_bps",
     "feasible_wopt", "c_min_ok_wopt"),
    ("wopt_fixed_rhoc", "W-opt (same rho, fixed ||w0||^2=0.2*Ptx)", "sum_c_wopt_fixed_rhoc_bps",
     "feasible_wopt_fixed_rhoc", None),
    ("rho_coord_wopt", "W-opt + rho coordinate search", "sum_c_rho_coord_wopt_bps",
     "feasible_rho_coord_wopt", "c_min_ok_rho_coord_wopt"),
    ("mrt_legacy_at_rho_final", "MRT-legacy at rho_final (reference)", "sum_c_mrt_legacy_at_rho_final_bps",
     "feasible_mrt_legacy_at_rho_final", "c_min_ok_mrt_legacy_at_rho_final"),
]


def summarise(rows, out_dir):
    summary = []
    for key, label, col, feas_col, cmin_col in METHODS:
        vals = np.array([r[col] for r in rows], dtype=float)
        ok = vals[np.isfinite(vals)]
        if ok.size == 0:
            continue
        # 可行率取对应列（若存在）；否则 nan
        feas = np.array([r.get(feas_col, np.nan) for r in rows], dtype=float)
        feas_ok = feas[~np.isnan(feas)] if feas.size else np.array([])
        cmin = (np.array([r.get(cmin_col, np.nan) for r in rows], dtype=float)
                if cmin_col is not None else np.array([]))
        cmin_ok = cmin[~np.isnan(cmin)] if cmin.size else np.array([])
        summary.append({
            "method": key, "label": label,
            "n": int(ok.size),
            "sum_c_mean_bps": float(np.mean(ok)),
            "sum_c_std_bps": float(np.std(ok, ddof=1)) if ok.size > 1 else 0.0,
            "sum_c_median_bps": float(np.median(ok)),
            "sum_c_min_bps": float(np.min(ok)),
            "sum_c_max_bps": float(np.max(ok)),
            "sum_c_mean_mbps": float(np.mean(ok) / 1e6),
            "sum_c_std_mbps": float(np.std(ok, ddof=1) / 1e6) if ok.size > 1 else 0.0,
            "feasible_rate": float(np.mean(feas_ok)) if feas_ok.size else np.nan,
            "c_min_ok_rate": float(np.mean(cmin_ok)) if cmin_ok.size else np.nan,
        })
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)

    # 按 seed
    by_seed = []
    seeds = sorted(set(int(r["seed"]) for r in rows))
    for sd in seeds:
        sub = [r for r in rows if int(r["seed"]) == sd]
        for key, label, col, feas_col, cmin_col in METHODS:
            vals = np.array([r[col] for r in sub], dtype=float)
            ok = vals[np.isfinite(vals)]
            if ok.size == 0:
                continue
            fv = np.array([r.get(feas_col, np.nan) for r in sub], dtype=float)
            fv = fv[np.isfinite(fv)]
            by_seed.append({"seed": sd, "method": key, "n": int(ok.size),
                            "sum_c_mean_bps": float(np.mean(ok)),
                            "sum_c_mean_mbps": float(np.mean(ok) / 1e6),
                            "sum_c_std_mbps": float(np.std(ok, ddof=1) / 1e6) if ok.size > 1 else 0.0,
                            "feasible_rate": float(np.mean(fv)) if fv.size else np.nan})
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # 配对增益
    def _pair(col_a, col_b):
        a = np.array([r[col_a] for r in rows], dtype=float)
        b = np.array([r[col_b] for r in rows], dtype=float)
        m = np.isfinite(a) & np.isfinite(b) & (b > 0)
        g = (a[m] / b[m] - 1.0) * 100.0
        return g

    gain_specs = [
        ("wopt_vs_mrt_legacy", "sum_c_wopt_bps", "sum_c_mrt_legacy_bps"),
        ("rho_coord_wopt_vs_mrt_legacy", "sum_c_rho_coord_wopt_bps", "sum_c_mrt_legacy_bps"),
        ("wopt_vs_mrt_realized", "sum_c_wopt_bps", "sum_c_mrt_realized_bps"),
        ("wopt_fixed_rhoc_vs_mrt_legacy", "sum_c_wopt_fixed_rhoc_bps", "sum_c_mrt_legacy_bps"),
        ("wopt_vs_wopt_fixed_rhoc", "sum_c_wopt_bps", "sum_c_wopt_fixed_rhoc_bps"),
        ("rho_coord_wopt_vs_wopt", "sum_c_rho_coord_wopt_bps", "sum_c_wopt_bps"),
    ]
    gains = []
    for name, ca, cb in gain_specs:
        g = _pair(ca, cb)
        if g.size == 0:
            continue
        gains.append({"comparison": name, "n": int(g.size),
                      "mean_pct": float(np.mean(g)), "std_pct": float(np.std(g, ddof=1)) if g.size > 1 else 0.0,
                      "median_pct": float(np.median(g)), "min_pct": float(np.min(g)),
                      "max_pct": float(np.max(g)),
                      "n_improved": int(np.sum(g > 0)), "n_degraded": int(np.sum(g < 0))})
    _write_csv(os.path.join(out_dir, "paired_gains.csv"), gains)
    return summary, by_seed, gains


def print_tables(rows, summary, by_seed, gains, sanity):
    seeds = sorted(set(int(r["seed"]) for r in rows))
    n_per_seed = {sd: sum(1 for r in rows if int(r["seed"]) == sd) for sd in seeds}
    print("\n" + "=" * 104)
    print(f"汇总（{len(rows)} 个信道样本：K={rows[0]['K']}，seeds={seeds}，"
          f"每 seed 样本数={list(n_per_seed.values())}；sum_c 单位 Mbps）")
    print("=" * 104)
    print(f"{'method':<58s} {'mean':>10s} {'std':>9s} {'median':>10s} {'min':>10s} {'max':>10s} {'feas':>6s}")
    print("-" * 104)
    for s in summary:
        print(f"{s['label']:<58s} {s['sum_c_mean_mbps']:10.2f} {s['sum_c_std_mbps']:9.2f} "
              f"{s['sum_c_median_bps'] / 1e6:10.2f} {s['sum_c_min_bps'] / 1e6:10.2f} "
              f"{s['sum_c_max_bps'] / 1e6:10.2f} {s['feasible_rate']:6.3f}")
    print("-" * 104)

    print("\n按 seed 的 sum_c 均值 (Mbps)：")
    print(f"{'seed':>6s} {'n':>3s} {'MRT-legacy':>11s} {'MRT-real':>10s} {'W-opt':>10s} "
          f"{'W-opt-fix':>10s} {'W-opt+rho':>10s}")
    for sd in seeds:
        sub = [r for r in rows if int(r["seed"]) == sd]
        def _m(col):
            v = np.array([r[col] for r in sub], dtype=float)
            v = v[np.isfinite(v)]
            return float(np.mean(v) / 1e6) if v.size else float("nan")
        print(f"{sd:6d} {len(sub):3d} {_m('sum_c_mrt_legacy_bps'):11.2f} {_m('sum_c_mrt_realized_bps'):10.2f} "
              f"{_m('sum_c_wopt_bps'):10.2f} {_m('sum_c_wopt_fixed_rhoc_bps'):10.2f} "
              f"{_m('sum_c_rho_coord_wopt_bps'):10.2f}")

    print("\n配对增益（逐样本 (new/old - 1)*100%）：")
    for g in gains:
        print(f"  {g['comparison']:<38s} mean={g['mean_pct']:+8.2f}%  median={g['median_pct']:+8.2f}%  "
              f"min={g['min_pct']:+8.2f}%  max={g['max_pct']:+8.2f}%  improved={g['n_improved']}/{g['n']}")

    print("\n结论（数据驱动，直接由上面数字得到）：")
    d = {g["comparison"]: g for g in gains}
    if "wopt_vs_mrt_legacy" in d:
        g = d["wopt_vs_mrt_legacy"]
        print(f"  · 固定同一 rho，W 优化相对当前 MRT 标量模型：{g['mean_pct']:+.1f}% "
              f"（中位 {g['median_pct']:+.1f}%，{g['n_improved']}/{g['n']} 个样本提升）。")
    if "wopt_fixed_rhoc_vs_mrt_legacy" in d:
        g = d["wopt_fixed_rhoc_vs_mrt_legacy"]
        print(f"  · 即便固定公共功率占比 rho_c=0.2 只优化方向：{g['mean_pct']:+.1f}% "
              f"（中位 {g['median_pct']:+.1f}%），说明提升不只来自功率重分配。")
    if "wopt_vs_wopt_fixed_rhoc" in d:
        g = d["wopt_vs_wopt_fixed_rhoc"]
        print(f"  · 自由分配公共/私有功率相对固定 rho_c=0.2：{g['mean_pct']:+.1f}% "
              f"（中位 {g['median_pct']:+.1f}%；自由解平均 p_c 占比见 bench.csv 的 p_c_frac_wopt）。")
    if "rho_coord_wopt_vs_wopt" in d:
        g = d["rho_coord_wopt_vs_wopt"]
        print(f"  · 在 W 优化基础上再做 rho 坐标搜索：{g['mean_pct']:+.1f}% "
              f"（中位 {g['median_pct']:+.1f}%，{g['n_improved']}/{g['n']} 个样本提升）。")
    if "wopt_vs_mrt_realized" in d:
        g = d["wopt_vs_mrt_realized"]
        print(f"  · 相对真实 h 上可实现的 MRT 等功率：{g['mean_pct']:+.1f}% "
              f"（中位 {g['median_pct']:+.1f}%）。")
    print(f"  · 尺度核对：非目标交叉干扰比 = {sanity['cross_mean']:.4f} ± {sanity['cross_std']:.4f} "
          f"（理论 1/M={1.0 / sanity.get('M', 4):.3f}）；真实 h 的 MRT 私有速率相对 exact 模型平均误差 "
          f"{sanity['rel_exact']:.3f}，相对旧最坏假设 {sanity['rel_old']:.3f}。")


# ======================================================================
# 3. main
# ======================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Zhao 2025 §III-B W/功率优化 vs MRT 基准（K=8, 4 eval seeds）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4, help="评测 seed 个数（默认 2000..2003）")
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=4, help="每个 seed 取前多少个 episode 的 reset 初态")
    ap.add_argument("--rho-c", type=float, default=0.2)
    ap.add_argument("--rho-from", choices=["solve_coord", "solve"], default="solve_coord",
                    help="固定 rho 的来源（默认 solve_coord）")
    ap.add_argument("--n-restarts", type=int, default=8)
    ap.add_argument("--n-iter", type=int, default=600)
    ap.add_argument("--n-iter-coord", type=int, default=250)
    ap.add_argument("--rho-pass", type=int, default=1)
    ap.add_argument("--rho-grid", type=float, nargs="+",
                    default=[1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25])
    ap.add_argument("--no-rho-coord", action="store_true")
    ap.add_argument("--no-fixed-rhoc", action="store_true")
    ap.add_argument("--sanity-draws", type=int, default=200)
    ap.add_argument("--tag", default="zhao_beam_K8")
    ap.add_argument("--verbose-coord", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    cfg = load_config()
    p = ZhaoParams()
    seeds = [args.seed_base + i for i in range(args.seeds)]
    print(f"[zhao_beam_bench] K={args.K} speed={args.speed}km/h seeds={seeds} episodes={args.episodes} "
          f"rho_c={args.rho_c} rho_from={args.rho_from} n_restarts={args.n_restarts} n_iter={args.n_iter}")
    print(f"[zhao_beam_bench] params: M={p.M} interference_exact={p.interference_exact} "
          f"p0={p.p0} rho_min={p.rho_min} c_min={p.c_min} B_hz={p.B_hz} P_max={p.P_max}")

    # ---- sanity（用 seed 2000 的第一个初态） ----
    env0 = ZhaoSemanticEnv(cfg, seed=seeds[0])
    env0.reset(args.K, args.speed)
    g0_sanity = np.maximum(env0.channel.snr_linear(1.0), 1e-12)
    sanity = run_sanity(g0_sanity, p, out_dir, n_draws=args.sanity_draws)
    del env0

    rows = []
    t_loop = time.time()
    for si, seed in enumerate(seeds):
        env = ZhaoSemanticEnv(cfg, seed=seed)
        for ep in range(args.episodes):
            env.reset(args.K, args.speed)
            g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
            h = zb.make_channel(g0, seed=H_SEED_BASE + seed * 100 + ep, M=int(p.M))
            t0 = time.time()
            row = evaluate_sample(g0, h, p, seed, ep, args)
            dt = time.time() - t0
            rows.append(row)
            print(f"[{len(rows):2d}/{len(seeds) * args.episodes}] seed={seed} ep={ep} "
                  f"legacy={row['sum_c_mrt_legacy_bps'] / 1e6:7.2f} "
                  f"real={row['sum_c_mrt_realized_bps'] / 1e6:7.2f} "
                  f"Wopt={row['sum_c_wopt_bps'] / 1e6:7.2f} "
                  f"Wopt-fix={row['sum_c_wopt_fixed_rhoc_bps'] / 1e6:7.2f} "
                  f"rho+W={row['sum_c_rho_coord_wopt_bps'] / 1e6:7.2f} Mbps "
                  f"({dt:.1f}s)", flush=True)

    bench_path = os.path.join(out_dir, "bench.csv")
    _write_csv(bench_path, rows)
    summary, by_seed, gains = summarise(rows, out_dir)
    print_tables(rows, summary, by_seed, gains, sanity)

    run_info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "elapsed_s": float(time.time() - t_start),
        "args": vars(args),
        "seeds": seeds,
        "K": args.K,
        "h_seed_base": H_SEED_BASE,
        "channel_model": "h_k = sqrt(gamma0_k) * u_k/||u_k||, u_k ~ CN(0,I_M), M=%d" % p.M,
        "params": {"B_hz": p.B_hz, "P_max": p.P_max, "p0": p.p0, "rho_min": p.rho_min,
                   "c_min": p.c_min, "C": list(p.C), "A": list(p.A),
                   "M": p.M, "interference_exact": bool(p.interference_exact),
                   "rho_c_min": p.rho_c_min, "rho_c_max": p.rho_c_max},
        "sanity": sanity,
        "paths": {"bench": bench_path, "summary": os.path.join(out_dir, "summary.csv"),
                  "summary_by_seed": os.path.join(out_dir, "summary_by_seed.csv"),
                  "paired_gains": os.path.join(out_dir, "paired_gains.csv")},
        "note": "sum_c 主列单位为 bps（与现有 zhao_bench 一致）；*_mbps 列为除以 1e6 便于阅读。"
                "a 在每种方法下都按 ZhaoParams.optimal_a 取闭式最优（同一 rho 先比 W，c) 再改 rho）。",
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)
    print(f"\n[zhao_beam_bench] 落盘 → {bench_path} 以及 summary.csv / summary_by_seed.csv / "
          f"paired_gains.csv / sanity_*.csv / run_info.json")
    print(f"[zhao_beam_bench] 总耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
