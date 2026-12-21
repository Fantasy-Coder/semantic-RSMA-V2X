# -*- coding: utf-8 -*-
"""exp_pmax_dense.py —— P_max 9 点加密 + warm-start + 温和 κ=0.25（对齐 Zhao Fig.7 风格）。

Gemini 三条建议的落实：
1. P_max 加密：[20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5, 40] dBm = 9 等距点
2. 温和工作点：κ=0.25, s̄=50M（RSMA/SDMA 并驾齐驱不撕裂）
3. Warm-start：每 seed 内 P_max 升序扫描，上一点的 (W*, ρ*) 作为下一点的额外起点

4 条曲线：RSMA-κ=.25 / SDMA-κ=.25 / RSMA-κ=0 / SDMA-κ=0
臂：(8,4) 过载（主图）+ (4,8) 轻载（副图）
统计：24 seeds，只用全员 24/24 可行的 P_max 点（不可行点截断）
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from src import zhao_alg3 as za  # noqa: E402
from src import zhao_sca_b as zsb  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_pmax_dense")
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)

P_MAX_DBM = [20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5, 40]
P_MAX_LIN = [10 ** (db / 10) / 1000 for db in P_MAX_DBM]


def _lineage(h, rho, W0, scheme, p, K, M, kappa, s_bar):
    """单轮 Alg1↔SCA 轨迹（返回 value + W + rho 供 warm-start）。"""
    rho = np.asarray(rho, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zsb.sca_solve_b(h, rho, kappa, s_bar, 0.25, params=p, W0=W,
                                problem=prob, **SCA_KW_B)
        else:
            p_s = ZhaoParams(p0=p.p0, C=p.C, A=p.A, rho_min=p.rho_min,
                             c_min=max(C_MIN, kappa * s_bar), M=p.M, P_max=p.P_max)
            prob = zs.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p_s, problem=prob, W0=W, **SCA_KW)
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val, "W": np.asarray(o["W"]).copy(), "rho": rho.copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float),
                           float(o["tx_power"]), params=p)
        if not alg1["feasible"]:
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if np.allclose(rho_new, rho, atol=1e-6):
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best


def _worker_one_seed(task):
    """一个 seed：P_max 升序 9 点 + warm-start。返回该 seed 全部结果。"""
    seed, K, M, kappa, s_bar = task
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    # 先用基准 P_max 初始化 env 拿信道（信道不随 P_max 变）
    f_min_base = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                                  P_max=1.0).load(np.array([0.25]))[0])
    p0_base = float(0.6 / (K * f_min_base))
    p_base = ZhaoParams(p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p_base
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    scheme = "rsma"  # 先跑 RSMA；SDMA 在同一 worker 内独立跑（无 warm-start 因为不同问题）
    results = {"rsma": [], "sdma": []}

    # ---- RSMA（warm-start 跨 P_max 点）----
    prev_W, prev_rho = None, None
    for p_max_w, p_max_dbm in zip(P_MAX_LIN, P_MAX_DBM):
        f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                                 P_max=p_max_w).load(np.array([0.25]))[0])
        p0 = float(0.6 / (K * f_min)) * p_max_w
        p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w)
        # 起点列表：标准多起点 + warm-start
        rho_init = prev_rho if prev_rho is not None else np.full(K, 0.25)
        starts = []
        for rc in PC_INITS:
            starts.append(zb.mrt_realized(g0, h, np.full(K, 0.25), rho_c=float(rc), params=p)["W"])
        for rc in PC_INITS:
            starts.append(_rzf_rsma_W0_k(g0, h, np.full(K, 0.25), float(rc), p)["W"])
        if prev_W is not None:
            starts.append(prev_W)  # warm-start
        # 如果 rho_init 不是全 0.25，也用标准 rho0=0.25 跑一轮
        if prev_rho is not None and not np.allclose(prev_rho, 0.25):
            for rc in PC_INITS[:2]:
                starts.append(zb.mrt_realized(g0, h, np.full(K, 0.25), rho_c=float(rc), params=p)["W"])
        best = None
        for W0 in starts:
            b = _lineage(h, rho_init, W0, "rsma", p, K, M, kappa, s_bar)
            if b is not None and (best is None or b["value"] > best["value"]):
                best = b
        if best is not None:
            prev_W, prev_rho = best["W"], best["rho"]
        results["rsma"].append({
            "p_max_dbm": p_max_dbm, "p_max_w": p_max_w,
            "value": best["value"] if best else None,
        })

    # ---- SDMA（独立多起点，无 warm-start 因为问题结构不同）----
    for p_max_w, p_max_dbm in zip(P_MAX_LIN, P_MAX_DBM):
        f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                                 P_max=p_max_w).load(np.array([0.25]))[0])
        p0 = float(0.6 / (K * f_min)) * p_max_w
        p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=p_max_w)
        Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(np.full(K, 0.25))))
        starts = [None, _rzf_priv(h, Ptx0)]
        for j in range(2, 6):
            starts.append(_random_W(h, Ptx0, RAND_BASE + seed * 1000 + j))
        best = None
        for W0 in starts:
            b = _lineage(h, np.full(K, 0.25), W0, "sdma", p, K, M, kappa, s_bar)
            if b is not None and (best is None or b["value"] > best["value"]):
                best = b
        results["sdma"].append({
            "p_max_dbm": p_max_dbm, "p_max_w": p_max_w,
            "value": best["value"] if best else None,
        })

    return {"seed": seed, "K": K, "M": M, "kappa": kappa, "s_bar": s_bar,
            "rsma": results["rsma"], "sdma": results["sdma"]}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    arms = [(8, 4), (4, 8)]
    kappas_sbars = [(0.25, 50e6), (0.0, 0.0)]
    seeds = list(range(3000, 3024))

    # 任务 = (seed, K, M, kappa, s_bar)
    tasks = [(s, K, M, kap, sb)
             for (K, M) in arms
             for (kap, sb) in kappas_sbars
             for s in seeds]
    print(f"[pmax-dense] {len(tasks)} workers (each runs 9 P_max × 2 schemes)", flush=True)
    t0 = time.time()
    all_results = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_worker_one_seed, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            all_results.append(r)
            done += 1
            if done % 24 == 0 or done == len(tasks):
                # 打印一个样例
                sample = r["rsma"][4]  # P=30dBm（第5个点）
                print(f"  [{done}/{len(tasks)}] ({r['K']},{r['M']}) κ={r['kappa']} "
                      f"seed={r['seed']}: R@30dBm={sample['value']:.1f} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    all_results.sort(key=lambda r: (r["K"], r["M"], r["kappa"], r["seed"]))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": {"P_MAX_DBM": P_MAX_DBM, "P_MAX_LIN": P_MAX_LIN,
                       "kappas_sbars": [list(ks) for ks in kappas_sbars],
                       "seeds": seeds, "eta": 0.6,
                       "note": "P_max 9点加密+warm-start+温和κ=0.25"},
            "results": all_results,
        }, f, ensure_ascii=False, indent=2)

    # 汇总
    print("\n===== 汇总（24-seed mean）=====")
    for (K, M) in arms:
        for kap in [0.25, 0.0]:
            for sch in ["rsma", "sdma"]:
                g = [r for r in all_results if r["K"] == K and r["M"] == M
                     and r["kappa"] == kap]
                line = f"({K},{M}) κ={kap} {sch}: "
                for pm in P_MAX_DBM:
                    vals = []
                    for r in g:
                        point = [p for p in r[sch] if p["p_max_dbm"] == pm]
                        if point and point[0]["value"] is not None:
                            vals.append(point[0]["value"])
                    if vals:
                        line += f"{np.mean(vals):.0f} "
                    else:
                        line += "N/A "
                print(line)
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}")
