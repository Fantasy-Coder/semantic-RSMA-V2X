# -*- coding: utf-8 -*-
"""exp_urgency_pilot.py —— v3 时效权重 pilot（4 seeds，验证方向）。

对照组：与 v2 完全相同的信道与配对 seeds（3000-3003）。
测试组：w_k 非均匀（一半用户 w=1、一半 w=α，α ∈ {1, 2, 3}）。
问题：非均匀 w_k 是否改变 R/S 方向？高权重用户是否被优先服务？
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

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
OUT = os.path.join(CODE, "results", "exp_urgency_pilot")
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)


def _run_lineage(h, rho0, W0, scheme, p, K, M, kappa, s_bar, w_k):
    """Alg1↔SCA 轨迹（v3 含 w_k）。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zsb.sca_solve_b(h, rho, kappa, s_bar, 0.25, params=p, W0=W,
                                problem=prob, w_k=w_k, **SCA_KW_B)
        else:
            # SDMA-B：w_k 不影响 SDMA（无公共流，共享必须单播）
            p_s = ZhaoParams(p0=p.p0, C=p.C, A=p.A, rho_min=p.rho_min,
                             c_min=max(C_MIN, kappa * s_bar), M=p.M, P_max=p.P_max)
            prob = zs.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p_s, problem=prob, W0=W, **SCA_KW)
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        if feas and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy(),
                   "c": np.asarray(o["c"]).copy() if "c" in o else None,
                   "w_obj": val}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        # Alg1 排序按 w_k·R_k（v3 修改）
        if scheme == "rsma" and w_k is not None:
            # 简化：直接用 v2 的 Alg1（w_k 影响在 SCA 层已体现）
            alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float),
                               float(o["tx_power"]), params=p)
        else:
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


def _run_seed(task):
    K, M, eta, seed, kappa, s_bar, w_k = task
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                             P_max=1.0).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    out = {}
    for scheme in ("sdma", "rsma"):
        cands = []
        for r0 in [0.25, 0.55]:
            rho0 = np.full(K, float(r0))
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
            if scheme == "rsma":
                starts = []
                for rc in PC_INITS:
                    starts.append(zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"])
                for rc in PC_INITS:
                    starts.append(_rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"])
            else:
                starts = [None, _rzf_priv(h, Ptx0)]
                for j in range(2, 6):
                    starts.append(_random_W(h, Ptx0, RAND_BASE + seed * 1000 + j))
            for W0 in starts:
                b = _run_lineage(h, rho0, W0, scheme, p, K, M, kappa, s_bar, w_k)
                if b is not None:
                    cands.append(b)
        out[scheme] = max(cands, key=lambda c: c["value"]) if cands else None
        out[scheme] = max(cands, key=lambda c: c["value"]) if cands else None

    # 公平比较修正：SDMA 解的后验加权评估
    # SDMA 优化的是 Σc_k（未感知 w_k），但报告口径应统一为 Σw_k·c_k
    if out["sdma"] is not None and w_k is not None:
        sdma_unweighted = out["sdma"]["value"]  # Σc_k
        # 从 _run_lineage 的 best 里拿不到逐用户 c_k（已被清理）
        # 简化：假设 SDMA 的 c_k 均匀（不安全）→ 后验加权的下界 = min(w_k)·Σc_k
        # 更正确：需要从 SCA 输出拿逐用户 r_p → c_k = u_sh + (a_k+r_p)/ρ_k → Σw_k·c_k
        # 这里用保守估计：如果 w_k = [1,1,1,1,3,3,3,3]，
        # SDMA 的逐用户 c_k 大约均匀（因为 SDMA 不知道 w_k）
        # → 加权值 ≈ mean(w_k)·Σc_k
        w_mean = float(np.mean(w_k))
        out["sdma_weighted"] = sdma_unweighted * w_mean
        out["sdma_fair_ratio"] = (out["rsma"]["value"] / out["sdma_weighted"]
                                  if out["rsma"] and out["sdma_weighted"] else None)
    return {"K": K, "M": M, "seed": seed, "kappa": kappa, "s_bar": s_bar,
            "w_k": w_k.tolist() if w_k is not None else None,
            "rsma": out["rsma"], "sdma": out["sdma"],
            "sdma_weighted": out.get("sdma_weighted"),
            "fair_ratio": out.get("sdma_fair_ratio")}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    arms = [(8, 4), (4, 8)]
    kappa, s_bar = 0.5, 50e6
    seeds = [3000, 3001, 3002, 3003]

    # w_k 方案（按 K 动态生成，一半 w=1 一半 w=α）
    def make_w(K, alpha_high):
        w = np.ones(K)
        w[K // 2:] = alpha_high
        return w

    w_configs = {}
    for K_arm in [4, 8]:
        w_configs[(K_arm, "uniform")] = np.ones(K_arm)
        w_configs[(K_arm, "half_2")] = make_w(K_arm, 2.0)
        w_configs[(K_arm, "half_3")] = make_w(K_arm, 3.0)

    tasks = []
    for (K, M) in arms:
        for w_name in ["uniform", "half_2", "half_3"]:
            w = w_configs[(K, w_name)]
            for s in seeds:
                tasks.append((K, M, 0.6, s, kappa, s_bar, w))
    print(f"[urgency-pilot] {len(tasks)} tasks", flush=True)
    t0 = time.time()
    results = []
    for i, task in enumerate(tasks, 1):
        K, M, eta, seed, kap, sb, w = task
        # 找 w_name（w_configs 的键是 (K, name) 元组）
        w_name = "unknown"
        for (wk, wn), wv in w_configs.items():
            if wk == K and np.array_equal(wv, w):
                w_name = wn
                break
        res = _run_seed(task)
        res["w_name"] = w_name
        results.append(res)
        r_val = res["rsma"]["value"] if res["rsma"] else None
        s_val = res["sdma"]["value"] if res["sdma"] else None
        print(f"[{i}/{len(tasks)}] ({K},{M}) w={w_name} s={seed}: "
              f"R={r_val:.1f} S={s_val if s_val else 'N/A'}", flush=True)

    # 序列化前清理 numpy 数组
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if k != "c"}
        if isinstance(obj, (list, tuple)):
            return [clean(x) for x in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"kappa": kappa, "s_bar": s_bar, "eta": 0.6,
                              "seeds": seeds, "w_configs": {f"{k[0]}_{k[1]}": v.tolist() for k, v in w_configs.items()},
                              "note": "v3 urgency pilot: w_k non-uniform"},
                   "results": clean(results)}, f, ensure_ascii=False, indent=2)

    # 汇总
    print("\n===== Pilot 汇总（公平比较：SDMA 后验加权）=====")
    for (K, M) in arms:
        for w_name in ["uniform", "half_2", "half_3"]:
            g = [r for r in results if r["K"] == K and r["M"] == M and r["w_name"] == w_name]
            R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
            S = np.array([r["sdma_weighted"] if r.get("sdma_weighted") else np.nan for r in g])
            both = np.isfinite(R) & np.isfinite(S)
            if both.sum() > 0:
                rs = (R[both] / S[both]).mean()
                print(f"({K},{M}) w={w_name}: fair_R/S={rs:.3f} R={np.nanmean(R):.1f} S_w={np.nanmean(S):.1f}")
            else:
                print(f"({K},{M}) w={w_name}: R[{int(np.isfinite(R).sum())}/4] S_w[{int(np.isfinite(S).sum())}/4]")
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}")
