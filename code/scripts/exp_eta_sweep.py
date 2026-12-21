# -*- coding: utf-8 -*-
"""exp_eta_sweep.py —— Sum-rate vs 计算功耗占比 η_max（对标 Zhao Fig.6 的 p0 扫描 / Fig.10）。

设计：
- η_max ∈ ETA_LIST = {0.1, 0.2, …, 0.9}（9 个等距点；p0 = η·Pmax/(K·f(ρmin))）
- 固定：P_max=1W，B=10MHz，s̄=50M，ρ_c=0.25，噪声 σ²=1（基线 -97 dBm）
- 曲线：RSMA κ=0.25 s̄=50M / SDMA κ=0.25 / RSMA κ=0 (v1) / SDMA κ=0 (v1) / NonSem(ρ=1, p_comp=0)
- 臂：(8,4) 过载 + (4,8) 轻载；24 seeds（3000–3023）
- Warm-start：每 seed 内 η 升序扫描；上一点的 (W*, ρ*) 作为下一 η 的额外起点（对称）
- B2 结构候选：SDMA 最优解计入 RSMA 候选
- NonSem：ρ≡1、p_comp=0 ⇒ 不随 η 变（Zhao Fig.6 同款"平线"判据）→ 每 (arm,seed) 只算一次
"""
from __future__ import annotations

import argparse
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
from scripts.exp_noise_sweep import _lineage, _nonsem  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_eta_sweep")
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)

ETA_LIST = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _worker_seed(task):
    K, M, seed = task
    cfg = load_config(CONFIG)
    cfg["scenario"]["n_antennas"] = int(M)
    f_min_base = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                                  P_max=1.0).load(np.array([0.25]))[0])
    p0_base = float(0.6 / (K * f_min_base))
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = ZhaoParams(p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN,
                       M=M, P_max=1.0)
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    out = {"seed": seed, "K": K, "M": M, "rsma": [], "sdma": [], "nonsem": None}

    for kappa, s_bar in [(0.25, 50e6), (0.0, 0.0)]:
        # ---------- SDMA（η 升序 + warm-start）----------
        sdma_vals = []
        prev_W = None
        prev_rho = None
        for eta in ETA_LIST:
            p0 = float(eta / (K * f_min_base))
            p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN,
                           M=M, P_max=1.0)
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(np.full(K, 0.25))))
            starts = [None, _rzf_priv(h, Ptx0)] + [
                _random_W(h, Ptx0, RAND_BASE + seed * 1000 + j) for j in range(2, 6)]
            best = None
            for W0 in starts:
                b = _lineage(h, np.full(K, 0.25), W0, "sdma", p, K, M, kappa, s_bar, 1.0)
                if b is not None and (best is None or b["value"] > best["value"]):
                    best = b
            if prev_W is not None:
                b = _lineage(h, prev_rho, prev_W, "sdma", p, K, M, kappa, s_bar, 1.0)
                if b is not None and (best is None or b["value"] > best["value"]):
                    best = b
            if best is not None:
                prev_W, prev_rho = best["W"], best["rho"]
            sdma_vals.append(best)
            out["sdma"].append({"kappa": kappa, "eta": eta,
                                "value": None if best is None else best["value"],
                                "pcf": None if best is None else best["pcf"]})

        # ---------- RSMA（η 升序 + warm-start + B2 结构候选）----------
        prev_W = None
        prev_rho = None
        for i, eta in enumerate(ETA_LIST):
            p0 = float(eta / (K * f_min_base))
            p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN,
                           M=M, P_max=1.0)
            starts = []
            for rc in PC_INITS:
                starts.append(zb.mrt_realized(g0, h, np.full(K, 0.25), rho_c=float(rc), params=p)["W"])
            for rc in PC_INITS:
                starts.append(_rzf_rsma_W0_k(g0, h, np.full(K, 0.25), float(rc), p)["W"])
            best = None
            for W0 in starts:
                b = _lineage(h, np.full(K, 0.25), W0, "rsma", p, K, M, kappa, s_bar, 1.0)
                if b is not None and (best is None or b["value"] > best["value"]):
                    best = b
            if prev_W is not None:
                b = _lineage(h, prev_rho, prev_W, "rsma", p, K, M, kappa, s_bar, 1.0)
                if b is not None and (best is None or b["value"] > best["value"]):
                    best = b
            sdb = sdma_vals[i]
            if sdb is not None and (best is None or sdb["value"] > best["value"]):
                best = sdb
            if best is not None:
                prev_W, prev_rho = best["W"], best["rho"]
            out["rsma"].append({"kappa": kappa, "eta": eta,
                                "value": None if best is None else best["value"],
                                "pcf": None if best is None else best["pcf"]})

    # ---------- NonSem：不随 η 变（p_comp=0）→ 只算一次 ----------
    p_ns = ZhaoParams(p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN,
                      M=M, P_max=1.0)
    out["nonsem"] = _nonsem(h, g0, K, M, p_ns, 1.0)

    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    arms = [(8, 4), (4, 8)]
    seeds = list(range(3000, 3024))
    if args.smoke:
        arms = [(8, 4)]
        seeds = [3000]
    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",")]

    tasks = [(K, M, s) for (K, M) in arms for s in seeds]
    print(f"[eta-sweep] {len(tasks)} workers (each: {len(ETA_LIST)} eta × 2 schemes + NS), "
          f"max_workers={args.workers}", flush=True)
    t0 = time.time()
    results = []
    if args.smoke:
        for t in tasks:
            r = _worker_seed(t)
            results.append(r)
            print("smoke done:", [(it["kappa"], it["eta"], round(it["value"], 1))
                                   for it in r["rsma"]], flush=True)
        sys.exit(0)

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_seed, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if done % 8 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] ({r['K']},{r['M']}) seed={r['seed']} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    results.sort(key=lambda r: (r["K"], r["M"], r["seed"]))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": {"ETA_LIST": ETA_LIST, "seeds": seeds, "arms": [list(a) for a in arms],
                       "P_max": 1.0, "kappas": [0.25, 0.0], "s_bar": 50e6,
                       "note": "eta (compute power share) sweep: p0=eta/(K f(rho_min)); warm-start both; B2 candidate; NonSem once (independent of eta)"},
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    print("\n===== 汇总（24-seed mean, Mbps）=====")
    for (K, M) in arms:
        for kap in [0.25, 0.0]:
            for sch in ["rsma", "sdma"]:
                line = f"({K},{M}) κ={kap} {sch}: "
                for eta in ETA_LIST:
                    vals = [it["value"] for r in results if r["K"] == K and r["M"] == M
                            for it in r[sch] if abs(it["kappa"] - kap) < 1e-9
                            and abs(it["eta"] - eta) < 1e-9 and it["value"] is not None]
                    line += f"{np.mean(vals):.0f} " if vals else "N/A "
                print(line)
        ns = [r["nonsem"] for r in results if r["K"] == K and r["M"] == M and r["nonsem"] is not None]
        print(f"({K},{M}) nonsem (η 无关，常数): {np.mean(ns):.1f}  [n={len(ns)}]")
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}", flush=True)
