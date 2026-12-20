# -*- coding: utf-8 -*-
"""fix_ns_phase.py —— 只重算 exp_phase_alg3_rho 的 NonSem 列（B1b 修复后）。

背景：NonSem 的优化问题与 η 无关（p_comp=0、同信道），但旧跑的起点生成器用了带 p0 的
`p`（η 依赖的 P_tx 缩放）→ (8,4) 臂 NS 随 η 漂 9%。本脚本按 rows.csv 逐行重建 env/信道，
用 p_ns 起点重算 NS（7 起点），更新 nonsem_* 列与 ratio_rsma_nonsem，重建 summary.json。
RSMA/SDMA 列不动（其求解与 NS 无耦合，确定性不变）。
"""
from __future__ import annotations

import copy
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k  # noqa: E402
from scripts.exp_phase_alg3_rho import (CONFIG, C_MIN, H_SEED_BASE, _summarize)  # noqa: E402

NS_SCA_KW = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                 cmin_margin_bps=200.0, solver_tol=1e-6)


def _recompute_ns(task):
    K, M, eta, seed = task
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min))            # 仅用于重建 env（g0 与 p0 无关）
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    # NonSem：rho≡1、p_comp=0（p_ns），7 起点（与 exp_phase 一致，但起点也用 p_ns）
    p_ns = ZhaoParams(p0=0.0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    rho_ns = np.ones(K)
    ns_cands, ns_meta = [], []
    for rc in PC_INITS:
        W0 = zb.mrt_realized(g0, h, rho_ns, rho_c=float(rc), params=p_ns)["W"]
        prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
        o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0, **NS_SCA_KW)
        ns_cands.append(o); ns_meta.append(("mrt", float(rc)))
    for rc in PC_INITS:
        W0 = _rzf_rsma_W0_k(g0, h, rho_ns, float(rc), p_ns)["W"]
        prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
        o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0, **NS_SCA_KW)
        ns_cands.append(o); ns_meta.append(("rzf", float(rc)))
    o_sd = zs.sdma_sca_solve(h, rho_ns, params=p_ns,
                             problem=zs.SDMASCAProblem(K, M, p.B_hz, 1.0), **NS_SCA_KW)
    W0_ns = np.vstack([np.zeros((1, M), dtype=complex), np.asarray(o_sd["W"]).copy()])
    prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
    o = zs.sca_solve(h, rho_ns, params=p_ns, problem=prob, W0=W0_ns, **NS_SCA_KW)
    ns_cands.append(o); ns_meta.append(("sdma", 0.0))

    nsb = None
    for x in ns_cands:
        if not x["feasible"]:
            continue
        if nsb is None or float(x["sum_c_mbps"]) > float(nsb["sum_c_mbps"]):
            nsb = x
    nsi = ns_cands.index(nsb) if nsb is not None else -1
    return {"K": K, "M": M, "eta": eta, "seed": seed,
            "nonsem_mbps": float(nsb["sum_c_mbps"]) if nsb else float("nan"),
            "nonsem_feas": bool(nsb is not None),
            "nonsem_conv": bool(nsb and nsb.get("converged")),
            "nonsem_best_kind": ns_meta[nsi][0] if nsi >= 0 else ""}


def main():
    rows_dir = os.path.join(CODE, "results", "exp_phase_alg3_rho")
    rows = list(csv.DictReader(open(os.path.join(rows_dir, "rows.csv"), encoding="utf-8-sig")))
    print(f"[fix-ns] {len(rows)} rows", flush=True)
    tasks = [(int(r["K"]), int(r["M"]), float(r["eta_max"]), int(r["seed"])) for r in rows]
    t0 = time.time()
    fixed = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_recompute_ns, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            fixed[(r["K"], r["M"], r["eta"], r["seed"])] = r
            if i % 48 == 0 or i == len(tasks):
                print(f"[fix-ns] {i}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    n_changed = 0
    for row in rows:
        key = (int(row["K"]), int(row["M"]), float(row["eta_max"]), int(row["seed"]))
        fr = fixed[key]
        old = float(row["nonsem_mbps"])
        if abs(old - fr["nonsem_mbps"]) > 1e-9:
            n_changed += 1
        row["nonsem_mbps"] = f"{fr['nonsem_mbps']:.12g}"
        row["nonsem_feas"] = "True" if fr["nonsem_feas"] else "False"
        row["nonsem_conv"] = "True" if fr["nonsem_conv"] else "False"
        row["nonsem_best_kind"] = fr["nonsem_best_kind"]
        row["ratio_rsma_nonsem"] = f"{float(row['rsma_mbps']) / max(fr['nonsem_mbps'], 1e-12):.12g}"
    with open(os.path.join(rows_dir, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[fix-ns] changed {n_changed}/{len(rows)} rows", flush=True)

    # 重建 summary.json（eta 网格从原文件取）
    old = json.load(open(os.path.join(rows_dir, "summary.json"), encoding="utf-8"))
    eta_list = old["config"]["eta_list"]
    cells = []
    for K in sorted({int(r["K"]) for r in rows}):
        for M in sorted({int(r["M"]) for r in rows if int(r["K"]) == K}):
            for eta in eta_list:
                g = [r for r in rows if int(r["K"]) == K and int(r["M"]) == M
                     and abs(float(r["eta_max"]) - eta) < 1e-12]
                if not g:
                    continue
                # bool 列在 DictReader 里是字符串 → 转回 bool 供 _summarize
                for r in g:
                    for k in ("rsma_feas", "sdma_feas", "nonsem_feas", "rsma_conv", "sdma_conv", "nonsem_conv", "rsma_rho_all_min", "sdma_rho_all_min"):
                        r[k] = (r[k] == "True")
                c = {"K": K, "M": M, "eta_max": eta, "p0": float(g[0]["p0"]), "n_seeds": len(g)}
                c.update(_summarize(g))
                cells.append(c)
    old["cells"] = cells
    old["config"]["note"] += "; B1b fixed: NonSem starts use p_ns (eta-independent), NS recomputed"
    old["ns_fix_elapsed_s"] = time.time() - t0
    with open(os.path.join(rows_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=2)
    for c in cells:
        print(f"K={c['K']} M={c['M']} eta={c['eta_max']:.2f}: NS={c['nonsem_mbps']['mean']:.1f} "
              f"conv={c['nonsem_conv_rate']:.2f} R/NS={c['ratio_rsma_nonsem_ratio_of_means']:.2f} "
              f"R/S={c['ratio_rsma_sdma']['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
