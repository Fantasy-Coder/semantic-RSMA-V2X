# -*- coding: utf-8 -*-
"""exp_kappa.py —— 方案 B-fixed 的 κ 扫描试点（B 变体：内容级共享，固定 D_c）。

κ=0 与 v1 逐位一致（sca_solve_b 直接转调 sca_solve）→ 用 rows.csv 的 v1 值做基线，
只跑 κ>0 的格。臂 (8,4)/(4,8)，η=0.6，4 seeds，κ×s̄ 网格试点。
输出：R/S（B 口径 sum_c 含 K·u_sh 常数项）、p_c、ρ 形态、预留/减免的实际效果。
"""
from __future__ import annotations

import argparse
import copy
import csv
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
from src import zhao_acc as zacc  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_kappa")
SCA_KW_B = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
                cmin_margin_bps=200.0, solver_tol=1e-6)


def _run_lineage_b(h, rho0, W0, scheme, p, K, M, kappa, s_bar, acc_min=None):
    """Alg1↔SCA-B 轨迹。acc_min 非空时叠加逐用户精度门槛（方案 A×B）。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    stop = "max_rounds"
    lo = None
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zsb.sca_solve_b(h, rho, kappa, s_bar, 0.25, params=p, W0=W,
                                problem=prob, **SCA_KW_B)
        else:
            # SDMA-B：共享内容必须经各用户自己的波束单播送达 → 每用户 c_k ≥ κ·s̄
            # （与 RSMA 的公共层预留对称；κ=0 时 = v1 SDMA）
            p_s = ZhaoParams(p0=p.p0, C=p.C, A=p.A, rho_min=p.rho_min,
                             c_min=max(C_MIN, kappa * s_bar), M=p.M)
            prob = zs.SDMASCAProblem(K, M, p_s.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p_s, problem=prob, W0=W, **SCA_KW)
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        # 方案 A 叠加：逐用户精度下界
        ok_floor = True
        if acc_min is not None and feas:
            r_p_arr = np.asarray(o["r_p"], dtype=float)
            a_arr = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
            lo, n_viol, g_db = zacc.floors_for(h, o["W"], r_p_arr, a_arr, acc_min, rho_min=0.25)
            ok_floor = bool(np.all(rho >= lo - 1e-9))
        if feas and ok_floor and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy(), "conv": bool(o.get("converged")),
                    "n_iter": int(o.get("n_iter", 0)), "round": r,
                    "pcf": float(o.get("p_c", 0.0)) / max(float(o.get("tx_power", 1e-30)), 1e-30),
                    "W": np.asarray(o["W"]).copy()}
        if r == E_ROUNDS:
            break
        a_in = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        # Alg1 预算按 B 口径平移：共享 codec 占 κ·f(ρ_c)，个人 codec 按 (1−κ) 折算
        p_alg = ZhaoParams(p0=p.p0 * (1.0 - kappa), C=p.C, A=p.A, rho_min=p.rho_min,
                           c_min=p.c_min, M=p.M)
        fc = float(p.load(np.array([0.25]))[0])
        tx_adj = float(o["tx_power"]) + p.p0 * kappa * fc
        alg1 = za.alg1_rho(a_in, np.asarray(o["r_p"], dtype=float), tx_adj, params=p_alg)
        if not alg1["feasible"]:
            if acc_min is not None and lo is not None:
                rho_lift = np.clip(rho, lo, 1.0)
                if not np.allclose(rho_lift, rho, atol=1e-6):
                    rho = rho_lift
                    if o.get("W") is not None:
                        W = np.asarray(o["W"], dtype=complex).copy()
                    stop = "alg1_lift"
                    continue
            stop = "alg1_infeasible"
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), p.rho_min, 1.0)
        if acc_min is not None and lo is not None:
            rho_new = np.clip(rho_new, lo, 1.0)
        if np.allclose(rho_new, rho, atol=1e-6):
            stop = "rho_fixed"
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best, stop


def _run_seed(task, acc_min=None):
    K, M, eta, seed, kappa, s_bar = task[:6]
    mode = task[6] if len(task) > 6 else "joint"
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["scenario"]["n_antennas"] = int(M)
    f_min = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M).load(np.array([0.25]))[0])
    p0 = float(eta / (K * f_min))
    p = ZhaoParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M)
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p = p
    env.reset(K, 50.0)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

    rho0_list = [0.25, 0.55]
    out = {}
    for scheme in ("sdma", "rsma"):
        # 两段式（方案 D）：多用户层按 v1 目标解 W（κ=0 求解），语义层结构事后施加（B 评估）
        solve_kappa = 0.0 if (mode == "twostage" and scheme == "rsma") else kappa
        cands = []
        for r0 in rho0_list:
            rho0 = np.full(K, float(r0))
            Ptx0 = p.P_max - p.p0 * float(np.sum(p.load(rho0)))
            if scheme == "rsma":
                starts = []
                for rc in PC_INITS:
                    starts.append(("mrt", zb.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"]))
                for rc in PC_INITS:
                    starts.append(("rzf", _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"]))
            else:
                starts = [("mrt", None), ("rzf", _rzf_priv(h, Ptx0))]
                for j in range(2, 6):
                    starts.append((f"rand{j}", _random_W(h, Ptx0, RAND_BASE + seed * 1000 + j)))
            for kind, W0 in starts:
                b, stop = _run_lineage_b(h, rho0, W0, scheme, p, K, M, solve_kappa, s_bar, acc_min=acc_min)
                if b is not None and mode == "twostage" and scheme == "rsma" and kappa > 0:
                    # 两段式：v1-W 事后按 B 口径重评估（共享预留/QoS 减免/计算共享全部施加）
                    evb = zsb.evaluate_rsma_b(h, b["W"], b["rho"], p, kappa, s_bar, 0.25)
                    if not evb["feasible"]:
                        b = None          # 两段式失败：v1 波束扛不住 B 的预留/需求
                    else:
                        b = {"value": float(evb["sum_c_mbps"]), "rho": np.asarray(b["rho"]).copy(),
                             "conv": b["conv"], "n_iter": b["n_iter"], "round": b["round"],
                             "pcf": float(evb["p_c"]) / max(float(evb["tx_power"]), 1e-30),
                             "W": b["W"]}
                if b is not None:
                    b["kind"] = kind; b["rho0"] = float(r0); b["stop"] = stop
                cands.append(b)
        if scheme == "rsma" and out.get("sdma") is not None and kappa == 0.0:
            cands.append({"value": out["sdma"]["value"], "rho": np.asarray(out["sdma"]["rho"]).copy(),
                          "conv": out["sdma"]["conv"], "n_iter": out["sdma"]["n_iter"],
                          "round": 0, "pcf": 0.0, "kind": "sdma-seed", "rho0": -1.0,
                          "stop": out["sdma"]["stop"]})
        ok = [c for c in cands if c is not None]
        out[scheme] = max(ok, key=lambda c: c["value"]) if ok else None
    return {"K": K, "M": M, "eta": eta, "seed": seed, "kappa": kappa, "s_bar": s_bar,
            "mode": mode, "rsma": out["rsma"], "sdma": out["sdma"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="0.5:200e6,0.5:100e6,0.25:200e6")
    ap.add_argument("--seeds", default="3000,3001,3002,3003")
    ap.add_argument("--arms", default="8_4,4_8")
    ap.add_argument("--eta", type=float, default=0.6)
    ap.add_argument("--verify-k0", action="store_true")
    ap.add_argument("--mode", default="joint", choices=["joint", "twostage"])
    ap.add_argument("--acc-min", type=float, default=None, help="叠加方案A的逐用户精度门槛 A_min")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()
    out_dir = os.path.join(CODE, "results", "exp_kappa" + args.out_tag)
    os.makedirs(out_dir, exist_ok=True)
    OUT = out_dir
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = [tuple(int(v) for v in a.split("_")) for a in args.arms.split(",")]
    grid = [(float(kv.split(":")[0]), float(kv.split(":")[1])) for kv in args.grid.split(",")]
    v1rows = {}
    v1path = os.path.join(CODE, "results", "exp_phase_alg3_rho", "rows.csv")
    if os.path.exists(v1path):
        for r in csv.DictReader(open(v1path, encoding="utf-8-sig")):
            v1rows[(int(r["K"]), int(r["M"]), round(float(r["eta_max"]), 2), int(r["seed"]))] = r
    tasks = []
    if args.verify_k0:
        tasks += [(K, M, args.eta, s, 0.0, 0.0, "joint") for (K, M) in arms for s in seeds]
    tasks += [(K, M, args.eta, s, kap, sb, args.mode) for (K, M) in arms for (kap, sb) in grid for s in seeds]
    t0 = time.time()
    print(f"[kappa] {len(tasks)} tasks", flush=True)
    results = []
    for i, t in enumerate(tasks, 1):
        res = _run_seed(t, acc_min=args.acc_min)
        results.append(res)
        key = (res["K"], res["M"], round(res["eta"], 2), res["seed"])
        v1 = v1rows.get(key, {})
        line = f"[{i}/{len(tasks)}] ({res['K']},{res['M']}) κ={res['kappa']:.2f} s̄={res['s_bar']/1e6:.0f}M s={res['seed']} [{res['mode'][:4]}]"
        for sch in ("rsma", "sdma"):
            b = res[sch]
            if b is None:
                line += f" {sch}=无可行解"
                continue
            v1v = float(v1[f"{sch}_mbps"]) if v1 else float("nan")
            rho = np.asarray(b["rho"])
            line += (f" {sch}={b['value']:.1f}(v1 {v1v:.1f},Δ{b['value']-v1v:+.1f})"
                     f" ρ{rho.mean():.3f} pcf{b['pcf']:.3f}")
        print(line, flush=True)
        if i % 4 == 0:
            print(f"  ... elapsed {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"eta": args.eta, "grid": grid, "seeds": seeds,
                              "arms": [list(a) for a in arms], "verify_k0": bool(args.verify_k0),
                              "mode": args.mode,
                              "note": "B-fixed: R_c0=kappa*s_bar*rho_c fixed; u_sh=kappa*s_bar; "
                                      "pcomp=p0[k*f(rho_c)+(1-k)*sum f(rho_k)]; kappa=0 == v1 bit-exact; "
                                      "twostage = v1-solved W then B-evaluated (joint-vs-two-stage ablation)"},
                   "elapsed_s": time.time() - t0,
                   "results": [dict(r, rsma=(None if r["rsma"] is None else {k: v for k, v in r["rsma"].items()
                                                                            if k not in ("rho", "W")}),
                                   sdma=(None if r["sdma"] is None else {k: v for k, v in r["sdma"].items()
                                                                          if k not in ("rho", "W")}),
                                   rsma_rho=(None if r["rsma"] is None else np.asarray(r["rsma"]["rho"]).tolist()))
                              for r in results]}, f, ensure_ascii=False, indent=2)
    print(f"[kappa] DONE {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
