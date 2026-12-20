# -*- coding: utf-8 -*-
"""exp_acc_threshold.py —— 修正版方案 A 的最小诊断：逐用户精度门槛 A(ρ_k,γ_k)≥A_min。

问题：v1 主线里 ρ 恒在全局下界 ρ_min=0.25（全员同值），语义层与多用户层解耦。
修法（审阅定稿）：加逐用户动态下界 ρ_k ≥ floor(γ_k; A_min)（A 由自有 DeepSC 实测面插值），
W 改变 γ_k ⇒ ρ_k 跟着抬——验证"ρ_k 是否随 γ_k 拉开"。

协议：与 v1 主线一致（f_PG、η=0.6、c_min=5e6、Alg1↔SCA E=4、SCA 600 轮、每起点新建 Problem），
仅两处改动：
  (i) Alg1 输出的 ρ 逐用户 clip 到 [max(ρ_min, floor(γ_k)), 1]（γ 用当轮 SCA 的 W 计算）；
  (ii) best 接受需 ρ 满足当轮 floor（round-0 的 ρ0=0.25 若低于 floor 则不入选）。
诊断输出：逐用户 γ_dB / floor / ρ_final 表、ρ 分布（是否拉开）、与 v1 主线的 sum_c 对照。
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
from src import zhao_acc as zacc  # noqa: E402
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS, _rzf_priv, _random_W  # noqa: E402
from scripts.exp_2x2_alg3_rho import _rzf_rsma_W0_k, SCA_KW, E_ROUNDS  # noqa: E402

CONFIG = "configs/v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220
RAND_BASE = 20261222
OUT = os.path.join(CODE, "results", "exp_acc_threshold")


def _run_lineage_floored(h, rho0, W0, scheme, p, K, M, acc_min):
    """带逐用户精度下界的 Alg1↔SCA 轨迹。返回 (best, stop, n_sca, diag)。"""
    rho = np.asarray(rho0, dtype=float).copy()
    W = W0
    best = None
    n_sca = 0
    stop = "max_rounds"
    diag = {"floors": None, "gamma_db": None, "n_viol": None, "rounds": []}
    for r in range(E_ROUNDS + 1):
        if scheme == "rsma":
            prob = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        else:
            prob = zs.SDMASCAProblem(K, M, p.B_hz, 1.0)
            o = zs.sdma_sca_solve(h, rho, params=p, problem=prob, W0=W, **SCA_KW)
        n_sca += 1
        val = float(o["sum_c_mbps"])
        feas = bool(o["feasible"])
        # ---- 逐用户精度下界（用当轮 W 的承载层 SINR）----
        r_p_arr = np.asarray(o["r_p"], dtype=float)
        a_arr = np.asarray(o["a"], dtype=float) if scheme == "rsma" else np.zeros(K)
        lo, n_viol, g_db = zacc.floors_for(h, o["W"], r_p_arr, a_arr, acc_min, rho_min=0.25)
        ok_floor = bool(np.all(rho >= lo - 1e-9))
        diag["rounds"].append({"round": r, "val": val, "lo": lo.tolist(),
                               "gamma_db": g_db.tolist(), "ok_floor": ok_floor})
        if feas and ok_floor and (best is None or val > best["value"]):
            best = {"value": val, "rho": rho.copy(), "conv": bool(o.get("converged")),
                    "n_iter": int(o.get("n_iter", 0)), "round": r,
                    "pcf": float(o.get("p_c", 0.0)) / max(float(o.get("tx_power", 1e-30)), 1e-30),
                    "W": np.asarray(o["W"]).copy(), "r_p": r_p_arr.copy()}
            diag["floors"] = lo.copy()
            diag["gamma_db"] = g_db.copy()
            diag["n_viol"] = int(n_viol)
        if r == E_ROUNDS:
            break
        # ---- Alg1 更新 + 逐用户下界 clip ----
        a_in = a_arr if scheme == "rsma" else np.zeros(K)
        alg1 = za.alg1_rho(a_in, r_p_arr, float(o["tx_power"]), params=p)
        if not alg1["feasible"]:
            # Alg1 的 (18a) 中点预算刃口在 v1 就存在（light 臂 ρ=0.25 常触发），只是 v1 的
            # round-0 已足够好未暴露。若当前 ρ 违反精度下界，直接抬到 floor 再跑一轮
            # （阈值的本意）；下界不绑定则保持 v1 行为（终止）。
            rho_lift = np.clip(rho, lo, 1.0)
            if not np.allclose(rho_lift, rho, atol=1e-6):
                rho = rho_lift
                if o.get("W") is not None:
                    W = np.asarray(o["W"], dtype=complex).copy()
                stop = "alg1_infeasible_lift"
                continue
            stop = "alg1_infeasible"
            break
        rho_new = np.clip(np.asarray(alg1["rho"], dtype=float), lo, 1.0)
        if np.allclose(rho_new, rho, atol=1e-6):
            stop = "rho_fixed"
            break
        rho = rho_new
        if o.get("W") is not None:
            W = np.asarray(o["W"], dtype=complex).copy()
    return best, stop, n_sca, diag


def _run_seed(task):
    K, M, eta, seed, acc_min = task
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
    for scheme in ("sdma", "rsma"):          # SDMA 先跑，供 RSMA 结构起点（B2，与 v1 协议一致）
        cands, metas = [], []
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
                b, stop, n, diag = _run_lineage_floored(h, rho0, W0, scheme, p, K, M, acc_min)
                if b is not None:
                    b = dict(b)
                    b.update({"kind": kind, "rho0": float(r0), "stop": stop, "n_sca": n,
                              "n_viol": diag["n_viol"] if diag["n_viol"] is not None else -1,
                              "floors": diag["floors"], "gamma_db": diag["gamma_db"]})
                cands.append(b)
                metas.append((kind, float(r0)))
        # B2 结构起点（与 v1 协议一致）：SDMA 最优解（w0=0）是 RSMA 可行点，保证逐 seed R≥S
        if scheme == "rsma" and out.get("sdma") is not None:
            sb = out["sdma"]
            cands.append({"value": sb["value"], "rho": np.asarray(sb["rho"]).copy(),
                          "conv": sb["conv"], "n_iter": sb["n_iter"], "round": 0,
                          "pcf": 0.0, "kind": "sdma-seed", "rho0": -1.0,
                          "stop": sb["stop"], "n_sca": sb["n_sca"], "n_viol": sb["n_viol"],
                          "floors": sb["floors"], "gamma_db": sb["gamma_db"],
                          "r_p": sb.get("r_p")})
        ok = [c for c in cands if c is not None]
        best = max(ok, key=lambda c: c["value"]) if ok else None
        out[scheme] = best
    return {"K": K, "M": M, "eta": eta, "seed": seed, "acc_min": acc_min,
            "rsma": out["rsma"], "sdma": out["sdma"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc-min", default="0.66,0.70")
    ap.add_argument("--seeds", default="3000,3001,3002,3003")
    ap.add_argument("--arms", default="8_4,4_8")
    ap.add_argument("--eta", type=float, default=0.6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    acc_list = [float(x) for x in args.acc_min.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = [tuple(int(v) for v in a.split("_")) for a in args.arms.split(",")]
    tasks = [(K, M, args.eta, s, am) for (K, M) in arms for am in acc_list for s in seeds]
    # v1 主线同 seed 对照
    v1rows = {}
    v1path = os.path.join(CODE, "results", "exp_phase_alg3_rho", "rows.csv")
    if os.path.exists(v1path):
        for r in csv.DictReader(open(v1path, encoding="utf-8-sig")):
            v1rows[(int(r["K"]), int(r["M"]), round(float(r["eta_max"]), 2), int(r["seed"]))] = r
    t0 = time.time()
    print(f"[acc-thr] {len(tasks)} tasks", flush=True)
    results = []
    for i, t in enumerate(tasks, 1):
        res = _run_seed(t)
        results.append(res)
        key = (res["K"], res["M"], round(res["eta"], 2), res["seed"])
        v1 = v1rows.get(key, {})
        for sch in ("rsma", "sdma"):
            b = res[sch]
            if b is None:
                print(f"[{i}/{len(tasks)}] ({res['K']},{res['M']}) A={res['acc_min']} s={res['seed']} {sch}: 无可行解", flush=True)
                continue
            rho = np.asarray(b["rho"])
            n_at_min = int(np.sum(rho <= 0.25 + 1e-9))
            n_viol = b.get("n_viol", -1)
            v1v = float(v1[f"{sch}_mbps"]) if v1 else float("nan")
            print(f"[{i}/{len(tasks)}] ({res['K']},{res['M']}) A={res['acc_min']} s={res['seed']} {sch}: "
                  f"sum={b['value']:.1f} (v1={v1v:.1f}, Δ={b['value']-v1v:+.1f}) "
                  f"ρ: min={rho.min():.3f} max={rho.max():.3f} 均值={rho.mean():.3f} 贴0.25={n_at_min}/{len(rho)} "
                  f"违例用户={n_viol} stop={b['stop']} round={b.get('round', -1)}", flush=True)
            # 每个 (arm, A_min) 的第一个 seed 打逐用户明细（含 QoS 上界 r_p/c_min 与冲突标记）
            if res["seed"] == seeds[0] and b.get("gamma_db") is not None:
                gd = np.asarray(b["gamma_db"]); fl = np.asarray(b["floors"])
                rp = np.asarray(b.get("r_p", np.full(res["K"], np.nan)))
                for k in range(res["K"]):
                    ceil_k = rp[k] / C_MIN if np.isfinite(rp[k]) else np.nan
                    conflict = (not np.isnan(ceil_k)) and fl[k] > ceil_k + 1e-9
                    print(f"    u{k}: γ={gd[k]:6.2f} dB  floor={fl[k]:.3f}  ρ={rho[k]:.3f}"
                          f"  ρ_ceil(QoS)={ceil_k:.3f}{'  ⟂冲突' if conflict else ''}", flush=True)
        if i % 4 == 0:
            print(f"  ... elapsed {time.time()-t0:.0f}s", flush=True)
    # 保存（W 为复数矩阵，不进 JSON）
    def _ser(b):
        if b is None:
            return None
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in b.items() if k != "W"}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"eta": args.eta, "acc_min": acc_list, "seeds": seeds, "arms": arms,
                              "note": "修正版方案A诊断：逐用户 A(rho_k,gamma_k)>=A_min 的动态下界"},
                   "elapsed_s": time.time() - t0,
                   "results": [{**{k: v for k, v in r.items() if k not in ("rsma", "sdma")},
                                "rsma": _ser(r["rsma"]), "sdma": _ser(r["sdma"])} for r in results]},
                  f, ensure_ascii=False, indent=2)
    # 逐用户明细
    with open(os.path.join(OUT, "per_user.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["K", "M", "eta", "seed", "acc_min", "scheme", "user",
                    "gamma_db", "floor", "rho_final"])
        for r in results:
            for sch in ("rsma", "sdma"):
                b = r[sch]
                if b is None:
                    continue
                fl = b.get("floors")
                gd = b.get("gamma_db")
                rho = np.asarray(b["rho"])
                for k in range(r["K"]):
                    w.writerow([r["K"], r["M"], r["eta"], r["seed"], r["acc_min"], sch, k,
                                f"{gd[k]:.2f}" if gd is not None else "",
                                f"{fl[k]:.3f}" if fl is not None else "",
                                f"{rho[k]:.3f}"])
    print(f"[acc-thr] DONE {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
