# -*- coding: utf-8 -*-
"""zhao_v2x_recal_main.py —— Stage 2：V2X 重校准主表（p0=0.04, c_min=1e7）。

用户拍板：ρ 用 Algorithm 1 为主线（多起点交替，坐标搜索为上界参照 RSMA+）；
NOMA 用经典功率域 NOMA-B（共享束 MRT 对准最强用户 + SIC + q 功率序）。

协议：4 评测 seed(2000–2003) × 4 episode × 30 step = 480 步；解析线在同一信道
状态序列上直接评估（编码保留率 ≥99.9%，第 N 批已验证；NOMA-B 的 q 功率序
无法在等功率动作空间编码，故全部解析线统一直接评估）；RSMA 线额外经
env.step 记录编码保留率作对照。

方案：
  PSCom-RSMA (Alg.1)   24 点 p_c × 5 个均匀 ρ_0 起点 × Alg-1 交替（主线）
  PSCom-RSMA+ (ref)    24 点 p_c × solve_coord 坐标搜索（上界参照）
  PSCom-NOMA-B         q ∈ {1.0,1.5,2.0} × 5 起点 × Alg-1 交替（a=0）
  PSCom-SDMA           5 起点 × Alg-1 交替（a=0，无 SIC 等功率）
  Non-semantic-RSMA    ρ=1 × 24 点 p_c
  Even                 p_c=0.31、a 均匀、ρ=0.9（奖励基准）
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import load_config                       # noqa: E402
from src.zhao_env import ZhaoSemanticEnv          # noqa: E402
from src.zhao import ZhaoParams                   # noqa: E402
from src.zhao_alg3 import alg1_rho                # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS  # noqa: E402
from zhao_bench import _encode_solver_action      # noqa: E402

OUT = os.path.join(CODE, "results", "zhao_v2x_recal")
os.makedirs(OUT, exist_ok=True)

P0, CMIN = 0.04, 1e7
SEEDS = [2000, 2001, 2002, 2003]
EPISODES, STEPS = 4, 30
STARTS = (1.0, 0.85, 0.7, 0.55, 0.45, 0.4, 0.35, 0.3, 0.25)  # Alg-1 均匀 ρ_0 起点（细档覆盖计算预算；粗档会漏掉档间最优——第 20 批调试）
Q_GRID = (1.0, 1.5, 2.0)                 # NOMA-B 功率序
N_OUTER = 3
SCHEMES = ["PSCom-RSMA (Alg.1)", "PSCom-RSMA+ (ref)", "PSCom-NOMA-B",
           "PSCom-SDMA", "Non-semantic-RSMA", "Even"]


# -------------------------------------------------- NOMA-B（经典共享束）
def noma_shared_beam_rates(params: ZhaoParams, g, p_k):
    K = len(g)
    order = np.argsort(-g)
    r = np.zeros(K)
    for rank in range(K):
        k = order[rank]
        if rank == 0:
            r[k] = params.B_hz * np.log2(1.0 + p_k[k] * g[k])
        else:
            intr_p = float(np.sum([p_k[order[i]] for i in range(rank)]))
            noise_eff = params.M / g[k]
            r[k] = params.B_hz * np.log2(1.0 + p_k[k] / (intr_p + noise_eff))
    return r


def nomad_powers(g, p_tx, q):
    K = len(g)
    rank = np.empty(K)
    order = np.argsort(-g)
    for i, k in enumerate(order):
        rank[k] = i
    w = q ** rank
    return p_tx * w / float(np.sum(w))


# -------------------------------------------------- 打包
def pack_rsma(params, g, rho, pc):
    sol = params._pack(g, rho, pc)
    if sol is None:
        return None
    sol["pc"] = pc
    sol["p_tx"] = float(sol["p_c"] + np.sum(sol["p_k"]))
    sol["p_comp"] = params.p0 * float(np.sum(params.load(rho)))
    return sol


def best_pc_pack(params, g, rho):
    best = None
    for pc in PC_FRAC_GRID_RSMAPLUS:
        cand = pack_rsma(params, g, rho, pc)
        if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
            best = cand
    return best


def pack_private(params, g, rho, mode, q=None):
    """NOMA-B / SDMA / NonSem：a=0，c=r/ρ。mode: 'noma_b' | 'sdma'。"""
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    if mode == "noma_b":
        p_k = nomad_powers(g, p_tx, q)
        r = noma_shared_beam_rates(params, g, p_k)
    else:
        p_k = np.full(len(g), p_tx / len(g))
        _, r, _ = params.rsma_rates(g, 0.0, p_k)
    c = r / np.asarray(rho)
    if not np.all(c >= params.c_min - 1e-6):
        return None
    return {"a": np.zeros(len(g)), "r_p": r, "rho": np.asarray(rho, dtype=float),
            "c": c, "sum_c": float(np.sum(c)), "p_comp": p_comp, "p_tx": p_tx,
            "q": q if mode == "noma_b" else None, "pc": None,
            "c_min_ok": True}


def alternation(params, g, rho0, mode, pc=None, q=None):
    """Alg-1 交替：pack(ρ) → alg1_rho(a, r_p, p_tx) → 新 ρ（预算档继承自 ρ_0）。"""
    K = len(g)
    rho = np.full(K, float(rho0))
    best = None
    for _ in range(N_OUTER):
        if mode == "rsma":
            cand = best_pc_pack(params, g, rho)
        else:
            cand = pack_private(params, g, rho, mode, q)
        if cand is None:
            break
        if best is None or cand["sum_c"] > best["sum_c"]:
            best = cand
        out = alg1_rho(cand["a"], cand["r_p"], cand["p_tx"], params=params)
        if out is None or out.get("D_k") is None:
            break
        feas = out.get("feasible")
        if feas is None:
            feas = bool(out.get("c_min_ok", False)) and bool(out.get("power_ok", False))
        if not feas:
            break
        rho_new = np.asarray(out["rho"], dtype=float)
        if np.allclose(rho_new, rho, atol=1e-6):
            break
        rho = rho_new
    return best


def solve_scheme(params, g, scheme):
    K = len(g)
    best = None
    if scheme == "PSCom-RSMA (Alg.1)":
        for s in STARTS:
            cand = alternation(params, g, s, "rsma")
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
    elif scheme == "PSCom-RSMA+ (ref)":
        # 用 solve_coord 坐标搜索（上界参照）
        for pc in PC_FRAC_GRID_RSMAPLUS:
            sol = params.solve_coord(g, rho_c=float(pc))
            if sol is not None:
                cand = dict(sol)
                cand["pc"] = pc
                cand["p_tx"] = float(sol["p_c"] + np.sum(sol["p_k"]))
                cand["p_comp"] = params.p0 * float(np.sum(params.load(sol["rho"])))
                if best is None or cand["sum_c"] > best["sum_c"]:
                    best = cand
    elif scheme == "PSCom-NOMA-B":
        for q in Q_GRID:
            for s in STARTS:
                cand = alternation(params, g, s, "noma_b", q=q)
                if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                    best = cand
    elif scheme == "PSCom-SDMA":
        for s in STARTS:
            cand = alternation(params, g, s, "sdma")
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
    elif scheme == "Non-semantic-RSMA":
        best = best_pc_pack(params, g, np.ones(K))
    elif scheme == "Even":
        rho = np.full(K, 0.9)
        p_comp = params.p0 * float(np.sum(params.load(rho)))
        p_tx = max(params.P_max - p_comp, 1e-9)
        p_c = 0.31 * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
        a = np.full(K, r_0c / K)
        c = params.semantic_rate(a, r_p, rho)
        best = {"a": a, "r_p": r_p, "rho": rho, "c": c,
                "sum_c": float(np.sum(c)), "p_comp": p_comp, "p_tx": p_tx,
                "pc": 0.31, "q": None, "c_min_ok": bool(np.all(c >= params.c_min - 1e-6))}
    return best


# -------------------------------------------------- 记录
def rec_row(seed, ep, t, scheme, sol, g, params):
    if sol is None:
        return {"seed": seed, "ep": ep, "t": t, "scheme": scheme,
                "sum_c": "", "c_min_ok": "", "power": "",
                "pc": "", "q": "", "share": "", "rho_uniq": "",
                "rho_minfrac": "", "bind_frac": "", "weak_rho": "",
                "weak_a_mbps": "", "weak_c_mbps": ""}
    rho = np.asarray(sol["rho"])
    c = np.asarray(sol["c"])
    wi = int(np.argmin(g))
    return {"seed": seed, "ep": ep, "t": t, "scheme": scheme,
            "sum_c": float(sol["sum_c"]), "c_min_ok": bool(sol["c_min_ok"]),
            "power": float(sol["p_comp"] + sol["p_tx"]),
            "pc": sol.get("pc", ""), "q": sol.get("q", ""),
            "share": sol["p_comp"] / params.P_max,
            "rho_uniq": len(np.unique(np.round(rho, 2))),
            "rho_minfrac": float(np.mean(rho <= 0.2501)),
            "bind_frac": float(np.mean(c <= 1.05 * params.c_min)),
            "weak_rho": float(rho[wi]),
            "weak_a_mbps": float(np.asarray(sol["a"])[wi]) / 1e6,
            "weak_c_mbps": float(c[wi]) / 1e6}


def main() -> int:
    cfg = load_config(os.path.join(CODE, "configs", "v2x_los.yaml"))
    rows, ret_rows = [], []
    for seed in SEEDS:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.p0 = P0
        env.p.c_min = CMIN
        params = env.p
        for ep in range(EPISODES):
            env.reset(K=8, speed_kmh=50.0)
            for t in range(STEPS):
                g = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                sols = {}
                for scheme in SCHEMES:
                    sol = solve_scheme(params, g, scheme)
                    sols[scheme] = sol
                    rows.append(rec_row(seed, ep, t, scheme, sol, g, params))
                # 驱动 env 前进（信道演化与动作无关）：编码 RSMA(Alg.1) 的解
                sol = sols["PSCom-RSMA (Alg.1)"]
                if sol is not None:
                    act = _encode_solver_action(
                        env, sol, rho_c=float(sol["pc"]) if sol["pc"] is not None else 0.5)
                    _, _, _, info = env.step(act)
                    ret_rows.append({"seed": seed, "ep": ep, "t": t,
                                     "direct": float(sol["sum_c"]),
                                     "env": float(info["sum_c"]),
                                     "retention": float(info["sum_c"]) / max(float(sol["sum_c"]), 1e-12)})
                else:
                    env.step(np.zeros(env.act_dim))
                if t % 10 == 0:
                    print(f"[main] seed {seed} ep {ep} t {t} "
                          f"RSMA {sols['PSCom-RSMA (Alg.1)']['sum_c']/1e6 if sols['PSCom-RSMA (Alg.1)'] else float('nan'):.1f}",
                          flush=True)
    # 落盘
    p_steps = os.path.join(OUT, "main_steps.csv")
    keys = list(rows[0].keys())
    with open(p_steps, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    p_ret = os.path.join(OUT, "retention.csv")
    with open(p_ret, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ret_rows[0].keys()))
        w.writeheader()
        w.writerows(ret_rows)
    # 汇总
    agg = {}
    for scheme in SCHEMES:
        ss = [float(r["sum_c"]) for r in rows
              if r["scheme"] == scheme and r["sum_c"] != ""]
        ok = [float(r["c_min_ok"]) for r in rows
              if r["scheme"] == scheme and r["c_min_ok"] != ""]
        seed_means = []
        for sd in SEEDS:
            sm = [float(r["sum_c"]) for r in rows
                  if r["scheme"] == scheme and r["seed"] == sd and r["sum_c"] != ""]
            if sm:
                seed_means.append(np.mean(sm))
        infeas = sum(1 for r in rows if r["scheme"] == scheme and r["sum_c"] == "")
        sh = [float(r["share"]) for r in rows
              if r["scheme"] == scheme and r["share"] != ""]
        ru = [float(r["rho_uniq"]) for r in rows
              if r["scheme"] == scheme and r["rho_uniq"] != ""]
        bd = [float(r["bind_frac"]) for r in rows
              if r["scheme"] == scheme and r["bind_frac"] != ""]
        agg[scheme] = {
            "mean_mbps": np.mean(ss) / 1e6 if ss else float("nan"),
            "step_std": np.std(ss, ddof=1) / 1e6 if len(ss) > 1 else float("nan"),
            "seed_std": np.std(seed_means, ddof=1) / 1e6 if len(seed_means) > 1 else float("nan"),
            "c_min_ok": np.mean(ok) if ok else float("nan"),
            "infeasible": infeas,
            "share_pct": 100 * np.mean(sh) if sh else float("nan"),
            "rho_uniq": np.mean(ru) if ru else float("nan"),
            "bind_frac": np.mean(bd) if bd else float("nan"),
        }
    p_agg = os.path.join(OUT, "main_summary.csv")
    with open(p_agg, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "mean_mbps", "step_std", "seed_std", "c_min_ok",
                    "infeasible_steps", "share_pct", "rho_uniq", "bind_frac"])
        for s in SCHEMES:
            a = agg[s]
            w.writerow([s, f"{a['mean_mbps']:.2f}", f"{a['step_std']:.2f}",
                        f"{a['seed_std']:.2f}", f"{a['c_min_ok']:.4f}",
                        a["infeasible"], f"{a['share_pct']:.1f}",
                        f"{a['rho_uniq']:.2f}", f"{a['bind_frac']:.2f}"])
    ret = [float(r["retention"]) for r in ret_rows]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# V2X 重校准主表（p0=0.04, c_min=1e7；480 步）\n\n")
        f.write("| 方案 | Σc (Mbps) | ±seed | c_min_ok | 不可行步 | 计算占比% | ρ唯一值 | QoS贴边 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for s in SCHEMES:
            a = agg[s]
            f.write(f"| {s} | {a['mean_mbps']:.1f} | {a['seed_std']:.1f} | "
                    f"{a['c_min_ok']:.3f} | {a['infeasible']} | {a['share_pct']:.1f} | "
                    f"{a['rho_uniq']:.1f} | {a['bind_frac']:.2f} |\n")
        if ret:
            f.write(f"\nRSMA(Alg.1) 编码保留率：均值 {np.mean(ret):.4f}、"
                    f"最小 {np.min(ret):.4f}（n={len(ret)}）\n")
    print("[main] done →", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
