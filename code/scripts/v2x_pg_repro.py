# -*- coding: utf-8 -*-
"""v2x_pg_repro.py —— 复现 Zhao et al. 2024《A Joint Communication and Computation Design
for Semantic Wireless Communication with Probability Graph》（JCCPG）。

复现内容（对应原论文方程/图）：
  · 概率图压缩轮次 E_n 递归 (18)(19) 与比较负载分段线性 l(E) (20)
  · 通信时延 t1 (17)、计算时延 t2 (21)、通信能耗 e1 (22)、计算能耗 e2 (23)
  · 问题 (24)、最优发射功率闭式 (38)、Algorithm 1
  · 三个方案：JCCPG / Simplified JCCPG（只用第一轮比较）/ Traditional（E=0，不限 pmax）
  · 扫 M（Fig.8 / Fig.9）、B（Fig.10）、T（Fig.11）

原论文**未给出**的数值（q_n, R, σ², τ1, τ2）在 `PARAMS_ASSUMED` 中明确标注为"本复现假设"，
并在 `--sweep-assumption` 里做敏感性。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "v2x_pg_repro")

# ---------------------------------------------------------------- 参数
# 原论文 Table I 给出的：
PAPER_GIVEN = dict(
    M=100,               # total number of triples
    B=10e6,              # bandwidth Hz
    p_max=1.0,           # 30 dBm
    h=1e-9,              # path loss (channel gain)
    T=1e-3,              # total latency limit, s
    f=1e9,               # computation capacity, Hz (cycles/s)
)
# 原论文**未给**、本复现自定的（写进 docs）：
PARAMS_ASSUMED = dict(
    R=256.0,             # bits per entity/relation element (each triple has 3 elements)
    sigma2=3.981e-14,    # noise power: -174 dBm/Hz * 10 MHz (from ref [22]'s noise PSD)
    q=(0.20, 0.20, 0.10),  # round/cycle omission ratios q_1..q_N (N=3; paper gives no numbers)
    tau1=20.0,           # cycles per comparison (t2 = tau1*l(E)/f)
    tau2=1.0e-29,        # switched-capacitance-like coefficient (e2 = tau1*tau2*l(E)*f^2)
)


def e_rounds(q, M):
    """E_n 递归 (19): E1=M q1, E2=(M-E1) q2, ..."""
    q = np.asarray(q, float)
    out = []
    rem = float(M)
    for qi in q:
        e = rem * qi
        out.append(e)
        rem -= e
    return np.array(out)


def l_of_E(E, q, M):
    """比较负载 l(E) 分段线性 (20)，按 Fig.7 的每轮平均代价推：
    l(E) = E1/q1 + sum_{j=2}^{n-1} E_{j-1} E_j / q_j + (E - S_{n-1}) * E_{n-1}/q_n, E in (S_{n-1}, S_n].
    """
    Es = e_rounds(q, M)
    l = 0.0
    cum = 0.0
    prev = 1.0
    for En, qn in zip(Es, q):
        if E <= cum + En + 1e-12:
            return l + (E - cum) * prev / qn
        l += En * prev / qn
        cum += En
        prev = En
    return l


def energy_at(E, q, M, B, T, f, R, h, sigma2, p_max, tau1, tau2, p_limit=True):
    """给定 E：按 (38) 算 p（受 pmax 限），返回 dict（feasible 按 T 判）。"""
    l = l_of_E(E, q, M)
    t2 = tau1 * l / f
    if T - t2 <= 0:
        return {"E": E, "l": l, "t2": t2, "feasible": False, "reason": "t2>=T"}
    x = R * (3 * M - E) / (B * (T - t2))
    try:
        p_req = (2.0 ** x - 1.0) * sigma2 / h
    except OverflowError:
        p_req = np.inf
    if p_req <= p_max or not p_limit:
        p = p_req
        t1 = T - t2
    else:
        p = p_max
        t1 = R * (3 * M - E) / (B * np.log2(1 + p * h / sigma2))
    e1 = t1 * p
    e2 = tau1 * tau2 * l * f * f
    total = e1 + e2
    feasible = bool((t1 + t2) <= T * (1 + 1e-9))
    return {"E": int(E), "l": float(l), "t1": float(t1), "t2": float(t2), "p": float(p),
            "e1": float(e1), "e2": float(e2), "total": float(total), "feasible": feasible,
            "p_req": float(p_req)}


def solve_jccpg(M, B, T, f, R, h, sigma2, p_max, tau1, tau2, E_cap=None,
                feasible_only=True, p_limit=True):
    """Algorithm 1: for E=0:M（可选 E_cap 给 Simplified JCCPG）→ 取最小 total。"""
    best = None
    M = int(M)
    Emax = int(np.floor(float(np.sum(e_rounds(PARAMS["q"], M)))))   # 只考虑前 N 轮/周期可省的全部 E
    if E_cap is not None:
        Emax = min(Emax, int(E_cap))
    for E in range(0, Emax + 1):
        r = energy_at(E, q=PARAMS["q"], M=M, B=B, T=T, f=f, R=R, h=h, sigma2=sigma2,
                      p_max=p_max, tau1=tau1, tau2=tau2, p_limit=p_limit)
        if feasible_only and not r["feasible"]:
            continue
        if best is None or r["total"] < best["total"]:
            best = dict(r)
    return best


def solve_traditional(M, B, T, f, R, h, sigma2, p_max, tau1, tau2):
    """Traditional: E=0（不压缩），按同一时延要求算 p，不考虑 pmax 限。"""
    r = energy_at(0, q=PARAMS["q"], M=M, B=B, T=T, f=f, R=R, h=h, sigma2=sigma2,
                  p_max=p_max, tau1=tau1, tau2=tau2, p_limit=False)
    return r


PARAMS = dict(PAPER_GIVEN)
PARAMS.update(PARAMS_ASSUMED)
PARAMS["q"] = tuple(PARAMS_ASSUMED["q"])


def run_point(M=None, B=None, T=None, params=None):
    p = dict(PARAMS if params is None else params)
    if M is not None: p["M"] = int(M)
    if B is not None: p["B"] = float(B)
    if T is not None: p["T"] = float(T)
    E1 = e_rounds(p["q"], p["M"])[0]
    jc = solve_jccpg(p["M"], p["B"], p["T"], p["f"], p["R"], p["h"], p["sigma2"], p["p_max"],
                     p["tau1"], p["tau2"])
    sp = solve_jccpg(p["M"], p["B"], p["T"], p["f"], p["R"], p["h"], p["sigma2"], p["p_max"],
                     p["tau1"], p["tau2"], E_cap=int(np.floor(E1)))
    tr = solve_traditional(p["M"], p["B"], p["T"], p["f"], p["R"], p["h"], p["sigma2"],
                           p["p_max"], p["tau1"], p["tau2"])
    return {"JCCPG": jc, "Simplified": sp, "Traditional": tr}


def sweep(key, values, params=None):
    rows = []
    for v in values:
        r = run_point(**{key: float(v)}, params=params)
        rows.append({"value": float(v),
                     **{f"{name}_{k}": float(r[name][k]) for name in ("JCCPG", "Simplified", "Traditional")
                        for k in ("E", "p", "e1", "e2", "total", "t1", "t2", "l")}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2x_pg_repro")
    args = ap.parse_args()
    out = os.path.join(CODE, "results", args.tag)
    os.makedirs(out, exist_ok=True)

    # ---- 单点（Table I 默认）----
    base = run_point()
    print("=== Table-I 默认点 (M=100, B=10MHz, T=1ms, pmax=30dBm, h=1e-9, f=1GHz) ===")
    for name in ("JCCPG", "Simplified", "Traditional"):
        r = base[name]
        print(f"  {name:11s} E={r['E']:3.0f}  l={r['l']:9.1f}  p={r['p']:.4g} W  t1={r['t1']*1e3:.3f} ms  "
              f"t2={r['t2']*1e3:.3f} ms  e1={r['e1']:.3e}  e2={r['e2']:.3e}  total={r['total']:.3e}")

    # ---- 四个扫描（对应 Fig.8-11）----
    sM = sweep("M", [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    sB = sweep("B", [6e6, 8e6, 10e6, 12e6, 14e6, 16e6, 18e6, 20e6])
    sT = sweep("T", [1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 3e-2, 1e-1])
    lE = [{"E": int(E), "l": float(l_of_E(E, PARAMS["q"], 100))} for E in range(0, 36)]

    # ---- 假设敏感性（q / tau1 / tau2 原论文未给）----
    sens = []
    for qq in [(0.2, 0.2, 0.1), (0.3, 0.2, 0.1), (0.1, 0.2, 0.3), (0.15, 0.2, 0.25)]:
        for tt1 in [10.0, 20.0, 40.0]:
            for tt2 in [1e-29, 3e-29]:
                pr = dict(PARAMS); pr["q"] = qq; pr["tau1"] = tt1; pr["tau2"] = tt2
                r = run_point(params=pr)
                sens.append({"q": qq, "tau1": tt1, "tau2": tt2,
                             "JCCPG_E": r["JCCPG"]["E"], "JCCPG_total": r["JCCPG"]["total"],
                             "Simplified_total": r["Simplified"]["total"],
                             "Traditional_total": r["Traditional"]["total"]})
    res = {"paper_given": PAPER_GIVEN, "assumed": PARAMS_ASSUMED, "base": base,
           "sweep_M": sM, "sweep_B": sB, "sweep_T": sT, "lE_curve_M100": lE,
           "assumption_sensitivity": sens}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    # ---- 打印 ---- 
    print("\n=== Fig.8 analogue: total energy vs M (J) ===")
    print("   M   JCCPG     Simplified  Traditional   E*   p*(mW)")
    for r in sM:
        print(f"  {r['value']:3.0f}  {r['JCCPG_total']:.3e}  {r['Simplified_total']:.3e}  "
              f"{r['Traditional_total']:.3e}  {r['JCCPG_E']:3.0f}  {r['JCCPG_p']*1e3:.3f}")
    print("\n=== Fig.9 analogue: JCCPG e1 vs e2 (M=100) ===")
    print(f"  e1={base['JCCPG']['e1']:.3e}  e2={base['JCCPG']['e2']:.3e}  ratio e1/e2={base['JCCPG']['e1']/base['JCCPG']['e2']:.2f}")
    print("\n=== Fig.10 analogue: vs B ===")
    for r in sB:
        print(f"  B={r['value']/1e6:4.0f}MHz  JCCPG {r['JCCPG_total']:.3e}  Simpl {r['Simplified_total']:.3e}  Trad {r['Traditional_total']:.3e}  E* {r['JCCPG_E']:.0f}")
    print("\n=== Fig.11 analogue: vs T ===")
    for r in sT:
        print(f"  T={r['value']*1e3:6.1f}ms  JCCPG {r['JCCPG_total']:.3e}  Simpl {r['Simplified_total']:.3e}  Trad {r['Traditional_total']:.3e}  E* {r['JCCPG_E']:.0f}")
    print("\n=== l(E) (M=100, q=(0.2,0.2,0.1)) first 36 ===")
    print("  E:", " ".join(str(x["E"]) for x in lE[:8]), "...", " ".join(str(x["E"]) for x in lE[-6:]))
    print("  l:", " ".join(f"{x['l']:.0f}" for x in lE[:8]), "...", " ".join(f"{x['l']:.0f}" for x in lE[-6:]))


if __name__ == "__main__":
    main()
