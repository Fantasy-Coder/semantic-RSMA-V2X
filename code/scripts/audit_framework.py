# -*- coding: utf-8 -*-
"""audit_framework.py —— 唯一主线体检框架（Step 1：公式核对 + p_c=0.99 拆解）。

只做快筛诊断，不跑全量 24-seed。
输出：code/results/audit_framework/check1_summary.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
sys.path.insert(0, SCRIPTS)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_robust as zr  # noqa: E402
try:  # v2x_robust_csit_seed.py 已在 2026-12-20 清理中移除（其输入 rho_profiles 亦已删）。
    # 本脚本为一次性审计存档：结果 json 保留在 results/audit_framework/；如需重跑，
    # 先 `git checkout pre-cleanup-v4 -- code/scripts/v2x_robust_csit_seed.py code/results/zhao_v2x_recal`
    import v2x_robust_csit_seed as cs  # noqa: E402
except ImportError:
    class _ArchivedCS:
        def __getattr__(self, item):
            raise ImportError("v2x_robust_csit_seed.py removed in cleanup; restore via git checkout pre-cleanup-v4")
    cs = _ArchivedCS()  # type: ignore[assignment]


def check_formulas() -> dict:
    """1. 核对 ZhaoParams / optimal_a / semantic_rate / f(rho) 连续性与闭式一致性。"""
    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    # 连续性检验：f(rho) 在段边界左右极限差
    knots = list(p.C[1:-1])
    eps = 1e-9
    disc = {}
    for c in knots:
        f_l = float(p.load(np.array([c - eps]))[0])
        f_r = float(p.load(np.array([c + eps]))[0])
        disc[f"{c:.2f}"] = abs(f_l - f_r)

    # 闭式 optimal_a 与直接公式一致检验
    rng = np.random.default_rng(42)
    max_err_bps = 0.0
    max_cmin_viol = 0.0
    n_feas = 0
    for _ in range(50):
        rho = rng.uniform(p.rho_min, 1.0, size=8)
        r_p = rng.uniform(0.0, 2.0e7, size=8)
        r_0c = rng.uniform(5.0e7, 2.0e8)
        a = p.optimal_a(rho, r_p, r_0c)
        if a is None:
            continue
        n_feas += 1
        c_vec = p.semantic_rate(a, r_p, rho)
        # 比较 zhao_robust.py 用的等价闭式
        kb = int(np.argmax(1.0 / rho))
        a_lo = np.maximum(0.0, p.c_min * rho - r_p)
        sc_robust = float(((a_lo + r_p) / rho).sum() + (r_0c - a_lo.sum()) / rho[kb])
        max_err_bps = max(max_err_bps, abs(float(c_vec.sum()) - sc_robust))
        max_cmin_viol = max(max_cmin_viol, float(max(0.0, p.c_min - c_vec.min())))

    # 检验 f(rho) 范围与 K=8 下功耗占比
    rho_min_all = np.full(8, p.rho_min)
    rho_one_all = np.ones(8)
    pcomp_min = p.p0 * float(np.sum(p.load(rho_min_all)))
    pcomp_one = p.p0 * float(np.sum(p.load(rho_one_all)))

    # 对比手设 f(rho) 与 PG 推导版在断点的值
    f_manual = {f"{r:.2f}": float(p.load(np.array([r]))[0]) for r in [1.0, 0.70, 0.40, 0.25]}
    return {
        "knots_discontinuity": disc,
        "optimal_a_feasible_trials": n_feas,
        "optimal_a_vs_robust_max_err_bps": max_err_bps,
        "optimal_a_max_cmin_viol_bps": max_cmin_viol,
        "pcomp_all_rho1_W": pcomp_one,
        "pcomp_all_rhomin_W": pcomp_min,
        "ptx_remaining_at_rhomin_W": p.P_max - pcomp_min,
        "f_manual_knots": f_manual,
    }


def decompose_pc_grid(n_states: int = 12, sigma2: float = 0.25, c_grid=(0.40, 0.80, 0.95, 0.99, 1.00)) -> list[dict]:
    """2. 拆解固定 p_c 网格（含 0.99 与 1.00）的期望语义速率来源。"""
    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    states = cs.build_states()[:n_states]
    cm = p.c_min / 1e6
    rows = []
    for c in c_grid:
        agg = {
            "erg_sum_c": [], "mean_sum_c": [], "feas": [],
            "term_rp_over_rho": [], "term_alo_over_rho": [], "term_surplus_over_rhokb": [],
            "r0c_mbps": [], "sum_rp_mbps": [], "rho_kb": [], "p_tx_W": [],
            "p_c_actual": [], "infeas_surplus_neg": [],
        }
        for st in states:
            i = st["seed"] * 10 + st["local"]
            h_true = st["h"]
            g = st["gamma0"]
            rho = np.asarray(st["rho"]["rsma"], dtype=float)
            h_hat = np.sqrt(1.0 - sigma2) * h_true
            alpha_eff = float(np.sqrt(sigma2 / (1.0 - sigma2)))
            p_comp = p.p0 * float(np.sum(p.load(rho)))
            p_tx = max(p.P_max - p_comp, 1e-9)
            kb = int(np.argmax(1.0 / rho))

            o = zb.optimize(g, rho, rho_c=c, params=p, h=h_hat, seed=1000 + i,
                            n_restarts=4, n_iter=300, fixed_rho_c=True)
            W = o["W"]
            p_c_act = float(np.sum(np.abs(W[0]) ** 2)) / max(float(np.sum(np.abs(W) ** 2)), 1e-30)

            H_ev = zr.make_error_samples(h_hat, alpha_eff, 200, seed=7000 + i + 104729)
            vals, feas, rc_list, rp_list = [], [], [], []
            for h in H_ev:
                gh = np.sum(np.abs(h) ** 2, axis=1)
                ev = zb.evaluate_W(gh, h, W, rho, p)
                vals.append(ev["sum_c_mbps"])
                feas.append(bool(ev["feasible"]))
                rc_list.append(np.asarray(ev["r_c"]) / 1e6)
                rp_list.append(np.asarray(ev["r_p"]) / 1e6)
            rc_bar = np.mean(rc_list, axis=0)
            rp_bar = np.mean(rp_list, axis=0)
            r0c = float(rc_bar.min())
            a_lo = np.maximum(0.0, cm * rho - rp_bar)
            surplus = r0c - float(a_lo.sum())
            t_rp = float((rp_bar / rho).sum())
            t_alo = float((a_lo / rho).sum())
            t_sur = float(surplus / rho[kb])
            erg = t_rp + t_alo + t_sur

            agg["erg_sum_c"].append(erg)
            agg["mean_sum_c"].append(float(np.mean(vals)))
            agg["feas"].append(float(np.mean(feas)))
            agg["term_rp_over_rho"].append(t_rp)
            agg["term_alo_over_rho"].append(t_alo)
            agg["term_surplus_over_rhokb"].append(t_sur)
            agg["r0c_mbps"].append(r0c)
            agg["sum_rp_mbps"].append(float(rp_bar.sum()))
            agg["rho_kb"].append(float(rho[kb]))
            agg["p_tx_W"].append(p_tx)
            agg["p_c_actual"].append(p_c_act)
            agg["infeas_surplus_neg"].append(float(surplus < 0.0))

        erg_m = float(np.mean(agg["erg_sum_c"]))
        rows.append({
            "c": float(c),
            "n_states": n_states,
            "erg_sum_c": erg_m,
            "mean_sum_c": float(np.mean(agg["mean_sum_c"])),
            "feas_rate": float(np.mean(agg["feas"])),
            "term_rp_over_rho": float(np.mean(agg["term_rp_over_rho"])),
            "term_alo_over_rho": float(np.mean(agg["term_alo_over_rho"])),
            "term_surplus_over_rhokb": float(np.mean(agg["term_surplus_over_rhokb"])),
            "share_rp_pct": 100.0 * float(np.mean(agg["term_rp_over_rho"])) / max(erg_m, 1e-9),
            "share_alo_pct": 100.0 * float(np.mean(agg["term_alo_over_rho"])) / max(erg_m, 1e-9),
            "share_surplus_pct": 100.0 * float(np.mean(agg["term_surplus_over_rhokb"])) / max(erg_m, 1e-9),
            "r0c_mbps": float(np.mean(agg["r0c_mbps"])),
            "sum_rp_mbps": float(np.mean(agg["sum_rp_mbps"])),
            "rho_kb": float(np.mean(agg["rho_kb"])),
            "p_tx_W": float(np.mean(agg["p_tx_W"])),
            "p_c_actual": float(np.mean(agg["p_c_actual"])),
            "erg_infeas_frac": float(np.mean(agg["infeas_surplus_neg"])),
        })
    return rows


def main():
    t0 = time.time()
    out_dir = os.path.join(CODE, "results", "audit_framework")
    os.makedirs(out_dir, exist_ok=True)

    f_res = check_formulas()
    print("=== [1] FORMULA AUDIT ===")
    print(json.dumps(f_res, ensure_ascii=False, indent=2))

    print("\n=== [2] DECOMPOSE sigma2=0.25, fixed p_c (12 states) ===")
    d_res = decompose_pc_grid(n_states=12, sigma2=0.25)
    hdr = (f"{'c':>5} | {'erg':>6} | {'mean':>6} | {'feas':>5} | "
           f"{'rp/ρ':>6}({ '%':>3}) | {'alo/ρ':>5} | {'sur/ρkb':>7}({ '%':>3}) | "
           f"{'r0c':>5} | {'Σrp':>5} | {'ρkb':>4} | {'ptx':>4}")
    print(hdr)
    for r in d_res:
        print(f"{r['c']:5.2f} | {r['erg_sum_c']:6.1f} | {r['mean_sum_c']:6.1f} | {r['feas_rate']:5.2f} | "
              f"{r['term_rp_over_rho']:6.1f}({r['share_rp_pct']:3.0f}%) | {r['term_alo_over_rho']:5.1f} | "
              f"{r['term_surplus_over_rhokb']:7.1f}({r['share_surplus_pct']:3.0f}%) | "
              f"{r['r0c_mbps']:5.1f} | {r['sum_rp_mbps']:5.1f} | {r['rho_kb']:4.2f} | {r['p_tx_W']:4.2f}")

    summary = {"formula_audit": f_res, "pc_decomposition_sigma2_025": d_res, "elapsed_s": time.time() - t0}
    out_path = os.path.join(out_dir, "check1_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
