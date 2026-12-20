# -*- coding: utf-8 -*-
"""diagnose_pc_drivers.py —— 定位 p_c 被推到 0.99 的两个放大器：
  1) CSIT 误差强度 σ² ∈ {0.01, 0.03, 0.05, 0.10, 0.25}
  2) 目标口径：语义和速率 Σ(a_k+r_p,k)/ρ_k（带 1/ρ_min=4× 放大） vs 比特和速率 Σ(a_k+r_p,k)（无放大）

12 个状态（与 audit_framework 同批），每组固定 p_c ∈ {0.1,0.3,0.5,0.7,0.85,0.95,0.99}。
输出：code/results/audit_framework/pc_drivers.json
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


def main():
    t0 = time.time()
    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4
    cm = p.c_min / 1e6
    states = cs.build_states()[:8]  # 8 状态快筛，~30s
    sigma2_list = [0.01, 0.03, 0.05, 0.10, 0.25]
    c_grid = [0.10, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99]

    all_res = {}
    for s2 in sigma2_list:
        rows = []
        for c in c_grid:
            sem_vals, bit_vals, feas_vals, r0c_vals, srp_vals = [], [], [], [], []
            for st in states:
                i = st["seed"] * 10 + st["local"]
                h_true = st["h"]
                g = st["gamma0"]
                rho = np.asarray(st["rho"]["rsma"], dtype=float)
                h_hat = np.sqrt(1.0 - s2) * h_true
                alpha_eff = float(np.sqrt(s2 / (1.0 - s2)))
                kb = int(np.argmax(1.0 / rho))

                o = zb.optimize(g, rho, rho_c=c, params=p, h=h_hat, seed=1000 + i,
                                n_restarts=3, n_iter=250, fixed_rho_c=True)
                W = o["W"]
                H_ev = zr.make_error_samples(h_hat, alpha_eff, 100, seed=7000 + i + 104729)
                rc_list, rp_list, feas_list = [], [], []
                for h in H_ev:
                    gh = np.sum(np.abs(h) ** 2, axis=1)
                    ev = zb.evaluate_W(gh, h, W, rho, p)
                    feas_list.append(bool(ev["feasible"]))
                    rc_list.append(np.asarray(ev["r_c"]) / 1e6)
                    rp_list.append(np.asarray(ev["r_p"]) / 1e6)
                rc_bar = np.mean(rc_list, axis=0)
                rp_bar = np.mean(rp_list, axis=0)
                r0c = float(rc_bar.min())
                a_lo = np.maximum(0.0, cm * rho - rp_bar)
                surplus = r0c - float(a_lo.sum())
                sem_erg = float(((a_lo + rp_bar) / rho).sum() + surplus / rho[kb])
                # 比特和速率（无 1/ρ 放大）：Σ(a_k + r_p,k) = r_0^c + Σr_p
                bit_erg = float(r0c + rp_bar.sum())

                sem_vals.append(sem_erg)
                bit_vals.append(bit_erg)
                feas_vals.append(float(np.mean(feas_list)))
                r0c_vals.append(r0c)
                srp_vals.append(float(rp_bar.sum()))
            rows.append({
                "c": c,
                "sem_erg": float(np.mean(sem_vals)),
                "bit_erg": float(np.mean(bit_vals)),
                "feas": float(np.mean(feas_vals)),
                "r0c": float(np.mean(r0c_vals)),
                "sum_rp": float(np.mean(srp_vals)),
            })
        best_sem = max(rows, key=lambda r: r["sem_erg"])
        best_bit = max(rows, key=lambda r: r["bit_erg"])
        all_res[str(s2)] = {
            "rows": rows,
            "best_c_sem": best_sem["c"],
            "best_sem": best_sem["sem_erg"],
            "best_sem_feas": best_sem["feas"],
            "best_c_bit": best_bit["c"],
            "best_bit": best_bit["bit_erg"],
            "best_bit_feas": best_bit["feas"],
        }
        print(f"σ²={s2:4.2f} | sem best c={best_sem['c']:.2f} ({best_sem['sem_erg']:5.1f} Mbps, feas={best_sem['feas']:.2f}) "
              f"| bit best c={best_bit['c']:.2f} ({best_bit['bit_erg']:5.1f} Mbps, feas={best_bit['feas']:.2f})", flush=True)

    out_path = os.path.join(CODE, "results", "audit_framework", "pc_drivers.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f"Saved -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
