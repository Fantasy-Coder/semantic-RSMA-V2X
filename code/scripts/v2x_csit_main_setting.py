# -*- coding: utf-8 -*-
"""v2x_csit_main_setting.py —— 不完美 CSIT 探针（主表 W-opt 口径，重做）。

背景：早先的 csit_rsma 探针用的是重校准参数(p0=0.04, cmin=1e7)、ρ=0.4、
W-opt 初值 rho_c=0.3，α=0 时 p_c 已是 48.9%——与主表 W-opt 的 1.75% 不可比；
且 α≥0.2 时仅 1/12 状态满足全部约束。本脚本在与主表**同一口径**下重做：

  - 参数：ZhaoParams() 默认（主表 W-opt 口径：p0=0.005, cmin=2e5）
  - ρ：主表 RSMA+ 的 ρ（cache["rho_rsmaplus"]，逐状态）
  - 初值：rho_c = 主表 RSMA+ 的 p_c（cache["pc_rsmaplus"]≈0.998）
  - 优化：zb.optimize(..., n_restarts=4, n_iter=300)，同主表的 opt_seed
  - CSIT 误差（逐用户）：h_est[k] = h[k] + n, n~CN(0, alpha^2 * mean(|h_k|^2)/2)
  - 用 h_est 设计 W，用 h_true 评估（evaluate_W）

问题：在完美 CSI 下 p_c≈1.75%（近 SDMA）；引入 CSIT 误差后 p_c 是否上升、
RSMA 是否仍优于 SDMA？
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import src.zhao_beam as zb  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402

OUT = os.path.join(CODE, "results", "csit_main_setting")
os.makedirs(OUT, exist_ok=True)

N_STATES = 12
ALPHAS = [0.0, 0.1, 0.2, 0.35, 0.5]


def perturb_per_user(h, alpha, rng):
    """逐用户 CSIT 误差：误差方差 ∝ 该用户信道功率。"""
    if alpha == 0.0:
        return h.copy()
    h_est = h.copy()
    K, M = h.shape
    for k in range(K):
        p = np.mean(np.abs(h[k]) ** 2)
        std = alpha * np.sqrt(p / 2)
        noise = (rng.randn(M) + 1j * rng.randn(M)) * std
        h_est[k] = h[k] + noise
    return h_est


def main():
    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    g_all = cache["gamma0"]
    h_all = cache["h"]
    rho_all = cache["rho_rsmaplus"]
    pc_all = cache["pc_rsmaplus"]
    seed_arr = cache["seed"]
    ep_arr = cache["episode"]
    t_arr = cache["t"]

    p = ZhaoParams()
    p.M = 4

    all_res = []
    print(f"{'alpha':>6} {'n_valid':>7} {'p_c_mean':>9} {'sum_c_mean':>11} "
          f"{'sum_c_std':>10} {'cmin_ok_rate':>11}")
    print("-" * 62)

    for alpha in ALPHAS:
        rng = np.random.RandomState(42 + int(alpha * 100))
        pcs, sums, oks = [], [], []
        n_valid = 0
        for i in range(N_STATES):
            g = g_all[i]
            h_true = h_all[i]
            rho = np.asarray(rho_all[i], dtype=float)
            rho_c = float(pc_all[i])
            h_est = perturb_per_user(h_true, alpha, rng)
            opt_seed = int(1000 + seed_arr[i] * 100 + ep_arr[i] + 100000 * t_arr[i])

            opt = zb.optimize(g, rho, rho_c=rho_c, params=p, h=h_est, seed=opt_seed,
                              n_restarts=4, n_iter=300)
            W = opt["W"]
            pc_frac = float(opt["p_c"] / max(opt["tx_power"], 1e-12))
            ev = zb.evaluate_W(g, h_true, W, rho, p)

            pcs.append(pc_frac)
            ok = bool(ev.get("c_min_ok", False)) and bool(ev.get("feasible", False))
            oks.append(ok)
            if ok:
                sums.append(float(ev["sum_c"]) / 1e6)
                n_valid += 1

        pc_mean = float(np.mean(pcs)) if pcs else 0.0
        sc_mean = float(np.mean(sums)) if sums else 0.0
        sc_std = float(np.std(sums)) if sums else 0.0
        ok_rate = float(np.mean(oks))
        print(f"{alpha:>6.2f} {n_valid:>4}/{N_STATES} {pc_mean:>9.4f} {sc_mean:>11.1f} "
              f"{sc_std:>10.1f} {ok_rate:>11.2f}")
        all_res.append({
            "alpha": alpha, "n_valid": n_valid, "n_total": N_STATES,
            "p_c_mean": pc_mean, "sum_c_mean_mbps": sc_mean, "sum_c_std_mbps": sc_std,
            "c_min_ok_rate": ok_rate,
            "p_c_per_state": pcs,
        })

    with open(os.path.join(OUT, "csit_main_setting.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n[csit-main] saved → {OUT}")


if __name__ == "__main__":
    main()
