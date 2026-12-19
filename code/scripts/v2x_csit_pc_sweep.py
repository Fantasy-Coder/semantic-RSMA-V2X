# -*- coding: utf-8 -*-
"""v2x_csit_pc_sweep.py —— 不完美 CSIT 下的「事后最优 p_c」扫描（诊断实验）。

问题：主表同口径 CSIT 探针里，标称优化（把 h_est 当真值）得到的 p_c 只有
1.37%→4.55%（α=0→0.5），几乎不变。是 RSMA 的鲁棒性没用，还是探针没测对？

诊断：在 CSIT 误差下，**把 p_c 固定**在一系列值上（fixed_rho_c=True：固定
||w_0||²=rho_c·P_tx，只优化波束方向），仍用 h_est 设计、用 h_true 评估，
看「事后实现的 Σc」随 p_c 如何变化。

  - 若事后最优 p_c 明显大于标称优化的 4.55% → 标称优化（不知道有误差）不是
    鲁棒最优；文献的 CSIT 优势需要把误差放进目标（expected-rate/robust 设计）。
  - 若事后最优 p_c 也很小 → 在本设定下 CSIT 误差确实不激活公共流。

设置与 csit_main_setting.py 完全一致（p0=0.005, cmin=2e5, rho=主表 RSMA+ 的 rho,
逐用户误差, opt_seed 同主表），仅把 optimize 的 fixed_rho_c=True 并扫描 rho_c。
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

OUT = os.path.join(CODE, "results", "csit_pc_sweep")
os.makedirs(OUT, exist_ok=True)

N_STATES = 6
ALPHAS = [0.0, 0.2, 0.5]
PC_LIST = [0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7]


def perturb_per_user(h, alpha, rng):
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

    out = {}
    for alpha in ALPHAS:
        rng = np.random.RandomState(42 + int(alpha * 100))
        per_pc = {pc: {"sums": [], "oks": []} for pc in PC_LIST}

        for i in range(N_STATES):
            g = g_all[i]
            h_true = h_all[i]
            rho = np.asarray(rho_all[i], dtype=float)
            h_est = perturb_per_user(h_true, alpha, rng)
            opt_seed = int(1000 + seed_arr[i] * 100 + ep_arr[i] + 100000 * t_arr[i])

            for pc in PC_LIST:
                opt = zb.optimize(g, rho, rho_c=pc, params=p, h=h_est, seed=opt_seed,
                                  n_restarts=4, n_iter=300, fixed_rho_c=True)
                ev = zb.evaluate_W(g, h_true, opt["W"], rho, p)
                ok = bool(ev.get("c_min_ok", False)) and bool(ev.get("feasible", False))
                per_pc[pc]["sums"].append(float(ev["sum_c"]) / 1e6)
                per_pc[pc]["oks"].append(ok)

        rows = []
        print(f"\n=== alpha={alpha} ===")
        print(f"{'p_c':>6} {'n_valid':>7} {'Σc(all)':>9} {'Σc(valid)':>10}")
        for pc in PC_LIST:
            sums = per_pc[pc]["sums"]
            oks = per_pc[pc]["oks"]
            valid_sums = [s for s, o in zip(sums, oks) if o]
            rows.append({
                "pc": pc, "n_valid": int(sum(oks)), "n_total": N_STATES,
                "sum_c_all_mbps": float(np.mean(sums)),
                "sum_c_valid_mbps": float(np.mean(valid_sums)) if valid_sums else 0.0,
            })
            print(f"{pc:>6.2f} {int(sum(oks)):>4}/{N_STATES} {np.mean(sums):>9.1f} "
                  f"{(np.mean(valid_sums) if valid_sums else 0):>10.1f}")
        out[str(alpha)] = rows

    with open(os.path.join(OUT, "csit_pc_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[csit-pc-sweep] saved → {OUT}")


if __name__ == "__main__":
    main()
