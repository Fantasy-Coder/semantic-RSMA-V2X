# -*- coding: utf-8 -*-
"""
zz_kappa_bound.py —— κ 决策的"有效律/无效律"边界探针
================================================================================
结论回顾
  · 三个保真度口径（固定 γ / 温和 KS / 完全 KS）下，κ 扫描都单调，
    κ=1 最优（见 results/sem_sse_probe/sem_sse_ks.csv）。
  · 原因定位：S-SE 分子 = min(N, r·B·(T−T_enc)/(β·κ))·ρ_snr·κ^γ·1[ok]
      κ<1 时 (1/κ) 与 κ^γ 恰好抵消（γ=1），且 T_enc(κ) 变大、p_comp 变高 → κ=1 严格占优。
    这条抵消律只在 γ=1 附近成立。

本探针回答
  "在什么条件下 κ 决策重新变成**有效律**（最优 κ < 1）？"
  两轴网格：
    · 业务负载 N0 ∈ {30, 60, 120, 240}（每时隙原始语义单元数，越大越难搬完）
    · 压缩失真指数 γ_hi ∈ {0.2, 0.5, 1.0, 1.5}（kappa_fidelity_exp）
  在 RSMA-Sem 下扫 κ ∈ {0.25,0.4,0.55,0.7,0.85,1.0}，记录
      s_se_norm、uok、sat 均值、κ*（该格最优点）。
输出：results/kappa_bound/kappa_bound.csv + 终端矩阵（行 γ_hi、列 N0）。
"""
from __future__ import annotations

import copy
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, TiltedEvenPolicy, load_config, results_dir
from src.baselines import _inv_kappa

SEEDS = (1000, 1234)
KAPPA_GRID = (0.25, 0.40, 0.55, 0.70, 0.85, 1.00)
N0_GRID = (30.0, 60.0, 120.0, 240.0)
GAMMA_GRID = (0.2, 0.5, 1.0, 1.5)
NSTEPS = 120
K = 8


def run(n0: float, gam: float, kappa: float):
    cfg = copy.deepcopy(load_config())
    cfg["resource"]["semantic_units_per_slot"] = float(n0)
    cfg["semantic"]["kappa_fidelity_exp"] = float(gam)
    acc = []
    for s in SEEDS:
        env = RSMAV2XEnv(cfg, seed=s)
        env.reset(K, 50.0)
        env.freeze(True)
        pol = TiltedEvenPolicy(rho_mid=0.50, kappa_mid=kappa)
        for _ in range(NSTEPS):
            a = pol.act(env._obs(), env)
            a[1:1 + K] = _inv_kappa(np.full(K, kappa), env.kappa_min, env.kappa_max)
            _, _, _, info = env.step(a, method=env.METHOD_RSMA_SEM)
            acc.append((float(info.s_se_net), float(np.mean(info.user_ok)),
                        float(np.mean(info.satisfaction)),
                        float(np.mean(info.delay_ms)),
                        float(np.mean(info.success_prob))))
            if env.t >= env.episode_len:
                env.reset(K, 50.0)
                env.freeze(True)
                pol.reset()
    a = np.array(acc)
    sse_cap = env.num_units * K / env.slot_s
    return {"n0": n0, "gamma": gam, "kappa": kappa,
            "sse_norm": float(a[:, 0].mean()) / sse_cap,
            "uok": float(a[:, 1].mean()), "sat": float(a[:, 2].mean()),
            "delay_ms": float(a[:, 3].mean()), "psuc": float(a[:, 4].mean())}


def main():
    rows = [run(n0, g, k) for g in GAMMA_GRID for n0 in N0_GRID for k in KAPPA_GRID]
    out = results_dir(load_config(), "kappa_bound")
    path = os.path.join(out, "kappa_bound.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("kappa* （该格 sse_norm 最优的 κ；=1.00 表示压缩无效）")
    print("gamma\\N0 " + "".join(f"{n0:>10.0f}" for n0 in N0_GRID))
    for g in GAMMA_GRID:
        cells = []
        for n0 in N0_GRID:
            sub = [r for r in rows if r["gamma"] == g and r["n0"] == n0]
            b = max(sub, key=lambda r: r["sse_norm"])
            cells.append(f"{b['kappa']:>10.2f}")
        print(f"{g:8.1f} " + "".join(cells))

    print("\nuok@κ=1.00 与 κ=0.40 对照（看压缩是否救回达标率）")
    print("gamma\\N0 " + "".join(f"{n0:>16.0f}" for n0 in N0_GRID))
    for g in GAMMA_GRID:
        cells = []
        for n0 in N0_GRID:
            r1 = next(r for r in rows if r["gamma"] == g and r["n0"] == n0 and r["kappa"] == 1.00)
            r4 = next(r for r in rows if r["gamma"] == g and r["n0"] == n0 and r["kappa"] == 0.40)
            cells.append(f"{r1['uok']:6.3f}/{r4['uok']:6.3f}  ")
        print(f"{g:8.1f} " + "".join(cells))
    print(f"→ {path}")


if __name__ == "__main__":
    main()
