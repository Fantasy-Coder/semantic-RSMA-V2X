# -*- coding: utf-8 -*-
"""
zz_ratio_persist.py —— Tilted-Even 的 S-SE 优势是"结构性"还是"撞运气"？
================================================================================
eval_main_K8 用 4 个信道 seed，Tilted-Even 的 S-SE 是 PPO 的 3.3 倍、reward
高 19%。4 个 seed 可能碰巧都不利。这里换 40 个独立信道，逐 seed 看：
   · reward 差（Tilted − PPO）的均值 / 标准差 / 胜率
   · S-SE 比值在多少个 seed 上 > 1
并记录 PPO 的 κ 均值、Tilted 的 κ 状况，检验"差异只在 κ 一维"。

若胜率接近 100%，说明 Tilted-Even 的优势是结构性的（w 倾斜 + 弱用户过门槛），
可以写进论文；否则此前 4-seed 的结论不稳。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, TiltedEvenPolicy, EvenPolicy, load_config,
                 build_agent, results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv

K = 8
SEEDS = [1000 + 37 * i for i in range(40)]
CKPTS = {
    "PPO-12k": "checkpoints/ppo_K8_s0_v2/agent.pt",
    "PPO-80k": "checkpoints/ppo_K8_s0_long/agent.pt",
}


def load(ckpt, cfg):
    env = RSMAV2XEnv(cfg, seed=SEEDS[0])
    env.reset(K, 50.0)
    ag = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
    ag.load(ckpt)
    return AgentPolicy(ag, name=os.path.basename(os.path.dirname(ckpt)))


def main():
    cfg = load_config()
    method = RSMAV2XEnv.METHOD_RSMA_SEM
    pols = [load(c, cfg) for c in CKPTS.values()]
    pols += [TiltedEvenPolicy(), EvenPolicy()]
    rows = []
    for p in pols:
        for s in SEEDS:
            r = evaluate_policy(p, cfg, K, 50.0, method, steps=200, seed=s, freeze=True)
            rows.append(r)
            print(f"  {p.name:14s} s={s:<5d} reward={r['reward']:.3f} "
                  f"uok={r['uok_rate']:.3f} s_se={r['s_se']:8.1f} "
                  f"min_sat={r['min_sat']:.3f}", flush=True)

    out = results_dir(cfg, "ratio_persist")
    write_rows_csv(os.path.join(out, "ratio_persist.csv"), rows)

    def col(name, key):
        return np.array([r[key] for r in rows if r["policy"] == name])

    print(f"\n{'policy':14s} {'reward μ±σ':>18s} {'uok μ':>7s} {'s_se μ':>9s} {'min_sat':>8s}")
    for p in pols:
        rw, uo, se, ms = (col(p.name, k) for k in ("reward", "uok_rate", "s_se", "min_sat"))
        print(f"{p.name:14s} {rw.mean():8.3f}±{rw.std(ddof=1):.3f} {uo.mean():7.3f} "
              f"{se.mean():9.1f} {ms.mean():8.3f}")

    tilt = col("Tilted-Even", "reward")
    tilt_se = col("Tilted-Even", "s_se")
    for p in pols:
        if p.name == "Tilted-Even":
            continue
        rw = col(p.name, "reward")
        se = col(p.name, "s_se")
        d = tilt - rw
        ratio = tilt_se / np.maximum(se, 1e-9)
        print(f"\nTilted−{p.name}: Δreward {d.mean():+.3f}±{d.std(ddof=1):.3f}  "
              f"胜率 {np.mean(d > 0)*100:.0f}%  S-SE 比值 μ={ratio.mean():.2f} "
              f"min={ratio.min():.2f} max={ratio.max():.2f} 比值>1 比例 {np.mean(ratio > 1)*100:.0f}%")


if __name__ == "__main__":
    main()
