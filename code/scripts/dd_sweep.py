# -*- coding: utf-8 -*-
"""
dd_sweep.py —— 泛化扫描：K 与车速两轴
================================================================================
研究问题：PPO 在训练点 (K=8, 50 km/h) 上输给了手调常数策略 Tilted-Even。
那它还有没有价值？一种可能的答案是"泛化"：手调的 ρ/κ/w 只在训练点附近
最优，换 K 或换车速就要重调；学出来的策略是状态反馈，动作随观测变化。

因此这里做两件事：
  ① 主扫描：K ∈ {3,5,8,12}、v ∈ {20,50,80,100}，方法固定 RSMA-Sem，
     策略 = Even / Tilted / Greedy / Random（PPO 只在 K=8 可评，维度绑定）。
  ② 若给出 --ckpt，则在 K=8 那一行额外把 PPO 加进来，并对比它在
     不同车速下的退化幅度 —— 这就是"不做任何重调直接换场景"的证据。

注意：PPO 的 obs/act 维度是 3K+3 / 1+3K，换 K 必须重训，这是策略网络
的参数化代价，本身也要写进论文的局限性讨论。

用法（code/ 下）：
    python scripts/dd_sweep.py
    python scripts/dd_sweep.py --ckpt checkpoints/ppo_K8_s0_v2/agent.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, EvenPolicy, TiltedEvenPolicy, SNRGreedyPolicy,
                 RandomPolicy, build_agent, build_cfg_from_args, get_parser,
                 results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv

KS = (3, 5, 8, 12)
SPEEDS = (20.0, 50.0, 80.0, 100.0)
SEEDS = (1000, 1234, 2024, 777)
STEPS = 150


def parse_args() -> argparse.Namespace:
    p = get_parser("K / 车速泛化扫描：PPO 与手调启发式的对比")
    p.add_argument("--ckpt", default="", help="PPO 权重；给出则 K=8 行加入 PPO")
    p.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--tag", default="dd_sweep")
    return p.parse_args()


def make_ppo(ckpt: str, cfg) -> AgentPolicy:
    env = RSMAV2XEnv(cfg, seed=SEEDS[0])
    env.reset(8, 50.0)
    agent = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
    agent.load(ckpt)
    return AgentPolicy(agent, name="PPO")


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["policy"], r["K"], r["speed_kmh"]), []).append(r)
    out = []
    for (pol, K, v), sub in sorted(groups.items()):
        rec = {"policy": pol, "K": K, "speed_kmh": v, "n_seeds": len(sub)}
        for m in ("reward", "uok_rate", "s_se", "min_sat", "jain"):
            vals = np.array([float(x[m]) for x in sub])
            rec[f"{m}_mean"] = float(vals.mean())
            rec[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    method = RSMAV2XEnv.METHOD_RSMA_SEM
    # 策略无状态，每个 (K,v) 重建一次即可（Random 用固定 seed 保证可复现）
    rows: list[dict] = []
    ppo = make_ppo(args.ckpt, cfg) if args.ckpt else None

    for K in KS:
        pols = [("Even", EvenPolicy()), ("Tilted-Even", TiltedEvenPolicy()),
                ("SNR-Greedy", SNRGreedyPolicy()), ("Random", RandomPolicy(seed=0))]
        if ppo is not None and K == 8:
            pols.append(("PPO", ppo))
        for v in SPEEDS:
            for name, pol in pols:
                for s in seeds:
                    r = evaluate_policy(pol, cfg, K, v, method,
                                        steps=args.steps, seed=s, freeze=True)
                    rows.append(r)
                # ★ 只统计本轮 (K,v) 的行：此前写成遍历全部 rows 且每次
                #   重算，打印值随历史累计漂移，容易误读。
                cur = [x for x in rows if x["K"] == K and x["speed_kmh"] == v]
                acc = {x["policy"]: [] for x in cur}
                for x in cur:
                    acc[x["policy"]].append(x["reward"])
                print(f"  K={K:2d} v={v:5.0f} " + "  ".join(
                    f"{n}={np.mean(acc[n]):.3f}" for n in acc if acc[n]),
                    flush=True)

    out = results_dir(cfg, args.tag)
    write_rows_csv(os.path.join(out, "sweep.csv"), rows)
    summary = summarise(rows)
    write_rows_csv(os.path.join(out, "sweep_summary.csv"), summary)
    print(f"\n[dd] {len(rows)} 行 → {out}\\sweep.csv / sweep_summary.csv")

    print(f"\n{'policy':12s} " + " ".join(f"K={k:<2d}".rjust(14) for k in KS))
    for name in ("Even", "Tilted-Even", "SNR-Greedy", "Random", "PPO"):
        cells = []
        for K in KS:
            vals = [x["reward_mean"] for x in summary
                    if x["policy"] == name and x["K"] == K]
            cells.append(f"{np.mean(vals):14.3f}" if vals else " " * 14)
        print(f"{name:12s} " + " ".join(cells))
    print("\n（k 列为各车速平均；PPO 仅 K=8 —— 维度绑定）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
