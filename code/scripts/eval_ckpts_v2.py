# -*- coding: utf-8 -*-
"""eval_ckpts_v2.py —— 评测多个 DDPG ckpt（v2 口径，R3 参照线，逐 seed）

用法（在 code/ 下）：
    python scripts/eval_ckpts_v2.py --K 8 --speed 50 --seeds 4 --steps 100 `
        --ckpt checkpoints/v2w_s0/agent.pt::v2w_s0 `
        --ckpt checkpoints/v2c_s0/agent.pt::v2c_s0 `
        --tag eval_v2_matrix `
        --set metrics.mode=v2 reward.mode=v2

参照线：Even* 的 (ρ,κ,g) 默认从 `results/methods_K8_v2/even_star_sel.csv`
（RSMA-Sem 最优行）读取；也可用 --even-rho/--even-kappa/--even-g 手工指定。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, EvenPolicy, SNRGreedyPolicy, build_agent,
                 build_cfg_from_args, get_parser, results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv


def _best_even(tag="methods_K8_v2", method="RSMA-Sem"):
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "results", tag, "even_star_sel.csv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == method]
    if not rows:
        return None
    r = max(rows, key=lambda x: float(x["reward_sel"]))
    return float(r["rho"]), float(r["kappa"]), float(r["g"])


def main() -> int:
    ap = get_parser("评测 DDPG ckpt（v2 口径 / R3 参照线 / 逐 seed）")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100, help="仅在 --episodes 0 时生效")
    ap.add_argument("--episodes", type=int, default=8,
                    help="每个 seed 评几个完整 episode（跨 episode 才有新随机几何）")
    ap.add_argument("--eval-seed0", type=int, default=2000)
    ap.add_argument("--even-rho", type=float, default=None)
    ap.add_argument("--even-kappa", type=float, default=None)
    ap.add_argument("--even-g", type=float, default=None)
    ap.add_argument("--tag", default="eval_v2")
    args = ap.parse_args()
    cfg = build_cfg_from_args(args)

    ev = (args.even_rho, args.even_kappa, args.even_g)
    if any(v is None for v in ev):
        ev = _best_even() or (0.35, 0.4, 0.45)
    rm, km, gm = float(ev[0]), float(ev[1]), float(ev[2])
    print(f"[eval] Even*(R3) = (ρ,κ,g)=({rm},{km},{gm})", flush=True)

    env0 = RSMAV2XEnv(cfg, seed=0)
    obs0 = env0.reset(args.K, args.speed)
    rows = []
    for i in range(args.seeds):
        seed = args.eval_seed0 + i
        pols = [("Even*", EvenPolicy(rm, km, gm), {"fixed_share": gm}),
                ("SNR-Greedy", SNRGreedyPolicy(), None)]
        for spec in args.ckpt:
            path, _, alias = spec.partition("::")
            ag = build_agent(args.algo, obs0.size, env0.act_dim, cfg, seed=0)
            ag.load(path)
            nm = alias or os.path.basename(os.path.dirname(path))
            pols.append((nm, AgentPolicy(ag, name=nm), None))
        for nm, pol, ov in pols:
            r = evaluate_policy(pol, cfg, args.K, args.speed, "RSMA-Sem", steps=args.steps,
                                seed=seed, freeze=True, override=ov,
                                episodes=args.episodes or None)
            r["policy"] = nm
            r["seed"] = seed
            rows.append(r)
        print(f"  [eval] seed={seed} 完成", flush=True)

    d = results_dir(cfg, args.tag)
    write_rows_csv(os.path.join(d, "bench.csv"), rows)
    print(f"[eval] 落盘 → {os.path.join(d, 'bench.csv')}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
