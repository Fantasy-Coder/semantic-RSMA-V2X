"""
  dd_methods.py —— 多址方式横向对照（RSMA-Sem / RSMA-Bit / NOMA-Sem / OMA-Sem）
-------------------------------------------------------------------------
用法（在 code/ 目录下执行）：
    python scripts/dd_methods.py --K 8 --speed 50 --seeds 3 --steps 60 \
        --ckpt checkpoints/ms_base_s0/agent.pt --tag methods_K8

与 dd_bench.py 的唯一区别：每个策略在四种 method 下各评一次。
其余口径完全一致（freeze=True、seed=2000+i、DRL 确定性出动作、
Even@best-g 由本 seed 的 7 点 g 网格内选最优后再抄指标）。

用途：给论文"为什么需要 RSMA"的那张表提供同一条信道、同一个策略下
不同多址方式的对比，避免"RSMA 用 DRL、OMA 用常数"这种不对等比较。
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, EvenPolicy, RandomPolicy, SNRGreedyPolicy,
                 TiltedEvenPolicy, build_agent, build_cfg_from_args, get_parser,
                 results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv

METHODS = ("RSMA-Sem", "RSMA-Bit", "NOMA-Sem", "OMA-Sem")


def parse_args():
    ap = get_parser("RSMA-V2X：多址方式横向对照")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--g-grid", default="0.0,0.1,0.2,0.25,0.3,0.4,0.5")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    pols = [EvenPolicy(rho_mid=0.4, kappa_mid=0.6, g_mid=float(g))
            for g in args.g_grid.split(",")]
    pols.append(TiltedEvenPolicy(rho_mid=0.5, g_mid=0.3))
    pols.append(SNRGreedyPolicy())
    pols.append(RandomPolicy(seed=0))
    if args.ckpt:
        env0 = RSMAV2XEnv(cfg, seed=0)
        obs0 = env0.reset(args.K, args.speed)
        for spec in args.ckpt:
            path, _, alias = spec.partition("::")
            ag = build_agent(args.algo, obs0.size, env0.act_dim, cfg, seed=0)
            ag.load(path)
            name = alias or os.path.basename(os.path.dirname(path))
            pols.append(AgentPolicy(ag, name=name))

    rows = []
    for i in range(args.seeds):
        seed = 2000 + i
        for meth in methods:
            seed_rows = []
            for pol in pols:
                ov = None
                if isinstance(pol, EvenPolicy):
                    ov = {"fixed_share": float(pol.g_mid)}
                r = evaluate_policy(pol, cfg, args.K, args.speed, meth,
                                    steps=args.steps, seed=seed,
                                    freeze=True, override=ov)
                r["method"] = meth
                seed_rows.append(r)
            # 每个 method 内各自选最优 g（这是 Even 族在该多址方式下的上界，
            # 不是把 RSMA 的最优 g 硬套给 OMA）
            even_rows = [r for r in seed_rows if r["policy"].startswith("Even")
                         and not r["policy"].startswith("Even@")]
            best = dict(max(even_rows, key=lambda r: r["reward"]))
            best["policy"] = "Even@best-g"
            rows.extend([r for r in seed_rows if not r["policy"].startswith("Even@")])
            rows.append(best)

    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["method"], r["policy"])].append(r)
    print(f"\n=== K={args.K} speed={args.speed} seeds={args.seeds} "
          f"steps={args.steps} ===")
    print(f"{'method':10s} {'policy':16s} {'reward':>7s} {'uok':>6s} "
          f"{'s_se_net':>9s} {'min_sat':>7s} {'jain':>5s} {'delay':>7s} "
          f"{'viol':>6s} {'psuc':>5s}")
    for (meth, nm), rs in agg.items():
        m = lambda k: float(np.mean([x[k] for x in rs]))
        print(f"{meth:10s} {nm:16s} {m('reward'):7.4f} {m('uok_rate'):6.3f} "
              f"{m('s_se_net'):9.1f} {m('min_sat'):7.3f} {m('jain'):5.3f} "
              f"{m('delay_max_ms'):7.2f} {m('violation'):6.3f} "
              f"{m('success_prob'):5.3f}")

    tag = args.tag or f"methods_K{args.K}"
    out = results_dir(cfg, tag)
    write_rows_csv(os.path.join(out, "bench.csv"), rows)
    print(f"\n[methods] 明细 → {out}\\bench.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
