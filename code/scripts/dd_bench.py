"""
  dd_bench.py —— DRL vs 启发式基线的多 seed 评测（论文口径）
---------------------------------------------------------------------
用法（在 code/ 目录下执行）：
    python scripts/dd_bench.py --ckpt checkpoints/xxx/agent.pt --K 8
    python scripts/dd_bench.py --K 8                     # 只跑基线（看参照线）

评测协议与环境主实验一致：
  · freeze=True（reset 时按 seed 预生成整段信道轨迹，所有策略走同一条）；
  · 每个 seed 一个独立信道（seed = 2000 + i），结果按 seed 求均值；
  · DRL 以 deterministic=True 出动作（推理时不开探索噪声）。

为什么必须多 seed：单 seed 60 步的方差足以翻转"谁更好"的结论
（实验记录 §3.4），故本脚本默认 3 seed × 60 步，与 §1/§2 对齐。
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

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    ap = get_parser("RSMA-V2X：DRL 与启发式基线多 seed 对标")
    ap.add_argument("--ckpt", action="append", default=[],
                    help="agent.pt 路径，可重复给多个（空则只评基线）；"
                         "名字取父目录名，可用 '路径::显示名' 另起")
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--g-grid", default="0.0,0.1,0.2,0.25,0.3,0.4,0.5",
                    help="EvenPolicy 的共享比例网格（每点一条参照线）")
    ap.add_argument("--tag", default="", help="结果目录名")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    # 分解实验（2026-12-18）：κ 均值钉住的 checkpoint 必须在评测时同口径钉住，
    # 否则"训练时不学 κ、评测时让随机的 κ 维起作用"就是自欺。答案写在该次
    # 训练目录的 fixed_kappa.txt 里（train.py 落盘），bench 自动读取。
    for spec in args.ckpt:
        path = spec.partition("::")[0]
        kp = os.path.join(os.path.dirname(path), "fixed_kappa.txt")
        if os.path.exists(kp):
            with open(kp, "r", encoding="utf-8") as fh:
                cfg["rl"]["fixed_kappa"] = float(fh.read().strip())
            print(f"[bench] {path} 训练时钉住 κ={cfg['rl']['fixed_kappa']}，评测同口径钉住")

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

    # EvenPolicy 的 g_mid 与 TiltedEvenPolicy 的带宽倾斜在 decode_action 里
    # 会被 env 状态覆盖：必须把"我要测试的 g"透传给 env.reset，否则每条
    # 参照线都在跑默认 g，只是策略自报的名字不同。
    # 逐 seed 取最优 g 给出参照线 "Even@best-g"，作为 kappa/rho 固定的 Even
    # 族里"知道该选多大公共流"的上界——基线不是被我方压低的哑基线。
    rows = []
    for i in range(args.seeds):
        seed = 2000 + i
        seed_rows = []
        for pol in pols:
            ov = None
            if isinstance(pol, EvenPolicy):
                ov = {"fixed_share": float(pol.g_mid)}
            seed_rows.append(evaluate_policy(pol, cfg, args.K, args.speed,
                                             "RSMA-Sem", steps=args.steps,
                                             seed=seed, freeze=True, override=ov))
        best = max(seed_rows, key=lambda r: r["reward"])
        best = dict(best)
        best["policy"] = "Even@best-g"
        rows.extend(seed_rows)
        rows.append(best)

    agg = collections.defaultdict(list)
    for r in rows:
        agg[r["policy"]].append(r)
    print(f"\n=== K={args.K} speed={args.speed} seeds={args.seeds} steps={args.steps} ===")
    print("（S-SE 一列用 s_se_net：分母恒 1 份 T、不乘 user_ok，见 env.py L912；"
          "旧 s_se 随带宽倾斜虚高，只作内部诊断）")
    print(f"{'policy':22s} {'reward':>7s} {'uok':>6s} {'s_se_net':>9s} "
          f"{'min_sat':>7s} {'jain':>5s} {'fid':>5s} {'infer_ms':>8s}")
    for nm, rs in agg.items():
        m = lambda k: float(np.mean([x[k] for x in rs]))
        print(f"{nm:22s} {m('reward'):7.4f} {m('uok_rate'):6.3f} {m('s_se_net'):9.1f} "
              f"{m('min_sat'):7.3f} {m('jain'):5.3f} {m('fid'):5.3f} {m('infer_ms'):8.3f}")

    tag = args.tag or f"bench_{args.algo}_K{args.K}"
    out = results_dir(cfg, tag)
    write_rows_csv(os.path.join(out, "bench.csv"), rows)
    print(f"\n[bench] 明细 → {out}\\bench.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
