"""
  train.py —— DRL 训练入口（PPO 主 / DDPG 备选）
---------------------------------------------------------------------
  用法（在 code/ 目录下执行）：
      python scripts/train.py                          # 默认 PPO、K=8
      python scripts/train.py --K 12                    # 极端拥塞场景
      python scripts/train.py --algo ddpg               # 算法对比用
      python scripts/train.py --set rl.total_steps=4000  # 临时缩短训练
      python scripts/train.py --tag mytag               # 自定义产物目录名

  产物（均在 code/ 下）：
      checkpoints/<tag>/agent.pt          网络权重（evaluate.py 复用）
      results/<tag>/train_curve.csv       学习曲线数据（plot.py 画图）
      results/<tag>/eval_after_train.csv  训练结束后 vs EvenPolicy 快评

  说明：
      · 训练只跑 RSMA-Sem 方法（本研究的优化对象）；多址方式对比由
        evaluate.py 统一做（相同信道 freeze，公平比较）。
      · obs 维度 3K+3、动作维度 1+3K 都随 K 变化，因此一个 checkpoint
        只服务训练时的 K；跨 K 的泛化实验由基线策略承担（K 扫描图）。
      · 训练后快评用 seed+1000 的独立信道，避免"在训练集上自嗨"。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, EvenPolicy, build_agent, build_cfg_from_args,
                 get_parser, results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, train_ddpg, train_ppo, write_rows_csv

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args() -> argparse.Namespace:
    parser = get_parser("RSMA-V2X 语义通信：DRL 训练入口")
    parser.add_argument("--algo", default=None, choices=["ppo", "ddpg"],
                        help="算法；缺省读配置 rl.algo")
    parser.add_argument("--K", type=int, default=8,
                        help="训练用户数（默认 8：拥塞叙事主场景）")
    parser.add_argument("--speed", type=float, default=50.0,
                        help="车速 km/h（None 表示按配置区间随机）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="",
                        help="产物目录名；缺省 {algo}_K{K}_s{seed}")
    parser.add_argument("--max-min", type=float, default=10.0,
                        help="训练时间上限（分钟），防 CPU 卡死")
    parser.add_argument("--eval-steps", type=int, default=60,
                        help="训后快评步数")
    parser.add_argument("--no-eval", action="store_true",
                        help="跳过训后快评（只训练存档）")
    # ---- A/B 覆盖（只影响本次运行，不改 configs/default.yaml）----
    parser.add_argument("--bc-alpha", type=float, default=None,
                        help="DDPG-BC 正则系数（覆盖 rl.ddpg_bc_alpha）")
    parser.add_argument("--diag", action="store_true",
                        help="每 1000 步打印 ρ 维 Q 对照（角落诊断）")
    parser.add_argument("--actor", default=None, choices=["plain", "struct"],
                        help="actor 结构（覆盖 rl.actor）：plain=TanhActor, struct=分块电流头")
    parser.add_argument("--bc-data", default=None,
                        help="SCA 离线标签 npz（覆盖 rl.ddpg_bc_data），做 actor 监督预训练")
    parser.add_argument("--bc-steps", type=int, default=None,
                        help="BC 预训练步数（覆盖 rl.ddpg_bc_steps，缺省 800）")
    parser.add_argument("--fixed-kappa", type=float, default=None,
                        help="分解实验：κ 均值固定为该值（不动 κ 维，只学 ρ/β/w）")
    parser.add_argument("--g-override-frac", type=float, default=None,
                        help="分解实验：前该比例的训练步数把 g 固定为 --g-override 值")
    parser.add_argument("--g-override", type=float, default=0.4,
                        help="配合 --g-override-frac 使用的 g 值")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    # ---- A/B 覆盖（命令行优先，不落盘到 configs/）----
    if args.bc_alpha is not None:
        cfg["rl"]["ddpg_bc_alpha"] = float(args.bc_alpha)
    if args.diag:
        cfg["rl"]["diag"] = True
    if args.actor:
        cfg["rl"]["actor"] = args.actor
    if args.bc_data:
        cfg["rl"]["ddpg_bc_data"] = args.bc_data
    if args.bc_steps is not None:
        cfg["rl"]["ddpg_bc_steps"] = int(args.bc_steps)
    if args.fixed_kappa is not None:
        cfg["rl"]["fixed_kappa"] = float(args.fixed_kappa)
    if args.g_override_frac is not None:
        cfg["rl"]["g_override_frac"] = float(args.g_override_frac)
        cfg["rl"]["g_override"] = float(args.g_override)
    algo = (args.algo or cfg["rl"]["algo"]).lower()
    tag = args.tag or f"{algo}_K{args.K}_s{args.seed}"

    # ---------------- 环境与智能体 ----------------
    env = RSMAV2XEnv(cfg, seed=args.seed)
    obs = env.reset(args.K, args.speed)
    agent = build_agent(algo, obs_dim=obs.size, act_dim=env.act_dim,
                        cfg=cfg, seed=args.seed)

    print(f"[train] algo={algo}  K={args.K}  speed={args.speed} km/h  "
          f"seed={args.seed}  tag={tag}")
    print(f"[train] N(每用户每时隙语义单元)={env.num_units:.2f}  "
          f"obs_dim={obs.size}  act_dim={env.act_dim}  "
          f"params={agent.n_params()}  total_steps={cfg['rl']['total_steps']}")

    # ---------------- 训练 ----------------
    t0 = time.time()
    if algo == "ppo":
        hist = train_ppo(agent, env, cfg, args.K, args.speed,
                         max_seconds=args.max_min * 60.0)
        loss_key = "ppo_loss"
    else:
        hist = train_ddpg(agent, env, cfg, args.K, args.speed,
                          max_seconds=args.max_min * 60.0)
        loss_key = "loss"
    print(f"[train] 完成：{hist['actual_steps']} 步，"
          f"用时 {time.time() - t0:.1f}s（{hist['train_seconds']:.1f}s 纯训练）")

    # ---------------- 存档：权重 + 学习曲线 ----------------
    ckpt_dir = os.path.join(CODE_DIR, "checkpoints", tag)
    agent.save(os.path.join(ckpt_dir, "agent.pt"))
    # 分解实验：把"训练时钉住哪一维"写在 checkpoint 旁边，
    # dd_bench.py 读它做同口径评测（钉住 κ 若不写下来，评测会静默放开）。
    kp = cfg["rl"].get("fixed_kappa", None)
    if kp is not None:
        with open(os.path.join(ckpt_dir, "fixed_kappa.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(f"{float(kp)}")

    out_dir = results_dir(cfg, tag)
    n_ep = len(hist["ep_ret"])
    # loss 按 update 记录（每 rollout 一次），episode 按回合结束记录，
    # 两者长度不同：对每个 episode 取"该回合结束时最近一次 update 的 loss"。
    losses = hist.get(loss_key, [])
    L = max(int(cfg["rl"]["rollout_len"]), 1)
    loss_of_ep = [losses[min(len(losses) - 1, int(hist["step"][i]) // L)]
                  if losses else float("nan") for i in range(n_ep)]
    with open(os.path.join(out_dir, "train_curve.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        f.write("step,ep_ret,sem_rate,violation,loss\n")
        for i in range(n_ep):
            f.write(f"{hist['step'][i]},{hist['ep_ret'][i]:.6f},"
                    f"{hist['sem_rate'][i]:.6f},{hist['violation'][i]:.6f},"
                    f"{loss_of_ep[i]:.6f}\n")
    print(f"[train] 权重 → {ckpt_dir}\\agent.pt")
    print(f"[train] 曲线 → {out_dir}\\train_curve.csv（{n_ep} 个 episode）")

    # ---------------- 训后快评：Even 基线对照 ----------------
    if not args.no_eval:
        rows = []
        for name, policy in [("Even", EvenPolicy()),
                             (agent.name, AgentPolicy(agent))]:
            rows.append(evaluate_policy(
                policy, cfg, args.K, args.speed, env.METHOD_RSMA_SEM,
                steps=args.eval_steps, seed=args.seed + 1000, freeze=True))
        write_rows_csv(os.path.join(out_dir, "eval_after_train.csv"), rows)

        print(f"\n[eval] 训后快评（{args.eval_steps} 步，独立信道 seed={args.seed + 1000}）"
              f"—— RSMA-Sem @ K={args.K}")
        print(f"{'policy':10s} {'reward':>8s} {'uok_rate':>9s} {'s_se':>8s} "
              f"{'sem_rate':>9s} {'min_sat':>8s} {'jain':>6s}")
        for r in rows:
            print(f"{r['policy']:10s} {r['reward']:8.3f} {r['uok_rate']:9.2f} "
                  f"{r['s_se']:8.3f} {r['sem_rate']:9.3f} "
                  f"{r['min_sat']:8.3f} {r['jain']:6.3f}")
        ev, po = rows[0], rows[1]
        better = po["reward"] > ev["reward"]
        print(f"\n[eval] 结论：{po['policy']} reward {po['reward']:.3f} "
              f"{'>' if better else '<='} Even {ev['reward']:.3f}"
              f"（uok {po['uok_rate']:.2f} vs {ev['uok_rate']:.2f}）"
              f"—— {'训练有效' if better else '未超过 Even，需调参或加步数'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
