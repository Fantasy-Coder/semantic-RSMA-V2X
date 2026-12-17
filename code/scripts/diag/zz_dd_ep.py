"""
  zz_dd_ep.py —— 逐 episode 打印 DDPG 训练时的 reward / uok / 动作取值
---------------------------------------------------------------------
train.py 每 1000 步只打一次 ep_ret，恰好落到 0.000 的 episode 上看不到细节。
本脚本用同一个 agent / 训练流程手工跑若干 episode，把每个 episode 的
平均 reward、uok、ρ、κ、g_s 全部打出来，判断 0.000 是"策略崩到违约角落"
还是别的记账问题。

用法（在 code/ 下）：
    python scripts/diag/zz_dd_ep.py --K 8 --steps 2400
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, CODE_DIR)

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser


def parse_args():
    ap = get_parser("DDPG 逐 episode 诊断")
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    env = RSMAV2XEnv(cfg, seed=args.seed)
    obs = env.reset(args.K, args.speed)
    ag = build_agent(args.algo, obs.size, env.act_dim, cfg, seed=args.seed)
    batch, warmup, utd = 128, 500, int(cfg["rl"].get("ddpg_utd", 2))
    buf = {k: [] for k in ("obs", "act", "rew", "obs2", "done")}
    obs_n = ag._norm_obs(obs)

    ep, acc = 0, []
    print(f"{'ep':>3s} {'steps':>5s} {'rew':>7s} {'uok':>5s} {'sse':>6s} {'viol':>5s}"
          f" {'rho':>5s} {'kap':>5s} {'gs':>5s} {'|a|max':>6s}")
    for t in range(args.steps):
        ag.set_progress(t)
        a, _, _ = ag.select(obs)
        obs2, r, done, info = env.step(a, env.METHOD_RSMA_SEM)
        obs2_n = ag._norm_obs(obs2)
        for k, v in (("obs", obs_n), ("act", a), ("rew", r), ("obs2", obs2_n),
                     ("done", float(done))):
            buf[k].append(v)
        if len(buf["obs"]) > 50_000:
            for k in buf:
                del buf[k][0]
        dec = env.decode_action(a)
        acc.append([r, info.ok_rate, info.s_se_net / 1000.0, info.violation,
                    dec["rho"], float(np.mean(dec["kappa"])), info.g_s,
                    float(np.max(np.abs(a)))])
        obs, obs_n = (env.reset(args.K, args.speed), None) if done else (obs2, obs2_n)
        if done:
            obs_n = ag._norm_obs(obs)
            m = np.mean(acc, axis=0)
            print(f"{ep:3d} {len(acc):5d} {m[0]:7.4f} {m[1]:5.3f} {m[2]:6.1f} {m[3]:5.3f}"
                  f" {m[4]:5.3f} {m[5]:5.3f} {m[6]:5.3f} {m[7]:6.3f}")
            ep, acc = ep + 1, []
        if t >= warmup and len(buf["obs"]) >= batch:
            for _ in range(utd):
                idx = np.random.randint(0, len(buf["obs"]), size=batch)
                ag.update({k: np.asarray([buf[k][i] for i in idx]) for k in buf})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
