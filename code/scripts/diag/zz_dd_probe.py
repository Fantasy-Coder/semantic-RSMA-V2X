"""
  zz_dd_probe.py —— 训练后的 DDPG actor 到底输出了什么动作？
---------------------------------------------------------------------
训练的 ep_ret 在 0.0 ~ 0.4 之间摆动且噪声退火后仍有 0.000 的 episode，
要么是策略在部分时隙把动作推到"全违约"角落（违约罚 −0.10·violation 直接
吃掉主项），要么是 select() 的观测归一化与训练时不一致。

本脚本把 EvenPolicy 的"均分动作"和 actor 的实际输出摆在一起，逐维打印：
  · rho（期望 ρ 均值 0.4~0.6）
  · kappa（期望 κ 0.6 附近）
  · beta / w（softmax 的 logit，均分点应接近 0）
  · share（g̃_k，g_s = min_k g̃_k）
再各跑 20 步，打印 reward / uok / s_se_net，定位 ep_ret=0 是哪一项塌了。

用法（在 code/ 下）：
    python scripts/diag/zz_dd_probe.py --ckpt checkpoints/dd_td3_s0/agent.pt --K 8
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, CODE_DIR)

from src import RSMAV2XEnv, EvenPolicy, build_agent, build_cfg_from_args, get_parser
from src.drl import AgentPolicy


def parse_args():
    ap = get_parser("DDPG 动作探针")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    return ap.parse_args()


def show(name, a, env):
    K = env.K
    a = np.asarray(a, dtype=float)
    rho_raw = a[0]
    kap_mu = a[1]
    kap = a[2:2 + K]
    beta = a[2 + K:2 + 2 * K]
    w = a[2 + 2 * K:2 + 3 * K]
    g = a[1 + 3 * K]
    print(f"\n--- {name} ---")
    print(f"  rho_raw={rho_raw:+.3f}  -> rho≈{1 / (1 + np.exp(-rho_raw)):.3f}")
    print(f"  kappa  mu={kap_mu:+.3f} dev mean={kap.mean():+.3f} std={kap.std():.3f}"
          f" min={kap.min():+.3f} max={kap.max():+.3f}")
    print(f"  beta   mean={beta.mean():+.3f} std={beta.std():.3f}")
    print(f"  w      mean={w.mean():+.3f} std={w.std():.3f}")
    lo, hi = env.g_min, env.g_max
    gs = lo + (hi - lo) / (1 + np.exp(-g))
    print(f"  share  raw={g:+.3f}  -> g_s={gs:.3f}")


def run(name, pol, cfg, K, speed, steps, seed):
    env = RSMAV2XEnv(cfg, seed=seed)
    obs = env.reset(K, speed)
    pol.reset()
    acc = []
    for _ in range(steps):
        a = pol.act(obs, env, deterministic=True)
        obs, r, done, info = env.step(a, env.METHOD_RSMA_SEM)
        acc.append((r, info.ok_rate, info.s_se_net, info.violation, info.g_s))
        if done:
            obs = env.reset(K, speed)
            pol.reset()
    acc = np.asarray(acc)
    print(f"  [{name}] reward={acc[:, 0].mean():+.4f} (min {acc[:, 0].min():+.3f})"
          f"  uok={acc[:, 1].mean():.3f}  s_se_net={acc[:, 2].mean():.0f}"
          f"  viol={acc[:, 3].mean():.3f}  g_s={acc[:, 4].mean():.3f}")
    return acc


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)

    env0 = RSMAV2XEnv(cfg, seed=0)
    obs0 = env0.reset(args.K, args.speed)
    ag = build_agent(args.algo, obs0.size, env0.act_dim, cfg, seed=0)
    ag.load(args.ckpt)
    dpol = AgentPolicy(ag, name="DRL")
    even = EvenPolicy(rho_mid=0.4, kappa_mid=0.6, g_mid=0.4)

    # 1) 静态动作对比（同一个观测上）
    env1 = RSMAV2XEnv(cfg, seed=args.seed)
    o = env1.reset(args.K, args.speed)
    show("Even（均分 g=0.4）", even.act(o, env1, deterministic=True), env1)
    a_dd, _, _ = ag.select(o, deterministic=True)
    show("DRL actor（deterministic）", a_dd, env1)

    # 2) 轨迹对比
    print(f"\n=== 跑 {args.steps} 步，seed={args.seed}，K={args.K} ===")
    run("Even(g=0.4)", even, cfg, args.K, args.speed, args.steps, args.seed)
    run("DRL", dpol, cfg, args.K, args.speed, args.steps, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
