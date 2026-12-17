"""------------------------------------------------------------
为什么钉住 g 的 DDPG 仍然学不会 g？——看优化过程中共享维到底往哪走。

dd_bc_g04 训练前段把 g 硬钉在 0.4（课程），之后放开让 actor 自己学；
结果评测时 g 停在 0.246（Even* 是 0.65）。两种可能：
  (a) 放开后 g 维几乎不动（梯度被 Q 噪声淹没）⇒ 停在 0.4 附近才对，
      实际却掉到 0.25，说明它**主动**往小走 ⇒ 排除 (a)；
  (b) g 维一直在动，且方向是"变小"，即 actor 认为 g 小能换更高的 Q。
本脚本每 `--every` 步打印一次"平均动作解码"的 (ρ, κ, g)，看曲线。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np
import torch

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.runner import _apply_overrides


def main():
    ap = get_parser("g 维去向诊断")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--g-override-frac", type=float, default=0.3)
    ap.add_argument("--g-override", type=float, default=0.4)
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    rl = cfg["rl"]
    rl["g_override_frac"] = a.g_override_frac
    rl["g_override"] = a.g_override
    K = a.K
    env = RSMAV2XEnv(cfg, seed=0)
    env.fixed_share = 0.65
    obs = env.reset(K, 50.0)
    ag = build_agent("ddpg", obs.size, env.act_dim, cfg, seed=0)

    def probe():
        p = [env.decode_action(ag.select(o, deterministic=True)[0]) for o in probes]
        rhos = [q["rho"] for q in p]
        kaps = [float(np.mean(q["kappa"])) for q in p]
        gs = [q["g_s"] for q in p]
        return float(np.mean(rhos)), float(np.mean(kaps)), float(np.mean(gs))

    probes = [env.reset(K, 50.0) for _ in range(3)]

    print("step   rho    kappa   g")
    for t in range(a.steps + 1):
        if t % a.every == 0:
            r, k, g = probe()
            print(f"{t:5d}  {r:.3f}  {k:.3f}  {g:.3f}")
        if t == a.steps:
            break
        x = ag.select(obs, deterministic=False)[0]
        x = _apply_overrides(env, x, rl, frac=t / max(a.steps, 1))
        obs2, rw, done, info = env.step(x, env.METHOD_RSMA_SEM)
        ag.update({"obs": obs[None], "act": x[None], "rew": np.array([rw]),
                   "obs2": obs2[None], "done": np.array([float(done)])})
        ag._t = t
        obs = obs2 if not done else env.reset(K, 50.0)


if __name__ == "__main__":
    main()
