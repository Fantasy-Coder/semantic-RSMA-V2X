"""------------------------------------------------------------
γ 扫描：DDPG 把 g 往下压，是不是"短视"造成的？

reward 里 S-SE 项已顶到 1.5 截断（§6.7.6 (10)），不随时间变化；
真正带折扣结构的是 uok/violation（时延约束跨时隙累积）。
若 γ 太小，critic 看到的只剩即时项 ⇒ 会对"多占带宽换即时 S-SE"的动作
过度奖励，把 g 压低。本脚本逐一设 γ 跑短程训练，打印探测状态上的 g。

* 这是诊断，不是调参：只改 γ，其它超参、奖励、评测口径全不动。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.drl import AgentPolicy
from src.runner import _apply_overrides, evaluate_policy


def main():
    ap = get_parser("γ 扫描")
    ap.add_argument("--gammas", default="0.99,0.95,0.9,0.8")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--K", type=int, default=8)
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    K = a.K
    rl = dict(cfg["rl"])
    for gm in [float(x) for x in a.gammas.split(",")]:
        c2 = dict(cfg); c2["rl"] = dict(rl); c2["rl"]["gamma"] = gm
        env = RSMAV2XEnv(c2, seed=0)
        env.fixed_share = 0.65
        obs = env.reset(K, 50.0)
        ag = build_agent("ddpg", obs.size, env.act_dim, c2, seed=0)
        probes = [env.reset(K, 50.0) for _ in range(3)]
        rs = []
        for t in range(a.steps):
            ag.set_progress(t)
            x = ag.select(obs)[0]
            x = _apply_overrides(env, np.asarray(x), c2["rl"], frac=t / a.steps)
            obs2, r, done, info = env.step(x, env.METHOD_RSMA_SEM)
            rs.append(r)
            ag.update({"obs": obs[None], "act": x[None], "rew": np.array([r]),
                       "obs2": obs2[None], "done": np.array([float(done)])})
            obs = env.reset(K, 50.0) if done else obs2
        gs = []
        for o in probes:
            gs.append(env.decode_action(ag.select(o, deterministic=True)[0])["g_s"])
        print(f"gamma={gm:.2f}  训练末 500 步均奖励 {np.mean(rs[-500:]):.4f}  "
              f"g(探测) {np.mean(gs):.3f}", flush=True)


if __name__ == "__main__":
    main()
