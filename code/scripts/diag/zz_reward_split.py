"""------------------------------------------------------------
奖励分解实验：把 reward 拆成 s_se 项 / uok 项 / violation 项，看每种策略各自卡在哪一项。

reward = 0.40·min(s_se_net/(6K),1.5) + 0.40·mean(uok) + 0.20·(1−viol) − 功率罚
所以直接从 info 里取原始量重算三项，不用猜权重从哪来。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np

from src import RSMAV2XEnv, EvenPolicy, RandomPolicy, build_agent, build_cfg_from_args, get_parser
from src.baselines import TiltedEvenPolicy, SNRGreedyPolicy
from src.drl import AgentPolicy

CKPT = "checkpoints/dd_bc_kap50v2/agent.pt"


def split_reward(info, K, w):
    sse = min(float(info.s_se_net) / (6.0 * K), 1.5)
    uok = float(np.mean(info.user_ok))
    viol = float(np.mean(info.violation))
    return np.array([w["sse"] * sse, w["uok"] * uok, w["viol"] * (1.0 - viol)])


def main():
    ap = get_parser("奖励分解")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    w = dict(sse=0.40, uok=0.40, viol=0.20)

    env0 = RSMAV2XEnv(cfg, seed=0)
    obs0 = env0.reset(a.K, 50.0)
    dd = AgentPolicy(build_agent("ddpg", obs0.size, env0.act_dim, cfg, seed=0))
    dd.agent.load(CKPT)
    dd.deterministic = True

    pols = [("Even@best-g", EvenPolicy(rho_mid=0.40, kappa_mid=0.50, g_mid=0.65)),
            ("Even", EvenPolicy()), ("Tilted-Even", TiltedEvenPolicy()),
            ("SNR-Greedy", SNRGreedyPolicy()), ("Random", RandomPolicy()),
            ("DDPG-BC", dd)]

    print(f"{'policy':14s} {'R':>7s} {'sse项':>7s} {'截断?':>6s} {'ok项':>7s} {'uok':>6s} {'viol项':>7s} {'viol':>6s}")
    for nm, p in pols:
        acc = []
        for s in range(2000, 2000 + a.seeds):
            e = RSMAV2XEnv(cfg, seed=s)
            if nm == "Even@best-g":
                e.fixed_share = 0.65
            obs = e.reset(a.K, 50.0)
            for _ in range(a.steps):
                act = p.act(obs, e)
                obs, r, done, info = e.step(np.asarray(act), e.METHOD_RSMA_SEM)
                acc.append(np.concatenate([split_reward(info, a.K, w),
                                           [r, float(np.mean(info.user_ok)),
                                            float(np.mean(info.violation))]]))
                if done:
                    obs = e.reset(a.K, 50.0)
        m = np.mean(acc, axis=0)
        print(f"{nm:14s} {m[3]:7.4f} {m[0]:7.4f} {'YES' if m[0] >= 0.6 - 1e-9 else 'no':>6s} "
              f"{m[1]:7.4f} {m[4]:6.3f} {m[2]:7.4f} {m[5]:6.3f}")


if __name__ == "__main__":
    main()
