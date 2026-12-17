"""resolve PPO 未学到的原因：EveryPolicy vs PPO 动作逐分量对照。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, build_agent, load_config
from src.drl import AgentPolicy
from src.runner import evaluate_policy
from src.baselines import EvenPolicy

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
env.reset(8, 50.0)
ag = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
ag.load("checkpoints/ppo_K8_s0_v2/agent.pt")


def act_of(pol, obs):
    if isinstance(pol, AgentPolicy):
        return pol.agent.select(obs, deterministic=True)[0]
    return pol.act(obs, env)


class MinCapPolicy:
    """κ=0.25 的硬下限策略：其余与 Even 相同。"""
    name = "MinCap"

    def reset(self):
        pass

    def act(self, obs, env, deterministic=False):
        a = EvenPolicy().act(obs, env).copy()
        a[1:1 + env.K] = -3.0
        return a


pols = [("Even", EvenPolicy()), ("MinCap", MinCapPolicy()), ("PPO", AgentPolicy(ag))]
for seed in (1000, 1234):
    for nm, pol in pols:
        r = evaluate_policy(pol, cfg, 8, 50.0, env.METHOD_RSMA_SEM, steps=120,
                            seed=seed, freeze=True)
        print(f"seed={seed} {nm:7s} rew={r['reward']:.4f} uok={r['uok_rate']:.3f} "
              f"sse={r['s_se']:8.1f} minsat={r['min_sat']:.3f} jain={r['jain']:.3f}")

print("\n--- 动作常量：若把各维统一定值，环境里 S-SE 变成什么？ ---")
obs = env.reset(8, 50.0)
a_even = EvenPolicy().act(obs, env)
for m in ("RSMA-Sem", "OMA-Sem", "NOMA-Sem"):
    env.freeze(True)
    env.reset(8, 50.0)
    info = env.evaluate(a_even, m)
    print(f"{m:9s} rho={info.rho:.3f} kappa={np.round(info.kappa, 2)} "
          f"sse={info.s_se_net:8.1f} sat={np.round(info.satisfaction, 2)} "
          f"rate={np.round(info.rate_sem, 2)} ok={info.user_ok.astype(int)}")

print("\n--- 动作逐维敏感性（Even 基准上，单独把每一维加/减 1.5）---")
env.freeze(True)
env.reset(8, 50.0)
base = env.evaluate(a_even, "RSMA-Sem")
print(f"base sse={base.s_se_net:.1f} rew={base.reward:.4f}")
for d in range(env.act_dim):
    for sgn in (+1.5, -1.5):
        a = a_even.copy()
        a[d] += sgn
        inf = env.evaluate(a, "RSMA-Sem")
        print(f"  dim{d:02d} {sgn:+.1f} -> sse={inf.s_se_net:8.1f} rew={inf.reward:.4f} "
              f"uok={inf.user_ok.mean():.2f}")
