"""在给定负载 N 下比较 Random / Even / PPO，看 DRL 是否有发挥空间。

结论若为 "PPO 已接近上界" 或 "空间小到没法学"，任务预算 N0 需要重新标定。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import EvenPolicy, RandomPolicy, RSMAV2XEnv, build_agent, load_config
from src.drl import AgentPolicy
from src.runner import evaluate_policy

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
env.reset(8, 50.0)
ag = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
ag.load("checkpoints/ppo_K8_s0_v2/agent.pt")

Ns = [12.0, 18.0, 24.0, 30.0, 36.0, 42.0]
for N in Ns:
    line = f"N0={N:5.1f}  "
    for nm, pol in [("Rnd", RandomPolicy(0)), ("Even", EvenPolicy()),
                    ("PPO", AgentPolicy(ag))]:
        rs = [evaluate_policy(pol, cfg, 8, 50.0, env.METHOD_RSMA_SEM, steps=120,
                              seed=s, freeze=True, override={"num_units": N})
              for s in (1000, 1234, 2024)]
        rw = np.mean([r["reward"] for r in rs])
        uo = np.mean([r["uok_rate"] for r in rs])
        se = np.mean([r["s_se"] for r in rs])
        line += f"| {nm}: rew={rw:.3f} uok={uo:.2f} sse={se:6.0f} "
    print(line)
