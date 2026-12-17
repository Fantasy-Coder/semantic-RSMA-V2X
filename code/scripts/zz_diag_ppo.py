"""临时诊断：PPO 训练后到底学到多少（与 Random 下界 / Even 启发式对照）。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import EvenPolicy, RandomPolicy, RSMAV2XEnv, build_agent, load_config
from src.drl import AgentPolicy
from src.runner import evaluate_policy

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/ppo_K8_s0_v2/agent.pt"

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
env.reset(8, 50.0)
ag = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
ag.load(CKPT)
print(f"checkpoint = {CKPT}")

for seed in (1000, 1234):
    for name, pol in [("Random", RandomPolicy(0)), ("Even", EvenPolicy()),
                      ("PPO", AgentPolicy(ag))]:
        r = evaluate_policy(pol, cfg, 8, 50.0, env.METHOD_RSMA_SEM,
                            steps=120, seed=seed, freeze=True)
        print(f"seed={seed} {name:7s} reward={r['reward']:.4f} uok={r['uok_rate']:.3f} "
              f"s_se={r['s_se']:9.1f} min_sat={r['min_sat']:.3f} jain={r['jain']:.3f} "
              f"fid={r['fid']:.3f} delay={r['delay_ms']:.2f}ms")

obs = env.reset(8, 50.0)
a_det, _, _ = ag.select(obs, deterministic=True)
ag_noise = np.exp(ag.net.log_std.detach().numpy())
a_even = EvenPolicy().act(obs, env)
print(f"PPO det   |a|={np.abs(a_det).mean():.3f}  std(dims)={a_det.std():.3f}  "
      f"range=[{a_det.min():.2f},{a_det.max():.2f}]")
print(f"current log_std mean={float(np.log(ag_noise).mean()):.3f} -> std≈{ag_noise.mean():.3f}")
print(f"Even      |a|={np.abs(a_even).mean():.3f}  std(dims)={a_even.std():.3f}")

# 解码出的物理量对比（ρ、κ、w、β 的分布）
for tag, a in (("PPO", a_det), ("Even", a_even)):
    d = env.decode_action(a)
    print(f"{tag:5s} rho={d['rho']:.3f}  kappa mean={np.mean(d['kappa']):.3f} "
          f"[{np.min(d['kappa']):.2f},{np.max(d['kappa']):.2f}]  "
          f"w={np.round(d['w'], 3)}  beta={np.round(d['beta'], 3)}")
