"""看 DDPG 的确定性动作到底长啥样，并与 Even*/SCA 的常数对照。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.drl import AgentPolicy

ap = get_parser("动作诊断")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--steps", type=int, default=40)
a = ap.parse_args()
cfg = build_cfg_from_args(a)
env = RSMAV2XEnv(cfg, seed=2000)
obs = env.reset(a.K, 50.0)
ag = build_agent("ddpg", obs.size, env.act_dim, cfg, seed=0)
ag.load(a.ckpt)
pol = AgentPolicy(ag, name="ddpg")
rs, gs, kps, rhos = [], [], [], []
for t in range(a.steps):
    ao = pol.act(obs, env, deterministic=True)
    par = env.decode_action(ao)
    rs.append(par["rho"]); gs.append(par["g_s"])
    kps.append(par["kappa"]); rhos.append(par["beta"])
    obs, r, done, info = env.step(ao, env.METHOD_RSMA_SEM)
    if done:
        obs = env.reset(a.K, 50.0)
kps = np.array(kps); bs = np.array(rhos)
print(f"rho  {np.mean(rs):.3f} ± {np.std(rs):.3f}   (Even* 0.40)")
print(f"g    {np.mean(gs):.3f} ± {np.std(gs):.3f}   (Even* 0.65)")
print(f"kappa mean {kps.mean():.3f}  min {kps.mean(1).min():.3f} max {kps.mean(1).max():.3f} (Even* 0.50)")
print(f"kappa 用户间 std {kps.std(1).mean():.3f}")
print(f"beta 用户间 std {bs.std(1).mean():.4f}  最大份额 {bs.max(1).mean():.3f}")
