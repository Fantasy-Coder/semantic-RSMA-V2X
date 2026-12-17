"""逐项分解 reward：sse_rel / uok / (1-violation)，对照 Even*。

DDPG 的 reward 比 Even* 低 0.06，到底丢在哪一项？三项各自的加权贡献列出来。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser, EvenPolicy
from src.drl import AgentPolicy

ap = get_parser("reward 分解")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--steps", type=int, default=100)
a = ap.parse_args()
cfg = build_cfg_from_args(a)
K = a.K
ref = float(cfg.get("reward", {}).get("sse_ref_per_user", 8.75)) * K


def run(pol):
    rows = []
    for seed in (2000, 2001, 2002, 2003):
        env = RSMAV2XEnv(cfg, seed=seed)
        env.fixed_share = 0.65
        obs = env.reset(K, 50.0)
        for t in range(a.steps):
            x = pol(obs, env)
            obs, r, done, info = env.step(x, env.METHOD_RSMA_SEM)
            rows.append([float(info.s_se_net), float(info.ok_rate),
                         float(np.mean(info.violation)),
                         float(np.mean(info.delay_ms)),
                         float(np.mean(info.success_prob)),
                         float(np.max(info.kappa))])
            if done:
                obs = env.reset(K, 50.0)
    return np.array(rows, dtype=float).mean(0)


env0 = RSMAV2XEnv(cfg, seed=2000)
o0 = env0.reset(K, 50.0)
ag = build_agent("ddpg", o0.size, env0.act_dim, cfg, seed=0)
ag.load(a.ckpt)
p_ddpg = AgentPolicy(ag, name="d")
even = EvenPolicy(rho_mid=0.4, kappa_mid=0.5, g_mid=0.65)

for name, pol in [("Even*", lambda o, e: even.act(o, e, deterministic=True)),
                  ("DDPG", lambda o, e: p_ddpg.act(o, e, deterministic=True))]:
    sse, ok, vi, dl, ps, kmax = run(pol)
    r_sse = 0.40 * min(sse / ref, 1.5)
    r_ok = 0.40 * ok
    r_ld = 0.20 * (1 - vi)
    print(f"{name:6s} R={r_sse + r_ok + r_ld:.4f} = sse {r_sse:.4f} ({sse:.0f}/{ref:.0f})"
          f" + ok {r_ok:.4f} ({ok:.3f}) + load {r_ld:.4f} (viol {vi:.3f})"
          f"   [delay {dl:.1f}ms psuc {ps:.3f} kappa_max {kmax:.3f}]")
