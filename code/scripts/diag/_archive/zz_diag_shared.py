"""临时诊断：g_s × 公共流功率份额 的二维扫描（RSMA-Sem / OMA-Sem, K=8, 8 seed）。"""
import os
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, load_config

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
K = int(cfg["scenario"]["num_vehicles"]) if False else 8


def run(g, pcw, method, K=8, seeds=8, steps=150, speed=50):
    out = []
    for s in range(seeds):
        env.seed = 1000 + s
        env.reset(K, speed_kmh=speed, override={"shared_ratio": g})
        env.public_weight = pcw if method == "RSMA-Sem" else 0.0
        acc = []
        a = np.zeros(env.act_dim)
        for _ in range(steps):
            _, r, done, info = env.step(a, method=method)
            acc.append((info.s_se_net, float(np.mean(info.user_ok)), info.reward,
                        float(np.mean(info.fidelity)), info.common_rate))
            if done:
                break
        out.append(np.mean(np.array(acc), axis=0))
    return np.mean(out, axis=0)


print(env.__dict__.keys())
for g in (0.0, 0.25, 0.5):
    s, u, rw, fid, rc = run(g, 0.5, "OMA-Sem")
    print(f"g={g:4.2f} OMA        sse={s:9.1f} uok={u:.3f} rew={rw:.3f} fid={fid:.3f}")
    for pcw in (0.1, 0.25, 0.4, 0.6):
        s, u, rw, fid, rc = run(g, pcw, "RSMA-Sem")
        print(f"g={g:4.2f} RSMA w_c={pcw:4.2f} sse={s:9.1f} uok={u:.3f} rew={rw:.3f} fid={fid:.3f} Rc={rc:.2f}")
