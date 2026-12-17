"""临时诊断：RSMA-Sem 关公共流时 uok=0 / sse=0 的根因拆解（K=8）。"""
import os
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, load_config

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
K = 8
env.reset(K, speed_kmh=50)
a = np.zeros(env.act_dim)

for g in (0.0, 0.25, 0.5):
    env.seed = 1000
    env.reset(K, speed_kmh=50, override={"shared_ratio": g, "common_block_share": 0.0})
    a = np.zeros(env.act_dim)
    env.public_weight = 0.0
    _, r, _, info = env.step(a, method="RSMA-Sem")
    G, Np = env._partition()
    par = env.decode_action(env._repair(a))
    print(f"--- g={g} N={env.num_units} G={G} Np={Np} rho_sent={float(par['rho']):.3f}")
    print(f"  sat   ={np.round(info.satisfaction,3)}")
    print(f"  owed  ={np.round(info.owed_units,2)}")
    print(f"  del_ms={np.round(info.delay_ms,2)}")
    print(f"  psuc  ={np.round(info.success_prob,3)}")
    print(f"  rate  ={np.round(info.rate_sem,3)}  thr={env.min_rate}")
    print(f"  uok   ={info.user_ok.astype(int)}")
