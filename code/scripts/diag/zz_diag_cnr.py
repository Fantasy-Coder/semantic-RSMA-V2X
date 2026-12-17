"""临时诊断：基座"救弱用户"的增益是否存在——g_s > 0 且噪声取标称值（25 dB）。"""
import os
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, load_config

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
print("noise_figure_db =", env.cfg["scenario"].get("noise_figure_db"))

for K in (8, 12):
    env.reset(K, speed_kmh=50)
    a = np.zeros(env.act_dim)
    e = env.step(a, method="RSMA-Sem")[3]
    snr0 = env.channel.snr_linear(1.0)
    print(f"K={K:2d} N={env.num_units:5.1f} snr0_dB min/med/max="
          f"{10*np.log10(snr0.min()):6.1f} {10*np.log10(np.median(snr0)):6.1f} "
          f"{10*np.log10(snr0.max()):6.1f}   uok={np.mean(e.user_ok):.3f} sat={np.mean(e.satisfaction):.3f}")
