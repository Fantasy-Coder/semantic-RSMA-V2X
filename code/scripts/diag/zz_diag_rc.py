# -*- coding: utf-8 -*-
"""公共流速率 r_c 的瓶颈定位（直接调 rsma_sinr + 环境内部函数复算）。

对同一时隙逐用户打印：
  γ_in,k / γ_out,k / C_c,k 以及 r_c = min_k C_c,k 是谁决定的。
"""
import sys, os
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy
from src.rsma import rsma_sinr

K = 8
CFG = load_config("configs/default.yaml")

env = RSMAV2XEnv(CFG, seed=0)
obs = env.reset(K, speed_kmh=50, override={"fixed_share": 0.5})
pol = EvenPolicy(rho_mid=0.4, g_mid=0.5)
for _ in range(8):
    obs, r, done, info = env.step(pol.act(obs, env), method=RSMAV2XEnv.METHOD_RSMA_SEM)

w = info.bandwidth
snr0 = env.channel.snr_linear(1.0)
p_c = info.p_public
beta = info.p_private / max(1.0 - info.rho, 1e-9) / 1.0
sinr_c, sinr_p = rsma_sinr(snr0, p_c, info.p_private, w,
                           leakage=env.leakage, sic_imperfection_db=env.sic_db)
g_in = sinr_c / np.maximum(w, 1e-9)
g_out = p_c * snr0
C_in = w * np.log2(1.0 + g_in)
C_out = (1.0 - w) * np.log2(1.0 + g_out)
C = C_in + C_out
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("rho=", round(info.rho, 3), "p_c=", round(p_c, 3), "r_c(报告)=", round(info.common_rate, 4))
print("snr0 dB :", np.round(10 * np.log10(snr0), 2))
print("w       :", w)
print("gamma_p dB:", np.round(10 * np.log10(np.maximum(sinr_p, 1e-12)), 2))
print("g_in dB :", np.round(10 * np.log10(np.maximum(g_in, 1e-12)), 2))
print("g_out dB:", np.round(10 * np.log10(np.maximum(g_out, 1e-12)), 2))
print("C_in    :", C_in)
print("C_out   :", C_out)
print("C_c,k   :", C, "  min @ user", int(np.argmin(C)))
