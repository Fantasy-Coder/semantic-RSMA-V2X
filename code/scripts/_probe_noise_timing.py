# -*- coding: utf-8 -*-
"""_probe_noise_timing.py —— 定位噪声扫描为何慢（按噪声点计时）。"""
import sys
import time

import numpy as np

sys.path.insert(0, r"E:\Graduation_project\mid-term-v2\code")
sys.path.insert(0, r"E:\Graduation_project\mid-term-v2\code\scripts")

from src import load_config
from src.zhao import ZhaoParams
from src.zhao_env import ZhaoSemanticEnv
from src import zhao_beam as zb
from scripts.recheck_2x2_multistart_v2 import PG_C, PG_A, PC_INITS
from scripts.exp_noise_sweep import _lineage, _sigma2, _nonsem

CONFIG = r"E:\Graduation_project\mid-term-v2\code\configs\v2x_los.yaml"
C_MIN = 5.0e6
H_SEED_BASE = 20261220

K, M, seed = 8, 4, 3000
cfg = load_config(CONFIG)
cfg["scenario"]["n_antennas"] = int(M)
f_min_base = float(ZhaoParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M,
                              P_max=1.0).load(np.array([0.25]))[0])
p0_base = float(0.6 / (K * f_min_base))
env = ZhaoSemanticEnv(cfg, seed=seed)
env.p = ZhaoParams(p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0)
env.reset(K, 50.0)
g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
h = zb.make_channel(g0, rng=np.random.default_rng(H_SEED_BASE + seed * 100 + K * 10 + M), M=M)

for dbm in [-117.0, -107.0, -97.0, -87.0, -77.0, -67.0]:
    s2 = _sigma2(dbm)
    p = ZhaoParams(p0=p0_base, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=M, P_max=1.0)
    W0 = zb.mrt_realized(g0, h, np.full(K, 0.25), rho_c=0.2, params=p)["W"]
    t = time.time()
    b = _lineage(h, np.full(K, 0.25), W0, "rsma", p, K, M, 0.25, 50e6, s2)
    dt = time.time() - t
    print(f"noise {dbm}: RSMA 1-start lineage: {dt:.1f}s  value={b['value'] if b else None}", flush=True)
    t = time.time()
    ns = _nonsem(h, g0, K, M, p, s2)
    print(f"noise {dbm}: NonSem 7-start: {time.time()-t:.1f}s value={ns}", flush=True)
