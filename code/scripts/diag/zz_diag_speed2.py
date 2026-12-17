# -*- coding: utf-8 -*-
"""临时诊断：步数翻倍，看结果是否每两步重复一次。"""
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, EvenPolicy, build_cfg_from_args, get_parser

cfg = build_cfg_from_args(get_parser("diag").parse_args([]))
env = RSMAV2XEnv(cfg, seed=1000)
obs = env.reset(8, 50.0)
env.freeze(True)
pol = EvenPolicy()
pol.reset()
for i in range(8):
    a = pol.act(obs, env, deterministic=True)
    obs, r, done, info = env.step(a)
    print(f"step{i}: t={env.t} time={env.channel.time} pos0sum={env.channel.pos[0].sum():.4f} r={r:.4f}")
