# -*- coding: utf-8 -*-
"""临时诊断：freeze 改为重放后，车速是否生效？两方法是否仍同信道？"""
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, EvenPolicy, TiltedEvenPolicy, build_cfg_from_args, get_parser

cfg = build_cfg_from_args(get_parser("diag").parse_args([]))


def trace(pol, v, K=8, seed=1000, steps=6):
    env = RSMAV2XEnv(cfg, seed=seed)
    obs = env.reset(K, v)
    env.freeze(True)
    pol.reset()
    out = []
    for _ in range(steps):
        a = pol.act(obs, env, deterministic=True)
        obs, r, done, info = env.step(a)
        out.append((float(np.round(env.channel.pos[0].sum(), 4)), float(r)))
    return out


for v in (20.0, 50.0, 100.0):
    tr = trace(EvenPolicy(), v)
    print(f"v={v:5.1f} Even    ", " ".join(f"{p:.2f}/{r:.4f}" for p, r in tr))

# 跨方法同信道一致性：同 seed、同 v 下两策略每步的位置序列必须逐位相同
a = trace(EvenPolicy(), 80.0)
b = trace(TiltedEvenPolicy(), 80.0)
same = all(x[0] == y[0] for x, y in zip(a, b))
print("跨方法位置序列一致:", same)
