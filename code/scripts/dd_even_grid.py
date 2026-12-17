# -*- coding: utf-8 -*-
"""直接扫 (rho, kappa, g) 全网格，用 4 seed×100 步与 dd_bench 同口径，
回答"Even 在 rho/kappa 上到底有多好的上界"，并锁定 SCA-BCD 的真实对手。"""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy
from src.runner import evaluate_policy

cfg = load_config("configs/default.yaml")
K, speed, steps = 8, 50.0, 100
seeds = list(range(2000, 2004))
rows = []
for rm, km, gm in itertools.product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                                    (0.35, 0.5, 0.65, 0.8, 0.9),
                                    (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65)):
    rs = []
    for s in seeds:
        r = evaluate_policy(EvenPolicy(rm, km, gm), cfg, K, speed, "RSMA-Sem",
                            steps=steps, seed=s, freeze=True,
                            override={"fixed_share": float(gm)})
        rs.append(r)
    m = {k: float(np.mean([r[k] for r in rs]))
         for k in ("reward", "uok_rate", "s_se_net", "min_sat", "jain", "fid", "violation")}
    m.update(rho=rm, kappa=km, g=gm)
    rows.append(m)

rows.sort(key=lambda d: -d["reward"])
print("== Top 15 (rho, kappa, g) ==")
for d in rows[:15]:
    print(f"rho {d['rho']:.2f} kap {d['kappa']:.2f} g {d['g']:.2f} | reward {d['reward']:.4f}"
          f" uok {d['uok_rate']:.3f} sse {d['s_se_net']:.0f} msat {d['min_sat']:.3f}"
          f" jain {d['jain']:.3f} viol {d['violation']:.3f}")
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "even_grid", "grid.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
keys = list(rows[0].keys())
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    f.write(",".join(keys) + "\n")
    for d in rows:
        f.write(",".join(str(d[k]) for k in keys) + "\n")
print("落盘", out)
