# -*- coding: utf-8 -*-
"""v2x_expand_seed_prep.py —— 扩种子（seed ≥ 2004）：生成信道缓存 + 重校准标量 ρ 候选。

目的：把主表的统计单元从 4 seed 扩到 20+ seed。对每个新 seed 复刻原 cache 的生成 recipe：
  env = ZhaoSemanticEnv(cfg, seed=seed)
  for ep in range(4):
      env.reset(K=8, speed_kmh=50.0)
      h_rng = np.random.default_rng(20261218 + seed*100 + ep)
      for t in range(30):
          g = env.channel.snr_linear(1.0);  h = zb.make_channel(g, rng=h_rng, M=4)
          env.channel.step(env.slot_s)

对每个状态重算重校准标定 (p0=0.04, c_min=1e7) 下的三个标量解 ρ 候选：
  PSCom-RSMA+ (ref) / PSCom-SDMA / PSCom-NOMA-B   （用 zhao_v2x_recal_main.solve_scheme）

输出 npz：step, seed, episode, t, gamma0, h, rho_rsmaplus, rho_sdma, rho_noma_b,
          sum_rsmaplus, sum_sdma, sum_noma_b
（与原 cache.npz 键名兼容；不含 rho_rsma_alg1 等旧键）
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import load_config  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from zhao_v2x_recal_main import solve_scheme  # noqa: E402

H_SEED_BASE = 20261218
SCHEMES = {"rsmaplus": "PSCom-RSMA+ (ref)", "sdma": "PSCom-SDMA", "noma_b": "PSCom-NOMA-B"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="e.g. 2004,2005,...")
    ap.add_argument("--tag", default="zhao_expand_seeds")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_path = args.out or os.path.join(CODE, "results", args.tag,
                                        f"cache_seeds_{seeds[0]}_{seeds[-1]}.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cfg = load_config(os.path.join(CODE, "configs", "v2x_los.yaml"))
    p = ZhaoParams(p0=0.04, c_min=1e7)
    p.M = 4

    arr = {k: [] for k in ["step", "seed", "episode", "t", "gamma0", "h",
                           "rho_rsmaplus", "rho_sdma", "rho_noma_b",
                           "sum_rsmaplus", "sum_sdma", "sum_noma_b"]}

    step = 0
    t0 = time.time()
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        for ep in range(args.episodes):
            env.reset(args.K, args.speed)
            h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + ep)
            for t in range(env.episode_len):
                g = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                h = zb.make_channel(g, rng=h_rng, M=int(p.M))
                arr["step"].append(step); arr["seed"].append(seed)
                arr["episode"].append(ep); arr["t"].append(t)
                arr["gamma0"].append(g); arr["h"].append(h)
                for key, scheme in SCHEMES.items():
                    sol = solve_scheme(p, g, scheme)
                    if sol is None:
                        raise RuntimeError(f"scalar infeasible: seed {seed} ep {ep} t {t} {scheme}")
                    arr[f"rho_{key}"].append(np.asarray(sol["rho"], dtype=float))
                    arr[f"sum_{key}"].append(float(sol["sum_c"]))
                env.channel.step(env.slot_s)
                step += 1
                if step % 30 == 0:
                    print(f"[expand-prep {step:4d}] seed={seed} ep={ep} t={t} "
                          f"elapsed {time.time()-t0:.0f}s", flush=True)
        print(f"[expand-prep] seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

    for k in arr:
        arr[k] = np.asarray(arr[k])
    np.savez_compressed(out_path, **arr)
    print(f"[expand-prep] saved {out_path}  n={step}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
