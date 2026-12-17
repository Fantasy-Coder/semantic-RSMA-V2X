# -*- coding: utf-8 -*-
"""分解：g>0 时吞吐下降的根源。

g>0 时每个用户的"欠账"被拆成
    私有流搬 N−G 个（饱和单元 N−G，SINR 不变、带宽不变）
  + 公共流搬 G 个（饱和单元 G，组播 SINR = min_k γ_c,k）
总可达吞吐 = (N−G)·sat_p + G·sat_c ≤ N，而 g=0 时是 N·sat_p。

本脚本对同一批 seed 逐时隙打印 sat_p / sat_c / 以及总吞吐，
看公共流是否真的"不如私有流"（sat_c < sat_p 则是组播门槛的代价）。
"""
import sys, os
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
N_SEED = 4
STEPS = 60
CFG = load_config("configs/default.yaml")


def probe(g, seeds, rho=0.4):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = dict(sat_p=0.0, sat_c=0.0, tot=0.0, ok=0.0, G=0.0, Np=0.0, cm_rate=0.0)
    n = 0
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env), method=RSMAV2XEnv.METHOD_RSMA_SEM)
            acc["G"] += env.G_shared
            acc["Np"] += env.N_private
            acc["cm_rate"] += info.common_rate
            prv, com = env._dbg_prv, env._dbg_com
            N = env.num_units
            Gs, Np = env.G_shared, env.N_private
            if Np > 0:
                acc["sat_p"] += float(np.mean(np.minimum(prv, Np) / Np))
            if Gs > 0:
                acc["sat_c"] += float(np.minimum(com.mean(), Gs) / Gs)
            acc["tot"] += float(prv.sum() + com.sum()) / N / K
            acc["ok"] += info.ok_rate
            n += 1
            if done:
                break
    for k in acc:
        acc[k] /= n
    return acc


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} seeds={seeds} steps={STEPS} rho=0.4")
    print(f"{'g':>5} | {'G':>5} {'N-G':>5} | {'sat_p':>6} {'sat_c':>6} "
          f"{'tot/N':>6} | {'ok':>6} {'C_c(bps/Hz)':>11}")
    for g in (0.0, 0.25, 0.5, 0.75, 0.9):
        a = probe(g, seeds)
        sc = f"{a['sat_c']:6.3f}" if a["G"] > 0 else "     -"
        print(f"{g:5.2f} | {a['G']:5.2f} {a['Np']:5.2f} | {a['sat_p']:6.3f} {sc} "
              f"{a['tot']:6.4f} | {a['ok']:6.3f} {a['cm_rate']:11.4f}")


if __name__ == "__main__":
    main()
