# -*- coding: utf-8 -*-
"""诊断：g>0 时“开公共流”的结构性收益从哪儿来、为什么 S-SE 反而掉。

逐时隙打印（EvenPolicy，固定 rho / g）：
  sat_p  = min(prv_p, N−G)/(N−G)      私有流饱和度（自己的增量搬完了吗）
  sat_c  = min(owed_c, G)/G           公共流饱和度（基座搬完了吗）
  frac   = (prv+com)_有效 / N         每用户平均有效单元占比（S-SE 分子/N）
  t_ok   = 只考虑“私有流自己搬 N 个”时能否在 20ms 内传完（无基座帮助）
这样就能看出：基座是“救时延”还是“救保真度”，
以及公共流是不是因为最弱成员而拖慢了整体。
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


def probe(g, rho, seeds):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = dict(sat_p=0.0, sat_c=0.0, frac=0.0, ok=0.0, fid=0.0, fid_c=0.0,
               prv=0.0, com=0.0, G=0.0, Np=0.0, r_c=0.0)
    n = 0
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env), method=RSMAV2XEnv.METHOD_RSMA_SEM)
            N, Gs, Np = env.num_units, env.G_shared, env.N_private
            prv, com = env._dbg_prv, env._dbg_com
            if Np > 1e-9:
                acc["sat_p"] += float(np.mean(np.minimum(prv, Np) / Np))
            if Gs > 1e-9:
                acc["sat_c"] += float(min(env._dbg_owed_c, Gs) / Gs)
            acc["frac"] += float((prv + com).sum()) / (N * K)
            acc["ok"] += info.ok_rate
            acc["fid"] += float(env._dbg_fid.mean())
            acc["fid_c"] += float(env._dbg_fid_c)
            acc["prv"] += float(prv.sum()) / (N * K)
            acc["com"] += float(com.sum()) / (N * K)
            acc["G"] += Gs
            acc["Np"] += Np
            acc["r_c"] += float(info.common_rate)
            n += 1
            if done:
                break
    for k in acc:
        acc[k] /= n
    return acc


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} seeds={seeds} steps={STEPS} (EvenPolicy)")
    print(f"{'g':>5} {'rho':>5} | {'G':>5} {'N-G':>5} | {'sat_p':>6} {'sat_c':>6} "
          f"| {'prv/N':>6} {'com/N':>6} {'fid':>6} {'fid_c':>6} | {'ok':>6} {'r_c':>6}")
    for g in (0.0, 0.25, 0.5, 0.75):
        for rho in (0.2, 0.4):
            a = probe(g, rho, seeds)
            sc = f"{a['sat_c']:6.3f}" if a["G"] > 1e-9 else "     -"
            fc = f"{a['fid_c']:6.3f}" if a["G"] > 1e-9 else "     -"
            print(f"{g:5.2f} {rho:5.2f} | {a['G']:5.2f} {a['Np']:5.2f} | {a['sat_p']:6.3f} {sc} "
                  f"| {a['prv']:6.4f} {a['com']:6.4f} {a['fid']:6.3f} {fc} | "
                  f"{a['ok']:6.3f} {a['r_c']:6.4f}")


if __name__ == "__main__":
    main()
