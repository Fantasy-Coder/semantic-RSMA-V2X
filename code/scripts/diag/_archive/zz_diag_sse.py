# -*- coding: utf-8 -*-
"""S-SE 口径复核：同一批 seed/时隙下，把分子/分母各项拆开打印。

只读诊断，不改环境。目的：判断"开公共流后 S-SE 反而低于关公共流"
到底是 (a) 分母多计了 1 份时频，还是 (b) 分子被 min(prv+G, U) 截断。
"""
import sys, os
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import TiltedEvenPolicy

K = 8
N_SEED = 4
STEPS = 60


def run(cfg, g, rho, seeds, policy_cls=TiltedEvenPolicy):
    env = RSMAV2XEnv(cfg, seed=0)
    agg = dict(sse_net=0.0, num=0.0, den=0.0, res_c=0.0, ok=0.0,
               com_units=0.0, prv_units=0.0, sat=0.0)
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol = policy_cls(rho_mid=rho) if policy_cls is TiltedEvenPolicy else policy_cls()
        pol.reset()
        for _ in range(STEPS):
            a = pol.act(obs, env)
            obs, r, done, info = env.step(a, method=RSMAV2XEnv.METHOD_RSMA_SEM)
            agg["sse_net"] += info.s_se_net
            agg["ok"] += info.ok_rate
            agg["den"] += 1.0 if info.p_public > 0.0 and info.g_s > 1e-9 else 0.0
            agg["num"] += float(np.sum(info.fidelity * info.semantic_rate))
            if done:
                break
    n = N_SEED * STEPS
    for k in agg:
        agg[k] /= n
    return agg


def main():
    cfg = load_config("configs/default.yaml")
    seeds = list(range(N_SEED))
    print(f"K={K}, seeds={seeds}, steps={STEPS}")
    print(f"{'g':>5} {'rho':>5} | {'old_sse':>9} {'ok':>6} {'num(单位)':>10} "
          f"{'den/T':>7} {'num/den':>8}")
    for g in (0.0, 0.25, 0.5, 0.75):
        for rho in (0.2, 0.4, 0.6):
            a = run(cfg, g, rho, seeds)
            print(f"{g:5.2f} {rho:5.2f} | {a['sse_net']:9.5f} {a['ok']:6.3f} "
                  f"{a['num']:10.4f} {a['den']:7.3f} {a['num']/max(a['den'],1e-9):8.4f}")


if __name__ == "__main__":
    main()
