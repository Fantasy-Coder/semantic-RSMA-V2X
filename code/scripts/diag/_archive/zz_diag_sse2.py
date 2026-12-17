# -*- coding: utf-8 -*-
"""单状态拆解：同一时隙、同一批 seed 下，比较几种 S-SE 定义。

口径（分子 = 送达的有效语义单元数，分母 = 占用时频，单位：时隙×全带宽）：
  A  "公共流付出 1 份" : (prv + com) / (1 + 1[公共流有内容])
  B  "公共流免费"       : (prv + com) / 1
  C  "饱和 + 付出 1 份" : min(prv+com, U)·1[达标] / (1 + 1[公共流有内容])
  D  "饱和 + 免费"      : min(prv+com, U)·1[达标] / 1

g=0（公共流不承载基座）时 A≡C、B≡D，与 OMA/NOMA 同口径。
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
N_UNIT = 30.0
CFG = load_config("configs/default.yaml")


def probe(g, method, seeds, rho=0.4):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    rows = []
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            env.step(pol.act(obs, env), method=method)
            rows.append((env._dbg_prv.copy(), env._dbg_com.copy(),
                         env._dbg_ok.copy(), env._dbg_R_c))
    return rows


def summarize(rows):
    A = B = C = D = 0.0
    ok = 0.0
    for prv, com, uok, rc in rows:
        tot = float(prv.sum() + com.sum())
        sat = float((np.clip(prv + com, 0.0, N_UNIT) * uok).sum())
        den = 1.0 + rc
        A += tot / den
        B += tot
        C += sat / den
        D += sat
        ok += float(uok.mean())
    n = float(len(rows))
    return dict(A=A / n, B=B / n, C=C / n, D=D / n, ok=ok / n)


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} N={N_UNIT} seeds={seeds} steps={STEPS}  (EvenPolicy, rho=0.4)")
    print(f"{'method':10s} {'g':>5} | {'ok':>6} {'A':>8} {'B':>8} {'C':>8} {'D':>8}")
    combos = [("RSMA-Sem", g) for g in (0.0, 0.25, 0.5, 0.75)]
    combos += [("NOMA-Sem", 0.0), ("OMA-Sem", 0.0), ("RSMA-Bit", 0.0)]
    for method, g in combos:
        s = summarize(probe(g, method, seeds))
        print(f"{method:10s} {g:5.2f} | {s['ok']:6.3f} {s['A']:8.3f} "
              f"{s['B']:8.3f} {s['C']:8.3f} {s['D']:8.3f}")


if __name__ == "__main__":
    main()
