# -*- coding: utf-8 -*-
"""临时探针：OMA-Sem 在 g>0 时 uok 恒为 0 的逐约束拆解。

与 zz_diag_uok.py 同口径，只把 method 换成 METHOD_OMA_SEM，
用来判断 OMA 的 0 是物理事实还是又一个会计错误。
"""
import _bootstrap  # noqa: F401
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
SEEDS = list(range(4))
STEPS = 60
CFG = load_config("configs/default.yaml")


def probe(method, g, rho):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = dict(sat=0.0, delay=0.0, psuc=0.0, rate=0.0, uok=0.0,
               owed=0.0, cap=0.0, psuc_m=0.0, rate_m=0.0, delay_m=0.0)
    r_all, d_all = [], []
    n = 0
    for sd in SEEDS:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env, deterministic=True),
                                          method=method)
            n += 1
            GI = 1.0 - 1e-6
            cap = max(env.N_private, 1e-9)
            sat = np.clip(np.asarray(info.owed_units) / cap, 0.0, 1.0)
            delay = np.asarray(info.delay_ms) * 1e-3
            psuc = np.asarray(info.success_prob)
            rate = np.asarray(info.rate_sem)
            acc["sat"] += float(np.mean(sat >= GI))
            acc["delay"] += float(np.mean(delay <= env.deadline_s))
            acc["psuc"] += float(np.mean(psuc >= env.stop_prob - 1e-9))
            acc["rate"] += float(np.mean(rate >= env.min_rate - 1e-9))
            acc["uok"] += float(info.ok_rate)
            acc["owed"] += float(np.mean(info.owed_units))
            acc["cap"] += cap
            acc["psuc_m"] += float(np.mean(psuc))
            acc["rate_m"] += float(np.mean(rate))
            acc["delay_m"] += float(np.mean(delay)) * 1e3
            r_all.append(rate)
            d_all.append(delay * 1e3)
            if done:
                break
    for k in acc:
        acc[k] /= max(n, 1)
    r_cat = np.concatenate(r_all)
    d_cat = np.concatenate(d_all)
    acc["r_q"] = np.percentile(r_cat, [10, 50, 90])
    acc["d_q"] = np.percentile(d_cat, [10, 50, 90])
    acc["rate_ok_q"] = float((r_cat >= env.min_rate - 1e-9).mean())
    return acc


print(f"K={K} seeds={SEEDS} steps={STEPS}  deadline={RSMAV2XEnv(CFG).deadline_s*1e3:.1f}ms"
      f" min_rate={RSMAV2XEnv(CFG).min_rate} stop={RSMAV2XEnv(CFG).stop_prob}")
print(f"{'method':>9} {'g':>5} {'rho':>4} | {'uok':>6} {'sat':>6} {'del':>6} "
      f"{'psuc':>6} {'rate':>6} | {'owed':>6} {'cap':>6} {'psuc_m':>7} {'rate_m':>7} {'del_m':>6}")
for method, tag in ((RSMAV2XEnv.METHOD_RSMA_SEM, "RSMA"),
                    (RSMAV2XEnv.METHOD_OMA_SEM, "OMA")):
    for g in (0.0, 0.25, 0.5):
        for rho in (0.4,):
            a = probe(method, g, rho)
            print(f"{tag:>9} {g:5.2f} {rho:4.1f} | {a['uok']:6.3f} {a['sat']:6.3f} "
                  f"{a['delay']:6.3f} {a['psuc']:6.3f} {a['rate']:6.3f} | "
                  f"{a['owed']:6.2f} {a['cap']:6.2f} {a['psuc_m']:7.3f} "
                  f"{a['rate_m']:7.3f} {a['delay_m']:6.2f}")
            q = a["r_q"]
            dq = a["d_q"]
            print(f"{'':>9}       | rate p10/p50/p90 = {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}"
                  f"  delay {dq[0]:.1f}/{dq[1]:.1f}/{dq[2]:.1f} ms")
    print()
