# -*- coding: utf-8 -*-
"""g=0 时 uok=0 的逐约束拆解（psuc 改为"整包一帧"口径后重测）。

对每个 seed 逐拍统计四条硬约束各自过不过，并对最弱用户打印逐项数值。
区别 g=0 与 g=0.25 的差异来源：
  sat   = 私有流本拍搬运量 / 包长
  delay = t_enc + t_tx + 补发轮数·T
  rel   = psuc >= stop_prob（整包一帧能否解对）
  rate  = rate_sem >= min_rate
"""
import _bootstrap  # noqa: F401
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
SEEDS = list(range(6))
STEPS = 60
CFG = load_config("configs/default.yaml")


def probe(g, rho):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = dict(sat=0.0, delay=0.0, psuc=0.0, rate=0.0, uok=0.0,
               psuc_m=0.0, rate_m=0.0, sat_m=0.0, del_m=0.0, fid=0.0,
               worst_snr=0.0, worst_psuc=0.0, worst_rate=0.0, worst_sat=0.0,
               worst_del=0.0, cap=0.0)
    n = 0
    for sd in SEEDS:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env),
                                          method=RSMAV2XEnv.METHOD_RSMA_SEM)
            env._dbg_psuc = getattr(env, "_dbg_psuc", None)
            # 逐用户饱和率由 owed_units / num_units 还原（cap 已含 N−G 口径）
            sat = np.clip(np.asarray(info.owed_units) / max(env.num_units, 1e-9), 0.0, 1.0)
            delay = np.asarray(info.delay_ms) * 1e-3
            psuc = info.success_prob
            rate = info.rate_sem
            sat_ok = sat >= 1.0 - 1e-6
            del_ok = delay <= env.deadline_s
            ps_ok = psuc >= env.stop_prob - 1e-9
            rt_ok = rate >= env.min_rate - 1e-9
            acc["sat"] += float(np.mean(sat_ok))
            acc["delay"] += float(np.mean(del_ok))
            acc["psuc"] += float(np.mean(ps_ok))
            acc["rate"] += float(np.mean(rt_ok))
            acc["uok"] += float(np.mean(sat_ok & del_ok & ps_ok & rt_ok))
            acc["psuc_m"] += float(np.mean(psuc))
            acc["rate_m"] += float(np.mean(rate))
            acc["sat_m"] += float(np.mean(sat))
            acc["del_m"] += float(np.mean(delay)) * 1e3
            acc["fid"] += float(np.mean(info.fidelity))
            j = int(np.argmin(info.rate_sem))
            acc["worst_snr"] += float(10 * np.log10(max(env.channel.snr_linear(1.0)[j], 1e-12)))
            acc["worst_psuc"] += float(psuc[j])
            acc["worst_rate"] += float(rate[j])
            acc["worst_sat"] += float(sat[j])
            acc["worst_del"] += float(delay[j]) * 1e3
            acc["cap"] += float(getattr(env, "_dbg_psuc_last_cap", env.N_private))
            n += 1
            if done:
                break
    for k in acc:
        acc[k] /= n
    return acc


def line(tag, a):
    print(f"{tag:22s} uok={a['uok']:5.3f} | sat={a['sat']:5.3f} del={a['delay']:5.3f} "
          f"psuc={a['psuc']:5.3f} rate={a['rate']:5.3f} | e2e sat={a['sat_m']:5.3f} "
          f"del={a['del_m']:5.1f}ms psuc={a['psuc_m']:5.3f} rate={a['rate_m']:5.3f} "
          f"fid={a['fid']:5.3f}")
    print(f"{'':22s}   worst: snr={a['worst_snr']:6.1f}dB sat={a['worst_sat']:5.3f} "
          f"del={a['worst_del']:5.1f}ms psuc={a['worst_psuc']:5.3f} rate={a['worst_rate']:6.3f}")


if __name__ == "__main__":
    print(f"K={K} seeds={SEEDS} steps={STEPS} ρ 外生；psuc 口径=整包一帧、块长=码字实际占块")
    print("前四列=各条硬约束的逐用户通过率；后五列=各量的均值")
    for g in (0.0, 0.25, 0.5):
        for rho in (0.2, 0.4, 0.6):
            line(f"g={g:.2f} ρ={rho:.1f}", probe(g, rho))
        print()
