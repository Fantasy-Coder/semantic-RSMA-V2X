"""临时诊断：g_s>0 且关公共流时，私有流为什么几乎传不完（逐项拆开看）。"""
import os
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, load_config

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)
K = 8

for g in (0.0, 0.25, 0.5):
    env.seed = 1000
    env.reset(K, speed_kmh=50, override={"shared_ratio": g, "common_block_share": 0.0})
    G, Np = env._partition()
    a = np.zeros(env.act_dim)
    par = env.decode_action(env._repair(a))
    info = env.evaluate(env._repair(a), method="RSMA-Sem")
    p_enc = env.sem.compute_power(par["kappa"])
    p_comp = p_enc * par["w"]
    p_tx = max(env.p_max - float(np.sum(p_comp)), 1e-4)
    snr0 = env.channel.snr_linear(1.0)
    from src.rsma import rsma_sinr
    sinr_c, sinr_p = rsma_sinr(snr0, 0.0, p_tx * par["beta"], par["w"])
    rate = env.sem.bit_rate_bps_hz(env._to_band(sinr_p, par["w"]), par["w"])
    t_enc = env.sem.encoding_delay_s(par["kappa"])
    owed = env.sem.delivered_units(par["kappa"], rate, t_enc, n_units=Np)
    print(f"--- g={g}  N={env.num_units} G={G} Np={Np}")
    print(f"  rho={float(par['rho']):.3f} kappa={np.round(par['kappa'],3)}")
    print(f"  w={np.round(par['w'],3)} beta_sum={float(np.sum(par['beta'])):.3f}")
    print(f"  snr0_dB={np.round(10*np.log10(snr0),1)}")
    print(f"  sinr_p_dB={np.round(10*np.log10(np.maximum(sinr_p,1e-12)),1)}")
    print(f"  rate(bps/Hz)={np.round(rate,3)}")
    print(f"  t_enc_ms={np.round(t_enc*1e3,2)}  usable_ms={(env.slot_s-t_enc).min()*1e3:.2f}")
    print(f"  owed={np.round(owed,2)}  owed>=Np? {np.all(owed >= Np)}")
    print(f"  info.owed={np.round(info.owed_units,2)} delay_ms={np.round(info.delay_ms,1)}")
    print(f"  user_ok={info.user_ok.astype(int)} sat={np.round(info.satisfaction,2)}")
    print(f"  psuc={np.round(info.success_prob,3)} rate_sem={np.round(info.rate_sem,3)} min_rate={env.min_rate}")
