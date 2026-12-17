# -*- coding: utf-8 -*-
"""单时隙 URLLC 链路核算：一帧能不能解对？（K=8，逐用户打印，g=0 / g>0 两列）。

口径（2026-12-18 第 3 轮定稿，前两轮均被推翻，见 env._block 注释）：
  一帧 = 该流**整包**，帧长 L = cap·β·κ 比特；
  块长 n = 该码字真实占用的符号数（私有块 B·w_k·T，公共/NOMA 块 B·T）；
  码率 R_emit = L / n（分子分母同一个块，噪声只占该块的 w_k·N0）；
  ε ≈ Q( (log2(1+子带SINR) − R_emit)·sqrt(n/V) )，psuc = 1−ε。

逐项打印：
  γ0     全带宽单位功率 SNR（dB，仅作参照）
  γ_band 子带 SINR σ/w（dB）——有限块长公式真正用的量
  n_blk  块长（Hz·s）
  R_fr   本帧码率（bps/Hz，本块口径）
  C_band log2(1+γ_band)
  psuc   info.success_prob
  rate   约束④口径谱效 rate_sem 及其是否达标
"""
import _bootstrap  # noqa: F401
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
CFG = load_config("configs/default.yaml")


def probe(g, rho=0.4, steps=6):
    env = RSMAV2XEnv(CFG, seed=1000)
    env._dbg_psuc = {}
    obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    pol.reset()
    for _ in range(steps):
        obs, r, done, info = env.step(pol.act(obs, env))
    return env, info


def show(g, rho=0.4):
    env, info = probe(g, rho)
    sem = env.sem
    d = env._dbg_psuc
    snr0 = env.channel.snr_linear(1.0)
    r_frame = np.asarray(d["r_emit"], dtype=float)
    blk = np.asarray(d["blk"], dtype=float)
    cap_units = float(d["cap"])
    w = info.bandwidth
    gamma_band = snr0 / np.maximum(w, 1e-9)
    gdp = 10 * np.log10(np.maximum(snr0, 1e-12))
    print(f"=== g={g:.2f}  ρ={rho:.2f}  |  G={env.G_shared:.0f}  N_priv={env.N_private:.0f}  "
          f"cap={cap_units:.0f}  |  r_c={info.common_rate:.4f}  "
          f"ρ_c={info.fidelity_common:.3f}")
    print(f"{'k':>2} {'γ0':>7} {'γ_band':>7} {'w_k':>5} {'n_blk':>7} {'R_fr':>6} "
          f"{'C_band':>6} {'psuc':>6} {'rate':>7} {'ρ_k':>5} {'ok':>3}")
    for k in np.argsort(snr0):
        print(f"{k:>2} {gdp[k]:>7.2f} {10*np.log10(max(gamma_band[k],1e-12)):>7.2f} "
              f"{w[k]:>5.3f} {blk[k]:>7.0f} {r_frame[k]:>6.3f} "
              f"{np.log2(1+gamma_band[k]):>6.3f} {info.success_prob[k]:>6.3f} "
              f"{info.rate_sem[k]:>7.4f} {info.fidelity[k]:>5.3f} "
              f"{'OK' if info.user_ok[k] else 'X':>3}")
    print(f"赤字 max(R_fr − C_band) = {np.max(r_frame - np.log2(1+gamma_band)):+.3f} bps/Hz"
          f"   |  psuc 均值 {np.mean(info.success_prob):.3f}"
          f"   |  达标用户 {int(np.sum(info.user_ok))}/{K}")
    print()


if __name__ == "__main__":
    for g in (0.0, 0.25):
        show(g)
