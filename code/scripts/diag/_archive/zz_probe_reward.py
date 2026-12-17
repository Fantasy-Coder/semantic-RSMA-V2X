"""奖励分解探针：把 reward 的 0.55·sse_norm + 0.35·uok − 0.10·violation 逐项打出，
并用物理先验网格搜索一个"更聪明"的常数策略，判断 PPO 离可达上界有多远。

用途：回答"PPO 是不是已经学会了、还是还在原地打转"。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, EvenPolicy, load_config

cfg = load_config()
seeds = (1000, 1234, 2024, 777)


def reward_terms(info, env):
    cap = env.num_units * env.K / env.slot_s
    return (0.55 * min(info.s_se_net / cap, 1.0),
            0.35 * float(np.mean(info.user_ok)),
            -0.10 * info.violation)


def run_const(rho, kappa, beta_mode="even", w_mode="even", nsteps=60):
    """在一组 seed 上跑常数动作，返回均值 reward 与分项。"""
    rows = []
    for s in seeds:
        e = RSMAV2XEnv(cfg, seed=s)
        obs = e.reset(8, 50.0)
        e.freeze(True)
        K = e.K
        # 反解 sigmoid
        rho_raw = np.log((rho - e.rho_min) / (e.rho_max - rho))
        a = np.zeros(e.act_dim)
        a[0] = rho_raw
        kk = min(kappa, 0.999)
        a[1:1 + K] = np.log((kk - 0.25) / (1.0 - kk))
        if beta_mode == "snr":
            snr0 = np.maximum(e.channel.snr_linear(1.0), 1e-12)
            a[1 + K:1 + 2 * K] = -np.log(snr0)          # softmax 后 ∝ 1/γ0（弱用户多给功率）
        if w_mode == "snr":
            snr0 = np.maximum(e.channel.snr_linear(1.0), 1e-12)
            a[1 + 2 * K:1 + 3 * K] = -np.log(snr0)
        acc = []
        for _ in range(nsteps):
            o, r, done, info = e.step(a, method=e.METHOD_RSMA_SEM)
            acc.append((r,) + reward_terms(info, e) + (info.s_se_net,))
            if done:
                e.reset(8, 50.0)
                e.freeze(True)
        m = np.mean(np.array(acc), axis=0)
        rows.append(m)
    m = np.mean(np.array(rows), axis=0)
    return m


print("列：reward | 0.55·sse_norm | 0.35·uok | penalty | S-SE")
m = run_const(0.15, 1.0)
print(f"Even-const    rho=.15 k=1.00  {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[3]:+.4f} | {m[4]:8.1f}")

best = None

for rho in (0.40, 0.50, 0.60, 0.70, 0.80):
    for kap in (0.85, 0.9, 0.95, 1.0):
        for bm in ("even",):
            for wm in ("even", "snr"):
                m = run_const(rho, kap, bm, wm)
                tag = f"rho={rho:.2f} k={kap:.2f} b={bm:4s} w={wm:4s}"
                print(f"{tag}  {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[3]:+.4f} | {m[4]:8.1f}")
                if best is None or m[0] > best[0]:
                    best = (m[0], tag)
print(f"\n最佳常数策略: {best[1]}  reward={best[0]:.4f}")
