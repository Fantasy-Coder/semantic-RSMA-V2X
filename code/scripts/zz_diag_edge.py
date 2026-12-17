# -*- coding: utf-8 -*-
"""
zz_diag_edge.py —— Tilted-Even 高 S-SE 的来源诊断
================================================================================
现象：K=8、eval_main_K8 中 RSMA-Sem/Tilted-Even 的 S-SE ≈ 13635，
      PPO 只有 4114（3.3×），但 uok 两者接近（0.772 vs 0.755）。
想弄清：S-SE 的差距来自哪里？是真实的调度优势，还是退化解？

做法：同一冻结信道、同一 seed，逐步记录
   · w_k、子带 SINR、私有/公共可达速率（bit_rate / rate_sem）
   · 送达量 owed（是否被 N 截断）、保真度、达标与否
   · 有效量 eff = owed·fid·1[ok]
并分解：
   (A) 被截断的余量 Σ max(r_k·B·(T−T_enc)/(βκ) − N, 0)
   (B) 有效量的构成：按"是否达标"拆分
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, TiltedEvenPolicy, EvenPolicy, load_config

K = 8


def trace(policy, steps=40, seed=1000):
    cfg = load_config()
    env = RSMAV2XEnv(cfg, seed=seed)
    env.reset(K, 50.0)
    env.freeze(True)
    policy.reset()
    acc_w, acc_eff, acc_ok, acc_fid, acc_sat, acc_rate = [], [], [], [], [], []
    for _ in range(steps):
        a = policy.act(env._obs(), env)
        _, _, _, info = env.step(a, method=env.METHOD_RSMA_SEM)
        eff = info.owed_units * info.fidelity * info.user_ok
        acc_w.append(info.bandwidth)
        acc_eff.append(eff)
        acc_ok.append(info.user_ok.astype(float))
        acc_fid.append(info.fidelity)
        acc_sat.append(info.satisfaction)
        acc_rate.append(info.rate_sem)
        if env.t >= env.episode_len:
            env.reset(K, 50.0)
            env.freeze(True)
            policy.reset()
    return dict(w=np.mean(acc_w, 0), eff=np.mean(acc_eff, 0),
                ok=np.mean(acc_ok, 0), fid=np.mean(acc_fid, 0),
                sat=np.mean(acc_sat, 0), rate=np.mean(acc_rate, 0))


def main():
    np.set_printoptions(precision=3, suppress=True, linewidth=140)
    for name, pol in [("Tilted-Even", TiltedEvenPolicy()),
                      ("Even", EvenPolicy())]:
        d = trace(pol)
        print(f"\n===== {name} =====")
        print("w    :", d["w"])
        print("rate :", d["rate"])
        print("sat  :", d["sat"])
        print("fid  :", d["fid"])
        print("ok   :", d["ok"])
        print("eff  :", d["eff"])
        print(f"Σeff={d['eff'].sum():.1f}")


if __name__ == "__main__":
    main()
