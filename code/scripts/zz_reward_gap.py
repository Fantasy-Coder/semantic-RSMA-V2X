# -*- coding: utf-8 -*-
"""
zz_reward_gap.py —— 为什么 Tilted-Even 的 S-SE 是 PPO 的 3.3 倍，reward 只高 19%？
================================================================================
拆解 reward = 0.55·min(sse_norm,1) + 0.35·uok − 0.10·viol − pen·p_viol，
逐策略、逐 seed 记录每一项，看：
   · sse_norm 卡在 1 的上限了吗（sse_cap 是否太宽）；
   · PPO 与 Tilted-Even 的 uok 差距；
   · violation 与功耗罚是否起作用。
同时记录 PPO 动作的 κ / ρ / w 分布，看它学到的是"均匀"还是"倾斜"。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, TiltedEvenPolicy, EvenPolicy, SNRGreedyPolicy,
                 RandomPolicy, load_config)
from src.drl import AgentPolicy, build_agent

K = 8
SEEDS = (1000, 1234, 2024, 777)
STEPS = 200
CKPT = "checkpoints/ppo_K8_s0_v2/agent.pt"


def run(policy, seeds=SEEDS):
    cfg = load_config()
    rec = {k: [] for k in ("sse_norm", "uok", "viol", "p_viol", "reward",
                           "rho", "kappa", "common", "hhi")}
    for s in seeds:
        env = RSMAV2XEnv(cfg, seed=s)
        env.reset(K, 50.0)
        env.freeze(True)
        policy.reset()
        cap = env.num_units * env.K / env.slot_s
        for _ in range(STEPS):
            a = policy.act(env._obs(), env)
            _, _, _, info = env.step(a, method=env.METHOD_RSMA_SEM)
            sse_norm = info.s_se_net / cap
            uok = float(np.mean(info.user_ok))
            viol = info.violation
            p_viol = max(0.0, (np.sum(info.comp_power) + info.tx_power_total)
                         - env.p_max) / env.p_max
            rec["sse_norm"].append(sse_norm)
            rec["uok"].append(uok)
            rec["viol"].append(viol)
            rec["p_viol"].append(p_viol)
            rec["reward"].append(info.reward)
            d = env.decode_action(a)
            rec["rho"].append(d["rho"])
            rec["kappa"].append(float(np.mean(d["kappa"])))
            rec["common"].append(info.common_rate)
            rec["hhi"].append(float(np.sum(d["w"] ** 2)))     # 带宽集中度
            if env.t >= env.episode_len:
                env.reset(K, 50.0)
                env.freeze(True)
                policy.reset()
    return {k: float(np.mean(v)) for k, v in rec.items()}


def main():
    pols = [("Tilted-Even", TiltedEvenPolicy()), ("Even", EvenPolicy()),
            ("SNR-Greedy", SNRGreedyPolicy()), ("Random", RandomPolicy()),
            ("PPO", _load_ppo())]
    print(f"{'policy':12s} {'sse_cap?':>9s} {'uok':>6s} {'viol':>6s} "
          f"{'p_viol':>7s} {'reward':>7s} {'rho':>5s} {'kappa':>6s} "
          f"{'common':>7s} {'w_hhi':>6s}")
    for name, p in pols:
        r = run(p)
        print(f"{name:12s} {r['sse_norm']:9.3f} {r['uok']:6.3f} {r['viol']:6.3f} "
              f"{r['p_viol']:7.3f} {r['reward']:7.4f} {r['rho']:5.2f} "
              f"{r['kappa']:6.3f} {r['common']:7.3f} {r['hhi']:6.3f}")


def _load_ppo():
    import torch
    cfg = load_config()
    env = RSMAV2XEnv(cfg, seed=SEEDS[0])
    env.reset(K, 50.0)
    agent = build_agent("ppo", env.obs_dim, env.act_dim, cfg, seed=0)
    agent.load(CKPT)
    return AgentPolicy(agent, name="PPO")


if __name__ == "__main__":
    main()
