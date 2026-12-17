# -*- coding: utf-8 -*-
"""
zz_train_long.py —— 加长训练：PPO 是否只是"没学够"？
================================================================================
诊断（zz_reward_gap）显示：K=8 时 PPO 的 κ 停在 0.65，S-SE 被 sse_cap 归一化
后只有 0.451；Tilted-Even κ=1.0 拿到 0.614。差异集中在 κ 一维上。

假设：12000 步 × 6 epoch ≈ 36 次参数更新，对 25 维连续动作空间偏少。
验证：同一配置、同一 seed 训练 80000 步（≈ 240 次更新），看 κ 是否升上来。

不做的事：不改奖励、不改网络结构 —— 先确认"步数"这一个变量够不够。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, TiltedEvenPolicy, EvenPolicy, load_config,
                 build_agent)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, train_ppo, write_rows_csv

K = 8
TOTAL = 80_000
TAG = "ppo_K8_s0_long"


def main():
    cfg = load_config()
    cfg["rl"]["total_steps"] = TOTAL
    seed = 0
    env = RSMAV2XEnv(cfg, seed=seed)
    obs = env.reset(K, 50.0)
    agent = build_agent("ppo", obs.size, env.act_dim, cfg, seed=seed)
    print(f"[long] total_steps={TOTAL} rollout={cfg['rl']['rollout_len']} "
          f"epochs={cfg['rl']['epochs']} → 约 {TOTAL // cfg['rl']['rollout_len'] * cfg['rl']['epochs']} 次更新")

    hist = train_ppo(agent, env, cfg, K, 50.0, max_seconds=3600.0, log_every=4)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ck = os.path.join(root, "checkpoints", TAG)
    agent.save(os.path.join(ck, "agent.pt"))
    print(f"[long] 权重 → {ck}\\agent.pt")

    # 4 seed × 200 步，与 eval_main_K8 同口径
    rows = []
    for name, pol in [("PPO", AgentPolicy(agent, name="PPO")),
                      ("Tilted-Even", TiltedEvenPolicy()),
                      ("Even", EvenPolicy())]:
        for s in (1000, 1234, 2024, 777):
            r = evaluate_policy(pol, cfg, K, 50.0, env.METHOD_RSMA_SEM,
                                steps=200, seed=s, freeze=True)
            r["seed"] = s
            rows.append(r)
    out = os.path.join(root, "results", TAG)
    os.makedirs(out, exist_ok=True)
    write_rows_csv(os.path.join(out, "eval.csv"), rows)
    for name in ("PPO", "Tilted-Even", "Even"):
        sub = [r for r in rows if r["policy"] == name]
        print(f"{name:12s} reward={np.mean([r['reward'] for r in sub]):.4f} "
              f"uok={np.mean([r['uok_rate'] for r in sub]):.3f} "
              f"s_se={np.mean([r['s_se'] for r in sub]):.1f} "
              f"min_sat={np.mean([r['min_sat'] for r in sub]):.3f}")


if __name__ == "__main__":
    main()
