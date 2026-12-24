# -*- coding: utf-8 -*-
"""Quick probe: queue-top4 / fixed-ZF drop vs lambda on eval episodes 0-3 (ZF family).

Throwaway calibration probe for scripts/task_baselines_zf.py design; not a final result.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import CellSpec  # noqa: E402
from hdrl.task_env import TaskDynamicConfig, summarize_episodes  # noqa: E402
from hdrl.task_env_zf import (  # noqa: E402
    TaskZFConfig,
    TaskZFEnv,
    collect_episode_zf,
    strongest_g0_set,
)

K = 8


def queue_top4_policy(ctx):
    q = np.array([sum(int(x[1]) for x in dq) for dq in ctx["queues"]])
    order = np.argsort(-q, kind="stable")
    return {
        "set_idx": tuple(int(k) for k in sorted(order[:4])),
        "rho": np.zeros(K, dtype=np.int64),
        "p_c": 0.2,
    }


def fixed_g0_policy(ctx):
    return {
        "set_idx": strongest_g0_set(ctx["g0"], 4),
        "rho": np.zeros(K, dtype=np.int64),
        "p_c": 0.2,
    }


def run(lam, policy, episodes=(0, 1, 2, 3)):
    dyn = TaskZFConfig(**{"arrival_tasks_per_slot": float(lam)})
    env = TaskZFEnv.for_evaluation(spec=CellSpec(kappa=0.0), dyn=dyn)
    t0 = time.perf_counter()
    results = []
    for i in episodes:
        ctx = env.make_episode(i)
        results.append(collect_episode_zf(env, ctx, policy))
    dt = time.perf_counter() - t0
    s = summarize_episodes(results)
    return s, dt / len(episodes)


def main():
    print(f"{'lam':>5} {'policy':>10} {'drop':>8} {'wcr':>8} {'compl':>8} "
          f"{'worstU':>8} {'rew':>8} {'s/ep':>7}")
    for lam in (8.0, 16.0, 24.0, 32.0, 40.0):
        for name, pol in (("queue_top4", queue_top4_policy), ("fixed_g0", fixed_g0_policy)):
            s, dt = run(lam, pol)
            print(f"{lam:5g} {name:>10} {s['pooled_drop_ratio']:8.4f} "
                  f"{s['pooled_accuracy_weighted_completion_rate']:8.4f} "
                  f"{s['pooled_completion_rate']:8.4f} "
                  f"{s['mean_worst_user_drop_ratio']:8.4f} "
                  f"{s['mean_reward_per_episode']:8.3f} {dt:7.3f}", flush=True)


if __name__ == "__main__":
    main()
