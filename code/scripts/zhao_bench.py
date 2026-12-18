# -*- coding: utf-8 -*-
"""zhao_bench.py —— Zhao 2025 口径的参照解 vs 基线（K=8，4 seed × 8 episode）。

参照解 = 照抄 Zhao 的 Algorithm 1（ρ）+ 式 (31)–(43) 在 MRT 等功率下的闭式 a；
基线 = Even（a 均匀、ρ=1、公共功率 20%）、Random。

用法（在 code/ 下）：
    python scripts/zhao_bench.py --K 8 --seeds 4 --episodes 8 --tag zhao_bench_K8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402


class BasePolicy:
    name = "base"

    def reset(self):
        pass

    def act(self, obs, env):
        raise NotImplementedError


class EvenPolicy(BasePolicy):
    name = "Even"

    def act(self, obs, env):
        K = env.K
        a = np.zeros(env.act_dim)
        a[0] = 0.0                                  # p_c_frac ≈ 0.2（sigmoid(0) 对应中点）
        a[1:1 + K] = 0.0                            # 均匀 softmax
        a[1 + K:1 + 2 * K] = 3.0                    # ρ→1（sigmoid(3)≈0.95）
        return a


class RandomPolicy(BasePolicy):
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return self.rng.uniform(-2.0, 2.0, size=env.act_dim)


class ZhaoRefPolicy(BasePolicy):
    """照抄 Zhao 的参照解：Algorithm 1 定 ρ + 闭式 a（MRT 等功率）。"""

    name = "Zhao-Ref"

    def act(self, obs, env):
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = env.p.solve(g0, rho_c=0.2)
        if sol is None:
            return EvenPolicy().act(obs, env)
        K = env.K
        p_comp = env.p.p0 * float(np.sum(env.p.load(sol["rho"])))
        P_tx = max(env.p.P_max - p_comp, 1e-6)
        a = np.zeros(env.act_dim)
        a[0] = np.log(max(sol["p_c"] / P_tx, 1e-4) / max(1 - sol["p_c"] / P_tx, 1e-4))
        a[1:1 + K] = np.log(np.maximum(sol["a"] / max(float(np.sum(sol["a"])), 1e-9), 1e-9))
        rho = np.clip(sol["rho"], env.p.rho_min + 1e-4, 1 - 1e-4)
        a[1 + K:1 + 2 * K] = np.log(rho / (1 - rho))
        return a


class ZhaoCoordPolicy(ZhaoRefPolicy):
    """更强的数值参照解：ρ 坐标搜索 + 闭式 a（非 Zhao 原文算法，用于对照）。"""

    name = "Zhao-Ref+"

    def act(self, obs, env):
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = env.p.solve_coord(g0, rho_c=0.2)
        if sol is None:
            return EvenPolicy().act(obs, env)
        K = env.K
        a = np.zeros(env.act_dim)
        a[0] = np.log(max(sol["p_c"] / max(sol["p_c"] / 0.2, 1e-9), 1e-4)
                      / max(1 - sol["p_c"] / max(sol["p_c"] / 0.2, 1e-9), 1e-4))
        a[1:1 + K] = np.log(np.maximum(sol["a"] / max(float(np.sum(sol["a"])), 1e-9), 1e-9))
        rho = np.clip(sol["rho"], env.p.rho_min + 1e-4, 1 - 1e-4)
        a[1 + K:1 + 2 * K] = np.log(rho / (1 - rho))
        return a


def evaluate(policy, cfg, K, speed, seeds, episodes):
    sums, cmins, powers, rews = [], [], [], []
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        for _ in range(episodes):
            obs = env.reset(K, speed)
            policy.reset()
            while True:
                a = policy.act(obs, env)
                obs, r, done, info = env.step(a)
                sums.append(info["sum_c"])
                cmins.append(1.0 if info["c_min_ok"] else 0.0)
                powers.append(info["power"])
                rews.append(r)
                if done:
                    break
    return {
        "sum_c_mean": float(np.mean(sums)),
        "sum_c_std": float(np.std(sums, ddof=1)),
        "c_min_ok_rate": float(np.mean(cmins)),
        "power_mean": float(np.mean(powers)),
        "reward_mean": float(np.mean(rews)),
        "n_steps": len(sums),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--tag", default="zhao_bench")
    args = ap.parse_args()
    cfg = load_config()
    seeds = [2000 + i for i in range(args.seeds)]
    pols = [ZhaoRefPolicy(), ZhaoCoordPolicy(), EvenPolicy(), RandomPolicy(seed=0)]
    rows = []
    for p in pols:
        r = evaluate(p, cfg, args.K, args.speed, seeds, args.episodes)
        r["policy"] = p.name
        r["K"] = args.K
        r["speed_kmh"] = args.speed
        rows.append(r)
        print(f"{p.name:10s} sum_c={r['sum_c_mean']:.3e}  c_min_ok={r['c_min_ok_rate']:.3f}  "
              f"power={r['power_mean']:.3f}  reward={r['reward_mean']:+.3f}", flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", args.tag)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "bench.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[zhao_bench] 落盘 → {os.path.join(out, 'bench.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
