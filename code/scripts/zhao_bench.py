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
        # 与 zhao_train.even_action 一致：目标 p_c_frac = 0.31，按 decode 的仿射 sigmoid 反解
        t = (0.31 - env.rho_c_min) / (env.rho_c_max - env.rho_c_min)
        t = float(np.clip(t, 1e-4, 1 - 1e-4))
        a[0] = float(np.clip(np.log(t / (1 - t)), -8.0, 8.0))
        a[1:1 + K] = 0.0                            # 均匀 softmax
        # 与 zhao_train.even_action 一致：ρ = 0.9（decode: ρ=0.25+0.75·σ(a_r)）
        a[1 + K:1 + 2 * K] = np.log((0.9 - env.p.rho_min) / (1.0 - 0.9))
        return a


class RandomPolicy(BasePolicy):
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return self.rng.uniform(-2.0, 2.0, size=env.act_dim)


def _encode_solver_action(env, sol, rho_c: float = 0.2) -> np.ndarray:
    """把 solver 的解 (a, rho, p_c) 编码为 env 的动作向量。

    ★ 必须按 `zhao_env.decode_action` 的**仿射** sigmoid 反解（2026-12-19 审计修复）：
        p_c_frac = rho_c_min + (rho_c_max−rho_c_min)·σ(a[0])
        rho_k    = rho_min   + (1−rho_min)·σ(a[1+K+k])
      旧版直接把目标值当 logit（ρ_target/(1−ρ_target) / p_c/(1−p_c)），
      导致 p_c=0.2 被解成 0.136、ρ=0.25 被解成 0.4375，Ref+ 被系统性低估。
      动作会给 clip 到 ±3，所以 ρ 的可表示区间只有 [rho_min+(1−rho_min)σ(−3), 1−ρ_min−…]≈[0.2856,0.9644]。
    """
    K = env.K
    p = env.p
    a = np.zeros(env.act_dim)
    t = (rho_c - env.rho_c_min) / (env.rho_c_max - env.rho_c_min)
    t = float(np.clip(t, 1e-4, 1 - 1e-4))
    a[0] = float(np.clip(np.log(t / (1 - t)), -8.0, 8.0))
    a[1:1 + K] = np.log(np.maximum(np.asarray(sol["a"], dtype=float)
                                  / max(float(np.sum(sol["a"])), 1e-9), 1e-9))
    t2 = np.clip((np.asarray(sol["rho"], dtype=float) - p.rho_min) / (1.0 - p.rho_min),
                 1e-4, 1 - 1e-4)
    a[1 + K:1 + 2 * K] = np.clip(np.log(t2 / (1 - t2)), -8.0, 8.0)
    return a


class ZhaoRefPolicy(BasePolicy):
    """照抄 Zhao 的参照解：Algorithm 1 定 ρ + 闭式 a（MRT 等功率）。"""

    name = "Zhao-Ref"

    def act(self, obs, env):
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = env.p.solve(g0, rho_c=0.2)
        if sol is None:
            return EvenPolicy().act(obs, env)
        return _encode_solver_action(env, sol, rho_c=0.2)


class ZhaoCoordPolicy(ZhaoRefPolicy):
    """更强的数值参照解：ρ 坐标搜索 + 闭式 a（非 Zhao 原文算法，用于对照）。"""

    name = "Zhao-Ref+"

    def act(self, obs, env):
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = env.p.solve_coord(g0, rho_c=0.2)
        if sol is None:
            return EvenPolicy().act(obs, env)
        return _encode_solver_action(env, sol, rho_c=0.2)


def evaluate(policy, cfg, K, speed, seeds, episodes, repair_cmin=False, overrides=None):
    sums, cmins, powers, rews = [], [], [], []
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.repair_cmin = bool(repair_cmin)
        for k, v in (overrides or {}).items():
            setattr(env.p, k, v)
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
    ap.add_argument("--repair-cmin", action="store_true",
                    help="开启 c_min 可行性投影（ZhaoParams.repair_cmin）")
    # 敏感性分析用参数覆盖（缺省 None = 用 ZhaoParams 默认）
    ap.add_argument("--p0", type=float, default=None, help="覆盖 p0 (W)")
    ap.add_argument("--cmin", type=float, default=None, help="覆盖 c_min (bps)")
    ap.add_argument("--rho-min", type=float, default=None, help="覆盖 rho_min")
    ap.add_argument("--interference-legacy", action="store_true",
                    help="退回等增益最坏干扰（interference_exact=False）")
    ap.add_argument("--dist-power", action="store_true",
                    help="启用 β 功率分配动作（动作 3K+1，ZhaoParams.dist_power=True）")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="场景配置（默认 configs/default.yaml；V2X highway-LOS: configs/v2x_los.yaml）")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = [2000 + i for i in range(args.seeds)]
    overrides = {}
    if args.p0 is not None:
        overrides["p0"] = args.p0
    if args.cmin is not None:
        overrides["c_min"] = args.cmin
    if args.rho_min is not None:
        overrides["rho_min"] = args.rho_min
    if args.interference_legacy:
        overrides["interference_exact"] = False
    if args.dist_power:
        overrides["dist_power"] = True
    pols = [ZhaoRefPolicy(), ZhaoCoordPolicy(), EvenPolicy(), RandomPolicy(seed=0)]
    rows = []
    for p in pols:
        r = evaluate(p, cfg, args.K, args.speed, seeds, args.episodes,
                     repair_cmin=args.repair_cmin, overrides=overrides)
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
