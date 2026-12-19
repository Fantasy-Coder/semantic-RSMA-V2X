# -*- coding: utf-8 -*-
"""zhao_hybrid_eval.py —— 创新点验证：DDPG 与解析层混合（V2X highway-LOS 主场景）。

三种策略（同一批 DDPG-24k checkpoint：checkpoints/zhao_ddpg_los_s0..3）：
  DDPG           : 原始动作 (p_c, a, rho) 全由 actor 输出（= 主表 DDPG-24k）
  DDPG+闭式a     : p_c、rho 用 actor 输出，a 改用最优闭式分配 optimal_a(rho, r_p, r_0c)
  DDPG+解析rho,a : p_c 用 actor 输出，rho 用坐标搜索（solve_coord(g0, rho_c=p_c)），a 闭式
协议：4 ckpt × 4 评测 seed(2000–2003) × 4 episode × 30 步 = 1920 步/策略；repair_cmin 开。
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
os.chdir(CODE)
sys.path.insert(0, HERE)

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.drl import DDPGAgent  # noqa: E402
from zhao_bench import _encode_solver_action  # noqa: E402

POLICIES = ["DDPG", "DDPG+闭式a", "DDPG+解析rho,a"]


def _load_ckpts(globpat: str):
    return sorted(glob.glob(os.path.join(CODE, "checkpoints", globpat, "agent.pt")))


def _h2_action(env, raw: np.ndarray) -> np.ndarray:
    """p_c、rho 用 actor 输出，a 换闭式最优。"""
    par = env.decode_action(raw)
    K = env.K
    p = env.p
    p_comp = p.p0 * float(np.sum(p.load(par["rho"])))
    P_tx = max(p.P_max - p_comp, 1e-9)
    p_c = par["p_c_frac"] * P_tx
    p_k = np.full(K, (P_tx - p_c) / max(K, 1))
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    r_c, r_p, r_0c = p.rsma_rates(g0, p_c, p_k)
    a_opt = p.optimal_a(par["rho"], r_p, r_0c)
    if a_opt is None or r_0c <= 0:
        return raw
    a_frac = np.maximum(a_opt / max(float(np.sum(a_opt)), 1e-12), 1e-12)
    out = np.array(raw, dtype=float, copy=True)
    out[1:1 + K] = np.log(a_frac)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v2x_los.yaml")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", default="2000,2001,2002,2003")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--ckpt-glob", default="zhao_ddpg_los_s*")
    ap.add_argument("--tag", default="zhao_hybrid_ddpg_los")
    ap.add_argument("--p0", type=float, default=None,
                    help="计算功率系数覆盖（重校准 0.04）")
    ap.add_argument("--cmin", type=float, default=None,
                    help="最小语义速率覆盖（重校准 1e7）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seeds = [int(s) for s in args.seeds.split(",")]
    ckpts = _load_ckpts(args.ckpt_glob)
    if not ckpts:
        raise SystemExit(f"no ckpt for {args.ckpt_glob}")
    out_dir = os.path.join(CODE, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    K = args.K
    obs_dim, act_dim = 3 * K + 3, 2 * K + 1
    rec = {p: {"sums": [], "oks": [], "rews": [], "pcs": [], "per_seed": {s: [] for s in seeds},
                 "per_ckpt": {k: [] for k in ckpts}} for p in POLICIES}

    for ck in ckpts:
        for pol in POLICIES:
            # 每个 (ckpt, 策略) 都重新 load：DDPGAgent.select 会在线更新观测归一化统计
            # (_norm_obs)，必须让三种策略从同一初始统计出发才能公平比较。
            agent = DDPGAgent(obs_dim, act_dim, cfg, seed=0)
            agent.load(ck)
            for seed in seeds:
                env = ZhaoSemanticEnv(cfg, seed=seed)
                env.p.repair_cmin = True
                if getattr(args, "p0", None) is not None:
                    env.p.p0 = float(args.p0)
                if getattr(args, "cmin", None) is not None:
                    env.p.c_min = float(args.cmin)
                for _ in range(args.episodes):
                    obs = env.reset(K=K, speed_kmh=args.speed)
                    while True:
                        raw = np.asarray(agent.select(obs, deterministic=True)[0], dtype=float)
                        if pol == "DDPG":
                            act = raw
                        elif pol == "DDPG+闭式a":
                            act = _h2_action(env, raw)
                        else:  # DDPG+解析rho,a
                            g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                            pc = env.decode_action(raw)["p_c_frac"]
                            sol = env.p.solve_coord(g0, rho_c=float(pc))
                            if sol is None:
                                act = raw
                            else:
                                act = _encode_solver_action(env, sol, rho_c=float(pc))
                        obs, r, done, info = env.step(act)
                        rec[pol]["sums"].append(float(info["sum_c"]))
                        rec[pol]["oks"].append(1.0 if info["c_min_ok"] else 0.0)
                        rec[pol]["rews"].append(float(info["reward"]))
                        rec[pol]["pcs"].append(float(info["p_c_frac"]))
                        rec[pol]["per_seed"][seed].append(float(info["sum_c"]))
                        rec[pol]["per_ckpt"][ck].append(float(info["sum_c"]))
                        if done:
                            break

    rows = []
    for pol in POLICIES:
        d = rec[pol]
        per_seed = [float(np.mean(d["per_seed"][s])) for s in seeds]
        per_ckpt = [float(np.mean(d["per_ckpt"][k])) for k in ckpts]
        rows.append({
            "policy": pol,
            "sum_c_mean": float(np.mean(d["sums"])),
            "sum_c_seed_std": float(np.std(per_seed, ddof=1)),
            "sum_c_ckpt_std": float(np.std(per_ckpt, ddof=1)),
            "c_min_ok": float(np.mean(d["oks"])),
            "reward": float(np.mean(d["rews"])),
            "p_c_frac_mean": float(np.mean(d["pcs"])),
            "n_steps": len(d["sums"]),
        })
    csv_path = os.path.join(out_dir, "bench.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['policy']:<16s} sum_c={r['sum_c_mean']:.4e} ± {r['sum_c_seed_std']:.3e} "
              f"cmin={r['c_min_ok']:.4f} reward={r['reward']:.4f} pc={r['p_c_frac_mean']:.3f}")
    print("[hybrid] saved →", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
