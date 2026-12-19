# -*- coding: utf-8 -*-
"""zhao_train.py —— ZhaoSemanticEnv（Zhao 2025 口径）的**独立** DDPG 训练 + 快评。

只调用 src/ 的公开接口（load_config / ZhaoSemanticEnv / DDPGAgent），
不改 src/ 下任何文件，也不依赖其他脚本。

用法（在 code/ 目录下执行）：
    # 1) 冒烟
    python scripts/zhao_train.py --steps 1200 --tag zhao_smoke
    # 2) 正式
    python scripts/zhao_train.py --seed 0 --steps 12000 --tag zhao_ddpg_s0

产物：
    results/<tag>/train_curve.csv   每个 episode 一行：step,ep_ret,sum_c,c_min_ok
    results/<tag>/eval_quick.csv    DDPG vs Even 快评（4 个 eval seed × 4 episode）
    checkpoints/<tag>/agent.pt      训练好的 actor / critic 权重

口径说明：
  · 经验池一律存**原始 obs**：归一化只在 agent.update / agent.select 内部做，
    绝不在入池前先调 _norm_obs，避免二次归一化（本文件不碰任何私有接口）。
  · 每 step 先 agent.set_progress(step)（探索噪声按配置退火），再
    select → step → 存缓冲；step >= warmup 后每步抽 batch 更新 utd 次。
  · 快评：DDPG 用 deterministic=True；Even 动作用 np.zeros 起步构造
    （p_c_frac 取中点、a 均匀、ρ=0.9 对应的 logit）。两者跑同一批 eval seed，
    信道实现完全一致，对照公平。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

from src import load_config                      # noqa: E402
from src.drl import DDPGAgent                    # noqa: E402
from src.zhao_env import ZhaoSemanticEnv         # noqa: E402


# ----------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="ZhaoSemanticEnv (Zhao 2025) 的 DDPG 训练 + DDPG/Even 快评")
    ap.add_argument("--K", type=int, default=8, help="用户数（默认 8）")
    ap.add_argument("--speed", type=float, default=50.0, help="车速 km/h")
    ap.add_argument("--seed", type=int, default=0, help="训练 seed（环境/网络/采样）")
    ap.add_argument("--steps", type=int, default=12000, help="训练交互总步数")
    ap.add_argument("--tag", default="zhao_ddpg_s0", help="产物目录名")
    ap.add_argument("--batch", type=int, default=128, help="更新 batch")
    ap.add_argument("--warmup", type=int, default=800, help="前多少步只采样不更新")
    ap.add_argument("--utd", type=int, default=2, help="每步梯度更新次数（UTD）")
    # ---- 快评（默认 4 个 eval seed × 4 episode，按任务口径）----
    ap.add_argument("--eval-seeds", type=int, default=4, help="快评 seed 个数")
    ap.add_argument("--eval-seed-base", type=int, default=2000, help="快评 seed 起始值")
    ap.add_argument("--eval-episodes", type=int, default=4, help="每个 seed 的 episode 数")
    ap.add_argument("--no-eval", action="store_true", help="跳过训后快评")
    ap.add_argument("--repair-cmin", action="store_true",
                    help="开启 c_min 可行性投影（ZhaoParams.repair_cmin）")
    ap.add_argument("--dist-power", action="store_true",
                    help="启用 β 功率分配动作（动作 3K+1，ZhaoParams.dist_power=True）")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="场景配置（V2X highway-LOS: configs/v2x_los.yaml）")
    ap.add_argument("--p0", type=float, default=None,
                    help="计算功率系数覆盖（重校准默认 0.04；不传则用 ZhaoParams 默认）")
    ap.add_argument("--cmin", type=float, default=None,
                    help="最小语义速率覆盖（重校准默认 1e7；不传则用 ZhaoParams 默认）")
    return ap.parse_args()


# ----------------------------------------------------------------------
# Even 基线：p_c_frac 中点、a 均匀、ρ=0.9（logit 反解）
# ----------------------------------------------------------------------
def even_action(env) -> np.ndarray:
    """用 np.zeros 构造 Even 动作（动作布局见 env.decode_action）。

        p_c_frac = rho_c_min + (rho_c_max-rho_c_min) * sigmoid(a[0])
            ⇒ a[0] = 0 时恰为区间中点 (0.02+0.60)/2 = 0.31
        a_frac   = softmax(a[1:1+K])
            ⇒ 全 0 ⇒ 均匀 1/K
        rho      = rho_min + (1-rho_min) * sigmoid(a[1+K:1+2K])
            ⇒ 令 rho = 0.9 ⇒ x = log((0.9-rho_min)/(1-0.9))
    """
    k = env.K
    rho_min = float(env.p.rho_min)
    rho_target = 0.9
    a = np.zeros(env.act_dim, dtype=np.float64)
    # p_c_frac 目标 0.31：按 env 的仿射 sigmoid 反解（ρ_c 范围放宽到 [0,1] 后不再用 a[0]=0）
    _t = np.clip((0.31 - env.p.rho_c_min) / (env.p.rho_c_max - env.p.rho_c_min), 1e-4, 1 - 1e-4)
    a[0] = float(np.clip(np.log(_t / (1 - _t)), -3.0, 3.0))
    a[1:1 + k] = 0.0
    a[1 + k:1 + 2 * k] = np.log((rho_target - rho_min) / (1.0 - rho_target))
    return a


# ----------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------
def train(args, cfg, out_dir):
    env = ZhaoSemanticEnv(cfg, seed=args.seed)
    env.p.repair_cmin = bool(args.repair_cmin)
    env.p.dist_power = bool(getattr(args, "dist_power", False))
    # 2026-12-19 重校准（第二十批）：p0/c_min 可由 CLI 覆盖（V2X 主场景定标 p0=0.04、c_min=1e7）
    if getattr(args, "p0", None) is not None:
        env.p.p0 = float(args.p0)
    if getattr(args, "cmin", None) is not None:
        env.p.c_min = float(args.cmin)
    obs = env.reset(K=args.K, speed_kmh=args.speed)
    # ★ 维度以 _obs() 的真实返回为准：当前 src/zhao_env.py 的 obs_dim 属性按
    #   2K+3 计算，但 _obs() 实际拼的是 feat(K)+a_prev(K)+rho_prev(K)+glob(3)
    #   = 3K+3。不能改 src/，故按 obs.size 建网络，并把不一致显式打出来。
    obs_dim = int(np.asarray(obs).size)
    rl = cfg["rl"]
    print(f"[zhao_train] K={args.K} speed={args.speed}km/h seed={args.seed} tag={args.tag}")
    if obs_dim != int(env.obs_dim):
        print(f"[zhao_train] NOTE env.obs_dim 属性={int(env.obs_dim)}，实际 obs.size={obs_dim}"
              f"（{obs_dim - int(env.obs_dim)} 维差；按真实 obs.size 建网络）")
    agent = DDPGAgent(obs_dim, env.act_dim, cfg, seed=args.seed)
    print(f"[zhao_train] obs_dim={obs_dim} act_dim={env.act_dim} "
          f"episode_len={env.episode_len} params={agent.n_params()}")
    print(f"[zhao_train] hidden={rl.get('hidden')} out_scale={agent.out_scale} "
          f"gamma={agent.gamma} lr_a={agent.lr_a} lr_c={float(rl['lr_critic'])} "
          f"noise={agent.noise0}->{agent.noise_end}@{agent.decay_steps} steps")
    print(f"[zhao_train] steps={args.steps} batch={args.batch} warmup={args.warmup} "
          f"utd={args.utd} act_clip=[-{agent.out_scale},{agent.out_scale}]", flush=True)

    curve_path = os.path.join(out_dir, "train_curve.csv")
    fcurve = open(curve_path, "w", encoding="utf-8", newline="")
    writer = csv.writer(fcurve)
    writer.writerow(["step", "ep_ret", "sum_c", "c_min_ok"])

    rng = np.random.default_rng(args.seed + 20260101)
    buf_o, buf_a, buf_r, buf_o2, buf_d = [], [], [], [], []
    recent_r = []
    recent_q = []
    ep_ret = ep_len = 0.0
    ep_sum_c = ep_ok = 0.0
    n_ep = 0
    n_upd = 0
    last_pi = float("nan")
    t0 = time.time()
    last_print_t = t0

    obs = obs.astype(np.float32)
    for step in range(1, args.steps + 1):
        # 探索噪声退火（配置 ddpg_noise -> ddpg_noise_end / decay_steps）
        agent.set_progress(step)
        act, _, _ = agent.select(obs)                 # 训练时带探索噪声
        obs2, rew, done, info = env.step(act)
        obs2 = np.asarray(obs2, dtype=np.float32)

        # 经验池：存**原始 obs**（update 内部统一归一化）
        buf_o.append(obs)
        buf_a.append(np.asarray(act, dtype=np.float32))
        buf_r.append(float(rew))
        buf_o2.append(obs2)
        buf_d.append(1.0 if done else 0.0)

        ep_ret += float(rew)
        ep_len += 1
        ep_sum_c += float(info["sum_c"])
        ep_ok += 1.0 if info["c_min_ok"] else 0.0
        recent_r.append(float(rew))
        if len(recent_r) > 100:
            recent_r.pop(0)

        # ---- warmup 后：每步更新 utd 次 ----
        if step >= args.warmup and len(buf_o) >= args.batch:
            for _ in range(max(args.utd, 1)):
                idx = rng.integers(0, len(buf_o), size=args.batch)
                loss = agent.update({
                    "obs": np.asarray([buf_o[i] for i in idx], dtype=np.float32),
                    "act": np.asarray([buf_a[i] for i in idx], dtype=np.float32),
                    "rew": np.asarray([buf_r[i] for i in idx], dtype=np.float32),
                    "obs2": np.asarray([buf_o2[i] for i in idx], dtype=np.float32),
                    "done": np.asarray([buf_d[i] for i in idx], dtype=np.float32),
                })
                n_upd += 1
                recent_q.append(loss["ddpg/q_loss"])
                if len(recent_q) > 200:
                    recent_q.pop(0)
                if loss["ddpg/pi_loss"] != 0.0:
                    last_pi = loss["ddpg/pi_loss"]

        # ---- episode 结束：落曲线 + reset ----
        if done:
            n_ep += 1
            writer.writerow([step, f"{ep_ret / max(ep_len, 1):.6f}",
                             f"{ep_sum_c / max(ep_len, 1):.6f}",
                             f"{ep_ok / max(ep_len, 1):.6f}"])
            fcurve.flush()
            obs = env.reset(K=args.K, speed_kmh=args.speed).astype(np.float32)
            ep_ret = ep_len = 0.0
            ep_sum_c = ep_ok = 0.0
        else:
            obs = obs2

        # ---- 每 1000 步打印 ----
        if step % 1000 == 0:
            now = time.time()
            rew100 = float(np.mean(recent_r)) if recent_r else float("nan")
            qmean = float(np.mean(recent_q)) if recent_q else float("nan")
            print(f"  [DDPG] step={step:6d}  reward_100={rew100:+.4f}  "
                  f"episodes={n_ep:4d}  q_loss={qmean:.4f}  pi_loss={last_pi:+.4f}  "
                  f"noise={agent.noise:.3f}  ({now - t0:6.1f}s, "
                  f"{now - last_print_t:5.1f}s/1k)", flush=True)
            last_print_t = now

    dt = time.time() - t0
    fcurve.close()
    return {
        "env": env, "agent": agent, "obs": obs,
        "n_ep": n_ep, "n_upd": n_upd, "seconds": dt,
        "curve_path": curve_path,
    }


# ----------------------------------------------------------------------
# 快评：DDPG vs Even（同一批 eval seed，完整 episode）
# ----------------------------------------------------------------------
def evaluate(make_act, cfg, K, speed, seeds, episodes, repair_cmin=False, dist_power=False):
    sums, oks, rews, powers = [], [], [], []
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.repair_cmin = bool(repair_cmin)
        env.p.dist_power = bool(dist_power)
        for _ in range(episodes):
            obs = env.reset(K=K, speed_kmh=speed)
            while True:
                act = make_act(obs, env)
                obs, rew, done, info = env.step(act)
                sums.append(float(info["sum_c"]))
                oks.append(1.0 if info["c_min_ok"] else 0.0)
                rews.append(float(rew))
                powers.append(float(info["power"]))
                if done:
                    break
    n = len(sums)
    return {
        "sum_c_mean": float(np.mean(sums)),
        "sum_c_std": float(np.std(sums, ddof=1)) if n > 1 else 0.0,
        "c_min_ok_rate": float(np.mean(oks)),
        "reward_mean": float(np.mean(rews)),
        "power_mean": float(np.mean(powers)),
        "n_steps": n,
    }


def quick_eval(args, cfg, agent, out_dir):
    seeds = [args.eval_seed_base + i for i in range(args.eval_seeds)]
    # Even 动作解码自检（打印到日志，证明 ρ 确实落在 0.9）
    probe = ZhaoSemanticEnv(cfg, seed=seeds[0])
    probe.p.dist_power = bool(getattr(args, "dist_power", False))
    probe.p.repair_cmin = bool(args.repair_cmin)
    probe.reset(K=args.K, speed_kmh=args.speed)
    par = probe.decode_action(even_action(probe))
    print(f"[eval] Even action decode: p_c_frac={par['p_c_frac']:.4f} "
          f"a_frac={par['a_frac'].round(4).tolist() if args.K <= 8 else '...'} "
          f"rho=[{par['rho'].min():.4f},{par['rho'].max():.4f}]", flush=True)

    rows = []
    results = {}
    for name, make_act in [
        ("DDPG", lambda o, e: agent.select(o, deterministic=True)[0]),
        ("Even", lambda o, e: even_action(e)),
    ]:
        r = evaluate(make_act, cfg, args.K, args.speed, seeds, args.eval_episodes,
                     repair_cmin=args.repair_cmin, dist_power=args.dist_power)
        r["policy"] = name
        results[name] = r
        rows.append(r)

    print(f"\n[eval] DDPG vs Even（seeds={seeds[0]}..{seeds[-1]} × "
          f"{args.eval_episodes} episode = {rows[0]['n_steps']} 步/策略，"
          f"K={args.K} speed={args.speed}km/h）")
    print(f"{'policy':8s} {'sum_c_mean':>14s} {'sum_c_std':>13s} "
          f"{'c_min_ok':>9s} {'reward':>9s} {'power':>7s}")
    for r in rows:
        print(f"{r['policy']:8s} {r['sum_c_mean']:14.4e} {r['sum_c_std']:13.4e} "
              f"{r['c_min_ok_rate']:9.3f} {r['reward_mean']:+9.3f} "
              f"{r['power_mean']:7.4f}")
    d, e = results["DDPG"], results["Even"]
    print(f"[eval] delta(DDPG-Even): sum_c {d['sum_c_mean'] - e['sum_c_mean']:+.4e} "
          f"({100.0 * (d['sum_c_mean'] / max(e['sum_c_mean'], 1e-12) - 1.0):+.2f}%), "
          f"c_min_ok {d['c_min_ok_rate'] - e['c_min_ok_rate']:+.3f}, "
          f"reward {d['reward_mean'] - e['reward_mean']:+.3f}")

    csv_path = os.path.join(out_dir, "eval_quick.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "policy", "sum_c_mean", "sum_c_std", "c_min_ok_rate",
            "reward_mean", "power_mean", "n_steps", "K", "speed_kmh",
            "eval_seeds", "episodes_per_seed"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "K": args.K, "speed_kmh": args.speed,
                        "eval_seeds": args.eval_seeds,
                        "episodes_per_seed": args.eval_episodes})
    print(f"[eval] 落盘 → {csv_path}", flush=True)
    return results


# ----------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(args.seed)

    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    ckpt_dir = os.path.join(CODE_DIR, "checkpoints", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    t0 = time.time()
    hist = train(args, cfg, out_dir)
    wall = time.time() - t0

    ckpt_path = os.path.join(ckpt_dir, "agent.pt")
    hist["agent"].save(ckpt_path)
    print(f"\n[zhao_train] done: {args.steps} steps / {hist['n_ep']} episodes / "
          f"{hist['n_upd']} updates in {hist['seconds']:.1f}s "
          f"({1000.0 * hist['seconds'] / max(args.steps, 1):.2f} ms/step, wall {wall:.1f}s)")
    print(f"[zhao_train] ckpt  -> {ckpt_path}")
    print(f"[zhao_train] curve -> {hist['curve_path']} ({hist['n_ep']} rows)")

    if not args.no_eval:
        quick_eval(args, cfg, hist["agent"], out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
