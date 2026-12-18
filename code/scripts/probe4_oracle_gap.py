# -*- coding: utf-8 -*-
"""
probe4_oracle_gap.py —— 只读探针：当前 DDPG 策略离"3 维流形最优"还有多远？

为什么需要这个探针
------------------
此前所有"DRL 落后 SCA / Even*"的说法，比较对象都是**别的优化器**或
**别的动作族**（Even 的 ρ/κ/g 网格、SCA 的 6 维差分进化）。这没法回答
一个更基本的问题：

    "27 维连续动作里真正起作用的只有 (ρ, 每用户 κ 的公共分量, g) 三个方向，
     那么在这三个方向上，DDPG 已经拿到多少？剩下多少是策略不会、多少是
     动作空间本身拿不到？"

本脚本对**同一条信道、同一拍**做两件事：
  1) 让已训练好的 actor 出动作 a_ddpg，记 reward / s_se_net / ok_rate；
  2) 在 (ρ, κ_uniform, g) 三维网格上穷举，取 reward 最大的那一点作 oracle，
     记同一组量。
于是 gap = oracle − ddpg 就是"3 维流形上还差多少"，与优化器无关。

注意（口径必须写在论文里）
  · oracle 用的是**与 DDPG 完全相同的 env.evaluate 与奖励函数**，只换了
    动作；所以 gap 里不含"奖励错配"的成分，纯是策略差距。
  · oracle 是**逐拍重算**的（非因果，知道当前信道），属上界；不能当作
    可实现的算法写进结果表。
  · 本脚本按 legacy 口径跑（g 与 w 末位共享 logit），因为现有 checkpoint
    就是在该口径下训练的；last 口径的 checkpoint 需重训后再跑本脚本。

输出
  results/<tag>/probe4_steps.csv   逐种子逐拍明细
  results/<tag>/probe4_grid_t0.csv 首拍网格（看奖励地形）
  控制台汇总表

用法
  python scripts/probe4_oracle_gap.py --K 8 --speed 50 --seeds 4 --steps 100 \
      --ckpt ../checkpoints/ms_base_s0/agent.pt --tag probe4_oracle
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src import RSMAV2XEnv, build_cfg_from_args, get_parser, results_dir  # noqa: E402
from src.drl import DDPGAgent, PPOAgent  # noqa: E402


def _logit(p: float, lo: float = 1e-4, hi: float = 1.0 - 1e-4) -> float:
    p = float(np.clip(p, lo, hi))
    return float(np.log(p / (1.0 - p)))


def build_action(env: RSMAV2XEnv, rho: float, kappa: float, g: float) -> np.ndarray:
    """构造一条"ρ 统一、κ 全用户相同、β/w 均分、g 统一"的合法动作。"""
    a = np.zeros(env.act_dim, dtype=float)
    a[0] = _logit((rho - env.rho_min) / (env.rho_max - env.rho_min))
    a[1] = _logit((kappa - env.kappa_min) / (env.kappa_max - env.kappa_min))
    # a[2:2+K] 偏差维保持 0 ⇒ 全体用户 κ 相同
    # β、w 段保持 0 ⇒ softmax 均分
    a[env.g_index] = _logit((g - env.g_min) / max(env.g_max - env.g_min, 1e-9))
    return a


def _f(v, n=4) -> str:
    return f"{v:.{n}f}"


def main() -> int:
    ap = get_parser("probe4: DDPG 与 3 维流形 oracle 的逐拍差距（只读）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4, help="种子个数（2000+i）")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--ckpt", default="../checkpoints/ms_base_s0/agent.pt")
    ap.add_argument("--algo", default="ddpg", choices=["ddpg", "ppo"])
    ap.add_argument("--rho-grid", default="0.30,0.45,0.60,0.75")
    ap.add_argument("--kap-grid", default="0.30,0.40,0.50,0.60,0.75,0.90,1.00")
    ap.add_argument("--g-grid", default="0.20,0.40,0.60,0.80")
    ap.add_argument("--tag", default="probe4_oracle")
    args = ap.parse_args()

    cfg = build_cfg_from_args(args)
    rho_g = [float(x) for x in args.rho_grid.split(",") if x.strip()]
    kap_g = [float(x) for x in args.kap_grid.split(",") if x.strip()]
    g_g = [float(x) for x in args.g_grid.split(",") if x.strip()]

    # ---- 探针 env：只为拿 obs_dim / act_dim 与默认口径 ----
    env0 = RSMAV2XEnv(cfg, seed=2000)
    obs0 = env0.reset(num_users=args.K, speed_kmh=args.speed)
    obs_dim = int(np.asarray(obs0).size)
    act_dim = env0.act_dim

    if args.algo == "ddpg":
        agent = DDPGAgent(obs_dim, act_dim, cfg, seed=0)
    else:
        agent = PPOAgent(obs_dim, act_dim, cfg, seed=0)
    ck = os.path.abspath(os.path.join(_ROOT, "scripts", args.ckpt))
    if not os.path.exists(ck):
        ck = os.path.abspath(args.ckpt)
    agent.load(ck)
    print(f"loaded ckpt: {ck}  (obs_dim={obs_dim}, act_dim={act_dim})")

    rows = []
    grid_rows_t0 = []
    for si in range(args.seeds):
        seed = 2000 + si
        env = RSMAV2XEnv(cfg, seed=seed)
        obs = env.reset(num_users=args.K, speed_kmh=args.speed)
        for t in range(args.steps):
            # ---------- 1) DDPG 动作 ----------
            a = np.asarray(agent.select(obs, deterministic=True)[0], dtype=float)
            par = env.decode_action(env._repair(a))
            info = env.evaluate(env._repair(a))
            rec = dict(
                seed=seed, t=t,
                rw_ddpg=float(info.reward), sse_ddpg=float(info.s_se_net),
                uok_ddpg=float(info.ok_rate), fid_ddpg=float(np.mean(info.fidelity)),
                rho_ddpg=float(par["rho"]), kap_ddpg=float(np.mean(par["kappa"])),
                g_ddpg=float(par["g_s"]),
                wmax_ddpg=float(np.max(par["w"])), wmin_ddpg=float(np.min(par["w"])),
            )
            # ---------- 2) 3 维网格 oracle（同一拍、同一信道）----------
            best = None
            for rho in rho_g:
                for kap in kap_g:
                    for g in g_g:
                        ag = build_action(env, rho, kap, g)
                        ig = env.evaluate(ag)
                        val = float(ig.reward)
                        if best is None or val > best[0]:
                            best = (val, rho, kap, g, float(ig.s_se_net),
                                    float(ig.ok_rate), float(np.mean(ig.fidelity)),
                                    ig)
                        if si == 0 and t == 0:
                            grid_rows_t0.append(dict(
                                rho=rho, kappa=kap, g=g, reward=val,
                                s_se_net=float(ig.s_se_net),
                                ok_rate=float(ig.ok_rate),
                                fid=float(np.mean(ig.fidelity)),
                                delay_ms=float(np.mean(ig.delay_ms)),
                            ))
            rec.update(rw_or=best[0], rho_or=best[1], kap_or=best[2], g_or=best[3],
                       sse_or=best[4], uok_or=best[5], fid_or=best[6])
            rec["gap"] = rec["rw_or"] - rec["rw_ddpg"]
            rows.append(rec)
            # ---------- 3) 推进环境 ----------
            obs, _, done, _ = env.step(a)
            if done:
                break

    p_dir = results_dir(cfg, args.tag)
    step_csv = os.path.join(p_dir, "probe4_steps.csv")
    with open(step_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    grid_csv = os.path.join(p_dir, "probe4_grid_t0.csv")
    with open(grid_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows_t0[0].keys()))
        w.writeheader()
        w.writerows(grid_rows_t0)

    # ---------------- 汇总 ----------------
    def col(k):
        return float(np.mean([r[k] for r in rows]))

    print(f"\n=== DDPG vs 3 维流形 oracle（K={args.K}, v={args.speed:.0f} km/h, "
          f"{args.seeds} seed × {args.steps} 步，网格 {len(rho_g)}×{len(kap_g)}×{len(g_g)}"
          f"={len(rho_g)*len(kap_g)*len(g_g)}）===")
    print(f"{'指标':<12}{'DDPG':>10}{'oracle':>10}{'差':>10}")
    for k, lab in (("rw", "reward"), ("sse", "s_se_net"), ("uok", "ok_rate"),
                   ("fid", "fid")):
        a_, b_ = col(f"{k}_ddpg"), col(f"{k}_or")
        print(f"{lab:<12}{a_:>10.4f}{b_:>10.4f}{b_ - a_:>+10.4f}")
    print(f"{'gap 逐拍均值':<12}{col('gap'):>10.4f}")
    print(f"{'gap 中位数':<12}{np.median([r['gap'] for r in rows]):>10.4f}")
    print(f"{'gap>0 占比':<12}{np.mean([r['gap'] > 1e-9 for r in rows]):>10.3f}")
    print("\n-- 动作对照（逐拍均值）--")
    print(f"{'':<10}{'rho':>8}{'kappa':>8}{'g':>8}{'w_max':>8}{'w_min':>8}")
    print(f"{'DDPG':<10}{col('rho_ddpg'):>8.3f}{col('kap_ddpg'):>8.3f}"
          f"{col('g_ddpg'):>8.3f}{col('wmax_ddpg'):>8.3f}{col('wmin_ddpg'):>8.3f}")
    print(f"{'oracle':<10}{col('rho_or'):>8.3f}{col('kap_or'):>8.3f}{col('g_or'):>8.3f}")
    print("\n-- 首拍网格的奖励分布（seed=2000, t=0）--")
    vals = np.array([r["reward"] for r in grid_rows_t0])
    print(f"   max={vals.max():.4f}  min={vals.min():.4f}  std={vals.std():.4f}"
          f"  unique={len(np.unique(np.round(vals, 6)))}/{len(vals)}")
    top = sorted(grid_rows_t0, key=lambda r: -r["reward"])[:5]
    for r in top:
        print(f"   rho={r['rho']:.2f} kap={r['kappa']:.2f} g={r['g']:.2f}"
              f" → rw={r['reward']:.4f} sse={r['s_se_net']:.1f}"
              f" uok={r['ok_rate']:.3f} fid={r['fid']:.4f} delay={r['delay_ms']:.1f}")
    print(f"\nsaved: {step_csv}")
    print(f"saved: {grid_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
