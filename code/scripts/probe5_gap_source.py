# -*- coding: utf-8 -*-
"""
probe5_gap_source.py —— 只读探针：probe4 测出的 0.10 差距，到底出在哪一维？

probe4 的结论
-------------
在同一拍、同一信道、同一奖励下，把动作限制在 (ρ, κ 统一值, g) 三维网格里穷举，
reward 能到 0.9840，而 DDPG 只有 0.8822（4 seed × 100 步，gap>0 占 99.2%）。
拆开看：gap = 0.40·Δok_rate + 0.20·Δ(1−viol) + 0 = 0.0733 + 0.0285，
S-SE 项贡献 0（s_se_net/48 最小 526，恒饱和在 1.5）。

这说明"还有 0.10 可拿"，但没说明该改哪儿。本探针回答的是：
把 DDPG 自己的 ρ̂、κ̂ 钉住，只放开**一个**维度扫网格，能补回多少 gap？

    rw_base       DDPG 原始动作
    rw_g          只调 g（ρ、κ 用 DDPG 的）
    rw_k          只调 κ（ρ、g 用 DDPG 的）
    rw_r          只调 ρ（κ、g 用 DDPG 的）
    rw_or         三维全放开（probe4 的 oracle，上界）

判读规则（写进论文/汇报时要照抄，别越界）
  · 若某一维单独就能吃掉大部分 gap ⇒ 病灶是"这一维学偏了"（方向错，不是不会权衡），
    对应的改法是**参数化/动作头**层面的，不是加网络容量。
  · 若每一维单独都补不回、必须两三维一起动 ⇒ 病灶是"不会联合权衡"，
    对应 CMDP/拉格朗日或更强的策略类（SAC）。
  · 若单维补回很多但 DDPG 训练却学不到 ⇒ 奖励/观测里这一维缺乏可学的梯度
    （台阶、饱和），对应奖励重标定，而不是换算法。

注意
  · 单维扫描时 κ 被压成统一值（偏差维置 0），因此 rw_k 同时含"去掉了逐用户偏差"的
    效应；这是刻意与 probe4 的 oracle 同族，便于横向比较。
  · oracle 逐拍知情（非因果），是上界，不得写进可实现结果表。

用法
  python scripts/probe5_gap_source.py --K 8 --speed 50 --seeds 4 --steps 100 \
      --ckpt ../checkpoints/ms_base_s0/agent.pt --tag probe5_gap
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
    """与 probe4 完全一致的动作族：ρ 统一、κ 全用户相同、β/w 均分、g 统一。"""
    a = np.zeros(env.act_dim, dtype=float)
    a[0] = _logit((rho - env.rho_min) / (env.rho_max - env.rho_min))
    a[1] = _logit((kappa - env.kappa_min) / (env.kappa_max - env.kappa_min))
    a[env.g_index] = _logit((g - env.g_min) / max(env.g_max - env.g_min, 1e-9))
    return a


def main() -> int:
    ap = get_parser("probe5: 差距来源的单维切片分解（只读）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--ckpt", default="../checkpoints/ms_base_s0/agent.pt")
    ap.add_argument("--algo", default="ddpg", choices=["ddpg", "ppo"])
    ap.add_argument("--rho-grid", default="0.30,0.45,0.60,0.75")
    ap.add_argument("--kap-grid", default="0.30,0.40,0.50,0.60,0.75,0.90,1.00")
    ap.add_argument("--g-grid", default="0.20,0.40,0.60,0.80")
    ap.add_argument("--tag", default="probe5_gap")
    args = ap.parse_args()

    cfg = build_cfg_from_args(args)
    rho_g = [float(x) for x in args.rho_grid.split(",") if x.strip()]
    kap_g = [float(x) for x in args.kap_grid.split(",") if x.strip()]
    g_g = [float(x) for x in args.g_grid.split(",") if x.strip()]

    env0 = RSMAV2XEnv(cfg, seed=2000)
    obs0 = env0.reset(num_users=args.K, speed_kmh=args.speed)
    obs_dim, act_dim = int(np.asarray(obs0).size), env0.act_dim

    agent = DDPGAgent(obs_dim, act_dim, cfg, seed=0) if args.algo == "ddpg" \
        else PPOAgent(obs_dim, act_dim, cfg, seed=0)
    ck = os.path.abspath(os.path.join(_ROOT, "scripts", args.ckpt))
    if not os.path.exists(ck):
        ck = os.path.abspath(args.ckpt)
    agent.load(ck)
    print(f"loaded ckpt: {ck}  (obs_dim={obs_dim}, act_dim={act_dim})")

    rows = []
    for si in range(args.seeds):
        seed = 2000 + si
        env = RSMAV2XEnv(cfg, seed=seed)
        obs = env.reset(num_users=args.K, speed_kmh=args.speed)
        for t in range(args.steps):
            a = np.asarray(agent.select(obs, deterministic=True)[0], dtype=float)
            par = env.decode_action(env._repair(a))
            rho_d = float(par["rho"])
            kap_d = float(np.mean(par["kappa"]))
            g_d = float(par["g_s"])
            base = env.evaluate(env._repair(a))
            # 对照组：把 DDPG 自己的 (ρ,κ,g) 装进"统一族"动作里、不做任何优化。
            # 它扣除掉"丢掉逐用户 κ 偏差"这一参数化损失，使下面的单维增益是干净的。
            ctrl = env.evaluate(build_action(env, rho_d, kap_d, g_d))

            # 只放开一维
            def best_over(key: str):
                best = None
                for val in {"rho": rho_g, "kappa": kap_g, "g": g_g}[key]:
                    r_ = rho_d if key != "rho" else val
                    k_ = kap_d if key != "kappa" else val
                    g_ = g_d if key != "g" else val
                    g_ = float(np.clip(g_, env.g_min, env.g_max))
                    inf = env.evaluate(build_action(env, r_, k_, g_))
                    v = float(inf.reward)
                    if best is None or v > best[0]:
                        best = (v, val)
                return best

            bg, bk, br = best_over("g"), best_over("kappa"), best_over("rho")

            # 三维全放开（oracle）
            bfull = None
            for r_ in rho_g:
                for k_ in kap_g:
                    for g_ in g_g:
                        inf = env.evaluate(build_action(env, r_, k_, g_))
                        v = float(inf.reward)
                        if bfull is None or v > bfull[0]:
                            bfull = (v, r_, k_, g_)

            rows.append(dict(
                seed=seed, t=t,
                rw=float(base.reward), uok=float(base.ok_rate),
                rho=rho_d, kap=kap_d, g=g_d,
                rw_u=float(ctrl.reward), uok_u=float(ctrl.ok_rate),
                rw_g=bg[0], g_star=bg[1],
                rw_k=bk[0], kap_star=bk[1],
                rw_r=br[0], rho_star=br[1],
                rw_or=bfull[0], rho_or=bfull[1], kap_or=bfull[2], g_or=bfull[3],
            ))
            obs, _, done, _ = env.step(a)
            if done:
                break

    p_dir = results_dir(cfg, args.tag)
    csv_path = os.path.join(p_dir, "probe5_steps.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return float(np.mean([r[k] for r in rows]))

    rw, rw_g, rw_k, rw_r, rw_or = col("rw"), col("rw_g"), col("rw_k"), col("rw_r"), col("rw_or")
    rw_u = col("rw_u")
    print(f"\n=== 单维切片分解（K={args.K}, v={args.speed:.0f}, {args.seeds} seed × {args.steps} 步）===")
    print(f"对照组（同一 (ρ,κ̄,g) 装进统一族、不优化）: reward={rw_u:.4f}"
          f"  ⇒ 丢掉逐用户 κ 偏差的参数化代价 = {rw_u - rw:+.4f}")
    print()
    print(f"{'动作族':<22}{'reward':>10}{'补回 gap':>12}{'占全 gap':>11}")
    tot = rw_or - rw
    for lab, v in (("DDPG 原始", rw), ("统一族对照(不优化)", rw_u),
                   ("只调 g", rw_g), ("只调 κ", rw_k),
                   ("只调 ρ", rw_r), ("三维全放开(oracle)", rw_or)):
        share = (v - rw) / tot * 100 if tot > 1e-9 else 0.0
        print(f"{lab:<22}{v:>10.4f}{v - rw:>+12.4f}{share:>10.1f}%")
    print(f"\n全 gap = {tot:+.4f}")
    print(f"净增益（相对统一族对照）: " +
          "  ".join(f"{lab}={v - rw_u:+.4f}" for lab, v in
                    (("g", rw_g), ("κ", rw_k), ("ρ", rw_r), ("all", rw_or))))
    print("\n-- 策略实际取值 vs 切片最优（逐拍均值）--")
    print(f"{'':<10}{'自身':>8}{'切片最优':>10}{'差':>8}")
    for lab, a_k, b_k in (("rho", "rho", "rho_star"), ("kappa", "kap", "kap_star"),
                          ("g", "g", "g_star")):
        print(f"{lab:<10}{col(a_k):>8.3f}{col(b_k):>10.3f}{col(b_k) - col(a_k):>+8.3f}")
    print(f"\n{'三维 oracle':<10}{'':>8}{'':>10}", end="")
    print(f"\n  rho*={col('rho_or'):.3f}  kap*={col('kap_or'):.3f}  g*={col('g_or'):.3f}")
    print(f"\n注：切片最优里 κ 被压成统一值，故 rw_k 含'去掉逐用户偏差'的效应。")
    print(f"saved: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
