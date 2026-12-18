"""
probe_reward_sensitivity.py —— 诊断：奖励对动作的局部敏感性到底有多"平"
-------------------------------------------------------------------------
动机（2026-12-18）：
    反复出现的"0.05 量级差距"（DDPG 0.9216 vs Even 0.9685）一直归因于
    "训练不够"。但 reward 里 0.40·mean(user_ok) 项，user_ok 是 K 个 0/1
    指示量的均值 ⇒ 该项只能取 {0, 1/K, ..., 1}，步长 0.40/K = 0.05（K=8）。
    如果动作的 27 维里大多数对 reward 的局部斜率为 0，那么策略梯度能拿到的
    信号就只有"整格跳变"，与训练步数无关。本脚本把这个说法量化。

三件事：
  A. 逐维有限差分：27 维各扰 ±δ，统计"完全无响应"的维度占比
  B. 奖励取值谱：随机采 N 个动作，看 reward 落在几个台阶上、台阶间距多少
  C. 分解：把 reward 的三个分量（sse_rel / ok / 1-violation）分开看谁在跳

用法（code/ 下）：
    python scripts/probe_reward_sensitivity.py --K 8 --speed 50 --nt 4
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, build_cfg_from_args, get_parser   # noqa: E402
from src.env import _sigmoid                                  # noqa: E402


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def act_from_par(env, rho=0.4, kappa=0.6, g=0.65, beta=None, w=None):
    """把物理参数反解成 raw logit 动作（decode_action 的逆）。"""
    K = env.K
    a = np.zeros(env.act_dim)
    a[0] = _logit((rho - env.rho_min) / (env.rho_max - env.rho_min))
    # κ：均值维 a[1] + 偏差维 a[2:2+K]（偏差被中心化，故全零偏差即可）
    a[1] = _logit((kappa - env.kappa_min) / (env.kappa_max - env.kappa_min))
    a[2:2 + K] = 0.0
    beta = np.full(K, 1.0 / K) if beta is None else np.asarray(beta, float)
    a[2 + K:2 + 2 * K] = np.log(np.maximum(beta / np.sum(beta), 1e-12))
    w = np.full(K, 1.0 / K) if w is None else np.asarray(w, float)
    w = w / np.sum(w)
    wr = np.maximum((w - env.w_floor / K) / (1.0 - env.w_floor), 1e-12)
    a[2 + 2 * K:2 + 3 * K] = np.log(wr)
    a[1 + 3 * K] = _logit((g - env.g_min) / (env.g_max - env.g_min))
    return a


def parts(info, env):
    K = env.K
    rcfg = env.cfg.get("reward", {}) or {}
    sse_ref = float(rcfg.get("sse_ref_per_user", 8.75)) * K
    return (min(float(info.s_se_net) / sse_ref, 1.5),
            float(info.ok_rate),
            1.0 - float(info.violation))


def main() -> int:
    ap = get_parser("奖励敏感性诊断")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--nt", type=int, default=4)
    args = ap.parse_args()
    cfg = build_cfg_from_args(args)

    dims = ["rho", "kap_mu"] + [f"kap_dev{k}" for k in range(args.K)] + \
           [f"beta{k}" for k in range(args.K)] + \
           [f"w{k}" for k in range(args.K)] + ["g"]
    deltas = (0.05, 0.5)
    zero_cnt = {d: 0 for d in deltas}
    tot = {d: 0 for d in deltas}
    per_dim = np.zeros((len(dims), len(deltas)))
    lvl_all, ok_all, viol_all = [], [], []

    for si in range(args.seeds):
        seed = 2000 + si
        env = RSMAV2XEnv(cfg, seed=seed)
        env.reset(args.K, args.speed)
        n_steps = int(env.episode_len)
        ts = [int(round(x)) for x in np.linspace(0, n_steps - 1, args.nt)]
        for t in ts:
            env.t = t
            env._apply_traj(t)
            a0 = act_from_par(env)
            base = env.evaluate(a0)
            r0 = float(base.reward)
            lvl_all.append(r0)
            ok_all.append(float(base.ok_rate))
            viol_all.append(float(base.violation))
            for di, name in enumerate(dims):
                for j, dl in enumerate(deltas):
                    ap_ = a0.copy()
                    am = a0.copy()
                    ap_[di] += dl
                    am[di] -= dl
                    d = abs(float(env.evaluate(ap_).reward) - float(env.evaluate(am).reward))
                    per_dim[di, j] += d
                    tot[dl] += 1
                    if d < 1e-12:
                        zero_cnt[dl] += 1
    print("\n===== A. 逐维有限差分（%d 个状态 × 27 维）=====" % (args.seeds * args.nt))
    for j, dl in enumerate(deltas):
        z = zero_cnt[dl] / max(tot[dl], 1)
        print("  δ=%.2f : 完全无响应的维度占比 %.3f   平均|Δreward| %.5f"
              % (dl, z, per_dim[:, j].sum() / max(tot[dl], 1)))
    print("\n  逐维平均|Δreward|（δ=0.5，按大小排序）")
    order = np.argsort(-per_dim[:, 1])
    for di in order:
        print("    %-10s %.5f" % (dims[di], per_dim[di, 1] / (args.seeds * args.nt)))

    # B/C. 随机动作的奖励谱
    rng = np.random.default_rng(0)
    env = RSMAV2XEnv(cfg, seed=2000)
    env.reset(args.K, args.speed)
    env.t = 0
    env._apply_traj(0)
    N = 1500
    R = np.empty(N)
    C = np.empty((N, 3))
    for i in range(N):
        a = rng.uniform(-2.0, 2.0, env.act_dim)
        info = env.evaluate(a)
        R[i] = float(info.reward)
        C[i] = parts(info, env)
    print("\n===== B. 随机动作 %d 个（K=%d, seed=2000, t=0）=====" % (N, args.K))
    print("  reward: min %.4f  max %.4f  std %.4f" % (R.min(), R.max(), R.std()))
    u = np.unique(np.round(R, 9))
    print("  reward 不同取值个数 %d（1500 个样本）" % len(u))
    occ = np.bincount(np.round((R - R.min()) / 0.05).astype(int))
    top = np.argsort(-occ)[:5]
    print("  落在 0.05 步长格上的前 5 格（格号:占比）: " +
          ", ".join("%d:%.2f" % (g_, occ[g_] / N) for g_ in top if occ[g_] > 0))
    print("\n===== C. 三个分量各自的取值范围 =====")
    for j, nm in enumerate(["sse_rel (0.40)", "ok_rate (0.40)", "1-violation (0.20)"]):
        print("  %-20s min %.4f max %.4f std %.4f  不同取值 %d"
              % (nm, C[:, j].min(), C[:, j].max(), C[:, j].std(),
                 len(np.unique(np.round(C[:, j], 9)))))
    print("\n  参考：0.40/K 的台阶高度 = %.4f" % (0.40 / args.K))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
