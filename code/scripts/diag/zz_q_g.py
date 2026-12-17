"""------------------------------------------------------------
DDPG 为什么越训越把 g 学小？——量 critic 在 g 这一维上的<bias>。

actor 的梯度是 dQ/da；若 critic 在 g 大处系统性低报 Q，actor 就会
把 g 往下压。blocked（warmup 前）经验池里全是随机策略采的点，
横跨整个 g 范围 ⇒ 用同一批 (s,a) 算 critic 的 TD 预测，再按 g 分箱
看"预测 Q 随 g 怎么变"。若箱间差异远小于箱内方差，就是噪声；
若单调下降，就是 critic 有偏，不是 actor 的问题。
同时用经典设定（γ=0.99, τ=5e-3, 更大网络）跑一遍真实训练，
看 g 的去向是否改变——判别"算法超参问题"还是"奖励/环境问题"。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np
import torch

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.runner import _apply_overrides


def main():
    ap = get_parser("critic 在 g 维上的偏差")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--n", type=int, default=600, help="随机采样条数")
    ap.add_argument("--rounds", type=int, default=3, help="每轮随机策略重采")
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    K = a.K
    env = RSMAV2XEnv(cfg, seed=0)
    env.fixed_share = 0.65
    ag = build_agent("ddpg", env.reset(K, 50.0).size, env.act_dim, cfg, seed=0)
    ig = 1 + 3 * K
    rng = np.random.default_rng(0)

    O, A, R = [], [], []
    for _ in range(a.rounds):
        obs = env.reset(K, 50.0)
        for t in range(a.n):
            # 在 g 上直接均匀撒点，其它维用均匀随机（等价于 sigma 很大的探索）
            x = rng.normal(0, 1.0, size=env.act_dim)
            x[ig] = rng.uniform(-1.5, 1.5)
            x = np.clip(x, -2.0, 2.0)
            obs2, r, done, info = env.step(x, env.METHOD_RSMA_SEM)
            O.append(obs); A.append(x); R.append(r)
            obs = env.reset(K, 50.0) if done else obs2
    O = np.asarray(O, np.float64); A = np.asarray(A, np.float64)
    R = np.asarray(R, np.float64)
    g = np.array([env.decode_action(A[i])["g_s"] for i in range(len(A))])

    # 先按"重演经验池"的方式训练 critic 一小段，才有 Q 可言
    om, ov = O.mean(0), np.maximum(O.var(0), 1e-6)
    On = (O - om) / np.sqrt(ov)
    for it in range(3000):
        idx = rng.integers(0, len(A), size=256)
        # 用 r 作回归目标（γ=0），只看 Q 对 (s,a) 的拟合是否与 g 单调
        with torch.no_grad():
            y = torch.as_tensor(R[idx], dtype=torch.float32).unsqueeze(-1)
        q1, q2 = ag.critic(torch.as_tensor(On[idx], dtype=torch.float32),
                           torch.as_tensor(A[idx], dtype=torch.float32))
        loss = torch.nn.functional.mse_loss(q1, y) + torch.nn.functional.mse_loss(q2, y)
        ag.opt_c.zero_grad(); loss.backward(); ag.opt_c.step()
    with torch.no_grad():
        q, _ = ag.critic(torch.as_tensor(On, dtype=torch.float32),
                         torch.as_tensor(A, dtype=torch.float32))
    q = q.numpy().ravel()
    print("奖励均值 %.4f  Q 均值 %.4f  R2=%.3f" % (R.mean(), q.mean(),
          1 - ((q - R) ** 2).mean() / R.var()))
    edges = np.linspace(0, 1, 11)
    print("  g 箱       n    Q 均值    实际 R 均值")
    for i in range(10):
        m = (g >= edges[i]) & (g < edges[i + 1] + (1e-9 if i == 9 else 0))
        if m.sum() < 10:
            continue
        print("  [%.1f,%.1f)  %4d  %8.4f  %8.4f" % (edges[i], edges[i + 1], m.sum(),
                                                  q[m].mean(), np.asarray(R)[m].mean()))


if __name__ == "__main__":
    main()
