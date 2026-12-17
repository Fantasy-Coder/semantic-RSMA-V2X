"""SCA 解 → 离线动作标签（用于 actor 的 BC 初始化）。

目的：实验记录 §6.7.6 里 DDPG 输给 Even@best-g 约 0.06，诊断结论是
"单步 TD 误差学不到'找一个好常数组合'"，而 Actor 的表达力没有问题。
因此这里把 **SCA-BCD 的逐时隙最优动作** 采成 (obs, act, rew) 标签，
供 `rl.ddpg_bc_data` 直接做监督预训练（不经过 critic、不经过 TD），
再从这个初始点继续跑 DDPG。

与 §6.7.6 里失败的两种做法的区别（论文要写清楚）：
  · 启发式热启动 / DDPG-BC(α=0.5)：标签来自 Even/Tilted 这类**手挑常数**，
    其本身就是被我们超过的对象，把 actor 拉过去只会更差；
  · 本脚本：标签来自**逐时隙求优的 SCA-BCD**，其 reward 1.0687 高于 Even*
    0.9352，是"值得模仿"的轨迹。仍然不改算法、不改评测口径。

口径：
  · 只用作**离线标签**，不进入评测；
  · SCA 在 seed 1000–1003 上采样（与评测 seed 2000+、选参 seed 1500–1503
    均不重叠），避免把评测轨迹背下来；
  · 存成 npz：obs / act / rew / done / seed / K / speed。
"""
from __future__ import annotations

import os
import sys
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import build_cfg_from_args, get_parser, results_dir  # noqa: E402
from src.env import RSMAV2XEnv  # noqa: E402
from dd_sca import policy_factory, FnPolicy, solve_even_grid  # noqa: E402


def main() -> int:
    ap = get_parser("SCA 解 → 离线动作标签（BC 初始化用）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=1000,
                    help="采样 seed 起点（须与评测 2000+、选参 1500+ 不重叠）")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--tag", default="dd_sca_bc")
    args = ap.parse_args()
    cfg = build_cfg_from_args(args)
    K, speed, steps = args.K, args.speed, args.steps

    env0 = RSMAV2XEnv(cfg, seed=0)
    env0.reset(K, speed)
    # SCA 的起点：(ρ,κ,g) 用选参 seed 上的 Even 网格最优（与 dd_sca 一致）
    even_best, even_r, _ = solve_even_grid(
        cfg, K, speed, list(range(1500, 1504)), steps)
    print(f"  [SCA-BC] Even 选参最优 {even_best} reward={even_r:.4f}", flush=True)
    pol = FnPolicy(policy_factory(env0, even_best, K, speed))

    obs_l, act_l, rew_l, done_l, ep_l = [], [], [], [], []
    seed_list = list(range(args.seed0, args.seed0 + args.seeds))
    t_all = time.perf_counter()
    for sd in seed_list:
        env = RSMAV2XEnv(cfg, seed=int(sd))
        obs = env.reset(K, speed)
        env.freeze(True)
        for t in range(steps):
            a = np.asarray(pol.act(obs, env), dtype=np.float32)[:env.act_dim]
            info = env.evaluate(a)
            obs_l.append(np.asarray(obs, np.float32))
            act_l.append(a)
            rew_l.append(float(info.reward))
            done_l.append(float(env.t >= env.episode_len - 1))
            ep_l.append(int(sd))
            obs, _, done, _ = env.step(env._repair(a))
            if done:
                obs = env.reset(K, speed)
        print(f"    seed {sd}: 平均 reward {np.mean(rew_l[-steps:]):.4f}", flush=True)
    print(f"  采样完成 {len(obs_l)} 条，用时 {time.perf_counter() - t_all:.1f}s",
          flush=True)

    d = results_dir(cfg, args.tag)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"sca_bc_K{K}_v{int(speed)}.npz")
    np.savez_compressed(path, obs=np.stack(obs_l), act=np.stack(act_l),
                        rew=np.asarray(rew_l, np.float64),
                        done=np.asarray(done_l, np.float32),
                        seed=np.asarray(ep_l, np.int64),
                        K=np.int64(K), speed=np.float64(speed))
    print("落盘", path, flush=True)
    print(f"  act 均值 {np.stack(act_l).mean(0)[:3]} … "
          f"act 标准差 {np.stack(act_l).std(0).mean():.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
