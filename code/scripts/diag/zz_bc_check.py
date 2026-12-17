"""------------------------------------------------------------
BC 预训练验证：DDPG 真的拿 SCA 标签做了监督回归吗？

`pretrain_actor` 如果"没起作用"（例如数据路径没读到、损失没下降），
上面所有"BC 也追不平 Even*"的结论都站不住。这里直接量两件事：
  · DDPG 在评测 seed 上的动作，与"同样状态下 SCA 会给出的动作"的距离
    （BC 前 = 原始 DDPG，BC 后 = dd_bc_*，对照 Random）；
  · 训练日志里 BC 损失的下降幅度。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.drl import AgentPolicy


def avg_par(env, a_raw):
    p = env.decode_action(a_raw)
    return np.array([p["rho"], float(np.mean(p["kappa"])), float(p["g_s"])])


def main():
    ap = get_parser("BC 验证")
    ap.add_argument("--ckpt", default="", help="留空则只看 SCA 标签本身")
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    K = 8
    env = RSMAV2XEnv(cfg, seed=2000)
    env.fixed_share = 0.65
    obs = env.reset(K, 50.0)
    pol = None
    if a.ckpt:
        ag = build_agent("ddpg", obs.size, env.act_dim, cfg, seed=0)
        ag.load(a.ckpt)
        pol = AgentPolicy(ag, name="d")

    d = np.load("results/dd_sca_bc1/sca_bc_K8_v50.npz")
    print("npz keys:", list(d.keys()))
    act = np.asarray(d["act"], np.float64)
    obs_v = np.asarray(d["obs"], np.float64)
    print(f"标签条数 {act.shape[0]}，act_dim {act.shape[1]}")

    # 标签本身的 rho/kappa/g 分布（用同一个 env 解码）
    pars = np.array([avg_par(env, x) for x in act])
    print(f"SCA 标签 (rho, kappa, g): 每维均值 {pars.mean(0).round(3)}  标准差 {pars.std(0).round(3)}")

    if pol is not None:
        # 同一批状态喂给 DDPG，看它的输出离 SCA 标签多远
        pred = np.array([avg_par(env, pol.act(o, env, True)) for o in obs_v[:200]])
        tgt = pars[:200]
        print(f"DDPG 在同样状态上的 (rho, kappa, g) 均值 {pred.mean(0).round(3)}")
        print(f"逐维 RMSE vs SCA 标签: {np.sqrt(((pred - tgt) ** 2).mean(0)).round(3)}")
        # 平均动作（BC 最容易学到的东西）
        m = act.mean(0)
        p = avg_par(env, m)
        print(f"标签的平均动作解码后: (rho {p[0]:.3f}, kappa {p[1]:.3f}, g {p[2]:.3f})")
        pp = np.array([avg_par(env, pol.act(o, env, True)) for o in obs_v[:50]])
        print(f"DDPG 平均 (rho {pp[:, 0].mean():.3f}, kappa {pp[:, 1].mean():.3f}, "
              f"g {pp[:, 2].mean():.3f})")


if __name__ == "__main__":
    main()
