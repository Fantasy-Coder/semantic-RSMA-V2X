# -*- coding: utf-8 -*-
"""抽取 DDPG 实际采样的 (状态, 动作) 对，落到 npz，供"演员-批评家热启动"用。

为什么要这一步：现在 DDPG 的病灶是提出动作（proposal）太差 —— 12000 步里
actor 在 ρ/κ 上停在常数附近，梯度找不到更好的点。而同一个环境里模拟一遍
Even / Tilted-Even / Random，就有一整套**已验证过奖励**的动作。把它们先
灌进 replay buffer 作为初始数据，不该改变算法本身，只是把"1.2 万步能找到
的动作空间"扩到"启发式覆盖到的动作空间"。这不算削弱基线 —— 基线在评测时
用同一套环境单独跑，得到的仍是它自己的分数。

用法：python dd_seed_replay.py <out.npz> [K] [speed] [episodes_per_pol]
"""
import os, sys
from pathlib import Path

# 路径锚定在本文件上：scripts/ 的上一级就是 code/（仓库迁移不用改这里）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import RSMAV2XEnv, build_cfg_from_args, get_parser
from src.baselines import EvenPolicy, TiltedEvenPolicy, RandomPolicy

out = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
speed = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0
eps = int(sys.argv[4]) if len(sys.argv) > 4 else 20

cfg = build_cfg_from_args(get_parser("x").parse_args([]))
env0 = RSMAV2XEnv(cfg, seed=0)
obs0 = env0.reset(K, speed)
D, A = obs0.size, env0.act_dim

pols = [
    EvenPolicy(rho_mid=0.4, kappa_mid=0.6, g_mid=0.3),
    EvenPolicy(rho_mid=0.3, kappa_mid=0.5, g_mid=0.4),
    EvenPolicy(rho_mid=0.5, kappa_mid=0.7, g_mid=0.2),
    EvenPolicy(rho_mid=0.4, kappa_mid=0.6, g_mid=0.45),
    TiltedEvenPolicy(rho_mid=0.5, g_mid=0.3),
    RandomPolicy(seed=7),
]
O, A_, R, O2, DN = [], [], [], [], []
for p in pols:
    for e in range(eps):
        env = RSMAV2XEnv(cfg, seed=3000 + e)
        obs = env.reset(K, speed)
        env.freeze(False)                 # 用随机信道，别只覆盖一条轨迹
        p.reset()
        for t in range(100):
            a = p.act(obs, env)
            obs2, r, done, info = env.step(a, method="RSMA-Sem")
            O.append(obs.astype(np.float32)); A_.append(a.astype(np.float32))
            R.append(float(r)); DN.append(float(done))
            O2.append(obs2.astype(np.float32))
            obs = obs2
            if done:
                obs = env.reset(K, speed)
    print(" ", p.name, "done, 累计样本", len(O))

np.savez_compressed(out, obs=np.asarray(O), act=np.asarray(A_), rew=np.asarray(R),
                    obs2=np.asarray(O2), done=np.asarray(DN))
print("落盘", out, " n =", len(O), " reward mean = %.4f" % float(np.mean(R)))
