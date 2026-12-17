"""------------------------------------------------------------
长程训练探针：实际训练步数下的回报曲线与末态动作常数。

动机：§6.7.7 显示同一设定换训练种子，bench 在 0.872–0.921 之间散（约 0.05），
与 DDPG 落后 Even@best-g 的差距同量级。需要分清两件事：
  (a) 训练根本没收敛（末 2000 步回报还在升、动作常数还在漂）；
  (b) 训练收敛到了"比 Even 差"的解（回报平稳，但常数落在坏区域）。
只有先排除 (a)，才有资格把 (b) 写成结论。

本脚本直接复刻 runner.train_ddpg 的内层循环（不导入 runner，避免 16000 步上限
与 max_seconds 的影响），每 4000 步打印末 2000 步平均回报、当前探索噪声，
以及 actor 在 64 个真实状态上的 (rho, kappa 均值, g) 均值。

用法：
  python scripts/diag/zz_long.py --tag long --steps 40000 --K 8 --seed 0
  python scripts/diag/zz_long.py --tag long_nobc --steps 20000 --no-bc
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse
import time

import numpy as np
import torch

from src.config import load_config
from src.env import RSMAV2XEnv
from src.drl import DDPGAgent
from src.runner import _apply_overrides

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BC = "results/dd_sca_bc1/sca_bc_K8_v50.npz"
BATCH = 128


def typed(old, v):
    if old is None:
        return v
    if isinstance(old, bool):
        return str(v).lower() == "true"
    return type(old)(v)


def probe(agent, obs):
    """在给定的一批真实观测上读 actor 的确定性输出，解码成 (rho, kappa, g)。

    注意用 _norm_batch 而不是 _norm_obs：后者会推进观测统计量，在探针里调用会
    污染训练用的归一化状态（第一次跑就因为把 64 维批塞给逐条递推而崩）。
    """
    with torch.no_grad():
        acts = agent.actor(agent._norm_batch(obs)).numpy()
    acts = np.atleast_2d(acts)
    a0 = acts[:, 0]
    rho = (a0 + 1) / 2 * (0.95 - 0.25) + 0.25
    kappa = acts[:, 1] * float(agent.per_dim_scale[1]) / 2.0 + 0.5
    act_dim = acts.shape[1]
    K = (act_dim - 3) // 3
    g = 0.25 + (0.9 - 0.25) / (1 + np.exp(-acts[:, 1 + 3 * K]))
    return float(rho.mean()), float(kappa.mean()), float(g.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--bc-steps", type=int, default=800)
    ap.add_argument("--no-bc", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="同 train.py，如 rl.ddpg_utd=3")
    a = ap.parse_args()

    cfg = load_config(os.path.join(CODE, "configs", "default.yaml"))
    for kv in a.set:
        k, v = kv.split("=", 1)
        sec, key = k.rsplit(".", 1)
        cfg.setdefault(sec, {})
        cfg[sec][key] = typed(cfg[sec].get(key), v)

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    env = RSMAV2XEnv(cfg, seed=a.seed * 1000 + 7)
    # env.obs_dim / act_dim 依赖 self.K，必须先 reset 再建网络（runner 同序）
    obs = env.reset(a.K, a.speed)
    agent = DDPGAgent(env.obs_dim, env.act_dim, cfg, seed=a.seed)
    print(f"obs_dim={env.obs_dim} act_dim={env.act_dim} K={a.K}", flush=True)

    if not a.no_bc and os.path.exists(os.path.join(CODE, BC)):
        z = np.load(os.path.join(CODE, BC))
        r = agent.pretrain_actor(np.asarray(z["obs"]), np.asarray(z["act"]), steps=a.bc_steps)
        print(f"BC n={len(z['obs'])} steps={a.bc_steps} mse={r['bc/mse']:.4f}", flush=True)

    # 探针锚点：训练开始前抓一批状态，之后一直用同一批，观察动作常数怎么漂
    probe_obs = np.stack([obs] * 1)
    for _ in range(63):
        o, _, d, _ = env.step(np.zeros(env.act_dim), env.METHOD_RSMA_SEM)
        if d:
            o = env.reset(a.K, a.speed)
        probe_obs = np.vstack([probe_obs, o])
    obs = env.reset(a.K, a.speed)
    obs_n = agent._norm_obs(obs)

    utd = int(cfg["rl"].get("ddpg_utd", 2))
    bufs = [[], [], [], [], []]
    rewards = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        agent.set_progress(step)
        act, _, _ = agent.select(obs)
        act = _apply_overrides(env, np.asarray(act, np.float64), cfg["rl"], frac=step / a.steps)
        obs2, rew, done, info = env.step(act, env.METHOD_RSMA_SEM)
        obs2_n = agent._norm_obs(obs2)
        bufs[0].append(obs_n); bufs[1].append(act); bufs[2].append(rew)
        bufs[3].append(obs2_n); bufs[4].append(float(done))
        rewards.append(rew)
        if len(bufs[0]) > 200_000:
            for b in bufs:
                del b[0]
        if done:
            obs, obs_n = env.reset(a.K, a.speed), None
        else:
            obs, obs_n = obs2, obs2_n
        if obs_n is None:
            obs_n = agent._norm_obs(obs)
        if step >= 1000 and len(bufs[0]) >= BATCH:
            for _ in range(max(utd, 1)):
                idx = np.random.randint(0, len(bufs[0]), size=BATCH)
                agent.update({
                    "obs": np.asarray([bufs[0][i] for i in idx]),
                    "act": np.asarray([bufs[1][i] for i in idx]),
                    "rew": np.asarray([bufs[2][i] for i in idx]),
                    "obs2": np.asarray([bufs[3][i] for i in idx]),
                    "done": np.asarray([bufs[4][i] for i in idx]),
                })
        if step % 4000 == 0:
            pr, pk, pg = probe(agent, probe_obs)
            print(f"[{a.tag}] step={step:6d} r2k={np.mean(rewards[-2000:]):.4f} "
                  f"noise={agent.noise:.3f} rho={pr:.3f} kappa={pk:.3f} g={pg:.3f} "
                  f"{time.time()-t0:6.1f}s", flush=True)
    print(f"[{a.tag}] done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
