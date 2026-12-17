"""------------------------------------------------------------
窗口超参实验的"本体"诊断：DDPG 输出 (ρ,κ,g)≈(0.60,0.80,0.21) 是近退化解。

uok 与 EvenPolicy 同量级（0.414 vs 0.444），但 min_sat 更低、g 掉到下限附近。
若这是 (ρ,κ,g) 这三个常数本身造成的，那么把 EvenPolicy 钉在同一组常数上，
uok/min_sat 应同样低；若 EvenPolicy 在那组常数下仍明显更高，
差距就不是 uok 调度，而是 DDPG 的逐用户分配（β/w）。
------------------------------------------------------------
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np

from src import RSMAV2XEnv, EvenPolicy, build_agent, build_cfg_from_args, get_parser
from src.runner import _apply_overrides


def run_dd(cfg, K, steps=12000, seed=0):
    """按 dd_win1 的训练设定重放一次，返回 (agent, env, 逐时隙奖励)。"""
    c2 = dict(cfg)
    c2["rl"] = dict(cfg["rl"])
    c2["rl"].update(ddpg_utd=1, ddpg_noise=0.2, ddpg_noise_end=0.05,
                    ddpg_noise_decay_steps=4000)
    env = RSMAV2XEnv(c2, seed=seed)
    env.fixed_share = 0.65
    obs = env.reset(K, 50.0)
    ag = build_agent("ddpg", obs.size, env.act_dim, c2, seed=seed)
    z = np.load("results/dd_sca_bc1/sca_bc_K8_v50.npz")
    ag.pretrain_actor(np.asarray(z["obs"]), np.asarray(z["act"]), steps=800)
    R = []
    for t in range(steps):
        ag.set_progress(t)
        a = ag.select(obs)[0]
        a = _apply_overrides(env, np.asarray(a), c2["rl"], frac=t / steps)
        obs2, r, done, info = env.step(a, env.METHOD_RSMA_SEM)
        R.append(r)
        ag.update({"obs": obs[None], "act": a[None], "rew": np.array([r]),
                   "obs2": obs2[None], "done": np.array([float(done)])})
        obs = env.reset(K, 50.0) if done else obs2
    return ag, env, np.asarray(R, np.float64)


def main():
    ap = get_parser("窗口超参的 (ρ,κ,g) 对照")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = build_cfg_from_args(a)
    ag, env, R = run_dd(cfg, a.K, seed=a.seed)
    ps = [env.reset(a.K, 50.0) for _ in range(3)]
    out = [env.decode_action(ag.select(o, deterministic=True)[0]) for o in ps]
    rho = float(np.mean([p["rho"] for p in out]))
    kap = float(np.mean([np.mean(p["kappa"]) for p in out]))
    g = float(np.mean([p["g_s"] for p in out]))
    print(f"seed={a.seed}  恒定参数 ρ={rho:.3f} κ={kap:.3f} g={g:.3f}  末500步均奖励 {np.mean(R[-500:]):.4f}")

    # 参考：Even* 的常数（原 R3 选参）与 EvenPolicy 的默认常数
    cand = [("同组常数", rho, kap, g), ("Even*", 0.40, 0.50, 0.65)]
    env2 = RSMAV2XEnv(cfg, seed=0)
    env2.reset(a.K, 50.0)
    for nm, r, k, gg in cand:
        p = EvenPolicy(rho_mid=r, kappa_mid=k, g_mid=gg)
        print(f"{nm:6s} 反解后实际 ρ_raw/κ={p.kappa_mid:.3f} g={p._g(env2):.3f}"
              f"  （ρ 在解码时由 sigmoid(rho_raw) 给出 {r:.3f}）")


if __name__ == "__main__":
    main()
