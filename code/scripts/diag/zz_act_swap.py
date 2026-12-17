"""检查：DDPG 的动作与 Even*(0.4,0.5,0.65) 差多少，以及"只差在 β 倾斜"时有几分。

逐时隙把 DDPG 的动作各部分逐一替换成 Even* 的常数，看 reward 怎么变。
这能定位"到底是 ρ/g/κ 没学到位，还是 β 的差异化本身是坏事"。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser, EvenPolicy
from src.drl import AgentPolicy

ap = get_parser("动作替换诊断")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--seeds", type=int, default=2)
a = ap.parse_args()
cfg = build_cfg_from_args(a)
K = a.K


def _lgt(v):
    v = float(np.clip(v, 1e-4, 1 - 1e-4))
    return float(np.log(v / (1.0 - v)))


def even_act(env, rho=0.4, kap=0.5, g=0.65):
    """Even* 的反解动作（β、w 均分）。"""
    x = np.zeros(3 + 3 * K)
    x[0] = _lgt((rho - env.rho_min) / (env.rho_max - env.rho_min))
    x[1] = _lgt((kap - env.kappa_min) / (env.kappa_max - env.kappa_min))
    p = (g - env.g_min) / (env.g_max - env.g_min)
    x[1 + 3 * K] = _lgt(p)
    return x


def run(mix, seed):
    """mix: 用哪一份动作——'ddpg' / 'even' / 'ddpg_rho_even' / ..."""
    env = RSMAV2XEnv(cfg, seed=seed)
    env.fixed_share = 0.65
    obs = env.reset(K, 50.0)
    ag = build_agent("ddpg", obs.size, env.act_dim, cfg, seed=0)
    ag.load(a.ckpt)
    pol = AgentPolicy(ag, name="d")
    ev = even_act(env)
    R = []
    for t in range(a.steps):
        x = np.array(pol.act(obs, env, deterministic=True), np.float64)
        if mix == "ddpg":
            pass
        elif mix == "even":
            x = ev.copy()
        elif mix == "even_beta":          # Even 常数 + DDPG 的 β/w 倾斜
            x = ev.copy(); x[2 + K:2 + 3 * K] = np.asarray(pol.act(obs, env, True))[2 + K:2 + 3 * K]
        elif mix == "ddpg_rho":           # DDPG 全部，只把 ρ 换成 Even 的
            x[0] = ev[0]
        elif mix == "ddpg_g":             # 只把 g 换成 Even 的
            x[1 + 3 * K] = ev[1 + 3 * K]
        obs, r, done, info = env.step(x, env.METHOD_RSMA_SEM)
        R.append(info.reward)
        if done:
            obs = env.reset(K, 50.0)
    return float(np.mean(R))


for mix in ["even", "ddpg", "even_beta", "ddpg_rho", "ddpg_g"]:
    rs = [run(mix, 2000 + i) for i in range(a.seeds)]
    print(f"{mix:12s} reward={np.mean(rs):.4f}  ({', '.join(f'{x:.3f}' for x in rs)})")
