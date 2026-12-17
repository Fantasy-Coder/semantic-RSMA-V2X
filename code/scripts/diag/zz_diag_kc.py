# -*- coding: utf-8 -*-
"""公共流码率 κ_c 扫描：组播由最弱成员决定，压 κ_c 是不是那条"出路"？

1-layer RSMA 里公共码字速率取 min_k C_{c,k}（Clerckx 标准式），
弱成员卡住的是"每 Hz 能搬多少**比特**"，而不是"能搬多少**语义**"：
语义码率 κ 抬上去，包的比特数按 1/κ 缩，弱成员的组播瓶颈就松开。
代价是条件解码的保真度 ρ_c 下降（ρ=ρ_p·[g_s·Λ+(1-g_s)]，Λ 含 ω 底子）。

故 κ_c 是**合法的策略动作**（策略本来就有 κ_k 维），本脚本量化它：
  g∈{0.25,0.5} × κ_c∈{0.25,0.4,0.6,1.0} × ρ∈{0.2,0.4,0.6}，多 seed。

★ 口径（2026-12-18 重写）：S-SE 读 info.s_se_net（分子已乘保真度，分母恒 1 份 T）；
  uok 读 info.ok_rate（= mean(user_ok)，四条硬约束全过的逐用户达标率），
  sat_m 读 info.mean_sat（= 1−violation，旧版误把这一列叫 "ok"）。
"""
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
N_SEED = 6
STEPS = 60
CFG = load_config("configs/default.yaml")


class EvenKc(EvenPolicy):
    """EvenPolicy + 把私有流 κ 整体锁到给定值（用作 κ_c 扫描的代理）。"""

    def __init__(self, rho_mid, g_mid, kappa=None):
        super().__init__(rho_mid=rho_mid, g_mid=g_mid)
        self.kappa = kappa

    def act(self, obs, env, deterministic=True):
        a = np.array(super().act(obs, env, deterministic), dtype=float).copy()
        if self.kappa is not None:
            # κ 维在 a[1:1+K]，sigmoid 反解到目标 κ
            lo, hi = env.kappa_min, env.kappa_max
            t = float(np.clip((self.kappa - lo) / (hi - lo), 1e-4, 1 - 1e-4))
            a[1:1 + env.K] = np.log(t / (1 - t))
        return a


def probe(g, rho, kc, seeds):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenKc(rho, g, kc)
    keys = ("sse", "uok", "satm", "rc", "owedc", "fidc", "fid", "satc", "satp")
    acc = {k: 0.0 for k in keys}
    n = 0
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env), method=RSMAV2XEnv.METHOD_RSMA_SEM)
            acc["sse"] += info.s_se_net
            acc["uok"] += info.ok_rate
            acc["satm"] += info.mean_sat
            acc["rc"] += float(info.common_rate)
            acc["owedc"] += float(env._dbg_owed_c)
            acc["fidc"] += float(env._dbg_fid_c)
            acc["fid"] += float(np.mean(info.fidelity))
            G = env.G_shared
            acc["satc"] += float(np.clip(min(env._dbg_owed_c, G) / max(G, 1e-9), 0, 1)) if G > 1e-9 else 0.0
            acc["satp"] += float(np.mean(np.clip(env._dbg_prv / max(env.N_private, 1e-9), 0, 1)))
            n += 1
            if done:
                break
    for k in keys:
        acc[k] /= n
    return acc


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} seeds={seeds} steps={STEPS}  EvenPolicy + 私有 κ 锁值（κ_c 的代理扫描）")
    print("S-SE=s_se_net；uok=逐用户达标率；sat_m=平均饱和率")
    print(f"{'g':>5} {'rho':>4} {'kap':>5} | {'S-SE':>8} {'uok':>6} {'sat_m':>6} {'r_c':>6} "
          f"{'owed_c':>7} {'sat_c':>6} {'fid_c':>6} {'fid':>6}")
    for g in (0.25, 0.5):
        for rho in (0.2, 0.4, 0.6):
            for kc in (None, 0.6, 0.4, 0.25):
                a = probe(g, rho, kc, seeds)
                ks = "-" if kc is None else f"{kc:.2f}"
                print(f"{g:5.2f} {rho:4.1f} {ks:>5} | {a['sse']:8.2f} {a['uok']:6.3f} "
                      f"{a['satm']:6.3f} {a['rc']:6.3f} {a['owedc']:7.2f} {a['satc']:6.3f} "
                      f"{a['fidc']:6.3f} {a['fid']:6.3f}")
        print()


if __name__ == "__main__":
    main()
