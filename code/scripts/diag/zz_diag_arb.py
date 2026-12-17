# -*- coding: utf-8 -*-
"""共享比例 g 扫描（新口径版，2026-12-18 重写）。

旧版（tot_cur / tot_ideal）的两列都是用**单元个数**堆出来的吞吐，
且 tot_ideal 是"消去最弱成员折扣"的假想口径 —— 在 S-SE 乘了保真度之后，
这两列都不再是论文指标。本版统一用：

  S-SE   = info.s_se_net（Σ_k owed_p,k·ρ_k + Σ_k owed_c,k·ρ_c）/ (1 份 T)
  uok    = info.ok_rate = mean(user_ok)（四条硬约束全过的逐用户达标率）
  sat_m  = info.mean_sat = 1 − violation（平均饱和率，旧脚本误写作 ok）
  r_c    = info.common_rate（公共流组播谱效 bps/Hz）
  fid_c  = 公共码字保真度 ρ_c
  sat_c  = min(owed_c, G)/G
  fid    = 用户级合成保真度 ρ_k 的均值

另列 S-SE 分两部分：SSE_p = Σ owed_p·ρ_k / T、SSE_c = Σ owed_c·ρ_c / T，
以便看清"g 变大后掉的是私有流那部分，补上来的是公共流那部分"。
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


def probe(g, rho, seeds):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    keys = ("sse", "ssep", "ssec", "uok", "satm", "rc", "fidc", "satc", "fid", "G", "Np")
    acc = {k: 0.0 for k in keys}
    n = 0
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, r, done, info = env.step(pol.act(obs, env, deterministic=True),
                                          method=RSMAV2XEnv.METHOD_RSMA_SEM)
            T = env.slot_s
            prv = env._dbg_prv                       # 私有流本拍送达的原始单元数
            fid = np.clip(info.fidelity, 0.0, 1.0)   # 用户级合成保真度 ρ_k
            com = env._dbg_com                       # 每用户吃到的公共单元数
            fc = float(env._dbg_fid_c)
            acc["sse"] += info.s_se_net
            acc["ssep"] += float(np.sum(prv * fid)) / T
            acc["ssec"] += float(np.sum(com * fc)) / T
            acc["uok"] += info.ok_rate
            acc["satm"] += info.mean_sat
            acc["rc"] += float(info.common_rate)
            acc["fidc"] += fc
            acc["fid"] += float(np.mean(fid))
            G = env.G_shared
            acc["satc"] += float(np.clip(min(env._dbg_owed_c, G) / max(G, 1e-9), 0, 1)) if G > 1e-9 else 0.0
            acc["G"] += G
            acc["Np"] += env.N_private
            n += 1
            if done:
                break
    for k in keys:
        acc[k] /= n
    return acc


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} seeds={seeds} steps={STEPS} (EvenPolicy, ρ 均分, g 外生固定)")
    print("S-SE=s_se_net；SSE_p/SSE_c 为私有/公共两流的有效量分项；uok=逐用户达标率")
    hdr = (f"{'g':>5} {'rho':>4} | {'S-SE':>9} {'SSE_p':>9} {'SSE_c':>8} | "
           f"{'uok':>6} {'sat_m':>6} {'r_c':>6} {'fid_c':>6} {'sat_c':>6} {'fid':>6}")
    print(hdr)
    for g in (0.0, 0.25, 0.5, 0.75):
        for rho in (0.2, 0.4, 0.6):
            a = probe(g, rho, seeds)
            print(f"{g:5.2f} {rho:4.1f} | {a['sse']:9.2f} {a['ssep']:9.2f} {a['ssec']:8.2f} | "
                  f"{a['uok']:6.3f} {a['satm']:6.3f} {a['rc']:6.3f} {a['fidc']:6.3f} "
                  f"{a['satc']:6.3f} {a['fid']:6.3f}")
        print()


if __name__ == "__main__":
    main()
