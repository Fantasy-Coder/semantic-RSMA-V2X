# -*- coding: utf-8 -*-
"""完整消融：g × 方法 × ρ × 工况（新口径，2026-12-18）。

矩阵
  方法  : RSMA-Sem / OMA-Sem（NOMA-Sem 长尾太长，单列一节）
  g     : 0.00 / 0.25 / 0.50 / 0.75（override={"fixed_share": g}）
  rho   : 0.2 / 0.4 / 0.6（EvenPolicy 的 ρ 均分点，控制语义划分激进程度）
  工况  : K ∈ {5, 8, 12} × 车速 ∈ {20, 50} km/h

对 OMA-Sem 来说 g>0 仍然合法：公共流不占功率（`fid_common=0`），
但用户级合成保真度里的 Λ 项退化为 ρ_kb(r₀) —— 也就是"OMA 也能拥
有一个共享知识库，只是它得跟私有数据抢同一份时频"。这是刻意设计的
公平对照：**不能让 RSMA 独享"拥有共享基座"这个结构**。

指标口径与 `zz_diag_arb.py` 一致：
  S-SE   = info.s_se_net（分母恒为 1 份 T，不乘 user_ok）
  SSE_p  = Σ owed_p·ρ_k / T
  SSE_c  = Σ owed_c·ρ_c / T
  uok    = info.ok_rate = mean(user_ok)
  sat_m  = info.mean_sat = 1 − violation
  r_c    = info.common_rate（bps/Hz）
  fid_c  = 公共码字保真度 ρ_c
  sat_c  = min(owed_c, G)/G

用法：
  python zz_ablation_g.py                 # 全矩阵（约 10 分钟）
  python zz_ablation_g.py --quick         # 只跑 K=8/50 km/h（约 2 分钟）
  python zz_ablation_g.py --check         # 跑 OMA 且在 g=0 时与 RSMA 逐字节一致性
"""
import argparse
import time

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

N_SEED = 6
STEPS = 60
CFG = load_config("configs/default.yaml")

METHODS = (
    (RSMAV2XEnv.METHOD_RSMA_SEM, "RSMA"),
    (RSMAV2XEnv.METHOD_OMA_SEM, "OMA"),
)

KEYS = ("sse", "ssep", "ssec", "uok", "satm", "rc", "fidc", "satc", "fid",
        "sat", "del", "psuc", "rate_msgs", "G", "Np")


def _one_step(env, obs, pol, method, acc):
    """跑一个时隙并把各项累加进 acc，返回 (obs', reward, done, info)。"""
    obs, r, done, info = env.step(pol.act(obs, env, deterministic=True),
                                  method=method)
    T = env.slot_s
    prv = env._dbg_prv
    fid = np.clip(info.fidelity, 0.0, 1.0)
    com = env._dbg_com
    fc = float(env._dbg_fid_c)
    G = float(env.G_shared)
    acc["sse"] += float(info.s_se_net)
    acc["ssep"] += float(np.sum(prv * fid)) / T
    acc["ssec"] += float(np.sum(com * fc)) / T
    acc["uok"] += float(info.ok_rate)
    acc["satm"] += float(info.mean_sat)
    acc["rc"] += float(info.common_rate)
    acc["fidc"] += fc
    acc["fid"] += float(np.mean(fid))
    acc["G"] += G
    acc["Np"] += float(env.N_private)
    if G > 1e-9:
        acc["satc"] += float(np.clip(min(env._dbg_owed_c, G) / G, 0, 1))
    # 四条硬约束逐项（与 zz_diag_uok.py 同口径：从 StepInfo 逐用户字段还原）
    sat = np.clip(np.asarray(info.owed_units) / max(env.num_units, 1e-9), 0.0, 1.0)
    delay = np.asarray(info.delay_ms) * 1e-3
    acc["sat"] += float(np.mean(sat >= 1.0 - 1e-6))
    acc["del"] += float(np.mean(delay <= env.deadline_s))
    acc["psuc"] += float(np.mean(np.asarray(info.success_prob) >= env.stop_prob - 1e-9))
    acc["rate_msgs"] += float(np.mean(np.asarray(info.rate_sem) >= env.min_rate - 1e-9))
    return obs, r, done, info


def probe(method, g, rho, K, speed, seeds):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = {k: 0.0 for k in KEYS}
    n = 0
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=speed, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            obs, _, done, _ = _one_step(env, obs, pol, method, acc)
            n += 1
            if done:
                break
    for k in KEYS:
        acc[k] /= max(n, 1)
    acc["n"] = n
    return acc


HDR = (f"{'K':>3} {'v':>4} {'meth':>5} {'g':>5} {'rho':>4} | "
       f"{'S-SE':>9} {'SSE_p':>9} {'SSE_c':>8} | {'uok':>6} {'sat_m':>6} "
       f"{'r_c':>6} {'fid_c':>6} {'sat_c':>6} {'fid':>6}")


def fmt_row(K, speed, tag, g, rho, a):
    return (f"{K:3d} {speed:4.0f} {tag:>5} {g:5.2f} {rho:4.1f} | "
            f"{a['sse']:9.2f} {a['ssep']:9.2f} {a['ssec']:8.2f} | "
            f"{a['uok']:6.3f} {a['satm']:6.3f} {a['rc']:6.3f} "
            f"{a['fidc']:6.3f} {a['satc']:6.3f} {a['fid']:6.3f}")


def check_parity():
    """g=0 时 OMA 与 RSMA 应当逐字节一致（T4 消融的运行时复核）。"""
    print("== 一致性复核：g=0 时 RSMA-Sem 与 OMA-Sem 应完全一致 ==")
    seeds = list(range(3))
    for K in (5, 8, 12):
        a = probe(RSMAV2XEnv.METHOD_RSMA_SEM, 0.0, 0.4, K, 50, seeds)
        b = probe(RSMAV2XEnv.METHOD_OMA_SEM, 0.0, 0.4, K, 50, seeds)
        d = abs(a["sse"] - b["sse"])
        print(f"  K={K:2d}  RSMA={a['sse']:10.4f}  OMA={b['sse']:10.4f}  "
              f"|Δ|={d:.3e}  {'OK' if d < 1e-6 else 'MISMATCH'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        check_parity()
        return

    seeds = list(range(N_SEED))
    if args.quick:
        cases = [(8, 50)]
    else:
        cases = [(K, v) for K in (5, 8, 12) for v in (20, 50)]

    gs = (0.0, 0.25, 0.5, 0.75)
    rhos = (0.2, 0.4, 0.6)
    print(f"seeds={seeds} steps={STEPS} (EvenPolicy, g 外生固定)")
    print(HDR)
    t0 = time.time()
    for K, speed in cases:
        for method, tag in METHODS:
            for g in gs:
                for rho in rhos:
                    a = probe(method, g, rho, K, speed, seeds)
                    print(fmt_row(K, speed, tag, g, rho, a))
                print()
        print(f"--- K={K} v={speed} 完成，已用 {time.time()-t0:.0f}s\n")


if __name__ == "__main__":
    main()
