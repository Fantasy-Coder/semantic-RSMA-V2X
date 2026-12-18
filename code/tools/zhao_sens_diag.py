# -*- coding: utf-8 -*-
"""zhao_sens_diag.py —— 第五批（修复后）：默认点对账 + 回退/可行性诊断。

1) 对账：p0=0.005 / cmin=200000 两次敏感性默认点，与 zhao_bench_K8_fixed_repair
   的 bench.csv 逐列比较（应完全一致）。
2) 回退：cmin=8e5 时 Zhao-Ref+ 的 solve_coord 是否有候选全不可行→EvenPolicy 回退；
   同时统计 p0 各点。
3) 可行性：对 Ref+/Even/Random 逐拍重算 Σa_lo ≤ r_0c（repair 可行）的比例，用来解释
   c_min_ok 的下降是否全是"投影不可行"导致的。
4) 同一 M24 checkpoint 只在评测时开 repair：统计不可行步数（对照 bench.csv 的 c_min_ok）。

用法（在 code/ 下）：
    python tools/zhao_sens_diag.py
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "scripts"))

from src import load_config          # noqa: E402
from src.drl import DDPGAgent        # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
import zhao_bench as zb              # noqa: E402

SEEDS = [2000, 2001, 2002, 2003]
K = 8
SPEED = 50.0
EPISODES = 4


def read_rows(tag):
    with open(os.path.join(CODE_DIR, "results", tag, "bench.csv"),
              encoding="utf-8-sig", newline="") as f:
        return {r["policy"]: r for r in csv.DictReader(f)}


def reconcile():
    cols = ["sum_c_mean", "sum_c_std", "c_min_ok_rate", "power_mean", "reward_mean", "n_steps"]
    base = read_rows("zhao_bench_K8_fixed_repair")
    for tag in ("zhao_sens_p0_fix_0.005", "zhao_sens_cmin_fix_200000"):
        other = read_rows(tag)
        md = 0.0
        for pol in base:
            for c in cols:
                md = max(md, abs(float(base[pol][c]) - float(other[pol][c])))
        print(f"[reconcile] {tag} vs zhao_bench_K8_fixed_repair: max|diff| = {md:.3e}")
    print("[reconcile] baseline  :", {p: (f"{float(r['sum_c_mean']):.6e}",
                                         f"{float(r['c_min_ok_rate']):.4f}")
                                     for p, r in base.items()})
    for tag in ("zhao_sens_p0_fix_0.005", "zhao_sens_cmin_fix_200000"):
        o = read_rows(tag)
        print(f"[reconcile] {tag}:", {p: (f"{float(r['sum_c_mean']):.6e}",
                                         f"{float(r['c_min_ok_rate']):.4f}")
                                     for p, r in o.items()})


def repair_feasible(env, a_raw) -> bool:
    """与 env.step 的 repair 分支同式计算：Σ max(0, c_min·ρ − r_p) ≤ r_0c。"""
    par = env.decode_action(a_raw)
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    p_comp = env.p.p0 * float(np.sum(env.p.load(par["rho"])))
    P_tx = max(env.p.P_max - p_comp, 1e-6)
    p_c = par["p_c_frac"] * P_tx
    p_k = np.full(env.K, (P_tx - p_c) / max(env.K, 1))
    _, r_p, r_0c = env.p.rsma_rates(g0, p_c, p_k)
    a_lo = np.maximum(0.0, env.p.c_min * par["rho"] - r_p)
    return bool(float(np.sum(a_lo)) <= r_0c + 1e-9)


class CountRefPlus(zb.ZhaoCoordPolicy):
    """Zhao-Ref+，额外记录 solve_coord 返回 None（回退 Even）的步数（跨 episode 累计）。"""

    def __init__(self):
        super().__init__()
        self.none = 0
        self.steps = 0

    def act(self, obs, env):
        self.steps += 1
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        sol = env.p.solve_coord(g0, rho_c=0.2)
        if sol is None:
            self.none += 1
            return zb.EvenPolicy().act(obs, env)
        return zb._encode_solver_action(env, sol, rho_c=0.2)


def diag_policy(policy, cfg, overrides):
    total = infeas = ok = 0
    for seed in SEEDS:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.repair_cmin = True
        for k, v in overrides.items():
            setattr(env.p, k, v)
        for _ in range(EPISODES):
            obs = env.reset(K, SPEED)
            policy.reset()
            while True:
                a = policy.act(obs, env)
                if not repair_feasible(env, a):
                    infeas += 1
                obs, r, done, info = env.step(a)
                total += 1
                ok += 1.0 if info["c_min_ok"] else 0.0
                if done:
                    break
    return {"steps": total, "infeas": infeas,
            "infeas_rate": infeas / max(total, 1), "c_min_ok": ok / max(total, 1),
            "fallback": getattr(policy, "none", None)}


def diag_bench(cfg):
    print("\n=== 回退/可行性诊断（repair 开，4 seed × 4 ep = 480 步/策略）")
    for c in (100000, 200000, 400000, 800000):
        ov = {"c_min": float(c)}
        rp = diag_policy(CountRefPlus(), cfg, ov)
        ev = diag_policy(zb.EvenPolicy(), cfg, ov)
        rd = diag_policy(zb.RandomPolicy(seed=0), cfg, ov)
        print(f"[cmin={c:6d}] Ref+: fallback={rp['fallback']}/{rp['steps']} "
              f"infeasible={rp['infeas']} ({100*rp['infeas_rate']:.1f}%) ok={rp['c_min_ok']:.4f} | "
              f"Even: infeasible={ev['infeas']} ok={ev['c_min_ok']:.4f} | "
              f"Random: infeasible={rd['infeas']} ok={rd['c_min_ok']:.4f}")
    for p0 in (0.002, 0.005, 0.01, 0.02):
        ov = {"p0": float(p0)}
        rp = diag_policy(CountRefPlus(), cfg, ov)
        ev = diag_policy(zb.EvenPolicy(), cfg, ov)
        rd = diag_policy(zb.RandomPolicy(seed=0), cfg, ov)
        print(f"[p0={p0:<5}] Ref+: fallback={rp['fallback']}/{rp['steps']} "
              f"infeasible={rp['infeas']} ok={rp['c_min_ok']:.4f} | "
              f"Even: infeasible={ev['infeas']} ok={ev['c_min_ok']:.4f} | "
              f"Random: infeasible={rd['infeas']} ok={rd['c_min_ok']:.4f}")


def diag_evalrepair(cfg):
    print("\n=== M24 checkpoint 仅评测开 repair：可行性")
    ckpts = sorted(glob.glob(os.path.join(CODE_DIR, "checkpoints", "zhao_ddpg_M24_s*", "agent.pt")))
    for repair in (False, True):
        total = infeas = ok = 0
        sums = []
        for ck in ckpts:
            agent = DDPGAgent(27, 17, cfg, seed=0)
            agent.load(ck)
            for seed in SEEDS:
                env = ZhaoSemanticEnv(cfg, seed=seed)
                env.p.repair_cmin = repair
                for _ in range(EPISODES):
                    obs = env.reset(K, SPEED)
                    while True:
                        a = agent.select(obs, deterministic=True)[0]
                        if repair and not repair_feasible(env, a):
                            infeas += 1
                        obs, r, done, info = env.step(a)
                        total += 1
                        ok += 1.0 if info["c_min_ok"] else 0.0
                        sums.append(float(info["sum_c"]))
                        if done:
                            break
        print(f"[M24 repair={repair}] steps={total} infeasible={infeas} "
              f"({100*infeas/total:.2f}%) c_min_ok={ok/total:.4f} sum_c_mean={np.mean(sums):.6e}")


def main() -> int:
    cfg = load_config()
    reconcile()
    diag_bench(cfg)
    diag_evalrepair(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
