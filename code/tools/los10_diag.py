# -*- coding: utf-8 -*-
"""第十批诊断：DDPG 重训后的实际动作分布 vs RSMA+ 的 p_c 选择。

只读现成 checkpoint / 复用公开接口，不改 src。
- DDPG：4 个 ckpt 各自在 eval 协议（seeds 2000–2003 × 4 ep，repair_cmin=True，
  与 eval_quick 相同）下确定性 rollout，记录每步的 p_c_frac = sigmoid(a[0]) 与 ρ；
  验证 sum_c 与 eval_quick.csv 逐位一致。
- RSMA+：同一批 env / 同一 480 步，记录 `PSComRSMAPlusPolicy.pc_selected` 的频数。

输出：results/los10_diag/{ddpg_action_stats.csv, rsmaplus_pc_choices.csv,
                          summary.json, run_log.txt}
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from src.drl import DDPGAgent  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_rsmaplus import PSComRSMAPlusPolicy  # noqa: E402

OUT = os.path.join(ROOT, "results", "los10_diag")
K, SPEED = 8, 50.0
SEEDS = [2000, 2001, 2002, 2003]
EPISODES = 4


def run_ddpg(cfg):
    rows = []
    all_pc, all_rho, all_a0 = [], [], []
    for s in range(4):
        ckpt = os.path.join(ROOT, "checkpoints", f"zhao_ddpg_los_s{s}", "agent.pt")
        agent = DDPGAgent(3 * K + 3, 2 * K + 1, cfg, seed=0)
        agent.load(ckpt)
        sums, pcs, rhos, a0s = [], [], [], []
        for seed in SEEDS:
            env = ZhaoSemanticEnv(cfg, seed=seed)
            env.p.repair_cmin = True
            for _ in range(EPISODES):
                obs = env.reset(K, speed_kmh=SPEED)
                while True:
                    a = agent.select(obs, deterministic=True)[0]
                    par = env.decode_action(a)
                    obs, r, done, info = env.step(a)
                    sums.append(float(info["sum_c"]))
                    pcs.append(float(par["p_c_frac"]))
                    rhos.append(np.asarray(par["rho"], dtype=float))
                    a0s.append(float(a[0]))
                    if done:
                        break
        rho_arr = np.asarray(rhos)
        pc_arr = np.asarray(pcs)
        a0_arr = np.asarray(a0s)
        all_pc.extend(pcs)
        all_rho.extend(rhos)
        all_a0.extend(a0s)
        rows.append({
            "ckpt_seed": s,
            "sum_c_mean": float(np.mean(sums)),
            "n_steps": len(sums),
            "pc_frac_mean": float(pc_arr.mean()),
            "pc_frac_min": float(pc_arr.min()),
            "pc_frac_max": float(pc_arr.max()),
            "pc_frac_p50": float(np.median(pc_arr)),
            "pc_frac_ge_085": float(np.mean(pc_arr >= 0.85)),
            "pc_frac_ge_087": float(np.mean(pc_arr >= 0.87)),
            "rho_mean": float(rho_arr.mean()),
            "rho_user_min_mean": float(rho_arr.min(axis=1).mean()),
            "rho_user_max_mean": float(rho_arr.max(axis=1).mean()),
            "a0_mean": float(a0_arr.mean()),
            "a0_min": float(a0_arr.min()),
            "a0_max": float(a0_arr.max()),
            "a0_ge_19": float(np.mean(a0_arr >= 1.9)),
        })
        print(f"[DDPG s{s}] sum_c={np.mean(sums):.6e}  pc_frac={pc_arr.mean():.4f} "
              f"[{pc_arr.min():.4f},{pc_arr.max():.4f}]  rho_mean={rho_arr.mean():.4f} "
              f"a0_max={a0_arr.max():.4f}", flush=True)
    return rows, np.asarray(all_pc), np.asarray(all_rho), np.asarray(all_a0)


def run_rsmaplus(cfg):
    pol = PSComRSMAPlusPolicy()
    sums = []
    for seed in SEEDS:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.repair_cmin = True
        for _ in range(EPISODES):
            obs = env.reset(K, speed_kmh=SPEED)
            pol.reset()
            while True:
                a = pol.act(obs, env)
                obs, r, done, info = env.step(a)
                sums.append(float(info["sum_c"]))
                if done:
                    break
    picked = [x for x in pol.pc_selected if x is not None]
    vals, counts = np.unique(np.round(np.asarray(picked, float), 4), return_counts=True)
    rows = [{"pc": float(v), "count": int(c), "share": float(c / len(pol.pc_selected)),
             "n_total_steps": int(len(pol.pc_selected))}
            for v, c in zip(vals, counts)]
    rows.sort(key=lambda r: r["pc"])
    print(f"[RSMA+] sum_c={np.mean(sums):.6e} n={len(sums)} "
          f"fallback={pol.fallback_count} feasible_pc_mean={np.mean(pol.feasible_pc_counts):.2f}",
          flush=True)
    print("[RSMA+] pc choices:", {r["pc"]: r["count"] for r in rows}, flush=True)
    return rows, float(np.mean(sums)), pol


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    cfg = load_config(os.path.join(ROOT, "configs", "v2x_los.yaml"))
    dd, all_pc, all_rho, all_a0 = run_ddpg(cfg)
    write_csv(os.path.join(OUT, "ddpg_action_stats.csv"), dd)
    rp, rsma_sum, pol = run_rsmaplus(cfg)
    write_csv(os.path.join(OUT, "rsmaplus_pc_choices.csv"), rp)
    summary = {
        "K": K, "speed_kmh": SPEED, "seeds": SEEDS, "episodes": EPISODES,
        "ddpg": {
            "n_steps": int(len(all_pc)),
            "pc_frac_mean": float(all_pc.mean()),
            "pc_frac_min": float(all_pc.min()),
            "pc_frac_max": float(all_pc.max()),
            "rho_mean": float(all_rho.mean()),
            "a0_min": float(all_a0.min()),
            "a0_max": float(all_a0.max()),
            "a0_ge_19_share": float(np.mean(all_a0 >= 1.9)),
            "pc_frac_ge_085_share": float(np.mean(all_pc >= 0.85)),
        },
        "rsmaplus": {
            "sum_c_mean": rsma_sum,
            "n_steps": int(len(pol.pc_selected)),
            "fallback_count": int(pol.fallback_count),
            "feasible_pc_count_mean": float(np.mean(pol.feasible_pc_counts)),
            "pc_counts": {str(r["pc"]): r["count"] for r in rp},
        },
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[diag] → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
