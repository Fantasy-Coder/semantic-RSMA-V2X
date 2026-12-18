# -*- coding: utf-8 -*-
"""zhao_evalrepair.py —— 同一 M24 checkpoint，只在评测时打开 c_min repair 的对照。

目的：把 "repair 提升" 拆成两个因素：
  (a) eval-time repair：actor 不变（M24 checkpoint），只在 env.step 里打开投影；
  (b) train+eval repair：训练+评测均开投影（`zhao_ddpg_MR_s*`，见第五批文档）。

协议（与 zhao_train.quick_eval / 审计复算一致）：
  · 每个训练 seed 的 checkpoint（s0..s3）在 4 个 eval seed = 2000..2003 ×
    4 episode 上评一次（480 步/ckpt），K=8、speed=50 km/h、actor deterministic；
  · 汇总 = 4 个 checkpoint 均值的均值 ± ddof=1 标准差（与 "5.669e7 ± 2.40e6" 同口径）；
  · repair_cmin=False / True 各评一次，其余（eval seed、环境、动作）完全一致；
  · 每个条件都重新 DDPGAgent(...) + load(agent.pt)：DDPGAgent._norm_obs 的
    在线均值/方差在 load 后仍以 lr=1e-3 漂移（审计 L29），连续评测同一 agent
    会改变输入分布；每次重载才是可复现口径（也是 eval_quick 的结果）。

用法（在 code/ 下）：
    python scripts/zhao_evalrepair.py
产物：
    results/zhao_evalrepair_M24/bench.csv     2 行汇总（eval repair 关/开）
    results/zhao_evalrepair_M24/per_seed.csv  每个训练 seed × 条件 = 8 行
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, SCRIPT_DIR)

from src import load_config      # noqa: E402
from src.drl import DDPGAgent    # noqa: E402
from zhao_train import evaluate  # noqa: E402

OBS_DIM = 27   # 3K+3 (K=8)，不是 env.obs_dim 属性里的旧值；以实测 obs.size 为准
ACT_DIM = 17   # 2K+1 (K=8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--eval-seeds", type=int, default=4)
    ap.add_argument("--eval-seed-base", type=int, default=2000)
    ap.add_argument("--eval-episodes", type=int, default=4)
    ap.add_argument("--ckpt-glob", default="zhao_ddpg_M24_s*/agent.pt")
    ap.add_argument("--tag", default="zhao_evalrepair_M24")
    args = ap.parse_args()

    cfg = load_config()
    seeds = [args.eval_seed_base + i for i in range(args.eval_seeds)]
    ckpts = sorted(glob.glob(os.path.join(CODE_DIR, "checkpoints", args.ckpt_glob)))
    if not ckpts:
        raise SystemExit(f"找不到 checkpoint: {args.ckpt_glob}")
    ckpt_names = [os.path.basename(os.path.dirname(p)) for p in ckpts]
    print(f"[evalrepair] checkpoints={ckpt_names}")
    print(f"[evalrepair] eval seeds={seeds} × {args.eval_episodes} episode, "
          f"K={args.K}, speed={args.speed} km/h", flush=True)

    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    per_seed_rows = []
    summary_rows = []
    for repair in (False, True):
        ckpt_res = []
        for ckpt, name in zip(ckpts, ckpt_names):
            # ★ 每个条件都重新 load：避免 _norm_obs 统计量在连续评测中漂移
            agent = DDPGAgent(OBS_DIM, ACT_DIM, cfg, seed=0)
            agent.load(ckpt)

            def make_act(obs, env, ag=agent):
                return ag.select(obs, deterministic=True)[0]

            r = evaluate(make_act, cfg, args.K, args.speed, seeds, args.eval_episodes,
                         repair_cmin=bool(repair))
            per_seed_rows.append({
                "checkpoint": name,
                "repair_cmin": int(bool(repair)),
                "sum_c_mean": r["sum_c_mean"],
                "sum_c_step_std": r["sum_c_std"],
                "c_min_ok_rate": r["c_min_ok_rate"],
                "reward_mean": r["reward_mean"],
                "power_mean": r["power_mean"],
                "n_steps": r["n_steps"],
            })
            ckpt_res.append(r)
            print(f"  [repair={'ON ' if repair else 'OFF'}] {name}: "
                  f"sum_c={r['sum_c_mean']:.6e} c_min_ok={r['c_min_ok_rate']:.4f} "
                  f"reward={r['reward_mean']:+.4f}", flush=True)

        sums = np.array([r["sum_c_mean"] for r in ckpt_res], dtype=float)
        oks = np.array([r["c_min_ok_rate"] for r in ckpt_res], dtype=float)
        rews = np.array([r["reward_mean"] for r in ckpt_res], dtype=float)
        powers = np.array([r["power_mean"] for r in ckpt_res], dtype=float)
        row = {
            "policy": "DDPG-24k+evalrepair" if repair else "DDPG-24k",
            "repair_cmin": int(bool(repair)),
            "sum_c_mean": float(sums.mean()),
            "sum_c_std": float(sums.std(ddof=1)),
            "c_min_ok_rate": float(oks.mean()),
            "c_min_ok_std": float(oks.std(ddof=1)),
            "reward_mean": float(rews.mean()),
            "reward_std": float(rews.std(ddof=1)),
            "power_mean": float(powers.mean()),
            "n_ckpt": len(ckpts),
            "steps_per_ckpt": int(ckpt_res[0]["n_steps"]),
            "n_steps": int(sum(r["n_steps"] for r in ckpt_res)),
            "K": args.K,
            "speed_kmh": args.speed,
            "eval_seeds": args.eval_seeds,
            "episodes_per_seed": args.eval_episodes,
            "checkpoints": ";".join(ckpt_names),
        }
        summary_rows.append(row)
        print(f"[evalrepair] repair={repair}: "
              f"sum_c={row['sum_c_mean']:.6e} ± {row['sum_c_std']:.3e}, "
              f"c_min_ok={row['c_min_ok_rate']:.4f} ± {row['c_min_ok_std']:.4f}, "
              f"reward={row['reward_mean']:+.4f} ± {row['reward_std']:.4f}",
              flush=True)

    bench_path = os.path.join(out_dir, "bench.csv")
    with open(bench_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    per_seed_path = os.path.join(out_dir, "per_seed.csv")
    with open(per_seed_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    print(f"[evalrepair] 落盘 → {bench_path}")
    print(f"[evalrepair] 落盘 → {per_seed_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
