# -*- coding: utf-8 -*-
"""zhao_sweep_perseed.py —— 为 K / 车速扫描补 per-seed 结果（不改 zhao_bench.py）。

协议与 zhao_bench.py 完全一致（seeds=2000..，episodes=4，repair_cmin 开）：
逐 seed 调 zhao_bench.evaluate，并把 4 个种子的均值/标准差写到扫描目录的
per_seed.csv 与 seed_summary.csv，供误差棒绘图使用。

用法（在 code/ 下）：
    python scripts/zhao_sweep_perseed.py --K 8 --speed 50 --tag zhao_sweepK_8
    python scripts/zhao_sweep_perseed.py --K 8 --speed 80 --tag zhao_sweepv_80

输出（写入 results/<tag>/，不覆盖 bench.csv）：
  per_seed.csv     每 (policy, seed) 一行：sum_c_mean / c_min_ok_rate / reward_mean ...
  seed_summary.csv 每 policy 一行：seed 级 mean/std（ddof=1，n=seeds，画误差棒用）
注意：bench.csv 的 sum_c_std 是 480 个 step 的合并 std（不是 4-seed std）。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import load_config  # noqa: E402
from zhao_bench import (  # noqa: E402
    EvenPolicy,
    RandomPolicy,
    ZhaoCoordPolicy,
    ZhaoRefPolicy,
    evaluate,
)

POLICY_ORDER = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
POLICY_CLS = {
    "Zhao-Ref+": ZhaoCoordPolicy,
    "Random": RandomPolicy,
    "Even": EvenPolicy,
    "Zhao-Ref": ZhaoRefPolicy,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-repair-cmin", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seeds = [2000 + i for i in range(args.seeds)]
    # 注意顺序：与 zhao_bench.main 一致，RandomPolicy 的 rng 在所有 seed 间连续消耗。
    pols = [POLICY_CLS[name]() for name in POLICY_ORDER]

    rows = []
    for seed in seeds:
        for p in pols:
            r = evaluate(
                p, cfg, args.K, args.speed, [seed], args.episodes,
                repair_cmin=not args.no_repair_cmin,
            )
            rows.append({
                "K": args.K,
                "speed_kmh": args.speed,
                "policy": p.name,
                "seed": seed,
                "sum_c_mean": r["sum_c_mean"],
                "sum_c_std_step": r["sum_c_std"],
                "c_min_ok_rate": r["c_min_ok_rate"],
                "power_mean": r["power_mean"],
                "reward_mean": r["reward_mean"],
                "n_steps": r["n_steps"],
            })

    out = os.path.join(ROOT, "results", args.tag)
    os.makedirs(out, exist_ok=True)

    per_seed_fields = [
        "K", "speed_kmh", "policy", "seed", "sum_c_mean", "sum_c_std_step",
        "c_min_ok_rate", "power_mean", "reward_mean", "n_steps",
    ]
    with open(os.path.join(out, "per_seed.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_seed_fields)
        w.writeheader()
        w.writerows(rows)

    # seed 级汇总（ddof=1，n=seeds）；与 bench.csv 的 sum_c_mean 应逐位一致。
    by_pol = {name: [r for r in rows if r["policy"] == name] for name in POLICY_ORDER}
    summary = []
    for name, rs in by_pol.items():
        sc = np.array([r["sum_c_mean"] for r in rs], dtype=float)
        ok = np.array([r["c_min_ok_rate"] for r in rs], dtype=float)
        rw = np.array([r["reward_mean"] for r in rs], dtype=float)
        step_std = np.array([r["sum_c_std_step"] for r in rs], dtype=float)
        summary.append({
            "K": args.K,
            "speed_kmh": args.speed,
            "policy": name,
            "n_seeds": len(rs),
            "seed_sum_c_mean": float(np.mean(sc)),
            "seed_sum_c_std": float(np.std(sc, ddof=1)) if len(sc) > 1 else float("nan"),
            "seed_sum_c_min": float(np.min(sc)),
            "seed_sum_c_max": float(np.max(sc)),
            "seed_cmin_ok_mean": float(np.mean(ok)),
            "seed_cmin_ok_std": float(np.std(ok, ddof=1)) if len(ok) > 1 else float("nan"),
            "seed_reward_mean": float(np.mean(rw)),
            "seed_reward_std": float(np.std(rw, ddof=1)) if len(rw) > 1 else float("nan"),
            "mean_step_std": float(np.mean(step_std)),
        })
    sum_fields = list(summary[0].keys())
    with open(os.path.join(out, "seed_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary)

    # 与同目录 bench.csv 对账（mean 应逐位一致；c_min_ok/reward 同理）
    bench_path = os.path.join(out, "bench.csv")
    status = "no bench.csv"
    if os.path.exists(bench_path):
        with open(bench_path, encoding="utf-8-sig") as f:
            bench = {r["policy"]: r for r in csv.DictReader(f)}
        max_dsc = max_dok = max_drw = 0.0
        for s in summary:
            b = bench.get(s["policy"])
            if b is None:
                status = f"MISSING policy {s['policy']} in bench.csv"
                break
            max_dsc = max(max_dsc, abs(s["seed_sum_c_mean"] - float(b["sum_c_mean"])))
            max_dok = max(max_dok, abs(s["seed_cmin_ok_mean"] - float(b["c_min_ok_rate"])))
            max_drw = max(max_drw, abs(s["seed_reward_mean"] - float(b["reward_mean"])))
        else:
            ok_all = (max_dsc < 1e-6 and max_dok < 1e-12 and max_drw < 1e-9)
            status = ("PASS" if ok_all else "MISMATCH") + (
                f" (max|d sum_c|={max_dsc:.3g}, max|d cmin_ok|={max_dok:.3g},"
                f" max|d reward|={max_drw:.3g})"
            )

    print(f"[perseed] K={args.K} v={args.speed} tag={args.tag}: {status}")
    for s in summary:
        print(
            f"  {s['policy']:10s} seed mean={s['seed_sum_c_mean']:.6e} "
            f"seed std={s['seed_sum_c_std']:.3e} "
            f"cmin_ok={s['seed_cmin_ok_mean']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
