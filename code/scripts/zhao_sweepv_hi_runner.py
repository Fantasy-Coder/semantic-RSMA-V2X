# -*- coding: utf-8 -*-
"""zhao_sweepv_hi_runner.py —— 高精度车速扫描 wrapper（不改 zhao_bench.py / 既有脚本）。

为什么需要它：zhao_bench.py 的 bench.csv 每点只有 4 行（每 policy 一行聚合），
没有逐 seed 行，无法按 seed 聚合算 seed std / 95% CI。本 wrapper 不修改
zhao_bench.py，只把 evaluate 换成“逐 seed 调原 evaluate 再合并”的版本：
  · 计算协议与 zhao_bench.main() 完全一致（同样 seed 顺序、episode 数、
    repair_cmin、RandomPolicy 的 RNG 连续消耗顺序也一致）；
  · bench.csv 仍由 zhao_bench.main() 原样写出（4 行/点）；
  · 另存 per_seed.csv（每 policy×seed 一行，8 seed → 32 行）与
    seed_summary.csv（每 policy 一行，n=8，ddof=1 seed std + t 95% CI）。

★ 2026-12-18 审计修复后：zhao_bench.py 的动作编码已改为按仿射 sigmoid 反解。
  本 runner 只包 evaluate，不改策略/解码；重跑请用 tag `zhao_sweepv_hi_fix_<v>`。

用法（在 code/ 下）：
    python scripts/zhao_sweepv_hi_runner.py --K 8 --speed 20 --seeds 8 --episodes 8 \
        --repair-cmin --tag zhao_sweepv_hi_fix_20
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import zhao_bench  # noqa: E402
from scipy import stats as _stats  # noqa: E402

POLICY_ORDER = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
ORIG_EVALUATE = zhao_bench.evaluate
_RECORDED = []


def _aggregate(rows):
    """由逐 seed summarize 还原 zhao_bench.evaluate 的聚合字段（含合并 std）。"""
    n = np.array([r["n_steps"] for r in rows], dtype=float)
    N = int(round(float(np.sum(n))))
    means = np.array([r["sum_c_mean"] for r in rows], dtype=float)
    stds = np.array([r["sum_c_std_step"] for r in rows], dtype=float)
    grand = float(np.sum(n * means) / N)
    within = float(np.sum((n - 1.0) * stds ** 2))
    between = float(np.sum(n * (means - grand) ** 2))
    pooled_std = float(np.sqrt(max(within + between, 0.0) / (N - 1)))
    return {
        "sum_c_mean": grand,
        "sum_c_std": pooled_std,
        "c_min_ok_rate": float(np.sum(n * np.array([r["c_min_ok_rate"] for r in rows])) / N),
        "power_mean": float(np.sum(n * np.array([r["power_mean"] for r in rows])) / N),
        "reward_mean": float(np.sum(n * np.array([r["reward_mean"] for r in rows])) / N),
        "n_steps": N,
    }


def evaluate_recording(policy, cfg, K, speed, seeds, episodes,
                       repair_cmin=False, overrides=None):
    """逐 seed 调原 evaluate；逐 seed 明细存全局，返回与 zhao_bench 一致的聚合。"""
    rows = []
    for seed in seeds:
        r = ORIG_EVALUATE(policy, cfg, K, speed, [seed], episodes,
                          repair_cmin=repair_cmin, overrides=overrides)
        rows.append({
            "K": K,
            "speed_kmh": speed,
            "policy": policy.name,
            "seed": seed,
            "sum_c_mean": r["sum_c_mean"],
            "sum_c_std_step": r["sum_c_std"],
            "c_min_ok_rate": r["c_min_ok_rate"],
            "power_mean": r["power_mean"],
            "reward_mean": r["reward_mean"],
            "n_steps": r["n_steps"],
        })
    _RECORDED.extend(rows)
    return _aggregate(rows)


def _write_per_seed(out_dir, K, speed, seeds):
    rows = [r for r in _RECORDED if r["K"] == K and abs(r["speed_kmh"] - speed) < 1e-9]
    # 与低精度 zhao_sweep_perseed.py 相同的行序：seed 外层、policy 内层
    rows = sorted(rows, key=lambda r: (r["seed"], POLICY_ORDER.index(r["policy"])))
    fields = ["K", "speed_kmh", "policy", "seed", "sum_c_mean", "sum_c_std_step",
              "c_min_ok_rate", "power_mean", "reward_mean", "n_steps"]
    with open(os.path.join(out_dir, "per_seed.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in POLICY_ORDER:
        rs = sorted([r for r in rows if r["policy"] == name], key=lambda r: r["seed"])
        sc = np.array([r["sum_c_mean"] for r in rs], dtype=float)
        ok = np.array([r["c_min_ok_rate"] for r in rs], dtype=float)
        rw = np.array([r["reward_mean"] for r in rs], dtype=float)
        step_std = np.array([r["sum_c_std_step"] for r in rs], dtype=float)
        n = len(sc)
        sd = float(np.std(sc, ddof=1)) if n > 1 else float("nan")
        tcrit = float(_stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
        ci_half = tcrit * sd / np.sqrt(n) if n > 1 else float("nan")
        summary.append({
            "K": K,
            "speed_kmh": speed,
            "policy": name,
            "n_seeds": n,
            "seed_sum_c_mean": float(np.mean(sc)),
            "seed_sum_c_std": sd,
            "seed_sum_c_ci95_half": float(ci_half),
            "seed_sum_c_ci95_lo": float(np.mean(sc) - ci_half) if n > 1 else float("nan"),
            "seed_sum_c_ci95_hi": float(np.mean(sc) + ci_half) if n > 1 else float("nan"),
            "seed_sum_c_min": float(np.min(sc)),
            "seed_sum_c_max": float(np.max(sc)),
            "seed_cmin_ok_mean": float(np.mean(ok)),
            "seed_cmin_ok_std": float(np.std(ok, ddof=1)) if n > 1 else float("nan"),
            "seed_reward_mean": float(np.mean(rw)),
            "seed_reward_std": float(np.std(rw, ddof=1)) if n > 1 else float("nan"),
            "mean_step_std": float(np.mean(step_std)),
            "tcrit_975": tcrit,
        })
    with open(os.path.join(out_dir, "seed_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    return rows, summary


def _check_against_bench(out_dir, summary):
    path = os.path.join(out_dir, "bench.csv")
    if not os.path.exists(path):
        return "no bench.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        bench = {r["policy"]: r for r in csv.DictReader(f)}
    md_sc = md_ok = md_rw = md_pw = 0.0
    for s in summary:
        b = bench.get(s["policy"])
        if b is None:
            return f"MISSING {s['policy']} in bench.csv"
        md_sc = max(md_sc, abs(s["seed_sum_c_mean"] - float(b["sum_c_mean"])))
        md_ok = max(md_ok, abs(s["seed_cmin_ok_mean"] - float(b["c_min_ok_rate"])))
        md_rw = max(md_rw, abs(s["seed_reward_mean"] - float(b["reward_mean"])))
        md_pw = max(md_pw, abs(float(b["power_mean"]) - 1.0))
    ok = md_sc < 1e-6 and md_ok < 1e-12 and md_rw < 1e-9
    return (("PASS" if ok else "MISMATCH")
            + f" (max|d mean|={md_sc:.3g}, d cmin_ok={md_ok:.3g}, d reward={md_rw:.3g},"
              f" |power-1|={md_pw:.3g})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--repair-cmin", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"zhao_sweepv_hi_fix_{args.speed:g}"

    # 参数原样转交 zhao_bench.main()：bench.csv 由 zhao_bench.py 自己写出。
    zhao_bench.evaluate = evaluate_recording
    sys.argv = [
        zhao_bench.__file__,
        "--K", str(args.K), "--speed", str(args.speed),
        "--seeds", str(args.seeds), "--episodes", str(args.episodes),
        "--tag", tag,
    ] + (["--repair-cmin"] if args.repair_cmin else [])
    t0 = time.time()
    rc = zhao_bench.main()
    if rc != 0:
        return rc

    out_dir = os.path.join(ROOT, "results", tag)
    rows, summary = _write_per_seed(out_dir, args.K, args.speed, args.seeds)
    status = _check_against_bench(out_dir, summary)
    elapsed = time.time() - t0
    print(f"[hi-v] K={args.K} v={args.speed} tag={tag} 完成 n_rows={len(rows)} "
          f"elapsed={elapsed:.1f}s 对账 {status}", flush=True)
    for s in summary:
        print(f"  {s['policy']:10s} seed mean={s['seed_sum_c_mean']:.6e} "
              f"seed std={s['seed_sum_c_std']:.4e} "
              f"95%CI±{s['seed_sum_c_ci95_half']:.4e} "
              f"cmin_ok={s['seed_cmin_ok_mean']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
