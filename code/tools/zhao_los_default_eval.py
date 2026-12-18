# -*- coding: utf-8 -*-
"""V2X highway-LOS 默认点 5 条解析线的独立 4×4 复算。

背景：`v2x_los.yaml` 成为主场景后，p0/Pmax 全扫描由 `scripts/zhao_sweep_zhao.py`
写到 `results/zhao_los_A/`；但整条扫描结束前不落盘。本脚本**只复用**其
`_make_policy` / `evaluate_policy` / `SCAN_SPECS` 与协议（seeds 2000–2003 × 4 ep
× 30 step = 480 step/线，repair_cmin=True），在默认点（p0=0.005 W 即默认值、
Pmax=1 W、B=10 MHz、noise×1、K=8、v=50 km/h）单点复算，用于主表核对。

输出：
    results/zhao_los_default_self/bench_default.csv
    results/zhao_los_default_self/bench_default_per_seed.csv
    results/zhao_los_default_self/bench_default_summary.csv

用法（在 code/ 下）：
    python tools/zhao_los_default_eval.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from zhao_sweep_zhao import (  # noqa: E402
    _make_policy,
    evaluate_policy,
)

LABELS = [
    "PSCom-RSMA+",
    "PSCom-RSMA(0.2)",
    "PSCom-NOMA",
    "PSCom-SDMA",
    "Non-semantic-RSMA",
]
OUT = os.path.join(ROOT, "results", "zhao_los_default_self")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    cfg = load_config(os.path.join(ROOT, "configs", "v2x_los.yaml"))
    K, speed = 8, 50.0
    seeds = [2000, 2001, 2002, 2003]
    episodes = 4
    t0 = time.time()
    main_rows, seed_rows, summary_rows = [], [], []
    print(f"[los-default] config=configs/v2x_los.yaml K={K} speed={speed} "
          f"seeds={seeds} episodes={episodes} (480 step/line) "
          "point=(p0=0.005 W, Pmax=1 W, B=10 MHz, noise×1) repair_cmin=True",
          flush=True)
    for label in LABELS:
        t1 = time.time()
        pol = _make_policy(label)
        agg, ps = evaluate_policy(
            pol, cfg, K, speed, seeds, episodes,
            overrides={}, env_setup=None, value="default", repair_cmin=True,
        )
        main_rows.append({
            "param_value": 0.005, "policy": label,
            "sum_c_mean": agg["sum_c_mean"], "c_min_ok": agg["c_min_ok"],
            "reward": agg["reward"], "n_steps": agg["n_steps"],
        })
        for r in ps:
            seed_rows.append({
                "param_value": 0.005, "policy": label, **r,
            })
        summary_rows.append({"param_value": 0.005, "policy": label, **agg})
        print(f"  [{label:19s}] sum_c={agg['sum_c_mean']:.6e} "
              f"seed_std={agg['sum_c_seed_std']:.3e} ok={agg['c_min_ok']:.4f} "
              f"rew={agg['reward']:+.4f} pcomp%={agg['p_comp_share_mean']:.3f} "
              f"n={agg['n_steps']} ({time.time() - t1:.1f}s)", flush=True)

    main_path = os.path.join(OUT, "bench_default.csv")
    with open(main_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["param_value", "policy", "sum_c_mean",
                                          "c_min_ok", "reward", "n_steps"])
        w.writeheader()
        w.writerows(main_rows)
    seed_path = os.path.join(OUT, "bench_default_per_seed.csv")
    with open(seed_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["param_value", "policy", "seed",
                                          "sum_c_mean", "c_min_ok", "reward",
                                          "n_steps", "power_mean", "p_comp_share_mean"])
        w.writeheader()
        w.writerows(seed_rows)
    summary_path = os.path.join(OUT, "bench_default_summary.csv")
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["param_value", "policy", "sum_c_mean",
                                          "sum_c_seed_std", "c_min_ok",
                                          "c_min_ok_seed_std", "reward",
                                          "reward_seed_std", "power_mean",
                                          "p_comp_share_mean", "n_steps", "n_seeds"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[los-default] done in {time.time() - t0:.1f}s → {main_path} ; "
          f"{summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
