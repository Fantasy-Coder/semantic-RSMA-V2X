# -*- coding: utf-8 -*-
"""第十批诊断（二）：DDPG 的 p_c 动作上界 0.8808 对差距的贡献。

DDPG 的 actor 输出 tanh × out_scale(2.0)，并 clip 到 ±2.0，因此
    p_c_frac = sigmoid(a[0]) ≤ sigmoid(2.0) = 0.8808。
而 RSMA+ 在默认点 480 拍中 412 拍选 pc=1.0、68 拍选 pc=0.95（见 los10_diag）。
本脚本在同一批 env（seeds 2000–2003 × 4 ep，repair_cmin=True）上，把 RSMA+
的 p_c 候选网格限制到“DDPG 可表示”的 {0,0.05,…,0.85,0.88}，看 Σc 能到多少；
与 full RSMA+、NOMA、DDPG 比，分解差距。

输出：results/los10_diag/pccap_rsmaplus.csv / pccap_summary.json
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
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_rsmaplus import PSComRSMAPlusPolicy  # noqa: E402

OUT = os.path.join(ROOT, "results", "los10_diag")
K, SPEED = 8, 50.0
SEEDS = [2000, 2001, 2002, 2003]
EPISODES = 4


def eval_grid(cfg, grid):
    pol = PSComRSMAPlusPolicy(pc_grid=grid)
    sums, oks, rews = [], [], []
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
                oks.append(1.0 if info["c_min_ok"] else 0.0)
                rews.append(float(r))
                if done:
                    break
    picked = [x for x in pol.pc_selected if x is not None]
    vals, counts = np.unique(np.round(np.asarray(picked, float), 4), return_counts=True)
    return {
        "sum_c_mean": float(np.mean(sums)),
        "c_min_ok": float(np.mean(oks)),
        "reward": float(np.mean(rews)),
        "n_steps": len(sums),
        "fallback_count": int(pol.fallback_count),
        "pc_counts": {str(float(v)): int(c) for v, c in zip(vals, counts)},
    }


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    cfg = load_config(os.path.join(ROOT, "configs", "v2x_los.yaml"))
    capped_grid = tuple([0.0] + [round(0.05 * i, 2) for i in range(1, 18)] + [0.88])
    # [0.0, 0.05,...,0.85, 0.88]：全部 p_c_frac ≤ sigmoid(2.0)=0.8808
    print(f"[pccap] capped grid ({len(capped_grid)}): {capped_grid}", flush=True)
    res = eval_grid(cfg, capped_grid)
    print(f"[pccap] RSMA+ (pc≤0.88): sum_c={res['sum_c_mean']:.6e} "
          f"ok={res['c_min_ok']:.4f} reward={res['reward']:+.4f} "
          f"fallback={res['fallback_count']} pc={res['pc_counts']}", flush=True)

    with open(os.path.join(OUT, "pccap_rsmaplus.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": list(capped_grid), **res}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "pccap_rsmaplus.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "pc_grid", "sum_c_mean", "c_min_ok", "reward", "n_steps",
                    "fallback_count"])
        w.writerow(["RSMA+_pc_le_0.8808", ";".join(str(x) for x in capped_grid),
                    res["sum_c_mean"], res["c_min_ok"], res["reward"], res["n_steps"],
                    res["fallback_count"]])
    print(f"[pccap] → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
