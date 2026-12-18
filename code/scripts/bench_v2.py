# -*- coding: utf-8 -*-
"""bench_v2.py —— 口径 v2 的主表基准（R3 参照线 + 逐 seed 落盘）

与 dd_methods.py 的区别（都是为了让实验"完全正确"）：
  1. 口径：默认 metrics.mode=v2 / reward.mode=v2（可用 --set 覆盖回 legacy 对照）；
  2. 参照线只用 R3：Even 的 (ρ,κ,g) 在**选参 seed**（1500+）上网格选出，
     评测 seed（2000+）上**不重挑**；不再生成"在评测 seed 上挑 g"的 Even@best-g
     （那是 R2 泄漏，中期主表用的就是它）；
  3. 逐 seed 落盘（seed 列是真实 seed），便于配对检验与 bootstrap CI；
  4. 四种多址**各自**选自己的 Even*，避免把 RSMA 的最优参数硬套给 OMA。

用法（在 code/ 下）：
    python scripts/bench_v2.py --K 8 --speed 50 --seeds 4 --steps 100 --tag methods_K8_v2
    python scripts/bench_v2.py --K 8 --speed 50 --seeds 4 --steps 100 --tag methods_K8_legacy `
        --set metrics.mode=legacy --set reward.mode=legacy
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (RSMAV2XEnv, EvenPolicy, RandomPolicy, SNRGreedyPolicy,
                 TiltedEvenPolicy, build_agent, build_cfg_from_args,
                 get_parser, results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv

METHODS = ("RSMA-Sem", "RSMA-Bit", "NOMA-Sem", "OMA-Sem")


def parse_args() -> argparse.Namespace:
    ap = get_parser("RSMA-V2X：口径 v2 主表（R3 参照线，逐 seed）")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--algo", default="ddpg", choices=["ppo", "ddpg"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4, help="评测 seed 个数（2000+i）")
    ap.add_argument("--steps", type=int, default=100, help="仅在 --episodes 0 时生效")
    ap.add_argument("--episodes", type=int, default=10,
                    help="每个 seed 评几个完整 episode（跨 episode 才有新随机几何）")
    ap.add_argument("--sel-seed0", type=int, default=1500, help="选参 seed 起点")
    ap.add_argument("--sel-n", type=int, default=4, help="选参 seed 个数")
    ap.add_argument("--sel-episodes", type=int, default=1,
                    help="选参每点评几个完整 episode")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def _select_even_star(cfg, K, speed, methods, sel_seeds, episodes):
    """R3：每个多址各自在选参 seed 上网格选 (ρ,κ,g)，评测 seed 上不重挑。"""
    rhos = (0.20, 0.35, 0.50)
    kappas = (0.25, 0.50, 0.75, 1.00)
    gs = (0.0, 0.30, 0.60, 0.85)
    best = {m: (None, -1e9) for m in methods}
    rows = []
    for m in methods:
        for rm in rhos:
            for km in kappas:
                for gm in gs:
                    vals = [evaluate_policy(EvenPolicy(rm, km, gm), cfg, K, speed, m,
                                            steps=30, seed=int(s), freeze=True,
                                            episodes=episodes,
                                            override={"fixed_share": float(gm)})
                            for s in sel_seeds]
                    r = float(np.mean([v["reward"] for v in vals]))
                    rows.append({"method": m, "rho": rm, "kappa": km, "g": gm,
                                 "reward_sel": r})
                    if r > best[m][1]:
                        best[m] = ((rm, km, gm), r)
        print(f"  [R3] {m}: 最优 (ρ,κ,g)={best[m][0]} 选参 reward={best[m][1]:.4f}",
              flush=True)
    return best, rows


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    met = str(cfg.get("metrics", {}).get("mode", "legacy"))
    rwd = str(cfg.get("reward", {}).get("mode", "legacy"))
    K, speed, steps = args.K, args.speed, args.steps
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    print(f"[bench_v2] metrics={met} reward={rwd} K={K} v={speed} "
          f"eval_seeds={args.seeds} steps={steps}", flush=True)

    sel_seeds = list(range(args.sel_seed0, args.sel_seed0 + args.sel_n))
    best, sel_rows = _select_even_star(cfg, K, speed, methods, sel_seeds, args.sel_episodes)

    # ---- 评测阶段（评测 seed 与选参 seed 严格不重叠）----
    rows = []
    for i in range(args.seeds):
        seed = 2000 + i
        for m in methods:
            pols = []
            (rm, km, gm), _ = best[m]
            pols.append((f"Even*", EvenPolicy(rm, km, gm),
                         {"fixed_share": float(gm)}))
            pols.append(("Tilted-Even", TiltedEvenPolicy(), None))
            pols.append(("SNR-Greedy", SNRGreedyPolicy(), None))
            pols.append(("Random", RandomPolicy(seed=seed), None))
            if args.ckpt:
                env0 = RSMAV2XEnv(cfg, seed=0)
                obs0 = env0.reset(K, speed)
                for spec in args.ckpt:
                    path, _, alias = spec.partition("::")
                    ag = build_agent(args.algo, obs0.size, env0.act_dim, cfg, seed=0)
                    ag.load(path)
                    nm = alias or os.path.basename(os.path.dirname(path))
                    pols.append((nm, AgentPolicy(ag, name=nm), None))
            for nm, pol, ov in pols:
                r = evaluate_policy(pol, cfg, K, speed, m, steps=steps, seed=seed,
                                    freeze=True, override=ov,
                                    episodes=args.episodes or None)
                r["method"] = m
                r["policy"] = nm
                r["K"] = K
                r["speed_kmh"] = float(speed)
                r["seed"] = seed
                rows.append(r)
        print(f"  [eval] seed={seed} 完成", flush=True)

    d = results_dir(cfg, args.tag or f"bench_v2_K{K}")
    write_rows_csv(os.path.join(d, "bench.csv"), rows)
    write_rows_csv(os.path.join(d, "even_star_sel.csv"), sel_rows)
    print(f"[bench_v2] 落盘 → {os.path.join(d, 'bench.csv')}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
