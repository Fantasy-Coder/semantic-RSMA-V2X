# -*- coding: utf-8 -*-
"""train_dynamic.py —— 多时隙语义 URLLC 分层 PPO 训练入口（不使用 SCA）。

用法（在 drl/ 下）：
    ..\envs\rsma_sem\python.exe scripts\train_dynamic.py --cfg configs\drl_urllc_dynamic.yaml --out dynamic_v1
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import torch  # noqa: E402
import yaml  # noqa: E402

from hdrl.common import CellSpec  # noqa: E402
from hdrl.dynamic_ppo import DynamicPPOTrainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_urllc_dynamic.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.iters is not None:
        cfg["ppo"]["iters"] = int(args.iters)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "dynamic"
    run_dir = os.path.join(_DRL, "runs", tag)
    trainer = DynamicPPOTrainer(spec, cfg, run_dir, seed=args.seed)
    latest = os.path.join(run_dir, "ckpt_latest.pt")
    if args.resume and os.path.exists(latest):
        it = trainer.load(latest)
        print(f"[train_dynamic] resumed from iter {it}", flush=True)
    print(f"[train_dynamic] spec={spec.tag} state_dim={trainer.env.state_dim} "
          f"lower_dim={trainer.env.lower_dim} T={trainer.dyn.T} run={run_dir}", flush=True)
    t0 = time.time()
    trainer.train(int(cfg["ppo"]["iters"]))
    print(f"[train_dynamic] done {trainer.iter} iters in {time.time()-t0:.1f}s "
          f"best_val={trainer.best_val:.4f} best_iter={trainer.best_iter}", flush=True)


if __name__ == "__main__":
    main()
