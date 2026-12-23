# -*- coding: utf-8 -*-
"""train.py —— 分层双智能体 PPO 训练入口。

用法（在 drl/ 下）：
    ..\envs\rsma_sem\python.exe scripts\train.py --cfg configs\drl_default.yaml
    ..\envs\rsma_sem\python.exe scripts\train.py --out main --resume
产物：runs/<tag>/ckpt_latest.pt、ckpt_best.pt、train_log.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import yaml  # noqa: E402

from hdrl.common import CellSpec  # noqa: E402
from hdrl.ppo import PPOTrainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_default.yaml"))
    ap.add_argument("--out", default=None, help="run 目录名（默认 cfg 的 tag）")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or spec.tag
    run_dir = os.path.join(_DRL, "runs", tag)
    iters = int(args.iters or cfg["ppo"]["iters"])

    print(
        f"[train] spec={spec.tag} run={run_dir} iters={iters} "
        f"rollout={cfg['ppo']['rollout']}",
        flush=True,
    )
    trainer = PPOTrainer(spec, cfg, run_dir, seed=args.seed)
    latest = os.path.join(run_dir, "ckpt_latest.pt")
    if args.resume and os.path.exists(latest):
        ck_probe = torch.load(latest, map_location="cpu")
        ck_spec = ck_probe.get("spec")
        if ck_spec is not None and dict(ck_spec) != cfg["cell"]:
            raise SystemExit(
                f"[train] resume 的 checkpoint cell={ck_spec} 与当前"
                f" cfg cell={cfg['cell']} 不一致——拒绝续训"
                f"（审查修复：防止跨 cell 静默污染 run）"
            )
        del ck_probe
        it = trainer.load(latest)
        print(f"[train] resumed from iter {it}", flush=True)
    t0 = time.time()
    trainer.train(iters)
    print(
        f"[train] done {trainer.iter} iters in {time.time() - t0:.0f}s "
        f"(best_val={trainer.best_val:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
