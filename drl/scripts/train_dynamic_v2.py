# -*- coding: utf-8 -*-
"""train_dynamic_v2.py —— 动态 URLLC v2 PPO 训练入口（不使用 SCA）。

用法（在 drl/ 下）：
    ..\envs\rsma_sem\python.exe scripts\train_dynamic_v2.py \
        --cfg configs\drl_urllc_dynamic_v2a_ent.yaml --out dynamic_v2a_ent --seed 0

支持 --set key.subkey=value 覆盖 yaml（值为 yaml 字面量，如 true / 3.0 / 0.01），
便于做小型消融而无需新增配置文件。单线程 torch（OMP_NUM_THREADS=1 默认在脚本内设置）。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)


def _set_override(cfg, expr: str):
    """Apply dotted key=value override; value parsed as YAML literal."""
    import yaml

    if "=" not in expr:
        raise ValueError(f"bad --set expression: {expr}")
    key, raw = expr.split("=", 1)
    val = yaml.safe_load(raw)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        if p not in node or node[p] is None:
            node[p] = {}
        node = node[p]
    node[parts[-1]] = val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_urllc_dynamic_v2a_ent.yaml"))
    ap.add_argument("--out", default=None, help="run tag under runs/ (default: cfg tag)")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. constraint.enabled=true")
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch
    import yaml

    n_threads = int(os.environ.get("TORCH_NUM_THREADS", "1"))
    torch.set_num_threads(max(1, n_threads))

    from hdrl.common import CellSpec
    from hdrl.dynamic_ppo_v2 import DynamicPPOTrainerV2

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for expr in args.set:
        _set_override(cfg, expr)
    if args.iters is not None:
        cfg["ppo"]["iters"] = int(args.iters)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "dynamic_v2"
    run_dir = os.path.join(_DRL, "runs", tag)
    trainer = DynamicPPOTrainerV2(spec, cfg, run_dir, seed=args.seed)
    latest = os.path.join(run_dir, "ckpt_latest.pt")
    if args.resume and os.path.exists(latest):
        it = trainer.load(latest)
        print(f"[train_dynamic_v2] resumed from iter {it}", flush=True)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "seed": int(args.seed), "iters": int(cfg["ppo"]["iters"]),
                   "rollout": int(cfg["ppo"]["rollout"]), "cfg_path": os.path.abspath(args.cfg),
                   "overrides": args.set, "threads": int(torch.get_num_threads()),
                   "torch": torch.__version__}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(run_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"[train_dynamic_v2] tag={tag} seed={args.seed} spec={spec.tag} "
          f"state_dim={trainer.env.state_dim} lower_dim={trainer.env.lower_dim} "
          f"T={trainer.dyn.T} val_episodes={len(trainer.val_ids)} "
          f"select={trainer.sel_metric} constraint={trainer.constraint_enabled} "
          f"curriculum={trainer.cur_enabled} run={run_dir}", flush=True)
    t0 = time.time()
    trainer.train(int(cfg["ppo"]["iters"]))
    elapsed = time.time() - t0
    summary = {
        "tag": tag, "seed": int(args.seed), "iters_done": int(trainer.iter),
        "elapsed_s": float(elapsed), "early_stopped": bool(trainer.early_stopped),
        "best_iter": int(trainer.best_iter), "best_val_score": float(trainer.best_val),
        "best_val_reward": float(trainer.best_val_reward),
        "final_lambda": float(trainer.lam), "final_ema_drop": (
            float(trainer.ema_drop) if trainer.ema_drop is not None else None),
        "select_metric": trainer.sel_metric, "select_drop_target": trainer.sel_target,
        "select_penalty": trainer.sel_penalty,
        "constraint_enabled": bool(trainer.constraint_enabled),
        "constraint_target": float(trainer.con_target),
        "curriculum_enabled": bool(trainer.cur_enabled),
        "cfg_path": os.path.abspath(args.cfg), "overrides": args.set,
    }
    with open(os.path.join(run_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[train_dynamic_v2] done {trainer.iter} iters in {elapsed:.1f}s "
          f"best_val(score)={trainer.best_val:.4f} best_val_reward={trainer.best_val_reward:.4f} "
          f"best_iter={trainer.best_iter} lam={trainer.lam:.2f}", flush=True)


if __name__ == "__main__":
    main()
