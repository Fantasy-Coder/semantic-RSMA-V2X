# -*- coding: utf-8 -*-
"""train_ordinary_dynamic.py -- adapted entry point for kappa=0 dynamic URLLC.

Why this file exists (hdrl/ is intentionally left untouched):
  The official v2 trainer (hdrl.dynamic_ppo_v2.DynamicPPOTrainerV2) loads the
  static checkpoint runs/ordinary_static/ckpt_best.pt without any shape/layout
  error (state_dim 29 -> 77 via the per-user block mapping). However, the
  static policy's lower head is saturated (pre-tanh outputs up to ~13, beta
  and alpha one-hot on one user, tanh' ~ 1e-11). PPO cannot move those
  outputs: a plain run of scripts/train_dynamic_v2.py stayed at
  served ~185 Mbps / drop ~0.67 for 180+ iterations (runs/ordinary_dynamic_v1).

  This script subclasses DynamicPPOTrainerV2 (no modification of hdrl/) and
  only changes the post-warm-start initialisation:
    * reset the lower head (lower.mu weight/bias) to zero -> the policy starts
      from uniform beta/alpha, mix=0.5, p_c=0.5 instead of the saturated
      static one-hot allocation;
    * reset upper/lower log_std to ppo.log_std_init for fresh exploration;
    * keep the static upper actor, all hidden layers and the critic warm start.
  --init-mode keep reproduces the official trainer behaviour exactly.

Usage (from drl/):
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_dynamic.py ^
      --cfg configs\\drl_urllc_ordinary_m130.yaml --out ordinary_dynamic_v1_adapt ^
      --seed 0 --iters 350 --set ppo.lr_policy=1e-3 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

INIT_MODES = (
    "keep",
    "reset_lower_head",
    "reset_lower_head_logstd",
    # Diagnostic initialisation: start from a simple structured prior
    # (MRT-only mix~0, beta/alpha uniform, fixed p_c) instead of the
    # symmetric zero head.  Chosen from a heuristic grid probe of the
    # official structured action family, not from SCA.
    "heuristic_mrt_pc080",
    "heuristic_mrt_pc090",
)


def _set_override(cfg, expr: str):
    import yaml

    if "=" not in expr:
        raise ValueError(f"bad --set expression: {expr}")
    key, raw = expr.split("=", 1)
    val = yaml.safe_load(raw)
    node = cfg
    for p in key.split(".")[:-1]:
        if p not in node or node[p] is None:
            node[p] = {}
        node = node[p]
    node[key.split(".")[-1]] = val


def make_trainer_class():
    import torch
    from hdrl.dynamic_ppo_v2 import DynamicPPOTrainerV2

    class OrdinaryDynamicTrainer(DynamicPPOTrainerV2):
        def __init__(self, spec, cfg, run_dir, seed=0, device="cpu",
                     init_mode="reset_lower_head_logstd"):
            if init_mode not in INIT_MODES:
                raise ValueError(f"init_mode must be one of {INIT_MODES}")
            self.init_mode = str(init_mode)
            self.adapt_log = {}
            super().__init__(spec, cfg, run_dir, seed=seed, device=device)

        def _warmstart(self, path):
            # Parent performs the verified 29->77 block mapping (static ckpt).
            super()._warmstart(path)
            if self.init_mode == "keep":
                self.adapt_log = {"init_mode": "keep", "lower_head_reset": False}
                return
            with torch.no_grad():
                lo = self.model.lower.mu
                self.adapt_log["lower_head_before_absmax"] = float(lo.weight.abs().max().item())
                torch.nn.init.zeros_(lo.weight)
                torch.nn.init.zeros_(lo.bias)
                ls = float(self.pcfg.get("log_std_init", -0.7))
                self.adapt_log["upper_log_std_before_mean"] = float(self.model.upper.log_std.mean().item())
                self.adapt_log["lower_log_std_before_mean"] = float(self.model.lower.log_std.mean().item())
                self.model.lower.log_std.fill_(ls)
                if self.init_mode == "reset_lower_head_logstd":
                    self.model.upper.log_std.fill_(ls)
                if self.init_mode in ("heuristic_mrt_pc080", "heuristic_mrt_pc090"):
                    pc0 = 0.80 if self.init_mode.endswith("pc080") else 0.90
                    K = self.spec.K
                    bias = torch.zeros_like(lo.bias)
                    bias[0] = (pc0 - 0.20) / 0.25          # p_c = 0.20 + 0.25*raw0
                    bias[1 + 2 * K : 1 + 3 * K] = -6.0      # sigmoid -> mix ~ 0 (MRT)
                    lo.bias.copy_(bias)
                    self.adapt_log["heuristic_pc0"] = pc0
                    self.adapt_log["heuristic_mix_logit"] = -6.0
                self.adapt_log.update({
                    "init_mode": self.init_mode,
                    "lower_head_reset": True,
                    "upper_log_std_reset": self.init_mode == "reset_lower_head_logstd",
                    "log_std_after": ls,
                    "note": "hdrl.dynamic_ppo_v2 untouched; only post-warmstart lower head / log_std reset",
                })

    return OrdinaryDynamicTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_urllc_ordinary_m130.yaml"))
    ap.add_argument("--out", default="ordinary_dynamic_v1_adapt")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-mode", default="reset_lower_head_logstd", choices=INIT_MODES)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True

    import torch
    import yaml

    torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", "1"))))

    from hdrl.common import CellSpec

    OrdinaryDynamicTrainer = make_trainer_class()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for expr in args.set:
        _set_override(cfg, expr)
    if args.iters is not None:
        cfg["ppo"]["iters"] = int(args.iters)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "ordinary_dynamic"
    run_dir = os.path.join(_DRL, "runs", tag)
    trainer = OrdinaryDynamicTrainer(spec, cfg, run_dir, seed=args.seed, init_mode=args.init_mode)
    os.makedirs(run_dir, exist_ok=True)
    meta = {
        "tag": tag, "seed": int(args.seed), "iters": int(cfg["ppo"]["iters"]),
        "rollout": int(cfg["ppo"]["rollout"]), "cfg_path": os.path.abspath(args.cfg),
        "overrides": args.set, "threads": int(torch.get_num_threads()),
        "torch": torch.__version__, "trainer": "scripts/train_ordinary_dynamic.OrdinaryDynamicTrainer",
        "parent": "hdrl.dynamic_ppo_v2.DynamicPPOTrainerV2 (unmodified)",
        "init_mode": args.init_mode, "adaptation": trainer.adapt_log,
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with open(os.path.join(run_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"[train_ordinary_dynamic] tag={tag} seed={args.seed} spec={spec.tag} "
          f"state_dim={trainer.env.state_dim} lower_dim={trainer.env.lower_dim} T={trainer.dyn.T} "
          f"val_episodes={len(trainer.val_ids)} select={trainer.sel_metric} "
          f"init_mode={args.init_mode} adapt={trainer.adapt_log}", flush=True)
    t0 = time.time()
    trainer.train(int(cfg["ppo"]["iters"]))
    elapsed = time.time() - t0
    summary = {
        "tag": tag, "seed": int(args.seed), "iters_done": int(trainer.iter),
        "elapsed_s": float(elapsed), "early_stopped": bool(trainer.early_stopped),
        "best_iter": int(trainer.best_iter), "best_val_score": float(trainer.best_val),
        "best_val_reward": float(trainer.best_val_reward),
        "final_lambda": float(trainer.lam),
        "final_ema_drop": (float(trainer.ema_drop) if trainer.ema_drop is not None else None),
        "select_metric": trainer.sel_metric, "select_drop_target": trainer.sel_target,
        "select_penalty": trainer.sel_penalty,
        "constraint_enabled": bool(trainer.constraint_enabled),
        "constraint_target": float(trainer.con_target),
        "curriculum_enabled": bool(trainer.cur_enabled),
        "cfg_path": os.path.abspath(args.cfg), "overrides": args.set,
        "init_mode": args.init_mode, "adaptation": trainer.adapt_log,
        "threads": int(torch.get_num_threads()), "torch": torch.__version__,
    }
    with open(os.path.join(run_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[train_ordinary_dynamic] done {trainer.iter} iters in {elapsed:.1f}s "
          f"best_val(score)={trainer.best_val:.4f} best_val_reward={trainer.best_val_reward:.4f} "
          f"best_iter={trainer.best_iter}", flush=True)


if __name__ == "__main__":
    main()
