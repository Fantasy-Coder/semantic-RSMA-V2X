"""Train the conditional ZF scheduler."""
from __future__ import annotations

import argparse
import copy
import json
import math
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


def _clean_json(obj):
    """NaN/inf -> None for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "service_zf.yaml"))
    ap.add_argument("--out", default=None, help="run tag under runs/ (default: cfg tag)")
    ap.add_argument("--iters", type=int, default=None, help="additional iterations in this invocation")
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from runs/<tag>/ckpt_latest.pt (fallback ckpt_iter_*)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. dynamics.arrival_mean_mbps=60")
    ap.add_argument("--no-final-val", action="store_true")
    args = ap.parse_args()

    n_threads = int(args.threads if args.threads is not None else os.environ.get("TORCH_NUM_THREADS", "1"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch
    import yaml

    torch.set_num_threads(max(1, n_threads))

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for expr in args.set:
        _set_override(cfg, expr)
    if args.iters is not None:
        cfg["ppo"]["iters"] = int(args.iters)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)

    from hdrl.common import CellSpec
    from hdrl.task_ppo_zf import TaskZFTrainer
    from hdrl.task_ppo import atomic_write_text

    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "task_drl_zf"
    run_dir = os.path.join(_DRL, "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    trainer = TaskZFTrainer(spec, cfg, run_dir, seed=args.seed)

    iter_start = 0
    resumed_from = None
    if args.resume:
        try:
            iter_start, resumed_from = trainer.load_latest(run_dir)
            print(f"[train_task_zf] resumed from {os.path.basename(resumed_from)} at iter {iter_start}", flush=True)
        except FileNotFoundError:
            print(f"[train_task_zf] --resume: no checkpoint in {run_dir}; starting fresh", flush=True)
            iter_start = 0

    # 初始验证（仅全新 run）：记录 val0 并写入 ckpt_best（iter 0）
    initial_val = None
    if trainer.iter == 0 and bool(cfg["ppo"].get("val_initial", True)):
        initial_val = trainer.validate()
        trainer.initial_val = dict(initial_val)
        score0 = trainer._select_best(initial_val)
        initial_val["val_score"] = score0
        trainer.last_val = dict(initial_val)
        trainer.last_val_iter = 0
        trainer.save("ckpt_latest.pt")
        print(
            f"[train_task_zf] initial val: reward={initial_val['val_reward']:.4f} "
            f"wc={initial_val['val_weighted_completion_rate']:.4f} "
            f"comp={initial_val['val_completion_rate']:.4f} drop={initial_val['val_drop_ratio']:.4f} "
            f"worst_user_drop={initial_val['val_worst_user_drop_ratio']:.4f} "
            f"rho={initial_val['val_mean_rho']:.3f} pc={initial_val['val_mean_pc']:.3f} "
            f"feas={initial_val['val_feasible_rate']:.3f} "
            f"setH={initial_val['val_set_entropy']:.2f}",
            flush=True,
        )

    meta = {
        "tag": tag, "seed": int(args.seed), "iter_start": int(iter_start),
        "resumed_from": resumed_from, "cfg_path": os.path.abspath(args.cfg),
        "overrides": args.set,
        "threads": int(torch.get_num_threads()), "torch": torch.__version__,
        "dims": {
            "state_dim": trainer.state_dim, "K": trainer.K, "M": trainer.M,
            "n_active_sets": trainer.n_sets, "active_set_size": trainer.active_set_size,
            "n_rho_levels": 7,
        },
        "policy_class": type(trainer.model).__name__,
        "effective_lambda": float(trainer.env.lam_tasks_per_user),
        "training_loads": list(trainer.loads),
        "action_space": ("conditional set + compression + discrete common power"
                         if trainer.pcfg.get("discrete_power") else "set + compression + continuous power"),
        "power_levels": list(getattr(trainer.model, "power_levels", ())),
        "pc_prior": trainer.pc_prior_info,
        "reward": "pure task env reward (no shaping, no SCA)",
        "warmstart": None,
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "lambda_placeholder_note": (
            "dynamics.arrival_mean_mbps = 5*lambda; lambda=24 is a PLACEHOLDER "
            "pending lead's calibrated value"
            if abs(float(cfg["dynamics"].get("arrival_mean_mbps", 0.0)) - 120.0) < 1e-9 else None
        ),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(meta), ensure_ascii=False, indent=1), os.path.join(run_dir, "run_meta.json"))
    atomic_write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), os.path.join(run_dir, "config_used.yaml"))

    print(
        f"[train_task_zf] tag={tag} seed={args.seed} spec={spec.tag} state_dim={trainer.state_dim} "
        f"n_sets={trainer.n_sets} K={trainer.K} T={trainer.dyn.T} rollout={cfg['ppo']['rollout']} "
        f"arrival={cfg['dynamics']['arrival_mean_mbps']}Mbps val_episodes={len(trainer.val_ids)} "
        f"select={trainer.sel_metric} warmstart=none(scratch) "
        f"accuracy={trainer.env.accuracy_source} run={run_dir}",
        flush=True,
    )
    t0 = time.time()
    trainer.train(int(cfg["ppo"]["iters"]))
    elapsed = time.time() - t0
    iters_run = int(trainer.iter) - int(iter_start)

    # 最终验证（若最后一次迭代尚未验证；否则复用）
    val_final = None
    if not args.no_final_val and trainer.iter > 0:
        if getattr(trainer, "last_val_iter", -1) == trainer.iter and trainer.last_val is not None:
            val_final = dict(trainer.last_val)
        else:
            val_final = trainer.validate()
            trainer._select_best(val_final)
            trainer.last_val = dict(val_final)
            trainer.last_val_iter = trainer.iter
            trainer.save("ckpt_latest.pt")
        print(
            f"[train_task_zf] final val (iter {trainer.iter}): reward={val_final['val_reward']:.4f} "
            f"wc={val_final['val_weighted_completion_rate']:.4f} "
            f"comp={val_final['val_completion_rate']:.4f} drop={val_final['val_drop_ratio']:.4f} "
            f"worst_user_drop={val_final['val_worst_user_drop_ratio']:.4f} "
            f"rho={val_final['val_mean_rho']:.3f} pc={val_final['val_mean_pc']:.3f} "
            f"feas={val_final['val_feasible_rate']:.3f} setH={val_final['val_set_entropy']:.2f} "
            f"setCov={val_final['val_set_coverage']}",
            flush=True,
        )

    summary = {
        "tag": tag, "seed": int(args.seed),
        "iter_start": int(iter_start), "iter_end": int(trainer.iter),
        "iters_run": int(iters_run), "iters_done_total": int(trainer.iter),
        "elapsed_s": float(elapsed),
        "sec_per_iter": float(elapsed / max(iters_run, 1)),
        "elapsed_total_s": float(trainer.elapsed_total_s),
        "sec_per_iter_total": float(trainer.elapsed_total_s / max(int(trainer.iter), 1)),
        "early_stopped": bool(trainer.early_stopped),
        "best_iter": int(trainer.best_iter),
        "best_val_score": float(trainer.best_val),
        "best_val_reward": float(trainer.best_val_reward),
        "select_metric": trainer.sel_metric,
        "select_drop_target": trainer.sel_target,
        "select_penalty": trainer.sel_penalty,
        "val_initial": initial_val if initial_val is not None else trainer.initial_val,
        "val_final": val_final,
        "resumed_from": resumed_from,
        "pc_prior": trainer.pc_prior_info,
        "reward": "pure task env reward (no shaping, no SCA)",
        "train_ep_counter": int(trainer.train_ep_counter),
        "dims": meta["dims"],
        "action_space": meta["action_space"],
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "cfg_path": os.path.abspath(args.cfg), "overrides": args.set,
        "threads": int(torch.get_num_threads()),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(summary), ensure_ascii=False, indent=1),
                      os.path.join(run_dir, "train_summary.json"))
    print(
        f"[train_task_zf] done {iters_run} iters (total {trainer.iter}) in {elapsed:.1f}s "
        f"({elapsed / max(iters_run, 1):.2f}s/iter) best_iter={trainer.best_iter} "
        f"best_val={trainer.best_val:.4f} best_val_reward={trainer.best_val_reward:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
