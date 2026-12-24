# -*- coding: utf-8 -*-
"""smoke_task_drl_zf.py —— 聚合 ZF DRL 冒烟证据 → results/task_drl_zf_smoke.json。

汇总：
  1) 自检（results/task_drl_zf_selftest.json）；
  2) 40-iter 短训（runs/task_drl_zf_smoke_s0：train_summary + train_log.csv 趋势）；
  3) eval 脚本输出（val split 0-23 主证据 + eval split 0-5【已看，披露】）；
  4) 固定动作参考（val seeds 0-5，非学习诊断，用既有 env 辅助函数）：
       a. 静态 set0=(0,1,2,3) + ρ=lv0 + p_c=0.2；
       b. 最强 g0 静态集（每 episode 取 g0 最强 4 用户）+ lv0 + p_c=0.2；
       c. queue-top4 集合轮换（每步按队列长度选 4 用户）+ lv0 + p_c=0.2。
     参考只用于负载/可行性上下文，不参与任何调参（红线条目）。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe scripts\\smoke_task_drl_zf.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _csv_trend(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [
        "mean_reward", "completion_rate", "weighted_completion_rate", "drop_ratio",
        "worst_user_drop", "mean_rho", "mean_level", "mean_pc_action",
        "frac_gamma_gt_0dB_active", "set_entropy", "set_coverage", "ent_set",
        "kl", "nan_skips",
    ]
    def _row(r):
        out = {"iter": int(r["iter"])}
        for k in keys:
            if k in r and r[k] != "":
                out[k] = float(r[k])
        return out
    first, last = _row(rows[0]), _row(rows[-1])
    n_nan = sum(int(float(r.get("nan_skips", 0) or 0)) for r in rows)
    sp = [float(r["iter_s"]) for r in rows if r.get("iter_s")]
    return {
        "n_iters": len(rows),
        "first": first,
        "last": last,
        "selected_iters": [_row(r) for r in rows if int(r["iter"]) in (1, 10, 20, 30, 40)],
        "nan_skips_total": n_nan,
        "iter_s_mean": sum(sp) / max(len(sp), 1),
        "iter_s_max": max(sp) if sp else None,
    }


def main():
    import numpy as np
    import torch
    import yaml

    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from hdrl.common import CellSpec
    from hdrl.task_env import summarize_episodes
    from hdrl.task_env_zf import (
        TaskZFConfig,
        TaskZFEnv,
        ZFConfig,
        collect_episode_zf,
        finalize_episode,
        strongest_g0_set,
    )
    from hdrl.task_ppo import atomic_write_text

    run_dir = os.path.join(_DRL, "runs", "task_drl_zf_smoke_s0")
    out_path = os.path.join(_DRL, "results", "task_drl_zf_smoke.json")

    selftest = _load_json(os.path.join(_DRL, "results", "task_drl_zf_selftest.json"))
    train_summary = _load_json(os.path.join(run_dir, "train_summary.json"))
    trend = _csv_trend(os.path.join(run_dir, "train_log.csv"))
    eval_val = _load_json(os.path.join(_DRL, "results", "task_drl_zf_eval_zf_smoke_val.json"))
    eval_e05 = _load_json(os.path.join(_DRL, "results", "task_drl_zf_eval_zf_smoke_eval0-5.json"))

    with open(os.path.join(run_dir, "config_used.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    dyn_kw = dict(cfg["dynamics"])
    zf_kw = dict(dyn_kw.pop("zf", {}) or {})
    dyn = TaskZFConfig(zf=ZFConfig(**zf_kw), **dyn_kw)
    tcfg = cfg.get("train", {}) or {}

    # 固定动作参考：val split（9000000+/9100000+/9200000+），seeds 0-5
    venv = TaskZFEnv(
        spec, dyn,
        env_seed_base=int(tcfg.get("val_env_seed_base", 9000000)),
        h_seed_base=int(tcfg.get("val_h_seed_base", 9100000)),
        arrival_seed_base=int(tcfg.get("val_arrival_seed_base", 9200000)),
        speed_kmh=float(tcfg.get("speed_kmh", 50.0)), obs_mode="v1",
        accuracy_path=dyn.accuracy_path,
        archive_accuracy_path=dyn.archive_accuracy_path,
    )
    ref_seeds = list(range(6))

    def _run(policy_fn):
        results = []
        for i in ref_seeds:
            ctx = venv.make_episode(i)
            res = collect_episode_zf(venv, ctx, policy_fn)
            res = {k: v for k, v in res.items() if k != "rows"}
            results.append(res)
        return summarize_episodes(results)

    def _static_set(_ctx):
        return {"set_idx": 0, "rho": 0, "p_c": 0.2}

    def _strongest_g0(ctx):
        return {"set_idx": strongest_g0_set(ctx["g0"], venv.M), "rho": 0, "p_c": 0.2}

    def _queue_top4(ctx):
        q = np.array([sum(int(c) for _, c in dq) for dq in ctx["queues"]], dtype=float)
        g0 = np.asarray(ctx["g0"], dtype=float)
        order = sorted(range(venv.K), key=lambda k: (q[k], g0[k]), reverse=True)
        return {"set_idx": tuple(sorted(order[: venv.M])), "rho": 0, "p_c": 0.2}

    t0 = time.time()
    refs = {
        "static_set0_lv0_pc0.2": _run(_static_set),
        "strongest_g0_lv0_pc0.2": _run(_strongest_g0),
        "queue_top4_lv0_pc0.2": _run(_queue_top4),
    }
    ref_elapsed = time.time() - t0

    smoke = {
        "smoke": "task_drl_zf",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tree": "tree-694b29e4e709ad82",
        "tasks": "zf-drl",
        "lambda_note": (
            "dynamics.arrival_mean_mbps=120.0 = PLACEHOLDER lambda=24 (5*lambda); "
            "lead will send the calibrated final lambda before final training"
        ),
        "files": {
            "policy_trainer": "hdrl/task_ppo_zf.py",
            "train_script": "scripts/train_task_zf.py",
            "eval_script": "scripts/eval_task_zf.py",
            "config": "configs/drl_task_train_zf.yaml",
            "run_dir": "runs/task_drl_zf_smoke_s0/",
            "selftest_json": "results/task_drl_zf_selftest.json",
            "eval_val_json": "results/task_drl_zf_eval_zf_smoke_val.json",
            "eval_eval_json": "results/task_drl_zf_eval_zf_smoke_eval0-5.json",
        },
        "selftest": {
            "n_checks": selftest["n_checks"],
            "n_failed": selftest["n_failed"],
            "passed": selftest["passed"],
            "elapsed_s": selftest["elapsed_s"],
        },
        "train_smoke": {
            "tag": train_summary["tag"],
            "seed": train_summary["seed"],
            "iters": train_summary["iters_run"],
            "sec_per_iter": train_summary["sec_per_iter"],
            "sec_per_iter_csv_mean": trend["iter_s_mean"],
            "sec_per_iter_csv_max": trend["iter_s_max"],
            "nan_skips_total": trend["nan_skips_total"],
            "early_stopped": train_summary["early_stopped"],
            "best_iter": train_summary["best_iter"],
            "best_val_reward": train_summary["best_val_reward"],
            "trend": trend,
            "val_initial": train_summary["val_initial"],
            "val_final": train_summary["val_final"],
            "accuracy_source": train_summary["accuracy_source"],
            "pc_prior": train_summary["pc_prior"],
        },
        "eval_val_24eps": {
            "ckpt_iter": eval_val["ckpt_iter"],
            "split": eval_val["split"],
            "seeds": eval_val["seeds"],
            "summary": eval_val["summary"],
            "zf_summary": eval_val["zf_summary"],
        },
        "eval_smoke_0_5_DISCLOSED": {
            "note": (
                "EVAL SPLIT (7000+/2700000+/3700000+) seeds 0-5 were viewed for "
                "this smoke only; disclosed per red-line. All hyperparameter "
                "decisions used val (9000000+) only."
            ),
            "ckpt_iter": eval_e05["ckpt_iter"],
            "seeds": eval_e05["seeds"],
            "summary": eval_e05["summary"],
            "zf_summary": eval_e05["zf_summary"],
        },
        "fixed_action_refs_val0_5": {
            "note": (
                "Non-learning diagnostics from existing TaskZFEnv helpers "
                "(no SCA); val seeds 0-5 (9000000+); context for load "
                "feasibility at placeholder lambda=24, not used for tuning"
            ),
            "elapsed_s": round(ref_elapsed, 3),
            "summaries": refs,
        },
    }
    atomic_write_text(json.dumps(_clean_json(smoke), ensure_ascii=False, indent=1), out_path)
    print(f"[smoke_task_drl_zf] selftest {selftest['n_checks'] - selftest['n_failed']}/{selftest['n_checks']}, "
          f"train {trend['n_iters']} iters @ {trend['iter_s_mean']:.2f}s/iter "
          f"(nan={trend['nan_skips_total']}), refs {ref_elapsed:.1f}s -> {out_path}", flush=True)
    for name, s in refs.items():
        print(f"[ref] {name}: reward={s['mean_reward_per_episode']:.3f} "
              f"comp={s['pooled_completion_rate']:.4f} wc={s['pooled_accuracy_weighted_completion_rate']:.4f} "
              f"drop={s['pooled_drop_ratio']:.4f} wd={s['mean_worst_user_drop_ratio']:.4f}", flush=True)


if __name__ == "__main__":
    main()
