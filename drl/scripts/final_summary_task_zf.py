# -*- coding: utf-8 -*-
"""final_summary_task_zf.py —— ZF DRL 最终训练 5-seed 汇总 + 基线配对检验。

输入（全部由 train_task_zf.py / eval_task_zf.py 产出）：
  runs/task_drl_zf_final_s{0..4}/train_summary.json
  results/task_drl_zf_eval_final_s{0..4}_dev.json     （dev 0-11，12ep）
  results/task_drl_zf_eval_final_s{0..4}_heldout.json （heldout 96-143，48ep，一次性）
  results/task_zf_baseline_heldout96_143.json        （基线同批 48ep，per-episode rows）

输出 results/task_drl_zf_final_summary.json：
  * 5-seed mean±std（reward/completed/drop/wcr/worst-user mean/max/γ>0dB/A_act/
    mean p_c/set 覆盖/level fracs/feasible）+ 每 seed 最终 iter/val；
  * 与 urgency_zf、queue_top4 的 episode 配对 t 检验（同 48 heldout episodes，
    指标 reward / wcr / drop / worst-user drop）；
  * 基线对照表 + 跨族（旧 MRT/RZF）一句话上下文。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe scripts\\final_summary_task_zf.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy import stats

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

SEEDS = [0, 1, 2, 3, 4]
BASELINES = ["urgency_zf", "queue_top4"]
PAIRED_METRICS = {
    "reward": ("reward", "mean_reward_per_episode"),
    "wcr": ("accuracy_weighted_completion_rate", "pooled_accuracy_weighted_completion_rate"),
    "drop_ratio": ("drop_ratio", "pooled_drop_ratio"),
    "worst_user_drop_ratio": ("worst_user_drop_ratio", "mean_worst_user_drop_ratio"),
}
# 跨族对照上下文（lead 提供，旧 MRT/RZF 族最终结果 @ λ=8）
CROSS_FAMILY_MRT_RZF = {
    "family": "old MRT/RZF lower action family (task-mrtrz-final)",
    "load_lambda": 8,
    "drop_ratio": 0.0492,
    "wcr": 0.3178,
    "reward": 3.66,
    "source": "lead's final-stage message (2026-12-24)",
}


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ms(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()), "max": float(arr.max()), "n": int(len(arr))}


def main():
    out_path = os.path.join(_DRL, "results", "task_drl_zf_final_summary.json")
    base_doc = _load(os.path.join(_DRL, "results", "task_zf_baseline_heldout96_143.json"))
    base_final = base_doc["final"]
    base_eps = {name: {int(r["episode_idx"]): r for r in base_final["policies"][name]["episodes"]}
                for name in BASELINES}

    per_seed = {}
    heldout_rows = {}
    for s in SEEDS:
        tag = f"task_drl_zf_final_s{s}"
        ts = _load(os.path.join(_DRL, "runs", tag, "train_summary.json"))
        dev = _load(os.path.join(_DRL, "results", f"task_drl_zf_eval_final_s{s}_dev.json"))
        ho = _load(os.path.join(_DRL, "results", f"task_drl_zf_eval_final_s{s}_heldout.json"))
        heldout_rows[s] = {int(r["seed"]): r for r in ho["episodes"]}
        per_seed[s] = {
            "seed": s,
            "iters_done_total": ts["iters_done_total"],
            "best_iter": ts["best_iter"],
            "best_val_reward": ts["best_val_reward"],
            "val_final_reward": (ts.get("val_final") or {}).get("val_reward"),
            "val_initial_reward": (ts.get("val_initial") or {}).get("val_reward"),
            "sec_per_iter": ts["sec_per_iter"],
            "resumed": ts.get("resumed_from") is not None,
            "dev_summary": {
                "reward": dev["summary"]["mean_reward_per_episode"],
                "wcr": dev["summary"]["pooled_accuracy_weighted_completion_rate"],
                "drop": dev["summary"]["pooled_drop_ratio"],
                "completed": dev["summary"]["mean_completed_tasks_per_episode"],
                "worst_user_drop": dev["summary"]["mean_worst_user_drop_ratio"],
            },
            "heldout_summary": {
                "reward": ho["summary"]["mean_reward_per_episode"],
                "reward_std_across_eps": ho["summary"]["std_reward_per_episode"],
                "wcr": ho["summary"]["pooled_accuracy_weighted_completion_rate"],
                "drop": ho["summary"]["pooled_drop_ratio"],
                "completed": ho["summary"]["mean_completed_tasks_per_episode"],
                "worst_user_drop_mean": ho["summary"]["mean_worst_user_drop_ratio"],
                "worst_user_drop_max": ho["summary"]["max_worst_user_drop_ratio"],
                "gamma_gt_0dB_active": ho["zf_summary"]["frac_gamma_gt_0dB_active"],
                "A_active": ho["zf_summary"]["mean_accuracy_active"],
                "mean_p_c": ho["zf_summary"]["mean_pc_action"],
                "set_coverage": ho["zf_summary"]["pooled_set_coverage"],
                "set_entropy": ho["zf_summary"]["pooled_set_entropy"],
                "top_set": ho["zf_summary"]["pooled_set_top_active_set"],
                "top_set_frac": ho["zf_summary"]["pooled_set_top_frac"],
                "mean_level": ho["summary"]["mean_level"],
                "level_fracs": ho["summary"]["mean_level_fracs"],
                "feasible": ho["summary"]["mean_feasible_rate"],
                "mean_rho": ho["summary"]["mean_rho"],
                "mean_gamma_active_db": ho["zf_summary"]["mean_gamma_active_db"],
            },
        }

    # ---- 5-seed 聚合（heldout）----
    agg_keys = ["reward", "wcr", "drop", "completed", "worst_user_drop_mean",
                "worst_user_drop_max", "gamma_gt_0dB_active", "A_active",
                "mean_p_c", "set_coverage", "feasible"]
    aggregate = {k: _ms([per_seed[s]["heldout_summary"][k] for s in SEEDS]) for k in agg_keys}
    lf = np.asarray([per_seed[s]["heldout_summary"]["level_fracs"] for s in SEEDS], dtype=float)
    aggregate["level_fracs_mean"] = lf.mean(axis=0).tolist()
    aggregate["level_fracs_std"] = lf.std(axis=0, ddof=1).tolist() if len(SEEDS) > 1 else [0.0] * lf.shape[1]

    # ---- 配对检验（同 48 heldout episodes）----
    paired = {}
    for bname in BASELINES:
        paired[bname] = {}
        for metric, (row_key, _sum_key) in PAIRED_METRICS.items():
            per_seed_res = {}
            for s in SEEDS:
                d_eps, b_eps = heldout_rows[s], base_eps[bname]
                common = sorted(set(d_eps) & set(b_eps))
                d = np.asarray([d_eps[i][row_key] for i in common], dtype=float)
                b = np.asarray([b_eps[i][row_key] for i in common], dtype=float)
                diff = d - b
                t_stat, p_val = stats.ttest_rel(d, b)
                win = float(np.mean(diff > 0))
                per_seed_res[f"s{s}"] = {
                    "drl_mean": float(d.mean()), "baseline_mean": float(b.mean()),
                    "mean_diff": float(diff.mean()), "win_rate_episodes": win,
                    "paired_t": float(t_stat), "p_value": float(p_val),
                    "n_paired": len(common),
                }
            mean_diffs = [per_seed_res[f"s{s}"]["mean_diff"] for s in SEEDS]
            paired[bname][metric] = {
                "per_seed": per_seed_res,
                "mean_diff_across_seeds": float(np.mean(mean_diffs)),
                "std_diff_across_seeds": float(np.std(mean_diffs, ddof=1)) if len(SEEDS) > 1 else 0.0,
                "n_seeds_drl_beats_baseline": int(sum(1 for x in mean_diffs if x > 0)),
            }

    # ---- 基线对照（heldout 96-143 汇总口径，来自基线 JSON）----
    base_cmp = {}
    for row in base_final["comparison"]:
        base_cmp[row.get("policy", row.get("name", "?"))] = {
            k: row.get(k) for k in (
                "n_episodes", "completed_tasks_per_episode", "pooled_drop_ratio",
                "accuracy_weighted_completion_rate", "mean_reward_per_episode",
                "std_reward_per_episode", "mean_worst_user_drop_ratio",
                "frac_gamma_gt_0dB_active", "accuracy_mean_active_users",
            )
        }

    doc = {
        "final_summary": "task_drl_zf 5-seed final",
        "tree": "tree-694b29e4e709ad82",
        "tasks": "zf-drl",
        "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "lambda_final": 16.0,
        "arrival_mean_mbps": 80.0,
        "note_lambda": "lead-calibrated final lambda=16 tasks/slot/user (arrival_mean_mbps=80=5*lambda)",
        "seeds": SEEDS,
        "iters_per_seed": 600,
        "selection": "ckpt_best by val (9000000+/9100000+/9200000+) only; heldout 96-143 one-shot",
        "heldout_protocol": (
            "dev = eval split (7000+/2700000+/3700000+) episodes 0-11 (12ep, same as "
            "baseline dev table); heldout = eval split episodes 96-143 (48ep, one-shot, "
            "same episodes as baseline heldout -> paired tests valid). Eval seeds 0-5 "
            "were previously viewed during the 40-iter smoke (disclosed); dev 0-11 "
            "sanctioned by lead for final reporting; heldout 96-143 run once, never "
            "used for tuning."
        ),
        "per_seed": {f"s{s}": per_seed[s] for s in SEEDS},
        "aggregate_5seed_heldout": aggregate,
        "paired_tests_vs_baselines_48ep": paired,
        "baseline_heldout_96_143": base_cmp,
        "cross_family_mrt_rzf_lambda8": CROSS_FAMILY_MRT_RZF,
        "cross_family_note": (
            "Old MRT/RZF family final (lambda=8): drop 4.92% / wcr 0.3178 / reward 3.66 "
            "(task-mrtrz-final). ZF family operates at 2x the load (lambda=16) with "
            "closed-form ZF active-set beams; see report for the one-line comparison."
        ),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_clean_json(doc), f, ensure_ascii=False, indent=1)

    # ---- 可读输出 ----
    print(f"[final_summary] 5 seeds x {doc['iters_per_seed']} iters, lambda=16 (arrival 80 Mbps)", flush=True)
    print("[final_summary] per-seed heldout (48ep):", flush=True)
    hdr = f"{'seed':>4} {'iters':>5} {'best_it':>7} {'val':>8} {'reward':>8} {'wcr':>7} {'drop':>7} {'wd_mean':>8} {'A_act':>7} {'p_c':>5} {'setCov':>6}"
    print(hdr, flush=True)
    for s in SEEDS:
        p = per_seed[s]["heldout_summary"]
        print(f"{s:>4} {per_seed[s]['iters_done_total']:>5} {per_seed[s]['best_iter']:>7} "
              f"{per_seed[s]['best_val_reward']:>8.3f} {p['reward']:>8.3f} {p['wcr']:>7.4f} "
              f"{p['drop']:>7.4f} {p['worst_user_drop_mean']:>8.4f} {p['A_active']:>7.4f} "
              f"{p['mean_p_c']:>5.3f} {int(p['set_coverage']):>6}", flush=True)
    a = aggregate
    print(f"[final_summary] 5-seed mean±std: reward {a['reward']['mean']:.3f}±{a['reward']['std']:.3f} "
          f"wcr {a['wcr']['mean']:.4f}±{a['wcr']['std']:.4f} drop {a['drop']['mean']:.4f}±{a['drop']['std']:.4f} "
          f"wd {a['worst_user_drop_mean']['mean']:.4f}±{a['worst_user_drop_mean']['std']:.4f} "
          f"A_act {a['A_active']['mean']:.4f} p_c {a['mean_p_c']['mean']:.3f} "
          f"setCov {a['set_coverage']['mean']:.1f} g0dB {a['gamma_gt_0dB_active']['mean']:.3f}", flush=True)
    for bname in BASELINES:
        for metric in PAIRED_METRICS:
            pr = paired[bname][metric]
            md = pr["mean_diff_across_seeds"]
            wins = pr["n_seeds_drl_beats_baseline"]
            pvals = [pr["per_seed"][f"s{s}"]["p_value"] for s in SEEDS]
            print(f"[paired] {bname:12s} {metric:20s} mean_diff={md:+.4f} "
                  f"(seeds beating baseline {wins}/5; per-seed p: "
                  + " ".join(f"{p:.3g}" for p in pvals) + ")", flush=True)
    print(f"[final_summary] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
