# -*- coding: utf-8 -*-
"""Build results/task_drl_final_5seed_48ep_summary.json from 48-episode eval JSONs.

Reads:
  results/task_drl_eval_newtab_L8_s{0,1,2,3,4}_p4_48ep.json
  results/task_baseline_recommended_48ep.json  (new_v2x_domain urgency_aware_grid per-episode)
  runs/task_drl_newtab_L8_s{s}{,_p2,_p3,_p4}/train_summary.json
  results/task_drl_final_48ep_summary.json (3-seed reference, NOT overwritten)
Writes:
  results/task_drl_final_5seed_48ep_summary.json
"""
import json
import os
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2, 3, 4]
EVAL = lambda s: os.path.join(ROOT, "results", f"task_drl_eval_newtab_L8_s{s}_p4_48ep.json")
BASE = os.path.join(ROOT, "results", "task_baseline_recommended_48ep.json")
REF3 = os.path.join(ROOT, "results", "task_drl_final_48ep_summary.json")
OUT = os.path.join(ROOT, "results", "task_drl_final_5seed_48ep_summary.json")


def pooled(rows):
    arr = sum(r["arrived_tasks"] for r in rows)
    comp = sum(r["completed_tasks"] for r in rows)
    drop = sum(r["dropped_tasks"] for r in rows)
    wgt = sum(r["weighted_completed"] for r in rows)
    return arr, comp, drop, wgt


def per_seed_metrics(e):
    rows = sorted(e["episodes"], key=lambda r: r["seed"])
    assert [r["seed"] for r in rows] == list(range(48)), "episodes not 0..47"
    arr, comp, drop, wgt = pooled(rows)
    lf = np.mean(np.array([r["level_fracs"] for r in rows], dtype=float), axis=0)
    return {
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "std_reward_per_episode": float(np.std([r["reward"] for r in rows], ddof=1)),
        "pooled_drop": float(drop / arr),
        "wcr": float(wgt / arr),
        "completion": float(comp / arr),
        "worst_user_drop": float(np.mean([r["worst_user_drop_ratio"] for r in rows])),
        "worst_user_drop_max": float(np.max([r["worst_user_drop_ratio"] for r in rows])),
        "mean_drop_ratio": float(np.mean([r["drop_ratio"] for r in rows])),
        "max_drop_ratio": float(np.max([r["drop_ratio"] for r in rows])),
        "mean_completion_rate": float(np.mean([r["completion_rate"] for r in rows])),
        "completed_tasks_per_ep": float(comp / len(rows)),
        "mean_accuracy_completed_weighted": float(wgt / comp),
        "mean_accuracy_per_ep": float(np.mean([r["mean_accuracy"] for r in rows])),
        "feasible_rate": float(np.mean([r["feasible_rate"] for r in rows])),
        "frac_episodes_all_feasible": float(np.mean([r["feasible_rate"] >= 1.0 - 1e-12 for r in rows])),
        "frac_episodes_drop_le_1pct": float(np.mean([r["drop_ratio"] <= 0.01 for r in rows])),
        "frac_episodes_worst_user_drop_le_1pct": float(np.mean([r["worst_user_drop_ratio"] <= 0.01 for r in rows])),
        "mean_pcf": float(np.mean([r["mean_pcf"] for r in rows])),
        "mean_rho": float(np.mean([r["mean_rho"] for r in rows])),
        "mean_level": float(np.mean([r["mean_level"] for r in rows])),
        "level_fracs": [float(x) for x in lf],
        "accuracy_source": e["accuracy_source"],
        "eval_dynamics_drop_penalty": e["dynamics"].get("drop_penalty"),
        "eval_dynamics_backlog_penalty": e["dynamics"].get("backlog_penalty"),
    }


def stage_info(tag):
    p = os.path.join(ROOT, "runs", tag, "train_summary.json")
    if not os.path.isfile(p):
        return {"available": False, "tag": tag}
    s = json.load(open(p, encoding="utf-8"))
    return {
        "available": True,
        "tag": tag,
        "iter_start": s.get("iter_start"),
        "iter_end": s.get("iter_end"),
        "iters_run": s.get("iters_run"),
        "best_iter": s.get("best_iter"),
        "best_val_reward": s.get("best_val_reward"),
        "best_val_score": s.get("best_val_score"),
        "val_final_reward": (s.get("val_final") or {}).get("val_reward"),
        "elapsed_s": s.get("elapsed_s"),
        "sec_per_iter": s.get("sec_per_iter"),
        "accuracy_source": s.get("accuracy_source"),
        "init": "fresh prior-lower + zero-init categorical upper" if tag.endswith(tuple(f"_s{s}" for s in SEEDS)) and not any(x in tag for x in ("_p2", "_p3", "_p4")) else "resume from previous stage ckpt_best (LR restart)",
        "reward_shaping": s.get("reward_shaping"),
        "upper_init": s.get("upper_init"),
        "model_init": s.get("model_init"),
        "warmstart": s.get("warmstart"),
    }


def paired_stats(a, b):
    """a=urgency per-episode, b=DRL per-episode (seed-averaged); diff=a-b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    t, p = stats.ttest_rel(a, b)
    return {
        "diff_mean": float(diff.mean()),
        "diff_std": float(diff.std(ddof=1)),
        "t": float(t),
        "p": float(p),
        "first_wins": int((diff > 0).sum()),
        "second_wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def main():
    evals = {}
    for s in SEEDS:
        e = json.load(open(EVAL(s), encoding="utf-8"))
        assert len(e["episodes"]) == 48 and e["seeds"] == list(range(48)), f"seed {s}: not 48 episodes"
        assert e["accuracy_source"] == "new_v2x_domain", f"seed {s}: wrong accuracy_source"
        assert e["dynamics"].get("drop_penalty") == 2.0, f"seed {s}: eval reward not original drop_penalty=2.0"
        evals[s] = e

    base = json.load(open(BASE, encoding="utf-8"))["final"]
    ua = sorted(base["urgency_aware_grid_per_episode"], key=lambda r: r["episode_idx"])
    assert [r["episode_idx"] for r in ua] == list(range(48)), "urgency episodes not 0..47"
    assert base["accuracy"]["source"] == "new_v2x_domain", "baseline not new table"
    urgency_summary = dict(base["policies"]["urgency_aware_grid"]["summary"])
    fixed_summary = dict(base["policies"].get("fixed_pc080_mrt_rho025", {}).get("summary", {}))

    per_seed = []
    for s in SEEDS:
        e = evals[s]
        m = per_seed_metrics(e)
        st = stage_info(f"task_drl_newtab_L8_s{s}_p4")
        rec = {
            "seed": s,
            "ckpt": os.path.join(ROOT, "runs", f"task_drl_newtab_L8_s{s}_p4", "ckpt_best.pt"),
            "ckpt_iter": int(e["ckpt_iter"]),
            "val_best_reward": st.get("best_val_reward"),
            "val_best_iter": st.get("best_iter"),
            "accuracy_source": e["accuracy_source"],
        }
        rec.update(m)
        per_seed.append(rec)

    metric_keys = [
        "mean_reward", "std_reward_per_episode", "pooled_drop", "mean_drop_ratio", "max_drop_ratio",
        "wcr", "completion", "mean_completion_rate", "worst_user_drop", "worst_user_drop_max",
        "completed_tasks_per_ep", "mean_accuracy_completed_weighted", "mean_accuracy_per_ep",
        "feasible_rate", "mean_pcf", "mean_rho", "mean_level",
        "frac_episodes_drop_le_1pct", "frac_episodes_worst_user_drop_le_1pct",
    ]
    cross = {}
    for k in metric_keys:
        vals = [p[k] for p in per_seed]
        cross[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_seed": vals}
    lf = np.array([p["level_fracs"] for p in per_seed], dtype=float)
    cross["level_fracs"] = {
        "mean": [float(x) for x in lf.mean(axis=0)],
        "std": [float(x) for x in lf.std(axis=0, ddof=1)],
        "per_seed": lf.tolist(),
    }

    # per-episode arrays (all 5 seeds sorted by episode index)
    drl_ep = {s: sorted(evals[s]["episodes"], key=lambda r: r["seed"]) for s in SEEDS}
    ua_rewards = np.array([r["reward"] for r in ua], dtype=float)
    drl_rewards = np.array([[r["reward"] for r in drl_ep[s]] for s in SEEDS], dtype=float)
    drl_avg_reward = drl_rewards.mean(axis=0)

    paired_reward = paired_stats(ua_rewards, drl_avg_reward)
    paired_fields = {}
    field_map = [
        ("drop_ratio", "drop_ratio", "positive diff = urgency has higher drop (worse)"),
        ("accuracy_weighted_completion_rate", "accuracy_weighted_completion_rate", "positive diff = urgency higher wcr (better)"),
        ("worst_user_drop_ratio", "worst_user_drop_ratio", "positive diff = urgency higher worst-user drop (worse)"),
        ("completed_tasks", "completed_tasks", "positive diff = urgency completes more tasks (better)"),
        ("completion_rate", "completion_rate", "positive diff = urgency higher completion (better)"),
        ("mean_accuracy_completed", "mean_accuracy_completed", "positive diff = urgency higher mean accuracy of completed (better)"),
        ("mean_user_drop_ratio", "mean_user_drop_ratio", "positive diff = urgency higher mean-user drop (worse)"),
    ]
    for ukey, dkey, interp in field_map:
        a = np.array([r[ukey] for r in ua], dtype=float)
        b = np.array([[r[dkey] for r in drl_ep[s]] for s in SEEDS], dtype=float).mean(axis=0)
        st = paired_stats(a, b)
        st["interpretation"] = interp
        paired_fields[ukey] = st

    paired_by_seed_reward = {}
    for i, s in enumerate(SEEDS):
        st = paired_stats(ua_rewards, drl_rewards[i])
        st["seed_mean_reward"] = float(drl_rewards[i].mean())
        st["urgency_mean_reward"] = float(ua_rewards.mean())
        paired_by_seed_reward[str(s)] = st

    paired_by_seed_wcr = {}
    for i, s in enumerate(SEEDS):
        a = np.array([r["accuracy_weighted_completion_rate"] for r in ua], dtype=float)
        b = np.array([r["accuracy_weighted_completion_rate"] for r in drl_ep[s]], dtype=float)
        paired_by_seed_wcr[str(s)] = paired_stats(a, b)

    seed_runs = {}
    for s in SEEDS:
        stages = {}
        for suffix in ("", "_p2", "_p3", "_p4"):
            stages[suffix or "main"] = stage_info(f"task_drl_newtab_L8_s{s}{suffix}")
        seed_runs[str(s)] = {
            "p4_final_ckpt": os.path.join(ROOT, "runs", f"task_drl_newtab_L8_s{s}_p4", "ckpt_best.pt"),
            "p4_ckpt_iter": int(evals[s]["ckpt_iter"]),
            "p4_val_best_reward": stages["_p4"].get("best_val_reward"),
            "p4_val_best_iter": stages["_p4"].get("best_iter"),
            "stages": stages,
        }

    ref3 = None
    if os.path.isfile(REF3):
        r = json.load(open(REF3, encoding="utf-8"))
        ref3 = {
            "file": "results/task_drl_final_48ep_summary.json",
            "seeds": r["drl"]["seeds"],
            "mean_reward_across_seeds": r["drl"]["mean_reward_across_seeds"],
            "std_reward_across_seeds": r["drl"]["std_reward_across_seeds"],
            "mean_wcr": r["drl"]["mean_wcr"],
            "mean_drop": r["drl"]["mean_drop"],
            "note": "existing 3-seed summary (NOT overwritten); recomputed first-3-seed reward mean in this file matches: %s" % (
                abs(np.mean([per_seed[i]["mean_reward"] for i in range(3)]) - r["drl"]["mean_reward_across_seeds"]) < 1e-9
            ),
        }

    out = {
        "summary": "task_drl_final_5seed_48ep",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "eval_episodes": 48,
        "episode_indices": "0-47",
        "accuracy_source": "new_v2x_domain",
        "env": {
            "lambda_tasks_per_slot_per_user": 8.0,
            "arrival_mean_mbps": 40.0,
            "T": 20, "slot_ms": 5.0, "deadline_slots": 4,
            "eval_reward": "original env reward: drop_penalty=2.0, backlog_penalty=0.02, new-table A; no training-only shaping in p4",
            "seed_bases": {"eval_env": 7000, "eval_h": 2700000, "eval_arrival": 3700000,
                           "val_env": 9000000, "val_h": 9100000, "val_arrival": 9200000},
        },
        "recipe": {
            "name": "new-table final pure-reward recipe (p4_pure_cont): scratch prior-lower main600 -> LR-restart p2 300 -> p3 300 -> p4 240",
            "config": "configs/drl_task_train_newtable.yaml",
            "initialization": "lower engineering prior (p_c=0.8, mix=0, beta/alpha uniform, log_std -1.5/-2.0), zero-init categorical upper; no SCA/heuristic labels",
            "shaping": "none (all train.reward_shaping coefficients 0)",
            "selection": "per-seed best ckpt by val reward only (9000000+, 24 eps); eval seeds never used for tuning",
            "eval": "deterministic: upper argmax level, lower mean; eval seeds 7000+/2700000+/3700000+ 0-47",
            "stages": {
                "main": "600 iters fresh; lr_policy 3e-4->3e-5 cosine; critic 1e-3->1e-4",
                "p2": "+300 iters resume; LR restart 1.2e-4->1.2e-5/300; critic 4e-4->4e-5",
                "p3": "+300 iters resume; LR restart 8e-5->8e-6/300; critic 2.8e-4->2.8e-5",
                "p4": "+240 iters resume; LR restart 5e-5->5e-6/240; critic 1.8e-4->1.8e-5",
            },
        },
        "seeds": SEEDS,
        "per_seed": per_seed,
        "drl_5seed": {
            "seeds": SEEDS,
            "n_episodes_per_seed": 48,
            "cross_seed_mean_std": cross,
            "mean_reward_across_seeds": cross["mean_reward"]["mean"],
            "std_reward_across_seeds": cross["mean_reward"]["std"],
            "mean_reward_per_ep_seedavg": float(drl_avg_reward.mean()),
            "mean_drop": cross["pooled_drop"]["mean"], "std_drop": cross["pooled_drop"]["std"],
            "mean_wcr": cross["wcr"]["mean"], "std_wcr": cross["wcr"]["std"],
            "mean_completion": cross["completion"]["mean"], "std_completion": cross["completion"]["std"],
            "mean_worst_user_drop": cross["worst_user_drop"]["mean"], "std_worst_user_drop": cross["worst_user_drop"]["std"],
            "mean_worst_user_drop_max": cross["worst_user_drop_max"]["mean"], "std_worst_user_drop_max": cross["worst_user_drop_max"]["std"],
            "mean_completed_tasks_per_ep": cross["completed_tasks_per_ep"]["mean"], "std_completed_tasks_per_ep": cross["completed_tasks_per_ep"]["std"],
            "mean_accuracy_completed_weighted": cross["mean_accuracy_completed_weighted"]["mean"], "std_accuracy_completed_weighted": cross["mean_accuracy_completed_weighted"]["std"],
            "mean_pcf": cross["mean_pcf"]["mean"], "mean_level": cross["mean_level"]["mean"], "std_mean_level": cross["mean_level"]["std"],
            "mean_level_fracs": cross["level_fracs"]["mean"], "std_level_fracs": cross["level_fracs"]["std"],
            "frac_episodes_all_feasible": cross["feasible_rate"]["mean"],
        },
        "urgency_48ep": {
            "name": "urgency_aware_grid",
            "accuracy_source": "new_v2x_domain",
            "n_episodes": 48,
            "summary": urgency_summary,
            "note": "from results/task_baseline_recommended_48ep.json final.policies.urgency_aware_grid.summary; per-episode from final.urgency_aware_grid_per_episode",
        },
        "fixed_pc080_mrt_rho025_48ep": fixed_summary if fixed_summary else None,
        "paired_definition": "diff = urgency - DRL(per-episode average over seeds 0..4); two-sided paired t-test (scipy.stats.ttest_rel) across the 48 matched episodes (same env/h/arrival seed); first_wins = episodes where urgency value > DRL value, second_wins = DRL > urgency.",
        "paired_reward_urgency_minus_drl": paired_reward,
        "paired_fields_urgency_minus_drl": paired_fields,
        "paired_reward_urgency_minus_each_seed": paired_by_seed_reward,
        "paired_wcr_urgency_minus_each_seed": paired_by_seed_wcr,
        "seed_runs": seed_runs,
        "three_seed_reference": ref3,
        "comparison_vs_urgency_48ep": {
            "reward_diff_5seed_mean_minus_urgency": cross["mean_reward"]["mean"] - urgency_summary["mean_reward_per_episode"],
            "wcr_diff_5seed_mean_minus_urgency": cross["wcr"]["mean"] - urgency_summary["pooled_accuracy_weighted_completion_rate"],
            "drop_diff_5seed_mean_minus_urgency": cross["pooled_drop"]["mean"] - urgency_summary["pooled_drop_ratio"],
            "completion_diff_5seed_mean_minus_urgency": cross["completion"]["mean"] - urgency_summary["pooled_completion_rate"],
            "worst_user_drop_diff_5seed_mean_minus_urgency": cross["worst_user_drop"]["mean"] - urgency_summary["mean_worst_user_drop_ratio"],
            "mean_accuracy_completed_diff_5seed_mean_minus_urgency": cross["mean_accuracy_completed_weighted"]["mean"] - urgency_summary["mean_accuracy_completed_weighted"],
        },
    }
    if os.path.isfile(OUT):
        print("WARN: overwriting existing", OUT)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")
    print("5seed DRL mean_reward=%.6f std=%.6f | wcr=%.6f±%.6f | drop=%.6f±%.6f | completion=%.6f±%.6f | wd=%.6f±%.6f | wdmax=%.6f | completed/ep=%.3f | mean_acc=%.6f | pcf=%.4f | level=%.4f | level_fracs=%s" % (
        cross["mean_reward"]["mean"], cross["mean_reward"]["std"], cross["wcr"]["mean"], cross["wcr"]["std"],
        cross["pooled_drop"]["mean"], cross["pooled_drop"]["std"], cross["completion"]["mean"], cross["completion"]["std"],
        cross["worst_user_drop"]["mean"], cross["worst_user_drop"]["std"], cross["worst_user_drop_max"]["mean"],
        cross["completed_tasks_per_ep"]["mean"], cross["mean_accuracy_completed_weighted"]["mean"],
        cross["mean_pcf"]["mean"], cross["mean_level"]["mean"], [round(x, 4) for x in cross["level_fracs"]["mean"]]))
    print("urgency 48ep: reward=%.6f wcr=%.6f drop=%.6f completion=%.6f wd=%.6f mean_acc=%.6f completed/ep=%.3f" % (
        urgency_summary["mean_reward_per_episode"], urgency_summary["pooled_accuracy_weighted_completion_rate"],
        urgency_summary["pooled_drop_ratio"], urgency_summary["pooled_completion_rate"],
        urgency_summary["mean_worst_user_drop_ratio"], urgency_summary["mean_accuracy_completed_weighted"],
        urgency_summary["total_completed_tasks"] / 48.0))
    print("paired reward urgency-drl:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in paired_reward.items()})
    print("paired wcr:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in paired_fields["accuracy_weighted_completion_rate"].items() if k != "interpretation"})
    print("paired drop:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in paired_fields["drop_ratio"].items() if k != "interpretation"})
    print("paired by seed reward:", {s: (round(v["diff_mean"], 4), round(v["p"], 4), v["first_wins"], v["second_wins"]) for s, v in paired_by_seed_reward.items()})
    for s in SEEDS:
        r = seed_runs[str(s)]
        print("seed", s, "p4 ckpt_iter", r["p4_ckpt_iter"], "val_best", round(r["p4_val_best_reward"], 4), "val_best_iter", r["p4_val_best_iter"],
              "| stages best_iter", {k: (v.get("best_iter"), round(v.get("best_val_reward"), 4) if v.get("best_val_reward") is not None else None) for k, v in r["stages"].items()})


if __name__ == "__main__":
    main()
