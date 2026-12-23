# -*- coding: utf-8 -*-
"""Build results/task_drl_pcshift_sB_summary.json (extra variant; does NOT overwrite main p4/5seed files)."""
import json
import os
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2, 3, 4]
SB_DIR = {0: "task_drl_newtab_pcshift_sB_s0", 1: "task_drl_newtab_pcshift_sB_s1", 2: "task_drl_newtab_pcshift_sB",
          3: "task_drl_newtab_pcshift_sB_s3", 4: "task_drl_newtab_pcshift_sB_s4"}
SB_EVAL = {0: "newtab_L8_pcshift_sB_s0_48ep", 1: "newtab_L8_pcshift_sB_s1_48ep", 2: "newtab_L8_pcshift_sB_s2_48ep",
           3: "newtab_L8_pcshift_sB_s3_48ep", 4: "newtab_L8_pcshift_sB_s4_48ep"}
OUT = os.path.join(ROOT, "results", "task_drl_pcshift_sB_summary.json")


def per_seed_metrics(e):
    rows = sorted(e["episodes"], key=lambda r: r["seed"])
    assert [r["seed"] for r in rows] == list(range(48))
    arr = sum(r["arrived_tasks"] for r in rows)
    comp = sum(r["completed_tasks"] for r in rows)
    drop = sum(r["dropped_tasks"] for r in rows)
    wgt = sum(r["weighted_completed"] for r in rows)
    lf = np.mean(np.array([r["level_fracs"] for r in rows], dtype=float), axis=0)
    return {
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "std_reward_per_episode": float(np.std([r["reward"] for r in rows], ddof=1)),
        "pooled_drop": float(drop / arr), "wcr": float(wgt / arr), "completion": float(comp / arr),
        "worst_user_drop": float(np.mean([r["worst_user_drop_ratio"] for r in rows])),
        "worst_user_drop_max": float(np.max([r["worst_user_drop_ratio"] for r in rows])),
        "completed_tasks_per_ep": float(comp / 48.0),
        "mean_accuracy_completed_weighted": float(wgt / comp),
        "feasible_rate": float(np.mean([r["feasible_rate"] for r in rows])),
        "mean_pcf": float(np.mean([r["mean_pcf"] for r in rows])),
        "mean_level": float(np.mean([r["mean_level"] for r in rows])),
        "level_fracs": [float(x) for x in lf],
        "accuracy_source": e["accuracy_source"],
    }


def paired(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    diff = a - b
    t, p = stats.ttest_rel(a, b)
    return {"diff_mean": float(diff.mean()), "diff_std": float(diff.std(ddof=1)), "t": float(t), "p": float(p),
            "first_wins": int((diff > 0).sum()), "second_wins": int((diff < 0).sum()), "ties": int((diff == 0).sum())}


def main():
    evals = {}
    for s in SEEDS:
        e = json.load(open(os.path.join(ROOT, "results", f"task_drl_eval_{SB_EVAL[s]}.json"), encoding="utf-8"))
        assert len(e["episodes"]) == 48 and e["seeds"] == list(range(48)) and e["accuracy_source"] == "new_v2x_domain"
        assert e["dynamics"].get("drop_penalty") == 2.0
        evals[s] = e
    per_seed, seed_runs = [], {}
    for s in SEEDS:
        e = evals[s]; rd = SB_DIR[s]
        ts = json.load(open(os.path.join(ROOT, "runs", rd, "train_summary.json"), encoding="utf-8"))
        m = per_seed_metrics(e)
        rec = {"seed": s, "ckpt": os.path.join(ROOT, "runs", rd, "ckpt_best.pt"), "ckpt_iter": int(e["ckpt_iter"]),
               "val_best_reward": ts.get("best_val_reward"), "val_best_iter": ts.get("best_iter"),
               "val_final_reward": (ts.get("val_final") or {}).get("val_reward"),
               "val_final_pcf": (ts.get("val_final") or {}).get("val_mean_pcf"),
               "val_final_wcr": (ts.get("val_final") or {}).get("val_weighted_completion_rate"),
               "val_final_drop": (ts.get("val_final") or {}).get("val_drop_ratio"),
               "elapsed_s": ts.get("elapsed_s"), "sec_per_iter": ts.get("sec_per_iter"),
               "accuracy_source": e["accuracy_source"], "pc_shift": ts.get("pc_shift"),
               "reward_shaping": ts.get("reward_shaping"), "model_init": ts.get("model_init")}
        rec.update(m); per_seed.append(rec)
        seed_runs[str(s)] = {"run_dir": f"runs/{rd}", "ckpt": rec["ckpt"], "ckpt_iter": rec["ckpt_iter"],
                             "val_best_reward": rec["val_best_reward"], "val_best_iter": rec["val_best_iter"],
                             "val_final_reward": rec["val_final_reward"], "val_final_pcf": rec["val_final_pcf"],
                             "pc_shift": ts.get("pc_shift"), "reward_shaping": ts.get("reward_shaping"),
                             "model_init": ts.get("model_init"), "elapsed_s": ts.get("elapsed_s")}
    metric_keys = ["mean_reward", "std_reward_per_episode", "pooled_drop", "wcr", "completion", "worst_user_drop",
                   "worst_user_drop_max", "completed_tasks_per_ep", "mean_accuracy_completed_weighted",
                   "feasible_rate", "mean_pcf", "mean_level"]
    cross = {k: {"mean": float(np.mean([p[k] for p in per_seed])), "std": float(np.std([p[k] for p in per_seed], ddof=1)),
                 "per_seed": [p[k] for p in per_seed]} for k in metric_keys}
    lf = np.array([p["level_fracs"] for p in per_seed])
    cross["level_fracs"] = {"mean": lf.mean(0).tolist(), "std": lf.std(0, ddof=1).tolist(), "per_seed": lf.tolist()}

    # p4 5-seed reference & urgency 48ep
    p4 = json.load(open(os.path.join(ROOT, "results", "task_drl_final_5seed_48ep_summary.json"), encoding="utf-8"))
    p4_ps = p4["per_seed"]
    p4_cross = {k: {"mean": float(np.mean([p[k] for p in p4_ps])), "std": float(np.std([p[k] for p in p4_ps], ddof=1))}
                for k in ["mean_reward", "pooled_drop", "wcr", "completion", "worst_user_drop", "worst_user_drop_max",
                          "completed_tasks_per_ep", "mean_accuracy_completed_weighted", "mean_pcf"]}
    base = json.load(open(os.path.join(ROOT, "results", "task_baseline_recommended_48ep.json"), encoding="utf-8"))["final"]
    ua = sorted(base["urgency_aware_grid_per_episode"], key=lambda r: r["episode_idx"])
    urg = dict(base["policies"]["urgency_aware_grid"]["summary"])
    urg_r = np.array([r["reward"] for r in ua], dtype=float)
    drl_ep = {s: sorted(evals[s]["episodes"], key=lambda r: r["seed"]) for s in SEEDS}
    drl_avg_r = np.array([[r["reward"] for r in drl_ep[s]] for s in SEEDS], dtype=float).mean(axis=0)
    paired_reward = paired(urg_r, drl_avg_r)
    paired_fields = {}
    for ukey, dkey in [("drop_ratio", "drop_ratio"), ("accuracy_weighted_completion_rate", "accuracy_weighted_completion_rate"),
                       ("worst_user_drop_ratio", "worst_user_drop_ratio"), ("completed_tasks", "completed_tasks"),
                       ("completion_rate", "completion_rate"), ("mean_accuracy_completed", "mean_accuracy_completed")]:
        a = np.array([r[ukey] for r in ua], dtype=float)
        b = np.array([[r[dkey] for r in drl_ep[s]] for s in SEEDS], dtype=float).mean(axis=0)
        paired_fields[ukey] = paired(a, b)
    paired_by_seed = {str(s): paired(urg_r, np.array([r["reward"] for r in drl_ep[s]])) for s in SEEDS}

    # probes summary (val-only, single seed s2 unless noted)
    probe_dirs = {
        "pcA": ("task_drl_newtab_pcreg_pcA_s2", "executed-p_c hinge penalty λ=0.5 target .85; LR 8e-5; 240 iters from p4 s2 best"),
        "pcB": ("task_drl_newtab_pcreg_pcB_s2", "executed-p_c hinge penalty λ=2.0 target .85; LR 8e-5; 240 iters from p4 s2 best"),
        "pcC": ("task_drl_newtab_pcreg_pcC_s2", "executed-p_c two-sided penalty λ=1.0 target .87; LR 8e-5; 240 iters from p4 s2 best"),
        "rA": ("task_drl_newtab_pcraw_rA_s2", "pre-clip raw p_c hinge λraw=.03 target raw 2.6 (p_c .85); LR 1.5e-4; 240 iters from p4 s2 best"),
        "rB": ("task_drl_newtab_pcraw_rB_s2", "pre-clip raw p_c hinge λraw=.03 target raw 2.8 (p_c .90); LR 1.5e-4; 240 iters from p4 s2 best"),
        "rC": ("task_drl_newtab_pcraw_rC_s2", "pre-clip raw p_c two-sided λraw=.02 target raw 2.6; LR 1.2e-4; 240 iters from p4 s2 best"),
        "sA": ("task_drl_newtab_pcshift_sA", "lower.mu.bias[0] shift -0.75 + raw-pc hinge λraw=.01 target 2.6; fresh 240 iters (init_model_from p4 s2 best); LR 1e-4"),
        "sB": ("task_drl_newtab_pcshift_sB", "lower.mu.bias[0] shift -0.90 + raw-pc hinge λraw=.01 target 2.6; fresh 240 iters (init_model_from p4 s2 best); LR 1e-4 <-- chosen variant"),
        "sC": ("task_drl_newtab_pcshift_sC", "lower.mu.bias[0] shift -0.90 + raw-pc hinge λraw=.01 target 2.6; fresh 240 iters; LR 1.5e-4"),
    }
    probes = {}
    for k, (rd, desc) in probe_dirs.items():
        ts = json.load(open(os.path.join(ROOT, "runs", rd, "train_summary.json"), encoding="utf-8"))
        vf = ts.get("val_final") or {}
        probes[k] = {"run_dir": f"runs/{rd}", "desc": desc, "best_iter": ts.get("best_iter"), "best_val_reward": ts.get("best_val_reward"),
                     "final_val_reward": vf.get("val_reward"), "final_val_pcf": vf.get("val_mean_pcf"),
                     "final_val_wcr": vf.get("val_weighted_completion_rate"), "final_val_drop": vf.get("val_drop_ratio"),
                     "final_val_wd": vf.get("val_worst_user_drop_ratio"), "accuracy_source": ts.get("accuracy_source"),
                     "reward_shaping": ts.get("reward_shaping"), "pc_shift": ts.get("pc_shift"),
                     "elapsed_s": ts.get("elapsed_s"), "sec_per_iter": ts.get("sec_per_iter")}

    out = {
        "summary": "task_drl_pcshift_sB_extra_variant",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "EXTRA VARIANT ONLY; main p4 (results/task_drl_final_5seed_48ep_summary.json) is NOT overwritten/replaced. This variant was motivated by the heuristic's lower p_c (.873) vs DRL's p_c=.95 saturation, but the trained policy's pcf returned to ~.949: it is effectively extra training from p4 best (LR restart) plus a transient p_c shift/regularizer, NOT a successful p_c-lowering intervention.",
        "eval_episodes": 48, "episode_indices": "0-47", "accuracy_source": "new_v2x_domain",
        "variant": {
            "name": "sB (bias-shift p_c + raw-pc hinge + 240 iters fresh run initialized from each seed's p4 best)",
            "init": "train.init_model_from=runs/task_drl_newtab_L8_s{s}_p4/ckpt_best.pt ; train.lower_pc_raw_shift=-0.90 (lower.mu.bias[0] += -0.9); fresh run iter 0..240",
            "training_only_shaping": {"raw_pc_reg_weight": 0.01, "raw_pc_reg_target": 2.6, "raw_pc_reg_hinge_only": True,
                                       "note": "train_r -= 0.01 * max(0, raw_p_c - 2.6)^2 ; pre-clip raw action; val/eval use original env reward (drop_penalty=2.0)"},
            "lr": "lr_policy 1.0e-4 -> 1.0e-5 cosine over 240; lr_critic 3.5e-4 -> 3.5e-5; ent_coef_upper constant 1e-4; ent_coef_lower 0",
            "selection": "per-seed best ckpt by val (9000000+, 24 eps) only; eval seeds never used for tuning",
            "eval": "deterministic, eval seeds 7000+/2700000+/3700000+ episodes 0-47, original env reward, new_v2x_domain",
            "config": "configs/drl_task_train_newtable.yaml + CLI overrides recorded in runs/*/train_summary.json (overrides/cfg_path/config_used.yaml)",
        },
        "per_seed": per_seed,
        "cross_seed_mean_std": cross,
        "seed_runs": seed_runs,
        "comparison_vs_main_p4_5seed": {k: {"sB_mean": cross[k]["mean"], "sB_std": cross[k]["std"],
                                              "p4_mean": p4_cross[k]["mean"], "p4_std": p4_cross[k]["std"],
                                              "diff_sB_minus_p4": cross[k]["mean"] - p4_cross[k]["mean"]}
                                          for k in p4_cross},
        "urgency_48ep": {"name": "urgency_aware_grid", "summary": urg, "n_episodes": 48},
        "comparison_vs_urgency_48ep": {
            "sB_mean_reward": cross["mean_reward"]["mean"], "urgency_mean_reward": urg["mean_reward_per_episode"],
            "reward_diff": cross["mean_reward"]["mean"] - urg["mean_reward_per_episode"],
            "wcr_diff": cross["wcr"]["mean"] - urg["pooled_accuracy_weighted_completion_rate"],
            "drop_diff": cross["pooled_drop"]["mean"] - urg["pooled_drop_ratio"],
            "completion_diff": cross["completion"]["mean"] - urg["pooled_completion_rate"],
            "worst_user_drop_diff": cross["worst_user_drop"]["mean"] - urg["mean_worst_user_drop_ratio"],
            "mean_accuracy_completed_diff": cross["mean_accuracy_completed_weighted"]["mean"] - urg["mean_accuracy_completed_weighted"],
        },
        "paired_definition": "diff = urgency - DRL(per-episode average over seeds 0..4); two-sided paired t-test across 48 matched episodes; first_wins = urgency higher, second_wins = DRL higher.",
        "paired_reward_urgency_minus_drl": paired_reward,
        "paired_fields_urgency_minus_drl": paired_fields,
        "paired_reward_urgency_minus_each_seed": paired_by_seed,
        "probes_val_only": probes,
        "diagnostic_raw_pc_shift_no_retraining_val": [
            {"shift": 0.0, "pcf": 0.9500, "val_reward": 3.8041, "wcr": 0.3190, "drop": 0.0469},
            {"shift": 0.3, "pcf": 0.9496, "val_reward": 3.8041, "wcr": 0.3191, "drop": 0.0469},
            {"shift": 0.5, "pcf": 0.9451, "val_reward": 3.6137, "wcr": 0.3172, "drop": 0.0504},
            {"shift": 0.7, "pcf": 0.9218, "val_reward": 2.5847, "wcr": 0.3072, "drop": 0.0697},
            {"shift": 0.9, "pcf": 0.8744, "val_reward": 0.7362, "wcr": 0.2891, "drop": 0.1049},
            {"shift": 1.1, "pcf": 0.8241, "val_reward": -0.5907, "wcr": 0.2773, "drop": 0.1310},
            {"shift": 1.3, "pcf": 0.7736, "val_reward": -1.5432, "wcr": 0.2691, "drop": 0.1501},
        ],
        "diagnostic_note": "Diagnostic on val (no retraining): shifting lower.mu.bias[0] down by 'shift' raw units with s2 p4 best weights; lowering p_c alone monotonically degrades original val reward (p_c=.95 is locally optimal under current beta/alpha). Only used to understand; not a result.",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", OUT, os.path.getsize(OUT))
    print("sB 5seed: reward %.6f±%.6f | wcr %.6f±%.6f | drop %.6f±%.6f | completion %.6f±%.6f | wd %.6f±%.6f | wdmax %.6f±%.6f | completed/ep %.3f±%.3f | acc %.6f±%.6f | pcf %.4f | level %.4f | lvfracs %s" % (
        cross["mean_reward"]["mean"], cross["mean_reward"]["std"], cross["wcr"]["mean"], cross["wcr"]["std"],
        cross["pooled_drop"]["mean"], cross["pooled_drop"]["std"], cross["completion"]["mean"], cross["completion"]["std"],
        cross["worst_user_drop"]["mean"], cross["worst_user_drop"]["std"], cross["worst_user_drop_max"]["mean"], cross["worst_user_drop_max"]["std"],
        cross["completed_tasks_per_ep"]["mean"], cross["completed_tasks_per_ep"]["std"], cross["mean_accuracy_completed_weighted"]["mean"], cross["mean_accuracy_completed_weighted"]["std"],
        cross["mean_pcf"]["mean"], cross["mean_level"]["mean"], [round(x, 4) for x in cross["level_fracs"]["mean"]]))
    print("vs p4 5seed:", {k: round(v["diff_sB_minus_p4"], 6) for k, v in out["comparison_vs_main_p4_5seed"].items()})
    print("vs urgency:", {k: round(v, 6) for k, v in out["comparison_vs_urgency_48ep"].items() if isinstance(v, float)})
    print("paired reward urgency-drl:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in paired_reward.items()})
    print("paired wcr:", {k: (round(v, 8) if isinstance(v, float) else v) for k, v in paired_fields["accuracy_weighted_completion_rate"].items()})
    print("per-seed:", [(p["seed"], p["ckpt_iter"], round(p["val_best_reward"], 4), round(p["mean_reward"], 4), round(p["wcr"], 4), round(p["pooled_drop"], 4), round(p["mean_pcf"], 4)) for p in per_seed])
    print("probes:", {k: (v["best_iter"], round(v["best_val_reward"], 4), round(v["final_val_pcf"], 4) if v["final_val_pcf"] is not None else None, round(v["final_val_wcr"], 4) if v["final_val_wcr"] is not None else None) for k, v in probes.items()})


if __name__ == "__main__":
    main()
