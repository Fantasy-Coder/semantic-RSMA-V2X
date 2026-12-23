# -*- coding: utf-8 -*-
"""Held-out final audit: eval episode indices 48..95 (48 brand-new episodes), new table, lambda=8."""
import json, os, sys, time
import numpy as np
_DRL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _DRL not in sys.path: sys.path.insert(0, _DRL)
sys.path.insert(0, os.path.join(_DRL, 'scripts'))
import task_baselines as tb

def main():
    cfg = tb.load_cfg(); lam = 8.0
    start, stop = 48, 96
    indices = list(range(start, stop))
    env = tb.make_env(cfg, lam)
    acc = tb.accuracy_snapshot(env)
    print(f"[heldout] lambda={lam:g} indices={start}..{stop-1} n={len(indices)} accuracy={acc['source']} fallback={acc['fallback']}", flush=True)
    fixed_map = {n: (f, p) for n, f, p in tb.fixed_policy_specs(cfg)}
    specs = []
    for n in ("fixed_pc080_mrt_rho025", "fixed_pc020_mix050_rho025"):
        f, p = fixed_map[n]; specs.append((n, f, p))
    mpc_cfg = dict(cfg.get("urgency_aware_grid", {}))
    specs.append(("urgency_aware_grid", tb.make_mpc_factory(mpc_cfg, objective="task"),
                  {"description": "HEURISTIC-MPC: structured candidate grid + one-step task score + per-user rho coordinate ascent; no SCA/DRL", "config": mpc_cfg}))
    rg_cfg = dict(cfg.get("rho_greedy", {}))
    specs.append(("rho_greedy_pc080_mrt", tb.make_rho_greedy_factory(rg_cfg),
                  {"description": "fixed lower action p_c=.80/mix=0/uniform beta,alpha + per-user rho coordinate ascent", "config": rg_cfg}))
    my_cfg = dict(cfg.get("myopic_rate_grid", {}))
    specs.append(("myopic_rate_grid", tb.make_mpc_factory(my_cfg, objective="sum_rate"),
                  {"description": "queue-blind structured grid maximizing instantaneous sum_c_mbps", "config": my_cfg}))
    final_out = {"recommended_lambda": lam, "episode_indices": indices,
                 "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": lam},
                 "accuracy": acc, "policies": {}, "comparison": []}
    for name, factory, pcfg in specs:
        out = tb.rollout(env, indices, factory, name, keep_rows=True, policy_config=pcfg)
        final_out["policies"][name] = out
        sm = out["summary"]
        row = {"policy": name, "n_episodes": sm["n_episodes"],
               "arrived_tasks": sm["total_arrived_tasks"], "completed_tasks": sm["total_completed_tasks"],
               "dropped_tasks": sm["total_dropped_tasks"], "pooled_drop_ratio": sm["pooled_drop_ratio"],
               "mean_drop_ratio": sm["mean_drop_ratio"], "max_drop_ratio": sm["max_drop_ratio"],
               "mean_worst_user_drop_ratio": sm["mean_worst_user_drop_ratio"],
               "max_worst_user_drop_ratio": sm["max_worst_user_drop_ratio"],
               "completion_rate": sm["pooled_completion_rate"],
               "accuracy_weighted_completion_rate": sm["pooled_accuracy_weighted_completion_rate"],
               "mean_accuracy_completed": sm["mean_accuracy_completed_weighted"],
               "mean_reward_per_episode": sm["mean_reward_per_episode"],
               "std_reward_per_episode": sm["std_reward_per_episode"],
               "frac_episodes_drop_le_1pct": sm["frac_episodes_drop_le_1pct"],
               "frac_episodes_worst_user_drop_le_1pct": sm["frac_episodes_worst_user_drop_le_1pct"],
               "feasible_steps": int(sum(e["feasible_steps"] for e in out["episodes"])),
               "steps_measured": int(sum(e["steps_measured"] for e in out["episodes"])),
               "infeasible_steps": int(sum(e["infeasible_steps"] for e in out["episodes"])),
               "mean_elapsed_s_per_episode": float(np.mean([e["elapsed_s"] for e in out["episodes"]]))}
        final_out["comparison"].append(row)
        print(f"[heldout {name:28s}] comp={row['completed_tasks']} drop={row['pooled_drop_ratio']:.4f} wcr={row['accuracy_weighted_completion_rate']:.4f} rew={row['mean_reward_per_episode']:.4f}±{row['std_reward_per_episode']:.4f} worst={row['mean_worst_user_drop_ratio']:.4f} feas={row['feasible_steps']}/{row['steps_measured']}", flush=True)
    heur = final_out["policies"]["urgency_aware_grid"]
    final_out["urgency_aware_grid_action_stats"] = tb._aggregate_action_stats(heur)
    final_out["urgency_aware_grid_per_episode"] = [tb._compact_episode_metrics(e) for e in heur["episodes"]]
    prev_path = os.path.join(_DRL, "results", "task_baseline_recommended_48ep.json")
    if os.path.isfile(prev_path):
        prev = json.load(open(prev_path, "r", encoding="utf-8"))["final"]
        final_out["prior_0_47_reference"] = {"file": "results/task_baseline_recommended_48ep.json", "comparison": prev.get("comparison")}
    doc = {"meta": {"script": "runs/task_baselines/run_heldout_48_95.py", "stage": "heldout_audit",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "eval_episode_indices": indices,
                    "eval_seeds": {"env": "7000+i for i=48..95", "h": "2700000+i", "arrival": "3700000+i"},
                    "config": tb.CONFIG_PATH,
                    "note": "brand-new held-out audit seeds 48-95, not used for any recipe/load selection; prior 0-47 files untouched"},
           "final": final_out}
    out_path = os.path.join(_DRL, "results", "task_baseline_heldout48_95_48ep.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tb._jsonable(doc), f, ensure_ascii=False, indent=2)
    print("[heldout done] wrote", out_path, flush=True)

if __name__ == "__main__":
    main()
