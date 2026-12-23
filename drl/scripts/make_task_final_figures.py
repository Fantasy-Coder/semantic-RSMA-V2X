"""Generate final report figures for task-level semantic DRL experiments."""
import csv, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SEM = ROOT.parent / "semantic" / "results"
OUT = RES

# 1) accuracy surface old vs new
new = json.load(open(SEM / "v2x_domain" / "bleu_vs_rho_snr.json"))
old = json.load(open(r"E:\Graduation_project\_archive\project-main-code-before-engineering-20261222\results\sem_deepsc_big\bleu_vs_rho_snr.json"))
rhos = [1.0, .85, .70, .55, .40, .30, .25]
snrs = [0, 5, 10, 15, 20]
old_m = np.array([np.mean([old[f"rho={r:.3f}_snr={s}dB"] for s in snrs]) for r in rhos])
new_m = np.array([np.mean([new[f"rho={r:.3f}_snr={s}dB"] for s in snrs]) for r in rhos])
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(rhos, old_m, "o-", label="General English (Europarl/Gutenberg)")
ax.plot(rhos, new_m, "s-", label="V2X driving-domain corpus (32 books)")
ax.set_xlabel("Compression ratio rho")
ax.set_ylabel("Mean BLEU-1 over SNR 0-20 dB")
ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Semantic accuracy surface: general vs V2X-domain DeepSC")
fig.tight_layout(); fig.savefig(OUT / "task_final_accuracy_compare.png", dpi=180); plt.close(fig)

# 2) 48-episode policy comparison
bs = json.load(open(RES / "task_baseline_recommended_48ep.json", encoding="utf-8"))
pol = bs["final"]["policies"]
summary_path = RES / "task_drl_final_5seed_48ep_summary.json"
if summary_path.exists():
    raw = json.load(open(summary_path, encoding="utf-8"))
    summ = {"drl": raw["drl_5seed"]}
else:
    summ = json.load(open(RES / "task_drl_final_48ep_summary.json", encoding="utf-8"))
labels = ["DRL p4 (5-seed mean)", "urgency-aware", "rho-greedy", "fixed pc=.8", "myopic-rate grid", "fixed default"]
keys = ["drl"] + ["urgency_aware_grid", "rho_greedy_pc080_mrt", "fixed_pc080_mrt_rho025", "myopic_rate_grid", "fixed_pc020_mix050_rho025"]
rew=[]; drop=[]; wcr=[]; wd=[]; err=[]
for k in keys:
    if k=="drl":
        d=summ["drl"]; rew.append(d["mean_reward_across_seeds"]); drop.append(d["mean_drop"]); wcr.append(d["mean_wcr"]); wd.append(d["mean_worst_user_drop"]); err.append(d["std_reward_across_seeds"])
    else:
        s=pol[k]["summary"]; rew.append(s["mean_reward_per_episode"]); drop.append(s["pooled_drop_ratio"]); wcr.append(s["pooled_accuracy_weighted_completion_rate"]); wd.append(s["mean_worst_user_drop_ratio"]); err.append(0)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
x = np.arange(len(labels)); cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#7f7f7f"]
for ax, vals, title in [(axes[0,0], rew, "Episode reward (higher better)"), (axes[0,1], drop, "Task drop ratio (lower better)"), (axes[1,0], wcr, "Accuracy-weighted completion (higher better)"), (axes[1,1], wd, "Worst-user drop ratio (lower better)")]:
    ax.bar(x, vals, yerr=err if title.startswith("Episode") else None, capsize=3, color=cols)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=.3)
fig.suptitle("Task-level semantic URLLC, kappa=0, lambda=8 tasks/slot/user, eval 0-47 (new V2X table)")
fig.tight_layout(); fig.savefig(OUT / "task_final_policy_compare.png", dpi=180); plt.close(fig)

# 3) learning curve for seed0 across main/p2/p3/p4 stages (sequence order)
rows_all=[]
for suf in ("", "_p2", "_p3", "_p4"):
    p=ROOT / "runs" / f"task_drl_newtab_L8_s0{suf}" / "train_log.csv"
    if not p.exists(): continue
    rows=list(csv.DictReader(open(p, encoding="utf-8")))
    for r in rows:
        if r.get("val_reward"): rows_all.append((len(rows_all), float(r["val_reward"]), r.get("iter"), suf or "main"))
if rows_all:
    xs=[r[0] for r in rows_all]; ys=[r[1] for r in rows_all]
    fig, ax=plt.subplots(figsize=(6.6,4.0))
    ax.plot(xs,ys,"o-",ms=2,lw=1,label="seed 0 validation reward")
    # stage boundaries
    for i in range(len(rows_all)):
        if i>0 and rows_all[i][3]!=rows_all[i-1][3]: ax.axvline(i,color="gray",ls="--",alpha=.4)
    ax.set_xlabel("Validation checkpoint sequence (main -> p2 -> p3 -> p4)")
    ax.set_ylabel("Validation reward (24 unseen val episodes)")
    ax.set_title("Task-level DRL learning curve (seed 0; vertical lines = LR restarts)")
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "task_final_training_curve.png", dpi=180); plt.close(fig)
print("wrote figures")
