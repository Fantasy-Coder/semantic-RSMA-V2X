# -*- coding: utf-8 -*-
"""汇总已完成实验 -> results/dynamic_v2_summary.json + runs/dynamic_v2_analysis/REPORT.md"""
from __future__ import annotations

import csv
import datetime
import json
import os

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_DRL)

EXTRA = json.load(open("results/dynamic_v2_eval_extra.json", encoding="utf-8"))
LARGE = json.load(open("results/dynamic_v2_eval_largeN.json", encoding="utf-8"))

# name -> (cfg, run_dir, ckpt_name, seed, role)
RUNS = {
    "v1_best": dict(cfg="configs/drl_urllc_dynamic.yaml", run="runs/dynamic_v1", ckpt="ckpt_best.pt", seed=0,
                    label="dynamic_v1 (baseline)"),
    "v1_latest": dict(cfg="configs/drl_urllc_dynamic.yaml", run="runs/dynamic_v1", ckpt="ckpt_latest.pt", seed=0,
                      label="dynamic_v1 latest"),
    "v2a_s0_best": dict(cfg="configs/drl_urllc_dynamic_v2a_ent.yaml", run="runs/dynamic_v2a_ent", ckpt="ckpt_best.pt", seed=0,
                        label="v2a_ent seed0 (entropy fix + rollout48 + val48 constrained select)"),
    "v2a_s0_best_reward": dict(cfg="configs/drl_urllc_dynamic_v2a_ent.yaml", run="runs/dynamic_v2a_ent", ckpt="ckpt_best_reward.pt", seed=0,
                               label="v2a_ent seed0 best-val_reward ckpt"),
    "v2a_s0_latest": dict(cfg="configs/drl_urllc_dynamic_v2a_ent.yaml", run="runs/dynamic_v2a_ent", ckpt="ckpt_latest.pt", seed=0,
                          label="v2a_ent seed0 latest"),
    "v2a_s1_best": dict(cfg="configs/drl_urllc_dynamic_v2a_ent.yaml", run="runs/dynamic_v2a_ent_seed1", ckpt="ckpt_best.pt", seed=1,
                        label="v2a_ent seed1"),
    "v2a_s1_latest": dict(cfg="configs/drl_urllc_dynamic_v2a_ent.yaml", run="runs/dynamic_v2a_ent_seed1", ckpt="ckpt_latest.pt", seed=1,
                          label="v2a_ent seed1 latest"),
    "v2b_s0_best": dict(cfg="configs/drl_urllc_dynamic_v2b_lag.yaml", run="runs/dynamic_v2b_lag", ckpt="ckpt_best.pt", seed=0,
                        label="v2b_lag seed0 (v2a + Lagrangian drop constraint)"),
    "v2b_s0_best_reward": dict(cfg="configs/drl_urllc_dynamic_v2b_lag.yaml", run="runs/dynamic_v2b_lag", ckpt="ckpt_best_reward.pt", seed=0,
                               label="v2b_lag seed0 best-val_reward ckpt"),
    "v2b_s0_latest": dict(cfg="configs/drl_urllc_dynamic_v2b_lag.yaml", run="runs/dynamic_v2b_lag", ckpt="ckpt_latest.pt", seed=0,
                          label="v2b_lag seed0 latest"),
    "v2c_s0_best": dict(cfg="configs/drl_urllc_dynamic_v2c_curr.yaml", run="runs/dynamic_v2c_curr", ckpt="ckpt_best.pt", seed=0,
                        label="v2c_curr seed0 (v2a + arrival curriculum 32->50)"),
    "v2c_s0_latest": dict(cfg="configs/drl_urllc_dynamic_v2c_curr.yaml", run="runs/dynamic_v2c_curr", ckpt="ckpt_latest.pt", seed=0,
                          label="v2c_curr seed0 latest"),
    "v2c_s1_best": dict(cfg="configs/drl_urllc_dynamic_v2c_curr.yaml", run="runs/dynamic_v2c_curr_seed1", ckpt="ckpt_best.pt", seed=1,
                        label="v2c_curr seed1"),
    "v2c_s1_latest": dict(cfg="configs/drl_urllc_dynamic_v2c_curr.yaml", run="runs/dynamic_v2c_curr_seed1", ckpt="ckpt_latest.pt", seed=1,
                          label="v2c_curr seed1 latest"),
    "v2d_s0_best": dict(cfg="configs/drl_urllc_dynamic_v2d_lr.yaml", run="runs/dynamic_v2d_lr", ckpt="ckpt_best.pt", seed=0,
                        label="v2d_lr seed0 (v2a + cosine LR annealing 3e-4->3e-5)"),
    "v2d_s0_latest": dict(cfg="configs/drl_urllc_dynamic_v2d_lr.yaml", run="runs/dynamic_v2d_lr", ckpt="ckpt_latest.pt", seed=0,
                          label="v2d_lr seed0 latest"),
    "v2d_s1_best": dict(cfg="configs/drl_urllc_dynamic_v2d_lr.yaml", run="runs/dynamic_v2d_lr_seed1", ckpt="ckpt_best.pt", seed=1,
                        label="v2d_lr seed1"),
    "v2d_s1_latest": dict(cfg="configs/drl_urllc_dynamic_v2d_lr.yaml", run="runs/dynamic_v2d_lr_seed1", ckpt="ckpt_latest.pt", seed=1,
                          label="v2d_lr seed1 latest"),
}
# extra.json key for each run (24/96)
EXTRA_KEY = {
    "v1_best": "v1_best", "v1_latest": "v1_latest",
    "v2a_s0_best": "v2a_best", "v2a_s0_best_reward": "v2a_best_reward", "v2a_s0_latest": "v2a_latest",
    "v2b_s0_best": "v2b_best", "v2b_s0_best_reward": "v2b_best_reward", "v2b_s0_latest": "v2b_latest",
    "v2c_s0_best": "v2c_s0_best", "v2c_s0_latest": "v2c_s0_latest",
    "v2d_s0_best": "v2d_s0_best", "v2d_s0_latest": "v2d_s0_latest",
    "v2a_s1_best": "v2a_s1_best", "v2a_s1_latest": "v2a_s1_latest",
    "v2d_s1_best": "v2d_s1_best", "v2d_s1_latest": "v2d_s1_latest",
    "v2c_s1_best": "v2c_s1_best", "v2c_s1_latest": "v2c_s1_latest",
}
# largeN keys (n=240)
LARGE_KEY = {
    "v1_best": "v1_best",
    "v2a_s0_best": "v2a_s0_best", "v2a_s1_best": "v2a_s1_best", "v2b_s0_best": "v2b_s0_best",
    "v2c_s0_best": "v2c_s0_best", "v2c_s0_latest": "v2c_s0_latest",
    "v2c_s1_best": "v2c_s1_best", "v2c_s1_latest": "v2c_s1_latest",
    "v2d_s0_best": "v2d_s0_best", "v2d_s0_latest": "v2d_s0_latest",
    "v2d_s1_best": "v2d_s1_best", "v2d_s1_latest": "v2d_s1_latest",
}
FIELDS = ["reward_mean", "reward_std", "served_mbps_mean", "dropped_mbps_mean", "drop_ratio_mean",
          "drop_ratio_std", "drop_ratio_median", "drop_ratio_p90", "episodes_le_1pct", "feasible_rate",
          "n_episodes", "offered_mbps_mean"]


def pick(m, n):
    out = {k: m[k] for k in FIELDS if k in m}
    if "episodes_le_1pct" in out:
        out["frac_episodes_le_1pct"] = out["episodes_le_1pct"] / out["n_episodes"]
    return out


def train_stats(run_dir, seed, cfgp):
    import yaml
    with open(cfgp, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    st = {"seed": seed, "cfg": cfgp, "tag": cfg.get("tag")}
    p = cfg["ppo"]
    st["config"] = {
        "rollout": p.get("rollout"), "iters_cfg": p.get("iters"), "epochs": p.get("epochs"),
        "batch": p.get("batch"), "lr_policy": p.get("lr_policy"), "lr_critic": p.get("lr_critic"),
        "lr_policy_final": p.get("lr_policy_final"), "lr_decay_iters": p.get("lr_decay_iters"),
        "ent_coef": p.get("ent_coef"), "gamma": p.get("gamma"), "gae_lambda": p.get("gae_lambda"),
        "target_kl": p.get("target_kl"), "val_every": p.get("val_every"),
        "val_episodes": p.get("val_episodes"), "early_stop_patience": p.get("early_stop_patience"),
        "early_stop_min_iters": p.get("early_stop_min_iters"), "arch": p.get("arch"),
        "constraint": cfg.get("constraint"), "curriculum": cfg.get("curriculum"),
        "select": cfg.get("select"),
    }
    logp = os.path.join(run_dir, "train_log.csv")
    rows = list(csv.DictReader(open(logp, encoding="utf-8")))
    st["iters_logged"] = len(rows)
    st["last_iter"] = int(rows[-1]["iter"])
    st["ent_initial"] = float(rows[0]["ent"])
    st["ent_final"] = float(rows[-1]["ent"])
    st["kl_mean"] = float(np.mean([float(r["kl"]) for r in rows]))
    st["v_loss_mean"] = float(np.mean([float(r["v_loss"]) for r in rows]))
    st["pi_loss_mean"] = float(np.mean([float(r["pi_loss"]) for r in rows]))
    dr_col = "drop_ratio_ep" if "drop_ratio_ep" in rows[0] else "drop_ratio"
    st["train_drop_ratio_ep_mean_first10"] = float(np.mean([float(r[dr_col]) for r in rows[:10]]))
    st["train_drop_ratio_ep_mean_last30"] = float(np.mean([float(r[dr_col]) for r in rows[-30:]]))
    st["train_reward_mean_last30"] = float(np.mean([float(r["mean_reward"]) for r in rows[-30:]]))
    if "lr_policy" in rows[0]:
        st["lr_policy_initial"] = float(rows[0]["lr_policy"])
        st["lr_policy_final"] = float(rows[-1]["lr_policy"])
    if "lam" in rows[0]:
        st["lambda_final"] = float(rows[-1]["lam"])
        st["lambda_max_seen"] = float(np.max([float(r["lam"]) for r in rows]))
    va = [r for r in rows if r["val_reward"] != ""]
    best_val_reward = max(va, key=lambda r: float(r["val_reward"]))
    best_score = max(va, key=lambda r: float(r["val_score"])) if "val_score" in rows[0] else None
    st["n_val_checks"] = len(va)
    st["best_by_val_reward"] = {
        "iter": int(best_val_reward["iter"]), "val_reward": float(best_val_reward["val_reward"]),
        "val_served_mbps": float(best_val_reward["val_served_mbps"]),
        "val_drop_ratio": float(best_val_reward["val_drop_ratio"]),
        "val_feas_rate": float(best_val_reward["val_feas_rate"]),
    }
    if best_score is not None:
        st["best_by_val_score"] = {
            "iter": int(best_score["iter"]), "val_score": float(best_score["val_score"]),
            "val_reward": float(best_score["val_reward"]),
            "val_served_mbps": float(best_score["val_served_mbps"]),
            "val_drop_ratio": float(best_score["val_drop_ratio"]),
            "val_feas_rate": float(best_score["val_feas_rate"]),
        }
    sp = os.path.join(run_dir, "train_summary.json")
    if os.path.exists(sp):
        st["train_summary"] = json.load(open(sp, encoding="utf-8"))
    return st


out = {
    "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "eval_protocol": {
        "eval_seeds": {"env_seed_base": 7000, "h_seed_base": 2700000, "arrival_seed_base": 3700000},
        "episode_indices": "i = 0..N-1 -> env_seed=7000+i, h_seed=2700000+i, arrival_seed=3700000+i",
        "N_primary": 24, "N_secondary": 96, "N_large": int(LARGE["n_episodes"]),
        "note": "primary 24 = same seeds as results/dynamic_eval.json; 96 and 240 are nested supersets "
                "(ids 0..95 / 0..239) used only as robustness checks of evaluation noise; "
                "all checkpoints were selected on validation seeds 9000000+/9100000+/9200000+ only.",
        "eval_script": "scripts/evaluate_dynamic.py (unchanged)",
    },
    "runs": {},
    "findings": [
        "v1 train_log: ent_coef=0.003 x joint entropy 25.1->26.6 gives an entropy bonus of ~0.075-0.080, "
        "larger than |pi_loss|~0.02, so log_std was pushed up over training; v2a reduces ent_coef to 0.0002 "
        "and entropy stays ~25.1 -> ~24.0.",
        "Evaluation noise is large: 24-episode eval is one 24-block of the 240-seed eval; for v1 reward across "
        "ten 24-blocks ranges 3.30..4.97 (std 0.53) and episodes<=1% ranges 14..19/24. v2b's 24-ep reward 4.965 "
        "drops to 3.755 over 240 episodes, v2c seed0 5.401 -> 4.655, v2d seed0 4.979 -> 5.109.",
        "Robust check on 240 eval episodes: v1_best reward 4.426, served 365.8, drop 1.24%, <=1% 172/240 (71.7%). "
        "v2d seed0 alone is clearly better on every metric: 5.109 / 372.7 / 0.67% / 200/240 (83.3%), paired "
        "t=+3.14 (reward +0.683, 95%CI +0.257..+1.109), better in 9/10 24-blocks. But v2d seed1 does not "
        "replicate (4.007 / 362.1 / 1.62% / 145/240); its two-seed average is ~4.56 vs 4.43 for v1 (+3%).",
        "v2c curriculum seed0: 240-ep 4.655 / 369.8 / 1.15% / 153/240 (63.7%); improves reward/served slightly "
        "but fewer episodes meet <=1% than v1; seed1 4.139 / 367.0 / 1.53% / 161/240. Not robust across seeds.",
        "v2b Lagrangian (target 1%, lambda 0->33.5): 24-ep reward 4.965 looked good but 240-ep 3.755 / 358.0 / "
        "1.80% / 137/240 is worse than v1; over-tight extra drop penalty mostly reduced throughput. Negative result.",
        "v2a entropy fix alone did not beat v1 (240-ep: s0 3.954, s1 4.140). Its main value was faster/cleaner "
        "learning in early iterations; the good seed0 runs of v2c/v2d both build on it.",
        "All policies remain near-static: deterministic p_c=0.95 in 100% steps and rho=0.25 in 67-100% steps for "
        "all checkpoints; only beta/alpha/mix are effectively learned. Queue/age state dependence is weak "
        "(v2c seed0 has the largest across-state variation). This limits achievable gains; the learned improvement "
        "is mainly a better balanced allocation, not an SCA-like per-state optimizer.",
        "Conclusion: robust evidence for improvement over dynamic_v1 is limited and seed-dependent. The single "
        "clearly better completed checkpoint is v2d seed0 (runs/dynamic_v2d_lr/ckpt_best.pt): +15.4% reward, "
        "+1.9% served, drop 1.24%->0.67%, <=1% 71.7%->83.3% on 240 eval episodes; on the 24 primary episodes "
        "4.979/372.0/0.88%/21/24. But replication on seed1 failed; multi-seed averaging shows no material gain, "
        "so this should not be claimed as a general improvement without more seeds.",
    ],
    "checks": {
        "primary_24": {},
        "secondary_96": {},
        "large_240": {},
        "delta_vs_v1_24": {},
        "delta_vs_v1_96": {},
        "paired_vs_v1_96": {},
        "paired_vs_v1_240": {},
        "official_eval_json": {},
    },
}
for key, meta in RUNS.items():
    info = {"label": meta["label"], "cfg": meta["cfg"], "run_dir": meta["run"], "ckpt": os.path.join(meta["run"], meta["ckpt"])}
    ek = EXTRA_KEY.get(key)
    if ek:
        for n in (24, 96):
            kk = f"{ek}@{n}"
            if kk in EXTRA["metrics"]:
                info[f"eval_{n}"] = pick(EXTRA["metrics"][kk], n)
                info[f"eval_{n}"]["ckpt_iter"] = EXTRA["metrics"][kk].get("ckpt_iter")
    lk = LARGE_KEY.get(key)
    if lk and lk in LARGE["metrics"]:
        m = LARGE["metrics"][lk]
        info["eval_240"] = pick(m, 240)
        info["eval_240"]["ckpt_iter"] = m.get("ckpt_iter")
        for extra_key in ("blocks24", "block24_reward_mean_std", "block24_reward_min", "block24_reward_max",
                          "block24_drop_mean_std", "block24_served_mean_std", "block24_episodes_le_1pct_mean",
                          "block24_episodes_le_1pct_min", "block24_episodes_le_1pct_max"):
            if extra_key in m:
                info["eval_240"][extra_key] = m[extra_key]
    if os.path.exists(os.path.join(meta["run"], "train_summary.json")):
        try:
            info["train"] = train_stats(meta["run"], meta["seed"], meta["cfg"])
        except Exception as e:  # pragma: no cover
            info["train_error"] = str(e)
    out["runs"][key] = info

# ---- convenience tables ----
v1_24 = out["runs"]["v1_best"]["eval_24"]
v1_96 = out["runs"]["v1_best"]["eval_96"]
v1_240 = out["runs"]["v1_best"]["eval_240"]
for key, info in out["runs"].items():
    for n, base, tag in ((24, v1_24, "primary_24"), (96, v1_96, "secondary_96"), (240, v1_240, "large_240")):
        k = f"eval_{n}"
        if k not in info:
            continue
        m = info[k]
        row = {
            "reward_mean": m["reward_mean"], "served_mbps_mean": m["served_mbps_mean"],
            "drop_ratio_mean": m["drop_ratio_mean"], "episodes_le_1pct": m["episodes_le_1pct"],
            "frac_episodes_le_1pct": m["frac_episodes_le_1pct"], "feasible_rate": m["feasible_rate"],
            "n_episodes": m["n_episodes"],
        }
        if key != "v1_best":
            row["delta_reward"] = m["reward_mean"] - base["reward_mean"]
            row["delta_served_mbps"] = m["served_mbps_mean"] - base["served_mbps_mean"]
            row["delta_drop_ratio"] = m["drop_ratio_mean"] - base["drop_ratio_mean"]
            row["delta_episodes_le_1pct"] = m["episodes_le_1pct"] - base["episodes_le_1pct"]
            row["delta_feasible_rate"] = m["feasible_rate"] - base["feasible_rate"]
            row["rel_reward_pct"] = (m["reward_mean"] / base["reward_mean"] - 1.0) * 100.0
        out["checks"][tag][key] = row

# paired stats vs v1 at 96 and 240
for n, src, tag in ((96, EXTRA, "paired_vs_v1_96"), (240, LARGE, "paired_vs_v1_240")):
    base_key = "v1_best" if n == 240 else f"v1_best@{n}"
    def perep(key, field):
        return np.array([e[field] for e in src["per_episode"][key]])
    br = perep(base_key, "reward"); bs = perep(base_key, "served_mbps"); bd = perep(base_key, "drop_ratio"); bf = perep(base_key, "feasible_rate")
    for key, meta in RUNS.items():
        # find matching source key
        src_key = None
        if n == 96 and EXTRA_KEY.get(key) and f"{EXTRA_KEY[key]}@96" in src["per_episode"]:
            src_key = f"{EXTRA_KEY[key]}@96"
        if n == 240 and LARGE_KEY.get(key) and LARGE_KEY[key] in src["per_episode"]:
            src_key = LARGE_KEY[key]
        if src_key is None:
            continue
        r = perep(src_key, "reward"); s = perep(src_key, "served_mbps"); d = perep(src_key, "drop_ratio"); f = perep(src_key, "feasible_rate")
        diff = r - br
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        t = diff.mean() / se if se > 0 else 0.0
        out["checks"][tag][key] = {
            "reward_diff_mean": float(diff.mean()), "reward_diff_ci95": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)],
            "paired_t": float(t), "wins": int((diff > 1e-9).sum()), "losses": int((diff < -1e-9).sum()),
            "served_diff": float((s - bs).mean()), "drop_ratio_diff": float((d - bd).mean()),
            "feas_diff": float((f - bf).mean()),
            "v1_episodes_le_1pct": int((bd <= 0.01).sum()), "episodes_le_1pct": int((d <= 0.01).sum()),
            "n": int(len(diff)),
        }

# official eval jsons
for fname in sorted(os.listdir("results")):
    if fname.startswith("dynamic_v2_eval_") and fname.endswith(".json") and fname not in ("dynamic_v2_eval_extra.json", "dynamic_v2_eval_largeN.json"):
        d = json.load(open(os.path.join("results", fname), encoding="utf-8"))
        p = d["policies"]["drl_dynamic"]
        out["checks"]["official_eval_json"][fname] = {
            "reward_mean": p["reward_mean"], "served_mbps_mean": p["served_mbps_mean"],
            "drop_ratio_mean": p["drop_ratio_mean"], "episodes_le_1pct": p["episodes_le_1pct"],
            "feasible_rate": p["feasible_rate"], "n_episodes": p["n_episodes"],
            "frozen_static_init_served": d["policies"]["frozen_static_init"]["served_mbps_mean"],
            "frozen_static_init_drop_ratio": d["policies"]["frozen_static_init"]["drop_ratio_mean"],
        }

with open("results/dynamic_v2_summary.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("wrote results/dynamic_v2_summary.json")

# ---------------- REPORT.md ----------------
def fmt24(m):
    return f"{m['served_mbps_mean']:.1f} | {m['drop_ratio_mean']*100:.2f}% | {m['episodes_le_1pct']}/{m['n_episodes']} | {m['reward_mean']:.3f} | {m['feasible_rate']*100:.1f}%"


lines = []
lines.append("# 动态 URLLC v2（dynamic_ppo_v2）实验汇总\n")
lines.append("生成时间：%s；本文件由 `runs/dynamic_v2_analysis/make_summary.py` 自动生成，供 lead 整合。\n" % out["generated_at"])
lines.append("## 1. 改动与配置\n")
lines.append("- 新训练器 `hdrl/dynamic_ppo_v2.py`（复制 v1 后扩展；未修改 dynamic_env/agents/common/env）、入口 `scripts/train_dynamic_v2.py`；`scripts/evaluate_dynamic.py` **未改动**。\n")
lines.append("- 4 个配置：`configs/drl_urllc_dynamic_v2a_ent.yaml`（熵系数 0.003→0.0002、rollout 32→48、val 16→48 episodes、约束化 checkpoint 选择、target_kl 早停）；`v2b_lag`（v2a+拉格朗日丢包约束 target 1%）；`v2c_curr`（v2a+到达率课程 32→50 Mbps/user，200 iters 线性升到目标）；`v2d_lr`（v2a+余弦学习率退火 policy 3e-4→3e-5 / critic 1e-3→1e-4，400 iters）。\n")
lines.append("- 环境物理/队列/动作/奖励定义与 v1 完全一致；评估使用同一批独立种子 (`env 7000+i, h 2700000+i, arrival 3700000+i`)。所有 ckpt 只按验证集 (48 episodes, 9000000+/9100000+/9200000+) 选择，**没有用 eval 种子选 ckpt**。\n")
lines.append("- 训练：每个 run 由 `dynamic_ppo_v2.py` 训练并按验证集自动保存 `ckpt_best.pt`；`ckpt_latest.pt` 为结束时权重；`results/dynamic_v2_eval_<run>.json` 为 `evaluate_dynamic.py --ckpt .../ckpt_best.pt --n-episodes 24` 的输出（与 `results/dynamic_eval.json` 同结构）。\n")

lines.append("\n## 2. 主结果（24 独立 episodes，同 dynamic_v1）\n")
lines.append("| 配置 / run | ckpt@iter | served Mbps | drop ratio | ≤1% episodes | reward | feas | ckpt 路径 |\n|---|---|---|---|---|---|---|---|")
for key in ["v1_best", "v2a_s0_best", "v2b_s0_best", "v2c_s0_best", "v2d_s0_best", "v2a_s1_best", "v2c_s1_best", "v2d_s1_best"]:
    info = out["runs"][key]
    m = info["eval_24"]; ck = info["ckpt"]
    lines.append(f"| {key} | {m['ckpt_iter']} | {fmt24(m)} | `{ck}` |")

lines.append("\n## 3. 稳健性检查（96 / 240 episodes，嵌套同 eval 种子协议，仅用于评估噪声诊断）\n")
lines.append("| run | ckpt@iter | 24-ep reward / drop / ≤1% | 96-ep reward / drop / ≤1% | 240-ep reward / drop / ≤1% | 240-ep served | 240-ep feas |\n|---|---|---|---|---|---|---|")
for key in ["v1_best", "v2a_s0_best", "v2a_s1_best", "v2b_s0_best", "v2c_s0_best", "v2c_s0_latest", "v2c_s1_best", "v2c_s1_latest", "v2d_s0_best", "v2d_s0_latest", "v2d_s1_best", "v2d_s1_latest"]:
    info = out["runs"].get(key)
    if not info:
        continue
    a = info.get("eval_24", {}); b = info.get("eval_96", {}); c = info.get("eval_240", {})
    def tri(m):
        if not m: return "-"
        return f"{m['reward_mean']:.3f} / {m['drop_ratio_mean']*100:.2f}% / {m['episodes_le_1pct']}/{m['n_episodes']}"
    lines.append(f"| {key} | {c.get('ckpt_iter','-')} | {tri(a)} | {tri(b)} | {tri(c)} | {c.get('served_mbps_mean', float('nan')):.1f} | {c.get('feasible_rate', float('nan'))*100:.1f}% |")

lines.append("\n### 240-episode 配对比较（对 v1_best）\n")
lines.append("| run | Δreward (95%CI) | paired t | wins/240 | Δserved Mbps | Δdrop (pp) | ≤1% v1→run | Δfeas (pp) |\n|---|---|---|---|---|---|---|---|")
for key in ["v2a_s0_best", "v2a_s1_best", "v2b_s0_best", "v2c_s0_best", "v2c_s0_latest", "v2c_s1_best", "v2c_s1_latest", "v2d_s0_best", "v2d_s0_latest", "v2d_s1_best", "v2d_s1_latest"]:
    p = out["checks"]["paired_vs_v1_240"].get(key)
    if p:
        lines.append(f"| {key} | {p['reward_diff_mean']:+.3f} [{p['reward_diff_ci95'][0]:+.3f}, {p['reward_diff_ci95'][1]:+.3f}] | {p['paired_t']:+.2f} | {p['wins']}/{p['n']} | {p['served_diff']:+.1f} | {p['drop_ratio_diff']*100:+.2f} | {p['v1_episodes_le_1pct']}→{p['episodes_le_1pct']} | {p['feas_diff']*100:+.2f} |")

lines.append("\n## 4. 训练日志分析（v1 与 v2）\n")
lines.append("| run | iters done | early stop | best ckpt@iter | val48 reward / drop / served | ent first→last | KL mean | final λ |\n|---|---|---|---|---|---|---|---|")
for key in ["v1_best", "v2a_s0_best", "v2b_s0_best", "v2c_s0_best", "v2d_s0_best", "v2a_s1_best", "v2c_s1_best", "v2d_s1_best"]:
    if key == "v1_best":
        rows = list(csv.DictReader(open("runs/dynamic_v1/train_log.csv", encoding="utf-8")))
        va = [r for r in rows if r["val_reward"] != ""]
        best = max(va, key=lambda r: float(r["val_reward"]))
        lines.append(f"| v1_best (16-ep val) | {len(rows)} | 是(patience 20) | {int(best['iter'])} | {float(best['val_reward']):.3f} / {float(best['val_drop_ratio'])*100:.2f}% / {float(best['val_served_mbps']):.1f} | {float(rows[0]['ent']):.2f}→{float(rows[-1]['ent']):.2f} | {np.mean([float(r['kl']) for r in rows]):.3f} | 0 |")
        continue
    info = out["runs"].get(key, {})
    found = info.get("train")
    if not found or "iters_logged" not in found:
        continue
    b = found.get("best_by_val_score") or found.get("best_by_val_reward")
    ts = found.get("train_summary", {})
    lines.append(f"| {os.path.basename(info['run_dir'])} | {found['iters_logged']} | {'是' if ts.get('early_stopped') else '否'} | {b['iter']} | {b['val_reward']:.3f} / {b['val_drop_ratio']*100:.2f}% / {b['val_served_mbps']:.1f} | {found['ent_initial']:.2f}→{found['ent_final']:.2f} | {found['kl_mean']:.3f} | {found.get('lambda_final', 0):.2f} |")

lines.append("\n## 5. 结论（供 lead 参考）\n")
for f in out["findings"]:
    lines.append("- " + f)
lines.append("\n## 6. 文件索引\n")
lines.append("- 训练器：`hdrl/dynamic_ppo_v2.py`；入口：`scripts/train_dynamic_v2.py`\n- 配置：`configs/drl_urllc_dynamic_v2{a_ent,b_lag,c_curr,d_lr}.yaml`\n- 训练记录：`runs/dynamic_v2a_ent/`、`runs/dynamic_v2a_ent_seed1/`、`runs/dynamic_v2b_lag/`、`runs/dynamic_v2c_curr/`、`runs/dynamic_v2c_curr_seed1/`、`runs/dynamic_v2d_lr/`、`runs/dynamic_v2d_lr_seed1/`（各含 `train_log.csv`, `train_summary.json`, `ckpt_best.pt`, `ckpt_latest.pt`, `ckpt_best_reward.pt`, `config_used.yaml`, `run_meta.json`）\n- 评估：`results/dynamic_v2_eval_<run>.json`（24 eps，evaluate_dynamic.py 输出，7 个）；`results/dynamic_v2_eval_extra.json`（24/96 eps 明细 + per-episode）；`results/dynamic_v2_eval_largeN.json`（240 eps + 分块）；`results/dynamic_v2_summary.json`（汇总）；分析脚本在 `runs/dynamic_v2_analysis/`。\n- 未完成/中止的探索运行移至 `runs/dynamic_v2_analysis/partial_runs/`（不计入结果）：smoke 12 iters 以及 seed2/3 训练在 iter≈56 按要求中止。\n")
open("runs/dynamic_v2_analysis/REPORT.md", "w", encoding="utf-8").write("\n".join(lines))
print("wrote runs/dynamic_v2_analysis/REPORT.md")
