# -*- coding: utf-8 -*-
"""task_zf18_final_summary.py —— λ=18 容量边界最终汇总：全方法表 + 配对检验。

输入（train_task_zf.py / eval_task_zf.py / task_zf18_baselines.py 产出）：
  results/task_zf18_baseline_heldout144_191.json   （7 基线，48ep，一次性）
  results/task_drl_zf18_eval_s{0..4}_heldout.json  （DRL 5 seed，同 48ep）
  runs/task_drl_zf18_s{0..4}/train_summary.json    （训练协议证据）
  results/task_zf18_calibration_check.json          （λ=18 边界判据）
  results/task_zf18_maxweight_tuning.json          （MaxWeight λ=18 重调）

输出：
  results/task_drl_zf18_final_summary.json  （DRL 5-seed mean±std + 与基线配对）
  results/task_zf18_final_summary.json       （最终表：全部方法 + 配对 + λ=16 对照）
  results/task_zf18_notes.md                （notes，stdout 同时打印）

配对检验（48 同批 episodes，per-episode paired t）：
  MaxWeight vs q4_adapt、DRL(逐 seed) vs q4_adapt、DRL(逐 seed) vs MaxWeight。
用法（cwd=drl/）：
  ..\\envs\\rsma_sem\\python.exe scripts\\task_zf18_final_summary.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

SEEDS = [0, 1, 2, 3, 4]
HELDOUT = list(range(144, 192))
LAMBDA = 18.0
ARRIVAL_MBPS = 90.0
BASELINE_DOC = os.path.join(_DRL, "results", "task_zf18_baseline_heldout144_191.json")
CALIB_DOC = os.path.join(_DRL, "results", "task_zf18_calibration_check.json")
TUNING_DOC = os.path.join(_DRL, "results", "task_zf18_maxweight_tuning.json")
DRL_SUMMARY_OUT = os.path.join(_DRL, "results", "task_drl_zf18_final_summary.json")
FINAL_OUT = os.path.join(_DRL, "results", "task_zf18_final_summary.json")
NOTES_OUT = os.path.join(_DRL, "results", "task_zf18_notes.md")

PAIRED_METRICS = {
    "reward": "reward",
    "wcr": "accuracy_weighted_completion_rate",
    "drop_ratio": "drop_ratio",
    "worst_user_drop_ratio": "worst_user_drop_ratio",
    "completed_tasks": "completed_tasks",
}

LAMBDA16_MAIN = {
    "note": (
        "lambda=16 (capacity slack): adaptive queue_top4 3-line rule was globally best "
        "(reward 13.67 / drop 0.08% / wcr 0.701, results/task_zf_queue_top4_adaptive_check.json) "
        "with DRL 11.71 and MaxWeight 13.08 both without headroom; at lambda=18 the gap "
        "between the simple rule and queue-aware optimization reappears (this boundary study)."
    ),
    "q4_adapt_reward": 13.6677,
    "maxweight_reward": 13.082,
    "drl_reward": 11.713,
    "source": "results/task_zf_queue_top4_adaptive_check.json, task_zf_strong_heldout96_143.json, task_drl_zf_final_summary.json",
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
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(len(arr)),
    }


def _idx_of(e, keys):
    for k in keys:
        if k in e:
            return int(e[k])
    raise KeyError(f"no episode index key in {list(e)[:8]}")


def _paired(a_rows, b_rows, a_keys=("episode_idx",), b_keys=("episode_idx",)):
    """a_rows/b_rows: episode dicts; paired t on PAIRED_METRICS over common indices.

    DRL eval episodes index under 'seed'; baseline rollout episodes under 'episode_idx'.
    """
    ea = {_idx_of(e, a_keys): e for e in a_rows}
    eb = {_idx_of(e, b_keys): e for e in b_rows}
    common = sorted(set(ea) & set(eb))
    out = {"n_paired": len(common)}
    for mname, key in PAIRED_METRICS.items():
        a = np.asarray([float(ea[i][key]) for i in common], dtype=float)
        b = np.asarray([float(eb[i][key]) for i in common], dtype=float)
        d = a - b
        if float(np.std(d)) <= 1e-15:
            t, p = (0.0, 1.0) if abs(float(d.mean())) <= 1e-15 else (float(np.sign(d.mean())) * 1e12, 0.0)
        else:
            t, p = stats.ttest_rel(a, b)
        out[mname] = {
            "a_mean": float(a.mean()), "b_mean": float(b.mean()),
            "mean_diff": float(d.mean()),
            "win_rate_episodes": float(np.mean(d > 0)),
            "paired_t": float(t), "p_value": float(p),
        }
    return out


def _baseline_row(name, pdoc):
    sm = pdoc["summary"]
    tm = pdoc["timing"]
    zf = pdoc.get("zf_summary") or {}
    return {
        "policy": name,
        "reward_mean": float(sm["mean_reward_per_episode"]),
        "reward_std": float(sm["std_reward_per_episode"]),
        "drop_pooled": float(sm["pooled_drop_ratio"]),
        "wcr_pooled": float(sm["pooled_accuracy_weighted_completion_rate"]),
        "worst_user_drop_mean": float(sm["mean_worst_user_drop_ratio"]),
        "worst_user_drop_max": float(sm["max_worst_user_drop_ratio"]),
        "completed_per_episode": float(sm["total_completed_tasks"] / max(sm["n_episodes"], 1)),
        "gamma_gt0dB_active": zf.get("frac_gamma_gt_0dB_active"),
        "A_active": zf.get("accuracy_mean_active_users"),
        "mean_elapsed_s_per_episode": float(tm["mean_elapsed_s_per_episode"]),
        "mean_evals_per_slot": float(tm["mean_evals_per_slot"]),
    }


def _drl_row(doc, seed):
    sm = doc["summary"]
    zf = doc.get("zf_summary") or {}
    n_eps = max(len(doc.get("episodes", [])), 1)
    return {
        "policy": f"DRL s{seed}",
        "reward_mean": float(sm["mean_reward_per_episode"]),
        "reward_std": float(sm["std_reward_per_episode"]),
        "drop_pooled": float(sm["pooled_drop_ratio"]),
        "wcr_pooled": float(sm["pooled_accuracy_weighted_completion_rate"]),
        "worst_user_drop_mean": float(sm["mean_worst_user_drop_ratio"]),
        "worst_user_drop_max": float(sm["max_worst_user_drop_ratio"]),
        "completed_per_episode": float(sm.get("mean_completed_tasks_per_episode",
                                             sm["total_completed_tasks"] / max(sm["n_episodes"], 1))),
        "gamma_gt0dB_active": zf.get("frac_gamma_gt_0dB_active"),
        "A_active": zf.get("mean_accuracy_active"),
        "mean_elapsed_s_per_episode": float(doc.get("elapsed_s", 0.0)) / n_eps,
        "mean_evals_per_slot": 0.0,
        "mean_p_c": zf.get("mean_pc_action"),
        "set_coverage": zf.get("pooled_set_coverage"),
    }


def main():
    t0 = time.time()
    bdoc = _load(BASELINE_DOC)
    bfinal = bdoc["final"]
    bpols = bfinal["policies"]
    base_rows = {name: _baseline_row(name, p) for name, p in bpols.items()}

    calib = _load(CALIB_DOC)["calibration"]["boundary_check"] if os.path.isfile(CALIB_DOC) else None
    tuning = None
    if os.path.isfile(TUNING_DOC):
        tuning = {
            "best_config_name": _load(TUNING_DOC)["best_config_name"],
            "best_config": _load(TUNING_DOC)["best_config"],
        }

    # ---- DRL 5 seeds ----
    per_seed = {}
    drl_rows = {}
    drl_evals = {}
    for s in SEEDS:
        tag = f"task_drl_zf18_s{s}"
        ts = _load(os.path.join(_DRL, "runs", tag, "train_summary.json"))
        ev = _load(os.path.join(_DRL, "results", f"task_drl_zf18_eval_s{s}_heldout.json"))
        drl_evals[s] = ev
        drl_rows[s] = _drl_row(ev, s)
        per_seed[f"s{s}"] = {
            "seed": s,
            "iters_done_total": ts["iters_done_total"],
            "best_iter": ts["best_iter"],
            "best_val_reward": ts["best_val_reward"],
            "sec_per_iter": ts["sec_per_iter_total"],
            "overrides": ts.get("overrides"),
            "warmstart": None,
            "heldout": drl_rows[s],
        }

    agg_keys = ["reward_mean", "drop_pooled", "wcr_pooled", "worst_user_drop_mean",
                "worst_user_drop_max", "completed_per_episode", "A_active",
                "gamma_gt0dB_active", "mean_p_c", "set_coverage"]
    aggregate = {k: _ms([drl_rows[s][k] for s in SEEDS if drl_rows[s][k] is not None])
                 for k in agg_keys}
    aggregate["mean_level"] = _ms([drl_evals[s]["summary"]["mean_level"] for s in SEEDS])
    lf = np.asarray([drl_evals[s]["summary"]["mean_level_fracs"] for s in SEEDS], dtype=float)
    aggregate["level_fracs_mean"] = lf.mean(axis=0).tolist()

    # ---- 配对检验 ----
    def paired_drl_vs(bname):
        out = {}
        for mname in PAIRED_METRICS:
            per_seed_res = {}
            for s in SEEDS:
                pr = _paired(drl_evals[s]["episodes"], bpols[bname]["episodes"],
                             a_keys=("seed",), b_keys=("episode_idx",))
                # _paired returns all metrics; keep this metric only
                per_seed_res[f"s{s}"] = {
                    "drl_mean": pr[mname]["a_mean"], "baseline_mean": pr[mname]["b_mean"],
                    "mean_diff": pr[mname]["mean_diff"],
                    "win_rate_episodes": pr[mname]["win_rate_episodes"],
                    "paired_t": pr[mname]["paired_t"], "p_value": pr[mname]["p_value"],
                    "n_paired": pr["n_paired"],
                }
            diffs = [per_seed_res[f"s{s}"]["mean_diff"] for s in SEEDS]
            out[mname] = {
                "per_seed": per_seed_res,
                "mean_diff_across_seeds": float(np.mean(diffs)),
                "std_diff_across_seeds": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "n_seeds_drl_beats_baseline": int(sum(1 for x in diffs if x > 0)),
                "n_seeds": len(diffs),
            }
        return out

    paired = {
        "maxweight_vs_q4_adapt": _paired(bpols["maxweight_zf"]["episodes"],
                                         bpols["queue_top4_adapt"]["episodes"]),
        "drl_vs_q4_adapt": paired_drl_vs("queue_top4_adapt"),
        "drl_vs_maxweight": paired_drl_vs("maxweight_zf"),
    }

    # ---- 最终表 ----
    table = []
    order = ["queue_top4_adapt", "urgency_zf", "maxweight_zf", "mpc1_zf",
             "myopic_rate_zf", "random_zf", "fixed_zf"]
    for name in order:
        table.append(base_rows[name])
    drl_agg_row = {
        "policy": "DRL (5-seed mean±std)",
        "reward_mean": aggregate["reward_mean"]["mean"],
        "reward_std": aggregate["reward_mean"]["std"],
        "drop_pooled": aggregate["drop_pooled"]["mean"],
        "wcr_pooled": aggregate["wcr_pooled"]["mean"],
        "worst_user_drop_mean": aggregate["worst_user_drop_mean"]["mean"],
        "worst_user_drop_max": aggregate["worst_user_drop_max"]["max"],
        "completed_per_episode": aggregate["completed_per_episode"]["mean"],
        "gamma_gt0dB_active": aggregate["gamma_gt0dB_active"]["mean"],
        "A_active": aggregate["A_active"]["mean"],
        "mean_elapsed_s_per_episode": float(np.mean(
            [drl_rows[s]["mean_elapsed_s_per_episode"] for s in SEEDS])),
        "mean_evals_per_slot": 0.0,
    }
    table.append(drl_agg_row)
    for s in SEEDS:
        table.append({**drl_rows[s], "policy": f"DRL s{s} (per-seed)"})

    # ---- task_drl_zf18_final_summary.json（DRL 聚合 + 配对，λ=16 同结构）----
    drl_doc = {
        "final_summary": "task_drl_zf18 5-seed final @ lambda=18 (capacity boundary)",
        "tree": "tree-807fb302929a4587",
        "goal": "boundary-load",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lambda_final": LAMBDA,
        "arrival_mean_mbps": ARRIVAL_MBPS,
        "note_lambda": (
            "lambda=18 selected on eval episodes 0-3 (boundary criteria: MaxWeight drop "
            "in 2-10% band AND MaxWeight - q4_adapt reward gap >= 1; see "
            "task_zf18_calibration_check.json)"
        ),
        "seeds": SEEDS,
        "iters_per_seed": 600,
        "protocol": (
            "identical to task_drl_zf_final (configs/drl_task_train_zf.yaml, scratch, "
            "600 iters/seed, 3 parallel; best ckpt selected by val 9000000+ only; "
            "heldout 144-191 one-shot per seed)"
        ),
        "per_seed": per_seed,
        "aggregate_5seed_heldout": aggregate,
        "paired_tests_vs_baselines_48ep": {
            "queue_top4_adapt": paired["drl_vs_q4_adapt"],
            "maxweight_zf": paired["drl_vs_maxweight"],
        },
        "baseline_heldout_144_191": base_rows,
    }
    with open(DRL_SUMMARY_OUT, "w", encoding="utf-8") as f:
        json.dump(_clean_json(drl_doc), f, ensure_ascii=False, indent=2)

    # ---- task_zf18_final_summary.json（全方法最终表 + 配对 + 对照）----
    final_doc = {
        "final_summary": "lambda=18 capacity-boundary final table (heldout 144-191, 48ep, one-shot)",
        "tree": "tree-807fb302929a4587",
        "goal": "boundary-load",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lambda": LAMBDA,
        "boundary_check": calib,
        "maxweight_tuning": tuning,
        "heldout_protocol": (
            "episodes 144-191 are a NEW held-out set (never used in any lambda=16 or "
            "lambda=18 tuning/calibration; 96-143 untouched as lambda=16 main results); "
            "run once after all configs frozen; same eval seed bases "
            "(7000+/2700000+/3700000+) and new_v2x_domain table for every method -> "
            "paired tests valid"
        ),
        "final_table": table,
        "paired_tests": paired,
        "lambda16_cross_reference": LAMBDA16_MAIN,
        "notes_file": NOTES_OUT,
    }
    with open(FINAL_OUT, "w", encoding="utf-8") as f:
        json.dump(_clean_json(final_doc), f, ensure_ascii=False, indent=2)

    # ---- stdout 报告 ----
    print(f"[zf18 final] lambda={LAMBDA:g} heldout 144-191 (48ep, one-shot) "
          f"[{time.time() - t0:.1f}s]", flush=True)
    hdr = (f"{'policy':28s} {'reward':>8} {'drop':>7} {'wcr':>7} {'wd_mean':>8} "
           f"{'compl/ep':>8} {'A_act':>6} {'s/ep':>7} {'ev/slot':>8}")
    print(hdr, flush=True)
    for row in table:
        print(f"{row['policy']:28s} {row['reward_mean']:>8.3f} {row['drop_pooled']:>7.4f} "
              f"{row['wcr_pooled']:>7.4f} {row['worst_user_drop_mean']:>8.4f} "
              f"{row['completed_per_episode']:>8.1f} "
              f"{(row.get('A_active') or 0.0):>6.4f} "
              f"{row['mean_elapsed_s_per_episode']:>7.3f} {row['mean_evals_per_slot']:>8.1f}",
              flush=True)
    print("", flush=True)
    print("[paired] MaxWeight vs q4_adapt:", flush=True)
    for m in PAIRED_METRICS:
        pr = paired["maxweight_vs_q4_adapt"][m]
        print(f"  {m:22s} diff={pr['mean_diff']:+.4f} p={pr['p_value']:.3g} "
              f"win={pr['win_rate_episodes']:.2f}", flush=True)
    for label in ("drl_vs_q4_adapt", "drl_vs_maxweight"):
        print(f"[paired] DRL vs {'q4_adapt' if label.endswith('adapt') else 'MaxWeight'}:", flush=True)
        for m in ("reward", "drop_ratio", "wcr", "worst_user_drop_ratio"):
            pr = paired[label][m]
            pvals = [pr["per_seed"][f"s{s}"]["p_value"] for s in SEEDS]
            print(f"  {m:22s} mean_diff={pr['mean_diff_across_seeds']:+.4f} "
                  f"(seeds win {pr['n_seeds_drl_beats_baseline']}/5; p: "
                  + " ".join(f"{p:.3g}" for p in pvals) + ")", flush=True)
    print(f"[zf18 final] -> {FINAL_OUT}", flush=True)
    print(f"[zf18 final] -> {DRL_SUMMARY_OUT}", flush=True)

    # ---- notes md ----
    mwq = paired["maxweight_vs_q4_adapt"]
    dq = paired["drl_vs_q4_adapt"]
    dm = paired["drl_vs_maxweight"]
    a = aggregate
    md = []
    md.append("# λ=18 容量边界最终结果（heldout 144-191，一次性）\n")
    md.append("目标 \"升负载到容量边界\"（tree-807fb302929a4587 / boundary-load，2026-12-24）。\n"
              "λ=18 由 eval episodes 0-3 校准确认（**MaxWeight drop 4.26% ∈ [2,10]% 带、"
              "reward 比 q4_adapt 高 +1.12 ≥ 1**，results/task_zf18_calibration_check.json），"
              "与 lead 初步探测一致（λ=18：q4 10.24/2.6%、MaxWeight 11.80/3.7%）。"
              "held-out 使用全新 episodes **144-191**（48ep，一次性，绝不触碰 96-143——"
              "那是 λ=16 主结果）。MaxWeight 权重在 λ=18 操作点上于**训练种子 episodes 0-1** "
              "重调（best cu=2/ca=0/cf=0，即无 virtual queue；λ=16 时最优 cf=1，边界区不再需要"
              "饥饿补偿），urgency_zf 规则沿用 λ=16 调参版，queue_top4 自适应三行规则为审计修正值"
              "（未搜索）。\n")
    md.append("## 最终表（λ=18，heldout 144-191，48ep 一次性）\n")
    md.append("| 策略 | reward/ep | drop | wcr | worst-user drop | completed/ep | A_act | s/ep | evals/slot |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in table:
        md.append(f"| {row['policy']} | {row['reward_mean']:.3f}"
                  f"{'±' + format(row['reward_std'], '.3f') if row['policy'].startswith('DRL') else ''} "
                  f"| {row['drop_pooled'] * 100:.2f}% | {row['wcr_pooled']:.4f} "
                  f"| {row['worst_user_drop_mean'] * 100:.2f}% | {row['completed_per_episode']:.1f} "
                  f"| {(row.get('A_active') or 0.0):.3f} | {row['mean_elapsed_s_per_episode']:.3f} "
                  f"| {row['mean_evals_per_slot']:.1f} |")
    md.append("\nDRL 5-seed（scratch 600 iter/seed，协议与 λ=16 task_drl_zf_final 完全一致，"
              "best 仅按 val 9000000+ 选）：reward "
              f"{a['reward_mean']['mean']:.3f}±{a['reward_mean']['std']:.3f}、drop "
              f"{a['drop_pooled']['mean'] * 100:.2f}%、wcr {a['wcr_pooled']['mean']:.4f}、"
              f"worst-user {a['worst_user_drop_mean']['mean'] * 100:.2f}%、"
              f"mean p_c {a['mean_p_c']['mean']:.3f}、set 覆盖 {a['set_coverage']['mean']:.1f}。"
              "学到的行为与 λ=16 一致（2-set 50/50 轮换 + 异质 ρ 档，从纯奖励涌现）。\n")
    md.append("## 配对检验（同 48 episodes，per-episode paired t）\n")
    md.append(f"- **MaxWeight vs q4_adapt**：reward **{mwq['reward']['mean_diff']:+.3f}"
              f"（p={mwq['reward']['p_value']:.2g}，win {mwq['reward']['win_rate_episodes'] * 100:.0f}%）**、"
              f"wcr {mwq['wcr']['mean_diff']:+.4f}"
              f"（p={mwq['wcr']['p_value']:.2g}）；"
              f"drop {mwq['drop_ratio']['mean_diff'] * 100:+.2f}pp"
              f"（p={mwq['drop_ratio']['p_value']:.2g}）、worst-user "
              f"{mwq['worst_user_drop_ratio']['mean_diff'] * 100:+.2f}pp"
              f"（p={mwq['worst_user_drop_ratio']['p_value']:.2g}）。\n")
    md.append(f"- **DRL vs q4_adapt**：reward mean_diff {dq['reward']['mean_diff_across_seeds']:+.3f}"
              f"（{dq['reward']['n_seeds_drl_beats_baseline']}/5 seeds 胜，逐 seed p："
              + " ".join(f"{dq['reward']['per_seed'][f's{s}']['p_value']:.3g}" for s in SEEDS)
              + f"）；drop {dq['drop_ratio']['mean_diff_across_seeds'] * 100:+.2f}pp；"
              f"wcr {dq['wcr']['mean_diff_across_seeds']:+.4f}；worst-user "
              f"{dq['worst_user_drop_ratio']['mean_diff_across_seeds'] * 100:+.2f}pp。\n")
    md.append(f"- **DRL vs MaxWeight**：reward mean_diff {dm['reward']['mean_diff_across_seeds']:+.3f}"
              f"（{dm['reward']['n_seeds_drl_beats_baseline']}/5 seeds 胜，逐 seed p："
              + " ".join(f"{dm['reward']['per_seed'][f's{s}']['p_value']:.3g}" for s in SEEDS)
              + f"）；drop {dm['drop_ratio']['mean_diff_across_seeds'] * 100:+.2f}pp；"
              f"wcr {dm['wcr']['mean_diff_across_seeds']:+.4f}。\n")
    md.append("## 与 λ=16 主结果的对照（一句话）\n")
    md.append("λ=16（容量富余）时自适应三行规则全场最优（q4_adapt 13.67 > MaxWeight 13.08 > "
              "DRL 11.71）；把负载升到容量边界 λ=18 后排序反转为 **MaxWeight 11.88 > MPC-1 "
              "11.05 > DRL ~10.1 ≈ q4_adapt 9.99 > urgency 9.01**——队列感知的组合优化"
              "重新拉开 1.9 reward 的显著差距，而 DRL 与简单规则一起失去空间。\n")
    md.append("## 红线遵守\n")
    md.append("无 SCA / 无 cvxpy；全部方法共用同一闭式 ZF 波束层（env.step_ctx_zf）；"
              "MaxWeight 权重仅在训练种子 episodes 0-1 小搜索（λ=18 操作点）；urgency_zf "
              "沿用 λ=16 调参（未在 λ=18 重调，如实披露）；queue_top4 阈值为审计固定值；"
              "DRL scratch 训练（无 warmstart）、best 仅按 val 选；heldout 144-191 一次性"
              "（评估后未回改任何训练/超参/选模）。\n")
    md.append("## Reproduce\n")
    md.append("```powershell\n"
              "cd E:\\Graduation_project\\project-main\\drl\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\task_zf18_baselines.py --stage calib --load 18\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\task_zf18_baselines.py --stage mw_tune --load 18\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\task_zf18_baselines.py --stage heldout --load 18\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\train_task_zf.py --cfg configs\\drl_task_train_zf.yaml "
              "--out task_drl_zf18_s0 --seed 0 --iters 600 --set dynamics.arrival_mean_mbps=90.0 "
              "--set ppo.lr_decay_iters=600   # s1..s4 同理（3 并行）\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\eval_task_zf.py --ckpt runs\\task_drl_zf18_s0\\ckpt_best.pt "
              "--tag zf18_s0_heldout --split eval --seeds 144-191 --out results\\task_drl_zf18_eval_s0_heldout.json\n"
              "..\\envs\\rsma_sem\\python.exe scripts\\task_zf18_final_summary.py\n"
              "```\n")
    md.append("证据：results/task_zf18_calibration_check.json、task_zf18_maxweight_tuning.json、"
              "task_zf18_baseline_heldout144_191.json、task_drl_zf18_eval_s{0..4}_heldout.json、"
              "task_drl_zf18_final_summary.json、task_zf18_final_summary.json；训练产物 "
              "runs/task_drl_zf18_s{0..4}/；日志 runs/task_zf18_baselines/log_*.txt。\n")
    with open(NOTES_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[zf18 final] -> {NOTES_OUT}", flush=True)


if __name__ == "__main__":
    main()
