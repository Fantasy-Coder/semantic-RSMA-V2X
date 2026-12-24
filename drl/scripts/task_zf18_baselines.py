# -*- coding: utf-8 -*-
"""task_zf18_baselines.py —— 升负载到容量边界（λ≈18）的校准确认 + 全基线 held-out 评估。

新目标 "升负载到容量边界"（Timeline tree-807fb302929a4587 / boundary-load）。
背景：λ=16 容量富余（自适应 queue_top4 三行规则 13.67 全场最优，DRL 11.71 /
MaxWeight 13.08 均无空间）；初步探测 λ=18-20 出现方法间真实差距（MaxWeight 比
简单规则高 1.5+ reward）。本脚本在该边界区执行：

  --stage calib    # λ 校准确认（默认 18）：eval episodes 0-3，4 策略
                   #（queue_top4_adapt / urgency_zf(λ16 tuned) / maxweight_zf / mpc1_zf）
                   # 判据：MaxWeight drop ∈ [2%,10%] 且 reward − q4_adapt ≥ 1
  --stage mw_tune  # MaxWeight (cu,ca,cf) 权重网格，仅训练种子 episodes 0-1（在操作 λ）
  --stage heldout  # 7 基线在全新 held-out episodes 144-191（48ep，一次性；
                   # 96-143 是 λ=16 主结果，绝不用）

复用 scripts/task_baselines_zf.py / task_baselines_zf_strong.py 的全部 rollout
逻辑（不改旧脚本）。make_queue_top4_factory 为积压自适应修正版
（qmax>=30→lv0, >=12→lv1, else lv3），直接 import。

输出：
  results/task_zf18_calibration_check.json
  results/task_zf18_maxweight_tuning.json
  results/task_zf18_baseline_heldout144_191.json
  runs/task_zf18_baselines/log_*.txt

红线：无 SCA / 无 cvxpy；所有策略共用同一闭式 ZF 波束层（env.step_ctx_zf）；
heldout 144-191 一次性（文件存在即拒绝重写，除非 --force-heldout）；MaxWeight
权重只允许训练种子（20000/2100000/3000000）episodes 0-1 小搜索；urgency_zf 沿用
λ=16 调好的规则（cu=8, ca=1, rho_else_level=3）；queue_top4 自适应分档参数
（30/12/3）为审计修正值，未做任何搜索。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

# IMPORTANT: import old scripts BEFORE hdrl.* (hdrl.common prepends project-main/code
# to sys.path which contains another namespace package named 'scripts').
from scripts.task_baselines_zf import (  # noqa: E402
    RED_LINES,
    _compact_episode,
    _comparison_row,
    _jsonable,
    _require_new_table,
    accuracy_snapshot,
    load_cfg,
    make_env_zf,
    make_fixed_zf_factory,
    make_myopic_rate_zf_factory,
    make_queue_top4_factory,
    make_random_zf_factory,
    make_urgency_zf_factory,
    rollout_zf,
)
from scripts.task_baselines_zf_strong import (  # noqa: E402
    _paired_stats,
    make_maxweight_zf_factory,
    make_mpc1_zf_factory,
    rollout_strong,
)

BASE_CONFIG = os.path.join(_DRL, "configs", "drl_task_baselines_zf.yaml")
STRONG_CONFIG = os.path.join(_DRL, "configs", "drl_task_baselines_zf_strong.yaml")
CALIB_PATH = os.path.join(_DRL, "results", "task_zf18_calibration_check.json")
TUNING_PATH = os.path.join(_DRL, "results", "task_zf18_maxweight_tuning.json")
HELDOUT_PATH = os.path.join(_DRL, "results", "task_zf18_baseline_heldout144_191.json")
LOG_DIR = os.path.join(_DRL, "runs", "task_zf18_baselines")

# λ=16 阶段冻结的启发式配置（直接沿用，不在 λ=18 重调）：
#   urgency_zf：task_zf_calibration.json heuristic_search.best_config
#   maxweight_zf：task_zf_strong_tuning.json best_config（权重 cu/ca/cf 沿用）
URGENCY_L16_TUNED = {"cu": 8.0, "ca": 1.0, "rho_else_level": 3}
MW_L16_TUNED = {"cu": 2.0, "ca": 0.0, "cf": 1.0}
# queue_top4 积压自适应三行规则（audit 修正版，写入 factory cfg 使其显式化）
Q4_ADAPT_CFG = {"rho_level": 0, "p_c": 0.2, "hi_q": 30, "mid_q": 12, "rho_hi_level": 3}

RED_LINES_18 = dict(RED_LINES)
RED_LINES_18.update(
    {
        "goal": "raise load to the capacity boundary (lambda~18) where real "
                "method gaps appear (MaxWeight > simple rule by 1.5+ reward)",
        "heldout_scope": (
            "episodes 144-191 are run ONCE after all configs are frozen; they are a "
            "NEW held-out set disjoint from 0-11 (dev/calib) and 96-143 (lambda=16 "
            "main results); no tuning ever touches them"
        ),
        "tuning_scope": (
            "MaxWeight (cu,ca,cf) grid re-searched ONLY on train-seed episodes 0-1 "
            "at the operating lambda; urgency_zf reuses the lambda=16 tuned rule "
            "(cu=8, ca=1, else_lv=3); queue_top4 adaptive thresholds (30/12/3) are "
            "the audited fixed values, never searched"
        ),
    }
)


class _Tee:
    def __init__(self, name: str):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        self._f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg: str):
        line = str(msg)
        print(line, flush=True)
        self._f.write(line + "\n")
        self._f.flush()

    def close(self):
        self._f.close()


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==========================================================================
# 策略配置
# ==========================================================================
def _urgency_cfg(base_cfg: dict) -> dict:
    u = dict(base_cfg.get("urgency_zf", {}))
    u.update(URGENCY_L16_TUNED)
    return u


def _maxweight_cfg(strong_cfg: dict, lam: float, tuned: dict | None = None) -> dict:
    mw = dict(strong_cfg.get("maxweight_zf", {}))
    mw.update(MW_L16_TUNED)
    if tuned:
        mw.update(tuned)
    mw["virtual_queue_target"] = float(lam)  # Lyapunov virtual-queue target = 当前负载
    return mw


def _rollout(env, eps, factory, name, kind, policy_config, log):
    if kind == "strong":
        out = rollout_strong(env, eps, factory, name, policy_config=policy_config)
    else:
        out = rollout_zf(env, eps, factory, name, policy_config=policy_config)
    sm = out["summary"]
    log(f"  [{name:18s}] n={sm['n_episodes']} "
        f"compl/ep={sm['total_completed_tasks'] / max(sm['n_episodes'], 1):.1f} "
        f"drop={sm['pooled_drop_ratio']:.4f} wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
        f"rew={sm['mean_reward_per_episode']:.3f}±{sm['std_reward_per_episode']:.3f} "
        f"worstDrop={sm['mean_worst_user_drop_ratio']:.4f} "
        f"t={out['timing']['mean_elapsed_s_per_episode']:.2f}s/ep "
        f"evals/slot={out['timing']['mean_evals_per_slot']:.1f}")
    return out


# ==========================================================================
# Stage 1: 校准确认（eval episodes 0-3）
# ==========================================================================
def run_calib(base_cfg: dict, strong_cfg: dict, lam: float, log) -> dict:
    eps = [0, 1, 2, 3]
    env = make_env_zf(base_cfg, lam)
    _require_new_table(env, log)
    u = _urgency_cfg(base_cfg)
    mw = _maxweight_cfg(strong_cfg, lam)
    mpc = dict(strong_cfg.get("mpc1_zf", {}))
    specs = [
        ("queue_top4_adapt", make_queue_top4_factory(dict(Q4_ADAPT_CFG)), "simple",
         {"description": "queue top-4 rotation + backlog-adaptive rho (qmax>=30->lv0, "
                         ">=12->lv1, else lv3), fixed p_c=0.2; audited 3-line rule, "
                         "not searched; 0 policy evals/slot",
          "config": dict(Q4_ADAPT_CFG)}),
        ("urgency_zf", make_urgency_zf_factory(u), "simple",
         {"description": "queue/deadline urgency top-4 + p_c grid + set swap ascent; "
                         "lambda=16 tuned rule reused as-is (cu=8, ca=1, else_lv=3)",
          "config": u}),
        ("maxweight_zf", make_maxweight_zf_factory(mw), "strong",
         {"description": "Lyapunov-MaxWeight w=q+cu*urgent+ca*age+cf*vq; full 70-set x "
                         "5-pc enumeration + per-user rho ascent; lambda=16 tuned "
                         "weights (cu=2, ca=0, cf=1) reused, virtual_queue_target=lam",
          "config": mw}),
        ("mpc1_zf", make_mpc1_zf_factory(mpc), "strong",
         {"description": "MPC-1 receding-horizon exact one-step task score; full "
                         "70-set x 5-pc enumeration + per-user rho ascent; no tunable "
                         "weights (config identical to lambda=16 run)",
          "config": mpc}),
    ]
    out = {
        "lambda": float(lam),
        "episode_indices": eps,
        "policies": {},
        "comparison": [],
    }
    for name, factory, kind, pcfg in specs:
        log(f"[calib lam={lam:g}] {name}")
        o = _rollout(env, eps, factory, name, kind, pcfg, log)
        out["policies"][name] = o
        out["comparison"].append(_comparison_row(name, o))
    cmpn = {r["policy"]: r for r in out["comparison"]}
    mw_drop = float(cmpn["maxweight_zf"]["pooled_drop_ratio"])
    q4_drop = float(cmpn["queue_top4_adapt"]["pooled_drop_ratio"])
    mw_rew = float(cmpn["maxweight_zf"]["mean_reward_per_episode"])
    q4_rew = float(cmpn["queue_top4_adapt"]["mean_reward_per_episode"])
    gap = mw_rew - q4_rew
    check = {
        "maxweight_drop_in_2_10pct_band": bool(0.02 <= mw_drop <= 0.10),
        "maxweight_drop": mw_drop,
        "q4_adapt_drop": q4_drop,
        "maxweight_minus_q4_reward": gap,
        "gap_ge_1": bool(gap >= 1.0),
        "criteria_ok": bool(0.02 <= mw_drop <= 0.10 and gap >= 1.0),
        "rule": "MaxWeight pooled drop in [2%,10%] AND MaxWeight reward - "
                "queue_top4_adapt reward >= 1.0 (lead's calibration criteria)",
    }
    out["boundary_check"] = check
    log(f"[calib lam={lam:g}] boundary_check: mw_drop={mw_drop:.4f} "
        f"q4_drop={q4_drop:.4f} gap={gap:+.3f} -> "
        f"{'OK (boundary region)' if check['criteria_ok'] else 'NOT OK (adjust lambda to 17/19)'}")
    doc = {
        "meta": _meta("calib", lam, env),
        "calibration": out,
    }
    with open(CALIB_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(doc), f, ensure_ascii=False, indent=2)
    log(f"[calib done] wrote {CALIB_PATH}")
    return doc


def _meta(stage: str, lam: float, env) -> dict:
    return {
        "script": "scripts/task_zf18_baselines.py",
        "stage": stage,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "config": BASE_CONFIG,
        "strong_config": STRONG_CONFIG,
        "lambda": float(lam),
        "eval_seeds": {"env": 7000, "h": 2700000, "arrival": 3700000},
        "train_seeds": {"env": 20000, "h": 2100000, "arrival": 3000000},
        "accuracy_source": env.accuracy_source,
        "red_lines": dict(RED_LINES_18),
        "env_description": {k: v for k, v in env.describe().items() if k != "active_sets"},
        "note": (
            "all policies execute through env.step_ctx_zf on the identical closed-form "
            "ZF beam layer; no SCA / no cvxpy; lambda=18 targets the capacity boundary "
            "where method gaps appear"
        ),
    }


# ==========================================================================
# Stage 2: MaxWeight 权重在操作 λ 上重调（仅训练种子 episodes 0-1）
# ==========================================================================
def run_mw_tune(base_cfg: dict, strong_cfg: dict, lam: float, log) -> dict:
    tcfg = strong_cfg.get("tune", {})
    eps = [int(x) for x in tcfg.get("episodes", [0, 1])]
    grid = list(tcfg.get("maxweight_grid", []))
    base_mw = _maxweight_cfg(strong_cfg, lam)
    env = make_env_zf(base_cfg, lam, evaluation=False)
    _require_new_table(env, log)
    log(f"[mw_tune] lambda={lam:g} on TRAIN seeds episodes {eps} "
        f"(20000/2100000/3000000); n_configs={len(grid)}")
    results = []
    t0 = time.time()
    for g in grid:
        c = dict(base_mw)
        c.update({"cu": float(g["cu"]), "ca": float(g["ca"]), "cf": float(g["cf"])})
        name = f"maxweight_zf_cu{float(g['cu']):g}_ca{float(g['ca']):g}_cf{float(g['cf']):g}"
        o = rollout_strong(env, eps, make_maxweight_zf_factory(c), name,
                           policy_config={"description": name, "config": c})
        sm = o["summary"]
        results.append({
            "name": name, "config": c, "summary": sm, "timing": o["timing"],
            "episodes": [_compact_episode(e) for e in o["episodes"]],
        })
        log(f"[mw_tune {name:34s}] drop={sm['pooled_drop_ratio']:.4f} "
            f"wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
            f"rew={sm['mean_reward_per_episode']:.3f} "
            f"t={o['timing']['mean_elapsed_s_per_episode']:.2f}s/ep")
    results.sort(
        key=lambda r: (r["summary"]["pooled_accuracy_weighted_completion_rate"],
                       r["summary"]["mean_reward_per_episode"],
                       -r["summary"]["pooled_drop_ratio"]),
        reverse=True,
    )
    best = results[0]
    tuning = {
        "meta": _meta("mw_tune", lam, env),
        "enabled": True,
        "selection_objective": tcfg.get(
            "selection_objective", "pooled accuracy_weighted_completion_rate (tie: mean reward)"),
        "n_configs": len(results),
        "elapsed_s": round(time.time() - t0, 3),
        "best_config_name": best["name"],
        "best_config": best["config"],
        "best_summary": best["summary"],
        "all_results": results,
        "note": "train-seed episodes 0-1 ONLY; virtual_queue_target=lambda "
                "(environment load parameter, not a searched weight)",
    }
    with open(TUNING_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(tuning), f, ensure_ascii=False, indent=2)
    log(f"[mw_tune done] best={best['name']} elapsed={tuning['elapsed_s']}s; "
        f"wrote {TUNING_PATH}")
    return tuning


def _load_mw_tuned() -> dict | None:
    if os.path.isfile(TUNING_PATH):
        return _load_json(TUNING_PATH).get("best_config")
    return None


# ==========================================================================
# Stage 3: held-out 144-191 一次性全基线
# ==========================================================================
HELDOUT_EPISODES = list(range(144, 192))


def run_heldout(base_cfg: dict, strong_cfg: dict, lam: float, log) -> dict:
    eps = list(HELDOUT_EPISODES)
    env = make_env_zf(base_cfg, lam)
    _require_new_table(env, log)
    tuned = _load_mw_tuned()
    if tuned:
        log(f"[heldout] MaxWeight uses lambda={lam:g} re-tuned weights: "
            f"cu={tuned.get('cu'):g} ca={tuned.get('ca'):g} cf={tuned.get('cf'):g}")
    else:
        log("[heldout] MaxWeight uses lambda=16 tuned weights (no lambda-18 re-tune found)")
    u = _urgency_cfg(base_cfg)
    mw = _maxweight_cfg(strong_cfg, lam, tuned)
    mpc = dict(strong_cfg.get("mpc1_zf", {}))
    my = dict(base_cfg.get("myopic_rate_zf", {}))
    fx = dict(base_cfg.get("fixed_zf", {}))
    rd = dict(base_cfg.get("random_zf", {}))
    specs = [
        ("queue_top4_adapt", make_queue_top4_factory(dict(Q4_ADAPT_CFG)), "simple",
         {"description": "queue top-4 rotation + backlog-adaptive rho (qmax>=30->lv0, "
                         ">=12->lv1, else lv3), fixed p_c=0.2; audited 3-line rule",
          "config": dict(Q4_ADAPT_CFG)}),
        ("urgency_zf", make_urgency_zf_factory(u), "simple",
         {"description": "queue/deadline urgency heuristic; lambda=16 tuned rule reused "
                         "(cu=8, ca=1, else_lv=3); ~9-11 evals/slot",
          "config": u}),
        ("maxweight_zf", make_maxweight_zf_factory(mw), "strong",
         {"description": "Lyapunov-MaxWeight; " + (
             f"weights re-tuned at lambda={lam:g} on train seeds 0-1" if tuned
             else "lambda=16 tuned weights reused"),
          "config": mw}),
        ("mpc1_zf", make_mpc1_zf_factory(mpc), "strong",
         {"description": "MPC-1 exact one-step task score receding horizon; same config "
                         "as lambda=16 run; ~1200 evals/slot",
          "config": mpc}),
        ("myopic_rate_zf", make_myopic_rate_zf_factory(my), "simple",
         {"description": "queue-blind greedy max instantaneous sum_c", "config": my}),
        ("random_zf", make_random_zf_factory(rd), "simple",
         {"description": "random active set / random rho level / fixed p_c", "config": rd}),
        ("fixed_zf", make_fixed_zf_factory(fx), "simple",
         {"description": "strongest-g0 static active set, rho level 0, p_c=0.2",
          "config": fx}),
    ]
    final = {
        "recommended_lambda": float(lam),
        "episode_indices": [int(i) for i in eps],
        "env": {**dict(base_cfg.get("env", {})), "arrival_tasks_per_slot": float(lam)},
        "accuracy": accuracy_snapshot(env),
        "policies": {},
        "comparison": [],
    }
    for name, factory, kind, pcfg in specs:
        log(f"[heldout lam={lam:g}] {name}")
        o = _rollout(env, eps, factory, name, kind, pcfg, log)
        final["policies"][name] = o
        final["comparison"].append(_comparison_row(name, o))

    # ---- 基线间 episode 配对（同 48 episodes）----
    pairs = [
        ("maxweight_zf", "queue_top4_adapt"),
        ("mpc1_zf", "queue_top4_adapt"),
        ("maxweight_zf", "urgency_zf"),
        ("queue_top4_adapt", "urgency_zf"),
        ("mpc1_zf", "maxweight_zf"),
        ("urgency_zf", "queue_top4_adapt"),
    ]
    metrics = ["reward", "drop_ratio", "accuracy_weighted_completion_rate",
               "worst_user_drop_ratio", "completed_tasks"]
    paired = {}
    for a, b in pairs:
        ea = {int(e["episode_idx"]): e for e in final["policies"][a]["episodes"]}
        eb = {int(e["episode_idx"]): e for e in final["policies"][b]["episodes"]}
        common = sorted(set(ea) & set(eb))
        paired[f"{a}_vs_{b}"] = {
            m: _paired_stats([float(ea[i][m]) for i in common],
                             [float(eb[i][m]) for i in common])
            for m in metrics
        }
        paired[f"{a}_vs_{b}"]["n_paired"] = len(common)

    doc = {
        "meta": _meta("heldout(144-191)", lam, env),
        "tuning": {
            "maxweight_zf": (tuned if tuned else dict(MW_L16_TUNED)),
            "maxweight_tuning_note": (
                f"(cu,ca,cf) re-searched on train-seed episodes 0-1 at lambda={lam:g} "
                "results/task_zf18_maxweight_tuning.json" if tuned
                else "lambda=16 tuned weights reused (no re-tune)"),
            "urgency_zf": dict(URGENCY_L16_TUNED),
            "urgency_tuning_note": "lambda=16 tuned rule reused as-is (no re-search)",
            "queue_top4_adapt": dict(Q4_ADAPT_CFG),
            "queue_top4_adapt_note": "audited fixed thresholds, never searched",
        },
        "final": final,
        "paired_baselines_48ep": paired,
    }
    with open(HELDOUT_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(doc), f, ensure_ascii=False, indent=2)
    log(f"[heldout done] wrote {HELDOUT_PATH} (ONE-SHOT episodes 144-191)")
    return doc


# ==========================================================================
# main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calib", "mw_tune", "heldout"], required=True)
    ap.add_argument("--config", default=BASE_CONFIG)
    ap.add_argument("--strong-config", default=STRONG_CONFIG)
    ap.add_argument("--load", default=None, help="负载 λ（tasks/slot/user，默认 18）")
    ap.add_argument("--force-heldout", action="store_true",
                    help="允许重写已存在的 held-out 结果（默认拒绝，保证一次性）")
    args = ap.parse_args()
    t0 = time.time()
    base_cfg = load_cfg(args.config)
    strong_cfg = load_cfg(args.strong_config)
    lam = float(args.load) if args.load is not None else 18.0
    log = _Tee(f"log_{args.stage}")
    log(f"[start] stage={args.stage} lambda={lam:g} (goal: capacity boundary)")

    if args.stage == "calib":
        run_calib(base_cfg, strong_cfg, lam, log)
    elif args.stage == "mw_tune":
        run_mw_tune(base_cfg, strong_cfg, lam, log)
    elif args.stage == "heldout":
        if os.path.isfile(HELDOUT_PATH) and not args.force_heldout:
            raise SystemExit(
                f"{HELDOUT_PATH} already exists; held-out 144-191 is ONE-SHOT. "
                "Refusing to overwrite (use --force-heldout only if you accept "
                "breaking the one-shot protocol)."
            )
        run_heldout(base_cfg, strong_cfg, lam, log)

    log(f"[done] stage={args.stage} elapsed={time.time() - t0:.1f}s")
    log.close()


if __name__ == "__main__":
    main()
