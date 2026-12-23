# -*- coding: utf-8 -*-
"""eval_task.py —— TaskDynamicEnv 上评估 TaskHybridPolicy checkpoint（任务级指标）。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe scripts\\eval_task.py \
        --ckpt runs\\task_drl_short30\\ckpt_best.pt --tag short30 --seeds 0-23

* 默认 split=eval（TaskDynamicEnv.for_evaluation：env 7000+i / h 2700000+i /
  arrival 3700000+i，最终口径）；--split val / train 使用训练配置里的验证/训练种子，
  仅供诊断（不建议把 val/train 当最终报告）。
* 默认确定性：上层 argmax(logits) 取 level，下层取高斯均值 μ；--stochastic 可采样。
* ckpt 内自带 cfg（环境/动力学/网络超参），默认直接复用，保证评估与训练同分布；
  --cfg / --set 可覆盖（如切换 arrival_mean_mbps / drop_penalty 做负载/奖励敏感性）。
* 任务级输出：completed_tasks / completion_rate / weighted_completed /
  accuracy_weighted_completion_rate / drop_ratio / worst_user_drop_ratio /
  reward / feasible（逐步 feasible 率、power 不可行步数）/ mean_rho / mean_level。
  逐 episode rows + summarize_episodes 汇总均写入 JSON。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)


def _set_override(cfg, expr: str):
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


def _parse_seeds(spec: str):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _clean_json(obj):
    import math

    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cfg", default=None, help="optional yaml override cfg (default: cfg stored in ckpt)")
    ap.add_argument("--seeds", default="0-23", help="episode indices, e.g. 0-23 or 0,1,2,5")
    ap.add_argument("--split", choices=["eval", "val", "train"], default="eval")
    ap.add_argument("--stochastic", action="store_true", help="sample upper/lower instead of deterministic")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no-episodes", action="store_true", help="omit per-episode rows in output JSON")
    args = ap.parse_args()

    n_threads = int(args.threads if args.threads is not None else os.environ.get("TORCH_NUM_THREADS", "1"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import numpy as np
    import torch
    import yaml

    torch.set_num_threads(max(1, n_threads))

    from hdrl.common import CellSpec
    from hdrl.env import lower_transform
    from hdrl.task_env import N_RHO_LEVELS, TaskDynamicConfig, TaskDynamicEnv, summarize_episodes
    from hdrl.task_ppo import TaskHybridPolicy, atomic_write_text

    ckpt_path = os.path.abspath(args.ckpt)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if args.cfg is None:
        if not isinstance(ck, dict) or "cfg" not in ck:
            raise ValueError("checkpoint has no embedded cfg; pass --cfg")
        cfg = copy.deepcopy(ck["cfg"])
    else:
        with open(args.cfg, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    for expr in args.set:
        _set_override(cfg, expr)
    spec = CellSpec(**cfg["cell"])
    dyn = TaskDynamicConfig(**(cfg.get("dynamics", {}) or {}))
    tcfg = cfg.get("train", {}) or {}
    pcfg = cfg["ppo"]
    if str(tcfg.get("obs_mode", "v1")) != "v1":
        raise ValueError("only obs_mode=v1 supported")

    common = dict(speed_kmh=float(tcfg.get("speed_kmh", 50.0)), obs_mode="v1")
    acc_kw = dict(
        accuracy_path=dyn.accuracy_path,
        archive_accuracy_path=dyn.archive_accuracy_path,
        force_reload_accuracy=True,
    )
    if args.split == "eval":
        env = TaskDynamicEnv.for_evaluation(spec=spec, dyn=dyn, **common, **acc_kw)
        seed_bases = (env.env_seed_base, env.h_seed_base, env.arrival_seed_base)
    else:
        if args.split == "val":
            eb, hb, ab = (
                int(tcfg.get("val_env_seed_base", 9000000)),
                int(tcfg.get("val_h_seed_base", 9100000)),
                int(tcfg.get("val_arrival_seed_base", 9200000)),
            )
        else:
            eb, hb, ab = (
                int(tcfg.get("env_seed_base", 20000)),
                int(tcfg.get("h_seed_base", 2100000)),
                int(tcfg.get("arrival_seed_base", 3000000)),
            )
        env = TaskDynamicEnv(spec, dyn, env_seed_base=eb, h_seed_base=hb, arrival_seed_base=ab,
                             **common, **acc_kw)
        seed_bases = (eb, hb, ab)

    model = TaskHybridPolicy(
        env.state_dim, spec.K, N_RHO_LEVELS,
        hidden=int(pcfg.get("hidden", 128)),
        log_std_init=float(pcfg.get("log_std_init", -0.7)),
        lower_dim=env.lower_dim,
        lower_log_std_init=pcfg.get("lower_log_std_init", None),
        lower_log_std_blocks=pcfg.get("lower_log_std_blocks", None),
        upper_temperature=float(pcfg.get("upper_temperature", 1.0) or 1.0),
    )
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError("checkpoint has no model state dict")
    try:
        model.load_state_dict(ck["model"], strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            "checkpoint model does not match TaskHybridPolicy(state_dim=%d, lower_dim=%d, hidden=%d): %s"
            % (env.state_dim, env.lower_dim, int(pcfg.get("hidden", 128)), e)
        )
    model.eval()
    ck_iter = int(ck.get("iter", -1)) if isinstance(ck, dict) else -1
    tag = args.tag or os.path.basename(os.path.dirname(ckpt_path)) or "task_drl"
    seeds = _parse_seeds(args.seeds)
    deterministic = not bool(args.stochastic)
    K, M = int(env.K), int(env.M)

    rows = []
    t0 = time.time()
    for i in seeds:
        ctx = env.make_episode(int(i))
        total_r = 0.0
        served_w = 0.0
        feasible_steps = 0
        power_infeasible = 0
        infeasible_serve = 0
        n_steps = 0
        queue_sum = 0.0
        acc_sum = 0.0
        rho_sum = 0.0
        pcf_sum = 0.0
        pc_sum = 0.0
        level_hist = np.zeros(N_RHO_LEVELS, dtype=np.float64)
        while True:
            st = torch.as_tensor(np.asarray(ctx["state"], dtype=np.float32)[None, :], dtype=torch.float32)
            with torch.no_grad():
                levels_t, _rho_t, u_t = model.sample(st, deterministic=deterministic)
            levels = levels_t.numpy()[0].astype(np.int64)
            u_raw = u_t.numpy()[0].astype(np.float64)
            p_c, beta, alpha, mix, _ = lower_transform(u_raw, K, M, 0.0)
            r, info, ctx, done = env.step_ctx_levels(ctx, levels, p_c, beta, alpha, mix)
            total_r += float(r)
            served_w += float(info["served_weighted"])
            feasible_steps += int(bool(info["feasible"]))
            power_infeasible += int(not bool(info["power_ok"]))
            infeasible_serve += int(not bool(info["serve_enabled"]))
            n_steps += 1
            queue_sum += float(info["queue_total_tasks"])
            acc_sum += float(info["accuracy_mean"])
            rho_sum += float(np.mean(info["rho"]))
            pcf_sum += float(info["pcf_actual"])
            pc_sum += float(info["p_c_action"])
            for lv in levels:
                level_hist[int(lv)] += 1.0
            if done:
                break
        arrived = int(ctx["arrived_tasks_total"])
        completed = int(ctx["served_tasks_total"])
        dropped = int(ctx["dropped_tasks_total"])
        pending = int(ctx["queue_total"])
        weighted = float(ctx["weighted_completed"])
        au = np.asarray(ctx["arrived_user"], dtype=np.float64)
        du = np.asarray(ctx["dropped_user"], dtype=np.float64)
        cu = np.asarray(ctx["served_user"], dtype=np.float64)
        wu = np.asarray(ctx["weighted_user"], dtype=np.float64)
        safe = np.maximum(au, 1e-12)
        user_drop = np.where(au > 0, du / safe, 0.0)
        user_comp = np.where(au > 0, cu / safe, 0.0)
        user_wcomp = np.where(au > 0, wu / safe, 0.0)
        tot_lv = max(float(level_hist.sum()), 1.0)
        rows.append({
            "seed": int(i),
            "reward": float(total_r),
            "arrived_tasks": arrived,
            "completed_tasks": completed,
            "dropped_tasks": dropped,
            "pending_tasks_end": pending,
            "conservation_gap": int(arrived - completed - dropped - pending),
            "deadline_dropped_tasks": int(ctx["deadline_dropped_total"]),
            "overflow_dropped_tasks": int(ctx["overflow_dropped_total"]),
            "weighted_completed": weighted,
            "completion_rate": float(completed / max(arrived, 1)),
            "drop_ratio": float(dropped / max(arrived, 1)),
            "accuracy_weighted_completion_rate": float(weighted / max(arrived, 1)),
            "mean_accuracy_completed": float(weighted / max(completed, 1)),
            "worst_user_drop_ratio": float(np.max(user_drop)) if K else 0.0,
            "mean_user_drop_ratio": float(np.mean(user_drop)) if K else 0.0,
            "worst_user_completion_rate": float(np.min(user_comp)) if K else 0.0,
            "user_arrived_tasks": au.tolist(),
            "user_completed_tasks": cu.tolist(),
            "user_dropped_tasks": du.tolist(),
            "user_weighted_completed": wu.tolist(),
            "user_drop_ratio": user_drop.tolist(),
            "user_completion_rate": user_comp.tolist(),
            "user_weighted_completion_rate": user_wcomp.tolist(),
            "steps": int(n_steps),
            "feasible_steps": int(feasible_steps),
            "feasible_rate": float(feasible_steps / max(n_steps, 1)),
            "power_infeasible_steps": int(power_infeasible),
            "infeasible_serve_steps": int(infeasible_serve),
            "mean_queue_tasks": float(queue_sum / max(n_steps, 1)),
            "mean_accuracy": float(acc_sum / max(n_steps, 1)),
            "mean_rho": float(rho_sum / max(n_steps, 1)),
            "mean_level": float((level_hist * np.arange(N_RHO_LEVELS)).sum() / tot_lv),
            "level_fracs": [float(x) for x in (level_hist / tot_lv)],
            "mean_pcf": float(pcf_sum / max(n_steps, 1)),
            "mean_pc_action": float(pc_sum / max(n_steps, 1)),
            "accuracy_source": env.accuracy_source,
        })

    summary = summarize_episodes(rows)
    summary.update({
        "mean_completed_tasks_per_episode": float(np.mean([r["completed_tasks"] for r in rows])) if rows else 0.0,
        "mean_arrived_tasks_per_episode": float(np.mean([r["arrived_tasks"] for r in rows])) if rows else 0.0,
        "mean_dropped_tasks_per_episode": float(np.mean([r["dropped_tasks"] for r in rows])) if rows else 0.0,
        "mean_pending_tasks_end": float(np.mean([r["pending_tasks_end"] for r in rows])) if rows else 0.0,
        "mean_feasible_rate": float(np.mean([r["feasible_rate"] for r in rows])) if rows else 0.0,
        "frac_episodes_all_feasible": float(np.mean([r["feasible_rate"] >= 1.0 - 1e-12 for r in rows])) if rows else 0.0,
        "mean_worst_user_completion_rate": float(np.mean([r["worst_user_completion_rate"] for r in rows])) if rows else 0.0,
        "mean_queue_tasks": float(np.mean([r["mean_queue_tasks"] for r in rows])) if rows else 0.0,
        "mean_accuracy": float(np.mean([r["mean_accuracy"] for r in rows])) if rows else 0.0,
        "mean_rho": float(np.mean([r["mean_rho"] for r in rows])) if rows else 0.0,
        "mean_level": float(np.mean([r["mean_level"] for r in rows])) if rows else 0.0,
        "mean_pcf": float(np.mean([r["mean_pcf"] for r in rows])) if rows else 0.0,
        "mean_level_fracs": (
            np.mean(np.asarray([r["level_fracs"] for r in rows], dtype=float), axis=0).tolist() if rows else []
        ),
        "frac_episodes_worst_user_drop_le_1pct": float(
            np.mean([r["worst_user_drop_ratio"] <= 0.01 for r in rows])
        ) if rows else 0.0,
    })
    elapsed = time.time() - t0
    out_path = args.out or os.path.join(_DRL, "results", f"task_drl_eval_{tag}.json")
    report = {
        "eval": "task_drl",
        "tag": tag,
        "ckpt": ckpt_path,
        "ckpt_iter": ck_iter,
        "split": args.split,
        "seed_bases": {"env": seed_bases[0], "h": seed_bases[1], "arrival": seed_bases[2]},
        "seeds": seeds,
        "deterministic": deterministic,
        "policy": "TaskHybridPolicy: upper argmax/level-categorical, lower Gaussian mu/sample",
        "elapsed_s": round(elapsed, 3),
        "n_rho_levels": int(N_RHO_LEVELS),
        "accuracy_source": env.accuracy_source,
        "accuracy_meta": env.accuracy_meta,
        "dynamics": dict(cfg.get("dynamics", {}) or {}),
        "cell": dict(cfg.get("cell", {}) or {}),
        "summary": summary,
        "overrides": args.set,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.no_episodes:
        report["episodes"] = rows
    atomic_write_text(json.dumps(_clean_json(report), ensure_ascii=False, indent=1), out_path)
    print(
        f"[eval_task] {tag} iter={ck_iter} split={args.split} seeds={len(seeds)} "
        f"det={deterministic} accuracy={env.accuracy_source} ({elapsed:.2f}s)",
        flush=True,
    )
    print(
        f"[eval_task] reward={summary['mean_reward_per_episode']:.4f} "
        f"completed={summary['mean_completed_tasks_per_episode']:.2f}/ep "
        f"(pooled {summary['pooled_completion_rate']:.4f}) "
        f"weighted_completion={summary['pooled_accuracy_weighted_completion_rate']:.4f} "
        f"drop={summary['pooled_drop_ratio']:.4f} "
        f"worst_user_drop(mean/max)={summary['mean_worst_user_drop_ratio']:.4f}/{summary['max_worst_user_drop_ratio']:.4f} "
        f"feasible_rate={summary['mean_feasible_rate']:.4f} "
        f"rho={summary['mean_rho']:.3f} level={summary['mean_level']:.2f}",
        flush=True,
    )
    print(f"[eval_task] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
