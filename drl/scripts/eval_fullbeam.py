# -*- coding: utf-8 -*-
"""eval_fullbeam.py —— 完整复波束策略（无 SCA 推理）的静态 held-out 与动态独立评估。

静态：
  独立评估 seeds 3000-3023（与既有 DRL/SCA 评估同口径）与 holdout 4000-4023；
  逐 seed 直接 evaluate(h, W_policy, rho_policy) —— 推理不含任何 SCA 步骤。
  对照：E1（12 起点 SCA，results/expert_cache_*.json）、E1_single（单 MRT 起点）、
        E2（12 起点原始评估最优，专家缓存中的 E2）、DRL_raw（runs/main_v3 的评估行）。
  可选：--with-teacher 重算本实验的教师（canonical h 上 MRT/RZF rc=0.40 两起点 SCA 取优）；
        --with-refine 以策略 (rho,W) 为单起点跑一次 SCA lineage（只作初始化质量诊断）。
动态：
  独立动态评估 seeds（env 7000/h 2700000/arrival 3700000，24 episodes，与
  scripts/evaluate_dynamic.py 相同）；每个时隙用策略对当前 (g0,h) 输出 (rho,W)，
  经 DynamicURLLCEnv.step_ctx_w 执行；不跑动态 PPO、不做 SCA 精修。
  对照：results/dynamic_eval.json 中的既有基线（drl_dynamic 等）。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

SPEC_KW = dict(K=8, M=4, eta=0.6, kappa=0.5, s_bar=5.0e7, rho_c=0.25)
START_RC = 0.40


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def load_policy(ckpt_path):
    import torch

    from hdrl.common import CellSpec, build_params
    from hdrl.fullbeam_policy import FullBeamPolicy

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = CellSpec(**ck.get("spec", SPEC_KW))
    p = build_params(spec)
    model = FullBeamPolicy(spec, p, hidden=tuple(ck["hidden"]), param=ck["param"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, spec, p, ck


# ---------------------------------------------------------------------------
# 静态评估
# ---------------------------------------------------------------------------
def _teacher_one(task):
    """在 canonical h 上重算本实验教师（MRT/RZF rc=0.40 两起点 SCA 取可行最优）。"""
    from hdrl.common import CellSpec, build_params, eval_channel, evaluate
    from hdrl.expert import _lineage, starts_for
    from hdrl.fullbeam_policy import canonicalize_h
    from src.solver_common import PC_INITS

    seed, spec_kw = task
    spec = CellSpec(**spec_kw)
    p = build_params(spec)
    g0, h_raw, _ = eval_channel(int(seed), spec)
    h = canonicalize_h(h_raw)
    rho0 = np.full(int(spec.K), float(p.rho_min))
    starts = starts_for(g0, h, rho0, p, spec)
    i_mrt = list(PC_INITS).index(START_RC)
    i_rzf = len(PC_INITS) + list(PC_INITS).index(START_RC)
    rec = {"seed": int(seed)}
    best = None
    for name, si in (("mrt", i_mrt), ("rzf", i_rzf)):
        b, stop = _lineage(h, rho0, starts[si][1], p, spec)
        if b is None:
            rec[f"teacher_{name}"] = None
            rec[f"teacher_{name}_W"] = None
            rec[f"teacher_{name}_rho"] = None
            continue
        ev = evaluate(h, b["W"], b["rho"], p, spec)
        val = float(ev["sum_c_mbps"]) if ev["feasible"] else None
        rec[f"teacher_{name}"] = val
        rec[f"teacher_{name}_W"] = np.asarray(b["W"], dtype=np.complex128)
        rec[f"teacher_{name}_rho"] = np.asarray(b["rho"], dtype=float)
        if val is not None and (best is None or val > best[0]):
            best = (val, name)
    rec["teacher_best"] = None if best is None else best[0]
    rec["teacher_kind"] = None if best is None else best[1]
    return rec


def _refine_one(task):
    """以策略 (rho,W) 为单起点跑同款 lineage；返回精修值。"""
    from hdrl.common import CellSpec, build_params, eval_channel, evaluate
    from hdrl.expert import _lineage
    from hdrl.fullbeam_policy import canonicalize_h

    seed, rho, W, spec_kw = task
    spec = CellSpec(**spec_kw)
    p = build_params(spec)
    g0, h_raw, _ = eval_channel(int(seed), spec)
    h = canonicalize_h(h_raw)
    b, stop = _lineage(h, np.asarray(rho, dtype=float), np.asarray(W, dtype=complex), p, spec)
    if b is None:
        return {"seed": int(seed), "refine": None, "refine_stop": str(stop)}
    ev = evaluate(h, b["W"], b["rho"], p, spec)
    return {"seed": int(seed), "refine": float(ev["sum_c_mbps"]) if ev["feasible"] else None,
            "refine_stop": str(stop)}


def _mean_ci(vals, n_boot=2000, seed=42):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return {"mean": None, "ci": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    m = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "ci": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            "n": int(v.size)}


def _load_expert(seed_tag):
    path = os.path.join(_DRL, "results", f"expert_cache_K8M4eta0.6k0.5s50M_{seed_tag}.json")
    out = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                out[int(r["seed"])] = r
    return out


def _load_single(seed_tag):
    path = os.path.join(_DRL, "results", f"expert_cache_single_K8M4eta0.6k0.5s50M_{seed_tag}.json")
    out = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                out[int(r["seed"])] = r.get("E1_single")
    return out


def _load_drl(eval_json):
    out = {}
    path = os.path.join(_DRL, "results", eval_json)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for r in rep.get("rows", []):
            out[int(r["seed"])] = r
    return out


def eval_static(model, spec, p, seeds, tag, with_teacher=False, with_refine=False,
                workers=8, out_path=None):
    from hdrl.common import eval_channel, evaluate
    from hdrl.fullbeam_policy import policy_forward_np

    seed_tag = f"{seeds[0]}_{seeds[-1]}"
    expert = _load_expert(seed_tag)
    single = _load_single(seed_tag)
    eval_json = "eval_main_v3.json" if seeds[0] == 3000 else "eval_main_v3_holdout.json"
    drl = _load_drl(eval_json)
    rows = []
    t0 = time.time()
    for sd in seeds:
        g0, h_raw, _ = eval_channel(int(sd), spec)
        rho, W = policy_forward_np(model, g0, h_raw, spec)
        ev = evaluate(h_raw, W, rho, p, spec)
        pu = np.sum(np.abs(W) ** 2)
        row = {
            "seed": int(sd),
            "fullbeam": float(ev["sum_c_mbps"]),
            "fullbeam_feas": bool(ev["feasible"]),
            "power_ok": bool(ev["power_ok"]),
            "a_feasible": bool(ev["a_feasible"]),
            "c_min_ok": bool(ev["c_min_ok"]),
            "tx_power": float(ev["tx_power"]),
            "tx_power_over_Ptx": float(pu / max(float(ev["P_tx_max"]), 1e-30)),
            "pcf": float(ev["p_c"]) / max(float(ev["tx_power"]), 1e-30),
            "rho_mean": float(np.mean(rho)),
            "rho_min": float(np.min(rho)),
            "E1": None if sd not in expert else expert[sd].get("E1"),
            "E2": None if sd not in expert else expert[sd].get("E2"),
            "E1_single": single.get(int(sd)),
            "DRL_raw": None if int(sd) not in drl else drl[int(sd)].get("DRL_raw"),
            "DRL_raw_feas": None if int(sd) not in drl else drl[int(sd)].get("DRL_raw_feas"),
            "DRL_SCA": None if int(sd) not in drl else drl[int(sd)].get("DRL_SCA"),
        }
        rows.append(row)
    teacher_rows = {}
    if with_teacher:
        import multiprocessing as mp

        tasks = [(int(sd), SPEC_KW) for sd in seeds]
        with mp.Pool(workers) as pool:
            for rec in pool.imap_unordered(_teacher_one, tasks):
                teacher_rows[int(rec["seed"])] = rec
        for row in rows:
            rec = teacher_rows.get(row["seed"], {})
            row["teacher_best"] = rec.get("teacher_best")
            row["teacher_kind"] = rec.get("teacher_kind")
            row["teacher_mrt"] = rec.get("teacher_mrt")
            row["teacher_rzf"] = rec.get("teacher_rzf")
    if with_refine:
        import multiprocessing as mp

        from hdrl.fullbeam_policy import policy_forward_np

        tasks = []
        for sd in seeds:
            g0, h_raw, _ = eval_channel(int(sd), spec)
            rho, W = policy_forward_np(model, g0, h_raw, spec)
            tasks.append((int(sd), rho, W, SPEC_KW))
        refine_rows = {}
        with mp.Pool(workers) as pool:
            for rec in pool.imap_unordered(_refine_one, tasks):
                refine_rows[int(rec["seed"])] = rec
        for row in rows:
            rec = refine_rows.get(row["seed"], {})
            row["fullbeam_sca_refine"] = rec.get("refine")
            row["fullbeam_sca_refine_stop"] = rec.get("refine_stop")

    def _series(key):
        return [r[key] for r in rows if r.get(key) is not None]

    def _paired(a, b):
        return [r[a] / r[b] for r in rows if r.get(a) is not None and r.get(b) is not None and r[b]]

    stats = {k: _mean_ci(_series(k)) for k in
             ("fullbeam", "E1", "E2", "E1_single", "DRL_raw", "DRL_SCA",
              "teacher_best", "fullbeam_sca_refine")}
    ratios = {
        "fullbeam_over_E1": _mean_ci(_paired("fullbeam", "E1")),
        "fullbeam_over_E2": _mean_ci(_paired("fullbeam", "E2")),
        "fullbeam_over_E1_single": _mean_ci(_paired("fullbeam", "E1_single")),
        "fullbeam_over_teacher_best": _mean_ci(_paired("fullbeam", "teacher_best")),
        "DRL_raw_over_E1": _mean_ci(_paired("DRL_raw", "E1")),
        "DRL_raw_over_E2": _mean_ci(_paired("DRL_raw", "E2")),
        "fullbeam_sca_refine_over_E1": _mean_ci(_paired("fullbeam_sca_refine", "E1")),
        "teacher_best_over_E1": _mean_ci(_paired("teacher_best", "E1")),
    }
    feas = {
        "fullbeam": float(np.mean([r["fullbeam_feas"] for r in rows])),
        "DRL_raw": float(np.mean([bool(r["DRL_raw_feas"]) for r in rows if r["DRL_raw_feas"] is not None]))
        if any(r["DRL_raw_feas"] is not None for r in rows) else None,
        "E1": float(np.mean([r["E1"] is not None for r in rows])),
        "E2": float(np.mean([r["E2"] is not None for r in rows])),
        "fullbeam_sca_refine": float(np.mean([r.get("fullbeam_sca_refine") is not None for r in rows]))
        if with_refine else None,
    }
    report = {
        "tag": tag, "seeds": [int(seeds[0]), int(seeds[-1])], "n_seeds": len(rows),
        "elapsed_s": round(time.time() - t0, 1), "stats": stats, "ratios": ratios,
        "feas_rate": feas, "rows": rows,
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n===== static eval {tag} seeds {seeds[0]}..{seeds[-1]} =====")
    for k in ("fullbeam", "teacher_best", "E1", "E1_single", "E2", "DRL_raw",
              "fullbeam_sca_refine"):
        s = stats[k]
        if s["mean"] is None:
            print(f"{k:20s} mean=None (n=0)")
        else:
            print(f"{k:20s} mean={s['mean']:7.1f} CI95=[{s['ci'][0]:.1f},{s['ci'][1]:.1f}] n={s['n']}")
    for k, v in ratios.items():
        if v["mean"] is not None:
            print(f"{k:30s} mean={v['mean']:.4f} CI95=[{v['ci'][0]:.4f},{v['ci'][1]:.4f}] n={v['n']}")
    print(f"feas_rate: {feas}")
    return report


# ---------------------------------------------------------------------------
# 动态评估
# ---------------------------------------------------------------------------
def eval_dynamic(model, spec, n_episodes=24, out_path=None, tag="fullbeam"):
    import yaml

    from hdrl.dynamic_env import DynamicConfig, DynamicURLLCEnv
    from hdrl.fullbeam_policy import policy_forward_np

    with open(os.path.join(_DRL, "configs", "drl_urllc_dynamic.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dyn = DynamicConfig(**cfg.get("dynamics", {}))
    env = DynamicURLLCEnv(
        spec, dyn, speed_kmh=float(cfg["train"]["speed_kmh"]),
        env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000,
        obs_mode=str(cfg["train"].get("obs_mode", "v1")),
        beam_residual_scale=float(cfg["train"].get("beam_residual_scale", 0.0)),
    )
    rows = []
    t0 = time.time()
    for i in range(int(n_episodes)):
        ctx = env.make_episode(i)
        total_r = 0.0
        served = dropped = arrived = 0.0
        feas = 0
        n = 0
        while True:
            rho, W = policy_forward_np(model, ctx["g0"], ctx["h"], spec)
            r, info, ctx, done = env.step_ctx_w(ctx, rho, W)
            total_r += float(r)
            served += float(info["served_mbit"])
            dropped += float(info["dropped_mbit"])
            arrived += float(info["arrived_mbit"])
            feas += int(bool(info["feasible"]))
            n += 1
            if done:
                break
        T, slot_s = int(env.dyn.T), float(env.dyn.slot_s)
        rows.append({
            "episode": i, "reward": total_r, "steps": n,
            "served_mbps": served / (T * slot_s), "dropped_mbps": dropped / (T * slot_s),
            "arrived_mbps": arrived / (T * slot_s),
            "drop_ratio": dropped / max(arrived, 1e-12),
            "feasible_rate": feas / max(n, 1),
            "dropped_mbit": dropped, "served_mbit": served,
        })
    served = np.array([r["served_mbps"] for r in rows])
    drop = np.array([r["drop_ratio"] for r in rows])
    reward = np.array([r["reward"] for r in rows])

    def _summ(rs):
        s = np.array([r["served_mbps"] for r in rs]); d = np.array([r["drop_ratio"] for r in rs])
        rr = np.array([r["reward"] for r in rs]); f = np.array([r["feasible_rate"] for r in rs])
        return {
            "reward_mean": float(rr.mean()),
            "served_mbps_mean": float(s.mean()),
            "served_mbps_std": float(s.std(ddof=1)) if len(rs) > 1 else 0.0,
            "dropped_mbps_mean": float(np.mean([r["dropped_mbps"] for r in rs])),
            "drop_ratio_mean": float(d.mean()),
            "drop_ratio_std": float(d.std(ddof=1)) if len(rs) > 1 else 0.0,
            "episodes_le_1pct": int(np.sum(d <= 0.01)),
            "feasible_rate": float(f.mean()),
            "n_episodes": len(rs),
            "offered_mbps_mean": float(np.mean([r["arrived_mbps"] for r in rs])),
        }

    summary = _summ(rows)
    subset = _summ(rows[:4]) if len(rows) >= 4 else None
    baselines = {}
    bpath = os.path.join(_DRL, "results", "dynamic_eval.json")
    if os.path.exists(bpath):
        with open(bpath, "r", encoding="utf-8") as f:
            baselines = json.load(f).get("policies", {})
    report = {
        "tag": tag, "n_episodes": int(n_episodes), "elapsed_s": round(time.time() - t0, 1),
        "summary": summary, "summary_first4": subset, "rows": rows,
        "baselines_dynamic_eval": baselines,
        "config": {"env_seed_base": 7000, "h_seed_base": 2700000, "arrival_seed_base": 3700000,
                   "dynamics": dyn.__dict__},
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n===== dynamic eval {tag} n={n_episodes} =====")
    for k in ("served_mbps_mean", "dropped_mbps_mean", "drop_ratio_mean", "episodes_le_1pct",
              "feasible_rate", "reward_mean"):
        print(f"{k:22s} {summary[k]}")
    if subset is not None:
        print(f"first4: served={subset['served_mbps_mean']:.1f} drop_ratio={subset['drop_ratio_mean']:.4f} "
              f"reward={subset['reward_mean']:.2f}")
    for k, v in baselines.items():
        if isinstance(v, dict) and "served_mbps_mean" in v:
            print(f"baseline {k:30s} served={v['served_mbps_mean']:7.1f} drop_ratio={v.get('drop_ratio_mean', float('nan')):.4f} n={v.get('n_episodes')}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(_DRL, "runs", "fullbeam_mlp_share", "ckpt_best.pt"))
    ap.add_argument("--tag", default="fullbeam")
    ap.add_argument("--seeds", default="3000-3023")
    ap.add_argument("--out-dir", default=os.path.join(_DRL, "results"))
    ap.add_argument("--with-teacher", action="store_true", default=True)
    ap.add_argument("--no-teacher", dest="with_teacher", action="store_false")
    ap.add_argument("--with-refine", action="store_true", default=False)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--no-dynamic", action="store_true")
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    model, spec, p, ck = load_policy(args.ckpt)
    print(f"[eval] ckpt={args.ckpt} param={ck.get('param')} hidden={ck.get('hidden')} phase={ck.get('phase')}", flush=True)
    seeds = parse_seeds(args.seeds)
    if not args.no_static:
        out = os.path.join(args.out_dir, f"fullbeam_static_{args.tag}.json")
        eval_static(model, spec, p, seeds, args.tag, with_teacher=args.with_teacher,
                    with_refine=args.with_refine, workers=args.workers, out_path=out)
    if not args.no_dynamic:
        out = os.path.join(args.out_dir, f"fullbeam_dynamic_{args.tag}.json")
        eval_dynamic(model, spec, args.n_episodes, out_path=out, tag=args.tag)


if __name__ == "__main__":
    main()
