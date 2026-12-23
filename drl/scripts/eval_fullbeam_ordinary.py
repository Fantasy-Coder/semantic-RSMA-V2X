# -*- coding: utf-8 -*-
"""eval_fullbeam_ordinary.py —— 普通 PSCom-RSMA (kappa=0) 完整复波束策略的静态 held-out 与动态独立评估。

静态：
  独立评估 seeds 3000-3023（与既有 DRL/SCA 评估同口径）；逐 seed 直接
  evaluate(h, W_policy, rho_policy, p, spec) —— 推理不含任何 SCA 步骤。
  对照：E1（12 起点多起点 SCA 专家）/ E2（12 起点原始评估最优）读取
        results/ordinary_capacity.json（若缺则回退到 expert_cache_{cell_tag}_*.json）；
        教师（本实验 2 起点 MRT/RZF@rc=.40 lineage，取优）：--with-teacher 重算并缓存；
        DRL_raw（旧 MRT/RZF 子空间策略，参考量级 ~400 Mbps）作为外部文字参考，非本脚本计算。
  可选：--with-refine 以策略 (rho,W) 为单起点跑一次 SCA lineage（只作初始化质量诊断）。
动态（可选，--no-dynamic 关闭）：
  独立动态评估 seeds（env 7000/h 2700000/arrival 3700000，24 episodes，与
  scripts/evaluate_dynamic.py 相同）；每个时隙用策略对当前 (g0,h) 输出 (rho,W)，
  经 DynamicURLLCEnv.step_ctx_w 执行；不跑动态 PPO、不做 SCA 精修。
  配置默认 configs/drl_urllc_ordinary_hi.yaml (kappa=0, T=20, slot 0.5ms)。

产物仅写 results/ordinary_fullbeam_*。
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

SPEC_KW = dict(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5.0e7, rho_c=0.25)
CELL_TAG = "K8M4eta0.6k0s50M"
START_RC = 0.40
DRL_RAW_REF_MBPS = 400.0  # 旧 MRT/RZF 子空间 DRL_raw 的量级（来自既有 kappa=.5/0.25 报告）


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def load_policy(ckpt_path):
    import torch

    from hdrl.common import CellSpec, build_params
    from hdrl.fullbeam_policy_ordinary import FullBeamPolicyOrdinary

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = CellSpec(**ck.get("spec", SPEC_KW))
    p = build_params(spec)
    model = FullBeamPolicyOrdinary(
        spec, p, hidden=tuple(ck.get("hidden", [64, 64])),
        param=ck.get("param", "share"), arch=ck.get("arch", "mlp"),
        topk=int(ck.get("topk", 4)), pc_min=float(ck.get("pc_min", 0.05)),
        pc_max=float(ck.get("pc_max", 0.60)),
    )
    # strict=False: equiv_v1 checkpoints predate the unused topk head_pc buffers
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    return model, spec, p, ck


# ---------------------------------------------------------------------------
# 参考口径
# ---------------------------------------------------------------------------
def _load_capacity():
    """读取 κ=0 多起点专家缓存 (E1/E2)：优先 results/ordinary_capacity.json。"""
    out = {}
    p1 = os.path.join(_DRL, "results", "ordinary_capacity.json")
    if os.path.exists(p1):
        with open(p1, "r", encoding="utf-8") as f:
            d = json.load(f)
        for r in d.get("records", d.get("per_seed", [])):
            out[int(r["seed"])] = {"E1": r.get("E1"), "E2": r.get("E2"),
                                   "E1_kind": r.get("E1_kind")}
        if out:
            return out, "results/ordinary_capacity.json"
    p2 = os.path.join(_DRL, "results", f"expert_cache_{CELL_TAG}_3000_3023.json")
    if os.path.exists(p2):
        with open(p2, "r", encoding="utf-8") as f:
            for r in json.load(f):
                out[int(r["seed"])] = {"E1": r.get("E1"), "E2": r.get("E2"), "E1_kind": r.get("E1_kind")}
        return out, p2
    return out, None


def _teacher_one(task):
    """在 canonical h 上重算本实验教师（MRT/RZF rc=0.40 两起点 SCA 取可行最优）。"""
    from hdrl.common import CellSpec, build_params, eval_channel, evaluate
    from hdrl.expert import _lineage, starts_for
    from hdrl.fullbeam_policy_ordinary import canonicalize_h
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
            continue
        ev = evaluate(h, b["W"], b["rho"], p, spec)
        val = float(ev["sum_c_mbps"]) if ev["feasible"] else None
        rec[f"teacher_{name}"] = val
        if val is not None and (best is None or val > best[0]):
            best = (val, name)
    rec["teacher_best"] = None if best is None else best[0]
    rec["teacher_kind"] = None if best is None else best[1]
    return rec


def _refine_one(task):
    """以策略 (rho,W) 为单起点跑同款 lineage；返回精修值（只作初始化质量诊断）。"""
    from hdrl.common import CellSpec, build_params, eval_channel, evaluate
    from hdrl.expert import _lineage
    from hdrl.fullbeam_policy_ordinary import canonicalize_h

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


# ---------------------------------------------------------------------------
# 静态评估
# ---------------------------------------------------------------------------
def eval_static(model, spec, p, seeds, tag, with_teacher=True, with_refine=False,
                workers=10, out_path=None):
    import multiprocessing as mp

    from hdrl.common import eval_channel, evaluate
    from hdrl.fullbeam_policy_ordinary import policy_forward_np

    expert, expert_src = _load_capacity()
    rows = []
    t0 = time.time()
    for sd in seeds:
        g0, h_raw, _ = eval_channel(int(sd), spec)
        rho, W = policy_forward_np(model, g0, h_raw, spec)
        ev = evaluate(h_raw, W, rho, p, spec)
        pu = float(np.sum(np.abs(W) ** 2))
        ref = expert.get(int(sd), {})
        row = {
            "seed": int(sd),
            "fullbeam": float(ev["sum_c_mbps"]),
            "fullbeam_feas": bool(ev["feasible"]),
            "power_ok": bool(ev["power_ok"]),
            "a_feasible": bool(ev["a_feasible"]),
            "c_min_ok": bool(ev["c_min_ok"]),
            "tx_power": float(ev["tx_power"]),
            "P_tx_max": float(ev["P_tx_max"]),
            "tx_power_over_Ptx": float(pu / max(float(ev["P_tx_max"]), 1e-30)),
            "pcf": float(ev["p_c"]) / max(float(ev["tx_power"]), 1e-30),
            "rho_mean": float(np.mean(rho)),
            "rho_min": float(np.min(rho)),
            "rho_max": float(np.max(rho)),
            "r0c_mbps": float(ev["r_0c"]) / 1e6,
            "sum_a_lo_mbps": float(ev["sum_a_lo"]) / 1e6,
            "a_slack_mbps": float(ev["a_slack"]) / 1e6,
            "n_active_priv": int(np.sum(np.asarray(ev["p_k"]) > 0.02)),
            "E1": ref.get("E1"), "E2": ref.get("E2"), "E1_kind": ref.get("E1_kind"),
        }
        rows.append(row)

    teacher_rows = {}
    if with_teacher:
        cache_path = os.path.join(_DRL, "results", "ordinary_fullbeam_teacher_2start.json")
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = {int(r["seed"]): r for r in json.load(f)}
        else:
            cached = {}
        missing = [int(sd) for sd in seeds if int(sd) not in cached]
        if missing:
            tasks = [(int(sd), SPEC_KW) for sd in missing]
            with mp.Pool(workers) as pool:
                for rec in pool.imap_unordered(_teacher_one, tasks):
                    cached[int(rec["seed"])] = rec
            # 缓存全部已算的 seeds（按 seed 排序）
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump([cached[k] for k in sorted(cached)], f, ensure_ascii=False, indent=1)
        teacher_rows = {int(sd): cached[int(sd)] for sd in seeds if int(sd) in cached}
        for row in rows:
            rec = teacher_rows.get(row["seed"], {})
            row["teacher_best"] = rec.get("teacher_best")
            row["teacher_kind"] = rec.get("teacher_kind")
            row["teacher_mrt"] = rec.get("teacher_mrt")
            row["teacher_rzf"] = rec.get("teacher_rzf")

    if with_refine:
        from hdrl.fullbeam_policy_ordinary import policy_forward_np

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
             ("fullbeam", "E1", "E2", "teacher_best", "fullbeam_sca_refine")}
    ratios = {
        "fullbeam_over_E1": _mean_ci(_paired("fullbeam", "E1")),
        "fullbeam_over_E2": _mean_ci(_paired("fullbeam", "E2")),
        "fullbeam_over_teacher_best": _mean_ci(_paired("fullbeam", "teacher_best")),
        "teacher_best_over_E1": _mean_ci(_paired("teacher_best", "E1")),
    }
    if with_refine:
        ratios["fullbeam_sca_refine_over_E1"] = _mean_ci(_paired("fullbeam_sca_refine", "E1"))
    feas = {
        "fullbeam": float(np.mean([r["fullbeam_feas"] for r in rows])),
        "fullbeam_power_ok": float(np.mean([r["power_ok"] for r in rows])),
        "fullbeam_a_feasible": float(np.mean([r["a_feasible"] for r in rows])),
        "fullbeam_c_min_ok": float(np.mean([r["c_min_ok"] for r in rows])),
        "E1": float(np.mean([r["E1"] is not None for r in rows])) if any(r["E1"] is not None for r in rows) else None,
        "E2": float(np.mean([r["E2"] is not None for r in rows])) if any(r["E2"] is not None for r in rows) else None,
        "teacher_best": float(np.mean([r.get("teacher_best") is not None for r in rows])) if with_teacher else None,
    }
    report = {
        "tag": tag, "spec": SPEC_KW, "cell_tag": CELL_TAG,
        "seeds": [int(seeds[0]), int(seeds[-1])], "n_seeds": len(rows),
        "elapsed_s": round(time.time() - t0, 1), "stats": stats, "ratios": ratios,
        "feas_rate": feas, "rows": rows,
        "reference_source": {"E1_E2": expert_src,
                             "teacher": "hdrl.expert._lineage, MRT/RZF@rc=0.40, rho0=0.25, best feasible of 2"},
        "external_refs": {"DRL_raw_legacy_subspace_mbps_approx": DRL_RAW_REF_MBPS,
                          "note": "DRL_raw 是旧 MRT/RZF 子空间策略的量级参考（~400 Mbps），本脚本不重算它；E1/E2/teacher 为同一 kappa=0 评估器下重算/读取。"},
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n===== static eval {tag} (kappa=0) seeds {seeds[0]}..{seeds[-1]} =====", flush=True)
    for k in ("fullbeam", "teacher_best", "E1", "E2", "fullbeam_sca_refine"):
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
def eval_dynamic(model, spec, n_episodes=24, out_path=None, tag="ordinary_fullbeam",
                 cfg_path=None, env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000):
    import yaml

    from hdrl.dynamic_env import DynamicConfig, DynamicURLLCEnv
    from hdrl.fullbeam_policy_ordinary import policy_forward_np

    cfg_path = cfg_path or os.path.join(_DRL, "configs", "drl_urllc_ordinary_hi.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dyn = DynamicConfig(**cfg.get("dynamics", {}))
    env = DynamicURLLCEnv(
        spec, dyn, speed_kmh=float(cfg["train"]["speed_kmh"]),
        env_seed_base=int(env_seed_base), h_seed_base=int(h_seed_base),
        arrival_seed_base=int(arrival_seed_base),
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

    def _summ(rs):
        s = np.array([r["served_mbps"] for r in rs]); d = np.array([r["drop_ratio"] for r in rs])
        rr = np.array([r["reward"] for r in rs]); fv = np.array([r["feasible_rate"] for r in rs])
        return {
            "reward_mean": float(rr.mean()),
            "served_mbps_mean": float(s.mean()),
            "served_mbps_std": float(s.std(ddof=1)) if len(rs) > 1 else 0.0,
            "dropped_mbps_mean": float(np.mean([r["dropped_mbps"] for r in rs])),
            "drop_ratio_mean": float(d.mean()),
            "drop_ratio_std": float(d.std(ddof=1)) if len(rs) > 1 else 0.0,
            "episodes_le_1pct": int(np.sum(d <= 0.01)),
            "feasible_rate": float(fv.mean()),
            "n_episodes": len(rs),
            "offered_mbps_mean": float(np.mean([r["arrived_mbps"] for r in rs])),
        }

    summary = _summ(rows)
    subset = _summ(rows[:4]) if len(rows) >= 4 else None
    probe = {}
    bpath = os.path.join(_DRL, "results", "ordinary_hi_probe.json")
    if os.path.exists(bpath):
        with open(bpath, "r", encoding="utf-8") as f:
            pb = json.load(f)
        for k, v in pb.get("policies", {}).items():
            if isinstance(v, dict):
                probe[k] = {kk: v.get(kk) for kk in ("n_episodes", "served_mbps_mean", "drop_ratio_mean",
                                                      "reward_mean", "feasible_rate")}
    report = {
        "tag": tag, "n_episodes": int(n_episodes), "elapsed_s": round(time.time() - t0, 1),
        "summary": summary, "summary_first4": subset, "rows": rows,
        "baselines_ordinary_hi_probe_1ep": probe,
        "config": {"cfg_path": cfg_path, "env_seed_base": int(env_seed_base),
                   "h_seed_base": int(h_seed_base), "arrival_seed_base": int(arrival_seed_base),
                   "dynamics": dyn.__dict__},
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n===== dynamic eval {tag} n={n_episodes} =====", flush=True)
    for k in ("served_mbps_mean", "dropped_mbps_mean", "drop_ratio_mean", "episodes_le_1pct",
              "feasible_rate", "reward_mean"):
        print(f"{k:22s} {summary[k]}")
    if subset is not None:
        print(f"first4: served={subset['served_mbps_mean']:.1f} drop_ratio={subset['drop_ratio_mean']:.4f} "
              f"reward={subset['reward_mean']:.2f}")
    for k, v in probe.items():
        print(f"probe baseline {k:30s} served={v.get('served_mbps_mean')} drop={v.get('drop_ratio_mean')} n={v.get('n_episodes')}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(_DRL, "runs", "ordinary_fullbeam_equiv_v1", "ckpt_best.pt"))
    ap.add_argument("--tag", default="equiv_v1")
    ap.add_argument("--seeds", default="3000-3023")
    ap.add_argument("--out-dir", default=os.path.join(_DRL, "results"))
    ap.add_argument("--with-teacher", action="store_true", default=True)
    ap.add_argument("--no-teacher", dest="with_teacher", action="store_false")
    ap.add_argument("--with-refine", action="store_true", default=False)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--no-dynamic", action="store_true")
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_urllc_ordinary_hi.yaml"))
    args = ap.parse_args()
    model, spec, p, ck = load_policy(args.ckpt)
    print(f"[eval] ckpt={args.ckpt} arch={ck.get('arch')} param={ck.get('param')} "
          f"hidden={ck.get('hidden')} phase={ck.get('phase')} kappa={spec.kappa}", flush=True)
    seeds = parse_seeds(args.seeds)
    static_rep = None
    dynamic_rep = None
    if not args.no_static:
        out = os.path.join(args.out_dir, f"ordinary_fullbeam_static_{args.tag}.json")
        static_rep = eval_static(model, spec, p, seeds, args.tag, with_teacher=args.with_teacher,
                                 with_refine=args.with_refine, workers=args.workers, out_path=out)
    if not args.no_dynamic:
        out = os.path.join(args.out_dir, f"ordinary_fullbeam_dynamic_{args.tag}.json")
        dynamic_rep = eval_dynamic(model, spec, args.n_episodes, out_path=out, tag=args.tag,
                                   cfg_path=args.cfg)

    # 汇总报告（含训练信息）
    run_dir = os.path.dirname(os.path.abspath(args.ckpt))
    training = {}
    log_path = os.path.join(run_dir, "train_log.json")
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            tlog = json.load(f)
        training = {
            "run_dir": run_dir,
            "n_params": tlog.get("n_params"),
            "args": tlog.get("args"),
            "final": tlog.get("final"),
            "elapsed_s": tlog.get("elapsed_s"),
            "elapsed_sup_s": tlog.get("elapsed_sup_s"),
            "elapsed_ft_s": tlog.get("elapsed_ft_s"),
            "best_sup": tlog["sup"][-1] if tlog.get("sup") else None,
            "n_sup_points": len(tlog.get("sup", [])),
            "n_ft_points": len(tlog.get("ft", [])),
        }
    final = {"tag": args.tag, "ckpt": os.path.abspath(args.ckpt), "spec": SPEC_KW,
             "ckpt_meta": {"arch": ck.get("arch"), "param": ck.get("param"), "hidden": ck.get("hidden"),
                           "phase": ck.get("phase"), "best_epoch": ck.get("best_epoch"),
                           "n_params": ck.get("n_params"), "val": ck.get("val")},
             "training": training, "external_refs": {
                 "DRL_raw_legacy_subspace_mbps_approx": DRL_RAW_REF_MBPS,
                 "E1_reference": "results/ordinary_capacity.json (12-start multi-start SCA, kappa=0, seeds 3000-3023)"},
             }
    if static_rep is not None:
        final["static"] = {k: static_rep[k] for k in ("seeds", "n_seeds", "stats", "ratios", "feas_rate", "elapsed_s", "rows")}
    if dynamic_rep is not None:
        final["dynamic"] = {k: dynamic_rep[k] for k in ("n_episodes", "summary", "summary_first4", "elapsed_s", "rows")}
    rp = os.path.join(args.out_dir, f"ordinary_fullbeam_report_{args.tag}.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    print(f"[eval] combined report -> {rp}", flush=True)


if __name__ == "__main__":
    main()
