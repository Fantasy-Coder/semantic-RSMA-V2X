# -*- coding: utf-8 -*-
"""train_ordinary_static_eval.py —— κ=0 静态 DRL 策略评估（raw 为主，SCA 仅诊断）。

口径：
  · 与 E1/E2 完全同 seed（默认 3000-3023）、同信道（hdrl.common.eval_channel）、
    同评估器（evaluate_rsma_b，κ=0 时退化为 evaluate_rsma）；
  · DRL_raw：策略确定性前向（直接输出动作，不经 SCA），
      rho = upper_transform(mu_upper), (p_c,beta,alpha,mix) = lower_transform(mu_lower)；
    sum_c_mbps / feasible / pcf / rho_mean 取 AutonomousEnv.step_ctx 的评估结果；
  · E1 / E2 读取 results/ordinary_capacity.json（ordinary-calibrate 生成）；
  · DRL+SCA（可选 --refine）：以 DRL 的 (rho, W) 为单起点跑同款 lineage，仅作诊断。

用法（在 drl/ 下）：
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_static_eval.py ^
      --cfg configs\\drl_ordinary_static.yaml ^
      --ckpt ordinary_static_warm=runs\\ordinary_static_warm\\ckpt_best.pt ^
      --out results\\ordinary_static_eval.json --refine
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (_DRL, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from hdrl.common import CellSpec, build_params, eval_channel  # noqa: E402
from hdrl.env import lower_transform, upper_transform  # noqa: E402
from hdrl.agents import build_policy  # noqa: E402
from hdrl.ppo import batch_act  # noqa: E402
from hdrl.expert import drl_refine, expert_multistart  # noqa: E402
from train_ordinary_static import OrdinaryStaticEnv  # noqa: E402


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _mean_ci(vals, n_boot=2000, seed=42):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    m = v[idx].mean(axis=1)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
        "n": int(v.size),
    }


def load_reference(capacity_path, spec, seeds):
    """读取 ordinary_capacity.json 中的 E1/E2；缺失时现场算 E1 并缓存。"""
    need = list(map(int, seeds))
    if os.path.exists(capacity_path):
        with open(capacity_path, "r", encoding="utf-8") as f:
            cap = json.load(f)
        cap_spec = CellSpec(**cap["spec"])
        recs = cap.get("per_seed") or cap.get("records") or []
        by = {int(r["seed"]): r for r in recs}
        if cap_spec == spec and all(s in by for s in need):
            return (
                {s: by[s].get("E1") for s in need},
                {s: by[s].get("E2") for s in need},
                capacity_path,
            )
        print(
            f"[eval] {capacity_path} 的 spec/seeds 不匹配（cap_spec={cap_spec.tag}），"
            "改为现场计算 E1",
            flush=True,
        )
    cache_path = os.path.join(_DRL, "results", "ordinary_static_eval_e1_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            recs = json.load(f)
        by = {int(r["seed"]): r for r in recs}
        if all(s in by for s in need):
            return (
                {s: by[s].get("E1") for s in need},
                {s: by[s].get("E2") for s in need},
                cache_path,
            )
    p = build_params(spec)
    recs = []
    for i, sd in enumerate(need):
        g0, h, _ = eval_channel(sd, spec)
        e1 = expert_multistart(g0, h, p, spec)
        recs.append(
            {"seed": sd, "E1": None if e1 is None else float(e1["value"]), "E2": None}
        )
        print(
            f"[eval] compute E1 {i + 1}/{len(need)} seed={sd} "
            f"E1={recs[-1]['E1']}",
            flush=True,
        )
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=1)
    return (
        {r["seed"]: r["E1"] for r in recs},
        {r["seed"]: r["E2"] for r in recs},
        cache_path,
    )


def eval_one(ckpt_path, seeds, reward_cfg=None, do_refine=False):
    """确定性策略在 seeds 上的 raw 评估（+可选 DRL-init SCA 诊断）。"""
    ck = torch.load(ckpt_path, map_location="cpu")
    spec = CellSpec(**ck["spec"])
    if float(spec.kappa) != 0.0:
        raise SystemExit(f"ckpt {ckpt_path} spec.kappa={spec.kappa} != 0")
    cfg_ck = ck.get("cfg") or {}
    tcfg = cfg_ck.get("train", {})
    pcfg = cfg_ck.get("ppo", {})
    env = OrdinaryStaticEnv(
        spec,
        reward_cfg=reward_cfg or cfg_ck.get("reward"),
        obs_mode=str(tcfg.get("obs_mode", "v1")),
        beam_residual_scale=float(tcfg.get("beam_residual_scale", 0.0)),
    )
    model = build_policy(env.state_dim, spec.K, pcfg, lower_dim=env.lower_dim)
    model.load_state_dict(ck["model"])
    model.eval()
    p = build_params(spec)
    rows = []
    t0 = time.time()
    for i, sd in enumerate(seeds):
        g0, h, _ = eval_channel(int(sd), spec)
        ctx = env.ctx_from_channel(g0, h)
        rho, u_raw, rho_raw = batch_act(model, env, [ctx], deterministic=True)
        p_c, beta, alpha, mix, residual = lower_transform(
            u_raw[0], spec.K, env.M, env.beam_residual_scale
        )
        r, info = env.step_ctx(ctx, rho[0], p_c, beta, alpha, mix, residual)
        ev = info["ev"]
        rho_vec = np.asarray(rho[0], dtype=float)
        row = {
            "seed": int(sd),
            "DRL_raw": float(info["sum_c_mbps"]),
            "DRL_raw_feas": bool(info["feasible"]),
            "DRL_raw_reward": float(r),
            "pcf": float(info["pcf"]),
            "rho_mean": float(info["rho_mean"]),
            "rho_vec": [round(float(x), 4) for x in rho_vec],
            "rho_at_min_frac": float(np.mean(rho_vec <= 0.25 + 1e-6)),
            "p_c": float(p_c),
            "beta_max": float(np.max(beta)),
            "beta_entropy": float(-np.sum(beta * np.log(np.maximum(beta, 1e-12)))),
            "alpha_max": float(np.max(alpha)),
            "mix_mean": float(np.mean(mix)),
            "beta": [round(float(x), 4) for x in beta],
            "alpha": [round(float(x), 4) for x in alpha],
            "mix": [round(float(x), 4) for x in mix],
            "P_comp_w": float(info["P_comp_w"]),
            "tx_power_w": float(info["tx_power_w"]),
            "a_feasible": bool(ev.get("a_feasible", True)),
            "c_min_ok": bool(ev.get("c_min_ok", True)),
            "power_ok": bool(ev.get("power_ok", True)),
            "a_violation_mbps": float(ev.get("a_violation", 0.0)) / 1e6,
            "r_0c_mbps": float(ev.get("r_0c", 0.0)) / 1e6,
            "sum_rp_mbps": float(np.sum(ev.get("r_p", np.zeros(1)))) / 1e6,
            "DRL_SCA": None,
            "DRL_SCA_feas": None,
        }
        if do_refine:
            t1 = time.time()
            b = drl_refine(h, rho[0], info["W"], p, spec)
            row["DRL_SCA"] = None if b is None else float(b["value"])
            row["DRL_SCA_feas"] = b is not None
            row["DRL_SCA_elapsed_s"] = round(time.time() - t1, 2)
        rows.append(row)
        print(
            f"[eval {i + 1}/{len(seeds)}] seed={sd} raw={row['DRL_raw']:.1f} "
            f"feas={row['DRL_raw_feas']} pcf={row['pcf']:.4f} "
            f"rho={row['rho_mean']:.4f} beta_max={row['beta_max']:.3f} "
            f"mix={row['mix_mean']:.3f} "
            f"ref={row['DRL_SCA']}",
            flush=True,
        )
    meta = {
        "ckpt": ckpt_path,
        "iter": int(ck.get("iter", -1)),
        "best_iter": ck.get("best_iter"),
        "best_val": ck.get("best_val"),
        "spec": spec.__dict__,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return meta, rows


def summarize(rows, E1, E2, do_refine=False):
    feas = [r for r in rows if r["DRL_raw_feas"]]
    raw_all = [r["DRL_raw"] for r in rows]
    raw_feas = [r["DRL_raw"] for r in rows if r["DRL_raw_feas"]]
    e1 = [E1[int(r["seed"])] for r in rows if E1.get(int(r["seed"])) is not None]
    e2 = [E2[int(r["seed"])] for r in rows if E2.get(int(r["seed"])) is not None]
    ratios_feas = [
        r["DRL_raw"] / E1[int(r["seed"])]
        for r in rows
        if r["DRL_raw_feas"] and E1.get(int(r["seed"])) is not None
    ]
    ratios_all_zero_fill = [
        (r["DRL_raw"] if r["DRL_raw_feas"] else 0.0) / E1[int(r["seed"])]
        for r in rows
        if E1.get(int(r["seed"])) is not None
    ]
    ratios_e2 = [
        r["DRL_raw"] / E2[int(r["seed"])]
        for r in rows
        if r["DRL_raw_feas"] and E2.get(int(r["seed"])) is not None
    ]
    ratio = _mean_ci(ratios_feas)
    ratio["all_seeds_infeasible_as_zero"] = _mean_ci(ratios_all_zero_fill)["mean"]
    ratio["n_feasible"] = len(ratios_feas)
    ratio["n_seeds"] = len(rows)
    sat = {
        "pcf_mean": float(np.mean([r["pcf"] for r in rows])),
        "pcf_min": float(np.min([r["pcf"] for r in rows])),
        "pcf_max": float(np.max([r["pcf"] for r in rows])),
        "frac_seeds_pcf_ge_0.949": float(
            np.mean([r["pcf"] >= 0.949 for r in rows])
        ),
        "rho_mean": float(np.mean([r["rho_mean"] for r in rows])),
        "rho_min": float(np.min([r["rho_mean"] for r in rows])),
        "rho_max": float(np.max([r["rho_mean"] for r in rows])),
        "frac_seeds_rho_mean_le_0.2501": float(
            np.mean([r["rho_mean"] <= 0.2501 for r in rows])
        ),
        "frac_users_rho_at_min": float(
            np.mean([r["rho_at_min_frac"] for r in rows])
        ),
        "beta_max_mean": float(np.mean([r["beta_max"] for r in rows])),
        "alpha_max_mean": float(np.mean([r["alpha_max"] for r in rows])),
        "mix_mean": float(np.mean([r["mix_mean"] for r in rows])),
        "beta_entropy_mean": float(np.mean([r["beta_entropy"] for r in rows])),
        "P_comp_w_mean": float(np.mean([r["P_comp_w"] for r in rows])),
        "tx_power_w_mean": float(np.mean([r["tx_power_w"] for r in rows])),
    }
    out = {
        "n_seeds": len(rows),
        "feas_rate_DRL_raw": float(np.mean([r["DRL_raw_feas"] for r in rows])),
        "n_feasible": len(feas),
        "E1": _mean_ci(e1),
        "E2": _mean_ci(e2),
        "DRL_raw_feasible_only": _mean_ci(raw_feas),
        "DRL_raw_all_seeds": _mean_ci(raw_all),
        "DRL_raw_over_E1_paired_feasible": ratio,
        "DRL_raw_over_E2_paired_feasible": _mean_ci(ratios_e2),
        "saturation_and_action_stats": sat,
    }
    if do_refine:
        ref = [r["DRL_SCA"] for r in rows]
        ref_ratios = [
            r["DRL_SCA"] / E1[int(r["seed"])]
            for r in rows
            if r["DRL_SCA"] is not None and E1.get(int(r["seed"])) is not None
        ]
        out["DRL_SCA_diagnostic"] = {
            "mean": _mean_ci(ref),
            "feas_rate": float(np.mean([r["DRL_SCA"] is not None for r in rows])),
            "DRL_SCA_over_E1_paired": _mean_ci(ref_ratios),
            "note": "DRL-initialised single-start SCA lineage; diagnostic only, NOT the raw policy result",
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfg", default=os.path.join(_DRL, "configs", "drl_ordinary_static.yaml")
    )
    ap.add_argument(
        "--ckpt",
        action="append",
        default=None,
        help="name=path（可多次；默认读 cfg tag 的 ckpt_best）",
    )
    ap.add_argument("--seeds", default=None)
    ap.add_argument(
        "--capacity",
        default=os.path.join(_DRL, "results", "ordinary_capacity.json"),
    )
    ap.add_argument("--refine", action="store_true", help="同时跑 DRL-init 单起点 SCA 诊断")
    ap.add_argument(
        "--out", default=os.path.join(_DRL, "results", "ordinary_static_eval.json")
    )
    args = ap.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    if float(spec.kappa) != 0.0:
        raise SystemExit("cfg cell.kappa must be 0.0 for ordinary static eval")
    seeds = parse_seeds(
        args.seeds or f"{cfg['eval']['seed_start']}-{cfg['eval']['seed_end'] - 1}"
    )
    ckpts = args.ckpt
    if not ckpts:
        tag = cfg.get("tag") or "ordinary_static"
        ckpts = [f"{tag}={os.path.join(_DRL, 'runs', tag, 'ckpt_best.pt')}"]

    E1, E2, ref_src = load_reference(args.capacity, spec, seeds)
    print(
        f"[eval] spec={spec.tag} seeds={seeds[0]}..{seeds[-1]} "
        f"E1 mean={np.mean([E1[s] for s in seeds]):.1f} "
        f"E2 mean={np.mean([E2[s] for s in seeds if E2.get(s) is not None]):.1f} "
        f"ref={ref_src}",
        flush=True,
    )

    report = {
        "meta": {
            "script": "scripts/train_ordinary_static_eval.py",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "spec": spec.__dict__,
            "seeds": seeds,
            "reference_source": ref_src,
            "evaluation": "deterministic policy forward, no SCA (raw); feasible-only mean; "
            "paired ratios over feasible seeds; DRL+SCA (if present) is single-start diagnostic only",
            "env_note": "κ=0 uses OrdinaryStaticEnv (HybridRSMAEnv subclass) that only fixes "
            "the infeasible-branch ev['rc0'] lookup: rc0≡0 at κ=0; feasible reward identical",
        },
        "reference": {
            "E1": _mean_ci([E1[s] for s in seeds]),
            "E2": _mean_ci([E2[s] for s in seeds if E2.get(s) is not None]),
        },
        "runs": {},
    }
    recomputed_ref = 0.0
    for item in ckpts:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = os.path.basename(os.path.dirname(item)), item
        if not os.path.isabs(path):
            path = os.path.join(_DRL, path)
        print(f"\n[eval] ==== run {name}: {path} ====", flush=True)
        meta, rows = eval_one(
            path, seeds, reward_cfg=cfg.get("reward"), do_refine=args.refine
        )
        summary = summarize(rows, E1, E2, do_refine=args.refine)
        report["runs"][name] = {
            "meta": meta,
            "summary": summary,
            "rows": rows,
        }
        s = summary
        print(f"\n===== {name} 汇总 =====", flush=True)
        print(
            f"iter={meta['iter']} E1={s['E1']['mean']:.1f} "
            f"E2={s['E2']['mean']:.1f} "
            f"DRL_raw(feasible mean)={s['DRL_raw_feasible_only']['mean']} "
            f"feas_rate={s['feas_rate_DRL_raw']:.3f} "
            f"raw/E1={s['DRL_raw_over_E1_paired_feasible']['mean']} "
            f"raw_all={s['DRL_raw_all_seeds']['mean']:.1f}",
            flush=True,
        )
        print(f"saturation: {json.dumps(s['saturation_and_action_stats'])}", flush=True)
        if args.refine:
            d = s["DRL_SCA_diagnostic"]
            print(
                f"DRL+SCA (diagnostic): mean={d['mean']['mean']} "
                f"feas={d['feas_rate']:.3f} /E1={d['DRL_SCA_over_E1_paired']['mean']}",
                flush=True,
            )
    if len(report["runs"]) > 1:
        # 主结果：按可行样本的 raw 均值选最佳 run（选择规则写入 meta）
        best = max(
            report["runs"].items(),
            key=lambda kv: kv[1]["summary"]["DRL_raw_feasible_only"]["mean"] or -1,
        )
        report["meta"]["primary_run"] = best[0]
        report["meta"]["primary_selection_rule"] = (
            "argmax feasible-only DRL_raw mean across evaluated runs (same seeds/refs)"
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"\n[eval] report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
