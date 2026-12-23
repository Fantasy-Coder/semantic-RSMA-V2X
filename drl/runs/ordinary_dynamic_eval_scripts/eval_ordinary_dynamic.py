# -*- coding: utf-8 -*-
"""eval_ordinary_dynamic.py -- independent evaluation for kappa=0 dynamic URLLC runs.

Deterministic action selection (no SCA, no heuristic at inference): same forward
pass as scripts/evaluate_dynamic.py::eval_model. Independent eval seeds
env 7000+i, h 2700000+i, arrival 3700000+i (identical to shared baselines).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
import yaml

_DRL = r"E:\Graduation_project\project-main\drl"
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import CellSpec  # noqa: E402
from hdrl.dynamic_env import DynamicConfig, DynamicURLLCEnv  # noqa: E402
from hdrl.dynamic_ppo_v2 import DynamicPPOTrainerV2  # noqa: E402
from hdrl.env import lower_transform  # noqa: E402

torch.set_num_threads(1)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_eval_env(cfg, n_episodes):
    spec = CellSpec(**cfg["cell"])
    dyn = DynamicConfig(**cfg.get("dynamics", {}))
    env = DynamicURLLCEnv(
        spec, dyn, speed_kmh=float(cfg["train"]["speed_kmh"]),
        env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000,
        obs_mode=str(cfg["train"].get("obs_mode", "v1")),
        beam_residual_scale=float(cfg["train"].get("beam_residual_scale", 0.0)),
    )
    return spec, dyn, env


def build_model(cfg, spec, init_from_static=None):
    c = copy.deepcopy(cfg)
    c.setdefault("train", {})
    c["train"]["init_from_static"] = init_from_static
    tmp = tempfile.mkdtemp(prefix="ordinary_dyn_eval_")
    tr = DynamicPPOTrainerV2(spec, c, tmp, seed=0)
    return tr.model


@torch.no_grad()
def eval_model(model, env, n_episodes, seed_offset=0):
    model.eval()
    K = env.K
    T = int(env.dyn.T)
    slot_s = float(env.dyn.slot_s)
    rows = []
    for i in range(n_episodes):
        idx = seed_offset + i
        ctx = env.make_episode(idx)
        total_r = 0.0
        served = dropped = arrived = 0.0
        served_vec = np.zeros(K)
        dropped_vec = np.zeros(K)
        arrived_vec = np.zeros(K)
        feas = 0
        miss = 0
        q_sum = 0.0
        rhos, pcfs = [], []
        steps = 0
        for _ in range(T):
            st = torch.as_tensor(ctx["state"][None, :], dtype=torch.float32)
            mu_u, _ = model.upper.forward(st)
            rho = np.stack([
                np.clip(float(env.p.rho_min) + 0.30 * float(r), float(env.p.rho_min), 1.0)
                for r in mu_u.cpu().numpy()[0]
            ])
            s_low = torch.as_tensor(
                np.concatenate([ctx["state"], rho.astype(np.float32)])[None, :], dtype=torch.float32
            )
            mu_l, _ = model.lower.forward(s_low)
            p_c, beta, alpha, mix, residual = lower_transform(
                mu_l.cpu().numpy()[0], env.K, env.M, env.beam_residual_scale
            )
            r, info, ctx, done = env.step_ctx(ctx, rho, p_c, beta, alpha, mix, residual)
            total_r += float(r)
            steps += 1
            served += float(info["served_mbit"])
            dropped += float(info["dropped_mbit"])
            arrived += float(info["arrived_mbit"])
            served_vec += np.asarray(info["served_vec_mbit"], dtype=float)
            dropped_vec += np.asarray(info["dropped_vec_mbit"], dtype=float)
            arrived_vec += np.asarray(info["arrived_vec_mbit"], dtype=float)
            feas += int(bool(info["feasible"]))
            miss += int(info["deadline_miss_events"])
            q_sum += float(info["queue_total"])
            rhos.append(float(info["rho_mean"]))
            pcfs.append(float(info["pcf"]))
            if done:
                break
        per_user_drop = np.where(arrived_vec > 1e-12, dropped_vec / np.maximum(arrived_vec, 1e-12), 0.0)
        per_user_served_mbps = served_vec / (T * slot_s)
        rows.append({
            "episode_index": int(idx), "env_seed": int(env.env_seed_base + idx),
            "h_seed": int(env.h_seed_base + idx), "arrival_seed": int(env.arrival_seed_base + idx),
            "reward": float(total_r), "served_mbit": served, "dropped_mbit": dropped,
            "arrived_mbit": arrived, "served_mbps": served / (T * slot_s),
            "dropped_mbps": dropped / (T * slot_s), "offered_mbps_realized": arrived / (T * slot_s),
            "drop_ratio": dropped / max(arrived, 1e-12),
            "delivered_ratio": served / max(arrived, 1e-12),
            "feasible_steps": int(feas), "steps": int(steps),
            "feasible_rate": feas / max(steps, 1),
            "deadline_miss_events": int(miss),
            "mean_queue_mbit": q_sum / max(steps, 1),
            "mean_rho": float(np.mean(rhos)), "mean_pcf": float(np.mean(pcfs)),
            "per_user_drop_ratio": [float(x) for x in per_user_drop],
            "per_user_max_drop_ratio": float(per_user_drop.max()),
            "per_user_drop_ratio_mean": float(per_user_drop.mean()),
            "per_user_served_mbps": [float(x) for x in per_user_served_mbps],
            "per_user_dropped_mbit": [float(x) for x in dropped_vec],
            "per_user_arrived_mbit": [float(x) for x in arrived_vec],
        })
    def std(a):
        return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    rew = np.array([e["reward"] for e in rows])
    srv = np.array([e["served_mbps"] for e in rows])
    drp = np.array([e["dropped_mbps"] for e in rows])
    ratio = np.array([e["drop_ratio"] for e in rows])
    feas = np.array([e["feasible_rate"] for e in rows])
    per_ep_max_user = np.array([e["per_user_max_drop_ratio"] for e in rows])
    dvec = np.sum([e["per_user_dropped_mbit"] for e in rows], axis=0)
    avec = np.sum([e["per_user_arrived_mbit"] for e in rows], axis=0)
    pooled_user = np.where(avec > 1e-12, dvec / np.maximum(avec, 1e-12), 0.0)
    total_drop = float(sum(e["dropped_mbit"] for e in rows))
    total_arr = float(sum(e["arrived_mbit"] for e in rows))
    return {
        "n_episodes": int(n_episodes),
        "reward_mean": float(rew.mean()), "reward_std": std(rew),
        "served_mbps_mean": float(srv.mean()), "served_mbps_std": std(srv),
        "dropped_mbps_mean": float(drp.mean()), "dropped_mbps_std": std(drp),
        "drop_ratio_mean": float(ratio.mean()), "drop_ratio_std": std(ratio),
        "drop_ratio_max": float(ratio.max()),
        "drop_ratio_pooled": total_drop / max(total_arr, 1e-12),
        "episodes_le_1pct": int(np.sum(ratio <= 0.01)),
        "episodes_le_2pct": int(np.sum(ratio <= 0.02)),
        "feasible_rate": float(feas.mean()), "feasible_rate_min": float(feas.min()),
        "deadline_miss_events_total": int(sum(e["deadline_miss_events"] for e in rows)),
        "mean_queue_mbit_mean": float(np.mean([e["mean_queue_mbit"] for e in rows])),
        "mean_rho_mean": float(np.mean([e["mean_rho"] for e in rows])),
        "mean_pcf_mean": float(np.mean([e["mean_pcf"] for e in rows])),
        "offered_mbps_mean": float(np.mean([e["offered_mbps_realized"] for e in rows])),
        # per-user drop (kappa=0, K=8): max over users, worst episode + pooled
        "per_user_max_drop_ratio_mean": float(per_ep_max_user.mean()),
        "per_user_max_drop_ratio_max": float(per_ep_max_user.max()),
        "worst_user_drop_ratio_pooled": float(pooled_user.max()),
        "mean_user_drop_ratio_pooled": float(pooled_user.mean()),
        "per_user_drop_ratio_pooled": [float(x) for x in pooled_user],
        "episode_rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="tag under runs/ to evaluate (ckpt_best.pt)")
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n4-json", default=os.path.join(_DRL, "results", "ordinary_load_recommended_n4.json"))
    ap.add_argument("--include-frozen-init", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out = {
        "meta": {
            "script": "runs/ordinary_dynamic_eval_scripts/eval_ordinary_dynamic.py",
            "description": "Deterministic (mean-action) evaluation of kappa=0 ordinary PSCom-RSMA dynamic DRL; no SCA/heuristic at inference.",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_episodes": int(args.n_episodes),
            "eval_seeds": {"env_seed_base": 7000, "h_seed_base": 2700000, "arrival_seed_base": 3700000},
            "torch": torch.__version__, "python": sys.version.split()[0],
            "baseline_n4_json": os.path.abspath(args.n4_json),
        },
        "policies": {},
    }
    base_cfg = None
    n4 = None
    if os.path.exists(args.n4_json):
        with open(args.n4_json, "r", encoding="utf-8") as f:
            n4 = json.load(f)

    for tag in args.run:
        run_dir = os.path.join(_DRL, "runs", tag)
        ckpt = os.path.join(run_dir, "ckpt_best.pt")
        with open(os.path.join(run_dir, "config_used.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        base_cfg = base_cfg or cfg
        spec, dyn, env = make_eval_env(cfg, args.n_episodes)
        model = build_model(cfg, spec, init_from_static=None)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        t0 = time.time()
        m = eval_model(model, env, args.n_episodes)
        m["elapsed_s"] = float(time.time() - t0)
        m["ckpt_path"] = ckpt
        m["ckpt_sha256"] = _sha256(ckpt)
        m["ckpt_iter"] = int(ck.get("iter", -1))
        m["ckpt_best_iter"] = int(ck.get("best_iter", -1))
        m["run_dir"] = run_dir
        m["init_mode"] = ck.get("cfg", {}).get("_init_mode")
        # training summary if present
        for fn in ("train_summary.json", "run_meta.json"):
            p = os.path.join(run_dir, fn)
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    m[fn.replace(".json", "")] = json.load(f)
        out["policies"][tag] = m
        print(f"{tag:34s} reward={m['reward_mean']:8.2f} served={m['served_mbps_mean']:7.1f} "
              f"drop_mean={m['drop_ratio_mean']:.4f} drop_pool={m['drop_ratio_pooled']:.4f} "
              f"max_ep_drop={m['drop_ratio_max']:.4f} worst_user_pool={m['worst_user_drop_ratio_pooled']:.4f} "
              f"<=1%:{m['episodes_le_1pct']}/{m['n_episodes']} feas={m['feasible_rate']:.4f}", flush=True)

    if args.include_frozen_init and base_cfg is not None:
        spec, dyn, env = make_eval_env(base_cfg, args.n_episodes)
        model = build_model(base_cfg, spec, init_from_static=base_cfg["train"].get(
            "init_from_static", "runs/ordinary_static/ckpt_best.pt"))
        m = eval_model(model, env, args.n_episodes)
        m["description"] = "official warm-start static ckpt (runs/ordinary_static/ckpt_best.pt) before dynamic training"
        out["policies"]["frozen_static_init"] = m
        print(f"{'frozen_static_init':34s} reward={m['reward_mean']:8.2f} served={m['served_mbps_mean']:7.1f} "
              f"drop_mean={m['drop_ratio_mean']:.4f} <=1%:{m['episodes_le_1pct']}/{m['n_episodes']} feas={m['feasible_rate']:.4f}")

    out["config"] = base_cfg
    out["dynamics"] = base_cfg.get("dynamics", {})

    # ---- fair paired comparison on episodes 0-3 against existing shared baselines
    if n4 is not None:
        paired = {}
        for pname, pdata in n4.get("policies", {}).items():
            brows = {int(e["episode_index"]): e for e in pdata.get("episode_rows", [])}
            idxs = sorted(brows)
            entry = {
                "baseline_json": os.path.abspath(args.n4_json),
                "episode_indices": idxs,
                "baseline_4ep": {k: pdata.get(k) for k in (
                    "reward_mean", "reward_std", "served_mbps_mean", "served_mbps_std",
                    "dropped_mbps_mean", "drop_ratio_mean", "drop_ratio_std", "drop_ratio_max",
                    "episodes_le_1pct", "feasible_rate", "feasible_rate_min", "mean_queue_mbit_mean",
                    "deadline_miss_events_total", "mean_rho_mean", "mean_pcf_mean")},
            }
            for tag, p in out["policies"].items():
                if not all(i < p["n_episodes"] for i in idxs):
                    continue
                rrows = {int(e["episode_index"]): e for e in p["episode_rows"]}
                diff = {
                    "reward": [rrows[i]["reward"] - brows[i]["reward"] for i in idxs],
                    "served_mbps": [rrows[i]["served_mbps"] - brows[i]["served_mbps"] for i in idxs],
                    "drop_ratio": [rrows[i]["drop_ratio"] - brows[i]["drop_ratio"] for i in idxs],
                }
                entry[tag] = {
                    "per_episode": {
                        str(i): {
                            "reward": rrows[i]["reward"], "served_mbps": rrows[i]["served_mbps"],
                            "drop_ratio": rrows[i]["drop_ratio"],
                            "feasible_rate": rrows[i]["feasible_rate"],
                            "per_user_max_drop_ratio": rrows[i]["per_user_max_drop_ratio"],
                            "baseline_reward": brows[i]["reward"],
                            "baseline_served_mbps": brows[i]["served_mbps"],
                            "baseline_drop_ratio": brows[i]["drop_ratio"],
                            "baseline_per_user_max_drop_ratio": brows[i].get("per_user_max_drop_ratio"),
                        } for i in idxs
                    },
                    "mean_diff_drl_minus_baseline": {k: float(np.mean(v)) for k, v in diff.items()},
                }
            paired[pname] = entry
        out["paired_episodes0_3_vs_existing_n4_baselines"] = paired

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    out["meta"]["total_elapsed_s"] = float(time.time() - t_all)
    # rewrite with elapsed
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", args.out, "elapsed %.1fs" % (time.time() - t_all))


if __name__ == "__main__":
    main()
