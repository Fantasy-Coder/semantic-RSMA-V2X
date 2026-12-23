# -*- coding: utf-8 -*-
"""evaluate_dynamic.py —— 独立评估动态 URLLC 策略（不调用 SCA）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import CellSpec  # noqa: E402
from hdrl.dynamic_env import (  # noqa: E402
    DynamicConfig,
    DynamicURLLCEnv,
    collect_episode,
)
from hdrl.dynamic_ppo import DynamicPPOTrainer  # noqa: E402
from hdrl.env import lower_transform  # noqa: E402


def eval_model(model, env, n_episodes, seed_offset=0):
    model.eval()
    rows = []
    served_list, drop_list, ratio_list, reward_list, feas = [], [], [], [], []
    with torch.no_grad():
        for i in range(n_episodes):
            ctx = env.make_episode(seed_offset + i)
            total_r = 0.0
            n = 0
            for _ in range(int(env.dyn.T)):
                st = torch.as_tensor(ctx["state"][None, :], dtype=torch.float32)
                mu_u, _ = model.upper.forward(st)
                rho = np.stack([
                    np.clip(float(env.p.rho_min) + 0.30 * float(r), float(env.p.rho_min), 1.0)
                    for r in mu_u.cpu().numpy()[0]
                ])
                s_low = torch.as_tensor(np.concatenate([ctx["state"], rho.astype(np.float32)])[None, :], dtype=torch.float32)
                mu_l, _ = model.lower.forward(s_low)
                p_c, beta, alpha, mix, residual = lower_transform(
                    mu_l.cpu().numpy()[0], env.K, env.M, env.beam_residual_scale
                )
                r, info, ctx, done = env.step_ctx(ctx, rho, p_c, beta, alpha, mix, residual)
                total_r += r
                n += 1
                rows.append(info)
                if done:
                    break
            served_list.append(sum(x["served_mbit"] for x in rows[-n:]))
            drop_list.append(sum(x["dropped_mbit"] for x in rows[-n:]))
            arrived = max(sum(x["arrived_mbit"] for x in rows[-n:]), 1e-12)
            ratio_list.append(drop_list[-1] / arrived)
            reward_list.append(total_r)
            feas.append(np.mean([float(x["feasible"]) for x in rows[-n:]]))
    slot_s = env.dyn.slot_s
    T = env.dyn.T
    served_mbps = np.array(served_list) / (T * slot_s)
    drop_mbps = np.array(drop_list) / (T * slot_s)
    return {
        "reward_mean": float(np.mean(reward_list)),
        "reward_std": float(np.std(reward_list, ddof=1)) if n_episodes > 1 else 0.0,
        "served_mbps_mean": float(np.mean(served_mbps)),
        "served_mbps_std": float(np.std(served_mbps, ddof=1)) if n_episodes > 1 else 0.0,
        "dropped_mbps_mean": float(np.mean(drop_mbps)),
        "drop_ratio_mean": float(np.mean(ratio_list)),
        "drop_ratio_std": float(np.std(ratio_list, ddof=1)) if n_episodes > 1 else 0.0,
        "episodes_le_1pct": int(np.sum(np.array(ratio_list) <= 0.01)),
        "feasible_rate": float(np.mean(feas)),
        "n_episodes": int(n_episodes),
        "offered_mbps_mean": float(env.dyn.arrival_mean_mbps * env.K),
    }


def eval_constant(env, n_episodes, p_c=0.95, rho0=0.25, seed_offset=0):
    def pol(ctx):
        K = env.K
        raw = np.zeros(1 + 3 * K)
        raw[0] = (float(p_c) - 0.20) / 0.25
        p_c_, beta, alpha, mix, residual = lower_transform(raw, K, env.M, env.beam_residual_scale)
        return dict(rho=np.full(K, float(rho0)), p_c=p_c_, beta=beta, alpha_mix=alpha, mix=mix)

    metrics = []
    for i in range(n_episodes):
        ctx = env.make_episode(seed_offset + i)
        m = collect_episode(env, ctx, pol)
        metrics.append(m)
    drop = np.array([m["drop_ratio"] for m in metrics])
    served = np.array([m["served_mbps"] for m in metrics])
    return {
        "reward_mean": float(np.mean([m["reward"] for m in metrics])),
        "served_mbps_mean": float(served.mean()),
        "served_mbps_std": float(served.std(ddof=1)) if n_episodes > 1 else 0.0,
        "dropped_mbps_mean": float(np.mean([m["dropped_mbps"] for m in metrics])),
        "drop_ratio_mean": float(drop.mean()),
        "drop_ratio_std": float(drop.std(ddof=1)) if n_episodes > 1 else 0.0,
        "episodes_le_1pct": int(np.sum(drop <= 0.01)),
        "feasible_rate": float(np.mean([m["feasible_steps"] / m["T"] for m in metrics])),
        "n_episodes": int(n_episodes),
        "offered_mbps_mean": float(env.dyn.arrival_mean_mbps * env.K),
    }


def eval_myopic_sca(env, n_episodes, seed_offset=0):
    """Per-slot myopic SCA (single MRT start, rho=0.25): ignores queues/future."""
    from hdrl.common import build_params
    from hdrl.expert import _lineage, starts_for

    rows = []
    rewards, served_list, drop_list, ratio_list, rewards_list = [], [], [], [], []
    rho0 = np.full(env.K, 0.25)
    p = build_params(env.spec)
    feasible_steps = 0
    steps = 0
    for i in range(n_episodes):
        ctx = env.make_episode(seed_offset + i)
        total = 0.0
        served = drop = arrived = 0.0
        for _ in range(int(env.dyn.T)):
            # fixed MRT start with rho_c=0.20 (second entry of starts_for)
            _kind, W0 = starts_for(ctx["g0"], ctx["h"], rho0, p, env.spec)[1]
            b, _stop = _lineage(ctx["h"], rho0, W0, p, env.spec)
            W = b["W"] if b is not None else np.zeros((env.K + 1, env.M), dtype=complex)
            rho = np.asarray(b["rho"], dtype=float) if b is not None else rho0
            r, info, ctx, done = env.step_ctx_w(ctx, rho, W)
            total += r
            served += info["served_mbit"]
            drop += info["dropped_mbit"]
            arrived += info["arrived_mbit"]
            feasible_steps += int(info["feasible"])
            steps += 1
            rows.append(info)
            if done:
                break
        rewards_list.append(total)
        served_list.append(served)
        drop_list.append(drop)
        ratio_list.append(drop / max(arrived, 1e-12))
    slot_s = env.dyn.slot_s
    T = env.dyn.T
    served_mbps = np.array(served_list) / (T * slot_s)
    drop_mbps = np.array(drop_list) / (T * slot_s)
    return {
        "reward_mean": float(np.mean(rewards_list)),
        "served_mbps_mean": float(served_mbps.mean()),
        "served_mbps_std": float(served_mbps.std(ddof=1)) if n_episodes > 1 else 0.0,
        "dropped_mbps_mean": float(drop_mbps.mean()),
        "drop_ratio_mean": float(np.mean(ratio_list)),
        "drop_ratio_std": float(np.std(ratio_list, ddof=1)) if n_episodes > 1 else 0.0,
        "episodes_le_1pct": int(np.sum(np.array(ratio_list) <= 0.01)),
        "feasible_rate": float(feasible_steps / max(steps, 1)),
        "n_episodes": int(n_episodes),
        "offered_mbps_mean": float(env.dyn.arrival_mean_mbps * env.K),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_urllc_dynamic.yaml"))
    ap.add_argument("--ckpt", default=os.path.join(_DRL, "runs", "dynamic_v1", "ckpt_best.pt"))
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(_DRL, "results", "dynamic_eval.json"))
    ap.add_argument("--with-sca", action="store_true")
    ap.add_argument("--sca-episodes", type=int, default=4)
    args = ap.parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    dyn = DynamicConfig(**cfg.get("dynamics", {}))
    # independent evaluation seeds: not used in training or validation
    eval_env = DynamicURLLCEnv(
        spec, dyn, speed_kmh=float(cfg["train"]["speed_kmh"]),
        env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000,
        obs_mode=str(cfg["train"].get("obs_mode", "v1")),
        beam_residual_scale=float(cfg["train"].get("beam_residual_scale", 0.0)),
    )
    tmp = tempfile.mkdtemp(prefix="dyn_eval_")
    tr = DynamicPPOTrainer(spec, cfg, tmp, seed=0)
    # trained checkpoint
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    tr.model.load_state_dict(ck["model"])
    drl = eval_model(tr.model, eval_env, args.n_episodes)
    # frozen initializer: same warm-start policy before dynamic training
    tr_frozen = DynamicPPOTrainer(spec, cfg, tempfile.mkdtemp(prefix="dyn_eval_f_"), seed=0)
    frozen = eval_model(tr_frozen.model, eval_env, args.n_episodes)
    const = eval_constant(eval_env, args.n_episodes, p_c=0.95, rho0=0.25)
    out = {"spec": spec.__dict__, "dynamics": dyn.__dict__, "n_episodes": args.n_episodes,
           "policies": {"drl_dynamic": drl, "frozen_static_init": frozen,
                        "constant_pc095_rho025": const}}
    if args.with_sca:
        sca = eval_myopic_sca(eval_env, args.sca_episodes)
        # evaluate the neural policies on exactly the same SCA episode subset
        sub_drl = eval_model(tr.model, eval_env, args.sca_episodes)
        sub_frozen = eval_model(tr_frozen.model, eval_env, args.sca_episodes)
        out["policies"]["myopic_sca_single_start"] = sca
        out["policies"]["drl_dynamic_sca_subset"] = sub_drl
        out["policies"]["frozen_static_init_sca_subset"] = sub_frozen
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for k, v in out["policies"].items():
        print(f"{k:24s} reward={v['reward_mean']:6.2f} served={v['served_mbps_mean']:6.1f} "
              f"drop={v['drop_ratio_mean']:.4f} <=1%:{v['episodes_le_1pct']}/{v['n_episodes']} "
              f"feas={v['feasible_rate']:.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
