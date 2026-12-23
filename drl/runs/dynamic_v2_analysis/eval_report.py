# -*- coding: utf-8 -*-
"""评估/诊断脚本（仅分析用，不参与训练）：
对指定 checkpoint 在独立 eval seeds (7000, 2700000, 3700000) 上复算
evaluate_dynamic.py 的指标，并输出 per-episode 明细与更大 episode 数的稳健性检查。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe runs\\dynamic_v2_analysis\\eval_report.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

_DRL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)
os.chdir(_DRL)
torch.set_num_threads(1)

from hdrl.common import CellSpec  # noqa: E402
from hdrl.dynamic_env import DynamicConfig, DynamicURLLCEnv  # noqa: E402
from hdrl.dynamic_ppo import DynamicPPOTrainer  # noqa: E402
from hdrl.env import lower_transform  # noqa: E402


@torch.no_grad()
def eval_policy(model, env, n_episodes):
    model.eval()
    rewards, served_list, drop_list, ratio_list, feas_list = [], [], [], [], []
    per_ep = []
    for i in range(n_episodes):
        ctx = env.make_episode(i)
        total_r = 0.0
        served = dropped = arrived = 0.0
        feas = []
        for _ in range(int(env.dyn.T)):
            st = torch.as_tensor(ctx["state"][None, :], dtype=torch.float32)
            mu_u, _ = model.upper.forward(st)
            rho = np.clip(
                float(env.p.rho_min) + 0.30 * mu_u.cpu().numpy()[0], float(env.p.rho_min), 1.0
            )
            s_low = torch.as_tensor(
                np.concatenate([ctx["state"], rho.astype(np.float32)])[None, :], dtype=torch.float32
            )
            mu_l, _ = model.lower.forward(s_low)
            p_c, beta, alpha, mix, residual = lower_transform(
                mu_l.cpu().numpy()[0], env.K, env.M, env.beam_residual_scale
            )
            r, info, ctx, done = env.step_ctx(ctx, rho, p_c, beta, alpha, mix, residual)
            total_r += r
            served += info["served_mbit"]
            dropped += info["dropped_mbit"]
            arrived += info["arrived_mbit"]
            feas.append(float(info["feasible"]))
            if done:
                break
        T = int(env.dyn.T)
        slot_s = env.dyn.slot_s
        sr = served / (T * slot_s)
        ratio = dropped / max(arrived, 1e-12)
        rewards.append(total_r)
        served_list.append(sr)
        drop_list.append(dropped / (T * slot_s))
        ratio_list.append(ratio)
        feas_list.append(float(np.mean(feas)))
        per_ep.append({"i": i, "reward": float(total_r), "served_mbps": float(sr),
                       "dropped_mbps": float(dropped / (T * slot_s)),
                       "drop_ratio": float(ratio), "feasible_rate": float(np.mean(feas))})
    n = n_episodes
    out = {
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards, ddof=1)) if n > 1 else 0.0,
        "served_mbps_mean": float(np.mean(served_list)),
        "served_mbps_std": float(np.std(served_list, ddof=1)) if n > 1 else 0.0,
        "dropped_mbps_mean": float(np.mean(drop_list)),
        "drop_ratio_mean": float(np.mean(ratio_list)),
        "drop_ratio_std": float(np.std(ratio_list, ddof=1)) if n > 1 else 0.0,
        "drop_ratio_median": float(np.median(ratio_list)),
        "drop_ratio_p90": float(np.percentile(ratio_list, 90)),
        "episodes_le_1pct": int(np.sum(np.array(ratio_list) <= 0.01)),
        "feasible_rate": float(np.mean(feas_list)),
        "n_episodes": int(n),
        "offered_mbps_mean": float(env.dyn.arrival_mean_mbps * env.K),
    }
    return out, per_ep


def load_model(spec, cfg, ckpt):
    tr = DynamicPPOTrainer(spec, cfg, tempfile.mkdtemp(prefix="dyn_eval_rep_"), seed=0)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    tr.model.load_state_dict(ck["model"])
    return tr.model, int(ck.get("iter", -1))


def main():
    entries = [
        # (name, cfg, ckpt, n_list)
        ("v1_best", "configs/drl_urllc_dynamic.yaml", "runs/dynamic_v1/ckpt_best.pt", [24, 96]),
        ("v1_latest", "configs/drl_urllc_dynamic.yaml", "runs/dynamic_v1/ckpt_latest.pt", [24]),
        ("v2a_best", "configs/drl_urllc_dynamic_v2a_ent.yaml", "runs/dynamic_v2a_ent/ckpt_best.pt", [24, 96]),
        ("v2a_best_reward", "configs/drl_urllc_dynamic_v2a_ent.yaml", "runs/dynamic_v2a_ent/ckpt_best_reward.pt", [24]),
        ("v2a_latest", "configs/drl_urllc_dynamic_v2a_ent.yaml", "runs/dynamic_v2a_ent/ckpt_latest.pt", [24]),
        ("v2b_best", "configs/drl_urllc_dynamic_v2b_lag.yaml", "runs/dynamic_v2b_lag/ckpt_best.pt", [24, 96]),
        ("v2b_best_reward", "configs/drl_urllc_dynamic_v2b_lag.yaml", "runs/dynamic_v2b_lag/ckpt_best_reward.pt", [24]),
        ("v2b_latest", "configs/drl_urllc_dynamic_v2b_lag.yaml", "runs/dynamic_v2b_lag/ckpt_latest.pt", [24]),
    ]
    # optional additional entries passed as name=cfg::ckpt::n1,n2 via argv
    for arg in sys.argv[1:]:
        name, rest = arg.split("=", 1)
        cfgp, ckpt, ns = rest.split("::")
        entries.append((name, cfgp, ckpt, [int(x) for x in ns.split(",")]))
    cache = {}
    out = {"eval_seeds": {"env_seed_base": 7000, "h_seed_base": 2700000,
                          "arrival_seed_base": 3700000},
           "metrics": {}, "per_episode": {}}
    t0 = time.time()
    for name, cfgp, ckpt, n_list in entries:
        if not os.path.exists(ckpt):
            print("missing", ckpt)
            continue
        if cfgp not in cache:
            with open(cfgp, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            spec = CellSpec(**cfg["cell"])
            dyn = DynamicConfig(**cfg.get("dynamics", {}))
            env = DynamicURLLCEnv(
                spec, dyn, speed_kmh=float(cfg["train"]["speed_kmh"]),
                env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000,
                obs_mode=str(cfg["train"].get("obs_mode", "v1")),
                beam_residual_scale=float(cfg["train"].get("beam_residual_scale", 0.0)),
            )
            cache[cfgp] = (cfg, spec, env)
        cfg, spec, env = cache[cfgp]
        model, it = load_model(spec, cfg, ckpt)
        for n in n_list:
            key = f"{name}@{n}"
            m, per_ep = eval_policy(model, env, n)
            m["ckpt_iter"] = it
            out["metrics"][key] = m
            out["per_episode"][key] = per_ep
            print(f"{key:28s} r={m['reward_mean']:6.3f}±{m['reward_std']:.2f} "
                  f"served={m['served_mbps_mean']:6.1f} drop={m['drop_ratio_mean']*100:5.2f}% "
                  f"(median {m['drop_ratio_median']*100:.2f}%, p90 {m['drop_ratio_p90']*100:.2f}%) "
                  f"<=1%: {m['episodes_le_1pct']:2d}/{n} feas={m['feasible_rate']:.3f} "
                  f"iter={it}", flush=True)
    out["elapsed_s"] = float(time.time() - t0)
    outpath = os.path.join(_DRL, "results", "dynamic_v2_eval_extra.json")
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", outpath, f"elapsed={out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
