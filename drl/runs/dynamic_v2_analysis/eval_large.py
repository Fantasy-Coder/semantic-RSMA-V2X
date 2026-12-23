# -*- coding: utf-8 -*-
"""大规模 eval-seed 评估（仅分析）：在 eval seed 协议 (env 7000+i, h 2700000+i,
arrival 3700000+i) 上取更多 i，得到比 24 episodes 更稳的期望性能估计，并给出
分块（每块 24 episodes）统计以显示 24-episode 评估本身的抽样波动。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe runs\\dynamic_v2_analysis\\eval_large.py [N]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_DRL = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_DRL, "runs", "dynamic_v2_analysis"))
os.chdir(_DRL)
torch.set_num_threads(1)

from eval_report import eval_policy, load_model  # noqa: E402
from hdrl.common import CellSpec  # noqa: E402
from hdrl.dynamic_env import DynamicConfig, DynamicURLLCEnv  # noqa: E402

ENTRIES = [
    ("v1_best", "configs/drl_urllc_dynamic.yaml", "runs/dynamic_v1/ckpt_best.pt"),
    ("v2a_s0_best", "configs/drl_urllc_dynamic_v2a_ent.yaml", "runs/dynamic_v2a_ent/ckpt_best.pt"),
    ("v2a_s1_best", "configs/drl_urllc_dynamic_v2a_ent.yaml", "runs/dynamic_v2a_ent_seed1/ckpt_best.pt"),
    ("v2b_s0_best", "configs/drl_urllc_dynamic_v2b_lag.yaml", "runs/dynamic_v2b_lag/ckpt_best.pt"),
    ("v2c_s0_best", "configs/drl_urllc_dynamic_v2c_curr.yaml", "runs/dynamic_v2c_curr/ckpt_best.pt"),
    ("v2c_s0_latest", "configs/drl_urllc_dynamic_v2c_curr.yaml", "runs/dynamic_v2c_curr/ckpt_latest.pt"),
    ("v2c_s1_best", "configs/drl_urllc_dynamic_v2c_curr.yaml", "runs/dynamic_v2c_curr_seed1/ckpt_best.pt"),
    ("v2c_s1_latest", "configs/drl_urllc_dynamic_v2c_curr.yaml", "runs/dynamic_v2c_curr_seed1/ckpt_latest.pt"),
    ("v2d_s0_best", "configs/drl_urllc_dynamic_v2d_lr.yaml", "runs/dynamic_v2d_lr/ckpt_best.pt"),
    ("v2d_s0_latest", "configs/drl_urllc_dynamic_v2d_lr.yaml", "runs/dynamic_v2d_lr/ckpt_latest.pt"),
    ("v2d_s1_best", "configs/drl_urllc_dynamic_v2d_lr.yaml", "runs/dynamic_v2d_lr_seed1/ckpt_best.pt"),
    ("v2d_s1_latest", "configs/drl_urllc_dynamic_v2d_lr.yaml", "runs/dynamic_v2d_lr_seed1/ckpt_latest.pt"),
]


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    cache = {}
    out = {"n_episodes": N,
           "eval_seeds": {"env_seed_base": 7000, "h_seed_base": 2700000,
                          "arrival_seed_base": 3700000},
           "metrics": {}, "per_episode": {}}
    for name, cfgp, ckpt in ENTRIES:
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
        m, per_ep = eval_policy(model, env, N)
        m["ckpt_iter"] = it
        # 分块（每块 24 episodes，与主评估规模一致）
        blocks = []
        for b0 in range(0, N - 23, 24):
            sl = per_ep[b0 : b0 + 24]
            dr = np.array([e["drop_ratio"] for e in sl])
            blocks.append({
                "episode_start": b0,
                "reward_mean": float(np.mean([e["reward"] for e in sl])),
                "served_mbps_mean": float(np.mean([e["served_mbps"] for e in sl])),
                "drop_ratio_mean": float(dr.mean()),
                "episodes_le_1pct": int((dr <= 0.01).sum()),
                "feasible_rate": float(np.mean([e["feasible_rate"] for e in sl])),
            })
        m["blocks24"] = blocks
        br = np.array([b["reward_mean"] for b in blocks])
        bd = np.array([b["drop_ratio_mean"] for b in blocks])
        bs = np.array([b["served_mbps_mean"] for b in blocks])
        bl = np.array([b["episodes_le_1pct"] for b in blocks])
        m["block24_reward_mean_std"] = float(br.std(ddof=1)) if len(br) > 1 else 0.0
        m["block24_reward_min"] = float(br.min())
        m["block24_reward_max"] = float(br.max())
        m["block24_drop_mean_std"] = float(bd.std(ddof=1)) if len(bd) > 1 else 0.0
        m["block24_served_mean_std"] = float(bs.std(ddof=1)) if len(bs) > 1 else 0.0
        m["block24_episodes_le_1pct_mean"] = float(bl.mean())
        m["block24_episodes_le_1pct_min"] = int(bl.min())
        m["block24_episodes_le_1pct_max"] = int(bl.max())
        out["metrics"][name] = m
        out["per_episode"][name] = per_ep
        print(f"{name:16s} iter={it:3d} N={N} r={m['reward_mean']:5.3f}±{m['reward_std']:.2f} "
              f"served={m['served_mbps_mean']:6.1f} drop={m['drop_ratio_mean']*100:5.2f}% "
              f"(med {m['drop_ratio_median']*100:.2f}%, p90 {m['drop_ratio_p90']*100:.2f}%, "
              f"max {max(e['drop_ratio'] for e in per_ep)*100:.1f}%) "
              f"<=1%: {m['episodes_le_1pct']:3d}/{N} ({m['episodes_le_1pct']/N*100:.1f}%) "
              f"feas={m['feasible_rate']:.3f} | 24-blocks reward {br.min():.2f}..{br.max():.2f}, "
              f"<=1% {bl.min()}..{bl.max()}/24", flush=True)
    outpath = os.path.join(_DRL, "results", "dynamic_v2_eval_largeN.json")
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", outpath)


if __name__ == "__main__":
    main()
