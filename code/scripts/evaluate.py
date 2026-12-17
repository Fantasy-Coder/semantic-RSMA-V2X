"""
  evaluate.py —— 统一评估入口（多址方式 × 策略 × K × 车速 网格）
---------------------------------------------------------------------
  在完全相同的信道上（freeze=True、同 seed）比较各"策略 × 方法"组合，
  产出一个 CSV，供 plot.py / 论文表格直接使用。

  用法（在 code/ 目录下执行）：
      # DRL 训完后，四方法 × (PPO, Even) 对比
      python scripts/evaluate.py --ckpt checkpoints/ppo_K8_s0/agent.pt \
          --policies ppo,even --Ks 8 --tag eval_K8

      # K 扫描（基线策略承担，PPO 只评训练时的 K，见 train.py 说明）
      python scripts/evaluate.py --policies even,greedy \
          --Ks 3,5,8,12 --tag eval_Kscan

      # 车速扫描
      python scripts/evaluate.py --ckpt ... --policies ppo,even \
          --speeds 20,50,80,100 --tag eval_speed

  输出：results/<tag>/eval.csv（每行 = policy × method × K × speed）
  约定：
      · 每个格点独立建 env（同 seed）→ freeze → 各方法在同一信道上比；
      · --methods all = 四方法（RSMA-Sem / RSMA-Bit / NOMA-Sem / OMA-Sem）；
      · ModelBased 每步上百次 evaluate、耗时极高，只在小格点手动指定。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (EvenPolicy, ModelBasedPolicy, RandomPolicy, RSMAV2XEnv,
                 SNRGreedyPolicy, TiltedEvenPolicy, build_agent,
                 build_cfg_from_args, get_parser, results_dir)
from src.drl import AgentPolicy
from src.runner import evaluate_policy, write_rows_csv

# 方法命令行别名 → 环境常量
METHOD_ALIAS = {
    "rsma_sem": RSMAV2XEnv.METHOD_RSMA_SEM,
    "rsma_bit": RSMAV2XEnv.METHOD_RSMA_BIT,
    "noma_sem": RSMAV2XEnv.METHOD_NOMA_SEM,
    "oma_sem": RSMAV2XEnv.METHOD_OMA_SEM,
}


def parse_args() -> argparse.Namespace:
    parser = get_parser("RSMA-V2X 语义通信：统一评估入口")
    parser.add_argument("--ckpt", default=None, help="DRL 权重路径（--policies 含 ppo 时必填）")
    parser.add_argument("--policies", default="even",
                        help="逗号分隔：ppo / even / tilted / greedy / random / model")
    parser.add_argument("--methods", default="all",
                        help="逗号分隔：rsma_sem / rsma_bit / noma_sem / oma_sem / all")
    parser.add_argument("--Ks", default="8", help="逗号分隔的用户数列表")
    parser.add_argument("--speeds", default="50", help="逗号分隔的车速列表(km/h)")
    parser.add_argument("--steps", type=int, default=60, help="每格点评估步数")
    parser.add_argument("--seed", type=int, default=1234, help="评估信道 seed")
    parser.add_argument("--seeds", default="",
                        help="逗号分隔的多信道 seed；给定时覆盖 --seed，"
                             "并额外输出 eval_summary.csv（均值±标准差）")
    parser.add_argument("--tag", default="eval", help="产物目录名")
    return parser.parse_args()


def build_policies(names: list[str], cfg: dict, ckpt: str | None, env: RSMAV2XEnv):
    """按名字列表构造策略。ppo 需要 ckpt；其维度必须匹配 env 的 K。"""
    out = []
    for name in names:
        name = name.strip().lower()
        if name == "ppo":
            if not ckpt:
                raise SystemExit("--policies 含 ppo 时必须 --ckpt 指向训练权重")
            import torch
            sd = torch.load(ckpt, map_location="cpu")
            obs_dim, act_dim = sd["obs_dim"], sd["act_dim"]
            agent = build_agent("ppo", obs_dim, act_dim, cfg, seed=0)
            agent.load(ckpt)
            if obs_dim != env.obs_dim or act_dim != env.act_dim:
                raise SystemExit(
                    f"checkpoint 维度 (obs={obs_dim}, act={act_dim}) 与当前环境 "
                    f"(obs={env.obs_dim}, act={env.act_dim}) 不符——"
                    f"PPO 只能评训练时的 K（见 train.py 头注释）")
            out.append(AgentPolicy(agent, name="PPO"))
        elif name == "even":
            out.append(EvenPolicy())
        elif name == "tilted":
            out.append(TiltedEvenPolicy())
        elif name == "greedy":
            out.append(SNRGreedyPolicy())
        elif name == "random":
            out.append(RandomPolicy(seed=cfg["experiment"].get("seed", 0)))
        elif name == "model":
            out.append(ModelBasedPolicy())
        else:
            raise SystemExit(f"未知策略名：{name}")
    return out


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)

    names = [p.strip().lower() for p in args.policies.split(",") if p.strip()]
    if args.methods.strip().lower() == "all":
        methods = list(RSMAV2XEnv.ALL_METHODS)
    else:
        methods = [METHOD_ALIAS[m.strip().lower()] for m in args.methods.split(",") if m.strip()]
    Ks = [int(k) for k in args.Ks.split(",") if k.strip()]
    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds.strip() else [args.seed])
    speeds = [None if s.strip().lower() == "none" else float(s)
              for s in args.speeds.split(",") if s.strip()]

    # 先建一个 env 确认维度（ppo 维度检查在 build_policies 里）
    env = RSMAV2XEnv(cfg, seed=seeds[0])
    env.reset(Ks[0], speeds[0])
    policies = build_policies(names, cfg, args.ckpt, env)
    print(f"[eval] 策略={[p.name for p in policies]}  方法={methods}")
    print(f"[eval] K={Ks}  车速={speeds}  步数/格点={args.steps}  "
          f"seeds={seeds}（共 {len(seeds)} 组信道）")

    rows = []
    for K in Ks:
        for speed in speeds:
            for policy in policies:
                for method in methods:
                    for seed in seeds:
                        r = evaluate_policy(policy, cfg, K, speed, method,
                                            steps=args.steps, seed=seed,
                                            freeze=True)
                        rows.append(r)
                        print(f"  K={K:2d} v={-1 if speed is None else speed:>3.0f} "
                              f"s={seed:<4d} {policy.name:8s} {method:9s}  "
                              f"reward={r['reward']:7.3f} uok={r['uok_rate']:.2f}  "
                              f"s_se={r['s_se']:8.1f} min_sat={r['min_sat']:.2f}",
                              flush=True)

    out_dir = results_dir(cfg, args.tag)
    write_rows_csv(os.path.join(out_dir, "eval.csv"), rows)
    print(f"[eval] 完成 {len(rows)} 行 → {out_dir}\\eval.csv")

    # ---- 多 seed 时额外给"跨信道均值±标准差"：论文表格直接用这张 ----
    if len(seeds) > 1:
        summary = summarize_rows(rows,
                                 ["method", "policy", "K", "speed_kmh"],
                                 ["reward", "uok_rate", "s_se", "min_sat", "jain",
                                  "fid", "delay_ms", "violation"])
        write_rows_csv(os.path.join(out_dir, "eval_summary.csv"), summary)
        print(f"[eval] 汇总 → {out_dir}\\eval_summary.csv（{len(summary)} 行）")
        print(f"\n{'method':9s} {'policy':8s} {'K':>2s}  "
              f"{'reward (mean±std)':>20s}  {'uok (mean±std)':>17s}")
        for s in summary:
            print(f"{s['method']:9s} {s['policy']:8s} {int(s['K']):2d}  "
                  f"{s['reward_mean']:8.3f}±{s['reward_std']:.3f}      "
                  f"{s['uok_rate_mean']:6.3f}±{s['uok_rate_std']:.3f}")
    return 0


def summarize_rows(rows: list[dict], group_keys: list[str],
                   metric_keys: list[str]) -> list[dict]:
    """按 group_keys 分组，对 metric_keys 求均值/标准差，输出扁平 dict 列表。"""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    out = []
    for gk, sub in groups.items():
        rec = {k: v for k, v in zip(group_keys, gk)}
        rec["n_seeds"] = len(sub)
        for m in metric_keys:
            vals = np.array([float(x[m]) for x in sub])
            rec[f"{m}_mean"] = float(vals.mean())
            rec[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
