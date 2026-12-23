# -*- coding: utf-8 -*-
"""train_ordinary_static.py —— κ=0 普通 PSCom-RSMA 静态单时隙 PPO 训练入口。

为什么需要独立入口（不改共享 hdrl/）：
  1. run_kappa 旧任务 main_v3 是 κ=0.5 共享语义目标；本脚本训练 κ=0 普通目标
     （sum semantic rate，无共享预留）。两者观测/动作/网络结构完全相同
     （v1 obs, MLP 128, K=8, M=4 → state 29 / upper 8 / lower 25）。
  2. 共享 hdrl.env.HybridRSMAEnv.step_ctx 在"不可行"分支读取 ev["rc0"]，
     但 κ=0 时 evaluate_rsma_b 委托给 evaluate_rsma，返回里没有 rc0（只有
     r_0c；语义上 rc0 = κ·s_bar·ρ_c ≡ 0）。因此 κ=0 采样一旦出现不可行动作
     就会 KeyError——而 PPO 早期探索必然出现不可行动作。这里用子类
     OrdinaryStaticEnv 复现同一奖励，只把 rc0 取 0.0；可行样本的奖励与共享
     env 逐位一致（同一 evaluate / 同一罚项公式）。
  3. 可选从 main_v3 的 κ=0.5 checkpoint 迁移策略网络权重（warm start），
     绕过 scripts/train.py 的 cell 一致性校验；必须用 κ=0 奖励重新训练，
     所有评估都在 κ=0 上进行。

用法（在 drl/ 下）：
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_static.py ^
      --cfg configs\\drl_ordinary_static.yaml --out ordinary_static_scratch
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_static.py ^
      --cfg configs\\drl_ordinary_static.yaml --out ordinary_static_warm ^
      --warm-start runs\\main_v3\\ckpt_best.pt
产物：runs/<out>/ckpt_latest.pt、ckpt_best.pt、train_log.csv、train_meta.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import torch  # noqa: E402

from hdrl.common import CellSpec, build_W, evaluate, semantic_solver  # noqa: E402
from hdrl.env import HybridRSMAEnv, lower_transform  # noqa: E402
import hdrl.ppo as ppo_mod  # noqa: E402
from hdrl.ppo import PPOTrainer  # noqa: E402


class OrdinaryStaticEnv(HybridRSMAEnv):
    """κ=0 静态单时隙环境：与 HybridRSMAEnv 相同，仅修复不可行分支的 rc0。

    可行分支：与父类逐位一致（同 step_ctx 代码）。
    不可行分支：κ=0 时 rc0≡0（κ·s̄·ρ_c=0），用 ev["r_0c"] 作为公共容量预算；
    其余罚项（short_a / short_c / infeasible_penalty / violation_coef / cap）
    与父类一致，reward = sum_c_mbps/scale - penalty。
    """

    def step_ctx(self, ctx, rho, p_c, beta, alpha_mix, mix, residual=None):
        spec, p = self.spec, self.p
        rho = np.asarray(rho, dtype=float).reshape(-1)
        Pcomp = semantic_solver.pcomp_b(
            p, rho, float(spec.kappa), float(spec.rho_c)
        )
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        W = build_W(
            ctx["mrt"],
            ctx["rzf"],
            p_c,
            beta,
            alpha_mix,
            mix,
            Ptx,
            residual=residual,
            residual_scale=self.beam_residual_scale,
        )
        ev = evaluate(ctx["h"], W, rho, p, spec)
        rc = self.reward_cfg
        r = float(ev["sum_c_mbps"]) / float(rc["scale_mbps"])
        if not ev["feasible"]:
            # κ=0: rc0 = κ·s̄·ρ_c = 0；evaluate_rsma 只返回 r_0c。
            rc0 = float(ev.get("rc0", 0.0))
            budget = float(ev["r_0c"]) - rc0
            a_sum = float(np.sum(np.maximum(np.asarray(ev["a"]), 0.0)))
            short_a = max(0.0, a_sum - budget) / 1e6
            short_c = (
                float(
                    np.sum(
                        np.maximum(
                            float(p.c_min) - np.asarray(ev["c"], dtype=float), 0.0
                        )
                    )
                )
                / 1e6
            )
            r -= float(rc["infeasible_penalty"]) + float(rc["violation_coef"]) * min(
                short_a + short_c, float(rc["violation_cap"])
            )
        info = {
            "sum_c_mbps": float(ev["sum_c_mbps"]),
            "feasible": bool(ev["feasible"]),
            "pcf": float(ev["p_c"]) / max(float(ev["tx_power"]), 1e-30),
            "rho_mean": float(np.mean(rho)),
            "P_comp_w": float(Pcomp),
            "tx_power_w": float(ev["tx_power"]),
            "W": W,
            "ev": ev,
        }
        return float(r), info


def _describe_action(model):
    with torch.no_grad():
        sd_u = torch.exp(model.upper.log_std.clamp(-3.0, 1.0)).numpy()
        sd_l = torch.exp(model.lower.log_std.clamp(-3.0, 1.0)).numpy()
    return {
        "upper_log_std_mean": float(model.upper.log_std.mean().item()),
        "upper_sd_mean": float(sd_u.mean()),
        "lower_log_std_mean": float(model.lower.log_std.mean().item()),
        "lower_sd_mean": float(sd_l.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfg", default=os.path.join(_DRL, "configs", "drl_ordinary_static.yaml")
    )
    ap.add_argument("--out", default=None, help="run 目录名（默认 cfg 的 tag）")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--warm-start",
        default=None,
        help="只加载策略网络 model 权重的旧 checkpoint（如 runs/main_v3/ckpt_best.pt）",
    )
    ap.add_argument(
        "--warm-critic",
        action="store_true",
        help="warm start 时同时加载 critic 权重（默认只迁移 actor）",
    )
    ap.add_argument(
        "--reset-logstd",
        type=float,
        default=None,
        help="warm start 后把两个 actor 的 log_std 重置为该值（如 -1.0）",
    )
    ap.add_argument(
        "--lr-policy", type=float, default=None, help="覆盖 cfg.ppo.lr_policy"
    )
    ap.add_argument(
        "--lr-critic", type=float, default=None, help="覆盖 cfg.ppo.lr_critic"
    )
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 cfg.ppo.epochs")
    ap.add_argument("--batch", type=int, default=None, help="覆盖 cfg.ppo.batch")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument(
        "--threads", type=int, default=0, help="torch CPU 线程数（0=库默认）"
    )
    ap.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help=">0 时到墙钟预算即停止训练（在 iter 边界检查，仍会保存 ckpt）",
    )
    args = ap.parse_args()

    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    for key, val in (
        ("lr_policy", args.lr_policy),
        ("lr_critic", args.lr_critic),
        ("ent_coef", args.ent_coef),
        ("target_kl", args.target_kl),
        ("epochs", args.epochs),
        ("batch", args.batch),
        ("val_every", args.val_every),
    ):
        if val is not None:
            cfg["ppo"][key] = int(val) if key in ("epochs", "batch", "val_every") else float(val)
    spec = CellSpec(**cfg["cell"])
    if float(spec.kappa) != 0.0:
        raise SystemExit(
            f"[ordinary-static] cfg cell.kappa={spec.kappa} != 0.0; this entry is κ=0 only"
        )
    tag = args.out or cfg.get("tag") or "ordinary_static"
    run_dir = os.path.join(_DRL, "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    iters = int(args.iters or cfg["ppo"]["iters"])

    # 让共享 PPOTrainer 在本进程内构造 κ=0 修复版环境（不改共享文件）。
    ppo_mod.HybridRSMAEnv = OrdinaryStaticEnv

    print(
        f"[ordinary-static] spec={spec.tag} run={run_dir} iters={iters} "
        f"rollout={cfg['ppo']['rollout']} kappa={spec.kappa}",
        flush=True,
    )
    trainer = PPOTrainer(spec, cfg, run_dir, seed=args.seed)

    warm_info = None
    if args.warm_start:
        wpath = args.warm_start
        if not os.path.isabs(wpath):
            wpath = os.path.join(_DRL, wpath)
        ck = torch.load(wpath, map_location="cpu")
        src_spec = ck.get("spec", {})
        # 只迁移策略网络；观测/动作维度必须一致（同 K/M、同为 v1 obs 的 MLP）
        missing, unexpected = trainer.model.load_state_dict(ck["model"], strict=True)
        if args.warm_critic:
            trainer.critic.load_state_dict(ck["critic"], strict=True)
        if args.reset_logstd is not None:
            with torch.no_grad():
                trainer.model.upper.log_std.fill_(float(args.reset_logstd))
                trainer.model.lower.log_std.fill_(float(args.reset_logstd))
        warm_info = {
            "path": wpath,
            "source_spec": src_spec,
            "source_iter": int(ck.get("iter", -1)),
            "loaded": "model" + ("+critic" if args.warm_critic else ""),
            "reset_logstd": args.reset_logstd,
            "missing": list(missing),
            "unexpected": list(unexpected),
        }
        print(f"[ordinary-static] warm start from {wpath}: {warm_info}", flush=True)

    print(
        f"[ordinary-static] policy before training: {_describe_action(trainer.model)}",
        flush=True,
    )

    t0 = time.time()
    # 时间预算：用包装器在 iter 边界检查；不复制 PPOTrainer.train 主循环。
    if args.max_seconds and args.max_seconds > 0:
        orig_train = trainer.train
        deadline = [time.time() + float(args.max_seconds)]

        def _train_budgeted(n):
            # PPOTrainer.train 一次调用会跑完 n iters；为可中断，按 1 iter 步进。
            remaining = int(n)
            while remaining > 0 and time.time() < deadline[0]:
                orig_train(1)
                remaining -= 1
            if remaining > 0:
                print(
                    f"[ordinary-static] wall-clock budget {args.max_seconds:.0f}s reached "
                    f"at iter {trainer.iter} ({remaining} iters skipped)",
                    flush=True,
                )

        _train_budgeted(iters)
    else:
        trainer.train(iters)
    elapsed = time.time() - t0
    meta = {
        "tag": tag,
        "run_dir": run_dir,
        "iters_requested": iters,
        "iters_done": int(trainer.iter),
        "best_iter": int(trainer.best_iter),
        "best_val": float(trainer.best_val),
        "early_stopped": bool(trainer.early_stopped),
        "elapsed_s": round(float(elapsed), 1),
        "warm_start": warm_info,
        "cfg": cfg,
        "spec": spec.__dict__,
        "torch_threads": int(torch.get_num_threads()),
        "policy_after_training": _describe_action(trainer.model),
    }
    with open(os.path.join(run_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(
        f"[ordinary-static] done iters={trainer.iter} in {elapsed:.0f}s "
        f"best_val={trainer.best_val:.4f} best_iter={trainer.best_iter} "
        f"early_stopped={trainer.early_stopped}",
        flush=True,
    )
    print(f"[ordinary-static] policy after training: {_describe_action(trainer.model)}", flush=True)


if __name__ == "__main__":
    main()
