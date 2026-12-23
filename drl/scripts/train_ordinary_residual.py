# -*- coding: utf-8 -*-
"""train_ordinary_residual.py —— κ=0 普通静态 DRL + 复数波束残差动作训练入口。

只读复用：
  · scripts/train_ordinary_static.py 的 OrdinaryStaticEnv（κ=0 不可行分支 rc0 修复；
    其 step_ctx 已将 residual 传给 hdrl.common.build_W）；
  · hdrl/ppo.py 的 PPOTrainer / hdrl/env.py 的 lower_transform（按
    beam_residual_scale 自动把下层动作从 25 维解码为 97 维）。
本脚本只做三件事（不改共享 hdrl/）：
  1. 用 cfg.train.beam_residual_scale 构造 97 维下层策略（PPOTrainer 自动处理）；
  2. 可选部分 warm start：从旧 25 维静态 ckpt 迁移 trunk/upper/lower 前 25 行
     输出/log_std/critic；新增 72 维残差输出行零初始化（初始确定性策略与
     静态 ckpt 逐位一致），残差 log_std 置 --res-log-std（默认 -1.5）；
     scratch 时残差 log_std 同样置 --res-log-std，其余随机初始化；
  3. 带墙钟预算的分块训练（每次 train(val_every) 个 iter，保持验证/早停/
     选模节奏与静态训练一致），写 train_meta.json。

用法（在 drl/ 下）：
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_residual.py ^
      --cfg configs\\drl_ordinary_residual.yaml --out ordinary_residual_warm ^
      --warm-start runs\\ordinary_static\\ckpt_best.pt --iters 500 --max-seconds 480
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_residual.py ^
      --cfg configs\\drl_ordinary_residual.yaml --out ordinary_residual_scratch ^
      --iters 500 --max-seconds 480
产物：runs/<out>/ckpt_latest.pt、ckpt_best.pt、train_log.csv、train_meta.json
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

import torch  # noqa: E402
import yaml  # noqa: E402

from hdrl.common import CellSpec  # noqa: E402
import hdrl.ppo as ppo_mod  # noqa: E402
from hdrl.ppo import PPOTrainer  # noqa: E402
from train_ordinary_static import OrdinaryStaticEnv, _describe_action  # noqa: E402


def warm_start_zero_residual(model, ckpt_path, res_log_std):
    """把旧 1+3K=25 维下层策略部分迁移到 1+3K+2(K+1)M=97 维策略。

    - trunk / upper.* / 形状相同的张量：逐位复制；
    - lower.mu.weight（[97,128] ← [25,128]）：前 25 行复制，后 72 行置 0；
    - lower.mu.bias（[97] ← [25]）：前 25 维复制，后 72 维置 0；
    - lower.log_std（[97] ← [25]）：前 25 维复制，后 72 维置 res_log_std；
    - 其余（如有）必须形状相同，否则报错。
    初始确定性动作：残差 μ=0 → 与源静态策略完全相同。
    """
    ck = torch.load(ckpt_path, map_location="cpu")
    src = ck["model"]
    dst = model.state_dict()
    actions = {}
    with torch.no_grad():
        for name, d in dst.items():
            if name not in src:
                raise KeyError(f"warm start: source missing {name}")
            s = src[name]
            if s.shape == d.shape:
                d.copy_(s)
                actions[name] = "copy"
                continue
            if name == "lower.mu.weight" and s.dim() == 2 and d.dim() == 2:
                if s.shape[1] != d.shape[1] or s.shape[0] > d.shape[0]:
                    raise ValueError(f"{name}: cannot merge {tuple(s.shape)} -> {tuple(d.shape)}")
                d.zero_()
                d[: s.shape[0]].copy_(s)
                actions[name] = f"copy rows [0:{s.shape[0]}), zero rows [{s.shape[0]}:{d.shape[0]})"
                continue
            if name == "lower.mu.bias" and s.dim() == 1 and d.dim() == 1:
                d.zero_()
                d[: s.shape[0]].copy_(s)
                actions[name] = f"copy [0:{s.shape[0]}), zero [{s.shape[0]}:{d.shape[0]})"
                continue
            if name == "lower.log_std" and s.dim() == 1 and d.dim() == 1:
                d[: s.shape[0]].copy_(s)
                d[s.shape[0]:].fill_(float(res_log_std))
                actions[name] = (
                    f"copy [0:{s.shape[0]}), set [{s.shape[0]}:{d.shape[0]})={res_log_std}"
                )
                continue
            raise ValueError(f"warm start: incompatible shape for {name}: {tuple(s.shape)} -> {tuple(d.shape)}")
    info = {
        "path": os.path.abspath(ckpt_path),
        "source_spec": ck.get("spec"),
        "source_iter": int(ck.get("iter", -1)),
        "source_lower_dim": int(src["lower.log_std"].shape[0]),
        "target_lower_dim": int(dst["lower.log_std"].shape[0]),
        "res_dims_zero_init": int(dst["lower.log_std"].shape[0] - src["lower.log_std"].shape[0]),
        "res_log_std": float(res_log_std),
        "actions": actions,
    }
    return ck, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfg", default=os.path.join(_DRL, "configs", "drl_ordinary_residual.yaml")
    )
    ap.add_argument("--out", default=None, help="run 目录名（默认 cfg tag）")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warm-start", default=None, help="旧 25 维静态 ckpt（仅迁移兼容部分）")
    ap.add_argument("--res-log-std", type=float, default=-1.5,
                    help="新增 72 维残差动作的初始 log_std（默认 -1.5 → σ≈0.223，限制开局扰动）")
    ap.add_argument("--lr-policy", type=float, default=None)
    ap.add_argument("--lr-critic", type=float, default=None)
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help=">0 时到墙钟预算即停止（在 val_every 块边界检查，仍保存 ckpt）")
    ap.add_argument("--no-warm-critic", action="store_true")
    ap.add_argument("--freeze-base", action="store_true",
                    help="诊断用：冻结 trunk/upper/下层前 25 维输出与 log_std，只训练 72 维残差头"
                         "（确定性基准动作保持与 warm ckpt 逐位一致；critic 照常训练）")
    args = ap.parse_args()

    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    for key, val in (
        ("lr_policy", args.lr_policy), ("lr_critic", args.lr_critic),
        ("ent_coef", args.ent_coef), ("target_kl", args.target_kl),
        ("epochs", args.epochs), ("batch", args.batch), ("val_every", args.val_every),
    ):
        if val is not None:
            cfg["ppo"][key] = int(val) if key in ("epochs", "batch", "val_every") else float(val)
    spec = CellSpec(**cfg["cell"])
    if float(spec.kappa) != 0.0:
        raise SystemExit(f"[ordinary-residual] kappa={spec.kappa} != 0; κ=0 only")
    scale = float(cfg["train"].get("beam_residual_scale", 0.0))
    if scale == 0.0:
        raise SystemExit("[ordinary-residual] cfg.train.beam_residual_scale must be >0")
    tag = args.out or cfg.get("tag") or "ordinary_residual"
    run_dir = os.path.join(_DRL, "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    iters = int(args.iters or cfg["ppo"]["iters"])
    val_every = max(1, int(cfg["ppo"]["val_every"]))

    # 让共享 PPOTrainer 在本进程内构造 κ=0 修复版环境（不改共享文件）。
    ppo_mod.HybridRSMAEnv = OrdinaryStaticEnv

    expected_lower = 1 + 3 * int(spec.K) + 2 * (int(spec.K) + 1) * int(spec.M)
    print(
        f"[ordinary-residual] spec={spec.tag} run={run_dir} iters={iters} "
        f"rollout={cfg['ppo']['rollout']} kappa={spec.kappa} scale={scale} "
        f"lower_dim_expected={expected_lower}",
        flush=True,
    )
    trainer = PPOTrainer(spec, cfg, run_dir, seed=args.seed)
    if int(trainer.env.lower_dim) != expected_lower:
        raise SystemExit(
            f"[ordinary-residual] env.lower_dim={trainer.env.lower_dim} != {expected_lower}"
        )

    warm_info = None
    if args.warm_start:
        wpath = args.warm_start
        if not os.path.isabs(wpath):
            wpath = os.path.join(_DRL, wpath)
        ck, warm_info = warm_start_zero_residual(trainer.model, wpath, args.res_log_std)
        if not args.no_warm_critic:
            try:
                trainer.critic.load_state_dict(ck["critic"], strict=True)
                warm_info["critic_loaded"] = True
            except Exception as e:  # noqa: BLE001
                warm_info["critic_loaded"] = False
                warm_info["critic_error"] = str(e)
        print(f"[ordinary-residual] warm start: {json.dumps(warm_info, ensure_ascii=False)}", flush=True)
        # 记录零初始化检查：残差输出均值应精确为 0
        with torch.no_grad():
            mu_w = trainer.model.lower.mu.weight[25:]
            mu_b = trainer.model.lower.mu.bias[25:]
        print(
            f"[ordinary-residual] residual head init |W|max={float(mu_w.abs().max()):.3g} "
            f"|b|max={float(mu_b.abs().max()):.3g} "
            f"res_log_std={float(trainer.model.lower.log_std[25:].detach().mean()):.4f}",
            flush=True,
        )
    else:
        with torch.no_grad():
            trainer.model.lower.log_std[25:].fill_(float(args.res_log_std))
        warm_info = {
            "path": None,
            "init": "scratch (random default)",
            "res_log_std": float(args.res_log_std),
            "reason": "no --warm-start; lower_dim=97 random init",
        }
        print(f"[ordinary-residual] scratch init, res_log_std={args.res_log_std}", flush=True)

    print(f"[ordinary-residual] policy before training: {_describe_action(trainer.model)}", flush=True)

    frozen_info = None
    if args.freeze_base:
        # 只允许新增 72 维残差输出权重/偏置/残差 log_std 获得梯度；所有旧参数（含
        # 上限策略、下层 trunk 与前 25 维输出）梯度置零 → 确定性基准动作不变。
        base_dim = 1 + 3 * int(spec.K)

        def _mask_res_rows(g, n0=base_dim):
            h = g.clone()
            h[:n0] = 0.0
            return h

        frozen_names = []
        res_names = []
        for name, prm in trainer.model.named_parameters():
            if name in ("lower.mu.weight", "lower.mu.bias", "lower.log_std"):
                prm.register_hook(_mask_res_rows)
                res_names.append(name)
            else:
                prm.register_hook(lambda g: torch.zeros_like(g))
                frozen_names.append(name)
        frozen_info = {
            "enabled": True,
            "trainable": res_names,
            "frozen": frozen_names,
            "note": "grad hooks: non-residual model params get zero grad; residual rows [base_dim:] kept",
            "base_dim": base_dim,
        }
        print(f"[ordinary-residual] freeze-base enabled: trainable={res_names}", flush=True)

    t0 = time.time()
    deadline = (time.time() + float(args.max_seconds)) if args.max_seconds and args.max_seconds > 0 else None
    remaining = iters
    while remaining > 0 and not trainer.early_stopped:
        if deadline is not None and time.time() >= deadline:
            print(
                f"[ordinary-residual] wall-clock budget {args.max_seconds:.0f}s reached at "
                f"iter {trainer.iter} ({remaining} iters skipped)",
                flush=True,
            )
            break
        chunk = min(val_every, remaining)
        before = trainer.iter
        # train(chunk) 内部在 iter%val_every==0 或 chunk 末尾验证；chunk=val_every
        # 时验证/早停/选模节奏与一次性 train(iters) 完全一致。
        trainer.train(chunk)
        remaining -= trainer.iter - before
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
        "max_seconds": float(args.max_seconds),
        "warm_start": warm_info,
        "freeze_base": frozen_info,
        "beam_residual_scale": scale,
        "lower_dim": int(trainer.env.lower_dim),
        "res_dims": int(trainer.env.n_res_dims),
        "res_log_std_init": float(args.res_log_std),
        "cfg": cfg,
        "spec": spec.__dict__,
        "torch_threads": int(torch.get_num_threads()),
        "policy_after_training": _describe_action(trainer.model),
        "policy_after_training_residual_log_std_mean": float(
            trainer.model.lower.log_std[25:].detach().clamp(-3.0, 1.0).mean().item()
        ),
        "policy_after_training_residual_sd_mean": float(
            torch.exp(trainer.model.lower.log_std[25:].detach().clamp(-3.0, 1.0)).mean().item()
        ),
    }
    with open(os.path.join(run_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(
        f"[ordinary-residual] done iters={trainer.iter} in {elapsed:.0f}s "
        f"best_val={trainer.best_val:.4f} best_iter={trainer.best_iter} "
        f"early_stopped={trainer.early_stopped} res_sd_mean={meta['policy_after_training_residual_sd_mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
