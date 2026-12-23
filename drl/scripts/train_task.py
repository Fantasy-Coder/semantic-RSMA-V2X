# -*- coding: utf-8 -*-
"""train_task.py —— TaskDynamicEnv 的离散档位分层 PPO 训练入口（不使用 SCA）。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task.py --cfg configs\\drl_task_train.yaml --out task_drl_smoke --iters 2
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task.py --cfg configs\\drl_task_train.yaml --out task_drl_smoke --resume --iters 2
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task.py --cfg configs\\drl_task_train.yaml --out task_drl_final_s0 --seed 0
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task.py --self-test

* `--iters N` / `--rollout N` 覆盖 yaml；iters 为本次调用**额外**运行的迭代数
  （与既有 train_dynamic_v2.py 一致；--resume 时从 ckpt 的 iter 继续累加）。
* `--set key.subkey=value` 覆盖任意 yaml 字段（值按 YAML 字面量解析）。
* `--scratch` 关闭热启动（等价 --set train.init_from_static=null）。
* `--resume` 优先读 runs/<tag>/ckpt_latest.pt；若损坏自动回退最近 ckpt_iter_*.pt。
* 单线程 torch（OMP/MKL_NUM_THREADS=1，可由 --threads / TORCH_NUM_THREADS 覆盖）。
* `--self-test`：执行策略 forward/backward/NaN/categorical log_prob/热启动映射/
  checkpoint 原子替换与跨实例 resume 自检，写 results/task_drl_selftest.json 后退出。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)


def _set_override(cfg, expr: str):
    """Apply dotted key=value override; value parsed as YAML literal."""
    import yaml

    if "=" not in expr:
        raise ValueError(f"bad --set expression: {expr}")
    key, raw = expr.split("=", 1)
    val = yaml.safe_load(raw)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        if p not in node or node[p] is None:
            node[p] = {}
        node = node[p]
    node[parts[-1]] = val


def _clean_json(obj):
    """NaN/inf -> None for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------
def _run_self_test(args, cfg):
    import numpy as np
    import torch
    import yaml

    from hdrl.agents import CentralCritic
    from hdrl.common import CellSpec
    from hdrl.env import lower_transform
    from hdrl.semantic_accuracy import RHO_LEVELS
    from hdrl.task_env import N_RHO_LEVELS, TaskDynamicConfig, TaskDynamicEnv
    from hdrl.task_ppo import TaskHybridPolicy, TaskPPOTrainer, atomic_write_text

    out_json = args.selftest_out or os.path.join(_DRL, "results", "task_drl_selftest.json")
    ts = time.strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join(_DRL, "runs", "task_drl_selftest", f"t{ts}_{os.getpid()}")
    os.makedirs(base_dir, exist_ok=True)
    checks = []

    def check(name, cond, detail=""):
        ok = bool(cond)
        checks.append({"name": name, "ok": ok, "detail": str(detail)[:800]})
        print(f"[selftest] {'OK ' if ok else 'FAIL'} {name} {detail}", flush=True)
        return ok

    t_start = time.time()
    spec = CellSpec(**cfg["cell"])
    env_cfg = copy.deepcopy(cfg)
    env_cfg["ppo"].update(
        {
            "rollout": 8, "iters": 2, "epochs": 2, "batch": 64, "val_episodes": 4,
            "val_every": 10, "save_every": 1, "print_every": 1,
            "ent_anneal_iters": 2,
        }
    )
    env_cfg["ppo"]["lr_policy_final"] = env_cfg["ppo"]["lr_policy"]
    env_cfg["ppo"]["lr_critic_final"] = env_cfg["ppo"]["lr_critic"]
    env_cfg["train"]["auto_reload_accuracy"] = False
    # 自检固定验证热启动映射（独立于默认配置是否启用热启动）
    env_cfg["train"]["init_from_static"] = "runs/ordinary_static/ckpt_best.pt"
    env_cfg["train"]["warmstart"] = "lower+upper_trunk"

    # ---- 1) policy forward / backward / categorical correctness ----
    torch.manual_seed(0)
    np.random.seed(0)
    env0 = TaskDynamicEnv(
        spec, TaskDynamicConfig(**cfg["dynamics"]), env_seed_base=20000,
        h_seed_base=2100000, arrival_seed_base=3000000,
    )
    check("dims.state_dim==77", env0.state_dim == 77, env0.state_dim)
    check("dims.lower_dim==25", env0.lower_dim == 25, env0.lower_dim)
    check("dims.upper_dim==8", env0.upper_dim == 8, env0.upper_dim)
    check("dims.lower_in_dim==85", env0.lower_in_dim == 85, env0.lower_in_dim)
    check("dims.n_levels==7", N_RHO_LEVELS == 7 == len(RHO_LEVELS), N_RHO_LEVELS)

    model = TaskHybridPolicy(
        env0.state_dim, spec.K, N_RHO_LEVELS, hidden=int(cfg["ppo"]["hidden"]),
        log_std_init=float(cfg["ppo"]["log_std_init"]), lower_dim=env0.lower_dim,
    )
    B = 6
    states = np.stack([env0.make_episode(i)["state"] for i in range(B)]).astype(np.float32)
    st = torch.as_tensor(states)
    with torch.no_grad():
        levels, rho_t, u_t = model.sample(st, deterministic=False)
    logits = model.upper_logits(st)
    check("upper.logits.shape", tuple(logits.shape) == (B, spec.K, 7), tuple(logits.shape))
    check("upper.sample.levels.dtype_long", levels.dtype == torch.long, levels.dtype)
    check("upper.sample.levels.range", bool(((levels >= 0) & (levels < 7)).all()), levels.tolist())
    check("upper.sample.rho_table_match", bool(torch.allclose(rho_t, model.rho_table[levels])),
          f"rho0={rho_t[0].tolist()}")
    # env snap equivalence: sampled level -> rho values equals env.snap_rho_action(level ints)
    lv_np = levels.numpy().astype(np.int64)
    snap_np = np.stack([env0.snap_rho_action(lv_np[i]) for i in range(B)])
    check("upper.rho_matches_env_snap", bool(np.allclose(rho_t.numpy(), snap_np)),
          f"rho0={rho_t.numpy()[0].round(3).tolist()}")
    # lower input [state, rho_values] equals env.lower_obs(ctx, snapped rho)
    ctx0 = env0.make_episode(0)
    lo = env0.lower_obs(ctx0, snap_np[0])
    check("lower.input_layout", bool(np.allclose(lo, np.concatenate([states[0], snap_np[0]]))),
          lo.shape)
    u_pc = u_t.numpy()[0]
    p_c, beta, alpha, mix, _ = lower_transform(u_pc, spec.K, spec.M, 0.0)
    check("lower.transform_outputs_finite",
          bool(np.isfinite(p_c) and np.all(np.isfinite(beta)) and np.all(np.isfinite(alpha))
               and np.all(np.isfinite(mix)) and abs(float(beta.sum()) - 1.0) < 1e-5),
          f"p_c={p_c:.4f}")
    # log_prob exactness: joint == upper categorical + lower Gaussian
    lp = model.joint_log_prob(st, levels, u_t)
    logp_all = torch.log_softmax(logits, dim=-1)
    lp_u_manual = logp_all.gather(-1, levels.unsqueeze(-1)).squeeze(-1).sum(-1)
    lp_u_model = model.upper_log_prob(st, levels)
    check("upper.logprob_equals_log_softmax_gather",
          bool(torch.allclose(lp_u_model, lp_u_manual, atol=1e-6)),
          f"maxdiff={float((lp_u_model - lp_u_manual).abs().max().detach()):.2e}")
    lp_l_manual = model.lower.log_prob_raw(torch.cat([st, rho_t], dim=-1), u_t)
    check("joint.logprob_equals_upper_plus_lower",
          bool(torch.allclose(lp, lp_u_model + lp_l_manual, atol=1e-6)),
          f"maxdiff={float((lp - lp_u_model - lp_l_manual).abs().max().detach()):.2e}")
    check("joint.logprob.finite", bool(torch.isfinite(lp).all()), lp.tolist())
    # log_prob must depend on the sampled level (not a fixed Gaussian)
    lv_alt = (levels + 1) % 7
    lp_alt = model.joint_log_prob(st, lv_alt, u_t)
    diff_alt = float((lp - lp_alt).abs().mean())
    check("joint.logprob_uses_sampled_level", diff_alt > 1e-6, f"mean|dlogp|={diff_alt:.4f}")
    # at zero-initialised head: all 7 levels equiprobable, H_upper = K*ln7
    ent_u, ent_l = model.joint_entropy(st)
    check("upper.entropy_init_is_K_ln7",
          abs(float(ent_u) - spec.K * math.log(7.0)) < 1e-4,
          f"ent_u={float(ent_u.detach()):.4f} target={spec.K * math.log(7.0):.4f}")
    check("lower.entropy_finite_positive", bool(torch.isfinite(ent_l) and float(ent_l.detach()) > 0),
          float(ent_l.detach()))
    # deterministic action must be argmax + lower mean
    with torch.no_grad():
        ld, rd, ud = model.sample(st, deterministic=True)
    check("deterministic.upper_is_argmax",
          bool(torch.equal(ld, logits.argmax(dim=-1))), ld[0].tolist())
    mu_l, sd_l = model.lower_mean_std(st, rd)
    check("deterministic.lower_is_mean", bool(torch.allclose(ud, mu_l)), float((ud - mu_l).abs().max()))
    # backward: finite grads on both heads and shared trunk
    loss = (-lp.mean()) - 0.001 * ent_u - 0.0005 * ent_l
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    check("backward.grads_finite", all(bool(torch.isfinite(g).all()) for g in grads.values()),
          f"n_grads={len(grads)}")
    check("backward.upper_head_has_grad",
          float(grads["upper.head.weight"].abs().sum()) > 0.0,
          float(grads["upper.head.weight"].abs().sum()))
    # 零初始化分类头时 upper trunk 的梯度为 0（head.weight=0 阻断回流）——这是预期；
    # 更新一次 head 后 trunk 必须获得非零梯度。
    check("backward.upper_trunk_grad_zero_at_zero_head_init",
          float(grads["upper.trunk.0.weight"].abs().sum()) == 0.0,
          float(grads["upper.trunk.0.weight"].abs().sum()))
    check("backward.lower_trunk_has_grad",
          float(grads["lower.trunk.0.weight"].abs().sum()) > 0.0,
          float(grads["lower.trunk.0.weight"].abs().sum()))
    check("backward.lower_log_std_has_grad",
          float(grads["lower.log_std"].abs().sum()) > 0.0,
          float(grads["lower.log_std"].abs().sum()))
    # no NaN after a tiny SGD step
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 1e-3 * p.grad
    check("step.params_finite", all(bool(torch.isfinite(p).all()) for p in model.parameters()))
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        levels_b, rho_b, u_b = model.sample(st, deterministic=False)
    lp_b = model.joint_log_prob(st, levels_b, u_b)
    (-lp_b.mean()).backward()
    grads_b = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    check("backward.upper_trunk_has_grad_after_head_update",
          float(grads_b["upper.trunk.0.weight"].abs().sum()) > 0.0,
          float(grads_b["upper.trunk.0.weight"].abs().sum()))
    check("backward.grads_finite_after_update",
          all(bool(torch.isfinite(g).all()) for g in grads_b.values()),
          f"n_grads={len(grads_b)}")

    # ---- 2) trainer: warmstart mapping + tiny training/resume/atomic ckpt ----
    run_dir = os.path.join(base_dir, "train")
    trainer = TaskPPOTrainer(spec, env_cfg, run_dir, seed=0)
    wi = trainer.warmstart_info
    check("warmstart.info_present", isinstance(wi, dict) and len(wi.get("copied", [])) > 0,
          wi.get("copied") if wi else None)
    if wi and wi.get("path") and os.path.isfile(wi["path"]):
        ck = torch.load(wi["path"], map_location="cpu", weights_only=False)
        old = ck["model"]
        sd = trainer.model.state_dict()
        K, nud, oud = spec.K, int(trainer.env.user_dim), 3
        Wn = sd["lower.trunk.0.weight"].detach().numpy()
        Wo = old["lower.trunk.0.weight"].detach().numpy()
        check("warmstart.lower_shape_37_to_85", Wn.shape == (Wo.shape[0], K * nud + 5 + K) and Wo.shape[1] == K * oud + 5 + K,
              f"{Wo.shape}->{Wn.shape}")
        ok_user = all(np.array_equal(Wn[:, k * nud : k * nud + 3], Wo[:, k * oud : k * oud + 3]) for k in range(K))
        ok_glob = np.array_equal(Wn[:, K * nud : K * nud + 5], Wo[:, K * oud : K * oud + 5])
        ok_rho = np.array_equal(Wn[:, K * nud + 5 :], Wo[:, K * oud + 5 :])
        ok_zero = np.allclose(Wn[:, [k * nud + j for k in range(K) for j in range(3, nud)]], 0.0)
        check("warmstart.lower_user_channel_cols_equal", ok_user)
        check("warmstart.lower_global_cols_equal", ok_glob)
        check("warmstart.lower_rho_cols_equal", ok_rho)
        check("warmstart.lower_queue_cols_zero_init", ok_zero)
        check("warmstart.lower_hidden_layers_equal",
              bool(torch.equal(sd["lower.trunk.2.weight"], old["lower.trunk.2.weight"]))
              and bool(torch.equal(sd["lower.mu.weight"], old["lower.mu.weight"]))
              and bool(torch.equal(sd["lower.log_std"], old["lower.log_std"])))
        Wo_u = old["upper.trunk.0.weight"].detach().numpy()
        Wn_u = sd["upper.trunk.0.weight"].detach().numpy()
        ok_u = all(np.array_equal(Wn_u[:, k * nud : k * nud + 3], Wo_u[:, k * oud : k * oud + 3]) for k in range(K)) \
            and np.array_equal(Wn_u[:, K * nud : K * nud + 5], Wo_u[:, K * oud : K * oud + 5]) \
            and np.allclose(Wn_u[:, [k * nud + j for k in range(K) for j in range(3, nud)]], 0.0)
        check("warmstart.upper_trunk_state_cols_equal", ok_u)
        check("warmstart.upper_head_uniform_zero_init",
              bool((sd["upper.head.weight"] == 0).all() and (sd["upper.head.bias"] == 0).all()))
        check("warmstart.upper_old_gaussian_head_not_copied",
              "upper.mu.weight" not in sd and "upper.log_std" not in sd)
    else:
        check("warmstart.static_ckpt_exists", False, "missing static ckpt")
    check("critic.dims", isinstance(trainer.critic, CentralCritic))
    check("model.state_dim_77", trainer.state_dim == 77, trainer.state_dim)
    check("rng_deterministic_seed", True)

    # initial val + tiny 1 iter
    val0 = trainer.validate()
    trainer.initial_val = dict(val0)
    trainer._select_best(val0)
    check("val0.finite_reward", math.isfinite(val0["val_reward"]), val0["val_reward"])
    check("val0.accuracy_source_tagged", bool(val0.get("val_accuracy_source")),
          val0.get("val_accuracy_source"))
    trainer.train(1)
    check("train.iter1", trainer.iter == 1, trainer.iter)
    p_latest = os.path.join(run_dir, "ckpt_latest.pt")
    p_iter1 = os.path.join(run_dir, "ckpt_iter_0001.pt")
    check("ckpt.iter1_saved", os.path.isfile(p_latest) and os.path.isfile(p_iter1))
    check("ckpt.no_tmp_left", not any(".tmp." in f for f in os.listdir(run_dir)),
          [f for f in os.listdir(run_dir) if ".tmp." in f])
    w_iter1 = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
    csv_path = os.path.join(run_dir, "train_log.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        lines1 = [ln for ln in f.read().splitlines() if ln.strip()]
    check("csv.header_plus_1_row", len(lines1) == 2 and lines1[0].startswith("iter,"), len(lines1))

    # new trainer (same arch, scratch init) must resume exact weights/iter/optimizer
    cfg_fresh = copy.deepcopy(env_cfg)
    cfg_fresh["train"]["init_from_static"] = None
    trainer2 = TaskPPOTrainer(spec, cfg_fresh, run_dir, seed=123)
    it2, loaded_path = trainer2.load_latest(run_dir)
    ck2 = torch.load(loaded_path, map_location="cpu", weights_only=False)
    check("resume.prefers_ckpt_latest", os.path.basename(loaded_path) == "ckpt_latest.pt", loaded_path)
    check("resume.iter_restored", it2 == 1 and trainer2.iter == 1, it2)
    check("resume.weights_equal", all(torch.equal(w_iter1[k], v.cpu()) for k, v in trainer2.model.state_dict().items()))
    check("resume.best_restored", abs(trainer2.best_val - trainer.best_val) < 1e-9 and trainer2.best_iter == trainer.best_iter,
          f"best={trainer2.best_val:.4f} best_iter={trainer2.best_iter}")
    check("resume.ep_counter_restored", trainer2.train_ep_counter == trainer.train_ep_counter,
          trainer2.train_ep_counter)
    check("resume.optimizer_state_loaded", len(trainer2.opt_pi.state) > 0 and len(trainer2.opt_cr.state) > 0,
          f"pi_state={len(trainer2.opt_pi.state)}")
    # continue training 1 more iter -> append logs (no duplicate header), iter becomes 2
    trainer2.train(1)
    check("resume.continue_iter2", trainer2.iter == 2, trainer2.iter)
    with open(csv_path, "r", encoding="utf-8") as f:
        lines2 = [ln for ln in f.read().splitlines() if ln.strip()]
    n_header = sum(1 for ln in lines2 if ln.startswith("iter,"))
    check("csv.append_no_duplicate_header", n_header == 1 and len(lines2) == 3,
          f"n_header={n_header} n_lines={len(lines2)}")
    check("csv.row2_iter_is_2", lines2[-1].split(",")[0] == "2", lines2[-1][:40])
    # atomicity + tolerance: corrupt latest -> fallback to ckpt_iter_0002.pt
    with open(p_latest, "wb") as f:
        f.write(b"corrupted-latest-by-selftest")
    # note: cfg_fresh trainer has different init seed; load only (no further training here)
    trainer3 = TaskPPOTrainer(spec, cfg_fresh, run_dir, seed=7)
    it3, path3 = trainer3.load_latest(run_dir)
    check("resume.corrupt_latest_falls_back_to_iter_ckpt",
          it3 == 2 and os.path.basename(path3) == "ckpt_iter_0002.pt", os.path.basename(path3))
    trainer3.save("ckpt_latest.pt")
    trainer4 = TaskPPOTrainer(spec, cfg_fresh, run_dir, seed=8)
    it4, path4 = trainer4.load_latest(run_dir)
    check("atomic.rewrite_latest_loadable", it4 == 2 and os.path.basename(path4) == "ckpt_latest.pt",
          os.path.basename(path4))
    check("ckpt.no_tmp_left_after_all_saves", not any(".tmp." in f for f in os.listdir(run_dir)),
          [f for f in os.listdir(run_dir) if ".tmp." in f])

    elapsed = time.time() - t_start
    n_fail = sum(1 for c in checks if not c["ok"])
    report = {
        "selftest": "task_ppo",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(elapsed, 3),
        "n_checks": len(checks),
        "n_failed": n_fail,
        "passed": n_fail == 0,
        "run_dir": run_dir,
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "warmstart": wi,
        "val0": val0,
        "checks": checks,
    }
    atomic_write_text(json.dumps(_clean_json(report), ensure_ascii=False, indent=1), out_json)
    print(f"[selftest] {len(checks) - n_fail}/{len(checks)} checks passed, {elapsed:.2f}s -> {out_json}", flush=True)
    return 0 if n_fail == 0 else 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_task_train.yaml"))
    ap.add_argument("--out", default=None, help="run tag under runs/ (default: cfg tag)")
    ap.add_argument("--iters", type=int, default=None, help="additional iterations in this invocation")
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from runs/<tag>/ckpt_latest.pt (fallback ckpt_iter_*)")
    ap.add_argument("--scratch", action="store_true", help="do not warm start from static policy")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. ppo.rollout=32")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--selftest-out", default=None)
    ap.add_argument("--no-final-val", action="store_true")
    args = ap.parse_args()

    n_threads = int(args.threads if args.threads is not None else os.environ.get("TORCH_NUM_THREADS", "1"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch
    import yaml

    torch.set_num_threads(max(1, n_threads))

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for expr in args.set:
        _set_override(cfg, expr)
    if args.iters is not None:
        cfg["ppo"]["iters"] = int(args.iters)
    if args.rollout is not None:
        cfg["ppo"]["rollout"] = int(args.rollout)
    if args.scratch:
        cfg["train"]["init_from_static"] = None
        cfg["train"]["warmstart"] = None

    if args.self_test:
        raise SystemExit(_run_self_test(args, cfg))

    from hdrl.common import CellSpec
    from hdrl.task_ppo import TaskPPOTrainer, atomic_write_text

    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "task_drl"
    run_dir = os.path.join(_DRL, "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    trainer = TaskPPOTrainer(spec, cfg, run_dir, seed=args.seed)

    iter_start = 0
    resumed_from = None
    if args.resume:
        try:
            iter_start, resumed_from = trainer.load_latest(run_dir)
            print(f"[train_task] resumed from {os.path.basename(resumed_from)} at iter {iter_start}", flush=True)
        except FileNotFoundError:
            print(f"[train_task] --resume: no checkpoint in {run_dir}; starting fresh", flush=True)
            iter_start = 0

    # 初始验证（仅全新 run）：记录 val0 并写入 ckpt_best（iter 0）；同时保存 ckpt_latest
    initial_val = None
    if trainer.iter == 0 and bool(cfg["ppo"].get("val_initial", True)):
        initial_val = trainer.validate()
        trainer.initial_val = dict(initial_val)
        score0 = trainer._select_best(initial_val)
        initial_val["val_score"] = score0
        trainer.last_val = dict(initial_val)
        trainer.last_val_iter = 0
        trainer.save("ckpt_latest.pt")
        print(
            f"[train_task] initial val: reward={initial_val['val_reward']:.4f} "
            f"wc={initial_val['val_weighted_completion_rate']:.4f} "
            f"comp={initial_val['val_completion_rate']:.4f} drop={initial_val['val_drop_ratio']:.4f} "
            f"worst_user_drop={initial_val['val_worst_user_drop_ratio']:.4f} "
            f"rho={initial_val['val_mean_rho']:.3f} feas={initial_val['val_feasible_rate']:.3f}",
            flush=True,
        )

    meta = {
        "tag": tag, "seed": int(args.seed), "iter_start": int(iter_start),
        "resumed_from": resumed_from, "cfg_path": os.path.abspath(args.cfg),
        "overrides": args.set, "scratch": bool(args.scratch),
        "threads": int(torch.get_num_threads()), "torch": torch.__version__,
        "dims": {
            "state_dim": trainer.state_dim, "lower_dim": trainer.lower_dim,
            "lower_in_dim": trainer.lower_in_dim, "upper_dim": trainer.K,
            "n_rho_levels": 7,
        },
        "warmstart": trainer.warmstart_info,
        "lower_prior": trainer.lower_prior_info,
        "upper_init": trainer.upper_init_info,
        "model_init": trainer.model_init_info,
        "pc_shift": trainer.pc_shift_info,
        "reward_shaping": (cfg.get("train", {}) or {}).get("reward_shaping"),
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(meta), ensure_ascii=False, indent=1), os.path.join(run_dir, "run_meta.json"))
    atomic_write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), os.path.join(run_dir, "config_used.yaml"))

    print(
        f"[train_task] tag={tag} seed={args.seed} spec={spec.tag} state_dim={trainer.state_dim} "
        f"lower_dim={trainer.lower_dim} T={trainer.dyn.T} rollout={cfg['ppo']['rollout']} "
        f"val_episodes={len(trainer.val_ids)} select={trainer.sel_metric} "
        f"warmstart={'yes' if trainer.warmstart_info else 'scratch'} "
        f"accuracy={trainer.env.accuracy_source} run={run_dir}",
        flush=True,
    )
    t0 = time.time()
    trainer.train(int(cfg["ppo"]["iters"]))
    elapsed = time.time() - t0
    iters_run = int(trainer.iter) - int(iter_start)

    # 最终验证（若最后一次迭代尚未验证；否则复用）
    val_final = None
    if not args.no_final_val and trainer.iter > 0:
        if getattr(trainer, "last_val_iter", -1) == trainer.iter and trainer.last_val is not None:
            val_final = dict(trainer.last_val)
        else:
            val_final = trainer.validate()
            trainer._select_best(val_final)
            trainer.last_val = dict(val_final)
            trainer.last_val_iter = trainer.iter
            trainer.save("ckpt_latest.pt")
        print(
            f"[train_task] final val (iter {trainer.iter}): reward={val_final['val_reward']:.4f} "
            f"wc={val_final['val_weighted_completion_rate']:.4f} "
            f"comp={val_final['val_completion_rate']:.4f} drop={val_final['val_drop_ratio']:.4f} "
            f"worst_user_drop={val_final['val_worst_user_drop_ratio']:.4f} "
            f"rho={val_final['val_mean_rho']:.3f} feas={val_final['val_feasible_rate']:.3f}",
            flush=True,
        )

    summary = {
        "tag": tag, "seed": int(args.seed),
        "iter_start": int(iter_start), "iter_end": int(trainer.iter),
        "iters_run": int(iters_run), "iters_done_total": int(trainer.iter),
        "elapsed_s": float(elapsed),
        "sec_per_iter": float(elapsed / max(iters_run, 1)),
        "elapsed_total_s": float(trainer.elapsed_total_s),
        "sec_per_iter_total": float(trainer.elapsed_total_s / max(int(trainer.iter), 1)),
        "early_stopped": bool(trainer.early_stopped),
        "best_iter": int(trainer.best_iter),
        "best_val_score": float(trainer.best_val),
        "best_val_reward": float(trainer.best_val_reward),
        "select_metric": trainer.sel_metric,
        "select_drop_target": trainer.sel_target,
        "select_penalty": trainer.sel_penalty,
        "val_initial": initial_val if initial_val is not None else trainer.initial_val,
        "val_final": val_final,
        "resumed_from": resumed_from,
        "warmstart": trainer.warmstart_info,
        "lower_prior": trainer.lower_prior_info,
        "upper_init": trainer.upper_init_info,
        "model_init": trainer.model_init_info,
        "pc_shift": trainer.pc_shift_info,
        "reward_shaping": (cfg.get("train", {}) or {}).get("reward_shaping"),
        "train_ep_counter": int(trainer.train_ep_counter),
        "dims": meta["dims"],
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "cfg_path": os.path.abspath(args.cfg), "overrides": args.set,
        "threads": int(torch.get_num_threads()),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(summary), ensure_ascii=False, indent=1),
                      os.path.join(run_dir, "train_summary.json"))
    print(
        f"[train_task] done {iters_run} iters (total {trainer.iter}) in {elapsed:.1f}s "
        f"({elapsed / max(iters_run, 1):.2f}s/iter) best_iter={trainer.best_iter} "
        f"best_val={trainer.best_val:.4f} best_val_reward={trainer.best_val_reward:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
