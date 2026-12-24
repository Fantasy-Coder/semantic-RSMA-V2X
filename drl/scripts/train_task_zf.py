# -*- coding: utf-8 -*-
"""train_task_zf.py —— TaskZFEnv 的 ZF 活跃集三头 PPO 训练入口（不使用 SCA）。

用法（在 drl/ 下）：
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task_zf.py --cfg configs\\drl_task_train_zf.yaml --out task_drl_zf_smoke --iters 2
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task_zf.py --cfg configs\\drl_task_train_zf.yaml --out task_drl_zf_smoke --resume --iters 2
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task_zf.py --cfg configs\\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0
    ..\\envs\\rsma_sem\\python.exe scripts\\train_task_zf.py --self-test

* `--iters N` / `--rollout N` 覆盖 yaml；iters 为本次调用**额外**运行的迭代数
  （与 train_task.py 一致；--resume 时从 ckpt 的 iter 继续累加）。
* `--set key.subkey=value` 覆盖任意 yaml 字段（值按 YAML 字面量解析）。
  最终训练等 lead 校准 λ 后：--set dynamics.arrival_mean_mbps=<5*λ>。
* `--resume` 优先读 runs/<tag>/ckpt_latest.pt；若损坏自动回退最近 ckpt_iter_*.pt。
* 纯任务环境奖励训练；无 warmstart（不从旧 MRT/RZF ckpt 迁移任何权重——动作空间
  不同，红线）；p_c 头初始偏置属工程先验（train.init_pc_prior，已披露）。
* 单线程 torch（OMP/MKL_NUM_THREADS=1，可由 --threads / TORCH_NUM_THREADS 覆盖）。
* `--self-test`：策略 forward/backward/NaN/三头联合 log_prob 正确性/集合头与
  ρ 头零初始化均匀先验/p_c 先验/断点续训/原子保存自检，写
  results/task_drl_zf_selftest.json 后退出。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
    from hdrl.semantic_accuracy import RHO_LEVELS
    from hdrl.task_env import N_RHO_LEVELS, TaskDynamicConfig
    from hdrl.task_env_zf import PC_MAX, PC_MIN, TaskZFConfig, TaskZFEnv, ZFConfig
    from hdrl.task_ppo_zf import (
        TaskZFHybridPolicy,
        TaskZFTrainer,
        pc_of_raw,
        pc_of_raw_np,
        pc_raw_of_target,
    )
    from hdrl.task_ppo import atomic_write_text

    out_json = args.selftest_out or os.path.join(_DRL, "results", "task_drl_zf_selftest.json")
    ts = time.strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join(_DRL, "runs", "task_drl_zf_selftest", f"t{ts}_{os.getpid()}")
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

    # ---- 1) dims / env ----
    torch.manual_seed(0)
    np.random.seed(0)
    dyn_kw = dict(cfg["dynamics"])
    zf_kw = dict(dyn_kw.pop("zf", {}) or {})
    env0 = TaskZFEnv(
        spec, TaskZFConfig(zf=ZFConfig(**zf_kw), **dyn_kw),
        env_seed_base=20000, h_seed_base=2100000, arrival_seed_base=3000000,
    )
    check("dims.state_dim==77", env0.state_dim == 77, env0.state_dim)
    check("dims.n_active_sets==70", env0.n_active_sets == 70, env0.n_active_sets)
    check("dims.ACTIVE_SETS_first_last",
          env0.ACTIVE_SETS[0] == (0, 1, 2, 3) and env0.ACTIVE_SETS[69] == (4, 5, 6, 7),
          f"{env0.ACTIVE_SETS[0]}..{env0.ACTIVE_SETS[69]}")
    check("dims.n_levels==7", N_RHO_LEVELS == 7 == len(RHO_LEVELS), N_RHO_LEVELS)

    model = TaskZFHybridPolicy(
        env0.state_dim, spec.K, env0.n_active_sets,
        n_levels=N_RHO_LEVELS,
        hidden=int(cfg["ppo"]["hidden"]),
        pc_log_std_init=float(cfg["ppo"]["pc_log_std_init"]),
    )
    B = 6
    states = np.stack([env0.make_episode(i)["state"] for i in range(B)]).astype(np.float32)
    st = torch.as_tensor(states)

    # ---- 2) policy forward / shapes ----
    with torch.no_grad():
        sets, levels, pc_t = model.sample(st, deterministic=False)
    s_logits = model.set_logits(st)
    r_logits = model.rho_logits(st)
    mu_pc, sd_pc = model.pc_mean_std(st)
    check("set.logits.shape", tuple(s_logits.shape) == (B, 70), tuple(s_logits.shape))
    check("rho.logits.shape", tuple(r_logits.shape) == (B, spec.K, 7), tuple(r_logits.shape))
    check("pc.mu_sd.shape",
          tuple(mu_pc.shape) == (B, 1) and tuple(sd_pc.shape) in ((1,), (B, 1)),
          (tuple(mu_pc.shape), tuple(sd_pc.shape)))
    check("set.sample.dtype_long", sets.dtype == torch.long, sets.dtype)
    check("set.sample.range", bool(((sets >= 0) & (sets < 70)).all()), sets.tolist())
    check("rho.sample.dtype_long", levels.dtype == torch.long, levels.dtype)
    check("rho.sample.range", bool(((levels >= 0) & (levels < 7)).all()), levels.tolist())
    # rho_table 与 env snap 一致（同旧 task_ppo 约定）
    lv_np = levels.numpy().astype(np.int64)
    snap_np = np.stack([env0.snap_rho_action(lv_np[i]) for i in range(B)])
    check("rho.rho_table_matches_env_snap",
          bool(np.allclose(model.rho_table.numpy()[lv_np], snap_np)),
          f"rho0={snap_np[0].round(3).tolist()}")
    # p_c 映射：sigmoid 仿射 ∈ (PC_MIN, PC_MAX)；env clip 无操作
    pc_np = pc_t.numpy()
    pc_mapped = np.array([pc_of_raw_np(pc_np[i, 0]) for i in range(B)])
    check("pc.map_interior_no_clip",
          bool(np.all(pc_mapped > PC_MIN) and np.all(pc_mapped < PC_MAX)
               and np.allclose(pc_mapped, PC_MIN + (PC_MAX - PC_MIN) / (1.0 + np.exp(-pc_np[:, 0])))),
          f"pc0={pc_mapped[0]:.4f}")
    check("pc.torch_np_map_equal",
          bool(np.allclose(pc_of_raw(pc_t).numpy()[:, 0], pc_mapped, atol=1e-6)),
          float(np.abs(pc_of_raw(pc_t).numpy()[:, 0] - pc_mapped).max()))
    # raw→target→raw roundtrip（工程先验偏置用）
    for tgt in (0.05, 0.2, 0.25, 0.5, 0.95):
        if abs(pc_of_raw_np(pc_raw_of_target(tgt)) - tgt) > 1e-6:
            check("pc.raw_target_roundtrip", False, tgt)
            break
    else:
        check("pc.raw_target_roundtrip", True, "0.05/0.2/0.25/0.5/0.95")

    # ---- 3) joint log_prob 正确性（三头精确分解）----
    lp = model.joint_log_prob(st, sets, levels, pc_t)
    lp_set_manual = torch.distributions.Categorical(logits=s_logits).log_prob(sets)
    lp_rho_manual = (
        torch.distributions.Categorical(logits=r_logits.reshape(-1, 7))
        .log_prob(levels.reshape(-1))
        .reshape(B, spec.K)
        .sum(dim=-1)
    )
    lp_pc_manual = model.pc.log_prob_raw(st, pc_t)
    check("joint.logprob_equals_set_plus_rho_plus_pc",
          bool(torch.allclose(lp, lp_set_manual + lp_rho_manual + lp_pc_manual, atol=1e-6)),
          f"maxdiff={float((lp - lp_set_manual - lp_rho_manual - lp_pc_manual).abs().max().detach()):.2e}")
    check("joint.logprob.finite", bool(torch.isfinite(lp).all()), lp.tolist())
    # 注意：零初始化头 = 均匀先验 → 初始改 set/level 不改 log_prob（-ln70/-ln7
    # 常数），与旧 task_ppo 不同（旧 lower 输入条件于 level）。因此"依赖采样
    # set/level"的检查放在 head 更新之后做（见下）。
    # 熵初始值：零初始化头 → H_set=ln70, H_rho=K·ln7
    ent_s, ent_r, ent_p = model.joint_entropy(st)
    check("set.entropy_init_is_ln70",
          abs(float(ent_s.detach()) - math.log(70.0)) < 1e-4,
          f"ent_s={float(ent_s.detach()):.4f} target={math.log(70.0):.4f}")
    check("rho.entropy_init_is_K_ln7",
          abs(float(ent_r.detach()) - spec.K * math.log(7.0)) < 1e-4,
          f"ent_r={float(ent_r.detach()):.4f} target={spec.K * math.log(7.0):.4f}")
    # 1 维高斯熵可为负（σ<1）；与解析值 log σ + 0.5(ln2π+1) 精确一致
    pc_ls = float(model.pc.log_std.detach().clamp(-3.0, 1.0).item())
    pc_ent_analytic = pc_ls + 0.5 * (math.log(2.0 * math.pi) + 1.0)
    check("pc.entropy_matches_analytic_1d_gaussian",
          bool(torch.isfinite(ent_p)) and abs(float(ent_p.detach()) - pc_ent_analytic) < 1e-5,
          f"ent_p={float(ent_p.detach()):.4f} analytic={pc_ent_analytic:.4f}")
    # 确定性：set=argmax、level=argmax、pc=mu
    with torch.no_grad():
        sd_, ld_, pcd_ = model.sample(st, deterministic=True)
    check("deterministic.set_is_argmax", bool(torch.equal(sd_, s_logits.argmax(dim=-1))), sd_.tolist())
    check("deterministic.rho_is_argmax",
          bool(torch.equal(ld_, r_logits.reshape(-1, 7).argmax(dim=-1).reshape(B, spec.K))),
          ld_[0].tolist())
    check("deterministic.pc_is_mean",
          bool(torch.allclose(pcd_, model.pc_mean_std(st)[0])),
          float((pcd_ - model.pc_mean_std(st)[0]).abs().max()))

    # ---- 4) backward / NaN ----
    loss = (-lp.mean()) - 0.003 * ent_s - 0.001 * ent_r - 0.0 * ent_p
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    check("backward.grads_finite", all(bool(torch.isfinite(g).all()) for g in grads.values()),
          f"n_grads={len(grads)}")
    check("backward.set_head_has_grad",
          float(grads["set_net.head.weight"].abs().sum()) > 0.0,
          float(grads["set_net.head.weight"].abs().sum()))
    check("backward.rho_head_has_grad",
          float(grads["rho_net.head.weight"].abs().sum()) > 0.0,
          float(grads["rho_net.head.weight"].abs().sum()))
    check("backward.pc_log_std_has_grad",
          float(grads["pc.log_std"].abs().sum()) > 0.0,
          float(grads["pc.log_std"].abs().sum()))
    # 零初始化分类头时对应 trunk 梯度为 0（head.weight=0 阻断回流）——预期；
    # 更新一次 head 后 trunk 必须获得非零梯度。
    check("backward.set_trunk_grad_zero_at_zero_head_init",
          float(grads["set_net.trunk.0.weight"].abs().sum()) == 0.0,
          float(grads["set_net.trunk.0.weight"].abs().sum()))
    check("backward.rho_trunk_grad_zero_at_zero_head_init",
          float(grads["rho_net.trunk.0.weight"].abs().sum()) == 0.0,
          float(grads["rho_net.trunk.0.weight"].abs().sum()))
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 1e-3 * p.grad
    check("step.params_finite", all(bool(torch.isfinite(p).all()) for p in model.parameters()))
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        sets_b, levels_b, pc_b = model.sample(st, deterministic=False)
    lp_b = model.joint_log_prob(st, sets_b, levels_b, pc_b)
    ent_sb, ent_rb, ent_pb = model.joint_entropy(st)
    (-lp_b.mean() - 0.003 * ent_sb - 0.001 * ent_rb).backward()
    grads_b = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    check("backward.set_trunk_has_grad_after_head_update",
          float(grads_b["set_net.trunk.0.weight"].abs().sum()) > 0.0,
          float(grads_b["set_net.trunk.0.weight"].abs().sum()))
    check("backward.rho_trunk_has_grad_after_head_update",
          float(grads_b["rho_net.trunk.0.weight"].abs().sum()) > 0.0,
          float(grads_b["rho_net.trunk.0.weight"].abs().sum()))
    check("backward.pc_trunk_has_grad",
          float(grads_b["pc.trunk.0.weight"].abs().sum()) > 0.0,
          float(grads_b["pc.trunk.0.weight"].abs().sum()))
    check("backward.grads_finite_after_update",
          all(bool(torch.isfinite(g).all()) for g in grads_b.values()),
          f"n_grads={len(grads_b)}")
    # head 显式扰动后（非均匀分布）：log_prob 必须依赖采样的 set 与 level
    # （零初始化头下 -ln70/-ln7 为常数，1e-3 步长的扰动低于打印分辨率，
    #   故直接对 head weight/bias 加 0.05 随机扰动再验证。）
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.set_net.head.weight += 0.05 * torch.randn_like(model.set_net.head.weight)
        model.set_net.head.bias += 0.05 * torch.randn_like(model.set_net.head.bias)
        model.rho_net.head.weight += 0.05 * torch.randn_like(model.rho_net.head.weight)
        model.rho_net.head.bias += 0.05 * torch.randn_like(model.rho_net.head.bias)
        sets_c, levels_c, pc_c = model.sample(st, deterministic=False)
    lp_c = model.joint_log_prob(st, sets_c, levels_c, pc_c)
    with torch.no_grad():
        set_alt_c = (sets_c + 1) % 70
        lp_alt_set = model.joint_log_prob(st, set_alt_c, levels_c, pc_c)
        diff_set = float((lp_c - lp_alt_set).abs().mean().detach())
        check("joint.logprob_uses_sampled_set_after_head_perturb",
              diff_set > 1e-6, f"mean|dlogp|={diff_set:.4f}")
        lv_alt_c = (levels_c + 1) % 7
        lp_alt_lv = model.joint_log_prob(st, sets_c, lv_alt_c, pc_c)
        diff_lv = float((lp_c - lp_alt_lv).abs().mean().detach())
        check("joint.logprob_uses_sampled_level_after_head_perturb",
              diff_lv > 1e-6, f"mean|dlogp|={diff_lv:.4f}")
    check("backward.grads_finite_after_head_perturb",
          bool(torch.isfinite(lp_c).all()))

    # ---- 5) env 动作接口（step_ctx_zf 采三头动作）----
    ctx0 = env0.make_episode(0)
    tot_r = 0.0
    n_steps = 0
    ok_info = True
    detail_info = ""
    while True:
        st1 = torch.as_tensor(ctx0["state"][None], dtype=torch.float32)
        with torch.no_grad():
            s1, l1, p1 = model.sample(st1, deterministic=False)
        p_c1 = pc_of_raw_np(float(p1.numpy()[0, 0]))
        r, info, ctx0, done = env0.step_ctx_zf(
            ctx0, int(s1.numpy()[0]), l1.numpy()[0].astype(np.int64), p_c1
        )
        tot_r += float(r)
        n_steps += 1
        ok_info = ok_info and (
            info["set_idx"] == int(s1.numpy()[0])
            and info["active_set"] == env0.ACTIVE_SETS[int(s1.numpy()[0])]
            and abs(float(info["p_c"]) - p_c1) < 1e-12
            and np.asarray(info["gamma_active_db"]).shape == (env0.M,)
            and "frac_gamma_gt_0dB_active" in info
            and "waterfill_powers" in info
        )
        if done:
            break
    check("env.step_ctx_zf_episode_ok",
          ok_info and n_steps == int(env0.dyn.T) and math.isfinite(tot_r),
          f"steps={n_steps} reward={tot_r:.3f}")

    # ---- 6) trainer：p_c 先验 + 小步训练 / resume / 原子 ckpt ----
    run_dir = os.path.join(base_dir, "train")
    trainer = TaskZFTrainer(spec, env_cfg, run_dir, seed=0)
    check("trainer.env_is_TaskZFEnv", isinstance(trainer.env, TaskZFEnv), type(trainer.env).__name__)
    check("trainer.dims", trainer.state_dim == 77 and trainer.n_sets == 70 and trainer.K == 8,
          (trainer.state_dim, trainer.n_sets, trainer.K))
    check("trainer.val_seed_bases_no_overlap",
          (trainer.venv.env_seed_base, trainer.venv.h_seed_base, trainer.venv.arrival_seed_base)
          == (9000000, 9100000, 9200000)
          and trainer.env.env_seed_base == 20000
          and trainer.env.h_seed_base == 2100000
          and trainer.env.arrival_seed_base == 3000000,
          (trainer.venv.env_seed_base, trainer.venv.h_seed_base, trainer.venv.arrival_seed_base))
    check("trainer.critic", isinstance(trainer.critic, CentralCritic))
    # p_c 工程先验：初始确定性 p_c == prior；mu 权重为 0
    prior = float(env_cfg["train"].get("init_pc_prior", 0.25))
    with torch.no_grad():
        _, _, pc_det = trainer.model.sample(st, deterministic=True)
    pc_det_val = pc_of_raw_np(float(pc_det.numpy()[0, 0]))
    check("trainer.pc_prior_disclosed",
          isinstance(trainer.pc_prior_info, dict)
          and abs(trainer.pc_prior_info["p_c"] - prior) < 1e-9
          and abs(pc_det_val - prior) < 1e-6
          and bool((trainer.model.pc.mu.weight == 0).all()),
          f"prior={prior} det_pc={pc_det_val:.4f}")
    # 初始 val + tiny 1 iter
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
    check("train.params_finite_after_iter1",
          all(bool(torch.isfinite(p).all()) for p in trainer.model.parameters()))

    # 新实例（同架构）resume：精确权重/iter/优化器/计数器
    trainer2 = TaskZFTrainer(spec, env_cfg, run_dir, seed=123)
    it2, loaded_path = trainer2.load_latest(run_dir)
    ck2 = torch.load(loaded_path, map_location="cpu", weights_only=False)
    check("resume.prefers_ckpt_latest", os.path.basename(loaded_path) == "ckpt_latest.pt", loaded_path)
    check("resume.iter_restored", it2 == 1 and trainer2.iter == 1, it2)
    check("resume.weights_equal",
          all(torch.equal(w_iter1[k], v.cpu()) for k, v in trainer2.model.state_dict().items()))
    check("resume.best_restored",
          abs(trainer2.best_val - trainer.best_val) < 1e-9 and trainer2.best_iter == trainer.best_iter,
          f"best={trainer.best_val:.4f} best_iter={trainer.best_iter}")
    check("resume.ep_counter_restored",
          trainer2.train_ep_counter == trainer.train_ep_counter, trainer2.train_ep_counter)
    check("resume.optimizer_state_loaded",
          len(trainer2.opt_pi.state) > 0 and len(trainer2.opt_cr.state) > 0,
          f"pi_state={len(trainer2.opt_pi.state)}")
    check("resume.pc_prior_in_ckpt", ck2.get("pc_prior") == trainer.pc_prior_info)
    check("resume.trainer_tag_task_ppo_zf", ck2.get("trainer") == "task_ppo_zf", ck2.get("trainer"))
    # 继续 1 iter → CSV 追加（无重复 header），iter 变 2
    trainer2.train(1)
    check("resume.continue_iter2", trainer2.iter == 2, trainer2.iter)
    with open(csv_path, "r", encoding="utf-8") as f:
        lines2 = [ln for ln in f.read().splitlines() if ln.strip()]
    n_header = sum(1 for ln in lines2 if ln.startswith("iter,"))
    check("csv.append_no_duplicate_header", n_header == 1 and len(lines2) == 3,
          f"n_header={n_header} n_lines={len(lines2)}")
    check("csv.row2_iter_is_2", lines2[-1].split(",")[0] == "2", lines2[-1][:40])
    # 原子性 + 容错：损坏 latest → 回退 ckpt_iter_0002.pt
    with open(p_latest, "wb") as f:
        f.write(b"corrupted-latest-by-selftest")
    trainer3 = TaskZFTrainer(spec, env_cfg, run_dir, seed=7)
    it3, path3 = trainer3.load_latest(run_dir)
    check("resume.corrupt_latest_falls_back_to_iter_ckpt",
          it3 == 2 and os.path.basename(path3) == "ckpt_iter_0002.pt", os.path.basename(path3))
    trainer3.save("ckpt_latest.pt")
    trainer4 = TaskZFTrainer(spec, env_cfg, run_dir, seed=8)
    it4, path4 = trainer4.load_latest(run_dir)
    check("atomic.rewrite_latest_loadable",
          it4 == 2 and os.path.basename(path4) == "ckpt_latest.pt", os.path.basename(path4))
    check("ckpt.no_tmp_left_after_all_saves",
          not any(".tmp." in f for f in os.listdir(run_dir)),
          [f for f in os.listdir(run_dir) if ".tmp." in f])

    elapsed = time.time() - t_start
    n_fail = sum(1 for c in checks if not c["ok"])
    report = {
        "selftest": "task_ppo_zf",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(elapsed, 3),
        "n_checks": len(checks),
        "n_failed": n_fail,
        "passed": n_fail == 0,
        "run_dir": run_dir,
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "pc_prior": trainer.pc_prior_info,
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
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_task_train_zf.yaml"))
    ap.add_argument("--out", default=None, help="run tag under runs/ (default: cfg tag)")
    ap.add_argument("--iters", type=int, default=None, help="additional iterations in this invocation")
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from runs/<tag>/ckpt_latest.pt (fallback ckpt_iter_*)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. dynamics.arrival_mean_mbps=60")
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

    if args.self_test:
        raise SystemExit(_run_self_test(args, cfg))

    from hdrl.common import CellSpec
    from hdrl.task_ppo_zf import TaskZFTrainer
    from hdrl.task_ppo import atomic_write_text

    spec = CellSpec(**cfg["cell"])
    tag = args.out or cfg.get("tag") or "task_drl_zf"
    run_dir = os.path.join(_DRL, "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    trainer = TaskZFTrainer(spec, cfg, run_dir, seed=args.seed)

    iter_start = 0
    resumed_from = None
    if args.resume:
        try:
            iter_start, resumed_from = trainer.load_latest(run_dir)
            print(f"[train_task_zf] resumed from {os.path.basename(resumed_from)} at iter {iter_start}", flush=True)
        except FileNotFoundError:
            print(f"[train_task_zf] --resume: no checkpoint in {run_dir}; starting fresh", flush=True)
            iter_start = 0

    # 初始验证（仅全新 run）：记录 val0 并写入 ckpt_best（iter 0）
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
            f"[train_task_zf] initial val: reward={initial_val['val_reward']:.4f} "
            f"wc={initial_val['val_weighted_completion_rate']:.4f} "
            f"comp={initial_val['val_completion_rate']:.4f} drop={initial_val['val_drop_ratio']:.4f} "
            f"worst_user_drop={initial_val['val_worst_user_drop_ratio']:.4f} "
            f"rho={initial_val['val_mean_rho']:.3f} pc={initial_val['val_mean_pc']:.3f} "
            f"feas={initial_val['val_feasible_rate']:.3f} "
            f"setH={initial_val['val_set_entropy']:.2f}",
            flush=True,
        )

    meta = {
        "tag": tag, "seed": int(args.seed), "iter_start": int(iter_start),
        "resumed_from": resumed_from, "cfg_path": os.path.abspath(args.cfg),
        "overrides": args.set,
        "threads": int(torch.get_num_threads()), "torch": torch.__version__,
        "dims": {
            "state_dim": trainer.state_dim, "K": trainer.K, "M": trainer.M,
            "n_active_sets": trainer.n_sets, "active_set_size": trainer.active_set_size,
            "n_rho_levels": 7,
        },
        "policy_class": type(trainer.model).__name__,
        "effective_lambda": float(trainer.env.lam_tasks_per_user),
        "action_space": "set_idx(0..69 categorical) + rho(8x7 categorical) + p_c(Gaussian->sigmoid [0.05,0.95])",
        "pc_prior": trainer.pc_prior_info,
        "reward": "pure task env reward (no shaping, no SCA)",
        "warmstart": None,
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "lambda_placeholder_note": (
            "dynamics.arrival_mean_mbps = 5*lambda; lambda=24 is a PLACEHOLDER "
            "pending lead's calibrated value"
            if abs(float(cfg["dynamics"].get("arrival_mean_mbps", 0.0)) - 120.0) < 1e-9 else None
        ),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(meta), ensure_ascii=False, indent=1), os.path.join(run_dir, "run_meta.json"))
    atomic_write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), os.path.join(run_dir, "config_used.yaml"))

    print(
        f"[train_task_zf] tag={tag} seed={args.seed} spec={spec.tag} state_dim={trainer.state_dim} "
        f"n_sets={trainer.n_sets} K={trainer.K} T={trainer.dyn.T} rollout={cfg['ppo']['rollout']} "
        f"arrival={cfg['dynamics']['arrival_mean_mbps']}Mbps val_episodes={len(trainer.val_ids)} "
        f"select={trainer.sel_metric} warmstart=none(scratch) "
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
            f"[train_task_zf] final val (iter {trainer.iter}): reward={val_final['val_reward']:.4f} "
            f"wc={val_final['val_weighted_completion_rate']:.4f} "
            f"comp={val_final['val_completion_rate']:.4f} drop={val_final['val_drop_ratio']:.4f} "
            f"worst_user_drop={val_final['val_worst_user_drop_ratio']:.4f} "
            f"rho={val_final['val_mean_rho']:.3f} pc={val_final['val_mean_pc']:.3f} "
            f"feas={val_final['val_feasible_rate']:.3f} setH={val_final['val_set_entropy']:.2f} "
            f"setCov={val_final['val_set_coverage']}",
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
        "pc_prior": trainer.pc_prior_info,
        "reward": "pure task env reward (no shaping, no SCA)",
        "train_ep_counter": int(trainer.train_ep_counter),
        "dims": meta["dims"],
        "action_space": meta["action_space"],
        "accuracy_source": trainer.env.accuracy_source,
        "accuracy_meta": trainer.env.accuracy_meta,
        "cfg_path": os.path.abspath(args.cfg), "overrides": args.set,
        "threads": int(torch.get_num_threads()),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_write_text(json.dumps(_clean_json(summary), ensure_ascii=False, indent=1),
                      os.path.join(run_dir, "train_summary.json"))
    print(
        f"[train_task_zf] done {iters_run} iters (total {trainer.iter}) in {elapsed:.1f}s "
        f"({elapsed / max(iters_run, 1):.2f}s/iter) best_iter={trainer.best_iter} "
        f"best_val={trainer.best_val:.4f} best_val_reward={trainer.best_val_reward:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
