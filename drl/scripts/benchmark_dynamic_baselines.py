# -*- coding: utf-8 -*-
"""benchmark_dynamic_baselines.py —— 动态语义 URLLC 的独立多策略基准。

在 evaluate_dynamic.py 的独立评估种子空间
    env_seed_base=7000, h_seed_base=2700000, arrival_seed_base=3700000
上，对同一批 episode 评估：
  * drl_dynamic                  : runs/dynamic_v1/ckpt_best.pt（确定性均值动作）
  * frozen_static_init           : 同一 warm-start 初始化、尚未动态训练的策略
  * constant_pc095_rho025        : 常值结构化动作（原有弱基线）
  * myopic_sca_single_start      : 原 eval_myopic_sca（每时隙单起点、不看队列）
  * urgency_proportional_fixed   : 固定结构化动作 + 队首紧急度功率分配
  * urgency_aware_grid           : 每时隙在结构化动作网格上精确评估，按
                                   “当前服务 + 下一步截止期丢包”的一步回报选动作
  * myopic_sca_3start            : 每时隙 3 个起点（MRT ρc=.20, RZF ρc=.20,
                                   RZF ρc=.40；ρ0=.25）的短视 SCA，仍不看队列

所有策略都只看当前时隙可观测的 ctx（当前信道、队列与年龄），不使用未来
信道/到达实现。每类策略的评估都走 hdrl.dynamic_env.DynamicURLLCEnv，并记录
每个 episode 的汇总与逐时隙明细。

注意：myopic SCA 的 lineage 较慢；默认把慢任务切成较小的 chunk 并按政策拆分，
最多同时使用 5 个进程。脚本只写 --out 指定的 JSON。
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
import warnings

# 只读复用现有模块；禁止在 hdrl/ 等目录下产生新的 .pyc。
sys.dont_write_bytecode = True

# 多进程时避免 BLAS 线程过度订阅；必须在 import numpy 之前设置。
for _env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_name, "1")

import numpy as np  # noqa: E402

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

DEFAULT_ENV_SEED_BASE = 7000
DEFAULT_H_SEED_BASE = 2700000
DEFAULT_ARRIVAL_SEED_BASE = 3700000

# starts_for() 的顺序是 MRT(ρc∈{0.01,0.20,0.40}) 后接 RZF(同理)。
# 单起点沿用原 evaluate_dynamic.py 的 MRT(ρc=0.20)；3 起点补上两种 RZF。
SINGLE_SCA_STARTS = (1,)
MULTI_SCA_STARTS = (1, 4, 5)

# urgency-aware grid 的候选集（全部在 MRT/RZF 结构化动作空间内）。
PC_GRID = (0.80, 0.90, 0.95)
MIX_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)

MAX_WORKERS = 5

POLICY_ORDER = (
    "myopic_sca_3start",
    "myopic_sca_single_start",
    "urgency_aware_grid",
    "urgency_proportional_fixed",
    "drl_dynamic",
    "frozen_static_init",
    "constant_pc095_rho025",
)

POLICY_DESCRIPTIONS = {
    "myopic_sca_3start": (
        "每时隙 3 起点短视 SCA（MRT ρc=.20, RZF ρc=.20, RZF ρc=.40; ρ0=.25），"
        "目标为当前时隙 sum_c，不看队列/截止期；取 3 条 lineage 中当前最高 sum_c 的可行解。"
    ),
    "myopic_sca_single_start": (
        "原 eval_myopic_sca：每时隙单起点 MRT(ρc=.20)、ρ0=.25 的短视 SCA，"
        "目标为当前时隙 sum_c，不看队列/截止期。"
    ),
    "urgency_aware_grid": (
        "每时隙枚举 p_c∈{.80,.90,.95} × mix∈{0,.25,.5,.75,1} × "
        "beta∈{uniform,queue,queue^2,urgency-weighted} × "
        "alpha∈{uniform,top2,top3,g0-softmax}，rho=.25；用 evaluate 精确评估每个"
        "候选，按一步回报（当前服务 − 下一步截止期丢包 − 队列/终止惩罚 − 不可行惩罚）"
        "选择最优可行动作。只看当前 ctx，不用未来信息。"
    ),
    "urgency_proportional_fixed": (
        "固定结构化启发式：rho=.25, p_c=.95, mix=0, alpha=uniform；"
        "beta 按 w=4*urgent+q+1e-3 归一化，其中 urgent 是本时隙结束/下一时隙"
        "开始时因 age>=deadline-1 而将超时的队首量；不搜索、不调用 SCA。"
    ),
    "drl_dynamic": (
        "动态 DRL checkpoint runs/dynamic_v1/ckpt_best.pt 的确定性评估（均值动作），"
        "与 evaluate_dynamic.eval_model 相同的前向与解码。"
    ),
    "frozen_static_init": (
        "同一配置、seed=0、从静态 runs/main_v3/ckpt_best.pt warm-start 初始化但"
        "尚未动态训练的策略（确定性评估）。"
    ),
    "constant_pc095_rho025": (
        "原 evaluate_dynamic.eval_constant：p_c=.95, rho=.25, beta/alpha=uniform, "
        "mix=0.5（由 raw 动作经 lower_transform 得到）的常值动作。"
    ),
}


# --------------------------------------------------------------------------
# 公共工具
# --------------------------------------------------------------------------
def _load_cfg(cfg_path):
    import yaml

    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_env(cfg, spec, dyn, eval_seeds):
    from hdrl.dynamic_env import DynamicURLLCEnv

    return DynamicURLLCEnv(
        spec,
        dyn,
        speed_kmh=float(cfg["train"]["speed_kmh"]),
        env_seed_base=int(eval_seeds["env_seed_base"]),
        h_seed_base=int(eval_seeds["h_seed_base"]),
        arrival_seed_base=int(eval_seeds["arrival_seed_base"]),
        obs_mode=str(cfg["train"].get("obs_mode", "v1")),
        beam_residual_scale=float(cfg["train"].get("beam_residual_scale", 0.0)),
    )


def _safe_float(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _step_trace(t, r, info):
    """把 env 的 info（含 numpy 数组）转成 JSON 友好的逐时隙记录。"""
    return {
        "t": int(t),
        "reward": float(r),
        "served_mbit": float(info.get("served_mbit", 0.0)),
        "dropped_mbit": float(info.get("dropped_mbit", 0.0)),
        "arrived_mbit": float(info.get("arrived_mbit", 0.0)),
        "served_rate_mbps": float(info.get("served_rate_mbps", 0.0)),
        "dropped_rate_mbps": float(info.get("dropped_rate_mbps", 0.0)),
        "queue_total": float(info.get("queue_total", 0.0)),
        "feasible": bool(info.get("feasible", False)),
        "deadline_miss_events": int(info.get("deadline_miss_events", 0)),
        "rho_mean": _safe_float(info.get("rho_mean")),
        "pcf": _safe_float(info.get("pcf")),
        "P_comp_w": _safe_float(info.get("P_comp_w")),
    }


def _finalize_episode(env, idx, rewards, infos):
    """由逐时隙 reward/info 生成一个 episode 的完整记录。"""
    T = int(env.dyn.T)
    slot_s = float(env.dyn.slot_s)
    rewards = [float(x) for x in rewards]
    infos = list(infos)
    arrived = float(sum(float(x.get("arrived_mbit", 0.0)) for x in infos))
    served = float(sum(float(x.get("served_mbit", 0.0)) for x in infos))
    dropped = float(sum(float(x.get("dropped_mbit", 0.0)) for x in infos))
    feas_steps = int(sum(1 for x in infos if bool(x.get("feasible", False))))
    n_steps = max(len(infos), 1)
    return {
        "episode_index": int(idx),
        "env_seed": int(env.env_seed_base + idx),
        "h_seed": int(env.h_seed_base + idx),
        "arrival_seed": int(env.arrival_seed_base + idx),
        "reward": float(np.sum(rewards)),
        "served_mbit": served,
        "dropped_mbit": dropped,
        "arrived_mbit": arrived,
        "served_mbps": served / (T * slot_s),
        "dropped_mbps": dropped / (T * slot_s),
        "offered_mbps_realized": arrived / (T * slot_s),
        "drop_ratio": dropped / max(arrived, 1e-12),
        "delivered_ratio": served / max(arrived, 1e-12),
        "mean_queue_mbit": float(np.mean([float(x.get("queue_total", 0.0)) for x in infos]))
        if infos
        else 0.0,
        "feasible_steps": feas_steps,
        "feasible_rate": feas_steps / n_steps,
        "deadline_miss_events": int(
            sum(int(x.get("deadline_miss_events", 0)) for x in infos)
        ),
        "mean_rho": float(np.mean([float(x.get("rho_mean", 0.0)) for x in infos]))
        if infos
        else 0.0,
        "mean_pcf": float(np.mean([float(x.get("pcf", 0.0)) for x in infos]))
        if infos
        else 0.0,
        "steps": [_step_trace(t, rewards[t], infos[t]) for t in range(len(infos))],
    }


# --------------------------------------------------------------------------
# 各策略
# --------------------------------------------------------------------------
def _eval_constant(env, indices):
    """原 evaluate_dynamic.eval_constant(p_c=0.95, rho0=0.25)。"""
    from hdrl.env import lower_transform

    K = env.K
    raw = np.zeros(1 + 3 * K)
    raw[0] = (0.95 - 0.20) / 0.25
    p_c, beta, alpha, mix, _residual = lower_transform(
        raw, K, env.M, env.beam_residual_scale
    )
    rho = np.full(K, 0.25)
    episodes = []
    for idx in indices:
        ctx = env.make_episode(int(idx))
        rewards, infos = [], []
        for _ in range(int(env.dyn.T)):
            r, info, ctx, done = env.step_ctx(ctx, rho, p_c, beta, alpha, mix)
            rewards.append(r)
            infos.append(info)
            if done:
                break
        episodes.append(_finalize_episode(env, idx, rewards, infos))
    return episodes


def _eval_model_policy(policy, cfg, spec, dyn, env, indices, ckpt_path):
    """DRL / frozen-static 的确定性评估（复制 evaluate_dynamic.eval_model 的思路）。"""
    import torch

    torch.set_num_threads(1)
    from hdrl.dynamic_ppo import DynamicPPOTrainer
    from hdrl.env import lower_transform

    with tempfile.TemporaryDirectory(prefix="dyn_bench_") as tmp:
        trainer = DynamicPPOTrainer(spec, cfg, tmp, seed=0)
        if policy == "drl_dynamic":
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            trainer.model.load_state_dict(ck["model"])
        model = trainer.model
        model.eval()
        episodes = []
        with torch.no_grad():
            for idx in indices:
                ctx = env.make_episode(int(idx))
                rewards, infos = [], []
                for _ in range(int(env.dyn.T)):
                    st = torch.as_tensor(ctx["state"][None, :], dtype=torch.float32)
                    mu_u, _ = model.upper.forward(st)
                    rho = np.stack(
                        [
                            np.clip(
                                float(env.p.rho_min) + 0.30 * float(r),
                                float(env.p.rho_min),
                                1.0,
                            )
                            for r in mu_u.cpu().numpy()[0]
                        ]
                    )
                    s_low = torch.as_tensor(
                        np.concatenate([ctx["state"], rho.astype(np.float32)])[None, :],
                        dtype=torch.float32,
                    )
                    mu_l, _ = model.lower.forward(s_low)
                    p_c, beta, alpha, mix, residual = lower_transform(
                        mu_l.cpu().numpy()[0],
                        env.K,
                        env.M,
                        env.beam_residual_scale,
                    )
                    r, info, ctx, done = env.step_ctx(
                        ctx, rho, p_c, beta, alpha, mix, residual
                    )
                    rewards.append(r)
                    infos.append(info)
                    if done:
                        break
                episodes.append(_finalize_episode(env, idx, rewards, infos))
        return episodes


def _eval_myopic_sca(env, indices, starts):
    """每时隙短视 SCA（单起点或给定起点集合），不看队列。"""
    from hdrl.common import build_params
    from hdrl.expert import _lineage, starts_for

    p = build_params(env.spec)
    rho0 = np.full(env.K, 0.25)
    starts = tuple(int(x) for x in starts)
    episodes = []
    for idx in indices:
        ctx = env.make_episode(int(idx))
        rewards, infos = [], []
        for _ in range(int(env.dyn.T)):
            cands = starts_for(ctx["g0"], ctx["h"], rho0, p, env.spec)
            best = None
            for si in starts:
                _kind, W0 = cands[si]
                b, _stop = _lineage(ctx["h"], rho0, W0, p, env.spec)
                if b is not None and (best is None or b["value"] > best["value"]):
                    best = b
            if best is not None:
                W = np.asarray(best["W"], dtype=complex)
                rho = np.asarray(best["rho"], dtype=float)
            else:
                W = np.zeros((env.K + 1, env.M), dtype=complex)
                rho = rho0
            r, info, ctx, done = env.step_ctx_w(ctx, rho, W)
            rewards.append(r)
            infos.append(info)
            if done:
                break
        episodes.append(_finalize_episode(env, idx, rewards, infos))
    return episodes


def _urgency_fields(env, ctx):
    """返回当前时隙的 (有效队列量 q, 下一时隙开始将超时的 urgent 量)。"""
    K = env.K
    t = int(ctx["t"])
    D = int(env.dyn.deadline_slots)
    q = np.zeros(K, dtype=float)
    urgent = np.zeros(K, dtype=float)
    for k, dq in enumerate(ctx["queues"]):
        for age, amount in dq:
            a = t - int(age)
            if a >= D:
                # 这些包在本时隙 step 开始前会被环境丢弃，任何动作都无法挽回。
                continue
            amt = float(amount)
            q[k] += amt
            if a >= D - 1:
                # 若本时隙不服务，下一时隙开始时 age>=D 而超时。
                urgent[k] += amt
    return q, urgent


def _softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / max(float(np.sum(e)), 1e-30)


def _eval_urgency_proportional_fixed(env, indices):
    """固定结构化动作 + 队首/截止期紧急度 beta（无搜索、无 SCA）。"""
    K = env.K
    rho = np.full(K, 0.25)
    alpha = np.full(K, 1.0 / K)
    mix = np.zeros(K)
    episodes = []
    for idx in indices:
        ctx = env.make_episode(int(idx))
        rewards, infos = [], []
        for _ in range(int(env.dyn.T)):
            q, urgent = _urgency_fields(env, ctx)
            w = 4.0 * urgent + q + 1e-3
            beta = w / float(np.sum(w))
            r, info, ctx, done = env.step_ctx(ctx, rho, 0.95, beta, alpha, mix)
            rewards.append(r)
            infos.append(info)
            if done:
                break
        episodes.append(_finalize_episode(env, idx, rewards, infos))
    return episodes


def _select_urgency_action(env, ctx, p, rho, Ptx):
    """在当前时隙枚举结构化候选，按一步回报选最优动作。

    一步回报（相对动作无关常数）:
        rate_gain * (served_mbit - drop_penalty * next_drop_mbit)
        - backlog_penalty * q_after - terminal_backlog_penalty * q_after (末时隙)
        - infeasible_penalty * 1[infeasible]
    其中 rate_gain = 1/(slot_s*1000)（每 Mbit 对应的归一化速率项），
    next_drop_mbit 是若本时隙不服务、下一时隙开始因超时丢弃的 urgent 量。
    只使用当前 ctx，不使用未来信道/到达。
    """
    from hdrl.common import build_W, evaluate

    K, M = env.K, env.M
    d = env.dyn
    slot_s = float(d.slot_s)
    deadline = int(d.deadline_slots)
    drop_penalty = float(d.drop_penalty)
    backlog_penalty = float(d.backlog_penalty)
    terminal_penalty = float(d.terminal_backlog_penalty)
    infeasible_penalty = float(d.infeasible_penalty)
    rate_gain = 1.0 / (slot_s * 1000.0)
    t = int(ctx["t"])
    last = (t + 1) >= int(d.T)

    q, urgent = _urgency_fields(env, ctx)
    qsum = float(np.sum(q))
    betas = {"uniform": np.full(K, 1.0 / K)}
    if qsum > 1e-12:
        bq = q / qsum
        betas["queue"] = bq
        betas["queue2"] = bq * bq / max(float(np.sum(bq * bq)), 1e-30)
        wu = 4.0 * urgent + q + 1e-3 * qsum / K
        betas["urgency_weighted"] = wu / float(np.sum(wu))
    else:
        # 队列为空时各 beta 模式等价，只是枚举占位；避免除零。
        betas["queue"] = betas["uniform"]
        betas["queue2"] = betas["uniform"]
        betas["urgency_weighted"] = betas["uniform"]

    g = np.asarray(ctx["g0"], dtype=float)
    order = np.argsort(g)
    alphas = {"uniform": np.full(K, 1.0 / K)}
    a2 = np.zeros(K)
    a2[order[-2:]] = 0.5
    alphas["top2"] = a2
    a3 = np.zeros(K)
    a3[order[-3:]] = 1.0 / 3.0
    alphas["top3"] = a3
    alphas["g0_softmax"] = _softmax(0.5 * np.log(g + 1e-12))

    best_key = None
    best_action = None
    for pc in PC_GRID:
        for mixv in MIX_GRID:
            mix = np.full(K, float(mixv))
            for b_name, beta in betas.items():
                for a_name, alpha in alphas.items():
                    W = build_W(ctx["mrt"], ctx["rzf"], pc, beta, alpha, mix, Ptx)
                    ev = evaluate(ctx["h"], W, rho, p, env.spec)
                    feasible = bool(ev.get("feasible", False))
                    if feasible:
                        c = np.maximum(np.asarray(ev.get("c", np.zeros(K)), dtype=float), 0.0)
                        cap_mbit = c * slot_s / 1.0e6
                        served = np.minimum(cap_mbit, q)
                        next_drop = (
                            float(np.maximum(urgent - served, 0.0).sum())
                            if not last
                            else 0.0
                        )
                        q_after = float((q - served).sum())
                        score = (
                            rate_gain * (float(served.sum()) - drop_penalty * next_drop)
                            - backlog_penalty * q_after
                            - (terminal_penalty * q_after if last else 0.0)
                        )
                        tie = float(served.sum())
                    else:
                        next_drop = float(urgent.sum()) if not last else 0.0
                        score = (
                            -infeasible_penalty
                            - rate_gain * drop_penalty * next_drop
                            - backlog_penalty * qsum
                            - (terminal_penalty * qsum if last else 0.0)
                        )
                        tie = 0.0
                    key = (
                        round(float(score), 10),
                        round(float(tie), 12),
                        float(ev.get("sum_c_mbps", 0.0)),
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        best_action = {
                            "rho": rho,
                            "p_c": float(pc),
                            "beta": beta,
                            "alpha_mix": alpha,
                            "mix": mix,
                        }
    return best_action


def _eval_urgency_aware_grid(env, indices):
    """每时隙在结构化动作网格上按一步回报精确评估选动作（HEURISTIC-MPC）。"""
    from hdrl.common import build_params, semantic_solver

    K = env.K
    p = build_params(env.spec)
    rho = np.full(K, float(p.rho_min))
    Ptx = float(p.P_max) - float(
        semantic_solver.pcomp_b(p, rho, float(env.spec.kappa), float(env.spec.rho_c))
    )
    episodes = []
    for idx in indices:
        ctx = env.make_episode(int(idx))
        rewards, infos = [], []
        for _ in range(int(env.dyn.T)):
            action = _select_urgency_action(env, ctx, p, rho, Ptx)
            r, info, ctx, done = env.step_ctx(ctx, **action)
            rewards.append(r)
            infos.append(info)
            if done:
                break
        episodes.append(_finalize_episode(env, idx, rewards, infos))
    return episodes


# --------------------------------------------------------------------------
# worker / task
# --------------------------------------------------------------------------
def _chunk_indices(policy, indices, workers):
    n = len(indices)
    if policy == "myopic_sca_3start":
        size = 1
    elif policy == "myopic_sca_single_start":
        size = 2
    else:
        size = max(1, int(math.ceil(n / max(workers, 1))))
    # 多样本时尽量均衡；小样本时直接按 size 切。
    n_chunks = max(1, min(n, int(math.ceil(n / size))))
    return [list(map(int, c)) for c in np.array_split(np.asarray(indices), n_chunks)]


def _run_task(task):
    warnings.filterwarnings("ignore")
    cfg_path = task["cfg_path"]
    policy = task["policy"]
    cfg = _load_cfg(cfg_path)
    from hdrl.common import CellSpec
    from hdrl.dynamic_env import DynamicConfig

    spec = CellSpec(**cfg["cell"])
    dyn = DynamicConfig(**cfg.get("dynamics", {}))
    env = _make_env(cfg, spec, dyn, task["eval_seeds"])
    indices = [int(x) for x in task["indices"]]
    t0 = time.time()
    if policy in ("drl_dynamic", "frozen_static_init"):
        episodes = _eval_model_policy(policy, cfg, spec, dyn, env, indices, task["ckpt_path"])
    elif policy == "constant_pc095_rho025":
        episodes = _eval_constant(env, indices)
    elif policy == "myopic_sca_single_start":
        episodes = _eval_myopic_sca(env, indices, SINGLE_SCA_STARTS)
    elif policy == "myopic_sca_3start":
        episodes = _eval_myopic_sca(env, indices, MULTI_SCA_STARTS)
    elif policy == "urgency_proportional_fixed":
        episodes = _eval_urgency_proportional_fixed(env, indices)
    elif policy == "urgency_aware_grid":
        episodes = _eval_urgency_aware_grid(env, indices)
    else:
        raise ValueError(f"unknown policy: {policy}")
    return {
        "policy": policy,
        "indices": indices,
        "episodes": episodes,
        "elapsed_s": float(time.time() - t0),
    }


# --------------------------------------------------------------------------
# 汇总 / 配对比较
# --------------------------------------------------------------------------
def _summarize_policy(episodes, task_elapsed_s):
    episodes = sorted(episodes, key=lambda e: int(e["episode_index"]))
    n = len(episodes)
    rewards = np.asarray([e["reward"] for e in episodes], dtype=float)
    served = np.asarray([e["served_mbps"] for e in episodes], dtype=float)
    dropped = np.asarray([e["dropped_mbps"] for e in episodes], dtype=float)
    drop_ratio = np.asarray([e["drop_ratio"] for e in episodes], dtype=float)
    feas = np.asarray([e["feasible_rate"] for e in episodes], dtype=float)
    offered = np.asarray([e["offered_mbps_realized"] for e in episodes], dtype=float)

    def std(a):
        return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0

    return {
        "n_episodes": int(n),
        "reward_mean": float(np.mean(rewards)) if n else 0.0,
        "reward_std": std(rewards),
        "served_mbps_mean": float(np.mean(served)) if n else 0.0,
        "served_mbps_std": std(served),
        "dropped_mbps_mean": float(np.mean(dropped)) if n else 0.0,
        "dropped_mbps_std": std(dropped),
        "drop_ratio_mean": float(np.mean(drop_ratio)) if n else 0.0,
        "drop_ratio_std": std(drop_ratio),
        "drop_ratio_max": float(np.max(drop_ratio)) if n else 0.0,
        "episodes_le_1pct": int(np.sum(drop_ratio <= 0.01)),
        "feasible_rate": float(np.mean(feas)) if n else 0.0,
        "feasible_rate_min": float(np.min(feas)) if n else 0.0,
        "offered_mbps_mean": float(np.mean(offered)) if n else 0.0,
        "mean_queue_mbit_mean": float(np.mean([e["mean_queue_mbit"] for e in episodes]))
        if n
        else 0.0,
        "deadline_miss_events_total": int(
            sum(int(e["deadline_miss_events"]) for e in episodes)
        ),
        "mean_rho_mean": float(np.mean([e["mean_rho"] for e in episodes])) if n else 0.0,
        "mean_pcf_mean": float(np.mean([e["mean_pcf"] for e in episodes])) if n else 0.0,
        "worker_elapsed_s_sum": float(sum(task_elapsed_s)),
        "worker_elapsed_s_max": float(max(task_elapsed_s)) if task_elapsed_s else 0.0,
        "episode_rows": episodes,
    }


def _bootstrap_ci(diff, n_boot=5000, seed=20261223):
    diff = np.asarray(diff, dtype=float)
    n = diff.size
    if n < 2:
        return [None, None]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _paired_comparisons(policies):
    """DRL 减各基线的逐 episode 配对差（同 seed 对齐）。"""
    if "drl_dynamic" not in policies:
        return {}
    drl_rows = {
        int(e["episode_index"]): e for e in policies["drl_dynamic"]["episode_rows"]
    }
    metrics = (
        ("reward", True),
        ("served_mbps", True),
        ("dropped_mbps", False),
        ("drop_ratio", False),
        ("feasible_rate", True),
    )
    out = {}
    for name, blob in policies.items():
        if name == "drl_dynamic":
            continue
        rows = {int(e["episode_index"]): e for e in blob["episode_rows"]}
        common = sorted(set(drl_rows) & set(rows))
        if not common:
            continue
        rec = {"n_paired_episodes": len(common), "episode_indices": common}
        for metric, higher_is_better in metrics:
            diff = np.asarray(
                [float(drl_rows[i][metric]) - float(rows[i][metric]) for i in common],
                dtype=float,
            )
            ci = _bootstrap_ci(diff)
            rec[metric] = {
                "mean_drl_minus_baseline": float(np.mean(diff)),
                "std_diff": float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0,
                "ci95_low": ci[0],
                "ci95_high": ci[1],
                "episodes_drl_better": int(
                    np.sum(diff > 0) if higher_is_better else np.sum(diff < 0)
                ),
                "episodes_tied": int(np.sum(diff == 0)),
                "episodes_drl_worse": int(
                    np.sum(diff < 0) if higher_is_better else np.sum(diff > 0)
                ),
            }
        out[name] = rec
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _build_tasks(policies, indices, workers, cfg_path, ckpt_path, eval_seeds):
    tasks = []
    for policy in policies:
        for chunk in _chunk_indices(policy, indices, workers):
            tasks.append(
                {
                    "policy": policy,
                    "indices": chunk,
                    "cfg_path": cfg_path,
                    "ckpt_path": ckpt_path,
                    "eval_seeds": eval_seeds,
                }
            )
    return tasks


def main():
    ap = argparse.ArgumentParser(description="Dynamic URLLC multi-policy benchmark")
    ap.add_argument(
        "--cfg",
        default=os.path.join(_DRL, "configs", "drl_urllc_dynamic.yaml"),
    )
    ap.add_argument(
        "--ckpt",
        default=os.path.join(_DRL, "runs", "dynamic_v1", "ckpt_best.pt"),
    )
    ap.add_argument(
        "--out",
        default=os.path.join(_DRL, "results", "dynamic_baselines.json"),
    )
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"并发进程数（1..{MAX_WORKERS}；超过 {MAX_WORKERS} 会被拒绝）",
    )
    ap.add_argument(
        "--policies",
        nargs="+",
        default=list(POLICY_ORDER),
        choices=list(POLICY_ORDER),
    )
    ap.add_argument("--env-seed-base", type=int, default=DEFAULT_ENV_SEED_BASE)
    ap.add_argument("--h-seed-base", type=int, default=DEFAULT_H_SEED_BASE)
    ap.add_argument("--arrival-seed-base", type=int, default=DEFAULT_ARRIVAL_SEED_BASE)
    args = ap.parse_args()

    if args.workers < 1 or args.workers > MAX_WORKERS:
        ap.error(f"--workers must be in 1..{MAX_WORKERS} (got {args.workers})")
    if args.n_episodes < 1:
        ap.error("--n-episodes must be >= 1")

    # 去重并保持规范顺序，保证输出可复现。
    chosen = [p for p in POLICY_ORDER if p in set(args.policies)]
    cfg_path = os.path.abspath(args.cfg)
    ckpt_path = os.path.abspath(args.ckpt)
    out_path = os.path.abspath(args.out)
    cfg = _load_cfg(cfg_path)
    from hdrl.common import CellSpec
    from hdrl.dynamic_env import DynamicConfig

    spec = CellSpec(**cfg["cell"])
    dyn = DynamicConfig(**cfg.get("dynamics", {}))

    indices = list(range(int(args.n_episodes)))
    eval_seeds = {
        "env_seed_base": int(args.env_seed_base),
        "h_seed_base": int(args.h_seed_base),
        "arrival_seed_base": int(args.arrival_seed_base),
    }
    env_seeds = [int(args.env_seed_base) + i for i in indices]
    h_seeds = [int(args.h_seed_base) + i for i in indices]
    arrival_seeds = [int(args.arrival_seed_base) + i for i in indices]

    print(
        f"[benchmark] policies={chosen} n_episodes={len(indices)} "
        f"workers={args.workers} cfg={cfg_path}",
        flush=True,
    )
    print(
        f"[benchmark] seeds env={eval_seeds['env_seed_base']}+0..{len(indices)-1} "
        f"h={eval_seeds['h_seed_base']}+0..{len(indices)-1} "
        f"arrival={eval_seeds['arrival_seed_base']}+0..{len(indices)-1}",
        flush=True,
    )

    tasks = _build_tasks(
        chosen, indices, args.workers, cfg_path, ckpt_path, eval_seeds
    )
    collected = {p: [] for p in chosen}
    elapsed_by_policy = {p: [] for p in chosen}
    t_start = time.time()

    def _consume(res):
        p = res["policy"]
        collected[p].extend(res["episodes"])
        elapsed_by_policy[p].append(res["elapsed_s"])
        print(
            f"[task done] {p:28s} idx={res['indices']} "
            f"elapsed={res['elapsed_s']:.1f}s "
            f"({len(collected[p])}/{len(indices)} episodes)",
            flush=True,
        )

    if args.workers == 1:
        for task in tasks:
            _consume(_run_task(task))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(args.workers)) as pool:
            for res in pool.imap_unordered(_run_task, tasks):
                _consume(res)

    policies_out = {}
    for p in chosen:
        got = sorted(int(e["episode_index"]) for e in collected[p])
        if got != indices:
            raise RuntimeError(f"policy {p} missing episodes: got {got}, expected {indices}")
        policies_out[p] = _summarize_policy(
            collected[p], elapsed_by_policy[p]
        )
        policies_out[p]["description"] = POLICY_DESCRIPTIONS[p]

    comparisons = _paired_comparisons(policies_out)
    elapsed_total = float(time.time() - t_start)
    try:
        from importlib.metadata import version as _pkg_version

        torch_version = _pkg_version("torch")
        cvxpy_version = _pkg_version("cvxpy")
    except Exception:  # pragma: no cover - metadata is only informational
        torch_version = None
        cvxpy_version = None
    meta = {
        "script": "scripts/benchmark_dynamic_baselines.py",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": elapsed_total,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch_version,
        "cvxpy_version": cvxpy_version,
        "n_episodes": len(indices),
        "episode_indices": indices,
        "workers": int(args.workers),
        "cfg_path": cfg_path,
        "ckpt_path": ckpt_path,
        "eval_seeds": {
            **eval_seeds,
            "env_seeds": env_seeds,
            "h_seeds": h_seeds,
            "arrival_seeds": arrival_seeds,
        },
        "spec": spec.__dict__,
        "dynamics": dyn.__dict__,
        "policies": list(chosen),
        "sca_starts": {
            "single": list(SINGLE_SCA_STARTS),
            "multi": list(MULTI_SCA_STARTS),
            "note": (
                "starts_for() 索引: MRT(ρc=.01,.20,.40)=0,1,2; "
                "RZF(ρc=.01,.20,.40)=3,4,5; 全部 ρ0=.25"
            ),
        },
        "urgency_grid": {
            "rho": 0.25,
            "p_c_grid": list(PC_GRID),
            "mix_grid": list(MIX_GRID),
            "beta_modes": ["uniform", "queue", "queue2", "urgency_weighted"],
            "alpha_modes": ["uniform", "top2", "top3", "g0_softmax"],
            "n_candidates_per_slot": int(
                len(PC_GRID) * len(MIX_GRID) * 4 * 4
            ),
        },
        "paired_comparisons_definition": (
            "mean_drl_minus_baseline 是逐 episode（同一 seed）配对差；"
            "ci95 为 5000 次 bootstrap 的均值差百分位置信区间；"
            "reward/served/feasible_rate 越高越好，dropped_mbps/drop_ratio 越低越好。"
        ),
    }
    out = {
        "meta": meta,
        "policies": policies_out,
        "paired_comparisons_drl_minus_baselines": comparisons,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    print("\n=== summary ===", flush=True)
    print(
        f"{'policy':28s} {'n':>2s} {'reward':>7s} {'served':>7s} "
        f"{'drop%':>7s} {'<=1%':>5s} {'feas':>6s}",
        flush=True,
    )
    for p in chosen:
        v = policies_out[p]
        print(
            f"{p:28s} {v['n_episodes']:2d} {v['reward_mean']:7.3f} "
            f"{v['served_mbps_mean']:7.1f} {100.0*v['drop_ratio_mean']:7.3f} "
            f"{v['episodes_le_1pct']:2d}/{v['n_episodes']:<2d} {v['feasible_rate']:6.3f}",
            flush=True,
        )
    print(f"\n[benchmark] total wall={elapsed_total:.1f}s; saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
