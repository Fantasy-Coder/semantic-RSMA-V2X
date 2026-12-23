# -*- coding: utf-8 -*-
"""task_baselines.py —— TaskDynamicEnv(κ=0, K8M4, 7 离散 rho 档, 真实精度表)上的
非 DRL 基线、负载校准与推荐负载评估。

独立于 DRL 训练：本脚本只读 hdrl/ 与 configs/，不生成训练标签，不写 runs 模型，
也不把任何 SCA/启发式解回灌给 DRL。所有策略都只通过 env.step_ctx(...) 执行。

运行（推荐负载已在 configs/drl_task_baselines.yaml 中给出）：
    cd project-main/drl
    ..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage all
    # 只评估最终推荐负载（新精度表出现后快速重跑）：
    ..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage final

输出（仅新增文件）：
    results/task_env_calibration.json       # 负载扫描 + 启发式参数搜索
    results/task_baseline_recommended.json  # 推荐负载 12 episodes 全量结果
    results/task_baseline_manifest.json     # 轻量索引/准确率表快照（便于比对重跑）

策略族：
    fixed_*              固定 p_c / mix / uniform beta / alpha，统一 rho 档
    random               参考随机策略（仅参考）
    urgency_rule_tuned   队列/最老任务年龄规则分配 beta + rho 档；在训练种子
                         上小网格搜索，配置名写入结果；不读 SCA
    urgency_aware_grid   每时隙在结构化候选网格上按"一步回报"精确选动作，
                         rho 再做逐用户坐标上升（HEURISTIC-MPC，不读 SCA）
    rho_greedy_pc080_mrt 固定下层动作，仅逐用户选 rho 档（消融/可选）
    myopic_rate_grid     结构化网格上每时隙仅最大化瞬时 sum rate（不看队列）
    myopic_rate_sca      单起点 SCA lineage（MRT ρc=.20, ρ0=.25，Alg1↔SCA-B），
                         每时隙一次，解投影回环境可执行的 MRT/RZF 结构化动作
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import (  # noqa: E402
    CellSpec,
    build_W,
    evaluate,
    semantic_solver,
)
from hdrl.env import lower_transform  # noqa: E402
from hdrl.semantic_accuracy import (  # noqa: E402
    DEFAULT_NEW_TABLE_PATH,
    RHO_LEVELS,
    level_to_rho,
    rho_to_level,
    sinr_to_db,
)
from hdrl.task_env import (  # noqa: E402
    EVAL_ARRIVAL_SEED_BASE,
    EVAL_ENV_SEED_BASE,
    EVAL_H_SEED_BASE,
    TRAIN_ARRIVAL_SEED_BASE,
    TRAIN_ENV_SEED_BASE,
    TRAIN_H_SEED_BASE,
    TaskDynamicConfig,
    TaskDynamicEnv,
    collect_episode,
    summarize_episodes,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(_DRL, "configs", "drl_task_baselines.yaml")
CALIB_PATH = os.path.join(_DRL, "results", "task_env_calibration.json")
FINAL_PATH = os.path.join(_DRL, "results", "task_baseline_recommended.json")
MANIFEST_PATH = os.path.join(_DRL, "results", "task_baseline_manifest.json")

RHO_LEVEL_IDX = {float(r): i for i, r in enumerate(RHO_LEVELS)}


# ==========================================================================
# 配置
# ==========================================================================
def load_cfg(path: str | None = None) -> dict:
    import yaml

    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def accuracy_snapshot(env: TaskDynamicEnv) -> dict:
    meta = dict(env.accuracy_meta)
    return {
        "source": meta.get("source"),
        "fallback": bool(meta.get("fallback", False)),
        "path": meta.get("path"),
        "mtime": meta.get("mtime"),
        "mtime_ns": meta.get("mtime_ns"),
        "size_bytes": meta.get("size_bytes"),
        "requested_new_path": meta.get("requested_new_path", DEFAULT_NEW_TABLE_PATH),
        "new_table_exists_now": bool(os.path.isfile(DEFAULT_NEW_TABLE_PATH)),
        "values_bleu1": env.accuracy_table.values.tolist(),
    }


def make_env(cfg: dict, lam: float, evaluation: bool = True) -> TaskDynamicEnv:
    base = dict(cfg.get("env", {}))
    base["arrival_tasks_per_slot"] = float(lam)
    dyn = TaskDynamicConfig(**base)
    spec = CellSpec(kappa=0.0)
    if evaluation:
        return TaskDynamicEnv.for_evaluation(spec=spec, dyn=dyn)
    return TaskDynamicEnv(
        spec=spec,
        dyn=dyn,
        env_seed_base=int(cfg.get("train_seeds", {}).get("env", TRAIN_ENV_SEED_BASE)),
        h_seed_base=int(cfg.get("train_seeds", {}).get("h", TRAIN_H_SEED_BASE)),
        arrival_seed_base=int(
            cfg.get("train_seeds", {}).get("arrival", TRAIN_ARRIVAL_SEED_BASE)
        ),
    )


# ==========================================================================
# 队列 / 一步打分工具
# ==========================================================================
def queue_fields(env: TaskDynamicEnv, ctx: dict):
    """当前有效队列 q、下一时隙开始将超时的 urgent、最老任务年龄。"""
    K = env.K
    t = int(ctx["t"])
    D = int(env.dyn.deadline_slots)
    q = np.zeros(K, dtype=float)
    urgent = np.zeros(K, dtype=float)
    age = np.zeros(K, dtype=float)
    for k, dq in enumerate(ctx["queues"]):
        for arr, cnt in dq:
            a = t - int(arr)
            if a >= D:
                continue
            amt = float(cnt)
            q[k] += amt
            if a >= D - 1:
                urgent[k] += amt
            age[k] = max(age[k], float(a))
    return q, urgent, age


def _scores_for_action(env: TaskDynamicEnv, ctx: dict, action: dict, q, urgent):
    """精确评估单个结构化动作，返回 (task_score, sum_c_mbps, served_weighted, served_vec)。

    task_score 是"当前时隙即时奖励 + 下一时隙开始不可避免的超时惩罚"的
    动作相关部分（除以 reward_norm_tasks）：
        served_weighted/N - drop_penalty*next_drop/N - backlog_penalty*q_after/N
        (- terminal_backlog_penalty*q_after/N if last step)
        (- infeasible_penalty if not serve_enabled)
    其中 next_drop = max(urgent - served, 0) 仅在未来会因超时丢的 urgent 任务。
    这是纯一步 lookahead；不看未来信道/到达，不调用 SCA。
    """
    d = env.dyn
    p, spec = env.p, env.spec
    rho_level, rho_vals = env.resolve_rho_levels(action["rho"])
    Pcomp = semantic_solver.pcomp_b(p, rho_vals, float(spec.kappa), float(spec.rho_c))
    Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
    W = build_W(
        ctx["mrt"], ctx["rzf"], action["p_c"], action["beta"],
        action["alpha_mix"], action["mix"], Ptx, residual=None, residual_scale=0.0,
    )
    ev = evaluate(ctx["h"], W, rho_vals, p, spec)
    serve_enabled = bool(ev.get("power_ok", False) and ev.get("a_feasible", False))
    c_bps = np.maximum(np.asarray(ev.get("c", np.zeros(env.K)), dtype=float), 0.0)
    cap = np.maximum(
        np.floor(c_bps * float(d.slot_s) / float(env.task_sem_bits) + 1e-9).astype(np.int64),
        0,
    )
    if serve_enabled:
        served = np.minimum(cap.astype(float), q)
    else:
        served = np.zeros(env.K, dtype=float)
    # 与 env 相同的私有 SINR → accuracy
    r_p = np.asarray(ev.get("r_p", np.zeros(env.K)), dtype=float)
    B = float(p.B_hz)
    sinr = np.maximum(np.exp2(r_p / B) - 1.0, 0.0)
    gamma_db = sinr_to_db(sinr)
    acc = np.clip(
        np.asarray(env.accuracy_table.accuracy(rho_vals, gamma_db), dtype=float),
        0.0, 1.0,
    )
    served_w = float(np.dot(served, acc))
    norm = float(env.reward_norm_tasks)
    last = (int(ctx["t"]) + 1) >= int(d.T)
    next_drop = float(np.maximum(urgent - served, 0.0).sum()) if not last else 0.0
    q_after = float((q - served).sum())
    score = served_w / norm
    score -= float(d.drop_penalty) * next_drop / norm
    score -= float(d.backlog_penalty) * q_after / norm
    if last:
        score -= float(d.terminal_backlog_penalty) * q_after / norm
    if not serve_enabled:
        score -= float(d.infeasible_penalty)
    # 解析可行性（公共流预算等）也作为硬可行判据
    feasible = bool(ev.get("feasible", False))
    if not feasible:
        score -= 1.0  # 只作为安全网；正常候选均可行
    sum_c = float(ev.get("sum_c_mbps", 0.0))
    return score, sum_c, served_w, served, feasible


# ==========================================================================
# 策略工厂：factory(env) -> policy(ctx)（每个 episode 重新建，RNG/统计独立）
# ==========================================================================
def _alpha_from_mode(K: int, g0: np.ndarray, mode: str) -> np.ndarray:
    if mode == "uniform":
        return np.full(K, 1.0 / K)
    if mode == "g0":
        w = np.maximum(np.asarray(g0, dtype=float), 1e-12)
        return w / float(w.sum())
    if mode == "top2":
        a = np.zeros(K)
        order = np.argsort(np.asarray(g0, dtype=float))
        a[order[-2:]] = 0.5
        return a
    raise ValueError(mode)


def make_fixed_factory(pc=0.20, mix=0.5, rho_level=0, beta_mode="uniform", alpha_mode="uniform"):
    def factory(env):
        K = env.K
        lv = np.full(K, int(rho_level), dtype=np.int64)
        beta = np.full(K, 1.0 / K)
        alpha = np.full(K, 1.0 / K)
        mixv = np.full(K, float(mix))

        def policy(ctx):
            return dict(rho=lv.copy(), p_c=float(pc), beta=beta, alpha_mix=alpha, mix=mixv)

        return policy

    return factory


def make_random_factory(seed=20261224):
    def factory(env):
        K = env.K
        rng = np.random.default_rng(int(seed) + int(getattr(env, "_n", 0)))
        state = {"n": 0}

        def policy(ctx):
            # 用 ctx idx 与槽位构造确定性但不重复的随机动作
            r = np.random.default_rng(int(seed) + 1000 * int(ctx["idx"]) + int(ctx["t"]))
            pc = float(r.uniform(0.05, 0.95))
            beta = r.dirichlet(np.ones(K))
            alpha = r.dirichlet(np.ones(K))
            mix = r.uniform(0.0, 1.0, size=K)
            lv = r.integers(0, len(RHO_LEVELS), size=K).astype(np.int64)
            return dict(rho=lv, p_c=pc, beta=beta, alpha_mix=alpha, mix=mix)

        return policy

    return factory


def _beta_from_rule(env, ctx, q, urgent, mode, cu, cq, power, chan_pow):
    K = env.K
    eps = 1e-3
    g0 = np.maximum(np.asarray(ctx["g0"], dtype=float), 1e-12)
    g0n = g0 / float(np.mean(g0))
    base = cu * urgent + cq * q + eps
    if mode == "urgent_only":
        base = cu * urgent + 0.1 * q + eps
    elif mode == "queue":
        base = q + 0.1 * urgent + eps
    elif mode in ("div_g0", "weak"):
        base = base / (g0n ** float(chan_pow))
    elif mode == "mul_g0":
        base = base * (g0n ** float(chan_pow))
    elif mode != "urgency":
        raise ValueError(mode)
    w = np.maximum(base, 1e-12) ** float(power)
    return w / float(w.sum())


def make_rule_factory(cfg: dict):
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        pc = float(cfg.get("pc", 0.80))
        mixv = np.full(K, float(cfg.get("mix", 0.0)))
        alpha_mode = cfg.get("alpha_mode", "uniform")
        beta_mode = cfg.get("beta_mode", "urgency")
        cu, cq = float(cfg.get("cu", 4.0)), float(cfg.get("cq", 1.0))
        power = float(cfg.get("beta_power", 1.0))
        chan_pow = float(cfg.get("chan_pow", 0.0))
        low = int(cfg.get("rho_low_level", 0))
        mid = int(cfg.get("rho_mid_level", 1))
        idle = int(cfg.get("rho_idle_level", low))

        def policy(ctx):
            q, urgent, _age = queue_fields(env, ctx)
            beta = _beta_from_rule(env, ctx, q, urgent, beta_mode, cu, cq, power, chan_pow)
            alpha = _alpha_from_mode(K, ctx["g0"], alpha_mode)
            lv = np.full(K, int(idle), dtype=np.int64)
            lv[q > 0] = int(mid)
            lv[urgent > 0] = int(low)
            return dict(rho=lv, p_c=pc, beta=beta, alpha_mix=alpha, mix=mixv)

        return policy

    return factory


def _candidate_betas(env, ctx, q, urgent, beta_modes, cu=4.0):
    K = env.K
    g0 = np.maximum(np.asarray(ctx["g0"], dtype=float), 1e-12)
    g0n = g0 / float(np.mean(g0))
    eps = 1e-3
    out = {}
    for m in beta_modes:
        if m == "uniform":
            b = np.full(K, 1.0 / K)
        elif m == "queue":
            w = q + 0.1 * urgent + eps
            b = w / w.sum()
        elif m == "urgency":
            w = cu * urgent + q + eps
            b = w / w.sum()
        elif m == "urgency_sq":
            w = (cu * urgent + q + eps) ** 2
            b = w / w.sum()
        elif m == "weak":
            w = (cu * urgent + q + eps) / g0n
            b = w / w.sum()
        elif m == "weak_sq":
            w = (cu * urgent + q + eps) / (g0n ** 2)
            b = w / w.sum()
        else:
            raise ValueError(m)
        out[m] = b
    return out


def make_mpc_factory(cfg: dict, objective="task"):
    """结构化候选网格 + 一步 lookahead 精确评估（HEURISTIC-MPC / myopic-rate）。"""
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        pc_grid = [float(x) for x in cfg.get("pc_grid", [0.20, 0.50, 0.80, 0.95])]
        mix_grid = [float(x) for x in cfg.get("mix_grid", [0.0, 0.5, 1.0])]
        alpha_modes = list(cfg.get("alpha_modes", ["uniform", "g0"]))
        beta_modes = list(cfg.get("beta_modes", ["uniform", "queue", "urgency", "weak"]))
        rho_stage1 = [int(x) for x in cfg.get("rho_stage1_levels", [0, 1])]
        rho_refine = [int(x) for x in cfg.get("rho_refine_levels", [0, 1, 2, 3])]
        cu = float(cfg.get("cu", 4.0))
        stats = {
            "evals": 0, "sum_c_sca": [], "evals_per_slot": [],
            "act_n": 0, "act_slots": 0,
            "act_rho_counts": [0] * len(RHO_LEVELS),
            "act_rho_sum": 0.0, "act_pc_sum": 0.0, "act_mix_sum": 0.0,
            "act_alpha_sum": np.zeros(K), "act_beta_sum": np.zeros(K),
        }

        def _record_action(act):
            lv = np.asarray(act["rho"], dtype=np.int64).reshape(-1)
            rv = level_to_rho(lv)
            stats["act_n"] += int(lv.size)
            stats["act_slots"] += 1
            for x in lv:
                stats["act_rho_counts"][int(x)] += 1
            stats["act_rho_sum"] += float(np.sum(rv))
            stats["act_pc_sum"] += float(act["p_c"])
            stats["act_mix_sum"] += float(np.sum(np.asarray(act["mix"], dtype=float)))
            stats["act_alpha_sum"] += np.asarray(act["alpha_mix"], dtype=float).reshape(-1)
            stats["act_beta_sum"] += np.asarray(act["beta"], dtype=float).reshape(-1)

        def policy(ctx):
            q, urgent, _age = queue_fields(env, ctx)
            qsum = float(q.sum())
            if qsum <= 1e-12:
                # 无任务：选最省计算/最保守动作（不影响当前服务），但仍计入一次
                default_action = dict(
                    rho=np.zeros(K, dtype=np.int64), p_c=0.20,
                    beta=np.full(K, 1.0 / K), alpha_mix=np.full(K, 1.0 / K),
                    mix=np.full(K, 0.5),
                )
                _record_action(default_action)
                return default_action
            betas = _candidate_betas(env, ctx, q, urgent, beta_modes, cu=cu)
            alphas = {m: _alpha_from_mode(K, ctx["g0"], m) for m in alpha_modes}
            mix_cache = {m: np.full(K, m) for m in mix_grid}
            best = None
            best_key = None
            n_eval = 0
            for pc in pc_grid:
                for mx in mix_grid:
                    mixv = mix_cache[mx]
                    for am in alpha_modes:
                        alpha = alphas[am]
                        for bm, beta in betas.items():
                            for lv in rho_stage1:
                                action = dict(
                                    rho=np.full(K, lv, dtype=np.int64), p_c=pc,
                                    beta=beta, alpha_mix=alpha, mix=mixv,
                                )
                                sc, sum_c, sw, served, feas = _scores_for_action(
                                    env, ctx, action, q, urgent
                                )
                                n_eval += 1
                                if objective == "sum_rate":
                                    key = (float(feas), sum_c, sc)
                                else:
                                    key = (sc, sw, sum_c)
                                if best_key is None or key > best_key:
                                    best_key = key
                                    best = action
            if objective == "task" and best is not None:
                # 逐用户 rho 坐标上升（仅对有任务的用户；idle 用户保持 level 0 最省 Pcomp）
                lv_vec = np.asarray(best["rho"], dtype=np.int64).copy()
                active = [k for k in range(K) if q[k] > 0 or urgent[k] > 0]
                for k in active:
                    cur_best_key = None
                    cur_best_lv = int(lv_vec[k])
                    for cand_lv in rho_refine:
                        lv_try = lv_vec.copy()
                        lv_try[k] = int(cand_lv)
                        action = dict(best)
                        action["rho"] = lv_try
                        sc, sum_c, sw, served, feas = _scores_for_action(
                            env, ctx, action, q, urgent
                        )
                        n_eval += 1
                        key = (sc, sw, sum_c)
                        if cur_best_key is None or key > cur_best_key:
                            cur_best_key = key
                            cur_best_lv = int(cand_lv)
                    lv_vec[k] = cur_best_lv
                best["rho"] = lv_vec
            stats["evals"] += n_eval
            stats["evals_per_slot"].append(n_eval)
            _record_action(best)
            return best

        policy.stats = stats
        return policy

    return factory


def make_rho_greedy_factory(base_cfg: dict, levels=(0, 1, 2, 3, 4, 5, 6)):
    """固定下层动作，仅逐用户对 rho 档做一步回报坐标上升。"""
    base_cfg = dict(base_cfg)

    def factory(env):
        K = env.K
        pc = float(base_cfg.get("pc", 0.80))
        mixv = np.full(K, float(base_cfg.get("mix", 0.0)))
        beta = np.full(K, 1.0 / K)
        alpha = np.full(K, 1.0 / K)
        stats = {"evals": 0}

        def policy(ctx):
            q, urgent, _age = queue_fields(env, ctx)
            lv = np.zeros(K, dtype=np.int64)
            if float(q.sum()) > 1e-12:
                active = [k for k in range(K) if q[k] > 0 or urgent[k] > 0]
                for k in active:
                    best_key, best_lv = None, int(lv[k])
                    for cand in levels:
                        lv_try = lv.copy()
                        lv_try[k] = int(cand)
                        action = dict(rho=lv_try, p_c=pc, beta=beta, alpha_mix=alpha, mix=mixv)
                        sc, sum_c, sw, served, feas = _scores_for_action(
                            env, ctx, action, q, urgent
                        )
                        stats["evals"] += 1
                        key = (sc, sw, sum_c)
                        if best_key is None or key > best_key:
                            best_key, best_lv = key, int(cand)
                    lv[k] = best_lv
            return dict(rho=lv, p_c=pc, beta=beta, alpha_mix=alpha, mix=mixv)

        policy.stats = stats
        return policy

    return factory


def _project_W_to_action(env: TaskDynamicEnv, ctx: dict, W, rho):
    """把 SCA 的 (W, rho) 投影到环境可执行的 MRT/RZF 结构化动作。

    - p_c = ||w0||² / Ptx；
    - beta_k ∝ ||w_k||²，归一化到剩余私有功率；
    - alpha：最小二乘求实数组合 alpha 使 alpha @ mrt ≈ w0/||w0||；
    - mix_k：把私有方向投影到 rzf_k - mrt_k 的一维插值上并 clip 到 [0,1]。
    投影后再由环境 build_W 重建并精确评估；投影损失在 stats 中记录。
    """
    K, M = env.K, env.M
    W = np.asarray(W, dtype=complex)
    rho_lv, rho_vals = env.resolve_rho_levels(np.asarray(rho, dtype=float).reshape(-1))
    Pcomp = semantic_solver.pcomp_b(
        env.p, rho_vals, float(env.spec.kappa), float(env.spec.rho_c)
    )
    Ptx = max(float(env.p.P_max) - float(Pcomp), 1e-9)
    w0 = W[0]
    p_c = float(np.sum(np.abs(w0) ** 2) / Ptx)
    p_c = float(np.clip(p_c, 0.0, 0.95))
    priv = np.sum(np.abs(W[1:]) ** 2, axis=1)
    denom = max((1.0 - p_c) * Ptx, 1e-12)
    beta = priv / denom
    if beta.sum() <= 1e-12:
        beta = np.full(K, 1.0 / K)
    else:
        beta = beta / beta.sum()
    mrt = ctx["mrt"]
    v0 = w0 / max(float(np.linalg.norm(w0)), 1e-30)
    A = mrt.T  # (M,K), want A alpha ≈ v0 with real alpha
    B = np.vstack([A.real, A.imag])
    b = np.concatenate([v0.real, v0.imag])
    alpha, *_ = np.linalg.lstsq(B, b, rcond=None)
    alpha = np.asarray(alpha, dtype=float)
    mix = np.zeros(K, dtype=float)
    for k in range(K):
        nrm = float(np.linalg.norm(W[k + 1]))
        if nrm <= 1e-30:
            mix[k] = 0.5
            continue
        d = W[k + 1] / nrm
        base = mrt[k]
        dd = ctx["rzf"][k] - base
        den = float(np.real(np.vdot(dd, dd)))
        if den <= 1e-30:
            mix[k] = 0.5
        else:
            t = float(np.real(np.vdot(d - base, dd)) / den)
            mix[k] = float(np.clip(t, 0.0, 1.0))
    return dict(rho=rho_lv, p_c=p_c, beta=beta, alpha_mix=alpha, mix=mix)


def make_myopic_sca_factory():
    """单起点短视 SCA：每个时隙 MRT(ρc=.20)、ρ0=.25 一条 Alg1↔SCA-B lineage。"""

    def factory(env):
        from hdrl.expert import _lineage, starts_for

        p = env.p
        K = env.K
        rho0 = np.full(K, 0.25)
        stats = {"slots": 0, "sum_c_sca": [], "sum_c_W_eval": [], "sum_c_proj": [],
                 "rho_levels": [], "stops": [], "lineage_wall_s": []}

        def policy(ctx):
            t0 = time.perf_counter()
            cands = starts_for(ctx["g0"], ctx["h"], rho0, p, env.spec)
            # 单起点：MRT, ρc=.20（starts_for 第 2 个）
            _kind, W0 = cands[1]
            b, stop = _lineage(ctx["h"], rho0, W0, p, env.spec)
            dt = time.perf_counter() - t0
            stats["lineage_wall_s"].append(dt)
            stats["stops"].append(str(stop))
            if b is None:
                action = dict(
                    rho=np.zeros(K, dtype=np.int64), p_c=0.20,
                    beta=np.full(K, 1.0 / K), alpha_mix=np.full(K, 1.0 / K),
                    mix=np.full(K, 0.5),
                )
                stats["sum_c_sca"].append(float("nan"))
                stats["sum_c_W_eval"].append(float("nan"))
                stats["sum_c_proj"].append(float("nan"))
                stats["rho_levels"].append([0] * K)
                stats["slots"] += 1
                return action
            W = np.asarray(b["W"], dtype=complex)
            rho = np.asarray(b["rho"], dtype=float)
            action = _project_W_to_action(env, ctx, W, rho)
            # 投影后的实际 sum c
            lv, rv = env.resolve_rho_levels(action["rho"])
            Pcomp = semantic_solver.pcomp_b(p, rv, float(env.spec.kappa), float(env.spec.rho_c))
            Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
            Wp = build_W(ctx["mrt"], ctx["rzf"], action["p_c"], action["beta"],
                         action["alpha_mix"], action["mix"], Ptx)
            evp = evaluate(ctx["h"], Wp, rv, p, env.spec)
            stats["sum_c_sca"].append(float(b["value"]))
            # 直接评估 SCA 返回的 W（不经结构化投影），用于记录投影损失 / 求解器自报值
            evW = evaluate(ctx["h"], W, rho, p, env.spec)
            stats["sum_c_W_eval"].append(float(evW["sum_c_mbps"]))
            stats["sum_c_proj"].append(float(evp["sum_c_mbps"]))
            stats["rho_levels"].append(rv.tolist())
            stats["slots"] += 1
            return action

        policy.stats = stats
        return policy

    return factory


# ==========================================================================
# 评估
# ==========================================================================
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def rollout(env, indices, factory, name, keep_rows=True, policy_config=None):
    episodes = []
    for i in indices:
        policy = factory(env)
        ctx = env.make_episode(int(i))
        t0 = time.perf_counter()
        res = collect_episode(env, ctx, policy)
        dt = time.perf_counter() - t0
        res = dict(res)
        res["episode_idx"] = int(i)
        res["policy"] = name
        res["elapsed_s"] = float(dt)
        stats = getattr(policy, "stats", None)
        if stats:
            if stats.get("act_n", 0) > 0:
                n_act = int(stats["act_n"])
                n_slots = max(int(stats.get("act_slots", 0)), 1)
                counts = [int(c) for c in stats["act_rho_counts"]]
                res["action_stats"] = {
                    "n_user_actions": n_act,
                    "n_slots": n_slots,
                    "rho_level_counts": counts,
                    "rho_level_fracs": [c / n_act for c in counts],
                    "mean_level": float(sum(i * c for i, c in enumerate(counts)) / n_act),
                    "mean_rho": float(stats["act_rho_sum"] / n_act),
                    "mean_pcf": float(stats["act_pc_sum"] / n_slots),
                    "mean_mix": float(stats["act_mix_sum"] / n_act),
                    # alpha/beta 每时隙和为 1；按 slot 数求每个用户的时隙均值
                    "mean_alpha": (np.asarray(stats["act_alpha_sum"], dtype=float) / n_slots).tolist(),
                    "mean_beta": (np.asarray(stats["act_beta_sum"], dtype=float) / n_slots).tolist(),
                }
            s = {}
            for k, v in stats.items():
                if k.startswith("act_"):
                    continue
                if isinstance(v, list) and v and isinstance(v[0], (list, tuple, np.ndarray)):
                    s[k] = v
                elif isinstance(v, list):
                    try:
                        arr = np.asarray(v, dtype=float)
                    except (TypeError, ValueError):
                        s[k] = list(v)
                        continue
                    s[k] = {
                        "mean": float(np.nanmean(arr)) if np.isfinite(arr).any() else None,
                        "min": float(np.nanmin(arr)) if np.isfinite(arr).any() else None,
                        "max": float(np.nanmax(arr)) if np.isfinite(arr).any() else None,
                        "n": int(arr.size),
                    }
                else:
                    s[k] = v
            res["policy_stats"] = s
        if not keep_rows:
            res.pop("rows", None)
        episodes.append(res)
    summary = summarize_episodes(episodes)
    out = {
        "description": policy_config.get("description", "") if policy_config else "",
        "config": dict(policy_config.get("config", {})) if policy_config else {},
        "episodes": episodes,
        "summary": summary,
    }
    return out


# ==========================================================================
# 策略集合
# ==========================================================================
def fixed_policy_specs(cfg: dict):
    specs = []
    for item in cfg.get("fixed_policies", []):
        d = dict(cfg.get("fixed_defaults", {}))
        d.update(item)
        name = d.pop("name")
        desc = d.pop("description", "")
        specs.append(
            (name, make_fixed_factory(
                pc=float(d.get("pc", 0.20)), mix=float(d.get("mix", 0.5)),
                rho_level=int(d.get("rho_level", 0)), beta_mode=d.get("beta_mode", "uniform"),
                alpha_mode=d.get("alpha_mode", "uniform"),
            ), {"description": desc, "config": d})
        )
    return specs


def _select_load_recommendation(scan: dict, cfg: dict) -> dict:
    """从扫描结果中推荐负载：强启发式 drop 在 [2%,10%] 且相对固定策略有优化空间。"""
    lambdas = [float(x) for x in scan["lambdas"]]
    rows = []
    for lam in lambdas:
        heur = scan["policies"].get("urgency_aware_grid", {}).get("per_lambda", {}).get(f"{lam:g}", {})
        hs = heur.get("summary", {})
        fixed_drops = []
        fixed_wcr = []
        for pname, pdata in scan["policies"].items():
            if not pname.startswith("fixed_"):
                continue
            s = pdata.get("per_lambda", {}).get(f"{lam:g}", {}).get("summary", {})
            if s:
                fixed_drops.append(float(s.get("pooled_drop_ratio", 0.0)))
                fixed_wcr.append(float(s.get("pooled_accuracy_weighted_completion_rate", 0.0)))
        hdrop = hs.get("pooled_drop_ratio")
        hwcr = hs.get("pooled_accuracy_weighted_completion_rate")
        row = {
            "lambda": lam,
            "heuristic_drop": hdrop,
            "heuristic_wcr": hwcr,
            "best_fixed_wcr": max(fixed_wcr) if fixed_wcr else None,
            "min_fixed_drop": min(fixed_drops) if fixed_drops else None,
            "in_target_band": bool(
                hdrop is not None and 0.02 <= float(hdrop) <= 0.10
            ),
            "room_over_best_fixed_wcr": (
                float(hwcr) - max(fixed_wcr)
                if hwcr is not None and fixed_wcr else None
            ),
        }
        rows.append(row)
    band = [r for r in rows if r["in_target_band"]]
    if band:
        # 在 2-10% drop 带内选"高负载且启发式相对最佳固定策略有正向增益"的点；
        # 若都无正向增益则取带内最接近 5% 的点；否则取带内最高负载。
        pos = [r for r in band if (r["room_over_best_fixed_wcr"] or 0) > 0]
        if pos:
            chosen = max(pos, key=lambda r: r["lambda"])
            rule = "target band 2-10%; highest lambda with heuristic wcr > best fixed wcr"
        else:
            chosen = min(band, key=lambda r: abs(float(r["heuristic_drop"]) - 0.05))
            rule = "target band 2-10%; closest to 5% drop (no wcr room over best fixed)"
    else:
        chosen = min(rows, key=lambda r: abs((r["heuristic_drop"] or 1.0) - 0.05))
        rule = "no lambda in 2-10% band; closest to 5% heuristic drop"
    return {"chosen_lambda": float(chosen["lambda"]), "rule": rule, "per_lambda": rows}


def run_search(cfg: dict, lam: float, verbose=True) -> dict:
    """在训练种子上对 urgency_rule 做小型网格搜索（不使用评估种子）。"""
    s = cfg.get("search", {})
    if not s.get("enabled", True):
        return {"enabled": False}
    env = make_env(cfg, lam, evaluation=False)
    indices = list(s.get("episodes", [0, 1, 2]))
    grid = s.get("grid", {})
    pcs = list(grid.get("pc", [0.20, 0.50, 0.80]))
    mixes = list(grid.get("mix", [0.0, 0.5]))
    alphas = list(grid.get("alpha_modes", ["uniform", "g0"]))
    beta_modes = list(grid.get("beta_modes", ["urgency", "div_g0"]))
    cus = list(grid.get("cu", [4.0]))
    powers = list(grid.get("beta_power", [1.0]))
    chan_pows = list(grid.get("chan_pow", [1.0]))
    mids = list(grid.get("rho_mid_levels", [0, 1]))
    lows = list(grid.get("rho_low_levels", [0]))
    idles = list(grid.get("rho_idle_levels", [0]))
    use_power = any(float(x) != 1.0 for x in powers)
    results = []
    t0 = time.time()
    for pc, mx, am, bm, cu, mid, low, idle in itertools.product(
        pcs, mixes, alphas, beta_modes, cus, mids, lows, idles
    ):
        for power in (powers if use_power else [powers[0]]):
            for cp in (chan_pows if "div" in bm or "mul" in bm else [1.0]):
                c = {
                    "pc": float(pc), "mix": float(mx), "alpha_mode": am,
                    "beta_mode": bm, "cu": float(cu), "cq": 1.0,
                    "beta_power": float(power), "chan_pow": float(cp),
                    "rho_low_level": int(low), "rho_mid_level": int(mid),
                    "rho_idle_level": int(idle),
                }
                out = rollout(env, indices, make_rule_factory(c), "urgency_rule", keep_rows=False)
                summ = out["summary"]
                results.append({
                    "config": c,
                    "summary": summ,
                })
                if verbose and len(results) % 20 == 0:
                    print(f"[search] {len(results)} configs ..., best so far "
                          f"wcr={max(r['summary']['pooled_accuracy_weighted_completion_rate'] for r in results):.4f}",
                          flush=True)
    results.sort(
        key=lambda r: (
            r["summary"]["pooled_accuracy_weighted_completion_rate"],
            r["summary"]["mean_reward_per_episode"],
        ),
        reverse=True,
    )
    best = results[0]
    name = (
        f"rule_pc{best['config']['pc']:g}_mix{best['config']['mix']:g}_a-{best['config']['alpha_mode']}"
        f"_b-{best['config']['beta_mode']}_cu{best['config']['cu']:g}_p{best['config']['beta_power']:g}"
        f"_cp{best['config']['chan_pow']:g}_rho{best['config']['rho_low_level']}-"
        f"{best['config']['rho_mid_level']}-{best['config']['rho_idle_level']}"
    )
    return {
        "enabled": True,
        "lambda": lam,
        "env": "train seeds (20000/2100000/3000000)",
        "episode_indices": indices,
        "n_configs": len(results),
        "elapsed_s": round(time.time() - t0, 3),
        "selection_objective": "pooled accuracy_weighted_completion_rate (tie: mean reward)",
        "best_config_name": name,
        "best_config": best["config"],
        "best_summary": best["summary"],
        "top10": results[:10],
        "note": "只用训练种子做规则超参选择；评估种子 7000/2700000/3700000 未参与搜索。",
    }


# ==========================================================================
# 大样本最终对照（24ep / 48ep）+ urgency action-level 统计 + DRL p3 配对对比
# ==========================================================================
EXTENDED_POLICIES = (
    "fixed_pc080_mrt_rho025",
    "fixed_pc020_mix050_rho025",
    "urgency_aware_grid",
    "rho_greedy_pc080_mrt",
    "myopic_rate_grid",
)


def _compact_episode_metrics(e: dict) -> dict:
    keys = (
        "episode_idx", "reward", "arrived_tasks", "completed_tasks", "dropped_tasks",
        "pending_tasks_end", "deadline_dropped_tasks", "overflow_dropped_tasks",
        "completion_rate", "drop_ratio", "accuracy_weighted_completion_rate",
        "mean_accuracy_completed", "worst_user_drop_ratio", "mean_user_drop_ratio",
        "worst_user_completion_rate", "mean_queue_tasks", "max_queue_tasks",
        "feasible_steps", "steps_measured", "mean_accuracy", "elapsed_s",
        "accuracy_source",
    )
    out = {k: e.get(k) for k in keys if k in e}
    out["user_arrived_tasks"] = e.get("user_arrived_tasks")
    out["user_completed_tasks"] = e.get("user_completed_tasks")
    out["user_dropped_tasks"] = e.get("user_dropped_tasks")
    out["user_drop_ratio"] = e.get("user_drop_ratio")
    return out


def _aggregate_action_stats(policy_out: dict):
    eps = [e for e in policy_out["episodes"] if "action_stats" in e]
    if not eps:
        return None
    scalar_keys = ("mean_level", "mean_rho", "mean_pcf", "mean_mix")
    vec_keys = ("rho_level_fracs", "mean_alpha", "mean_beta")
    agg = {
        "n_episodes": len(eps),
        "episode_indices": [e["episode_idx"] for e in eps],
        "mean": {}, "std": {},
        "per_episode": [],
    }
    for k in scalar_keys:
        vals = np.asarray([e["action_stats"][k] for e in eps], dtype=float)
        agg["mean"][k] = float(vals.mean())
        agg["std"][k] = float(vals.std())
    for k in vec_keys:
        arr = np.asarray([e["action_stats"][k] for e in eps], dtype=float)
        agg["mean"][k] = arr.mean(axis=0).tolist()
        agg["std"][k] = arr.std(axis=0).tolist()
    for e in eps:
        a = dict(e["action_stats"])
        a["episode_idx"] = e["episode_idx"]
        agg["per_episode"].append(a)
    return agg


def _drl_p3_comparison(heur_out: dict, n_common: int):
    """与 results/task_drl_eval_newtab_L8_s{0,1,2}_p3.json 按 episode 配对。"""
    heur_by_idx = {int(e["episode_idx"]): e for e in heur_out["episodes"]}
    idxs = list(range(min(int(n_common), 24)))
    drl = {}
    for s in (0, 1, 2):
        path = os.path.join(
            _DRL, "results", f"task_drl_eval_newtab_L8_s{s}_p3.json"
        )
        if not os.path.isfile(path):
            return {"available": False, "reason": f"missing {path}"}
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("accuracy_source") != "new_v2x_domain":
            return {"available": False, "reason": f"{path} not new_v2x_domain"}
        drl[s] = {int(e["seed"]): e for e in d["episodes"]}

    def _pooled(eps):
        arr = sum(int(e["arrived_tasks"]) for e in eps)
        comp = sum(int(e["completed_tasks"]) for e in eps)
        drop = sum(int(e["dropped_tasks"]) for e in eps)
        wgt = sum(float(e["weighted_completed"]) for e in eps)
        rew = np.asarray([float(e["reward"]) for e in eps], dtype=float)
        wd = np.asarray([float(e["worst_user_drop_ratio"]) for e in eps], dtype=float)
        return {
            "n_episodes": len(eps),
            "reward_mean": float(rew.mean()),
            "reward_std_within_episodes": float(rew.std()),
            "completed_tasks_total": int(comp),
            "arrived_total": int(arr),
            "completed_tasks_per_episode": float(comp / len(eps)),
            "pooled_completion_rate": float(comp / arr),
            "pooled_weighted_completion_rate": float(wgt / arr),
            "pooled_drop_ratio": float(drop / arr),
            "worst_user_drop_mean": float(wd.mean()),
            "worst_user_drop_max": float(wd.max()),
            "mean_accuracy_completed_weighted": float(wgt / max(comp, 1)),
        }

    metrics = (
        ("reward", "reward_mean"),
        ("accuracy_weighted_completion_rate", "pooled_weighted_completion_rate"),
        ("drop_ratio", "pooled_drop_ratio"),
        ("worst_user_drop_ratio", "worst_user_drop_mean"),
        ("completed_tasks", "completed_tasks_per_episode"),
    )
    drl_seed_metrics = {
        f"seed{s}": _pooled([drl[s][i] for i in idxs]) for s in (0, 1, 2)
    }
    paired = {}
    for hkey, label in metrics:
        hv = np.asarray([float(heur_by_idx[i][hkey]) for i in idxs], dtype=float)
        per_seed = {}
        for s in (0, 1, 2):
            dv = np.asarray([float(drl[s][i][hkey]) for i in idxs], dtype=float)
            diff = hv - dv
            per_seed[f"seed{s}"] = {
                "drl_mean": float(dv.mean()),
                "heur_mean": float(hv.mean()),
                "diff_heur_minus_drl_mean": float(diff.mean()),
                "diff_std": float(diff.std()),
                "heur_wins": int((diff > 0).sum()),
                "n_episodes": int(len(diff)),
                "paired_t": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-30)),
            }
        dv_avg = np.asarray(
            [np.mean([float(drl[s][i][hkey]) for s in (0, 1, 2)]) for i in idxs], dtype=float
        )
        diff_avg = hv - dv_avg
        seed_means = [per_seed[f"seed{s}"]["diff_heur_minus_drl_mean"] for s in (0, 1, 2)]
        paired[label] = {
            "heur_mean": float(hv.mean()),
            "drl_seed_mean_of_means": float(np.mean(seed_means) + hv.mean()),
            "diff_vs_3seed_episode_avg_mean": float(diff_avg.mean()),
            "diff_vs_3seed_episode_avg_std": float(diff_avg.std()),
            "heur_wins_vs_3seed_avg": int((diff_avg > 0).sum()),
            "paired_t_vs_3seed_avg": float(
                diff_avg.mean() / (diff_avg.std(ddof=1) / np.sqrt(len(diff_avg)) + 1e-30)
            ),
            "per_seed": per_seed,
            "heur_minus_drl_seed_mean": float(np.mean(seed_means)),
            "heur_minus_drl_seed_std_across_seeds": float(np.std(seed_means)),
        }
    return {
        "available": True,
        "drl_source": [
            f"results/task_drl_eval_newtab_L8_s{s}_p3.json" for s in (0, 1, 2)
        ],
        "drl_summary_source": "results/task_drl_newtab_final_summary.json",
        "n_common_episodes": len(idxs),
        "episode_indices": idxs,
        "paired_definition": "paired by episode index/seed 0..N-1; diff = urgency_aware_grid - DRL; positive reward/wcr/completed is better, positive drop/worst-drop means heuristic worse. paired_t = mean(diff)/(std(diff)/sqrt(N)).",
        "heur_pooled": _pooled([heur_by_idx[i] for i in idxs]),
        "drl_seed_pooled": drl_seed_metrics,
        "paired": paired,
        "note": "DRL p3 files each contain 24 eval episodes (0-23); for 48ep heuristic we pair only the common first 24. DRL per-seed metrics are also summarized in task_drl_newtab_final_summary.json families.continuation_p3_final.",
    }


def run_extended(cfg: dict, lam: float, n_ep: int):
    """24/48 独立评估 episodes；保存 results/task_baseline_recommended_{n}ep.json。"""
    env = make_env(cfg, lam)
    acc = accuracy_snapshot(env)
    indices = list(range(int(n_ep)))
    print(f"[extended] lambda={lam:g} n_episodes={n_ep} accuracy={acc['source']} fallback={acc['fallback']}", flush=True)
    fixed_map = {n: (f, p) for n, f, p in fixed_policy_specs(cfg)}
    specs = []
    for n in ("fixed_pc080_mrt_rho025", "fixed_pc020_mix050_rho025"):
        f, p = fixed_map[n]
        specs.append((n, f, p))
    mpc_cfg = dict(cfg.get("urgency_aware_grid", {}))
    specs.append((
        "urgency_aware_grid", make_mpc_factory(mpc_cfg, objective="task"),
        {"description": "HEURISTIC-MPC (see 12ep final): structured candidate grid + one-step task "
                        "score + per-user rho coordinate ascent; no SCA/DRL",
         "config": mpc_cfg},
    ))
    rg_cfg = dict(cfg.get("rho_greedy", {}))
    specs.append((
        "rho_greedy_pc080_mrt", make_rho_greedy_factory(rg_cfg),
        {"description": "fixed lower action p_c=.80/mix=0/uniform beta,alpha + per-user rho coordinate ascent",
         "config": rg_cfg},
    ))
    my_cfg = dict(cfg.get("myopic_rate_grid", {}))
    specs.append((
        "myopic_rate_grid", make_mpc_factory(my_cfg, objective="sum_rate"),
        {"description": "queue-blind structured grid maximizing instantaneous sum_c_mbps",
         "config": my_cfg},
    ))
    final_out = {
        "recommended_lambda": lam,
        "episode_indices": indices,
        "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": lam},
        "accuracy": acc,
        "policies": {},
        "comparison": [],
    }
    for name, factory, pcfg in specs:
        out = rollout(env, indices, factory, name, keep_rows=True, policy_config=pcfg)
        final_out["policies"][name] = out
        sm = out["summary"]
        row = {
            "policy": name, "n_episodes": sm["n_episodes"],
            "arrived_tasks": sm["total_arrived_tasks"],
            "completed_tasks": sm["total_completed_tasks"],
            "dropped_tasks": sm["total_dropped_tasks"],
            "pooled_drop_ratio": sm["pooled_drop_ratio"],
            "mean_drop_ratio": sm["mean_drop_ratio"],
            "max_drop_ratio": sm["max_drop_ratio"],
            "mean_worst_user_drop_ratio": sm["mean_worst_user_drop_ratio"],
            "max_worst_user_drop_ratio": sm["max_worst_user_drop_ratio"],
            "completion_rate": sm["pooled_completion_rate"],
            "accuracy_weighted_completion_rate": sm["pooled_accuracy_weighted_completion_rate"],
            "mean_accuracy_completed": sm["mean_accuracy_completed_weighted"],
            "mean_reward_per_episode": sm["mean_reward_per_episode"],
            "std_reward_per_episode": sm["std_reward_per_episode"],
            "frac_episodes_drop_le_1pct": sm["frac_episodes_drop_le_1pct"],
            "frac_episodes_worst_user_drop_le_1pct": sm["frac_episodes_worst_user_drop_le_1pct"],
            "feasible_steps": int(sum(e["feasible_steps"] for e in out["episodes"])),
            "steps_measured": int(sum(e["steps_measured"] for e in out["episodes"])),
            "infeasible_steps": int(sum(e["infeasible_steps"] for e in out["episodes"])),
            "mean_elapsed_s_per_episode": float(np.mean([e["elapsed_s"] for e in out["episodes"]])),
        }
        final_out["comparison"].append(row)
        print(f"[extended {n_ep}ep {name:28s}] drop={row['pooled_drop_ratio']:.4f} "
              f"wcr={row['accuracy_weighted_completion_rate']:.4f} "
              f"rew={row['mean_reward_per_episode']:.3f}±{row['std_reward_per_episode']:.3f} "
              f"worstDrop={row['mean_worst_user_drop_ratio']:.4f} t={row['mean_elapsed_s_per_episode']:.3f}s/ep",
              flush=True)
    heur = final_out["policies"]["urgency_aware_grid"]
    final_out["urgency_aware_grid_action_stats"] = _aggregate_action_stats(heur)
    final_out["urgency_aware_grid_per_episode"] = [
        _compact_episode_metrics(e) for e in heur["episodes"]
    ]
    n_common = min(int(n_ep), 24)
    final_out["comparison_first24"] = [
        {
            "policy": row["policy"],
            "n_episodes": n_common,
            **{
                k: v for k, v in summarize_episodes(
                    [e for e in final_out["policies"][row["policy"]]["episodes"] if int(e["episode_idx"]) < n_common]
                ).items()
                if k in ("total_arrived_tasks", "total_completed_tasks", "total_dropped_tasks",
                         "pooled_drop_ratio", "pooled_completion_rate",
                         "pooled_accuracy_weighted_completion_rate", "mean_reward_per_episode",
                         "std_reward_per_episode", "mean_worst_user_drop_ratio",
                         "max_worst_user_drop_ratio")
            },
        }
        for row in final_out["comparison"]
    ]
    final_out["drl_p3_comparison"] = _drl_p3_comparison(heur, n_common)
    final_out["accuracy_at_end"] = accuracy_snapshot(make_env(cfg, lam))
    doc = {
        "meta": {
            "script": "scripts/task_baselines.py",
            "stage": "extended",
            "n_episodes": n_ep,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": CONFIG_PATH,
            "note": "larger-sample final comparison on new_v2x_domain; preserves 12ep task_baseline_recommended.json",
        },
        "final": final_out,
    }
    out_path = os.path.join(_DRL, "results", f"task_baseline_recommended_{n_ep}ep.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(doc), f, ensure_ascii=False, indent=2)
    print(f"[extended done] wrote {out_path}", flush=True)
    return doc


def update_extended_aggregates(lam: float):
    """保留 12ep manifest/summary，写入含 12/24/48ep 的新 manifest/summary。"""
    import shutil

    res_dir = os.path.join(_DRL, "results")
    base_manifest = os.path.join(res_dir, "task_baseline_manifest.json")
    base_summary = os.path.join(res_dir, "task_baseline_summary.json")
    m12 = os.path.join(res_dir, "task_baseline_manifest_12ep.json")
    s12 = os.path.join(res_dir, "task_baseline_summary_12ep.json")
    if os.path.isfile(base_manifest) and not os.path.isfile(m12):
        shutil.copyfile(base_manifest, m12)
    if os.path.isfile(base_summary) and not os.path.isfile(s12):
        shutil.copyfile(base_summary, s12)
    manifest = json.load(open(m12 if os.path.isfile(m12) else base_manifest, "r", encoding="utf-8"))
    summary = json.load(open(s12 if os.path.isfile(s12) else base_summary, "r", encoding="utf-8"))
    man = dict(manifest)
    man["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    man["recommended_lambda"] = lam
    man["sample_sizes"] = {}
    files = {
        12: "results/task_baseline_recommended.json",
        24: "results/task_baseline_recommended_24ep.json",
        48: "results/task_baseline_recommended_48ep.json",
    }
    ext = {}
    drl_cmp = None
    for n, rel in files.items():
        p = os.path.join(_DRL, rel)
        if not os.path.isfile(p):
            continue
        d = json.load(open(p, "r", encoding="utf-8"))
        fin = d["final"]
        man["sample_sizes"][f"{n}ep"] = {
            "file": rel,
            "n_episodes": n,
            "episode_indices": fin.get("episode_indices", []),
            "comparison": fin["comparison"],
        }
        ext[f"{n}ep"] = {
            "file": rel,
            "n_episodes": n,
            "episode_indices": fin.get("episode_indices", []),
            "comparison": fin["comparison"],
        }
        if n > 12:
            ext[f"{n}ep"]["urgency_aware_grid_action_stats"] = fin.get("urgency_aware_grid_action_stats")
            ext[f"{n}ep"]["urgency_aware_grid_per_episode"] = fin.get("urgency_aware_grid_per_episode")
            ext[f"{n}ep"]["drl_p3_comparison"] = fin.get("drl_p3_comparison")
            ext[f"{n}ep"]["comparison_first24"] = fin.get("comparison_first24")
            if fin.get("drl_p3_comparison") is not None:
                drl_cmp = fin["drl_p3_comparison"]
    # 兼容旧读取：manifest 的 comparison 指向最新最大样本
    latest = "48ep" if "48ep" in man["sample_sizes"] else (
        "24ep" if "24ep" in man["sample_sizes"] else "12ep"
    )
    man["primary_sample"] = latest
    man["comparison"] = man["sample_sizes"][latest]["comparison"]
    if drl_cmp is not None:
        man["drl_p3_comparison"] = drl_cmp
    with open(base_manifest, "w", encoding="utf-8") as f:
        json.dump(_jsonable(man), f, ensure_ascii=False, indent=2)
    summary["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["extended_samples"] = ext
    summary["primary_sample"] = latest
    if drl_cmp is not None:
        summary["drl_p3_comparison"] = drl_cmp
    summary.setdefault("files", {})
    summary["files"].update({
        "recommended_24ep": "results/task_baseline_recommended_24ep.json",
        "recommended_48ep": "results/task_baseline_recommended_48ep.json",
        "manifest_12ep": "results/task_baseline_manifest_12ep.json",
        "summary_12ep": "results/task_baseline_summary_12ep.json",
    })
    with open(base_summary, "w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, ensure_ascii=False, indent=2)
    print(f"[aggregate] updated manifest/summary; primary={latest}; samples={list(man['sample_sizes'])}", flush=True)


# ==========================================================================
# 主流程
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["scan", "search", "final", "extended", "all"], default="all")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--load", default=None, help="覆盖推荐负载（tasks/slot/user）")
    ap.add_argument("--keep-rows", action="store_true")
    ap.add_argument("--n-episodes", type=int, default=0,
                    help="extended 阶段的样本数：24/48；0=依次 24 与 48")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_cfg(args.config)
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)

    # 进行中的 stage 用 --load 覆盖；否则用配置里的 recommended_lambda
    lam_cfg = cfg.get("recommended_lambda", 5.0)
    lam = float(args.load) if args.load is not None else float(lam_cfg)

    # ---- 精度表快照（若新表在运行中出现，阶段切换时会重新加载）----
    env0 = make_env(cfg, lam)
    acc_start = accuracy_snapshot(env0)
    print(f"[accuracy] source={acc_start['source']} fallback={acc_start['fallback']} "
          f"new_table_exists={acc_start['new_table_exists_now']} path={acc_start['path']}", flush=True)

    calib = {}
    if os.path.isfile(CALIB_PATH):
        try:
            with open(CALIB_PATH, "r", encoding="utf-8") as f:
                calib = json.load(f)
        except Exception:
            calib = {}

    # ------------------------------------------------------------------ scan
    if args.stage in ("scan", "all"):
        scan_cfg = cfg.get("scan", {})
        lambdas = [float(x) for x in scan_cfg.get("lambdas", [2.8, 4.0, 5.0, 6.0, 8.0, 10.0])]
        scan_eps = list(scan_cfg.get("episode_indices", [0, 1, 2, 3]))
        sca_scan_eps = list(scan_cfg.get("sca_episode_indices", [0, 1]))
        scan_policy_specs = fixed_policy_specs(cfg)
        # 扫描阶段先用一个通用的 rule 配置（若上次已有搜索最佳，则复用）
        prev_best = calib.get("heuristic_search", {}).get("best_config")
        rule_scan_cfg = dict(prev_best) if prev_best else dict(cfg.get("rule_scan_default", {}))
        scan_policy_specs.append(
            ("urgency_rule", make_rule_factory(rule_scan_cfg),
             {"description": "queue/urgency rule heuristic (config: previous search best or default)",
              "config": rule_scan_cfg})
        )
        mpc_cfg = dict(cfg.get("urgency_aware_grid", {}))
        scan_policy_specs.append(
            ("urgency_aware_grid", make_mpc_factory(mpc_cfg, objective="task"),
             {"description": "one-step lookahead structured-action grid + per-user rho refinement "
                             "(heuristic, no SCA); see config", "config": mpc_cfg})
        )
        scan_policy_specs.append(
            ("random", make_random_factory(), {"description": "random reference: p_c~U(.05,.95), "
                                                               "beta/alpha~Dirichlet(1), mix~U(0,1)^K, rho~U{7 levels}",
                                                "config": {}})
        )
        if scan_cfg.get("include_myopic_sca", True):
            scan_policy_specs.append(
                ("myopic_rate_sca", make_myopic_sca_factory(),
                 {"description": "myopic single-start SCA (MRT ρc=.20, ρ0=.25) projected to structured action",
                  "config": {}})
            )
        scan_out = {
            "lambdas": lambdas,
            "episode_indices": scan_eps,
            "sca_episode_indices": sca_scan_eps,
            "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": "= lambda"},
            "policies": {},
            "accuracy_at_scan": acc_start,
        }
        for name, factory, pcfg in scan_policy_specs:
            eps = sca_scan_eps if name == "myopic_rate_sca" else scan_eps
            per_lam = {}
            for lam_i in lambdas:
                env = make_env(cfg, lam_i)
                out = rollout(env, eps, factory, name, keep_rows=False, policy_config=pcfg)
                per_lam[f"{lam_i:g}"] = out
                sm = out["summary"]
                print(f"[scan {name:28s} lam={lam_i:4g}] n={sm['n_episodes']} "
                      f"drop={sm['pooled_drop_ratio']:.4f} wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
                      f"rew={sm['mean_reward_per_episode']:.3f}", flush=True)
            scan_out["policies"][name] = {
                "description": pcfg["description"], "config": pcfg["config"],
                "per_lambda": per_lam,
            }
        scan_out["accuracy_at_end"] = accuracy_snapshot(make_env(cfg, lambdas[0]))
        calib.update({
            "meta": {
                "script": "scripts/task_baselines.py",
                "stage": "scan",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "config": args.config,
            },
            "accuracy": {"start": acc_start, "end": scan_out["accuracy_at_end"]},
            "load_scan": scan_out,
        })
        calib["recommendation"] = _select_load_recommendation(scan_out, cfg)
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(calib), f, ensure_ascii=False, indent=2)
        print(f"[scan done] elapsed={time.time()-t_start:.1f}s; wrote {CALIB_PATH}", flush=True)

    # ------------------------------------------------------------------ search
    if args.stage in ("search", "all"):
        lam_search = lam
        search = run_search(cfg, lam_search)
        calib.setdefault("meta", {"script": "scripts/task_baselines.py"})
        calib["heuristic_search"] = search
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(calib), f, ensure_ascii=False, indent=2)
        print(f"[search done] best={search.get('best_config_name')} "
              f"wcr={search.get('best_summary', {}).get('pooled_accuracy_weighted_completion_rate', float('nan')):.4f} "
              f"elapsed={time.time()-t_start:.1f}s", flush=True)

    # ------------------------------------------------------------------ final
    if args.stage in ("final", "all"):
        final_eps = list(cfg.get("final", {}).get("episode_indices", list(range(12))))
        sca_eps = list(cfg.get("final", {}).get("sca_episode_indices", [0, 1, 2, 3]))
        env = make_env(cfg, lam)
        acc_final = accuracy_snapshot(env)
        print(f"[final] lambda={lam:g} episodes={len(final_eps)} sca_eps={len(sca_eps)} "
              f"accuracy={acc_final['source']} fallback={acc_final['fallback']}", flush=True)
        best_rule = (
            calib.get("heuristic_search", {}).get("best_config")
            or cfg.get("rule_scan_default", {})
        )
        specs = fixed_policy_specs(cfg)
        specs.append(
            ("urgency_rule_tuned", make_rule_factory(best_rule),
             {"description": "queue/urgency rule: beta weights from urgent/queue/(g0); rho per user "
                             "from deadline urgency; small grid search on train seeds (see calibration)",
              "config": best_rule})
        )
        mpc_cfg = dict(cfg.get("urgency_aware_grid", {}))
        specs.append(
            ("urgency_aware_grid", make_mpc_factory(mpc_cfg, objective="task"),
             {"description": "HEURISTIC-MPC: each slot enumerate structured candidates "
                             "(p_c x mix x alpha_mode x beta_mode x uniform rho) scored by exact one-step "
                             "task reward + next-slot unavoidable deadline drop; then per-user rho coordinate "
                             "ascent over levels; generic, no SCA, no DRL",
              "config": mpc_cfg})
        )
        rg_cfg = dict(cfg.get("rho_greedy", {}))
        specs.append(
            ("rho_greedy_pc080_mrt", make_rho_greedy_factory(rg_cfg),
             {"description": "fixed lower action (p_c, mix, uniform beta/alpha) + per-user rho-level "
                             "coordinate ascent on one-step score", "config": rg_cfg})
        )
        my_cfg = dict(cfg.get("myopic_rate_grid", {}))
        specs.append(
            ("myopic_rate_grid", make_mpc_factory(my_cfg, objective="sum_rate"),
             {"description": "structured-action grid maximizing instantaneous sum_c_mbps only "
                             "(ignores queues/deadlines); no SCA", "config": my_cfg})
        )
        specs.append(
            ("random", make_random_factory(), {"description": "random reference", "config": {}})
        )
        specs.append(
            ("myopic_rate_sca", make_myopic_sca_factory(),
             {"description": "single-start myopic SCA lineage per slot: MRT(ρc=.20) + rho0=.25, "
                             "Alg1↔SCA-B (E_ROUNDS=4, max_iter=600); projected to structured action; "
                             "ignores queues; evaluated on first 4 episodes",
              "config": {"rho0": 0.25, "start": "MRT rho_c=0.20", "rounds": "E_ROUNDS", "max_iter": 600}})
        )
        final_out = {
            "recommended_lambda": lam,
            "episode_indices": final_eps,
            "sca_episode_indices": sca_eps,
            "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": lam},
            "accuracy": acc_final,
            "policies": {},
            "comparison": [],
        }
        for name, factory, pcfg in specs:
            eps = sca_eps if name == "myopic_rate_sca" else final_eps
            out = rollout(env, eps, factory, name, keep_rows=True, policy_config=pcfg)
            final_out["policies"][name] = out
            sm = out["summary"]
            row = {
                "policy": name,
                "n_episodes": sm["n_episodes"],
                "completed_tasks": sm["total_completed_tasks"],
                "dropped_tasks": sm["total_dropped_tasks"],
                "arrived_tasks": sm["total_arrived_tasks"],
                "pooled_drop_ratio": sm["pooled_drop_ratio"],
                "mean_drop_ratio": sm["mean_drop_ratio"],
                "max_drop_ratio": sm["max_drop_ratio"],
                "mean_worst_user_drop_ratio": sm["mean_worst_user_drop_ratio"],
                "max_worst_user_drop_ratio": sm["max_worst_user_drop_ratio"],
                "completion_rate": sm["pooled_completion_rate"],
                "accuracy_weighted_completion_rate": sm["pooled_accuracy_weighted_completion_rate"],
                "mean_accuracy_completed": sm["mean_accuracy_completed_weighted"],
                "mean_reward_per_episode": sm["mean_reward_per_episode"],
                "std_reward_per_episode": sm["std_reward_per_episode"],
                "frac_episodes_drop_le_1pct": sm["frac_episodes_drop_le_1pct"],
                "frac_episodes_worst_user_drop_le_1pct": sm["frac_episodes_worst_user_drop_le_1pct"],
                "feasible_steps": int(sum(e["feasible_steps"] for e in out["episodes"])),
                "steps_measured": int(sum(e["steps_measured"] for e in out["episodes"])),
                "infeasible_steps": int(sum(e["infeasible_steps"] for e in out["episodes"])),
                "mean_elapsed_s_per_episode": float(np.mean([e["elapsed_s"] for e in out["episodes"]])),
            }
            final_out["comparison"].append(row)
            print(f"[final {name:28s}] n={row['n_episodes']} completed={row['completed_tasks']} "
                  f"drop={row['pooled_drop_ratio']:.4f} wcr={row['accuracy_weighted_completion_rate']:.4f} "
                  f"rew={row['mean_reward_per_episode']:.3f} worstDrop={row['mean_worst_user_drop_ratio']:.4f} "
                  f"t={row['mean_elapsed_s_per_episode']:.3f}s/ep", flush=True)
        acc_end = accuracy_snapshot(make_env(cfg, lam))
        final_out["accuracy_at_end"] = acc_end
        final_out["accuracy_changed_during_final"] = bool(
            acc_end.get("mtime_ns") != acc_final.get("mtime_ns")
            or acc_end.get("source") != acc_final.get("source")
        )
        out_doc = {
            "meta": {
                "script": "scripts/task_baselines.py",
                "stage": "final",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_s": round(time.time() - t_start, 3),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "config": args.config,
                "eval_seeds": {
                    "env": EVAL_ENV_SEED_BASE, "h": EVAL_H_SEED_BASE,
                    "arrival": EVAL_ARRIVAL_SEED_BASE,
                },
                "note": "baselines are standalone; no SCA/heuristic solutions are written as DRL training labels",
            },
            "recommendation": calib.get("recommendation"),
            "heuristic_search": calib.get("heuristic_search"),
            "final": final_out,
        }
        with open(FINAL_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(out_doc), f, ensure_ascii=False, indent=2)
        manifest = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "accuracy_source": acc_final["source"],
            "accuracy_fallback": acc_final["fallback"],
            "accuracy_mtime_ns": acc_final["mtime_ns"],
            "accuracy_path": acc_final["path"],
            "recommended_lambda": lam,
            "comparison": final_out["comparison"],
        }
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(manifest), f, ensure_ascii=False, indent=2)
        print(f"[final done] elapsed={time.time()-t_start:.1f}s; wrote {FINAL_PATH} and {MANIFEST_PATH}", flush=True)

    # ------------------------------------------------------------ extended
    if args.stage == "extended":
        ns = [int(args.n_episodes)] if int(args.n_episodes) > 0 else [24, 48]
        for n_ep in ns:
            run_extended(cfg, lam, n_ep)
        update_extended_aggregates(lam)
        print(f"[extended stage done] elapsed={time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
