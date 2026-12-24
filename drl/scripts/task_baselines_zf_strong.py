# -*- coding: utf-8 -*-
"""task_baselines_zf_strong.py —— ZF 活跃集动作族上的“真正强”传统优化基线。

新增文件（仅 *_strong / *_opt），绝不改动既有 DRL / 旧基线结果 / 旧脚本 / 旧配置。
所有策略同 TaskZFEnv 同一闭式 ZF 波束层（build_zf_beams：零干扰预编码 + 闭式注水），
无 SCA / 无 cvxpy / 无学习；只通过 env.step_ctx_zf(...) 执行动作。

两个策略（配置见 configs/drl_task_baselines_zf_strong.yaml）：
  A. maxweight_zf —— Lyapunov-MaxWeight 队列加权优化
     每时隙固定权重 w_k = q_k + cu*urgent_k + ca*age_k + cf*v_k，其中 v_k 为公平/
     饥饿 virtual queue（v_k <- max(0, v_k + lambda - served_k)）；对全部 70 个活跃集
     x p_c 网格 {0.05,0.1,0.2,0.35,0.5} 全枚举，最大化加权语义服务
         score_MW(a) = sum_k w_k * served_tasks_k(a) * A_k(a)
     （served/A 与 env 完全同口径：闭式 ZF + 精度表 + min(cap, q)）。随后对 8 个用户
     的 rho 档逐用户坐标上升（7 档），再在最终 rho 下重枚举全部 70 集 x p_c；外层
     交替 outer_rounds 轮。权重网格 (cu, ca, cf) 仅在训练种子 episodes 0-1 上选。
  B. mpc1_zf —— MPC-1 全 ZF 动作滚动时域优化
     每时隙一步前瞻，目标 = 旧 urgency_zf 的精确一步任务得分（即时 served_w/norm -
     drop_penalty*下一时隙必然超时惩罚/norm - backlog_penalty*q_after/norm + 末时隙/
     不可行项）；搜索空间：全部 70 活跃集 x p_c 5 档 全枚举，然后 8 用户 rho 逐用户
     坐标上升（7 档，多轮），最后在最终 rho 下再次全枚举 70x5，外层 2 轮。目标无
     可调权重；搜索预算/初始化固定写入配置，不在 held-out 上调任何东西。

调参与评估协议红线：
  * 权重/参数网格只在训练种子（env 20000+/h 2100000+/arrival 3000000+）episodes 0-1；
    held-out 96-143 从未用于调参/选规则，只在全部配置冻结后一次性评估；
  * dev = eval seeds 7000+/2700000+/3700000+ episodes 0-11；held-out = 同组 seeds
    episodes 96-143（与旧基线/DRL 完全同一批 episodes -> 可做配对比较）；
  * 精度表必须 source=new_v2x_domain（否则拒绝运行）；
  * 每个策略记录 reward/completed/drop/wcr/worst-user/feasible/耗时/evals per slot/
    action 统计（pc_counts / rho_level_counts / set_counts & coverage），并做与旧
    urgency_zf/queue_top4/myopic_rate_zf 及 DRL 5 seeds 的 episode 配对比较（后处理）。

运行（cwd=drl/，Python=..\\envs\\rsma_sem\\python.exe）：
  ..\\envs\\rsma_sem\\python.exe scripts\\task_baselines_zf_strong.py --stage all
  分阶段：--stage selftest | tune | dev | heldout | all
  可选：--policy both | maxweight_zf | mpc1_zf（dev/heldout），--force-heldout
输出：
  results/task_zf_strong_selftest.json
  results/task_zf_strong_tuning.json
  results/task_zf_strong_dev.json
  results/task_zf_strong_heldout96_143.json
  runs/task_baselines_zf_strong/log_*.txt
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

# IMPORTANT: import old script BEFORE hdrl.* (hdrl.common prepends project-main/code
# to sys.path which contains another namespace package named 'scripts').
from scripts.task_baselines_zf import (  # noqa: E402
    RED_LINES,
    _comparison_row,
    _compact_episode,
    _jsonable,
    _score_zf_action,
    _zf_slot_metrics,
    accuracy_snapshot,
    load_cfg,
    make_env_zf,
    queue_fields,
)

if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import evaluate, semantic_solver  # noqa: E402
from hdrl.semantic_accuracy import RHO_LEVELS, sinr_to_db  # noqa: E402
from hdrl.task_env import (  # noqa: E402
    EVAL_ARRIVAL_SEED_BASE,
    EVAL_ENV_SEED_BASE,
    EVAL_H_SEED_BASE,
    summarize_episodes,
)
from hdrl.task_env_zf import (  # noqa: E402
    collect_episode_zf,
    strongest_g0_set,
    waterfill_powers,
)

CONFIG_PATH = os.path.join(_DRL, "configs", "drl_task_baselines_zf_strong.yaml")
TUNING_PATH = os.path.join(_DRL, "results", "task_zf_strong_tuning.json")
DEV_PATH = os.path.join(_DRL, "results", "task_zf_strong_dev.json")
HELDOUT_PATH = os.path.join(_DRL, "results", "task_zf_strong_heldout96_143.json")
SELFTEST_PATH = os.path.join(_DRL, "results", "task_zf_strong_selftest.json")
LOG_DIR = os.path.join(_DRL, "runs", "task_baselines_zf_strong")

RED_LINES_STRONG = dict(RED_LINES)
RED_LINES_STRONG.update(
    {
        "new_files_only": (
            "only *_strong/_opt files are added: scripts/task_baselines_zf_strong.py, "
            "configs/drl_task_baselines_zf_strong.yaml, results/task_zf_strong_*, "
            "runs/task_baselines_zf_strong/; existing DRL/baseline results untouched"
        ),
        "tuning_scope": (
            "MaxWeight weight grid (cu, ca, cf) searched ONLY on train-seed episodes 0-1 "
            "(env 20000+/h 2100000+/arrival 3000000+); MPC-1 has no tunable weights; "
            "held-out 96-143 never participates in tuning/selection"
        ),
        "heldout_scope": (
            "episodes 96-143 run ONCE after all configs are frozen; same episodes/seeds/"
            "new_v2x_domain as old baselines and DRL 5-seed held-out"
        ),
    }
)


# ==========================================================================
# 基础工具
# ==========================================================================
class _Tee:
    """同时写 stdout 与 runs/task_baselines_zf_strong/ 日志文件。"""

    def __init__(self, name: str):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        self._f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg: str):
        line = str(msg)
        print(line, flush=True)
        self._f.write(line + "\n")
        self._f.flush()

    def close(self):
        self._f.close()


def _require_new_table(env, log):
    if env.accuracy_source != "new_v2x_domain":
        raise RuntimeError(
            f"accuracy_source={env.accuracy_source!r} != 'new_v2x_domain'; "
            "refusing to produce results on a fallback table"
        )
    log(f"[accuracy] source={env.accuracy_source} fallback={env.accuracy_meta.get('fallback')}")


# ==========================================================================
# 快速精确一步评估器（与旧 _score_zf_action 逐项同口径，只加 ZF 注水闭式快路）
# ==========================================================================
def _fast_zf_beams(h, g0, mrt, S, p_c, Ptx, waterfill, v0):
    """与 hdrl.task_env_zf.build_zf_beams 相同的 W（行 [common; user_1..K]）。

    注水快路：若全部 p_k>0，则 KKT 解为 p_k = P/M + mean(1/g) - 1/g_k（精确），
    否则回退到原 waterfill_powers 二分。v0 为预归一化的公共波束方向（仅依赖 ctx）。
    """
    h = np.asarray(h, dtype=complex)
    K, M = h.shape
    S = tuple(int(k) for k in S)
    h_S = h[list(S)]
    Wz = np.linalg.inv(h_S.conj()).T
    Wz = Wz / np.maximum(np.linalg.norm(Wz, axis=1, keepdims=True), 1e-30)
    g = np.abs(np.diag(h_S.conj() @ Wz.T)) ** 2
    P_priv = max((1.0 - float(p_c)) * float(Ptx), 0.0)
    fallback = False
    if waterfill:
        inv = 1.0 / np.maximum(g, 1e-30)
        pw = P_priv / float(M) + float(inv.mean()) - inv
        if np.any(pw <= 0.0):
            pw = waterfill_powers(g, P_priv)
            fallback = True
    else:
        pw = np.full(M, P_priv / float(M), dtype=float)
    Wpriv = np.zeros((K, M), dtype=complex)
    for i, k in enumerate(S):
        Wpriv[k] = np.sqrt(max(float(pw[i]), 0.0)) * Wz[i]
    w0 = np.sqrt(max(float(p_c) * float(Ptx), 0.0)) * v0
    W = np.vstack([w0[None, :], Wpriv])
    return W, pw, fallback


def _zf_terms(env, ctx, S, lv, pc, q, urgent, cache=None, w=None):
    """精确评估一个 ZF 动作；返回与旧 _score_zf_action 同值的 task score 及逐用户项。

    task_score = served_w/norm - drop_penalty*next_drop/norm
                 - backlog_penalty*q_after/norm (+ terminal/infeasible 项)
    mw_score   = sum_k w_k * served_k * acc_k（w=None 时为 None）
    """
    d = env.dyn
    p, spec = env.p, env.spec
    zeros = np.zeros(env.K, dtype=float)
    rho_level, rho_vals = env.resolve_rho_levels(lv)
    key = tuple(int(x) for x in np.asarray(rho_level).reshape(-1))
    h = ctx["h"]
    g0 = ctx["g0"]
    mrt = ctx["mrt"]
    if cache is not None:
        if cache.get("ctx_id") != id(ctx):
            cache.clear()
            cache["ctx_id"] = id(ctx)
            v0 = np.sum(
                np.sqrt(np.maximum(np.asarray(g0, dtype=float), 0.0))[:, None]
                * np.asarray(mrt, dtype=complex),
                axis=0,
            )
            v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)
            cache["v0"] = v0
            cache["ptx"] = {}
        v0 = cache["v0"]
        mem = cache["ptx"]
        if key in mem:
            rho_vals, Ptx = mem[key]
        else:
            Pcomp = semantic_solver.pcomp_b(
                p, rho_vals, float(spec.kappa), float(spec.rho_c)
            )
            Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
            mem[key] = (rho_vals, Ptx)
    else:
        Pcomp = semantic_solver.pcomp_b(p, rho_vals, float(spec.kappa), float(spec.rho_c))
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        v0 = np.sum(
            np.sqrt(np.maximum(np.asarray(g0, dtype=float), 0.0))[:, None]
            * np.asarray(mrt, dtype=complex),
            axis=0,
        )
        v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)
    W, _pw, _fb = _fast_zf_beams(
        h, g0, mrt, S, float(pc), Ptx, bool(env.waterfill), v0
    )
    ev = evaluate(h, W, rho_vals, p, spec)
    serve_enabled = bool(ev.get("power_ok", False) and ev.get("a_feasible", False))
    c_bps = np.maximum(np.asarray(ev.get("c", zeros), dtype=float), 0.0)
    cap = np.maximum(
        np.floor(c_bps * float(d.slot_s) / float(env.task_sem_bits) + 1e-9).astype(np.int64),
        0,
    )
    served = (
        np.minimum(cap.astype(float), q) if serve_enabled else np.zeros(env.K, dtype=float)
    )
    r_p = np.asarray(ev.get("r_p", zeros), dtype=float)
    B = float(p.B_hz)
    if d.gamma_mode == "effective":
        a_vec = np.asarray(ev.get("a", zeros), dtype=float)
        sinr = np.maximum(np.exp2((r_p + a_vec) / B) - 1.0, 0.0)
    else:
        sinr = np.maximum(np.exp2(r_p / B) - 1.0, 0.0)
    gamma_db = sinr_to_db(sinr)
    acc = np.clip(
        np.asarray(env.accuracy_table.accuracy(rho_vals, gamma_db), dtype=float),
        0.0,
        1.0,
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
    feasible = bool(ev.get("feasible", False))
    if not feasible:
        score -= 1.0
    sum_c = float(ev.get("sum_c_mbps", 0.0))
    mw = float(np.dot(w, served * acc)) if w is not None else None
    return {
        "score": float(score),
        "sum_c": sum_c,
        "served_w": served_w,
        "served": served,
        "acc": acc,
        "served_weighted_vec": served * acc,
        "feasible": feasible,
        "serve_enabled": serve_enabled,
        "mw": mw,
    }


def _obj_key(terms, objective, w=None):
    if objective == "maxweight":
        if terms.get("mw") is not None:
            return terms["mw"]
        return float(np.dot(w, terms["served"] * terms["acc"]))
    return terms["score"]


# ==========================================================================
# 搜索：全枚举 70 集 x p_c + 逐用户 rho 坐标上升 + 最终重枚举
# ==========================================================================
def _enumerate_full(env, ctx, rho, q, urgent, pc_grid, objective, w, cache):
    best = None
    n = 0
    for S in env.ACTIVE_SETS:
        for pc in pc_grid:
            tr = _zf_terms(env, ctx, S, rho, pc, q, urgent, cache, w if objective == "maxweight" else None)
            n += 1
            key = _obj_key(tr, objective, w)
            if best is None or key > best[0]:
                best = (key, tuple(S), float(pc), tr)
    return best, n


def _rho_ascent(
    env, ctx, S, pc, rho, best_tr, q, urgent, objective, w, rounds, cache
):
    rho = np.asarray(rho, dtype=np.int64).copy()
    best_key = _obj_key(best_tr, objective, w)
    n = 0
    accepts = 0
    for _ in range(int(rounds)):
        improved = False
        for k in range(env.K):
            cur = int(rho[k])
            cand = None
            for lv in range(len(RHO_LEVELS)):
                if lv == cur:
                    continue
                rho_try = rho.copy()
                rho_try[k] = lv
                tr = _zf_terms(
                    env, ctx, S, rho_try, pc, q, urgent, cache,
                    w if objective == "maxweight" else None,
                )
                n += 1
                key = _obj_key(tr, objective, w)
                if key > best_key + 1e-15:
                    if cand is None or key > cand[0]:
                        cand = (key, lv, tr)
            if cand is not None:
                best_key, lv, best_tr = cand
                rho[k] = lv
                accepts += 1
                improved = True
        if not improved:
            break
    return rho, best_tr, n, accepts


def _search_action(
    env, ctx, rho_init, q, urgent, pc_grid, objective, w, cache,
    outer_rounds=2, rho_ascent_rounds=2, final_reenumerate=True,
):
    counts = {"enum": 0, "rho": 0, "final": 0, "rho_accepts": 0}
    rho = np.asarray(rho_init, dtype=np.int64).copy()
    best = None
    for _ in range(max(int(outer_rounds), 1)):
        best, n = _enumerate_full(env, ctx, rho, q, urgent, pc_grid, objective, w, cache)
        counts["enum"] += n
        _key, S, pc, tr = best
        rho, _tr, n, acc = _rho_ascent(
            env, ctx, S, pc, rho, tr, q, urgent, objective, w, rho_ascent_rounds, cache
        )
        counts["rho"] += n
        counts["rho_accepts"] += acc
    if final_reenumerate or best is None:
        best, n = _enumerate_full(env, ctx, rho, q, urgent, pc_grid, objective, w, cache)
        counts["final"] += n
    _key, S, pc, tr = best
    return S, rho, pc, tr, counts


# ==========================================================================
# 策略工厂
# ==========================================================================
def _new_stats(env, pc_grid):
    return {
        "evals": 0,
        "evals_per_slot": [],
        "slots": 0,
        "enum_evals": 0,
        "rho_evals": 0,
        "final_evals": 0,
        "rho_accepts": 0,
        "pc_counts": [0] * len(pc_grid),
        "rho_level_counts": [0] * len(RHO_LEVELS),
        "set_counts": [0] * int(env.n_active_sets),
        "n_slots_no_tasks": 0,
    }


def _record_action(env, stats, pc_grid, pc, rho, S, counts):
    n = int(counts["enum"] + counts["rho"] + counts["final"])
    stats["evals"] += n
    stats["evals_per_slot"].append(n)
    stats["slots"] += 1
    stats["enum_evals"] += int(counts["enum"])
    stats["rho_evals"] += int(counts["rho"])
    stats["final_evals"] += int(counts["final"])
    stats["rho_accepts"] += int(counts["rho_accepts"])
    stats["pc_counts"][pc_grid.index(float(pc))] += 1
    for x in np.asarray(rho).reshape(-1):
        stats["rho_level_counts"][int(x)] += 1
    stats["set_counts"][env.set_index(S)] += 1


def make_maxweight_zf_factory(cfg: dict):
    """A. Lyapunov-MaxWeight：最大化 sum_k w_k served_k A_k。"""
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        M = env.active_set_size
        cu = float(cfg.get("cu", 8.0))
        ca = float(cfg.get("ca", 1.0))
        cf = float(cfg.get("cf", 0.0))
        rho_u = int(cfg.get("rho_urgent_level", 0))
        rho_e = int(cfg.get("rho_else_level", 3))
        pc_grid = [float(x) for x in cfg.get("pc_grid", [0.05, 0.1, 0.2, 0.35, 0.5])]
        outer = int(cfg.get("outer_rounds", 2))
        rho_rounds = int(cfg.get("rho_ascent_rounds", 2))
        final_re = bool(cfg.get("final_reenumerate", True))
        target = float(
            cfg.get("virtual_queue_target", getattr(env.dyn, "arrival_tasks_per_slot", 16.0))
        )
        stats = _new_stats(env, pc_grid)
        cache = {}
        vq = np.zeros(K, dtype=float)

        def policy(ctx):
            q, urgent, age = queue_fields(env, ctx)
            if float(q.sum()) <= 1e-12 and float(urgent.sum()) <= 1e-12:
                stats["slots"] += 1
                stats["n_slots_no_tasks"] += 1
                stats["evals_per_slot"].append(0)
                return {
                    "set_idx": tuple(strongest_g0_set(ctx["g0"], M)),
                    "rho": np.zeros(K, dtype=np.int64),
                    "p_c": 0.2,
                }
            w = q + cu * urgent + ca * age + cf * vq
            rho_init = np.where(urgent > 0, rho_u, rho_e).astype(np.int64)
            S, rho, pc, terms, counts = _search_action(
                env, ctx, rho_init, q, urgent, pc_grid, "maxweight", w, cache,
                outer_rounds=outer, rho_ascent_rounds=rho_rounds,
                final_reenumerate=final_re,
            )
            # 饥饿 virtual queue 更新（用所选动作的确定性 served）
            vq[:] = np.maximum(0.0, vq + target - terms["served"])
            _record_action(env, stats, pc_grid, pc, rho, S, counts)
            return {
                "set_idx": tuple(int(k) for k in S),
                "rho": np.asarray(rho, dtype=np.int64).copy(),
                "p_c": float(pc),
            }

        policy.stats = stats
        return policy

    return factory


def make_mpc1_zf_factory(cfg: dict):
    """B. MPC-1：精确一步任务得分对全部 70 集 x p_c x rho 坐标上升做滚动优化。"""
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        M = env.active_set_size
        pc_grid = [float(x) for x in cfg.get("pc_grid", [0.05, 0.1, 0.2, 0.35, 0.5])]
        outer = int(cfg.get("outer_rounds", 2))
        rho_rounds = int(cfg.get("rho_ascent_rounds", 2))
        final_re = bool(cfg.get("final_reenumerate", True))
        mode = str(cfg.get("rho_init_mode", "uniform"))
        level = int(cfg.get("rho_init_level", 3))
        stats = _new_stats(env, pc_grid)
        cache = {}

        def policy(ctx):
            q, urgent, _age = queue_fields(env, ctx)
            if float(q.sum()) <= 1e-12 and float(urgent.sum()) <= 1e-12:
                stats["slots"] += 1
                stats["n_slots_no_tasks"] += 1
                stats["evals_per_slot"].append(0)
                return {
                    "set_idx": tuple(strongest_g0_set(ctx["g0"], M)),
                    "rho": np.zeros(K, dtype=np.int64),
                    "p_c": 0.2,
                }
            if mode == "urgency":
                rho_init = np.where(urgent > 0, 0, level).astype(np.int64)
            else:
                rho_init = np.full(K, level, dtype=np.int64)
            S, rho, pc, _terms, counts = _search_action(
                env, ctx, rho_init, q, urgent, pc_grid, "task", None, cache,
                outer_rounds=outer, rho_ascent_rounds=rho_rounds,
                final_reenumerate=final_re,
            )
            _record_action(env, stats, pc_grid, pc, rho, S, counts)
            return {
                "set_idx": tuple(int(k) for k in S),
                "rho": np.asarray(rho, dtype=np.int64).copy(),
                "p_c": float(pc),
            }

        policy.stats = stats
        return policy

    return factory


# ==========================================================================
# rollout / 聚合 / 配对
# ==========================================================================
def _policy_stats_dict(stats, env):
    eps_arr = stats.get("evals_per_slot") or [0]
    sc = [int(x) for x in stats.get("set_counts", [])]
    return {
        "evals": int(stats.get("evals", 0)),
        "slots": int(stats.get("slots", len(eps_arr))),
        "evals_per_slot_mean": float(np.mean(eps_arr)),
        "evals_per_slot_max": int(np.max(eps_arr)) if eps_arr else 0,
        "enum_evals": int(stats.get("enum_evals", 0)),
        "rho_evals": int(stats.get("rho_evals", 0)),
        "final_evals": int(stats.get("final_evals", 0)),
        "rho_accepts": int(stats.get("rho_accepts", 0)),
        "pc_counts": [int(c) for c in stats.get("pc_counts", [])],
        "rho_level_counts": [int(c) for c in stats.get("rho_level_counts", [])],
        "set_counts": sc,
        "set_coverage": float(np.sum(np.asarray(sc) > 0) / max(env.n_active_sets, 1)),
        "n_slots_no_tasks": int(stats.get("n_slots_no_tasks", 0)),
    }


def rollout_strong(env, indices, factory, name: str, policy_config=None):
    episodes = []
    for i in indices:
        policy = factory(env)
        ctx = env.make_episode(int(i))
        t0 = time.perf_counter()
        res = collect_episode_zf(env, ctx, policy)
        dt = time.perf_counter() - t0
        res = dict(res)
        res["episode_idx"] = int(i)
        res["policy"] = name
        res["elapsed_s"] = float(dt)
        res["zf_slot_metrics"] = _zf_slot_metrics(res.get("rows") or [])
        res.pop("rows", None)
        stats = getattr(policy, "stats", None)
        if stats is not None:
            res["policy_stats"] = _policy_stats_dict(stats, env)
        episodes.append(res)
    summary = summarize_episodes(episodes)
    zf_rows = [e["zf_slot_metrics"] for e in episodes if e.get("zf_slot_metrics")]
    zf_summary = (
        {k: float(np.mean([r[k] for r in zf_rows])) for k in zf_rows[0]}
        if zf_rows
        else None
    )
    timing = {
        "mean_elapsed_s_per_episode": float(np.mean([e["elapsed_s"] for e in episodes])),
        "max_elapsed_s_per_episode": float(np.max([e["elapsed_s"] for e in episodes])),
        "mean_elapsed_ms_per_slot": float(
            1000.0 * np.mean([e["elapsed_s"] / max(e["steps"], 1) for e in episodes])
        ),
        "mean_evals_per_slot": float(
            np.mean(
                [e.get("policy_stats", {}).get("evals_per_slot_mean", 0.0) for e in episodes]
            )
        ),
        "max_evals_per_slot": int(
            np.max([e.get("policy_stats", {}).get("evals_per_slot_max", 0) for e in episodes])
        ),
        "total_evals": int(
            np.sum([e.get("policy_stats", {}).get("evals", 0) for e in episodes])
        ),
    }
    return {
        "description": (policy_config or {}).get("description", ""),
        "config": dict((policy_config or {}).get("config", {})),
        "episodes": episodes,
        "summary": summary,
        "zf_summary": zf_summary,
        "timing": timing,
        "policy_stats_aggregate": _aggregate_stats(episodes, env.n_active_sets),
    }


def _aggregate_stats(episodes, n_sets):
    ps = [e["policy_stats"] for e in episodes if e.get("policy_stats")]
    if not ps:
        return None
    evals = int(sum(p["evals"] for p in ps))
    slots = int(sum(p["slots"] for p in ps))
    enum_ev = int(sum(p["enum_evals"] for p in ps))
    rho_ev = int(sum(p["rho_evals"] for p in ps))
    final_ev = int(sum(p["final_evals"] for p in ps))
    rho_acc = int(sum(p["rho_accepts"] for p in ps))
    pc_counts = [int(sum(p["pc_counts"][i] for p in ps)) for i in range(len(ps[0]["pc_counts"]))]
    rho_counts = [
        int(sum(p["rho_level_counts"][i] for p in ps))
        for i in range(len(ps[0]["rho_level_counts"]))
    ]
    set_counts = [
        int(sum(p["set_counts"][i] for p in ps)) for i in range(len(ps[0]["set_counts"]))
    ]
    sc = np.asarray(set_counts, dtype=float)
    tot = float(sc.sum())
    ent = float(-np.sum((sc[sc > 0] / tot) * np.log2(sc[sc > 0] / tot))) if tot > 0 else 0.0
    return {
        "evals_total": evals,
        "slots_total": slots,
        "evals_per_slot_mean": float(evals / max(slots, 1)),
        "enum_evals_per_slot": float(enum_ev / max(slots, 1)),
        "rho_evals_per_slot": float(rho_ev / max(slots, 1)),
        "final_evals_per_slot": float(final_ev / max(slots, 1)),
        "rho_accepts_per_slot": float(rho_acc / max(slots, 1)),
        "rho_accepts_total": rho_acc,
        "pc_counts": pc_counts,
        "pc_coverage": float(np.sum(np.asarray(pc_counts) > 0) / max(len(pc_counts), 1)),
        "rho_level_counts": rho_counts,
        "set_counts": set_counts,
        "set_coverage": float(np.sum(sc > 0) / max(n_sets, 1)),
        "set_entropy_bits": ent,
        "n_slots_no_tasks": int(sum(p.get("n_slots_no_tasks", 0) for p in ps)),
    }


def _paired_stats(a, b):
    from scipy import stats as sstats

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = int(d.size)
    if n < 2 or float(np.std(d)) <= 1e-15:
        t = 0.0 if abs(float(np.mean(d))) <= 1e-15 else float(np.sign(np.mean(d)) * 1e12)
        p = 1.0 if abs(float(np.mean(d))) <= 1e-15 else 0.0
    else:
        t, p = sstats.ttest_rel(a, b)
    return {
        "ours_mean": float(np.mean(a)),
        "ref_mean": float(np.mean(b)),
        "mean_diff": float(np.mean(d)),
        "win_rate_episodes": float(np.mean(d > 0)),
        "paired_t": float(t),
        "p_value": float(p),
        "n_paired": n,
    }


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_drl_episodes(rel_pattern, seeds, idxs):
    out = {}
    for k in seeds:
        p = os.path.join(_DRL, rel_pattern.format(k=k))
        if not os.path.isfile(p):
            out[f"s{k}"] = None
            continue
        d = _load_json(p)
        ep = {int(e["seed"]): e for e in d["episodes"]}
        out[f"s{k}"] = ep
    return out


def paired_analysis(cfg, stage, our_policies, log):
    """与旧基线及 DRL 5 seeds 的 episode 配对比较（只读既有结果文件）。"""
    key = "dev" if stage.startswith("dev") else "heldout"
    idxs = list(our_policies[list(our_policies)[0]]["idxs"])
    metrics = ["reward", "accuracy_weighted_completion_rate", "drop_ratio", "completed_tasks"]
    out = {"stage": key, "metrics": metrics, "episode_indices": idxs, "vs_baselines": {}, "vs_drl": {}}

    # --- old baselines (same episodes) ---
    bpath = os.path.join(_DRL, cfg["baseline_eval_files"][key])
    if os.path.isfile(bpath):
        bdoc = _load_json(bpath)
        refs = bdoc["final"]["policies"]
        for ours_name, o in our_policies.items():
            our_ep = {int(e["episode_idx"]): e for e in o["episodes"]}
            out["vs_baselines"][ours_name] = {}
            for ref in ["urgency_zf", "queue_top4", "myopic_rate_zf", "fixed_zf"]:
                if ref not in refs:
                    continue
                ref_ep = {int(e["episode_idx"]): e for e in refs[ref]["episodes"]}
                common = [i for i in idxs if i in our_ep and i in ref_ep]
                if not common:
                    continue
                out["vs_baselines"][ours_name][ref] = {}
                for m in metrics:
                    a = [float(our_ep[i][m]) for i in common]
                    b = [float(ref_ep[i][m]) for i in common]
                    out["vs_baselines"][ours_name][ref][m] = _paired_stats(a, b)
    else:
        out["vs_baselines_note"] = f"missing baseline file {bpath}"

    # --- DRL 5 seeds ---
    seeds = [int(x) for x in cfg.get("drl_seeds", [0, 1, 2, 3, 4])]
    drl = _load_drl_episodes(cfg["drl_eval_files"][key], seeds, idxs)
    for ours_name, o in our_policies.items():
        our_ep = {int(e["episode_idx"]): e for e in o["episodes"]}
        out["vs_drl"][ours_name] = {}
        for m in metrics:
            per_seed = {}
            diffs = []
            for sk, ep in drl.items():
                if not ep:
                    continue
                common = [i for i in idxs if i in our_ep and i in ep]
                if not common:
                    continue
                a = [float(our_ep[i][m]) for i in common]
                b = [float(ep[i][m]) for i in common]
                st = _paired_stats(a, b)
                st["drl_mean"] = st.pop("ref_mean")
                st["ours_mean"] = st["ours_mean"]
                per_seed[sk] = st
                diffs.append(st["mean_diff"])
            if diffs:
                out["vs_drl"][ours_name][m] = {
                    "per_seed": per_seed,
                    "mean_diff_across_seeds": float(np.mean(diffs)),
                    "std_diff_across_seeds": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                    "n_seeds_ours_beats_drl": int(sum(x > 0 for x in diffs)),
                    "n_seeds": len(diffs),
                }
    log(f"[{stage} paired] vs_baselines={sum(len(v) for v in out['vs_baselines'].values())} refs; "
        f"vs_drl={len(out['vs_drl'])} policies")
    return out


# ==========================================================================
# Stage: selftest（快速 scorer 与旧 _score_zf_action 数值一致性）
# ==========================================================================
def run_selftest(cfg, lam, log):
    env = make_env_zf(cfg, lam)
    _require_new_table(env, log)
    ctx = env.make_episode(0)
    rng = np.random.default_rng(20261224)
    # build non-empty queues with the plain env API using a fixed action
    for _ in range(3):
        # use the URGENCY-like simple action: strongest g0 set, rho level 1
        S0 = strongest_g0_set(ctx["g0"], env.active_set_size)
        _r, _info, ctx, _done = env.step_ctx_zf(
            ctx, S0, np.full(env.K, 1, dtype=np.int64), 0.2
        )
    q, urgent, age = queue_fields(env, ctx)
    checks = 0
    passed = 0
    max_score_diff = 0.0
    max_served_diff = 0.0
    max_acc_diff = 0.0
    max_mw_diff = 0.0
    fallbacks = 0
    pc_grid = [float(x) for x in cfg.get("mpc1_zf", {}).get("pc_grid", [0.05, 0.1, 0.2, 0.35, 0.5])]
    w = rng.uniform(1.0, 50.0, size=env.K)
    cache = {}
    for _ in range(40):
        S = env.ACTIVE_SETS[int(rng.integers(0, env.n_active_sets))]
        lv = rng.integers(0, len(RHO_LEVELS), size=env.K).astype(np.int64)
        pc = float(pc_grid[int(rng.integers(0, len(pc_grid)))])
        old = _score_zf_action(env, ctx, S, lv, pc, q, urgent)
        tr = _zf_terms(env, ctx, S, lv, pc, q, urgent, cache, w=w)
        checks += 1
        ds = abs(float(old[0]) - tr["score"])
        dsv = float(np.max(np.abs(old[3] - tr["served"])))
        max_score_diff = max(max_score_diff, ds)
        max_served_diff = max(max_served_diff, dsv)
        dmw = abs(float(np.dot(w, old[3] * tr["acc"])) - tr["mw"])
        max_mw_diff = max(max_mw_diff, dmw)
        if ds < 1e-9 and dsv < 1e-12 and dmw < 1e-9:
            passed += 1
    # waterfill / W consistency vs original build_zf_beams
    from hdrl.task_env_zf import build_zf_beams

    max_W_diff = 0.0
    for _ in range(12):
        S = env.ACTIVE_SETS[int(rng.integers(0, env.n_active_sets))]
        pc = float(pc_grid[int(rng.integers(0, len(pc_grid)))])
        rho_lv = rng.integers(0, len(RHO_LEVELS), size=env.K).astype(np.int64)
        _rl, rv = env.resolve_rho_levels(rho_lv)
        Pcomp = semantic_solver.pcomp_b(env.p, rv, float(env.spec.kappa), float(env.spec.rho_c))
        Ptx = max(float(env.p.P_max) - float(Pcomp), 1e-9)
        W0, _ex = build_zf_beams(
            ctx["h"], ctx["g0"], ctx["mrt"], S, pc, Ptx, waterfill=env.waterfill
        )
        v0 = np.sum(
            np.sqrt(np.maximum(np.asarray(ctx["g0"], dtype=float), 0.0))[:, None]
            * np.asarray(ctx["mrt"], dtype=complex),
            axis=0,
        )
        v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)
        W1, _pw, fb = _fast_zf_beams(ctx["h"], ctx["g0"], ctx["mrt"], S, pc, Ptx, env.waterfill, v0)
        fallbacks += int(fb)
        max_W_diff = max(max_W_diff, float(np.max(np.abs(W0 - W1))))
    checks += 1
    if max_W_diff < 1e-9:
        passed += 1
    out = {
        "meta": {
            "script": "scripts/task_baselines_zf_strong.py",
            "stage": "selftest",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "config": CONFIG_PATH,
            "episode_idx": 0,
            "t": int(ctx["t"]),
        },
        "checks": checks,
        "passed": passed,
        "max_task_score_abs_diff": max_score_diff,
        "max_served_abs_diff": max_served_diff,
        "max_mw_abs_diff": max_mw_diff,
        "max_W_abs_diff_vs_build_zf_beams": max_W_diff,
        "waterfill_fallbacks": fallbacks,
        "note": (
            "fast scorer (_zf_terms + exact all-positive waterfilling fast path) matches "
            "old _score_zf_action task score / served / weighted MW and build_zf_beams W "
            "to numerical precision; selftest uses eval episode 0 only, no tuning."
        ),
    }
    with open(SELFTEST_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, ensure_ascii=False, indent=2)
    log(f"[selftest] passed={passed}/{checks} max_score_diff={max_score_diff:.3e} "
        f"max_W_diff={max_W_diff:.3e} waterfill_fallbacks={fallbacks}")
    if passed < checks:
        raise SystemExit("selftest failed: fast scorer deviates from old _score_zf_action")
    return out


# ==========================================================================
# Stage: tune（MaxWeight 权重网格，仅训练种子 episodes 0-1）
# ==========================================================================
def run_tune(cfg, lam, log):
    tcfg = cfg.get("tune", {})
    eps = [int(x) for x in tcfg.get("episodes", [0, 1])]
    grid = list(tcfg.get("maxweight_grid", []))
    base_mw = dict(cfg.get("maxweight_zf", {}))
    env = make_env_zf(cfg, lam, evaluation=False)
    _require_new_table(env, log)
    log(f"[tune] MaxWeight weight grid on TRAIN seeds episodes {eps} at lambda={lam:g} "
        f"(env 20000+/h 2100000+/arrival 3000000+); n_configs={len(grid)}")
    results = []
    t0 = time.time()
    for g in grid:
        c = dict(base_mw)
        c.update({"cu": float(g["cu"]), "ca": float(g["ca"]), "cf": float(g["cf"])})
        name = f"maxweight_zf_cu{float(g['cu']):g}_ca{float(g['ca']):g}_cf{float(g['cf']):g}"
        out = rollout_strong(
            env, eps, make_maxweight_zf_factory(c), name,
            policy_config={"description": name, "config": c},
        )
        sm = out["summary"]
        results.append(
            {
                "name": name,
                "config": c,
                "summary": sm,
                "timing": out["timing"],
                "policy_stats_aggregate": out.get("policy_stats_aggregate"),
                "episodes": [_compact_episode(e) for e in out["episodes"]],
            }
        )
        log(f"[tune {name:36s}] drop={sm['pooled_drop_ratio']:.4f} "
            f"wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
            f"rew={sm['mean_reward_per_episode']:.3f} "
            f"worstDrop={sm['mean_worst_user_drop_ratio']:.4f} "
            f"t={out['timing']['mean_elapsed_s_per_episode']:.2f}s/ep "
            f"evals/slot={out['timing']['mean_evals_per_slot']:.1f}")
    order = sorted(
        range(len(results)),
        key=lambda i: (
            results[i]["summary"]["pooled_accuracy_weighted_completion_rate"],
            results[i]["summary"]["mean_reward_per_episode"],
            -results[i]["summary"]["pooled_drop_ratio"],
        ),
        reverse=True,
    )
    results_sorted = [results[i] for i in order]
    best = results_sorted[0]
    tuning = {
        "meta": {
            "script": "scripts/task_baselines_zf_strong.py",
            "stage": "tune",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "config": CONFIG_PATH,
            "lambda": float(lam),
            "env": "train seeds 20000/2100000/3000000",
            "episode_indices": eps,
            "red_lines": dict(RED_LINES_STRONG),
        },
        "enabled": True,
        "selection_objective": tcfg.get(
            "selection_objective",
            "pooled accuracy_weighted_completion_rate (tie: mean reward)",
        ),
        "n_configs": len(results),
        "elapsed_s": round(time.time() - t0, 3),
        "best_config_name": best["name"],
        "best_config": best["config"],
        "best_summary": best["summary"],
        "maxweight_zf": {
            "name": best["name"],
            "best_config": best["config"],
            "best_summary": best["summary"],
            "all_results": results_sorted,
        },
        "mpc1_zf": {
            "note": "MPC-1 objective is the exact one-step task score; no tunable weights. "
                    "Search budget/initialization are fixed in configs and never tuned on held-out.",
            "config": dict(cfg.get("mpc1_zf", {})),
        },
    }
    with open(TUNING_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(tuning), f, ensure_ascii=False, indent=2)
    log(f"[tune done] best={best['name']} elapsed={tuning['elapsed_s']}s; wrote {TUNING_PATH}")
    return tuning


# ==========================================================================
# Stage: dev / heldout 评估
# ==========================================================================
def _policy_specs(cfg, tuning, policy_filter="both"):
    mw = dict(cfg.get("maxweight_zf", {}))
    tuned = (tuning or {}).get("maxweight_zf", {}).get("best_config")
    if tuned:
        mw.update(tuned)
    mpc = dict(cfg.get("mpc1_zf", {}))
    specs = [
        (
            "maxweight_zf",
            make_maxweight_zf_factory(mw),
            {
                "description": (
                    "Lyapunov-MaxWeight: per-slot w_k=q_k+cu*urgent_k+ca*age_k+cf*v_k; "
                    "full 70-set x p_c grid enumeration maximizing sum_k w_k*served_k*A_k, "
                    "per-user rho coordinate ascent (7 levels, multi-round) alternating "
                    "with full re-enumeration; weights tuned ONLY on train-seed episodes 0-1"
                ),
                "config": mw,
            },
        ),
        (
            "mpc1_zf",
            make_mpc1_zf_factory(mpc),
            {
                "description": (
                    "MPC-1 receding-horizon: exact one-step task score "
                    "(served_w/norm - drop_penalty*next_drop/norm - backlog_penalty*q_after/norm), "
                    "full 70-set x p_c grid enumeration + per-user rho coordinate ascent "
                    "(7 levels, multi-round) alternating with full re-enumeration"
                ),
                "config": mpc,
            },
        ),
    ]
    if policy_filter and policy_filter != "both":
        specs = [s for s in specs if s[0] == policy_filter]
    return specs


def run_eval_stage(cfg, lam, eps, stage, out_path, log, tuning, policy_filter="both"):
    env = make_env_zf(cfg, lam)
    _require_new_table(env, log)
    specs = _policy_specs(cfg, tuning, policy_filter)
    stage_out = {
        "recommended_lambda": float(lam),
        "episode_indices": [int(i) for i in eps],
        "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": float(lam)},
        "accuracy": accuracy_snapshot(env),
        "policies": {},
        "comparison": [],
    }
    our_for_pairs = {}
    for name, factory, pcfg in specs:
        out = rollout_strong(env, eps, factory, name, policy_config=pcfg)
        stage_out["policies"][name] = out
        our_for_pairs[name] = {"episodes": out["episodes"], "idxs": [int(i) for i in eps]}
        row = _comparison_row(name, out)
        agg = out.get("policy_stats_aggregate") or {}
        row.update(
            {
                "enum_evals_per_slot": agg.get("enum_evals_per_slot"),
                "rho_evals_per_slot": agg.get("rho_evals_per_slot"),
                "final_evals_per_slot": agg.get("final_evals_per_slot"),
                "rho_accepts_per_slot": agg.get("rho_accepts_per_slot"),
                "pc_counts": agg.get("pc_counts"),
                "pc_coverage": agg.get("pc_coverage"),
                "rho_level_counts": agg.get("rho_level_counts"),
                "set_counts": agg.get("set_counts"),
                "set_coverage": agg.get("set_coverage"),
                "set_entropy_bits": agg.get("set_entropy_bits"),
            }
        )
        stage_out["comparison"].append(row)
        log(f"[{stage} {name:14s}] n={row['n_episodes']} "
            f"compl/ep={row['completed_tasks_per_episode']:.1f} "
            f"drop={row['pooled_drop_ratio']:.4f} wcr={row['accuracy_weighted_completion_rate']:.4f} "
            f"rew={row['mean_reward_per_episode']:.3f}±{row['std_reward_per_episode']:.3f} "
            f"worstDrop={row['mean_worst_user_drop_ratio']:.4f} "
            f"g0dB={row['frac_gamma_gt_0dB_active']:.3f} "
            f"A_act={row['accuracy_mean_active_users']:.4f} "
            f"t={row['mean_elapsed_s_per_episode']:.3f}s/ep "
            f"evals/slot={row['mean_evals_per_slot']:.1f}")
    stage_out["paired_comparison"] = paired_analysis(cfg, stage, our_for_pairs, log)
    doc = {
        "meta": {
            "script": "scripts/task_baselines_zf_strong.py",
            "stage": stage,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "config": CONFIG_PATH,
            "recommended_lambda": float(lam),
            "eval_seeds": {
                "env": EVAL_ENV_SEED_BASE,
                "h": EVAL_H_SEED_BASE,
                "arrival": EVAL_ARRIVAL_SEED_BASE,
            },
            "accuracy_source": env.accuracy_source,
            "red_lines": dict(RED_LINES_STRONG),
            "env_description": {k: v for k, v in env.describe().items() if k != "active_sets"},
            "note": (
                "strong classical baselines on the same closed-form ZF layer; all "
                "policies execute through env.step_ctx_zf; tuning only on train seeds; "
                "held-out 96-143 one-shot; old baseline/DRL results never modified"
            ),
        },
        "tuning": tuning,
        "final": stage_out,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(doc), f, ensure_ascii=False, indent=2)
    log(f"[{stage} done] wrote {out_path}")
    return doc


# ==========================================================================
# 主流程
# ==========================================================================
def _load_tuning():
    if os.path.isfile(TUNING_PATH):
        return _load_json(TUNING_PATH)
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", choices=["selftest", "tune", "dev", "heldout", "all"], default="all"
    )
    ap.add_argument(
        "--policy", choices=["both", "maxweight_zf", "mpc1_zf"], default="both"
    )
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--load", default=None, help="覆盖负载（tasks/slot/user）")
    ap.add_argument(
        "--force-heldout", action="store_true",
        help="允许重写已存在的 held-out 结果（默认拒绝，保证一次性）",
    )
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_cfg(args.config)
    os.makedirs(os.path.dirname(TUNING_PATH), exist_ok=True)
    stages = (
        ["selftest", "tune", "dev", "heldout"]
        if args.stage == "all"
        else [args.stage]
    )
    log = _Tee(f"log_{args.stage}")
    lam = float(args.load) if args.load is not None else float(cfg.get("recommended_lambda", 16.0))
    log(f"[start] stage(s)={stages} lambda={lam:g} policy={args.policy}")

    if "selftest" in stages:
        run_selftest(cfg, lam, log)

    if "tune" in stages:
        tuning = run_tune(cfg, lam, log)
    else:
        tuning = _load_tuning()

    if "dev" in stages:
        eps = [int(i) for i in cfg.get("dev", {}).get("episode_indices", list(range(12)))]
        run_eval_stage(cfg, lam, eps, "dev(0-11)", DEV_PATH, log, tuning, args.policy)

    if "heldout" in stages:
        if os.path.isfile(HELDOUT_PATH) and not args.force_heldout:
            raise SystemExit(
                f"{HELDOUT_PATH} already exists; held-out 96-143 is ONE-SHOT. "
                "Refusing to overwrite (use --force-heldout only if you accept "
                "breaking the one-shot protocol)."
            )
        if not tuning or "maxweight_zf" not in tuning:
            raise SystemExit(
                "tuning best_config missing in task_zf_strong_tuning.json; run "
                "--stage tune before held-out so the weights are frozen first."
            )
        eps = [int(i) for i in cfg.get("heldout", {}).get("episode_indices", list(range(96, 144)))]
        run_eval_stage(cfg, lam, eps, "heldout(96-143)", HELDOUT_PATH, log, tuning, args.policy)

    log(f"[done] stage(s)={stages} elapsed={time.time() - t_start:.1f}s")
    log.close()


if __name__ == "__main__":
    main()
