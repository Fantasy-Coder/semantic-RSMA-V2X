"""One MaxWeight optimizer and one four-candidate heuristic on the same ZF layer."""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson
from .candidate_batch import CandidateBatch
from .semantic_accuracy import RHO_LEVELS, sinr_to_db
from .task_env_zf import TaskZFEnv, strongest_g0_set, waterfill_powers


def queue_fields(env: TaskZFEnv, ctx: dict):
    """当前有效队列 q、下一时隙开始将超时的 urgent、最老任务年龄（与旧脚本同口径）。"""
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
    key = (tuple(S) if env.calibrated else (), tuple(rho_level))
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
            Pcomp = env.processing_power(rho_vals, S)
            Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
            mem[key] = (rho_vals, Ptx)
    else:
        Pcomp = env.processing_power(rho_vals, S)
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
    ev = env.plan_rates(ctx, W, rho_vals, S)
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
        rate = np.where((r_p == 0) & (ev["a"] > 0), ev["r_c"], ev["predicted_private"])
        sinr = np.maximum(np.exp2(rate / B) - 1.0, 0.0)
    gamma_db = sinr_to_db(sinr)
    if d.gamma_mode == "split":
        acc = env.split_quality(rho_vals, sinr_to_db(np.exp2(ev['predicted_private']/B)-1),
                                sinr_to_db(np.exp2(ev['r_c']/B)-1), r_p, ev['a'])
    else:
        acc = env.accuracy_table.accuracy(rho_vals, gamma_db)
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
        from .conditional_zf import POWER_LEVELS
        pc_grid = [float(x) for x in cfg.get("pc_grid", POWER_LEVELS if env.calibrated else POWER_LEVELS[:6])]
        outer = int(cfg.get("outer_rounds", 2))
        rho_rounds = int(cfg.get("rho_ascent_rounds", 2))
        final_re = bool(cfg.get("final_reenumerate", True))
        target = float(
            cfg.get("virtual_queue_target", getattr(env.dyn, "arrival_tasks_per_slot", 16.0))
        )
        stats = _new_stats(env, pc_grid)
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
            # Channel changes in place. Share beams only within one slot.
            cache = {}
            w = q + cu * urgent + ca * age + cf * vq
            rho_init = np.where(urgent > 0, rho_u, rho_e).astype(np.int64)
            if env.calibrated and final_re and cfg.get('batch_search', True):
                batch = CandidateBatch(env, ctx, env.ACTIVE_SETS, q, urgent)
                S, rho, pc, terms, counts = batch.maxweight(rho_init, pc_grid, w, max(outer,1), rho_rounds)
            else:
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


def match(env, ctx, group, q, pc, idle_plain=False):
    # At minimum rho the compute cost is maximal. Use private rates alone
    # to estimate the highest level that can clear each active queue.
    rho = np.full(env.K, .25)
    if idle_plain:
        rho.fill(1.)
        rho[list(group)] = .25
    p = env.p
    tx = p.P_max - env.processing_power(rho, group)
    v = (np.sqrt(ctx['g0'])[:, None] * ctx['mrt']).sum(axis=0)
    w, _, _ = _fast_zf_beams(ctx['h'], ctx['g0'], ctx['mrt'], group, pc,
                              tx, env.waterfill, v / max(np.linalg.norm(v), 1e-30))
    rates = env.plan_rates(ctx, w, rho, group)['predicted_private']
    limit = rates * env.dyn.slot_s / (env.task_sem_bits * np.maximum(q, 1))
    levels = np.maximum(0, np.searchsorted(env.rho_grid, limit, side='right') - 1)
    if idle_plain:
        levels[rho == 1.] = len(RHO_LEVELS)-1
    return levels

def maxweight(env):
    # Frozen weights selected on training episodes 0 and 1.
    lam = env.lam_tasks_per_user
    cfg = dict(cu=2., ca=0., cf={16:1.,18:0.}[lam], virtual_queue_target=lam)
    return make_maxweight_zf_factory(cfg)(env)


def heuristic(env, *, idle_plain=True, pc=.05, power_levels=None, batch_search=True):
    powers = (pc,) if power_levels is None else tuple(power_levels)
    room = env.dyn.queue_cap_tasks - np.arange(env.dyn.queue_cap_tasks+1)
    lam = env.lam_tasks_per_user
    risk = lam * poisson.sf(room-1,lam) - room * poisson.sf(room,lam)

    def act(ctx):
        q, urgent, _ = queue_fields(env,ctx)
        order = np.argsort(-q,kind='stable')
        best = -np.inf
        choices = ([0,1,2,3],[0,1,2,4],[0,1,3,4],[0,1,2,5])
        groups = [tuple(sorted(order[ids])) for ids in choices]
        if env.calibrated and batch_search and idle_plain:
            batch = CandidateBatch(env, ctx, groups, q, urgent)
            return batch.heuristic(powers, risk, ctx['t']+1 >= env.dyn.T)
        for group in groups:
            for pc in powers:
                lv = match(env,ctx,group,q,pc,idle_plain)
                terms = _zf_terms(env,ctx,group,lv,pc,q,urgent)
                score = terms['score']
                if ctx['t']+1 < env.dyn.T:
                    left = (q-terms['served']).astype(int)
                    score -= env.dyn.drop_penalty*risk[left].sum()/env.reward_norm_tasks
                if score > best:
                    best = score
                    action = dict(set_idx=group,rho=lv,p_c=pc)
        return action
    return act
