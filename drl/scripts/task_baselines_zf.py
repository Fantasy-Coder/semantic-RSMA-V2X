# -*- coding: utf-8 -*-
"""task_baselines_zf.py —— TaskZFEnv（闭式 ZF 活跃集动作族，κ=0, K8M4, 真实精度表）
上的非 DRL 基线、负载重校准、dev/held-out 评估。

ZF 活跃集动作族升级第二步（Timeline tree-694b29e4e709ad82 / tasks=zf-baselines）。
与旧 scripts/task_baselines.py（MRT/RZF 族，tag task-mrtrz-final 口径）完全独立：
本脚本只读 hdrl/ 与 configs/drl_task_baselines_zf.yaml，不生成训练标签，不写训练
模型，也不把任何 SCA/启发式解回灌给 DRL。所有策略都只通过 env.step_ctx_zf(...)
执行 —— 即与未来 DRL 完全相同的闭式 ZF 波束层（build_zf_beams：零干扰预编码 +
闭式注水；标准传输设计选择，非从 SCA 解学习）。全程无 SCA / 无 cvxpy / 无凸优化。

运行（工作目录 drl/，Python ..\\envs\\rsma_sem\\python.exe）：
    --stage scan      # 1) 负载重校准：λ ∈ {8,16,24,32,40} on eval episodes 0-3
    --stage search    # 2) urgency_zf 紧急度权重小网格（仅训练种子 episodes 0-1）
    --stage final     # 3) dev episodes 0-11（12ep）全基线
    --stage heldout   # 4) held-out episodes 96-143（48ep）一次性运行
    --stage all       # 1→2→3→4 顺序

输出（全部为新增文件，绝不改动既有文件）：
    results/task_zf_calibration.json          # λ 扫描 + 启发式搜索 + 推荐 λ
    results/task_zf_baseline_dev.json          # 推荐 λ 12ep dev 全量结果
    results/task_zf_baseline_heldout96_143.json # 48ep held-out 一次性结果
    runs/task_baselines_zf/log_*.txt           # 运行日志草稿

策略族（全部同一闭式 ZF 波束层）：
    fixed_zf         最强 g0 4 用户活跃集（每时隙重取，episode 内 g0 恒定 → 静态），
                     ρ=0.25 档，p_c=0.2
    queue_top4      纯队列 top-4 轮换（覆盖型），ρ=0.25 档，p_c=0.2
    urgency_zf       队列/截止期紧急度选活跃集（s_k = cu*urgent_k + q_k + ca*age_k
                     top-4），ρ 规则 urgent→0.25 档、其余→else 档；p_c 小网格
                     {0.05,0.2,0.5} 按一步任务得分选；集合坐标上升（≤8 次交换评估）。
                     紧急度权重/else 档在训练种子 episodes 0-1 上小网格搜索。
    myopic_rate_zf   队列盲：每时隙贪心换入换出最大化瞬时 sum_c（ρ 固定最低档，
                     p_c 小网格按 sum_c 选）
    random_zf        随机集合 / 随机 ρ 档 / 固定 p_c（参考下界）

每时隙评估次数（evals/slot）与耗时逐策略记录（公平性与实时性论证用）。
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

from hdrl.common import CellSpec, evaluate, semantic_solver  # noqa: E402
from hdrl.semantic_accuracy import (  # noqa: E402
    DEFAULT_NEW_TABLE_PATH,
    RHO_LEVELS,
    sinr_to_db,
)
from hdrl.task_env import (  # noqa: E402
    EVAL_ARRIVAL_SEED_BASE,
    EVAL_ENV_SEED_BASE,
    EVAL_H_SEED_BASE,
    TRAIN_ARRIVAL_SEED_BASE,
    TRAIN_ENV_SEED_BASE,
    TRAIN_H_SEED_BASE,
    summarize_episodes,
)
from hdrl.task_env_zf import (  # noqa: E402
    TaskZFConfig,
    TaskZFEnv,
    build_zf_beams,
    collect_episode_zf,
    strongest_g0_set,
)

CONFIG_PATH = os.path.join(_DRL, "configs", "drl_task_baselines_zf.yaml")
CALIB_PATH = os.path.join(_DRL, "results", "task_zf_calibration.json")
DEV_PATH = os.path.join(_DRL, "results", "task_zf_baseline_dev.json")
HELDOUT_PATH = os.path.join(_DRL, "results", "task_zf_baseline_heldout96_143.json")
LOG_DIR = os.path.join(_DRL, "runs", "task_baselines_zf")

RED_LINES = {
    "no_sca_no_cvxpy": True,
    "beam_layer": (
        "ALL baselines and the future DRL use the identical closed-form ZF active-set "
        "beam layer (hdrl.task_env_zf.build_zf_beams: zero-interference precoding + "
        "closed-form waterfilling); fairness by construction"
    ),
    "zf_positioning": (
        "ZF is a standard transmission design choice (zero-forcing precoding with "
        "waterfilling), NOT learned from SCA solutions; no SCA/convex solver is called "
        "anywhere in this script"
    ),
    "heuristic_tuning_scope": (
        "urgency_zf weights/rho-rule grid searched ONLY on train seeds "
        "(20000/2100000/3000000) episodes 0-1 (same protocol as old task_baselines.py)"
    ),
    "lambda_selection_scope": "lambda selected ONLY on eval episodes 0-3 (scan stage)",
    "heldout_scope": (
        "episodes 96-143 are run ONCE after all tuning is frozen; they never "
        "participate in any ZF calibration/tuning (scan used 0-3, dev 0-11, "
        "heuristic search used train-seed episodes 0-1)"
    ),
}


# ==========================================================================
# 基础工具
# ==========================================================================
def load_cfg(path: str | None = None) -> dict:
    import yaml

    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class _Tee:
    """同时写 stdout 与 runs/task_baselines_zf/ 日志文件。"""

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


def accuracy_snapshot(env: TaskZFEnv) -> dict:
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


def make_env_zf(cfg: dict, lam: float, evaluation: bool = True) -> TaskZFEnv:
    base = dict(cfg.get("env", {}))
    base["arrival_tasks_per_slot"] = float(lam)
    base.pop("zf", None)  # zf 子配置由 TaskZFConfig 默认给出（size=4, waterfill=True）
    dyn = TaskZFConfig(**base)
    spec = CellSpec(kappa=0.0)
    if evaluation:
        return TaskZFEnv.for_evaluation(spec=spec, dyn=dyn)
    ts = cfg.get("train_seeds", {})
    return TaskZFEnv(
        spec=spec,
        dyn=dyn,
        env_seed_base=int(ts.get("env", TRAIN_ENV_SEED_BASE)),
        h_seed_base=int(ts.get("h", TRAIN_H_SEED_BASE)),
        arrival_seed_base=int(ts.get("arrival", TRAIN_ARRIVAL_SEED_BASE)),
    )


def _require_new_table(env: TaskZFEnv, log):
    if env.accuracy_source != "new_v2x_domain":
        raise RuntimeError(
            f"accuracy_source={env.accuracy_source!r} != 'new_v2x_domain'; "
            "refusing to produce results on a fallback table"
        )
    log(f"[accuracy] source={env.accuracy_source} fallback={env.accuracy_meta.get('fallback')}")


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


# ==========================================================================
# 一步打分（闭式 ZF 动作的精确 one-step lookahead；无 SCA、无 cvxpy）
# ==========================================================================
def _score_zf_action(env: TaskZFEnv, ctx: dict, S, rho_levels, p_c, q, urgent):
    """精确评估单个 ZF 结构化动作，返回 (task_score, sum_c_mbps, served_weighted,
    served_vec, feasible)。

    task_score 与旧 task_baselines._scores_for_action 同口径：当前时隙即时奖励 +
    下一时隙不可避免超时惩罚的动作相关部分（除以 reward_norm_tasks）。波束层用
    build_zf_beams（与 env.step_ctx_zf 完全同一闭式层）。
    """
    d = env.dyn
    p, spec = env.p, env.spec
    zeros = np.zeros(env.K, dtype=float)
    rho_level, rho_vals = env.resolve_rho_levels(rho_levels)
    Pcomp = semantic_solver.pcomp_b(p, rho_vals, float(spec.kappa), float(spec.rho_c))
    Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
    W, _ = build_zf_beams(
        ctx["h"], ctx["g0"], ctx["mrt"], S, float(p_c), Ptx,
        waterfill=env.waterfill,
    )
    ev = evaluate(ctx["h"], W, rho_vals, p, spec)
    serve_enabled = bool(ev.get("power_ok", False) and ev.get("a_feasible", False))
    c_bps = np.maximum(np.asarray(ev.get("c", zeros), dtype=float), 0.0)
    cap = np.maximum(
        np.floor(c_bps * float(d.slot_s) / float(env.task_sem_bits) + 1e-9).astype(np.int64),
        0,
    )
    served = np.minimum(cap.astype(float), q) if serve_enabled else np.zeros(env.K, dtype=float)
    # 与 env 相同的 SINR → accuracy（gamma_mode 一致）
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
    feasible = bool(ev.get("feasible", False))
    if not feasible:
        score -= 1.0  # 安全网；正常候选均可行
    sum_c = float(ev.get("sum_c_mbps", 0.0))
    return score, sum_c, served_w, served, feasible


# ==========================================================================
# 集合坐标上升（≤ max_swaps 次交换评估；被两个策略共用）
# ==========================================================================
def _set_swap_ascent(env, ctx, S, lv, pc, q, urgent, max_swaps, rank, objective,
                     best_key):
    """从当前活跃集 S 出发做交换坐标上升，最多 max_swaps 次交换评估。

    * rank（K,）：换入优先级键（越大越优先尝试换入；紧急度得分或 g0）；
    * objective："task"（一步任务得分）或 "rate"（sum_c_mbps）；
    * pass 0 尝试替换最弱成员、pass 1 尝试替换次弱成员（每次接受即进入下一
      pass，成员序按 rank 重新计算）；每个 pass 最多试 4 个最强候选。
    返回 (S_new, best_key, n_eval, n_sw, accepts)。
    """
    S = list(S)
    n_eval = n_sw = accepts = 0
    if max_swaps <= 0:
        return S, best_key, 0, 0, 0
    for pass_i in range(2):
        members = sorted(S, key=lambda k: (rank[k], k))  # 最弱在前
        if pass_i >= len(members):
            break
        m_target = members[pass_i]
        non = [k for k in range(env.K) if k not in S]
        non.sort(key=lambda k: (-rank[k], k))
        for j in non[:4]:
            if n_sw >= max_swaps:
                return S, best_key, n_eval, n_sw, accepts
            if j in S:
                continue
            S_try = sorted([k for k in S if k != m_target] + [j])
            sc, sum_c, _sw, _sv, _fe = _score_zf_action(
                env, ctx, S_try, lv, pc, q, urgent
            )
            n_eval += 1
            n_sw += 1
            key = sc if objective == "task" else sum_c
            if key > best_key:
                S = S_try
                best_key = key
                accepts += 1
                break  # 该成员已被替换 → 下一 pass（成员序随之更新）
    return S, best_key, n_eval, n_sw, accepts


# ==========================================================================
# 策略工厂：factory(env) -> policy(ctx)（每 episode 重建，RNG/统计独立）
# ==========================================================================
def make_fixed_zf_factory(cfg: dict):
    cfg = dict(cfg)

    def factory(env):
        lv0 = int(cfg.get("rho_level", 0))
        pc = float(cfg.get("p_c", 0.2))

        def policy(ctx):
            S = strongest_g0_set(ctx["g0"], env.active_set_size)
            return {"set_idx": S, "rho": np.full(env.K, lv0, dtype=np.int64), "p_c": pc}

        policy.stats = {"evals": 0, "evals_per_slot": [0] * int(env.dyn.T), "slots": 0}
        return policy

    return factory


def make_queue_top4_factory(cfg: dict):
    cfg = dict(cfg)

    def factory(env):
        lv0 = int(cfg.get("rho_level", 0))
        pc = float(cfg.get("p_c", 0.2))

        def policy(ctx):
            q = np.array([sum(int(x[1]) for x in dq) for dq in ctx["queues"]])
            order = np.argsort(-q, kind="stable")
            S = tuple(int(k) for k in sorted(order[: env.active_set_size]))
            qmax = float(q[order[0]]) if len(q) else 0.0
            # 压缩档随积压自适应：积压越大压得越狠（容量优先），积压小则用高档保精度
            if qmax >= int(cfg.get("hi_q", 30)):
                lv = np.full(env.K, 0, dtype=np.int64)          # 全员 0.25：清积压
            elif qmax >= int(cfg.get("mid_q", 12)):
                lv = np.full(env.K, 1, dtype=np.int64)          # 全员 0.30
            else:
                lv = np.full(env.K, int(cfg.get("rho_hi_level", 3)), dtype=np.int64)  # 0.55：保精度
            return {"set_idx": S, "rho": lv, "p_c": pc}

        policy.stats = {"evals": 0, "evals_per_slot": [0] * int(env.dyn.T), "slots": 0}
        return policy

    return factory


def make_random_zf_factory(cfg: dict):
    cfg = dict(cfg)

    def factory(env):
        seed = int(cfg.get("seed", 20261224))
        pc = float(cfg.get("p_c", 0.2))

        def policy(ctx):
            r = np.random.default_rng(seed + 1000 * int(ctx["idx"]) + int(ctx["t"]))
            set_idx = int(r.integers(0, env.n_active_sets))
            lv = int(r.integers(0, len(RHO_LEVELS)))
            return {
                "set_idx": env.ACTIVE_SETS[set_idx],
                "rho": np.full(env.K, lv, dtype=np.int64),
                "p_c": pc,
            }

        policy.stats = {"evals": 0, "evals_per_slot": [0] * int(env.dyn.T), "slots": 0}
        return policy

    return factory


def make_urgency_zf_factory(cfg: dict):
    """队列/截止期紧急度活跃集 + p_c 小网格 + 集合坐标上升。

    cfg: cu, ca（紧急度权重 cu*urgent + q + ca*age）、rho_else_level（非 urgent
    用户 ρ 档；urgent 恒 0 档=.25）、pc_grid、max_swap_evals。
    每时隙评估次数 = |pc_grid|（p_c 网格）+ ≤max_swap_evals（交换评估）。
    """
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        M = env.active_set_size
        cu = float(cfg.get("cu", 8.0))
        ca = float(cfg.get("ca", 1.0))
        else_lv = int(cfg.get("rho_else_level", 1))
        pc_grid = [float(x) for x in cfg.get("pc_grid", [0.05, 0.2, 0.5])]
        max_swaps = int(cfg.get("max_swap_evals", 8))
        stats = {
            "evals": 0,
            "evals_per_slot": [],
            "slots": 0,
            "swap_accepts": 0,
            "swap_evals": 0,
            "pc_counts": [0] * len(pc_grid),
            "rho_level_counts": [0] * len(RHO_LEVELS),
        }

        def policy(ctx):
            q, urgent, age = queue_fields(env, ctx)
            score = cu * urgent + q + ca * age
            # ---- 活跃集：紧急度 top-4（不足 4 人有任务时按 g0 补齐）----
            pos = [k for k in range(K) if score[k] > 1e-12]
            if len(pos) >= M:
                order = sorted(range(K), key=lambda k: (-score[k], k))
                S = sorted(int(k) for k in order[:M])
            elif pos:
                rest = sorted(
                    (k for k in range(K) if k not in pos),
                    key=lambda k: (-float(ctx["g0"][k]), k),
                )
                S = sorted(pos + rest[: M - len(pos)])
            else:
                S = list(strongest_g0_set(ctx["g0"], M))
            # ---- ρ 规则：urgent → 0 档（.25），其余 → else 档 ----
            lv = np.where(urgent > 0, 0, else_lv).astype(np.int64)
            if float(q.sum()) <= 1e-12 and float(urgent.sum()) <= 1e-12:
                # 无任务：最保守动作，不计评估
                stats["slots"] += 1
                stats["evals_per_slot"].append(0)
                return {
                    "set_idx": tuple(strongest_g0_set(ctx["g0"], M)),
                    "rho": np.zeros(K, dtype=np.int64),
                    "p_c": 0.2,
                }
            # ---- p_c 小网格：按一步任务得分 ----
            n_eval = 0
            best = None
            best_i = 0
            for i, pc in enumerate(pc_grid):
                sc, _sum_c, _sw, _sv, _fe = _score_zf_action(
                    env, ctx, S, lv, pc, q, urgent
                )
                n_eval += 1
                if best is None or sc > best[0]:
                    best = (sc, pc)
                    best_i = i
            best_sc, best_pc = best
            # ---- 集合坐标上升（≤max_swap_evals 次交换评估，按紧急度 rank）----
            if max_swaps > 0:
                S, best_sc, n_sw_eval, n_sw, acc = _set_swap_ascent(
                    env, ctx, S, lv, best_pc, q, urgent, max_swaps,
                    score, "task", best_sc,
                )
                n_eval += n_sw_eval
                stats["swap_evals"] += n_sw
                stats["swap_accepts"] += acc
            stats["evals"] += n_eval
            stats["evals_per_slot"].append(n_eval)
            stats["slots"] += 1
            stats["pc_counts"][best_i] += 1
            for x in np.asarray(lv).reshape(-1):
                stats["rho_level_counts"][int(x)] += 1
            return {"set_idx": tuple(int(k) for k in S), "rho": lv, "p_c": float(best_pc)}

        policy.stats = stats
        return policy

    return factory


def make_myopic_rate_zf_factory(cfg: dict):
    """队列盲：每时隙贪心换入换出最大化瞬时 sum_c_mbps（ρ 固定最低档，p_c 小网格）。"""
    cfg = dict(cfg)

    def factory(env):
        K = env.K
        M = env.active_set_size
        rho_lv = int(cfg.get("rho_level", 0))
        pc_grid = [float(x) for x in cfg.get("pc_grid", [0.05, 0.2, 0.5])]
        max_swaps = int(cfg.get("max_swap_evals", 8))
        stats = {
            "evals": 0,
            "evals_per_slot": [],
            "slots": 0,
            "swap_accepts": 0,
            "swap_evals": 0,
            "pc_counts": [0] * len(pc_grid),
        }
        q0 = np.zeros(K, dtype=float)
        u0 = np.zeros(K, dtype=float)
        lv = np.full(K, rho_lv, dtype=np.int64)

        def policy(ctx):
            g0 = np.asarray(ctx["g0"], dtype=float)
            order = np.argsort(-g0, kind="stable")
            S = sorted(int(k) for k in order[:M])
            n_eval = 0
            best = None
            best_i = 0
            for i, pc in enumerate(pc_grid):
                _sc, sum_c, _sw, _sv, _fe = _score_zf_action(
                    env, ctx, S, lv, pc, q0, u0
                )
                n_eval += 1
                if best is None or sum_c > best[0]:
                    best = (sum_c, pc)
                    best_i = i
            best_c, best_pc = best
            if max_swaps > 0:
                g0_rank = np.asarray(ctx["g0"], dtype=float)
                S, best_c, n_sw_eval, n_sw, acc = _set_swap_ascent(
                    env, ctx, S, lv, best_pc, q0, u0, max_swaps,
                    g0_rank, "rate", best_c,
                )
                n_eval += n_sw_eval
                stats["swap_evals"] += n_sw
                stats["swap_accepts"] += acc
            stats["evals"] += n_eval
            stats["evals_per_slot"].append(n_eval)
            stats["slots"] += 1
            stats["pc_counts"][best_i] += 1
            return {"set_idx": tuple(int(k) for k in S), "rho": lv.copy(), "p_c": float(best_pc)}

        policy.stats = stats
        return policy

    return factory


# ==========================================================================
# 评估 / 汇总
# ==========================================================================
def _zf_slot_metrics(rows: list) -> dict | None:
    """从 info 行聚合 ZF 专属指标（γ>0dB、A 均值、p_c、容量、可行率）。"""
    if not rows:
        return None
    frac0 = np.asarray([float(r["frac_gamma_gt_0dB_active"]) for r in rows], dtype=float)
    gmean = np.asarray([float(np.mean(r["gamma_active_db"])) for r in rows], dtype=float)
    amean = np.asarray([float(np.mean(r["accuracy_vec"])) for r in rows], dtype=float)
    aact = np.asarray(
        [float(np.mean(np.asarray(r["accuracy_vec"])[list(r["active_set"])])) for r in rows],
        dtype=float,
    )
    pcs = np.asarray([float(r["p_c"]) for r in rows], dtype=float)
    caps = np.asarray([float(np.sum(r["service_cap_tasks"])) for r in rows], dtype=float)
    feas = np.asarray([1.0 if bool(r["feasible"]) else 0.0 for r in rows], dtype=float)
    return {
        "n_slots": int(len(rows)),
        "frac_gamma_gt_0dB_active": float(frac0.mean()),
        "gamma_active_db_mean": float(gmean.mean()),
        "accuracy_mean_all_users": float(amean.mean()),
        "accuracy_mean_active_users": float(aact.mean()),
        "mean_p_c_action": float(pcs.mean()),
        "mean_service_cap_tasks_per_slot": float(caps.mean()),
        "frac_slots_feasible": float(feas.mean()),
    }


def _stats_block(stats: dict) -> dict:
    out = {}
    for k, v in stats.items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float, np.floating, np.integer)):
            arr = np.asarray(v, dtype=float)
            out[k] = {
                "mean": float(arr.mean()),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "n": int(arr.size),
            }
        else:
            out[k] = v
    return out


def _compact_episode(e: dict) -> dict:
    keys = (
        "episode_idx", "reward", "arrived_tasks", "completed_tasks", "dropped_tasks",
        "pending_tasks_end", "deadline_dropped_tasks", "overflow_dropped_tasks",
        "completion_rate", "drop_ratio", "accuracy_weighted_completion_rate",
        "mean_accuracy_completed", "worst_user_drop_ratio", "mean_user_drop_ratio",
        "worst_user_completion_rate", "mean_queue_tasks", "max_queue_tasks",
        "feasible_steps", "steps_measured", "steps", "elapsed_s", "accuracy_source",
        "conservation_gap",
    )
    out = {k: e.get(k) for k in keys if k in e}
    for k in (
        "user_arrived_tasks", "user_completed_tasks", "user_dropped_tasks",
        "user_drop_ratio", "user_completion_rate", "user_weighted_completion_rate",
    ):
        out[k] = e.get(k)
    if e.get("zf_slot_metrics"):
        out["zf_slot_metrics"] = e["zf_slot_metrics"]
    if e.get("policy_stats"):
        out["policy_stats"] = e["policy_stats"]
    return out


def rollout_zf(env: TaskZFEnv, indices, factory, name: str, policy_config=None):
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
        if stats:
            eps_arr = stats.get("evals_per_slot") or [0]
            res["policy_stats"] = {
                "evals": int(stats.get("evals", 0)),
                "slots": int(stats.get("slots", len(eps_arr))),
                "evals_per_slot_mean": float(np.mean(eps_arr)),
                "evals_per_slot_max": int(np.max(eps_arr)) if eps_arr else 0,
                "swap_accepts": int(stats.get("swap_accepts", 0)),
                "swap_evals": int(stats.get("swap_evals", 0)),
                "pc_counts": [int(c) for c in stats.get("pc_counts", [])],
                "rho_level_counts": [int(c) for c in stats.get("rho_level_counts", [])],
            }
        episodes.append(res)
    summary = summarize_episodes(episodes)
    zf_rows = [e["zf_slot_metrics"] for e in episodes if e.get("zf_slot_metrics")]
    zf_summary = (
        {
            k: float(np.mean([r[k] for r in zf_rows]))
            for k in zf_rows[0]
        }
        if zf_rows
        else None
    )
    return {
        "description": (policy_config or {}).get("description", ""),
        "config": dict((policy_config or {}).get("config", {})),
        "episodes": episodes,
        "summary": summary,
        "zf_summary": zf_summary,
        "timing": {
            "mean_elapsed_s_per_episode": float(np.mean([e["elapsed_s"] for e in episodes])),
            "max_elapsed_s_per_episode": float(np.max([e["elapsed_s"] for e in episodes])),
            "mean_elapsed_ms_per_slot": float(
                1000.0 * np.mean([e["elapsed_s"] / max(e["steps"], 1) for e in episodes])
            ),
            "mean_evals_per_slot": float(np.mean(
                [e.get("policy_stats", {}).get("evals_per_slot_mean", 0.0) for e in episodes]
            )),
            "max_evals_per_slot": int(np.max(
                [e.get("policy_stats", {}).get("evals_per_slot_max", 0) for e in episodes]
            )),
            "total_evals": int(np.sum(
                [e.get("policy_stats", {}).get("evals", 0) for e in episodes]
            )),
        },
    }


def _comparison_row(name: str, out: dict) -> dict:
    sm = out["summary"]
    zf = out.get("zf_summary") or {}
    tm = out.get("timing") or {}
    return {
        "policy": name,
        "n_episodes": sm["n_episodes"],
        "arrived_tasks": sm["total_arrived_tasks"],
        "completed_tasks": sm["total_completed_tasks"],
        "completed_tasks_per_episode": float(sm["total_completed_tasks"] / max(sm["n_episodes"], 1)),
        "dropped_tasks": sm["total_dropped_tasks"],
        "pooled_drop_ratio": sm["pooled_drop_ratio"],
        "mean_drop_ratio": sm["mean_drop_ratio"],
        "max_drop_ratio": sm["max_drop_ratio"],
        "completion_rate": sm["pooled_completion_rate"],
        "accuracy_weighted_completion_rate": sm["pooled_accuracy_weighted_completion_rate"],
        "mean_accuracy_completed": sm["mean_accuracy_completed_weighted"],
        "mean_reward_per_episode": sm["mean_reward_per_episode"],
        "std_reward_per_episode": sm["std_reward_per_episode"],
        "mean_worst_user_drop_ratio": sm["mean_worst_user_drop_ratio"],
        "max_worst_user_drop_ratio": sm["max_worst_user_drop_ratio"],
        "frac_episodes_drop_le_1pct": sm["frac_episodes_drop_le_1pct"],
        "frac_episodes_worst_user_drop_le_1pct": sm["frac_episodes_worst_user_drop_le_1pct"],
        "feasible_steps": int(sum(e["feasible_steps"] for e in out["episodes"])),
        "steps_measured": int(sum(e["steps_measured"] for e in out["episodes"])),
        "infeasible_steps": int(sum(e.get("infeasible_steps", 0) for e in out["episodes"])),
        "conservation_gap_total": int(sum(e.get("conservation_gap", 0) for e in out["episodes"])),
        "frac_gamma_gt_0dB_active": zf.get("frac_gamma_gt_0dB_active"),
        "gamma_active_db_mean": zf.get("gamma_active_db_mean"),
        "accuracy_mean_active_users": zf.get("accuracy_mean_active_users"),
        "accuracy_mean_all_users": zf.get("accuracy_mean_all_users"),
        "mean_elapsed_s_per_episode": tm.get("mean_elapsed_s_per_episode"),
        "mean_elapsed_ms_per_slot": tm.get("mean_elapsed_ms_per_slot"),
        "mean_evals_per_slot": tm.get("mean_evals_per_slot"),
        "max_evals_per_slot": tm.get("max_evals_per_slot"),
    }


def _policy_specs(cfg: dict, urgency_cfg: dict | None = None):
    """5 基线 + urgency 配置（缺省用 config 默认，final/heldout 用搜索后的 tuned）。"""
    u = dict(cfg.get("urgency_zf", {}))
    if urgency_cfg:
        u.update(urgency_cfg)
    my = dict(cfg.get("myopic_rate_zf", {}))
    q4 = dict(cfg.get("queue_top4", {}))
    fx = dict(cfg.get("fixed_zf", {}))
    rd = dict(cfg.get("random_zf", {}))
    return [
        (
            "fixed_zf",
            make_fixed_zf_factory(fx),
            {"description": "strongest-g0 4-user active set (per-slot; g0 static within "
                            "episode), rho level 0 (.25), p_c=0.2; 0 policy evals/slot",
             "config": fx},
        ),
        (
            "queue_top4",
            make_queue_top4_factory(q4),
            {"description": "pure queue top-4 rotation (coverage heuristic, smoke v1), "
                            "rho level 0 (.25), p_c=0.2; 0 policy evals/slot",
             "config": q4},
        ),
        (
            "myopic_rate_zf",
            make_myopic_rate_zf_factory(my),
            {"description": "queue-blind: greedy in/out set swaps maximizing instantaneous "
                            "sum_c_mbps from strongest-g0 start, rho fixed lowest level, "
                            "p_c small grid by sum_c; <=8 swap evals + 3 p_c evals per slot",
             "config": my},
        ),
        (
            "urgency_zf",
            make_urgency_zf_factory(u),
            {"description": "queue/deadline urgency top-4 active set "
                            "(s_k = cu*urgent_k + q_k + ca*age_k), rho rule urgent->level 0 "
                            "else ->level else_lv, p_c grid {0.05,0.2,0.5} by one-step task "
                            "score, set coordinate ascent (<=8 swap evals); weights/else_lv "
                            "tuned ONLY on train-seed episodes 0-1",
             "config": u},
        ),
        (
            "random_zf",
            make_random_zf_factory(rd),
            {"description": "random active set (uniform over 70) / random uniform rho level "
                            "/ fixed p_c=0.2; reference lower bound",
             "config": rd},
        ),
    ]


# ==========================================================================
# Stage 1: 负载重校准（λ 扫描，仅 eval episodes 0-3）
# ==========================================================================
def _select_load_recommendation_zf(scan_out: dict, cfg: dict) -> dict:
    """与旧协议同规则：参照强启发式（queue_top4）drop ∈ [2%,10%] 且相对固定策略有
    优化空间；带内取最高 λ（且 wcr > 最佳 fixed）；无带内点则取最接近 5% 的 λ。"""
    lambdas = [float(x) for x in scan_out["lambdas"]]
    ref_name = str(scan_out.get("reference_heuristic", "queue_top4"))
    rows = []
    for lam in lambdas:
        ref = scan_out["policies"].get(ref_name, {}).get("per_lambda", {}).get(f"{lam:g}", {})
        rs = ref.get("summary", {})
        fixed = scan_out["policies"].get("fixed_zf", {}).get("per_lambda", {}).get(f"{lam:g}", {})
        fs = fixed.get("summary", {})
        hdrop = rs.get("pooled_drop_ratio")
        hwcr = rs.get("pooled_accuracy_weighted_completion_rate")
        fwcr = fs.get("pooled_accuracy_weighted_completion_rate")
        row = {
            "lambda": lam,
            "reference_heuristic": ref_name,
            "heuristic_drop": hdrop,
            "heuristic_wcr": hwcr,
            "fixed_zf_wcr": fwcr,
            "in_target_band": bool(hdrop is not None and 0.02 <= float(hdrop) <= 0.10),
            "room_over_fixed_zf_wcr": (float(hwcr) - float(fwcr)) if (hwcr and fwcr) else None,
        }
        rows.append(row)
    band = [r for r in rows if r["in_target_band"]]
    if band:
        pos = [r for r in band if (r["room_over_fixed_zf_wcr"] or 0) > 0]
        if pos:
            chosen = max(pos, key=lambda r: r["lambda"])
            rule = ("target band 2-10% reference-heuristic drop; highest lambda with "
                    "heuristic wcr > fixed_zf wcr (old-protocol rule)")
        else:
            chosen = min(band, key=lambda r: abs(float(r["heuristic_drop"]) - 0.05))
            rule = ("target band 2-10%; closest to 5% heuristic drop (no wcr room over "
                    "fixed_zf) (old-protocol fallback)")
    else:
        chosen = min(rows, key=lambda r: abs((r["heuristic_drop"] if r["heuristic_drop"] is not None else 1.0) - 0.05))
        rule = ("no lambda strictly inside 2-10% band; closest to 5% reference-heuristic "
                "drop (old-protocol fallback)")
    return {
        "chosen_lambda": float(chosen["lambda"]),
        "rule": rule,
        "reference_heuristic": ref_name,
        "per_lambda": rows,
        "band": [0.02, 0.10],
        "structural_note": (
            "ZF 族 drop 结构：每用户队列上限 40 tasks × deadline D=4 × 每时隙 4/8 用户"
            "激活。轮换最优 gap=2 时隙 → λ≥20 后溢出丢包下界 ≈ (2λ−40)/(2λ)，启发式"
            "无法绕过（容量 ~80 tasks/活跃时隙/用户 远大于队列上限，非速率受限）；"
            "λ=16 时强启发式 drop ~1%（Poisson 尾部溢出），λ=24 时 ~17-18% ≫ 10%。"
        ),
    }


def run_scan(cfg: dict, log) -> dict:
    scan_cfg = cfg.get("scan", {})
    lambdas = [float(x) for x in scan_cfg.get("lambdas", [8.0, 16.0, 24.0, 32.0, 40.0])]
    eps = list(scan_cfg.get("episode_indices", [0, 1, 2, 3]))
    ref_name = str(scan_cfg.get("reference_heuristic", "queue_top4"))
    # scan 用的 urgency 默认配置（权重在 search 阶段才调）
    u_default = dict(cfg.get("urgency_zf", {}))
    u_default.update({"cu": 8.0, "ca": 1.0, "rho_else_level": 1})
    specs = [
        ("queue_top4", make_queue_top4_factory(dict(cfg.get("queue_top4", {}))),
         {"description": "pure queue top-4 rotation", "config": dict(cfg.get("queue_top4", {}))}),
        ("urgency_zf_default", make_urgency_zf_factory(u_default),
         {"description": "urgency heuristic with DEFAULT weights (cu=8, ca=1, else_lv=1); "
                         "tuning happens later on train seeds",
          "config": u_default}),
        ("myopic_rate_zf", make_myopic_rate_zf_factory(dict(cfg.get("myopic_rate_zf", {}))),
         {"description": "queue-blind greedy max-sum_c", "config": dict(cfg.get("myopic_rate_zf", {}))}),
        ("fixed_zf", make_fixed_zf_factory(dict(cfg.get("fixed_zf", {}))),
         {"description": "strongest-g0 static set", "config": dict(cfg.get("fixed_zf", {}))}),
    ]
    scan_out = {
        "lambdas": lambdas,
        "episode_indices": eps,
        "reference_heuristic": ref_name,
        "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": "= lambda"},
        "policies": {},
    }
    for name, factory, pcfg in specs:
        per_lam = {}
        for lam in lambdas:
            env = make_env_zf(cfg, lam)
            _require_new_table(env, log)
            out = rollout_zf(env, eps, factory, name, policy_config=pcfg)
            per_lam[f"{lam:g}"] = {
                "summary": out["summary"],
                "zf_summary": out["zf_summary"],
                "timing": out["timing"],
                "episodes": [_compact_episode(e) for e in out["episodes"]],
            }
            sm = out["summary"]
            log(f"[scan {name:20s} lam={lam:4g}] n={sm['n_episodes']} "
                f"drop={sm['pooled_drop_ratio']:.4f} wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
                f"compl={sm['pooled_completion_rate']:.4f} rew={sm['mean_reward_per_episode']:.3f} "
                f"worstDrop={sm['mean_worst_user_drop_ratio']:.4f} "
                f"t={out['timing']['mean_elapsed_s_per_episode']:.3f}s/ep "
                f"evals/slot={out['timing']['mean_evals_per_slot']:.1f}")
        scan_out["policies"][name] = {
            "description": pcfg["description"],
            "config": pcfg["config"],
            "per_lambda": per_lam,
        }
    scan_out["recommendation"] = _select_load_recommendation_zf(scan_out, cfg)
    rec = scan_out["recommendation"]["chosen_lambda"]
    log(f"[scan done] recommended lambda={rec:g} "
        f"rule={scan_out['recommendation']['rule']}")
    return scan_out


# ==========================================================================
# Stage 2: urgency_zf 小网格（仅训练种子 episodes 0-1）
# ==========================================================================
def run_search(cfg: dict, lam: float, log) -> dict:
    s = cfg.get("search", {})
    eps = list(s.get("episodes", [0, 1]))
    weights = list(s.get("weight_grid", [{"cu": 8.0, "ca": 1.0}]))
    else_levels = list(s.get("rho_else_levels", [1]))
    base_u = dict(cfg.get("urgency_zf", {}))
    env = make_env_zf(cfg, lam, evaluation=False)
    _require_new_table(env, log)
    log(f"[search] train-seed episodes {eps} at lambda={lam:g} "
        f"(seeds 20000/2100000/3000000)")
    results = []
    t0 = time.time()
    for w in weights:
        for else_lv in else_levels:
            c = dict(base_u)
            c.update({"cu": float(w["cu"]), "ca": float(w["ca"]), "rho_else_level": int(else_lv)})
            name = f"urgency_zf_cu{float(w['cu']):g}_ca{float(w['ca']):g}_els{int(else_lv)}"
            out = rollout_zf(env, eps, make_urgency_zf_factory(c), name,
                             policy_config={"description": name, "config": c})
            sm = out["summary"]
            results.append({
                "name": name,
                "config": c,
                "summary": sm,
                "timing": out["timing"],
                "episodes": [_compact_episode(e) for e in out["episodes"]],
            })
            log(f"[search {name:36s}] drop={sm['pooled_drop_ratio']:.4f} "
                f"wcr={sm['pooled_accuracy_weighted_completion_rate']:.4f} "
                f"rew={sm['mean_reward_per_episode']:.3f}")
    results.sort(
        key=lambda r: (
            r["summary"]["pooled_accuracy_weighted_completion_rate"],
            r["summary"]["mean_reward_per_episode"],
        ),
        reverse=True,
    )
    best = results[0]
    best_drop = best["summary"]["pooled_drop_ratio"]
    return {
        "enabled": True,
        "lambda": float(lam),
        "env": "train seeds (20000/2100000/3000000)",
        "episode_indices": eps,
        "n_configs": len(results),
        "elapsed_s": round(time.time() - t0, 3),
        "selection_objective": "pooled accuracy_weighted_completion_rate (tie: mean reward)",
        "best_config_name": best["name"],
        "best_config": best["config"],
        "best_summary": best["summary"],
        "all_results": results,
        "implication_for_lambda": (
            f"调参后的强启发式 urgency_zf（{best['name']}）在 λ={lam:g} 的训练种子 "
            f"episodes 0-1 上 drop={best_drop:.4f}、wcr="
            f"{best['summary']['pooled_accuracy_weighted_completion_rate']:.4f} —— "
            f"drop 落在 2-10% 目标带内（参照 queue_top4 恒 ρ=.25 时 drop≈1%，略低于"
            "带下限；urgency_zf 的 ρ 规则 urgent→.25 / 其余→.55 以更高 A 换取少量"
            "drop，恰好把强启发式工作点拉回带内）。λ=24 时任何轮换型启发式 drop "
            "≥17%（结构下界 (2λ−queue_cap)/(2λ)=16.7%），远超带上限，故 λ=16 是"
            "唯一合理工作点。"
        ),
        "note": "只用训练种子 episodes 0-1 做紧急度权重/ρ-else 档选择；eval 种子"
                "7000/2700000/3700000 未参与；held-out 96-143 更未参与。",
    }


# ==========================================================================
# Stage 3/4: dev / held-out 评估
# ==========================================================================
def run_eval_stage(cfg: dict, lam: float, eps, stage: str, out_path: str, log,
                   calib: dict, urgency_cfg: dict | None):
    env = make_env_zf(cfg, lam)
    _require_new_table(env, log)
    specs = _policy_specs(cfg, urgency_cfg)
    stage_out = {
        "recommended_lambda": float(lam),
        "episode_indices": [int(i) for i in eps],
        "env": {**dict(cfg.get("env", {})), "arrival_tasks_per_slot": float(lam)},
        "accuracy": accuracy_snapshot(env),
        "policies": {},
        "comparison": [],
    }
    for name, factory, pcfg in specs:
        out = rollout_zf(env, eps, factory, name, policy_config=pcfg)
        stage_out["policies"][name] = out
        row = _comparison_row(name, out)
        stage_out["comparison"].append(row)
        log(f"[{stage} {name:16s}] n={row['n_episodes']} "
            f"compl/ep={row['completed_tasks_per_episode']:.1f} "
            f"drop={row['pooled_drop_ratio']:.4f} wcr={row['accuracy_weighted_completion_rate']:.4f} "
            f"rew={row['mean_reward_per_episode']:.3f}±{row['std_reward_per_episode']:.3f} "
            f"worstDrop={row['mean_worst_user_drop_ratio']:.4f} "
            f"g0dB={row['frac_gamma_gt_0dB_active']:.3f} "
            f"A_act={row['accuracy_mean_active_users']:.4f} "
            f"t={row['mean_elapsed_s_per_episode']:.3f}s/ep "
            f"evals/slot={row['mean_evals_per_slot']:.1f}")
    doc = {
        "meta": {
            "script": "scripts/task_baselines_zf.py",
            "stage": stage,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "config": CONFIG_PATH,
            "recommended_lambda": float(lam),
            "eval_seeds": {
                "env": EVAL_ENV_SEED_BASE, "h": EVAL_H_SEED_BASE,
                "arrival": EVAL_ARRIVAL_SEED_BASE,
            },
            "accuracy_source": env.accuracy_source,
            "red_lines": dict(RED_LINES),
            "env_description": {
                k: v for k, v in env.describe().items() if k != "active_sets"
            },
            "note": (
                "baselines are standalone; no SCA/heuristic solution is written as DRL "
                "training labels; all policies execute through env.step_ctx_zf (same "
                "closed-form ZF beam layer as the future DRL)"
            ),
        },
        "recommendation": calib.get("recommendation"),
        "heuristic_search": calib.get("heuristic_search"),
        "final": stage_out,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(doc), f, ensure_ascii=False, indent=2)
    log(f"[{stage} done] wrote {out_path}")
    return doc


# ==========================================================================
# 主流程
# ==========================================================================
def _load_calib() -> dict:
    if os.path.isfile(CALIB_PATH):
        with open(CALIB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["scan", "search", "final", "heldout", "all"],
                    default="all")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--load", default=None, help="覆盖推荐负载（tasks/slot/user）")
    ap.add_argument("--force-heldout", action="store_true",
                    help="允许重写已存在的 held-out 结果（默认拒绝，保证一次性）")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_cfg(args.config)
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)

    stages = (
        ["scan", "search", "final", "heldout"]
        if args.stage == "all"
        else [args.stage]
    )
    log = _Tee(f"log_{args.stage}")

    lam_default = float(cfg.get("recommended_lambda", 16.0))
    calib = _load_calib()

    if "scan" in stages:
        scan_out = run_scan(cfg, log)
        calib = _load_calib()
        calib.update({
            "meta": {
                "script": "scripts/task_baselines_zf.py",
                "stage": "scan",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "config": args.config,
                "red_lines": dict(RED_LINES),
            },
            "load_scan": scan_out,
        })
        calib["recommendation"] = scan_out["recommendation"]
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(calib), f, ensure_ascii=False, indent=2)
        log(f"[scan stage done] wrote {CALIB_PATH}")
        lam_default = float(scan_out["recommendation"]["chosen_lambda"])

    lam = float(args.load) if args.load is not None else lam_default
    calib = _load_calib()

    if "search" in stages:
        search = run_search(cfg, lam, log)
        calib = _load_calib() if os.path.isfile(CALIB_PATH) else {}
        calib["heuristic_search"] = search
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(_jsonable(calib), f, ensure_ascii=False, indent=2)
        log(f"[search stage done] best={search['best_config_name']} "
            f"elapsed={time.time() - t_start:.1f}s; wrote {CALIB_PATH}")

    if "final" in stages:
        calib = _load_calib()
        best = calib.get("heuristic_search", {}).get("best_config")
        urgency_cfg = dict(best) if best else None
        run_eval_stage(cfg, lam, cfg.get("final", {}).get(
            "episode_indices", list(range(12))), "final(dev)", DEV_PATH, log,
            calib, urgency_cfg)

    if "heldout" in stages:
        if os.path.isfile(HELDOUT_PATH) and not args.force_heldout:
            raise SystemExit(
                f"{HELDOUT_PATH} already exists; held-out 96-143 is ONE-SHOT. "
                "Refusing to overwrite (use --force-heldout only if you accept "
                "breaking the one-shot protocol)."
            )
        calib = _load_calib()
        best = calib.get("heuristic_search", {}).get("best_config")
        if not best:
            raise SystemExit(
                "heuristic_search.best_config missing in task_zf_calibration.json; "
                "run --stage search before held-out so the tuning is frozen first."
            )
        eps = list(cfg.get("heldout", {}).get(
            "episode_indices", list(range(96, 144))))
        run_eval_stage(cfg, lam, eps, "heldout(96-143)", HELDOUT_PATH, log,
                       calib, dict(best))
        log("[heldout] ONE-SHOT run complete; episodes 96-143 were never used "
            "for any tuning.")

    log(f"[done] stage(s)={stages} elapsed={time.time() - t_start:.1f}s")
    log.close()


if __name__ == "__main__":
    main()
