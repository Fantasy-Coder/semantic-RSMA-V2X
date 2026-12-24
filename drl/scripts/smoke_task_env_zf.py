# -*- coding: utf-8 -*-
"""smoke_task_env_zf.py —— ZF 活跃集动作族环境冒烟测试。

运行：
    cd project-main/drl
    ..\\envs\\rsma_sem\\python.exe scripts\\smoke_task_env_zf.py

只做固定动作/启发式策略评估（不训练 DRL），产出：
    results/task_env_zf_smoke.json
检查：
 1. 零干扰检验：随机 20 个信道 × 随机活跃集，活跃集内
    |h_j^H w_k|^2 / |h_k^H w_k|^2 < 1e-6（j≠k）；
 2. 容量对照：eval seeds 3000-3002，ZF 族（最强 g0 4 用户、ρ=0.25、
    p_c∈{0.2,0.5,0.8} 网格最优）sum_c_mbps vs MRT/RZF 族同网格
    （复用 hdrl.common.build_W；p_c×mix，beta=alpha=uniform）；
 3. γ 分布：默认负载 episodes，活跃用户 γ>0dB/>5dB 占比与 A 均值
    对照 MRT/RZF（同 ρ 档）——本次升级的机理核心；
 4. 守恒与奖励复算：arrived=completed+dropped+pending，奖励从 info 行
    复算误差 <1e-9；
 5. 确定性与种子复现：同 seed 两次运行逐位一致；
 6. API 检查：set_idx 越界报错、ρ 整数/连续等价、p_c clip、
    waterfill=False 均匀分配、旧 MRT/RZF 接口禁用；
 7. 速度：ZF 闭式构造 <5ms/步（不含评估器），单 episode 20 步 <0.15s。
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from itertools import combinations

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import (  # noqa: E402
    CellSpec,
    build_W,
    eval_channel,
    evaluate,
    semantic_solver,
    unit_directions,
)
from hdrl.env import lower_transform  # noqa: E402
from hdrl.semantic_accuracy import RHO_LEVELS  # noqa: E402
from hdrl.task_env import (  # noqa: E402
    TaskDynamicConfig,
    TaskDynamicEnv,
    evaluate_fixed_action,
    summarize_episodes,
)
from hdrl.task_env_zf import (  # noqa: E402
    PC_MAX,
    PC_MIN,
    TaskZFConfig,
    TaskZFEnv,
    ZFConfig,
    build_zf_beams,
    collect_episode_zf,
    strongest_g0_set,
)

OUT_PATH = os.path.join(_DRL, "results", "task_env_zf_smoke.json")

CAP_SEEDS = [3000, 3001, 3002]
CAP_P_GRID = [0.2, 0.5, 0.8]
CAP_MIX_GRID = [0.0, 0.5, 1.0]
GAMMA_LEVELS = [0, 3]
GAMMA_EPISODES = [0, 1]
ZF_POLICY_P_C = 0.2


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


def _compact(res: dict) -> dict:
    out = {k: v for k, v in res.items() if k != "rows"}
    out.pop("accuracy_meta", None)
    return out


def _check(checks: list, name: str, cond: bool, detail=""):
    ok = bool(cond)
    checks.append({"name": name, "passed": ok, "detail": str(detail)})
    if not ok:
        raise AssertionError(f"CHECK FAILED: {name} :: {detail}")
    return ok


def _zf_policy(ctx, level, p_c: float = ZF_POLICY_P_C):
    """启发式 ZF 策略：每时隙取最强 g0 的 4 用户为活跃集。

    level 为 int（档位索引）或 float（连续 rho，自动取整档）→ 保持 dtype，
    与 task_env 的 rho 动作约定一致。
    """
    S = strongest_g0_set(ctx["g0"], 4)
    return {"set_idx": S, "rho": np.full(8, level), "p_c": p_c}


def _queue_top4_set(ctx, size: int = 4):
    """启发式：取当前队列最长的 4 个用户为活跃集（覆盖型集合轮换）。"""
    q = np.array([sum(int(x[1]) for x in dq) for dq in ctx["queues"]])
    order = np.argsort(-q, kind="stable")
    return tuple(int(k) for k in sorted(order[:size]))


def _zf_queue_policy(ctx, level, p_c: float = ZF_POLICY_P_C):
    return {"set_idx": _queue_top4_set(ctx), "rho": np.full(8, level), "p_c": p_c}


def _run_zf_episodes(env, level, episodes, p_c=ZF_POLICY_P_C, policy=None):
    pol = policy or (lambda c: _zf_policy(c, level, p_c))
    results = []
    for i in episodes:
        ctx = env.make_episode(i)
        results.append(collect_episode_zf(env, ctx, pol))
    return results, summarize_episodes(results)


def main():
    t0 = time.time()
    checks: list[dict] = []
    spec = CellSpec(kappa=0.0)
    dyn = TaskZFConfig()  # 默认：T=20, slot=5ms, S_sem=.025 Mbit, D=4, 14 Mbps/user
    env = TaskZFEnv.for_evaluation(spec=spec, dyn=dyn)
    K, M = env.K, env.M
    rho025 = np.full(K, 0.25)

    # ---------------- 0. 环境描述 / 活跃集表 ----------------
    desc = env.describe()
    _check(checks, "env_type", desc["env_type"] == "TaskZFEnv", desc["env_type"])
    _check(checks, "dims", (desc["K"], desc["M"], desc["state_dim"]) == (8, 4, 77),
           f"K={desc['K']} M={desc['M']} state_dim={desc['state_dim']}")
    _check(checks, "n_active_sets_70", desc["n_active_sets"] == 70, desc["n_active_sets"])
    _check(checks, "active_set_size_eq_M", desc["active_set_size"] == M == 4, desc["active_set_size"])
    _check(checks, "waterfill_default_true", desc["waterfill"] is True, desc["waterfill"])
    _check(checks, "p_c_range", desc["p_c_range"] == [PC_MIN, PC_MAX], desc["p_c_range"])
    _check(checks, "config_nested_zf",
           desc["config"]["zf"] == {"active_set_size": 4, "waterfill": True},
           desc["config"].get("zf"))
    _check(checks, "active_sets_table",
           env.ACTIVE_SETS == [tuple(c) for c in combinations(range(K), M)],
           f"first={env.ACTIVE_SETS[0]} last={env.ACTIVE_SETS[-1]} n={len(env.ACTIVE_SETS)}")
    _check(checks, "active_sets_order",
           env.ACTIVE_SETS[0] == (0, 1, 2, 3) and env.ACTIVE_SETS[-1] == (4, 5, 6, 7),
           f"{env.ACTIVE_SETS[0]} .. {env.ACTIVE_SETS[-1]}")
    roundtrip_ok = all(env.set_index(env.ACTIVE_SETS[i]) == i for i in range(env.n_active_sets))
    _check(checks, "set_index_roundtrip_70", roundtrip_ok, "all 70 sets map to their index")
    _check(checks, "set_index_sorts_input", env.set_index((3, 1, 2, 0)) == 0, env.set_index((3, 1, 2, 0)))
    _check(checks, "set_index_last", env.set_index((4, 5, 6, 7)) == 69, "")
    _check(checks, "set_of_roundtrip", all(env.set_of(i) == env.ACTIVE_SETS[i] for i in (0, 35, 69)), "")

    # 非法集合 / 索引
    def _raises(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        except Exception:
            return False
        return False

    _check(checks, "set_index_dup_raises", _raises(lambda: env.set_index((0, 0, 1, 2))), "(0,0,1,2)")
    _check(checks, "set_index_size_raises", _raises(lambda: env.set_index((0, 1, 2))), "len 3")
    _check(checks, "set_index_range_raises", _raises(lambda: env.set_index((0, 1, 2, 8))), "user 8")
    _check(checks, "set_idx_oob_raises", _raises(lambda: env._resolve_set_idx(70)), "70 out of 0..69")
    _check(checks, "set_idx_negative_raises", _raises(lambda: env._resolve_set_idx(-1)), "-1")
    _check(checks, "set_idx_fractional_raises", _raises(lambda: env._resolve_set_idx(3.5)), "3.5")
    _check(checks, "active_size_must_eq_M",
           _raises(lambda: TaskZFEnv(spec=CellSpec(kappa=0.0, M=3), dyn=TaskZFConfig())),
           "M=3 vs active_set_size=4")
    _check(checks, "zf_size_must_eq_M",
           _raises(lambda: TaskZFEnv(spec=spec, dyn=TaskZFConfig(zf=ZFConfig(active_set_size=3)))),
           "zf.active_set_size=3 with M=4")
    # 普通 TaskDynamicConfig 包装
    env_wrap = TaskZFEnv.for_evaluation(spec=spec, dyn=TaskDynamicConfig(arrival_mean_mbps=14.0))
    _check(checks, "plain_config_wrapped",
           isinstance(env_wrap.dyn, TaskZFConfig) and env_wrap.dyn.zf.waterfill is True
           and abs(env_wrap.dyn.arrival_mean_mbps - 14.0) < 1e-12, type(env_wrap.dyn).__name__)

    # ---------------- 1. 零干扰检验（20 信道 × 随机集合）----------------
    rng = np.random.default_rng(20261224)
    Pcomp0 = semantic_solver.pcomp_b(env.p, rho025, float(spec.kappa), float(spec.rho_c))
    Ptx0 = max(float(env.p.P_max) - float(Pcomp0), 1e-9)
    trials = []
    worst_ratio = 0.0
    worst_power_rel = 0.0
    for i in range(20):
        sd = CAP_SEEDS[0] + i
        g0, h, _ = eval_channel(sd, spec)
        mrt, _ = unit_directions(h)
        S = env.ACTIVE_SETS[int(rng.integers(env.n_active_sets))]
        W, ex = build_zf_beams(h, g0, mrt, S, 0.3, Ptx0, waterfill=True)
        assert W.shape == (K + 1, M)
        A_S = h[list(S)].conj() @ ex["zf_dirs"].T
        P = np.abs(A_S) ** 2
        ratio = P / np.maximum(np.diag(P)[:, None], 1e-300)
        np.fill_diagonal(ratio, 0.0)
        max_ratio = float(ratio.max())
        psum = float(np.sum(np.abs(W) ** 2))
        power_rel = abs(psum - Ptx0) / Ptx0
        inactive_zero = all(
            float(np.sum(np.abs(W[1 + k]))) == 0.0 for k in range(K) if k not in S
        )
        wf_sum = float(np.sum(ex["waterfill_powers"]))
        wf_rel = abs(wf_sum - 0.7 * Ptx0) / max(0.7 * Ptx0, 1e-30)
        trials.append({
            "seed": sd, "set": list(S), "max_cross_ratio": max_ratio,
            "power_sum_rel_err": power_rel, "waterfill_sum_rel_err": wf_rel,
            "gains": np.round(ex["zf_gains"], 1).tolist(),
            "inactive_rows_zero": inactive_zero,
        })
        worst_ratio = max(worst_ratio, max_ratio)
        worst_power_rel = max(worst_power_rel, power_rel, wf_rel)
        if not inactive_zero:
            _check(checks, f"zf_inactive_rows_zero_seed{sd}", False, "inactive rows nonzero")
    _check(checks, "zf_zero_interference_20trials", worst_ratio < 1e-6, f"max ratio {worst_ratio:.3e}")
    _check(checks, "zf_power_identity", worst_power_rel < 1e-9, f"max rel err {worst_power_rel:.3e}")
    print(f"[zero-interference] 20 trials, max cross ratio={worst_ratio:.3e}, "
          f"power/waterfill identity rel err={worst_power_rel:.3e}")

    # ---------------- 2. 容量对照（eval seeds 3000-3002）----------------
    cap_rows = []
    zf_best_list, mr_best_list = [], []
    for sd in CAP_SEEDS:
        g0, h, _ = eval_channel(sd, spec)
        mrt, rzf = unit_directions(h)
        Pcomp = semantic_solver.pcomp_b(env.p, rho025, float(spec.kappa), float(spec.rho_c))
        Ptx = max(float(env.p.P_max) - float(Pcomp), 1e-9)
        S = strongest_g0_set(g0, M)
        zf_grid = []
        for pc in CAP_P_GRID:
            W, _ = build_zf_beams(h, g0, mrt, S, pc, Ptx, waterfill=True)
            evz = evaluate(h, W, rho025, env.p, spec)
            zf_grid.append({"p_c": pc, "sum_c_mbps": float(evz["sum_c_mbps"]),
                            "feasible": bool(evz["feasible"])})
        mr_grid = []
        for pc in CAP_P_GRID:
            for mix in CAP_MIX_GRID:
                Wm = build_W(mrt, rzf, pc, np.full(K, 1.0 / K), np.full(K, 1.0 / K),
                             np.full(K, mix), Ptx, residual=None, residual_scale=0.0)
                evm = evaluate(h, Wm, rho025, env.p, spec)
                mr_grid.append({"p_c": pc, "mix": mix, "sum_c_mbps": float(evm["sum_c_mbps"]),
                                "feasible": bool(evm["feasible"])})
        zf_best = max(zf_grid, key=lambda x: x["sum_c_mbps"])
        mr_best = max(mr_grid, key=lambda x: x["sum_c_mbps"])
        zf_best_list.append(zf_best["sum_c_mbps"])
        mr_best_list.append(mr_best["sum_c_mbps"])
        cap_rows.append({
            "seed": sd, "strongest_g0_set": list(S), "Ptx_w": Ptx,
            "zf_grid": zf_grid, "zf_best": zf_best,
            "mrtrz_grid": mr_grid, "mrtrz_best": mr_best,
        })
        print(f"[capacity seed {sd}] ZF best={zf_best['sum_c_mbps']:.1f} Mbps "
              f"(p_c={zf_best['p_c']}) vs MRT/RZF best={mr_best['sum_c_mbps']:.1f} Mbps "
              f"(p_c={mr_best['p_c']}, mix={mr_best['mix']})")
    zf_mean = float(np.mean(zf_best_list))
    mr_mean = float(np.mean(mr_best_list))
    cap_ratio = zf_mean / mr_mean
    _check(checks, "capacity_zf_gt_mrtrz", zf_mean > mr_mean, f"{zf_mean:.1f} vs {mr_mean:.1f}")
    _check(checks, "capacity_zf_at_least_2x", cap_ratio > 2.0, f"ratio {cap_ratio:.2f}x")
    print(f"[capacity] mean ZF={zf_mean:.1f} vs MRT/RZF={mr_mean:.1f} Mbps, ratio {cap_ratio:.2f}x")

    # ---------------- 3. γ 分布与 A 均值对照（机理核心）----------------
    env_mr = TaskDynamicEnv.for_evaluation(dyn=TaskDynamicConfig())
    u_raw_zero = np.zeros(env_mr.lower_dim, dtype=float)
    gamma_rows = []
    for lv in GAMMA_LEVELS:
        res_zf, summ_zf = _run_zf_episodes(env, lv, GAMMA_EPISODES)
        rows_zf = [r for res in res_zf for r in res["rows"]]
        g_act = np.concatenate([r["gamma_active_db"] for r in rows_zf])
        acc_act = np.concatenate([r["accuracy_vec"][list(r["active_set"])] for r in rows_zf])
        zf_stats = {
            "frac_gamma_gt_0dB_active": float(np.mean(g_act > 0.0)),
            "frac_gamma_gt_5dB_active": float(np.mean(g_act > 5.0)),
            "frac_gamma_gt_20dB_active": float(np.mean(g_act > 20.0)),
            "gamma_active_db_mean": float(np.mean(g_act)),
            "A_mean_active": float(np.mean(acc_act)),
            "A_mean_all_users": float(np.mean([r["accuracy_mean"] for r in rows_zf])),
            "wcr": summ_zf["pooled_accuracy_weighted_completion_rate"],
            "completion_rate": summ_zf["pooled_completion_rate"],
            "completed_tasks": summ_zf["total_completed_tasks"],
            "dropped_tasks": summ_zf["total_dropped_tasks"],
            "arrived_tasks": summ_zf["total_arrived_tasks"],
            "user_completed": [int(x) for x in np.sum([r["user_completed_tasks"] for r in res_zf], axis=0)],
        }
        res_mr, summ_mr = evaluate_fixed_action(
            env_mr, np.full(K, lv, dtype=np.int64), u_raw=u_raw_zero,
            indices=GAMMA_EPISODES, keep_rows=True)
        rows_mr = [r for res in res_mr for r in res["rows"]]
        g_mr = np.concatenate([r["gamma_private_db"] for r in rows_mr])
        # MRT/RZF 每行最强的 4 个用户（对该族最有利的 4 用户口径）
        g_mr_top4 = np.concatenate([np.sort(r["gamma_private_db"])[-4:] for r in rows_mr])
        mr_stats = {
            "frac_gamma_gt_0dB_all": float(np.mean(g_mr > 0.0)),
            "frac_gamma_gt_5dB_all": float(np.mean(g_mr > 5.0)),
            "frac_gamma_gt_0dB_top4_by_gamma": float(np.mean(g_mr_top4 > 0.0)),
            "gamma_db_mean_all": float(np.mean(g_mr)),
            "A_mean_all_users": float(np.mean([r["accuracy_mean"] for r in rows_mr])),
            "wcr": summ_mr["pooled_accuracy_weighted_completion_rate"],
            "completion_rate": summ_mr["pooled_completion_rate"],
            "completed_tasks": summ_mr["total_completed_tasks"],
            "dropped_tasks": summ_mr["total_dropped_tasks"],
            "arrived_tasks": summ_mr["total_arrived_tasks"],
        }
        gamma_rows.append({
            "rho_level": lv, "rho": float(RHO_LEVELS[lv]), "episodes": GAMMA_EPISODES,
            "zf_strongest_set_policy": zf_stats, "mrtrz_fixed_action": mr_stats,
            "zf_episodes": [_compact(r) for r in res_zf],
            "mrtrz_episodes": [_compact(r) for r in res_mr],
        })
        print(f"[gamma lv{lv} rho={RHO_LEVELS[lv]:.2f}] ZF(active): >0dB={zf_stats['frac_gamma_gt_0dB_active']:.3f} "
              f">5dB={zf_stats['frac_gamma_gt_5dB_active']:.3f} >20dB={zf_stats['frac_gamma_gt_20dB_active']:.3f} "
              f"A={zf_stats['A_mean_active']:.4f} | MRT/RZF(all): >0dB={mr_stats['frac_gamma_gt_0dB_all']:.3f} "
              f">5dB={mr_stats['frac_gamma_gt_5dB_all']:.3f} A={mr_stats['A_mean_all_users']:.4f} | "
              f"wcr ZF={zf_stats['wcr']:.4f} vs MRT/RZF={mr_stats['wcr']:.4f}")
        _check(checks, f"gamma_lift_lv{lv}",
               zf_stats["frac_gamma_gt_0dB_active"] > mr_stats["frac_gamma_gt_0dB_all"] + 0.3,
               f"ZF {zf_stats['frac_gamma_gt_0dB_active']:.3f} vs MRT/RZF {mr_stats['frac_gamma_gt_0dB_all']:.3f}")
        _check(checks, f"A_lift_lv{lv}",
               zf_stats["A_mean_active"] > mr_stats["A_mean_all_users"] + 0.05,
               f"ZF {zf_stats['A_mean_active']:.4f} vs MRT/RZF {mr_stats['A_mean_all_users']:.4f}")

        # ---- 集合轮换启发式（覆盖型）：每时隙服务队列最长的 4 用户 ----
        res_q, summ_q = _run_zf_episodes(env, lv, GAMMA_EPISODES,
                                          policy=lambda c: _zf_queue_policy(c, lv))
        rows_q = [r for res in res_q for r in res["rows"]]
        g_q = np.concatenate([r["gamma_active_db"] for r in rows_q])
        acc_q = np.concatenate([r["accuracy_vec"][list(r["active_set"])] for r in rows_q])
        q_stats = {
            "frac_gamma_gt_0dB_active": float(np.mean(g_q > 0.0)),
            "frac_gamma_gt_5dB_active": float(np.mean(g_q > 5.0)),
            "A_mean_active": float(np.mean(acc_q)),
            "wcr": summ_q["pooled_accuracy_weighted_completion_rate"],
            "completion_rate": summ_q["pooled_completion_rate"],
            "drop_ratio": summ_q["pooled_drop_ratio"],
            "mean_worst_user_drop_ratio": summ_q["mean_worst_user_drop_ratio"],
            "mean_reward_per_episode": summ_q["mean_reward_per_episode"],
        }
        gamma_rows[-1]["zf_queue_top4_policy"] = q_stats
        gamma_rows[-1]["zf_queue_top4_episodes"] = [_compact(r) for r in res_q]
        print(f"[gamma lv{lv} queue-top4] ZF: >0dB={q_stats['frac_gamma_gt_0dB_active']:.3f} "
              f"A={q_stats['A_mean_active']:.4f} wcr={q_stats['wcr']:.4f} comp={q_stats['completion_rate']:.4f} "
              f"drop={q_stats['drop_ratio']:.4f} worst_user_drop={q_stats['mean_worst_user_drop_ratio']:.4f} "
              f"reward={q_stats['mean_reward_per_episode']:.3f}")
        _check(checks, f"queue_aware_wcr_beats_mrtrz_lv{lv}",
               q_stats["wcr"] > mr_stats["wcr"],
               f"ZF queue-top4 wcr {q_stats['wcr']:.4f} vs MRT/RZF {mr_stats['wcr']:.4f}")

    # ---------------- 4. 守恒与奖励复算 ----------------
    res_c, summ_c = _run_zf_episodes(env, 0, [0])
    rr = res_c[0]
    rows = rr["rows"]
    norm = env.reward_norm_tasks
    d = env.dyn
    recomputed = []
    max_row_err = 0.0
    per_row_ok = True
    for row in rows:
        expect = (row["served_weighted"] / norm
                  - d.drop_penalty * row["dropped_tasks"] / norm
                  - d.backlog_penalty * row["queue_total_tasks"] / norm
                  - d.comp_penalty * row["P_comp_w"] / env.p.P_max)
        if row["done"]:
            expect -= d.terminal_backlog_penalty * row["queue_total_tasks"] / norm
        if not row["serve_enabled"]:
            expect -= d.infeasible_penalty
        recomputed.append(expect)
        max_row_err = max(max_row_err, abs(expect - row["reward"]))
        if abs(row["served_weighted"] - float(np.dot(row["served_tasks_vec"], row["accuracy_vec"]))) > 1e-9:
            per_row_ok = False
        if any(row["served_tasks_vec"] > row["service_cap_tasks"] + 1e-9):
            per_row_ok = False
        # ZF info 字段一致性
        if row["set_idx"] != env.set_index(row["active_set"]):
            per_row_ok = False
        if not np.allclose(row["gamma_active_db"], row["gamma_private_db"][list(row["active_set"])], atol=1e-12):
            per_row_ok = False
        if abs(row["frac_gamma_gt_0dB_active"] - float(np.mean(row["gamma_active_db"] > 0.0))) > 1e-12:
            per_row_ok = False
        if abs(row["p_c"] - ZF_POLICY_P_C) > 1e-12:
            per_row_ok = False
        wf_sum = float(np.sum(row["waterfill_powers"]))
        wf_expect = (1.0 - ZF_POLICY_P_C) * (float(env.p.P_max) - row["P_comp_w"])
        if abs(wf_sum - wf_expect) > 1e-9 * max(wf_expect, 1e-30):
            per_row_ok = False
        # 非活跃用户私有波束为 0 → r_p=0
        inactive = [k for k in range(K) if k not in row["active_set"]]
        if any(row["r_p_bps"][k] != 0.0 for k in inactive):
            per_row_ok = False
        if not (row["power_ok"] and row["serve_enabled"]):
            per_row_ok = False
        if abs(row["tx_power_w"] - (float(env.p.P_max) - row["P_comp_w"])) > 1e-9:
            per_row_ok = False
    _check(checks, "conservation_gap_zero", rr["conservation_gap"] == 0, rr["conservation_gap"])
    _check(checks, "reward_recompute_lt_1e-9",
           per_row_ok and max_row_err < 1e-9 and abs(sum(recomputed) - rr["reward"]) < 1e-9,
           f"max row err {max_row_err:.3e}, sum err {abs(sum(recomputed) - rr['reward']):.3e}")
    print(f"[conservation/reward] gap={rr['conservation_gap']}, max row recompute err={max_row_err:.3e}")

    # ---------------- 5. 确定性与种子复现 ----------------
    def _run_ep(e):
        ctx = e.make_episode(0)
        return collect_episode_zf(e, ctx, lambda c: _zf_policy(c, 0))

    r1 = _run_ep(env)
    r2 = _run_ep(env)  # 同一 env 实例重跑
    env_b = TaskZFEnv.for_evaluation(spec=spec, dyn=TaskZFConfig())
    r3 = _run_ep(env_b)  # 新实例同 seed
    bitwise = (
        r1["reward"] == r2["reward"] == r3["reward"]
        and r1["completed_tasks"] == r2["completed_tasks"] == r3["completed_tasks"]
        and r1["arrived_tasks"] == r2["arrived_tasks"] == r3["arrived_tasks"]
        and all(np.array_equal(a["gamma_active_db"], b["gamma_active_db"])
                for a, b in zip(r1["rows"], r3["rows"]))
        and all(np.array_equal(a["waterfill_powers"], b["waterfill_powers"])
                for a, b in zip(r1["rows"], r3["rows"]))
        and all(a["active_set"] == b["active_set"] for a, b in zip(r1["rows"], r3["rows"]))
    )
    _check(checks, "determinism_bitwise", bitwise,
           f"rewards {r1['reward']!r} / {r2['reward']!r} / {r3['reward']!r}")
    print(f"[determinism] episode-0 reward identical across runs: {r1['reward']!r}")

    # ---------------- 6. API 检查 ----------------
    ctx = env.make_episode(0)
    _, info69, _, _ = env.step_ctx_zf(ctx, 69, np.zeros(K, dtype=np.int64), 0.5)
    _check(checks, "set_idx_69_valid",
           info69["set_idx"] == 69 and info69["active_set"] == (4, 5, 6, 7), info69["active_set"])
    _, info_t, _, _ = env.step_ctx_zf(ctx, (3, 1, 2, 0), 0, 0.5)
    _check(checks, "tuple_set_normalized", info_t["set_idx"] == 0 and info_t["active_set"] == (0, 1, 2, 3),
           info_t["active_set"])
    oob_ok = _raises(lambda: env.step_ctx_zf(env.make_episode(0), 70, 0, 0.2))
    _check(checks, "step_oob_raises", oob_ok, "set_idx=70 raises ValueError")
    ctx6 = env.make_episode(1)
    _, info6, _, _ = env.step_ctx_zf(ctx6, 0, np.full(K, 6, dtype=np.int64), 0.2)
    pcomp_lv6 = semantic_solver.pcomp_b(env.p, np.ones(K), float(spec.kappa), float(spec.rho_c))
    _check(checks, "rho_all_users_P_comp",
           abs(info6["P_comp_w"] - pcomp_lv6) < 1e-12
           and abs(info6["P_comp_w"] - 0.6) > 1e-6,
           f"lv6 P_comp={info6['P_comp_w']:.6f} vs lv0 0.6 (p0*8*load(1)={pcomp_lv6:.6f})")
    # p_c clip
    ctxc = env.make_episode(2)
    _, ic_lo, _, _ = env.step_ctx_zf(ctxc, 0, 0, 0.01)
    _, ic_hi, _, _ = env.step_ctx_zf(ctxc, 0, 0, 0.99)
    _, ic_mid, _, _ = env.step_ctx_zf(ctxc, 0, 0, 0.5)
    pcf_ok = (ic_lo["p_c"] == PC_MIN and ic_hi["p_c"] == PC_MAX and ic_mid["p_c"] == 0.5
              and abs(ic_lo["pcf_actual"] - PC_MIN) < 1e-9
              and abs(ic_hi["pcf_actual"] - PC_MAX) < 1e-9)
    _check(checks, "p_c_clipped", pcf_ok,
           f"p_c {ic_lo['p_c']}/{ic_mid['p_c']}/{ic_hi['p_c']}, pcf {ic_lo['pcf_actual']:.4f}/{ic_hi['pcf_actual']:.4f}")
    nan_ok = _raises(lambda: env.step_ctx_zf(env.make_episode(2), 0, 0, float("nan")))
    _check(checks, "p_c_nan_raises", nan_ok, "NaN p_c raises ValueError")
    # rho 整数档 vs 连续等价（整 episode）
    ri, _ = _run_zf_episodes(env, 3, [0])
    rc1, _ = _run_zf_episodes(env, 0.56, [0])
    rc2, _ = _run_zf_episodes(env, 0.54, [0])
    _check(checks, "rho_int_continuous_equivalence",
           ri[0]["reward"] == rc1[0]["reward"] == rc2[0]["reward"]
           and ri[0]["completed_tasks"] == rc1[0]["completed_tasks"],
           f"int lv3 {ri[0]['reward']!r} vs rho .56 {rc1[0]['reward']!r} vs .54 {rc2[0]['reward']!r}")
    # step_ctx_set 显式档位接口
    ctxs = env.make_episode(0)
    _, iss, _, _ = env.step_ctx_set(ctxs, 5, np.full(K, 2, dtype=np.int64), 0.3)
    _, isz, _, _ = env.step_ctx_zf(env.make_episode(0), 5, np.full(K, 0.40, dtype=float), 0.3)
    _check(checks, "step_ctx_set_matches",
           iss["rho_level"].tolist() == np.full(K, 2).tolist()
           and np.array_equal(iss["c_mbps"], isz["c_mbps"])
           and iss["reward"] == isz["reward"],
           f"set-api reward {iss['reward']!r} vs zf-api {isz['reward']!r}")
    # act 便捷接口
    ctxa = env.make_episode(0)
    _, ia, _, _ = env.act(ctxa, {"set_idx": 0, "rho": np.zeros(K, dtype=np.int64), "p_c": 0.2})
    _check(checks, "act_dict_api", ia["set_idx"] == 0 and ia["p_c"] == 0.2 and ia["rho_level"].tolist() == [0] * K, "")
    act_none_ok = _raises(lambda: env.act(env.make_episode(0), "not-a-dict"), TypeError)
    _check(checks, "act_rejects_nondict", act_none_ok, "act(set_action=str) raises TypeError")
    # 旧 MRT/RZF 下层接口禁用
    old_disabled = _raises(lambda: env.step_ctx(env.make_episode(0), 0, 0.2, None, None, None), NotImplementedError) \
        and _raises(lambda: env.step_ctx_levels(env.make_episode(0), 0, 0.2, None, None, None), NotImplementedError)
    _check(checks, "old_mrt_rzf_api_disabled", old_disabled, "step_ctx/step_ctx_levels raise NotImplementedError")
    # waterfill=False 诊断模式：均匀分配
    env_u = TaskZFEnv.for_evaluation(spec=spec, dyn=TaskZFConfig(zf=ZFConfig(waterfill=False)))
    ctxu = env_u.make_episode(0)
    _, iu, _, _ = env_u.step_ctx_zf(ctxu, strongest_g0_set(ctxu["g0"], M), 0, 0.3)
    Ptx_u = float(env.p.P_max) - iu["P_comp_w"]
    uniform_ok = np.allclose(iu["waterfill_powers"], 0.7 * Ptx_u / M, rtol=1e-9)
    _check(checks, "waterfill_false_uniform", uniform_ok,
           np.round(iu["waterfill_powers"], 6).tolist())
    g0u, hu, _ = eval_channel(3000, spec)
    mrtu, _ = unit_directions(hu)
    W_u, ex_u = build_zf_beams(hu, g0u, mrtu, strongest_g0_set(g0u, M), 0.3, Ptx_u, waterfill=False)
    A_u = hu[list(ex_u["active_set"])].conj() @ ex_u["zf_dirs"].T
    P_u = np.abs(A_u) ** 2
    ratio_u = P_u / np.maximum(np.diag(P_u)[:, None], 1e-300)
    np.fill_diagonal(ratio_u, 0.0)
    _check(checks, "waterfill_false_still_zf", float(ratio_u.max()) < 1e-6, f"{ratio_u.max():.3e}")

    # ---------------- 7. 速度 ----------------
    for _ in range(2):  # 预热
        _run_zf_episodes(env, 0, [0])
    ep_times = []
    for i in range(5):
        ts = time.time()
        ctx_t = env.make_episode(i)
        collect_episode_zf(env, ctx_t, lambda c: _zf_policy(c, 0))
        ep_times.append(time.time() - ts)
    g0t, ht, _ = eval_channel(3000, spec)
    mrtt, _ = unit_directions(ht)
    ts = time.time()
    for i in range(200):
        build_zf_beams(ht, g0t, mrtt, env.ACTIVE_SETS[i % env.n_active_sets], 0.3, Ptx0)
    zf_build_ms = (time.time() - ts) / 200.0 * 1000.0
    step_ms = float(np.mean(ep_times)) / float(env.dyn.T) * 1000.0
    # 参照：MRT/RZF 固定动作单步成本（同一评估器）
    ts = time.time()
    for i in range(3):
        ctx_m = env_mr.make_episode(i)
        pc_m, beta_m, alpha_m, mix_m, _ = lower_transform(u_raw_zero, K, M, 0.0)
        done = False
        while not done:
            _, _, ctx_m, done = env_mr.step_ctx(ctx_m, np.zeros(K, dtype=np.int64),
                                                 pc_m, beta_m, alpha_m, mix_m)
    mr_step_ms = (time.time() - ts) / 60.0 * 1000.0
    _check(checks, "speed_zf_build_lt_5ms", zf_build_ms < 5.0, f"{zf_build_ms:.3f} ms/call")
    _check(checks, "speed_episode_lt_0p15s", max(ep_times) < 0.15,
           f"max {max(ep_times):.4f}s, mean {float(np.mean(ep_times)):.4f}s")
    print(f"[speed] zf build {zf_build_ms:.3f} ms/call; ZF step {step_ms:.3f} ms "
          f"(MRT/RZF step {mr_step_ms:.3f} ms); episode max {max(ep_times)*1000:.1f} ms")

    # ---------------- 汇总输出 ----------------
    out = {
        "meta": {
            "script": "scripts/smoke_task_env_zf.py",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": None,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "drl_root": _DRL,
            "seed_convention": {
                "eval_env": 7000, "eval_h": 2700000, "eval_arrival": 3700000,
                "train_env": 20000, "train_h": 2100000, "train_arrival": 3000000,
                "capacity_channels": "hdrl.common.eval_channel(3000+i) (exp_kappa 口径)",
            },
            "spec": {"K": spec.K, "M": spec.M, "eta": spec.eta, "kappa": spec.kappa,
                     "s_bar": spec.s_bar, "rho_c": spec.rho_c, "tag": spec.tag},
            "env_description": env.describe(),
            "accuracy_meta": env.accuracy_meta,
            "accuracy_table": env.accuracy_table.as_dict(),
            "p_note": "容量/γ 评估统一用任务级 p 副本（p.c_min=0，与 TaskDynamicEnv 同口径），评估器零修改",
            "policies": {
                "zf_gamma_policy": f"per-slot strongest-g0-4 active set, rho level (all K users), p_c={ZF_POLICY_P_C}",
                "zf_queue_policy": f"per-slot queue-top-4 active set (coverage rotation), rho level, p_c={ZF_POLICY_P_C}",
                "mrtrz_reference": "TaskDynamicEnv fixed action u_raw=0 → p_c=0.20, beta=alpha=uniform(1/8), mix=0.5",
            },
        },
        "checks": checks,
        "zero_interference": {
            "n_trials": 20,
            "threshold": 1e-6,
            "max_cross_ratio": worst_ratio,
            "max_power_or_waterfill_rel_err": worst_power_rel,
            "trials": trials,
            "note": "活跃集内 |h_j^H w_k|^2/|h_k^H w_k|^2 (j≠k)，来自 inv(h_S.conj()).T 逐行归一后的单位 ZF 方向",
        },
        "capacity_compare": {
            "seeds": CAP_SEEDS, "rho": 0.25, "p_c_grid": CAP_P_GRID, "mix_grid": CAP_MIX_GRID,
            "zf_set": "strongest-g0 4 users", "per_seed": cap_rows,
            "mean_best_sum_c_mbps": {"zf": zf_mean, "mrtrz": mr_mean},
            "ratio_zf_over_mrtrz": cap_ratio,
            "historical_reference": "ZF≈1500+, MRT/RZF≈530 (sanity only, no exact alignment)",
        },
        "gamma_accuracy_compare": {
            "levels": gamma_rows,
            "note": "两个 ZF 启发式（不学习）：strongest-g0-4（静态贪心，展示 γ/A 机理）与 "
                    "queue-top-4（覆盖型轮换，展示 wcr 端到端收益）；对照 MRT/RZF 固定动作。"
                    "机理核心：活跃用户 γ 抬到 0dB 以上 → A 在 γ 维度上涨；静态贪心集合会饿死 "
                    "非活跃用户（覆盖问题，留给 DRL 学集合调度）。",
        },
        "conservation_reward": {
            "episode": _compact(rr),
            "norm_tasks": float(norm),
            "max_row_recompute_err": max_row_err,
            "row_rewards": recomputed,
            "formula": "served_weighted/norm - drop_penalty*dropped_tasks/norm - backlog_penalty*queue_total/norm "
                       "- comp_penalty*P_comp/P_max (- terminal_backlog_penalty*queue_end/norm if done)",
        },
        "determinism": {
            "episode_index": 0,
            "rewards": [r1["reward"], r2["reward"], r3["reward"]],
            "bitwise_identical": bitwise,
            "note": "同一 env 重跑 + 新实例同 seed，reward/任务计数/γ/注水功率逐位一致",
        },
        "api_checks": {
            "set_idx_69": {"set_idx": info69["set_idx"], "active_set": list(info69["active_set"])},
            "tuple_normalized": {"set_idx": info_t["set_idx"], "active_set": list(info_t["active_set"])},
            "p_c_clip": {"low": ic_lo["p_c"], "mid": ic_mid["p_c"], "high": ic_hi["p_c"]},
            "rho_equivalence": {"int_level_3": ri[0]["reward"], "rho_0.56": rc1[0]["reward"],
                                "rho_0.54": rc2[0]["reward"]},
            "step_ctx_set": {"reward": iss["reward"], "rho_level": iss["rho_level"].tolist()},
            "act_dict": {"set_idx": ia["set_idx"], "p_c": ia["p_c"]},
            "waterfill_false": {"powers": iu["waterfill_powers"].tolist(),
                                "max_cross_ratio": float(ratio_u.max())},
            "P_comp_lv6": info6["P_comp_w"],
        },
        "speed": {
            "zf_build_ms_per_call": zf_build_ms,
            "zf_step_ms_mean": step_ms,
            "mrtrz_step_ms_mean": mr_step_ms,
            "episode_wall_s": ep_times,
            "thresholds": {"zf_build_ms": 5.0, "episode_s": 0.15},
            "note": "zf_build_ms 为闭式 ZF 构造（不含评估器）单次耗时；episode 为 20 步全流程 wall time",
        },
    }
    out["meta"]["elapsed_s"] = round(time.time() - t0, 3)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, ensure_ascii=False, indent=2)
    n_pass = sum(1 for c in checks if c["passed"])
    print(f"[done] {n_pass}/{len(checks)} checks passed; wrote {OUT_PATH}; elapsed={out['meta']['elapsed_s']}s")


if __name__ == "__main__":
    main()
