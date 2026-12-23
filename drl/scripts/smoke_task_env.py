# -*- coding: utf-8 -*-
"""smoke_task_env.py —— 任务级离散语义精度动态 URLLC 环境冒烟测试。

运行：
    cd project-main/drl
    ..\\envs\\rsma_sem\\python.exe scripts\\smoke_task_env.py

只做固定动作评估（不训练 DRL），产出：
    results/task_env_smoke.json
检查：维度/动作/精度表加载与回退/插值/不同 rho 档对服务任务数与 A 的影响/
整任务守恒/奖励可复算/截止期丢弃/队尾溢出/warmup 稳态/effective gamma。
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

from hdrl.common import CellSpec  # noqa: E402
from hdrl.env import lower_transform  # noqa: E402
from hdrl.semantic_accuracy import (  # noqa: E402
    DEFAULT_ARCHIVE_TABLE_PATH,
    DEFAULT_NEW_TABLE_PATH,
    RHO_LEVELS,
    SNR_GRID_DB,
    level_to_rho,
    load_accuracy_table,
    rho_to_level,
    snap_rho,
)
from hdrl.task_env import (  # noqa: E402
    EVAL_ARRIVAL_SEED_BASE,
    EVAL_ENV_SEED_BASE,
    EVAL_H_SEED_BASE,
    TaskDynamicConfig,
    TaskDynamicEnv,
    evaluate_fixed_action,
    summarize_episodes,
)

OUT_PATH = os.path.join(_DRL, "results", "task_env_smoke.json")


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


def main():
    t0 = time.time()
    checks: list[dict] = []
    spec = CellSpec(kappa=0.0)
    dyn = TaskDynamicConfig()  # 默认: P=14 Mbps/user, S_sem=.025 Mbit, slot=5ms, D=4, T=20
    env = TaskDynamicEnv.for_evaluation(spec=spec, dyn=dyn)

    # ---------------- 1. 维度 / 配置 / 精度表来源 ----------------
    desc = env.describe()
    _check(checks, "dim_state", desc["state_dim"] == 77, desc["state_dim"])
    _check(checks, "dim_user", desc["user_dim"] == 9, desc["user_dim"])
    _check(checks, "dim_base_user", desc["base_user_dim"] == 3, desc["base_user_dim"])
    _check(checks, "dim_upper", desc["upper_dim"] == 8, desc["upper_dim"])
    _check(checks, "dim_lower_in", desc["lower_in_dim"] == 85, desc["lower_in_dim"])
    _check(checks, "dim_lower", desc["lower_dim"] == 25, desc["lower_dim"])
    _check(checks, "no_residual", env.beam_residual_scale == 0.0 and env.n_res_dims == 0,
           f"beam_residual_scale={env.beam_residual_scale}, n_res_dims={env.n_res_dims}")
    _check(checks, "kappa_zero", float(spec.kappa) == 0.0, spec.kappa)
    _check(checks, "cmin_original_5M", float(env.p_base.c_min) == 5.0e6, env.p_base.c_min)
    _check(checks, "cmin_effective_zero", float(env.p.c_min) == 0.0, env.p.c_min)
    _check(checks, "deadline_buckets_4", env.deadline_buckets == 4, env.deadline_buckets)
    ctx0 = env.make_episode(0)
    _check(checks, "ctx_state_shape", ctx0["state"].shape == (77,), ctx0["state"].shape)
    _check(checks, "lower_obs_shape", env.lower_obs(ctx0, np.full(8, 0.25)).shape == (85,),
           env.lower_obs(ctx0, np.full(8, 0.25)).shape)
    _check(checks, "initial_queue_empty_before_arrivals_logic",
           all(len(dq) <= 1 for dq in ctx0["queues"]),
           "slot-0 arrivals are one bucket per user at most")

    meta = env.accuracy_meta
    _check(checks, "accuracy_source_marked", meta.get("source") in ("new_v2x_domain", "old_archive_fallback"), meta.get("source"))
    _check(checks, "accuracy_fallback_flag_bool", isinstance(meta.get("fallback"), bool), meta.get("fallback"))
    _check(checks, "accuracy_path_exists", os.path.isfile(meta["path"]), meta["path"])
    _check(checks, "accuracy_new_path_recorded", meta["requested_new_path"] == os.path.abspath(DEFAULT_NEW_TABLE_PATH), meta["requested_new_path"])
    _check(checks, "accuracy_archive_path_recorded", meta["archive_path"] == os.path.abspath(DEFAULT_ARCHIVE_TABLE_PATH), meta["archive_path"])
    _check(checks, "accuracy_shape", env.accuracy_table.values.shape == (7, 5), env.accuracy_table.values.shape)
    _check(checks, "accuracy_grid", tuple(env.accuracy_table.rho_levels) == tuple(RHO_LEVELS)
           and tuple(float(x) for x in env.accuracy_table.snr_grid) == tuple(SNR_GRID_DB), "")
    print("[accuracy] source=%s fallback=%s path=%s" % (meta["source"], meta["fallback"], meta["path"]))

    # 模拟"新表已存在"分支：把任一有效表路径作为 path 传入 → 应标记 new_v2x_domain/fallback=False
    sim = load_accuracy_table(path=DEFAULT_ARCHIVE_TABLE_PATH, archive_path=DEFAULT_ARCHIVE_TABLE_PATH, force_reload=True)
    _check(checks, "accuracy_priority_branch_new", sim.source == "new_v2x_domain" and sim.is_fallback is False,
           f"{sim.source}, fallback={sim.is_fallback}")
    # 两个路径都不存在 → 明确报错，不静默
    missing_ok = False
    try:
        load_accuracy_table(path=os.path.join(_DRL, "results", "__no_such_new__.json"),
                            archive_path=os.path.join(_DRL, "results", "__no_such_arc__.json"),
                            force_reload=True)
    except FileNotFoundError:
        missing_ok = True
    _check(checks, "accuracy_missing_raises", missing_ok, "FileNotFoundError raised")
    # 恢复默认缓存（新表若已生成会自动被选中）
    env.reload_accuracy()
    meta = env.accuracy_meta

    # ---------------- 2. 插值 / 裁剪 / 动作 API ----------------
    tab = env.accuracy_table
    v = tab.values
    _check(checks, "interp_exact_grid", np.isclose(tab.accuracy(0.25, 0.0), v[0, 0], atol=1e-12), f"{tab.accuracy(0.25,0.0):.6f}")
    mid = tab.accuracy(0.25, 2.5)
    _check(checks, "interp_linear_snr", np.isclose(mid, 0.5 * (v[0, 0] + v[0, 1]), atol=1e-9), f"{mid:.6f}")
    _check(checks, "interp_clip_low", np.isclose(tab.accuracy(0.25, -12.0), v[0, 0], atol=1e-12), "")
    _check(checks, "interp_clip_high", np.isclose(tab.accuracy(0.25, 40.0), v[0, -1], atol=1e-12), "")
    bil = tab.accuracy(0.35, 0.0)
    exp_bil = 0.5 * (v[1, 0] + v[2, 0])  # 0.30 与 0.40 中间
    _check(checks, "interp_bilinear_rho", np.isclose(bil, exp_bil, atol=1e-9), f"{bil:.6f} vs {exp_bil:.6f}")
    vals_lv = tab.accuracy_levels(np.arange(7), 0.0)
    _check(checks, "accuracy_levels_row", np.allclose(vals_lv, v[:, 0], atol=1e-12), np.round(vals_lv, 4).tolist())

    levels_idx = np.array([0, 1, 2, 3, 4, 5, 6, 0], dtype=np.int64)
    lv_out, rho_out = env.resolve_rho_levels(levels_idx)
    _check(checks, "action_int_index", np.array_equal(lv_out, levels_idx) and np.allclose(rho_out, np.asarray(RHO_LEVELS)[levels_idx]), rho_out.tolist())
    cont = np.array([0.26, 0.30, 0.40, 0.55, 0.56, 0.70, 0.84, 0.85])
    lv_c, rho_c = env.resolve_rho_levels(cont)
    _check(checks, "action_float_snap", lv_c.tolist() == [0, 1, 2, 3, 3, 4, 5, 5] and np.allclose(rho_c, [0.25, 0.30, 0.40, 0.55, 0.55, 0.70, 0.85, 0.85]),
           f"levels={lv_c.tolist()} rho={rho_c.tolist()}")
    _check(checks, "action_scalar_level", np.allclose(env.snap_rho_action(3), 0.55), env.snap_rho_action(3).tolist())
    bad_int = bad_float = False
    try:
        env.resolve_rho_levels(np.full(8, 7, dtype=np.int64))
    except ValueError:
        bad_int = True
    try:
        env.resolve_rho_levels(np.full(8, 0.0))
    except ValueError:
        bad_float = True
    _check(checks, "action_invalid_raises", bad_int and bad_float, "level 7 / rho 0.0 raise ValueError")
    _check(checks, "snap_helpers", np.allclose(snap_rho(np.array([0.26, 0.5, 0.84])), [0.25, 0.55, 0.85])
           and rho_to_level(np.array([0.26, 0.5, 0.84])).tolist() == [0, 3, 5], "")
    _check(checks, "rho_levels_order", list(RHO_LEVELS) == [0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00], RHO_LEVELS)

    # 固定下层动作：u_raw=0 → p_c=.20, beta=alpha=uniform, mix=.5
    p_c, beta, alpha, mix, _ = lower_transform(np.zeros(env.lower_dim), env.K, env.M, 0.0)
    _check(checks, "lower_transform_zero_decoding",
           np.isclose(p_c, 0.20) and np.allclose(beta, 1.0 / 8) and np.allclose(alpha, 1.0 / 8) and np.allclose(mix, 0.5),
           f"p_c={p_c}, beta0={beta[0]}, alpha0={alpha[0]}, mix0={mix[0]}")

    # residual 未开放 / 非 kappa=0 拒绝
    resid_rejected = kappa_rejected = scale_rejected = False
    ctx_r = env.make_episode(0)
    try:
        env.step_ctx(ctx_r, np.zeros(8, dtype=np.int64), p_c, beta, alpha, mix, residual=np.zeros((9, 4), dtype=complex))
    except ValueError:
        resid_rejected = True
    try:
        TaskDynamicEnv(spec=CellSpec(kappa=0.5))
    except ValueError:
        kappa_rejected = True
    try:
        TaskDynamicEnv(spec=spec, dyn=dyn, beam_residual_scale=0.1)
    except ValueError:
        scale_rejected = True
    _check(checks, "residual_disabled_guard", resid_rejected, "residual arg raises ValueError")
    _check(checks, "kappa_zero_guard", kappa_rejected, "CellSpec(kappa=0.5) raises ValueError")
    _check(checks, "residual_scale_guard", scale_rejected, "beam_residual_scale=0.1 raises ValueError")

    # ---------------- 3. 固定动作 × 7 档 rho × 2 episodes ----------------
    scenario_rows = []
    fixed_episodes = {}
    for lv in range(7):
        res, summ = evaluate_fixed_action(env, np.full(env.K, lv, dtype=np.int64), indices=[0, 1])
        fixed_episodes[lv] = res
        for r in res:
            _check(checks, f"conservation_lv{lv}_ep{r['idx'] if 'idx' in r else ''}", r["conservation_gap"] == 0, r["conservation_gap"])
            _check(checks, f"drop_ratio_identity_lv{lv}", abs(r["drop_ratio"] - r["dropped_tasks"] / max(r["arrived_tasks"], 1)) < 1e-12, r["drop_ratio"])
            _check(checks, f"weighted_rate_identity_lv{lv}", abs(r["accuracy_weighted_completion_rate"] - r["weighted_completed"] / max(r["arrived_tasks"], 1)) < 1e-12, r["accuracy_weighted_completion_rate"])
            _check(checks, f"worst_user_identity_lv{lv}", abs(r["worst_user_drop_ratio"] - max(r["user_drop_ratio"])) < 1e-12, r["worst_user_drop_ratio"])
            _check(checks, f"int_task_counts_lv{lv}", float(r["completed_tasks"]).is_integer() and float(r["dropped_tasks"]).is_integer()
                   and abs(sum(r["user_completed_tasks"]) - r["completed_tasks"]) < 1e-9
                   and abs(sum(r["user_dropped_tasks"]) - r["dropped_tasks"]) < 1e-9, "")
            _check(checks, f"all_A_in_01_lv{lv}", 0.0 <= r["mean_accuracy_completed"] <= 1.0, r["mean_accuracy_completed"])
            _check(checks, f"source_tag_lv{lv}", r["accuracy_source"] == env.accuracy_source, r["accuracy_source"])
        scenario_rows.append({
            "name": f"rho_level_{lv}",
            "rho_level": lv,
            "rho": float(RHO_LEVELS[lv]),
            "rho_action": [lv] * env.K,
            "episode_indices": [0, 1],
            "episodes": [_compact(r) for r in res],
            "summary": summ,
        })
        print(f"[level {lv} rho={RHO_LEVELS[lv]:.2f}] completed={summ['total_completed_tasks']} dropped={summ['total_dropped_tasks']} "
              f"drop_ratio={summ['pooled_drop_ratio']:.4f} worst_user_drop={summ['mean_worst_user_drop_ratio']:.4f} "
              f"weighted_completed={summ['total_weighted_completed']:.3f} wcr={summ['pooled_accuracy_weighted_completion_rate']:.4f} "
              f"meanA={summ['mean_accuracy_completed_weighted']:.4f} reward={summ['mean_reward_per_episode']:.3f}")

    # 关键断言：rho 档确实改变服务任务数与 A，且高 rho 精度更高/服务更少
    s0 = scenario_rows[0]["summary"]
    s3 = scenario_rows[3]["summary"]
    s6 = scenario_rows[6]["summary"]
    _check(checks, "rho_changes_served_tasks", s0["total_completed_tasks"] != s3["total_completed_tasks"] and s0["total_completed_tasks"] > s6["total_completed_tasks"],
           f"lv0={s0['total_completed_tasks']} lv3={s3['total_completed_tasks']} lv6={s6['total_completed_tasks']}")
    _check(checks, "rho_changes_accuracy", s0["mean_accuracy_completed_weighted"] < s3["mean_accuracy_completed_weighted"] < s6["mean_accuracy_completed_weighted"],
           f"lv0={s0['mean_accuracy_completed_weighted']:.4f} lv3={s3['mean_accuracy_completed_weighted']:.4f} lv6={s6['mean_accuracy_completed_weighted']:.4f}")
    _check(checks, "smoke_completed_and_drop_nonnegative", s0["total_completed_tasks"] > 0 and s0["total_arrived_tasks"] > 0 and s0["total_dropped_tasks"] >= 0, "")
    _check(checks, "smoke_deadline_drops_observed", s3["total_dropped_tasks"] > 0, s3["total_dropped_tasks"])

    # ---------------- 4. 连续 rho 取整 与 level index 等价 ----------------
    res_idx, sum_idx = evaluate_fixed_action(env, np.full(env.K, 3, dtype=np.int64), indices=[0, 1])
    res_cont, sum_cont = evaluate_fixed_action(env, np.full(env.K, 0.56, dtype=float), indices=[0, 1])
    res_cont2, sum_cont2 = evaluate_fixed_action(env, np.full(env.K, 0.54, dtype=float), indices=[0, 1])
    _check(checks, "continuous_snap_equiv_index",
           all(np.isclose(a["reward"], b["reward"], atol=1e-12) and a["completed_tasks"] == b["completed_tasks"] and a["dropped_tasks"] == b["dropped_tasks"]
               for a, b in zip(res_idx, res_cont)),
           f"idx3 reward={sum_idx['mean_reward_per_episode']:.6f} rho=.56 reward={sum_cont['mean_reward_per_episode']:.6f}")
    _check(checks, "continuous_lower_side_snaps_to_same_level",
           all(np.isclose(a["reward"], b["reward"], atol=1e-12) for a, b in zip(res_idx, res_cont2)),
           f"rho=.56 and rho=.54 both snap to .55: {sum_cont['mean_reward_per_episode']:.6f} vs {sum_cont2['mean_reward_per_episode']:.6f}")
    res_top, _ = evaluate_fixed_action(env, np.full(env.K, 0.74, dtype=float), indices=[0])
    res_top_idx, _ = evaluate_fixed_action(env, np.full(env.K, 4, dtype=np.int64), indices=[0])
    _check(checks, "continuous_snap_upper_side", np.isclose(res_top[0]["reward"], res_top_idx[0]["reward"], atol=1e-12), "rho=.74 -> level 4 (.70)")

    # ---------------- 5. 奖励可复算 / 单步任务逻辑 ----------------
    res_rows, summ_rows = evaluate_fixed_action(env, np.full(env.K, 0, dtype=np.int64), indices=[0], keep_rows=True)
    rr = res_rows[0]
    rows = rr["rows"]
    norm = env.reward_norm_tasks
    recomputed = []
    per_row_ok = True
    for row in rows:
        expect = (row["served_weighted"] / norm
                  - dyn.drop_penalty * row["dropped_tasks"] / norm
                  - dyn.backlog_penalty * row["queue_total_tasks"] / norm
                  - dyn.comp_penalty * row["P_comp_w"] / env.p.P_max)
        if row["done"]:
            expect -= dyn.terminal_backlog_penalty * row["queue_total_tasks"] / norm
        recomputed.append(expect)
        if abs(expect - row["reward"]) > 1e-10:
            per_row_ok = False
        if abs(row["served_weighted"] - float(np.dot(row["served_tasks_vec"], row["accuracy_vec"]))) > 1e-9:
            per_row_ok = False
        # 整任务服务上限：served_k <= floor(c_k*slot_s/S_sem)，服务不足时队列应为空
        if any(row["served_tasks_vec"] > row["service_cap_tasks"] + 1e-9):
            per_row_ok = False
        if not row["serve_enabled"] and row["served_tasks"] != 0:
            per_row_ok = False
        if any(abs(x - round(x)) > 1e-9 for x in row["served_tasks_vec"]):
            per_row_ok = False
        if len(row["rho"]) != env.K or any(not any(abs(x - lv) < 1e-12 for lv in RHO_LEVELS) for x in row["rho"]):
            per_row_ok = False
    _check(checks, "reward_recompute_from_info", per_row_ok and abs(sum(recomputed) - rr["reward"]) < 1e-8,
           f"sum_info_reward={rr['reward']:.6f}, recomputed={sum(recomputed):.6f}")
    _check(checks, "reward_norm_is_expected_arrivals", np.isclose(norm, env.K * env.lam_tasks_per_user), f"norm={norm}, K*lam={env.K * env.lam_tasks_per_user}")
    _check(checks, "episode_summary_matches_rows",
           abs(sum(x["served_weighted"] for x in rows) - rr["weighted_completed"]) < 1e-8
           and int(sum(x["arrived_tasks"] for x in rows)) == rr["arrived_tasks"], "")

    # 截止期：第 4 个时隙开始时到达于 t=0 的任务必须整任务超时（无论服务能力）
    env_dl = TaskDynamicEnv.for_evaluation(dyn=TaskDynamicConfig(arrival_tasks_per_slot=0.0))
    ctx_dl = env_dl.make_episode(0)
    p_c_d, beta_d, alpha_d, mix_d, _ = lower_transform(np.zeros(env_dl.lower_dim), env_dl.K, env_dl.M, 0.0)
    info_dl = None
    for _ in range(4):
        _, info_dl, ctx_dl, _ = env_dl.step_ctx_levels(ctx_dl, np.full(env_dl.K, 0, dtype=np.int64), p_c_d, beta_d, alpha_d, mix_d)
    # 在 t=4 注入 t=0 到达的 3 个任务（D=4 → t-arrival=4 >= D 应超时）
    k_inj = 3
    ctx_dl["queues"][k_inj].appendleft([0, 3])
    ctx_dl["queue_total"] += 3
    ctx_dl["arrived_user"][k_inj] += 3
    ctx_dl["arrived_tasks_total"] += 3
    ctx_dl["state"] = env_dl.state_of(ctx_dl)
    _, info_dl, ctx_dl, done_dl = env_dl.step_ctx_levels(ctx_dl, np.full(env_dl.K, 0, dtype=np.int64), p_c_d, beta_d, alpha_d, mix_d)
    _check(checks, "deadline_expiry_at_t0_plus_4", info_dl["deadline_dropped_vec"][k_inj] >= 3 and info_dl["deadline_dropped_tasks"] >= 3,
           f"t=4 deadline_dropped_vec={info_dl['deadline_dropped_vec'].tolist()}")
    res_dl, _ = evaluate_fixed_action(env_dl, np.full(env_dl.K, 0, dtype=np.int64), indices=[0], keep_rows=False)
    _check(checks, "deadline_zero_arrival_conservation", res_dl[0]["conservation_gap"] == 0, res_dl[0]["conservation_gap"])

    # 队列容量溢出：高到达 + 小容量 → 溢出丢新任务，队列不超过容量
    dyn_ov = TaskDynamicConfig(arrival_mean_mbps=200.0, queue_cap_tasks=10)
    env_ov = TaskDynamicEnv.for_evaluation(dyn=dyn_ov)
    ctx_ov = env_ov.make_episode(0)
    cap_ok = all(sum(int(x[1]) for x in dq) <= dyn_ov.queue_cap_tasks for dq in ctx_ov["queues"])
    _check(checks, "queue_cap_enforced_after_arrivals", cap_ok, [sum(int(x[1]) for x in dq) for dq in ctx_ov["queues"]])
    res_ov, summ_ov = evaluate_fixed_action(env_ov, np.full(env_ov.K, 0, dtype=np.int64), indices=[0])
    _check(checks, "overflow_drops_counted", res_ov[0]["overflow_dropped_tasks"] > 0 and res_ov[0]["conservation_gap"] == 0,
           f"overflow_dropped={res_ov[0]['overflow_dropped_tasks']}, gap={res_ov[0]['conservation_gap']}")

    # ---------------- 6. warmup 稳态评估演示 ----------------
    env_w = TaskDynamicEnv.for_evaluation(dyn=TaskDynamicConfig(warmup_slots=5))
    warm_rows = []
    for lv in (0, 3):
        res_w, summ_w = evaluate_fixed_action(env_w, np.full(env_w.K, lv, dtype=np.int64), indices=[0, 1])
        for r in res_w:
            _check(checks, f"warmup_conservation_lv{lv}", r["conservation_gap"] == 0 and r["steps"] == 20 and r["steps_measured"] == 15,
                   f"gap={r['conservation_gap']}, steps={r['steps']}, measured={r['steps_measured']}")
        warm_rows.append({"rho_level": lv, "rho": float(RHO_LEVELS[lv]), "episodes": [_compact(r) for r in res_w], "summary": summ_w})
        print(f"[warmup5 lv{lv} rho={RHO_LEVELS[lv]:.2f}] measured_steps=15 completed={summ_w['total_completed_tasks']} dropped={summ_w['total_dropped_tasks']} "
              f"drop_ratio={summ_w['pooled_drop_ratio']:.4f} wcr={summ_w['pooled_accuracy_weighted_completion_rate']:.4f}")

    # ---------------- 7. effective gamma 选项演示 ----------------
    env_eff = TaskDynamicEnv.for_evaluation(dyn=TaskDynamicConfig(gamma_mode="effective"))
    eff_rows = []
    for lv in (0, 3):
        res_e, summ_e = evaluate_fixed_action(env_eff, np.full(env_eff.K, lv, dtype=np.int64), indices=[0, 1])
        eff_rows.append({"rho_level": lv, "rho": float(RHO_LEVELS[lv]), "gamma_mode": "effective",
                         "episodes": [_compact(r) for r in res_e], "summary": summ_e})
        print(f"[effective gamma lv{lv} rho={RHO_LEVELS[lv]:.2f}] wcr={summ_e['pooled_accuracy_weighted_completion_rate']:.4f} "
              f"meanA={summ_e['mean_accuracy_completed_weighted']:.4f}")
    _check(checks, "effective_gamma_option_runs", all(x["summary"]["total_arrived_tasks"] > 0 for x in eff_rows), "")

    # ---------------- 8. 汇总 ----------------
    level_summary = [
        {
            "rho_level": lv,
            "rho": float(RHO_LEVELS[lv]),
            "arrived_tasks": scenario_rows[lv]["summary"]["total_arrived_tasks"],
            "completed_tasks": scenario_rows[lv]["summary"]["total_completed_tasks"],
            "dropped_tasks": scenario_rows[lv]["summary"]["total_dropped_tasks"],
            "drop_ratio": scenario_rows[lv]["summary"]["pooled_drop_ratio"],
            "worst_user_drop_ratio": scenario_rows[lv]["summary"]["mean_worst_user_drop_ratio"],
            "weighted_completed": scenario_rows[lv]["summary"]["total_weighted_completed"],
            "mean_accuracy_completed": scenario_rows[lv]["summary"]["mean_accuracy_completed_weighted"],
            "accuracy_weighted_completion_rate": scenario_rows[lv]["summary"]["pooled_accuracy_weighted_completion_rate"],
            "mean_reward": scenario_rows[lv]["summary"]["mean_reward_per_episode"],
        }
        for lv in range(7)
    ]
    best_wcr = max(level_summary, key=lambda x: x["accuracy_weighted_completion_rate"])
    best_rew = max(level_summary, key=lambda x: x["mean_reward"])
    highlights = {
        "per_level": level_summary,
        "best_static_level_by_weighted_completion_rate": best_wcr["rho_level"],
        "best_static_level_by_reward": best_rew["rho_level"],
        "note": "固定下层动作(rho 全用户一致)下，rho 越低 c_k 越大→可服务任务越多但 A 越小；"
                "rho 越高 A 越大但 c_k/服务任务数减少；accuracy 加权完成率在中间档位见峰值。",
    }

    out = {
        "meta": {
            "script": "scripts/smoke_task_env.py",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": None,  # filled below
            "python": platform.python_version(),
            "numpy": np.__version__,
            "drl_root": _DRL,
            "seed_convention": {"eval_env": EVAL_ENV_SEED_BASE, "eval_h": EVAL_H_SEED_BASE, "eval_arrival": EVAL_ARRIVAL_SEED_BASE,
                                "train_env": 20000, "train_h": 2100000, "train_arrival": 3000000},
            "spec": {"K": spec.K, "M": spec.M, "eta": spec.eta, "kappa": spec.kappa, "s_bar": spec.s_bar, "rho_c": spec.rho_c, "tag": spec.tag},
            "default_config": TaskDynamicEnv.for_evaluation().describe()["config"],
            "env_description": env.describe(),
            "accuracy_meta": env.accuracy_meta,
            "accuracy_table": env.accuracy_table.as_dict(),
            "fixed_lower_action": {
                "u_raw": "zeros(lower_dim=25) → lower_transform",
                "p_c": float(p_c), "beta": beta.tolist(), "alpha_mix": alpha.tolist(), "mix": mix.tolist(),
                "description": "p_c=0.20, beta=uniform(1/8), alpha_mix=uniform(1/8), mix=0.5 (MRT/RZF 50/50), residual=None",
            },
        },
        "checks": checks,
        "fixed_action_scenarios": scenario_rows,
        "continuous_vs_index": {
            "index_level_3_episodes": [_compact(r) for r in res_idx],
            "continuous_rho_0.56_episodes": [_compact(r) for r in res_cont],
            "continuous_rho_0.54_episodes": [_compact(r) for r in res_cont2],
            "summary_index": sum_idx, "summary_rho_056": sum_cont, "summary_rho_054": sum_cont2,
            "note": "float rho 四舍五入到最近档位：.54/.56→.55(level 3)，与整数 index 动作逐位等价（reward 差<1e-12）。",
        },
        "reward_recompute_check": {
            "rho_level": 0, "episode_index": 0, "reward_sum": rr["reward"],
            "row_rewards": recomputed, "ok": per_row_ok,
            "formula": "served_weighted/norm - drop_penalty*dropped_tasks/norm - backlog_penalty*queue_total/norm - comp_penalty*P_comp/P_max (- terminal*queue_end/norm if done) (- infeasible_penalty if not serve_enabled)",
            "norm_tasks": float(norm),
        },
        "deadline_check": {
            "injected": {"user": k_inj, "arrival_slot": 0, "count": 3, "checked_at_slot": 4, "D": 4},
            "deadline_dropped_vec": info_dl["deadline_dropped_vec"].tolist(),
            "deadline_dropped_tasks": info_dl["deadline_dropped_tasks"],
            "note": "t=4 开始时 t0=0 的未服务任务整任务超时丢弃",
        },
        "overflow_check": {
            "config": {"arrival_mean_mbps": 200.0, "queue_cap_tasks": 10},
            "episode": _compact(res_ov[0]), "summary": summ_ov,
            "note": "高到达下每用户队列截断到 cap=10，新到任务溢出计入 overflow_dropped_tasks，守恒 gap=0",
        },
        "warmup_steady_state_demo": {
            "config": {"warmup_slots": 5, "arrival_mean_mbps": 14.0},
            "scenarios": warm_rows,
            "note": "前 5 个时隙仅预热，不记入评估累计；steps_measured=15/20；期初在队任务记作库存，守恒 gap=0",
        },
        "gamma_mode_effective_demo": {
            "config": {"gamma_mode": "effective", "arrival_mean_mbps": 14.0},
            "scenarios": eff_rows,
            "note": "默认 private：gamma_dB=10log10(2^(r_p/B)-1)；effective：gamma_dB=10log10(2^((r_p+a)/B)-1)。"
                    "两者都裁剪到表格 SNR 范围 [0,20] dB；当前信道下多数用户私有 SINR<0 dB，取表格 0 dB 行，个别用户略>0 dB 时 A 略升。",
        },
        "highlights": highlights,
    }
    out["meta"]["elapsed_s"] = round(time.time() - t0, 3)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, ensure_ascii=False, indent=2)
    print(f"[done] {len(checks)} checks passed; wrote {OUT_PATH}; elapsed={out['meta']['elapsed_s']}s")
    print("[highlights]", json.dumps(highlights, ensure_ascii=False))


if __name__ == "__main__":
    main()
