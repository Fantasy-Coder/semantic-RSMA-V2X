# -*- coding: utf-8 -*-
"""zhao_beam_full.py —— 把 W 优化放进与 zhao_bench.py 完全相同的 480 步评测协议。

协议（对齐 scripts/zhao_bench.py 的 evaluate()）：
  * K=8，speed=50 km/h，seeds=2000..2003（4 个评测 seed），每个 seed 4 个完整 episode；
  * 每个 episode：env.reset(K, speed)，然后 30 步，每步先取当前 gamma0 = channel.snr_linear(1.0)，
    再 channel.step(5ms)（与 env.step 末尾的 channel.step(slot_s) 等价）→ 共 4*4*30 = 480 步。
  * 每个 (seed, episode) 用独立 RNG（seed=20261218+seed*100+episode）逐时隙抽 h：
        h_k = sqrt(gamma0_k) * u_k/||u_k||,  u_k ~ CN(0,I_M), M=4
    即小尺度方向按时隙 i.i.d. 块衰落；t=0 的 h 与上一轮 `zhao_beam_bench.py` 完全相同。
  * 固定 rho：每步用 `ZhaoParams.solve_coord(gamma0, rho_c=0.2)["rho"]`（与上一轮
    zhao_beam_K8/bench.csv 和当前最强参照解 Zhao-Ref+ 的 rho 来源一致）。
  * a) MRT-legacy：`zhao_beam.mrt_legacy(gamma0, rho, rho_c=0.2)`，即当前标量模型
       p_c=0.2*P_tx, p_k 等分, `ZhaoParams.rsma_rates`（运行期默认 interference_exact=True）
       + `ZhaoParams.optimal_a` 闭式最优 a；sum_c 单位 bps。
  * b) W-opt：`zhao_beam.optimize(gamma0, rho, rho_c=0.2, h=h, n_restarts=4, n_iter=300)`。
       4 起点（1 个 MRT + 3 个随机）、300 步 Adam。相对上一轮 8×600 预算，16 个 t=0 样本上
       平均 sum_c 比为 0.9995（min 0.9985），见 `budget_check.csv`；换来 ~0.6 s/步，480 步可跑完。
       若初始多起点全不可行会自动 repair（更高罚权再优化 300 步）。
  * 不跑 DDPG，不改既有源码，不 commit。

用法（在 code/ 目录下）：
    python scripts/zhao_beam_full.py
    # 时间紧时的 120 步版本（只取 seed 2000–2001 × 2 episode）：
    python scripts/zhao_beam_full.py --seeds 2 --episodes 2 --tag zhao_beam_K8_full_120

产物（results/<tag>/）：
  bench.csv            每一步一行：gamma0、h（实部/虚部，JSON）、MRT-legacy sum_c、W-opt sum_c、
                       可行/ c_min_ok 标记、a/r_p 摘要、耗时、配对差与增益
  channels.npz        同上 gamma0 / h / rho 的 numpy 数组（便于复算）
  summary.csv          MRT-legacy 与 W-opt 的 480 步均值 ± std（样本 std, ddof=1）
  paired_diff.csv      W-opt − MRT-legacy 的配对差统计（bps / Mbps / %）
  summary_by_seed.csv  按 4 个 seed 分组
  budget_check.csv     t=0 的 16 个样本与上一轮 8×600 预算的偏差核对
  run_info.json        协议/参数/耗时/说明
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402

H_SEED_BASE = 20261218


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }


def protocol_validation(rows, cfg, args):
    """按 zhao_bench.evaluate() 的 env.step 方式重放信道，核对 480 步 gamma0 序列。"""
    seeds = sorted(set(int(float(r["seed"])) for r in rows))
    K = len(json.loads(rows[0]["gamma0"]))
    max_abs, max_rel, n = 0.0, 0.0, 0
    for sd in seeds:
        env = ZhaoSemanticEnv(cfg, seed=sd)
        eps = sorted(set(int(float(r["episode"])) for r in rows if int(float(r["seed"])) == sd))
        for ep in eps:
            env.reset(K, args.speed)
            sub = sorted([r for r in rows if int(float(r["seed"])) == sd and
                          int(float(r["episode"])) == ep], key=lambda r: int(float(r["t"])))
            for r in sub:
                g_csv = np.asarray(json.loads(r["gamma0"]), dtype=float)
                g_now = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                max_abs = max(max_abs, float(np.max(np.abs(g_now - g_csv))))
                max_rel = max(max_rel, float(np.max(np.abs(g_now - g_csv) / g_csv)))
                n += 1
                env.step(np.zeros(env.act_dim, dtype=float))   # 与 zhao_bench 一样经 env.step 推进
    return {"n": int(n), "max_abs_diff": max_abs, "max_rel_diff": max_rel,
            "identical_within_1e-12": bool(max_rel < 1e-12)}


def budget_validation(rows, params, out_dir, val_t=(0, 15)):
    """对 t∈val_t 的样本用完整预算 8×600 重算 W-opt，核对 4×300 预算的偏差。

    注意：不能与上一轮 zhao_beam_K8/bench.csv 的 t=0 直接比——上一轮没有在两个 episode
    之间推进 30 个 channel.step，episode>=1 的 reset 初态 RNG 状态不同；这里从本脚本
    保存的同一 gamma0/h/rho 重新算 8×600，才是同输入的预算核对。
    """
    val_t = set(int(x) for x in val_t)
    sel = [r for r in rows if int(float(r["t"])) in val_t]
    sel.sort(key=lambda r: (int(float(r["seed"])), int(float(r["episode"])), int(float(r["t"]))))
    out_rows = []
    for i, r in enumerate(sel):
        g = np.asarray(json.loads(r["gamma0"]), dtype=float)
        K = g.size
        hr = np.asarray(json.loads(r["h_real"]), dtype=float)
        hi = np.asarray(json.loads(r["h_imag"]), dtype=float)
        M = hr.size // K
        h = hr.reshape(K, M) + 1j * hi.reshape(K, M)
        rho = np.asarray(json.loads(r["rho"]), dtype=float)
        sd = int(float(r["seed"])); ep = int(float(r["episode"])); t = int(float(r["t"]))
        opt_seed = 1000 + sd * 100 + ep + 100000 * t
        leg = zb.mrt_legacy(g, rho, rho_c=0.2, params=params)
        full = zb.optimize(g, rho, rho_c=0.2, params=params, h=h, seed=opt_seed,
                           n_restarts=8, n_iter=600)
        rec_leg = float(r["sum_c_mrt_legacy_bps"])
        rec_w = float(r["sum_c_wopt_bps"])
        out_rows.append({
            "seed": sd, "episode": ep, "t": t,
            "mrt_legacy_recorded_bps": rec_leg,
            "mrt_legacy_recomputed_bps": leg["sum_c"],
            "mrt_legacy_rel_diff": (leg["sum_c"] - rec_leg) / rec_leg,
            "wopt_recorded_4x300_bps": rec_w,
            "wopt_full_8x600_bps": full["sum_c"],
            "wopt_rel_diff_vs_recorded": (full["sum_c"] - rec_w) / rec_w,
            "wopt_ratio_full_over_recorded": full["sum_c"] / rec_w,
        })
        if (i + 1) % 8 == 0 or i == 0 or i == len(sel) - 1:
            print(f"  [budget-check] {i + 1}/{len(sel)} seed={sd} ep={ep} t={t} "
                  f"recorded={rec_w / 1e6:.2f} full={full['sum_c'] / 1e6:.2f} Mbps", flush=True)
    if not out_rows:
        return None
    _write_csv(os.path.join(out_dir, "budget_check.csv"), out_rows)
    ratio = np.array([o["wopt_ratio_full_over_recorded"] for o in out_rows], dtype=float)
    rel = np.array([o["wopt_rel_diff_vs_recorded"] for o in out_rows], dtype=float)
    leg_rd = np.array([abs(o["mrt_legacy_rel_diff"]) for o in out_rows], dtype=float)
    return {
        "n": len(out_rows),
        "validation_steps_t": sorted(val_t),
        "mrt_legacy_max_abs_rel_diff": float(np.max(leg_rd)),
        "wopt_full_over_recorded_mean_ratio": float(np.mean(ratio)),
        "wopt_full_over_recorded_min_ratio": float(np.min(ratio)),
        "wopt_full_over_recorded_max_ratio": float(np.max(ratio)),
        "wopt_mean_abs_rel_diff": float(np.mean(np.abs(rel))),
        "wopt_max_abs_rel_diff": float(np.max(np.abs(rel))),
        "note": "8×600 full-budget recomputation on the same saved gamma0/h/rho vs recorded 4×300",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="W 优化 × zhao_bench.py 同协议 480 步评测")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--episode-len", type=int, default=None,
                    help="默认取 cfg.resource.episode_len（=30）")
    ap.add_argument("--rho-c", type=float, default=0.2)
    ap.add_argument("--n-restarts", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=300)
    ap.add_argument("--tag", default="zhao_beam_K8_full")
    ap.add_argument("--validate-only", action="store_true",
                    help="不重跑 480 步；读取已有 bench.csv，重做协议/预算核对并更新 run_info.json")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config()
    p = ZhaoParams()
    seeds = [args.seed_base + i for i in range(args.seeds)]
    print(f"[zhao_beam_full] K={args.K} speed={args.speed}km/h seeds={seeds} episodes={args.episodes} "
          f"rho_c={args.rho_c} W-opt budget={args.n_restarts}x{args.n_iter}")
    print(f"[zhao_beam_full] params: M={p.M} interference_exact={p.interference_exact} p0={p.p0} "
          f"rho_min={p.rho_min} c_min={p.c_min} B_hz={p.B_hz} P_max={p.P_max}")

    if args.validate_only:
        bench_path = os.path.join(out_dir, "bench.csv")
        with open(bench_path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"[zhao_beam_full] --validate-only: 读取 {bench_path}（{len(rows)} 行），重做核对…")
        pv = protocol_validation(rows, cfg, args)
        bv = budget_validation(rows, p, out_dir)
        ri_path = os.path.join(out_dir, "run_info.json")
        ri = {}
        if os.path.exists(ri_path):
            with open(ri_path, "r", encoding="utf-8") as f:
                ri = json.load(f)
        ri["protocol_validation"] = pv
        ri["budget_validation"] = bv
        ri["validation_updated_at"] = datetime.now().isoformat(timespec="seconds")
        ri.pop("previous_bench_note", None)
        ri["note"] = ("W-opt 的完整信道方向为逐时隙独立 CN 方向（h 的幅度由 gamma0 固定）；A/B 共用同一 gamma0、h、rho。"
                      "4×300 的 W-opt 预算用同一 gamma0/h/rho 的 8×600 完整预算在 t=0,15 的 32 个样本上核对，"
                      "偏差见 budget_check.csv / budget_validation。")
        with open(ri_path, "w", encoding="utf-8") as f:
            json.dump(ri, f, ensure_ascii=False, indent=2)
        if pv is not None:
            print(f"\n[协议核对] 逐 step 重放 env.step（与 zhao_bench evaluate 相同）n={pv['n']}，"
                  f"gamma0 最大绝对差={pv['max_abs_diff']:.2e}，最大相对差={pv['max_rel_diff']:.2e}")
        if bv is not None:
            print(f"[预算核对] 同一 gamma0/h/rho 重算 8×600 vs 记录 4×300: n={bv['n']}，"
                  f"均值比={bv['wopt_full_over_recorded_mean_ratio']:.4f}，"
                  f"min={bv['wopt_full_over_recorded_min_ratio']:.4f}，"
                  f"max={bv['wopt_full_over_recorded_max_ratio']:.4f}，"
                  f"平均绝对相对差={bv['wopt_mean_abs_rel_diff']:.5f}，"
                  f"MRT-legacy 重算最大相对差={bv['mrt_legacy_max_abs_rel_diff']:.2e}")
        print("[zhao_beam_full] validation updated.")
        return 0

    rows = []
    gamma_list, h_list, rho_list = [], [], []
    step_global = 0
    t0_seed = time.time()
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        ep_len = int(env.episode_len if args.episode_len is None else args.episode_len)
        for ep in range(args.episodes):
            env.reset(args.K, args.speed)
            h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + ep)
            for t in range(ep_len):
                g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                h = zb.make_channel(g0, rng=h_rng, M=int(p.M))
                rho = np.asarray(p.solve_coord(g0, rho_c=args.rho_c)["rho"], dtype=float)

                # ---- a) MRT-legacy（当前标量模型，rsma_rates + optimal_a）----
                t_a = time.time()
                leg = zb.mrt_legacy(g0, rho, rho_c=args.rho_c, params=p)
                t_a = time.time() - t_a
                # ---- b) W-opt（同一 gamma0、同一 h、同一 rho）----
                opt_seed = 1000 + seed * 100 + ep + 100000 * t   # t=0 与上一轮 bench 同 seed
                t0 = time.time()
                wopt = zb.optimize(g0, rho, rho_c=args.rho_c, params=p, h=h,
                                   seed=opt_seed, n_restarts=args.n_restarts,
                                   n_iter=args.n_iter)
                t_w = time.time() - t0

                gamma_list.append(g0)
                h_list.append(h)
                rho_list.append(rho)
                diff = wopt["sum_c"] - leg["sum_c"]
                row = {
                    "step": int(step_global),
                    "seed": int(seed), "episode": int(ep), "t": int(t),
                    "gamma0": json.dumps([float(x) for x in g0]),
                    "h_real": json.dumps([float(x) for x in np.real(h).reshape(-1)]),
                    "h_imag": json.dumps([float(x) for x in np.imag(h).reshape(-1)]),
                    "rho": json.dumps([float(x) for x in rho]),
                    # MRT-legacy
                    "sum_c_mrt_legacy_bps": leg["sum_c"],
                    "sum_c_mrt_legacy_mbps": leg["sum_c"] / 1e6,
                    "feasible_mrt_legacy": leg["feasible"],
                    "c_min_ok_mrt_legacy": leg["c_min_ok"],
                    "r0c_mrt_legacy_mbps": leg["r_0c"] / 1e6,
                    "min_c_mrt_legacy_mbps": float(np.min(leg["c"])) / 1e6,
                    "power_mrt_legacy_w": leg["power_used"],
                    # W-opt
                    "sum_c_wopt_bps": wopt["sum_c"],
                    "sum_c_wopt_mbps": wopt["sum_c"] / 1e6,
                    "feasible_wopt": wopt["feasible"],
                    "c_min_ok_wopt": wopt["c_min_ok"],
                    "r0c_wopt_mbps": wopt["r_0c"] / 1e6,
                    "min_c_wopt_mbps": wopt["c_min"] / 1e6,
                    "power_wopt_w": wopt["power_used"],
                    "p_c_frac_wopt": wopt["p_c"] / max(wopt["tx_power"], 1e-12),
                    "repair_used_wopt": wopt["repair_used"],
                    # 配对差 / 增益
                    "diff_bps": diff,
                    "diff_mbps": diff / 1e6,
                    "gain_pct": (wopt["sum_c"] / leg["sum_c"] - 1.0) * 100.0,
                    # 耗时
                    "time_mrt_legacy_s": t_a,
                    "time_wopt_s": t_w,
                    "time_step_s": t_a + t_w,
                }
                rows.append(row)
                step_global += 1
                if (step_global % 30 == 0) or step_global == 1:
                    print(f"[{step_global:3d}] seed={seed} ep={ep} t={t:2d} "
                          f"legacy={leg['sum_c'] / 1e6:7.2f} Wopt={wopt['sum_c'] / 1e6:7.2f} "
                          f"gain={row['gain_pct']:7.2f}% feas={wopt['feasible']} "
                          f"repair={wopt['repair_used']} ({row['time_step_s']:.2f}s)", flush=True)
                # 与 env.step 末尾一致的 5 ms 信道推进
                env.channel.step(env.slot_s)

    # ---------------- 逐 step 落盘 ----------------
    bench_path = os.path.join(out_dir, "bench.csv")
    _write_csv(bench_path, rows)
    np.savez_compressed(
        os.path.join(out_dir, "channels.npz"),
        gamma0=np.asarray(gamma_list, dtype=float),
        h=np.asarray(h_list, dtype=complex),
        rho=np.asarray(rho_list, dtype=float),
        step=np.array([r["step"] for r in rows], dtype=int),
        seed=np.array([r["seed"] for r in rows], dtype=int),
        episode=np.array([r["episode"] for r in rows], dtype=int),
        t=np.array([r["t"] for r in rows], dtype=int),
    )

    # ---------------- 汇总 ----------------
    N = len(rows)
    leg_v = np.array([r["sum_c_mrt_legacy_bps"] for r in rows], dtype=float)
    w_v = np.array([r["sum_c_wopt_bps"] for r in rows], dtype=float)
    diff_v = w_v - leg_v
    gain_v = (w_v / leg_v - 1.0) * 100.0
    summary = []
    for name, label, v, feas_key, cmin_key, pwr_key, t_key in [
        ("mrt_legacy", "MRT-legacy (current scalar model, same rho, rho_c=0.2)",
         leg_v, "feasible_mrt_legacy", "c_min_ok_mrt_legacy", "power_mrt_legacy_w",
         "time_mrt_legacy_s"),
        ("wopt", "W-opt (same rho, free power split; 4x300 restarts/iters)",
         w_v, "feasible_wopt", "c_min_ok_wopt", "power_wopt_w", "time_wopt_s"),
    ]:
        st = _stats(v)
        summary.append({
            "method": name, "label": label, "n": int(N),
            "sum_c_mean_bps": st["mean"], "sum_c_std_bps": st["std"],
            "sum_c_mean_mbps": st["mean"] / 1e6, "sum_c_std_mbps": st["std"] / 1e6,
            "sum_c_median_mbps": st["median"] / 1e6,
            "sum_c_p05_mbps": st["p05"] / 1e6, "sum_c_p95_mbps": st["p95"] / 1e6,
            "sum_c_min_mbps": st["min"] / 1e6, "sum_c_max_mbps": st["max"] / 1e6,
            "feasible_rate": float(np.mean([bool(r[feas_key]) for r in rows])),
            "c_min_ok_rate": float(np.mean([bool(r[cmin_key]) for r in rows])),
            "mean_power_w": float(np.mean([float(r[pwr_key]) for r in rows])),
            "mean_time_s": float(np.mean([float(r[t_key]) for r in rows])),
        })
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)

    dst = _stats(diff_v)
    gst = _stats(gain_v)
    paired = [{
        "n": int(N),
        "diff_mean_bps": dst["mean"], "diff_std_bps": dst["std"],
        "diff_mean_mbps": dst["mean"] / 1e6, "diff_std_mbps": dst["std"] / 1e6,
        "diff_median_mbps": dst["median"] / 1e6,
        "diff_min_mbps": dst["min"] / 1e6, "diff_max_mbps": dst["max"] / 1e6,
        "gain_mean_pct": gst["mean"], "gain_std_pct": gst["std"],
        "gain_median_pct": gst["median"], "gain_min_pct": gst["min"], "gain_max_pct": gst["max"],
        "n_improved": int(np.sum(diff_v > 0)), "n_degraded": int(np.sum(diff_v < 0)),
        "n_equal": int(np.sum(diff_v == 0)),
        "ratio_of_means": float(np.mean(w_v) / np.mean(leg_v)),
    }]
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), paired)

    by_seed = []
    for sd in seeds:
        sub = [r for r in rows if int(r["seed"]) == sd]
        lv = np.array([r["sum_c_mrt_legacy_bps"] for r in sub], dtype=float)
        wv = np.array([r["sum_c_wopt_bps"] for r in sub], dtype=float)
        dv = wv - lv
        gv = (wv / lv - 1.0) * 100.0
        by_seed.append({
            "seed": int(sd), "n": int(len(sub)),
            "mrt_legacy_mean_mbps": float(np.mean(lv) / 1e6),
            "mrt_legacy_std_mbps": float(np.std(lv, ddof=1) / 1e6),
            "wopt_mean_mbps": float(np.mean(wv) / 1e6),
            "wopt_std_mbps": float(np.std(wv, ddof=1) / 1e6),
            "diff_mean_mbps": float(np.mean(dv) / 1e6),
            "diff_std_mbps": float(np.std(dv, ddof=1) / 1e6),
            "gain_mean_pct": float(np.mean(gv)),
            "gain_median_pct": float(np.median(gv)),
            "wopt_feasible_rate": float(np.mean([bool(r["feasible_wopt"]) for r in sub])),
            "wopt_c_min_ok_rate": float(np.mean([bool(r["c_min_ok_wopt"]) for r in sub])),
            "wopt_repair_rate": float(np.mean([bool(r["repair_used_wopt"]) for r in sub])),
        })
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # ---------------- 协议核对 + 同输入 8×600 预算核对 ----------------
    pv = protocol_validation(rows, cfg, args)
    bv = budget_validation(rows, p, out_dir)

    # ---------------- 控制台表格 ----------------
    print("\n" + "=" * 108)
    print(f"汇总：{N} 步（K={args.K}，seeds={seeds}，每 seed {args.episodes} episode × "
          f"{len(rows) // max(1, len(seeds) * args.episodes)} 步；sum_c 单位 Mbps）")
    print("=" * 108)
    print(f"{'method':<64s} {'mean':>9s} {'std':>8s} {'median':>9s} {'min':>9s} {'max':>9s} "
          f"{'feas':>6s} {'cmin':>6s}")
    print("-" * 108)
    for s in summary:
        print(f"{s['label']:<64s} {s['sum_c_mean_mbps']:9.2f} {s['sum_c_std_mbps']:8.2f} "
              f"{s['sum_c_median_mbps']:9.2f} {s['sum_c_min_mbps']:9.2f} {s['sum_c_max_mbps']:9.2f} "
              f"{s['feasible_rate']:6.3f} {s['c_min_ok_rate']:6.3f}")
    print("-" * 108)
    print(f"配对差 (W-opt − MRT-legacy): mean={dst['mean'] / 1e6:+.2f} Mbps (std {dst['std'] / 1e6:.2f}), "
          f"median={dst['median'] / 1e6:+.2f}, min={dst['min'] / 1e6:+.2f}, max={dst['max'] / 1e6:+.2f} Mbps")
    print(f"配对增益 (W-opt/MRT-legacy−1): mean={gst['mean']:+.2f}% (std {gst['std']:.2f}), "
          f"median={gst['median']:+.2f}%, min={gst['min']:+.2f}%, max={gst['max']:+.2f}%; "
          f"improved={int(np.sum(diff_v > 0))}/{N}, degraded={int(np.sum(diff_v < 0))}")
    print(f"W-opt: feasible={np.mean([bool(r['feasible_wopt']) for r in rows]):.4f}, "
          f"c_min_ok={np.mean([bool(r['c_min_ok_wopt']) for r in rows]):.4f}, "
          f"repair_used={sum(bool(r['repair_used_wopt']) for r in rows)}/{N}, "
          f"mean power={np.mean([float(r['power_wopt_w']) for r in rows]):.6f} W, "
          f"mean p_c_frac={np.mean([float(r['p_c_frac_wopt']) for r in rows]):.4f}")
    print(f"MRT-legacy: feasible={np.mean([bool(r['feasible_mrt_legacy']) for r in rows]):.4f}, "
          f"c_min_ok={np.mean([bool(r['c_min_ok_mrt_legacy']) for r in rows]):.4f}")
    print("\n按 seed：")
    print(f"{'seed':>6s} {'n':>4s} {'MRT mean':>10s} {'W-opt mean':>11s} {'diff':>9s} {'gain%':>8s} "
          f"{'W feas':>7s} {'repair':>7s}")
    for s in by_seed:
        print(f"{s['seed']:6d} {s['n']:4d} {s['mrt_legacy_mean_mbps']:10.2f} {s['wopt_mean_mbps']:11.2f} "
              f"{s['diff_mean_mbps']:9.2f} {s['gain_mean_pct']:8.2f} {s['wopt_feasible_rate']:7.3f} "
              f"{s['wopt_repair_rate']:7.3f}")
    if pv is not None:
        print(f"\n[协议核对] 逐 step 重放 env.step（与 zhao_bench evaluate 相同）n={pv['n']}，"
              f"gamma0 最大绝对差={pv['max_abs_diff']:.2e}，最大相对差={pv['max_rel_diff']:.2e}")
    if bv is not None:
        print(f"[预算核对] 同一 gamma0/h/rho 重算 8×600 vs 记录 4×300: n={bv['n']}，"
              f"均值比={bv['wopt_full_over_recorded_mean_ratio']:.4f}，"
              f"min={bv['wopt_full_over_recorded_min_ratio']:.4f}，"
              f"max={bv['wopt_full_over_recorded_max_ratio']:.4f}，"
              f"平均绝对相对差={bv['wopt_mean_abs_rel_diff']:.5f}，"
              f"MRT-legacy 重算最大相对差={bv['mrt_legacy_max_abs_rel_diff']:.2e}")

    run_info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "elapsed_s": float(time.time() - t_start),
        "args": vars(args),
        "seeds": seeds,
        "n_steps": int(N),
        "steps_per_seed": int(N // max(1, len(seeds))),
        "h_seed_base": H_SEED_BASE,
        "protocol": "same as scripts/zhao_bench.py evaluate(): env.reset(K,speed); per step get g0 before channel.step(slot_s=5ms); 4 seeds x 4 episodes x 30 steps = 480",
        "channel_model": "h_k = sqrt(gamma0_k)*u_k/||u_k||, u_k~CN(0,I_M), M=%d; small-scale i.i.d. per slot (block fading), RNG per (seed,episode) = H_SEED_BASE+seed*100+episode, drawn sequentially" % p.M,
        "rho_source": "ZhaoParams.solve_coord(gamma0, rho_c=0.2)['rho'] per step (same as zhao_beam_K8/bench.csv)",
        "mrt_legacy": "zhao_beam.mrt_legacy: p_c=rho_c*P_tx, p_k equal, ZhaoParams.rsma_rates (current default interference_exact=True) + optimal_a",
        "wopt_budget": {"n_restarts": args.n_restarts, "n_iter": args.n_iter,
                        "optimizer": "torch Adam float64, 1 CPU thread; 1 MRT + 3 random inits; repair if all infeasible"},
        "protocol_validation": pv,
        "budget_validation": bv,
        "summary": summary,
        "paired_diff": paired,
        "paths": {"bench": bench_path, "summary": os.path.join(out_dir, "summary.csv"),
                  "paired_diff": os.path.join(out_dir, "paired_diff.csv"),
                  "summary_by_seed": os.path.join(out_dir, "summary_by_seed.csv"),
                  "channels": os.path.join(out_dir, "channels.npz")},
        "note": "W-opt 的完整信道方向为逐时隙独立 CN 方向（h 的幅度由 gamma0 固定）；A/B 共用同一 gamma0、h、rho。"
                "4×300 的 W-opt 预算用同一 gamma0/h/rho 的 8×600 完整预算在 t=0,15 的 32 个样本上核对，"
                "偏差见 budget_check.csv / budget_validation。",
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    print(f"\n[zhao_beam_full] 落盘 → {bench_path}（{N} 行）及 summary.csv / paired_diff.csv / "
          f"summary_by_seed.csv / channels.npz / budget_check.csv / run_info.json")
    print(f"[zhao_beam_full] 总耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
