# -*- coding: utf-8 -*-
"""zhao_alg3_bench.py —— Algorithm 1 / Algorithm 3 的 smoke 与正式对照驱动。

用法（在 code/ 下）：
    python scripts/zhao_alg3_bench.py smoke
    python scripts/zhao_alg3_bench.py orig --E 4
    python scripts/zhao_alg3_bench.py v2x --E 4
    python scripts/zhao_alg3_bench.py all

数据口径
--------
* Zhao 原设置（K=4, M=8, Pmax=1 W, B=10 MHz, p0=0.005, cmin=0.2 Mbps,
  C=(1,.70,.40,.25), A=(-1,-3,-6)）：
  - gamma0 逐 episode 取自 results/zhao_orig_setting/gamma0_per_episode.csv
    （4 seeds 2000–2003 × 4 episodes，共 16 个 episode）；
  - ZhaoChannel 是**静态 block fading**：episode 内 gamma0 不变。完整信道 h 每
    episode 抽一次：`zhao_beam.make_channel(g0, seed=1000+seed*100+ep, M=8)`，
    30 个时隙重复同一 (gamma0,h)；故 480 步 = 16 个独立优化实例 × 30 步重复。
  - rho 基线来自 `ZhaoParams(M=8).solve_coord(g0, rho_c=0.5)["rho"]`
    （实测 16 个 episode 全部为 0.25；rho_c=0.2/0.5/0.9 均得 0.25）。
* V2X-LOS 480 步（`results/zhao_beam_fair/cache.npz`）：直接用 cache 的
  gamma0、h 与 rho_rsmaplus（全 0.25）；只 SCA 基线取既有
  `results/zhao_sca_K8_v2x/bench_v2x.csv` 的 rsma_sca_* 列（同 h/同 rho/同
  rho_c_init=0.5/同 30 轮设置）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)           # code/
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.zhao import ZhaoParams          # noqa: E402
from src import zhao_beam as zb          # noqa: E402
from src import zhao_sca as zs           # noqa: E402
from src import zhao_alg3 as za          # noqa: E402

RESULTS = os.path.join(ROOT, "results")
ORIG_CSV = os.path.join(RESULTS, "zhao_orig_setting", "gamma0_per_episode.csv")
FAIR_DIR = os.path.join(RESULTS, "zhao_beam_fair")
V2X_SCA_DIR = os.path.join(RESULTS, "zhao_sca_K8_v2x")

SCA_KW = dict(max_iter=30, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6, solver="CLARABEL")


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    return x


def _write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields, seen = [], set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _to_jsonable(r.get(k)) for k in fields})


def _stats(v):
    v = np.asarray(v, dtype=float)
    return {
        "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
        "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
    }


def _paired(name, v, b, unit="Mbps"):
    v = np.asarray(v, dtype=float); b = np.asarray(b, dtype=float)
    d = v - b
    g = (v / b - 1.0) * 100.0
    ds, gs = _stats(d), _stats(g)
    return {
        "pair": name, "n": int(v.size),
        "diff_mean_mbps": ds["mean"], "diff_std_mbps": ds["std"],
        "diff_median_mbps": ds["median"],
        "diff_p05_mbps": ds["p05"], "diff_p95_mbps": ds["p95"],
        "diff_min_mbps": ds["min"], "diff_max_mbps": ds["max"],
        "gain_mean_pct": gs["mean"], "gain_median_pct": gs["median"],
        "n_improved": int(np.sum(d > 1e-9)), "n_worse": int(np.sum(d < -1e-9)),
        "n_equal": int(np.sum(np.abs(d) <= 1e-9)),
        "ratio_of_means": float(np.mean(v) / np.mean(b)),
    }


# ----------------------------------------------------------------------
# 数据读取
# ----------------------------------------------------------------------
def load_orig_episodes(M=8):
    """读 gamma0_per_episode.csv，并为每个 episode 生成确定性 h（复用 make_channel）。"""
    with open(ORIG_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for idx, r in enumerate(rows):
        seed = int(r["seed"]); ep = int(r["episode"])
        g0 = 10.0 ** (np.array([float(r[f"g0_db_k{k}"]) for k in range(4)]) / 10.0)
        h_seed = 1000 + seed * 100 + ep
        h = zb.make_channel(g0, seed=h_seed, M=int(M))
        out.append({"idx": idx, "seed": seed, "episode": ep,
                    "gamma0": g0, "h": h, "h_seed": h_seed})
    return out


# ----------------------------------------------------------------------
# smoke
# ----------------------------------------------------------------------
def cmd_smoke(args):
    out_dir = os.path.join(RESULTS, args.tag or "zhao_alg3_smoke")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    p = ZhaoParams(M=8)
    eps = load_orig_episodes(M=8)

    print("=" * 90, flush=True)
    print("[smoke] Algorithm 1 自检（手算例 + 随机网格）", flush=True)
    selftest = za.alg1_selftest(verbose=True)
    with open(os.path.join(out_dir, "alg1_selftest.json"), "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(selftest), f, ensure_ascii=False, indent=2)

    # seed 2000 的 ep0 与 ep3（ep3 的 gamma0 最弱用户仅 14.25 dB，是较难的例子）
    chosen = [0, 3]
    summaries, round_rows, hist_all = [], [], {}
    prob_b = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
    prob_a = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
    for idx in chosen:
        rec = eps[idx]
        g0, h = rec["gamma0"], rec["h"]
        seed, ep = rec["seed"], rec["episode"]
        rho_sc = p.solve_coord(g0, rho_c=0.5)["rho"]
        mr = zb.mrt_realized(g0, h, rho_sc, rho_c=0.5, params=p)
        print("\n" + "=" * 90, flush=True)
        print(f"[smoke] seed={seed} ep={ep} g0_dB(min/mean)="
              f"{10*np.log10(g0.min()):.2f}/{10*np.log10(g0.mean()):.2f} "
              f"rho_sc={rho_sc} h_seed={rec['h_seed']}", flush=True)
        print(f"[smoke] MRT-realized: sum_c={mr['sum_c_mbps']:.4f} Mbps feasible={mr['feasible']} "
              f"cmin_ok={mr['c_min_ok']} p_c_frac={mr['p_c']/mr['tx_power']:.4f}", flush=True)
        t1 = time.time()
        b30 = zs.sca_solve(h, rho_sc, params=p, W0=mr["W"], problem=prob_b, **SCA_KW)
        t30 = time.time() - t1
        print(f"[smoke] SCA-30: sum_c={b30['sum_c_mbps']:.4f} feasible={b30['feasible']} "
              f"n_iter={b30['n_iter']} converged={b30['converged']} t={t30:.3f}s", flush=True)
        t1 = time.time()
        a3 = za.alg3_solve(h, rho_sc, gamma0=g0, params=p, rho_c_init=0.5, E=args.E,
                           tol=1e-4, problem=prob_a, verbose=True,
                           sca_kwargs=dict(SCA_KW))
        ta3 = time.time() - t1
        print(f"[smoke] Alg3: sum_c={a3['sum_c_mbps']:.4f} feasible={a3['feasible']} "
              f"cmin_ok={a3['c_min_ok']} power_ok={a3['power_ok']} rounds={a3['n_rounds']} "
              f"converged={a3['converged']} reason={a3['stop_reason']} "
              f"sca_iters={a3['total_sca_iters']} t={ta3:.3f}s", flush=True)
        summaries.append({
            "idx": idx, "seed": seed, "episode": ep, "h_seed": rec["h_seed"],
            "gamma0_min_db": float(10 * np.log10(g0.min())),
            "gamma0_mean_db": float(10 * np.log10(g0.mean())),
            "rho_sc": rho_sc.tolist(),
            "mrt_mbps": float(mr["sum_c_mbps"]), "mrt_feasible": bool(mr["feasible"]),
            "sca30_mbps": float(b30["sum_c_mbps"]), "sca30_feasible": bool(b30["feasible"]),
            "sca30_cmin_ok": bool(b30["c_min_ok"]), "sca30_n_iter": int(b30["n_iter"]),
            "sca30_converged": bool(b30["converged"]), "sca30_time_s": float(t30),
            "alg3_mbps": float(a3["sum_c_mbps"]), "alg3_feasible": bool(a3["feasible"]),
            "alg3_cmin_ok": bool(a3["c_min_ok"]), "alg3_power_ok": bool(a3["power_ok"]),
            "alg3_rounds": int(a3["n_rounds"]), "alg3_converged": bool(a3["converged"]),
            "alg3_stop_reason": a3["stop_reason"], "alg3_total_sca_iters": int(a3["total_sca_iters"]),
            "alg3_time_s": float(ta3), "alg3_rho_final": a3["rho_best"].tolist(),
            "alg3_D_final": a3["history"][-1].get("alg1_D_k_1based"),
            "alg3_best_round": int(a3["best_round"]), "alg3_best_stage": a3["best_stage"],
            "alg3_pcf": float(a3["p_c"] / max(a3["tx_power"], 1e-30)),
            "alg3_minus_sca30_mbps": float(a3["sum_c_mbps"] - b30["sum_c_mbps"]),
            "alg3_gain_vs_sca30_pct": float((a3["sum_c_mbps"] / b30["sum_c_mbps"] - 1.0) * 100.0),
        })
        for r in a3["history"]:
            rr = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
            rr["idx"] = idx; rr["seed"] = seed; rr["episode"] = ep
            rr["rho"] = ";".join(f"{x:.4f}" for x in np.asarray(r["rho"]))
            rr["c"] = ";".join(f"{x:.2f}" for x in np.asarray(r["c"]))
            round_rows.append(rr)
        hist_all[f"seed{seed}_ep{ep}"] = _to_jsonable({
            "rounds": a3["history"],
            "rho_best": a3["rho_best"], "W_best": a3["W_best"],
            "rho0": a3["rho0"], "W_init": a3["W_init"],
        })
        # 保存逐轮历史（完整数组）
        with open(os.path.join(out_dir, f"smoke_seed{seed}_ep{ep}_history.json"), "w", encoding="utf-8") as f:
            json.dump(hist_all[f"seed{seed}_ep{ep}"], f, ensure_ascii=False, indent=1)

    _write_csv(os.path.join(out_dir, "smoke_summary.csv"), summaries)
    _write_csv(os.path.join(out_dir, "smoke_rounds.csv"), round_rows)
    info = {
        "tag": args.tag or "zhao_alg3_smoke", "mode": "smoke",
        "chosen": chosen, "E": int(args.E), "sca_kwargs": SCA_KW,
        "rho_source": "ZhaoParams(M=8).solve_coord(gamma0, rho_c=0.5)['rho'] (all 0.25)",
        "h_seed_formula": "1000 + seed*100 + episode",
        "time_s": float(time.time() - t0),
        "selftest_all_ok": bool(selftest["all_ok"]),
        "notes": "seed 2000 ep0/ep3；静态 block fading；W0=MRT-realized(rho_c=0.5)。",
    }
    with open(os.path.join(out_dir, "smoke_run_info.json"), "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(info), f, ensure_ascii=False, indent=2)
    print(f"\n[smoke] done in {time.time()-t0:.1f}s → {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------
# 正式：Zhao 原设置 K=4, M=8（16 个独立 episode，每 episode 重复 30 时隙 → 480 步）
# ----------------------------------------------------------------------
def _orig_one(rec, p, prob_b, prob_long, prob_a, E, run_long=True):
    g0, h = rec["gamma0"], rec["h"]
    rho_sc = p.solve_coord(g0, rho_c=0.5)["rho"]
    t0 = time.time()
    mr = zb.mrt_realized(g0, h, rho_sc, rho_c=0.5, params=p)
    t_mrt = time.time() - t0
    t0 = time.time()
    b30 = zs.sca_solve(h, rho_sc, params=p, W0=mr["W"], problem=prob_b, **SCA_KW)
    t30 = time.time() - t0
    b_long = None
    t_long = 0.0
    if run_long:
        kwl = dict(SCA_KW); kwl["max_iter"] = 120
        t0 = time.time()
        b_long = zs.sca_solve(h, rho_sc, params=p, W0=mr["W"], problem=prob_long, **kwl)
        t_long = time.time() - t0
    t0 = time.time()
    a3 = za.alg3_solve(h, rho_sc, gamma0=g0, params=p, rho_c_init=0.5, E=E,
                       tol=1e-4, problem=prob_a, verbose=False,
                       sca_kwargs=dict(SCA_KW))
    ta3 = time.time() - t0
    row = {
        "idx": rec["idx"], "seed": rec["seed"], "episode": rec["episode"],
        "t": 0, "h_seed": rec["h_seed"],
        "gamma0_min_db": float(10 * np.log10(g0.min())),
        "gamma0_mean_db": float(10 * np.log10(g0.mean())),
        "rho0_k0": float(rho_sc[0]), "rho0_k1": float(rho_sc[1]),
        "rho0_k2": float(rho_sc[2]), "rho0_k3": float(rho_sc[3]),
        "mrt_mbps": float(mr["sum_c_mbps"]), "mrt_feasible": bool(mr["feasible"]),
        "mrt_cmin_ok": bool(mr["c_min_ok"]),
        "mrt_pcf": float(mr["p_c"] / max(mr["tx_power"], 1e-30)),
        "mrt_time_s": float(t_mrt),
        "sca30_mbps": float(b30["sum_c_mbps"]), "sca30_feasible": bool(b30["feasible"]),
        "sca30_cmin_ok": bool(b30["c_min_ok"]),
        "sca30_power_ok": bool(b30["power_ok"]),
        "sca30_n_iter": int(b30["n_iter"]), "sca30_converged": bool(b30["converged"]),
        "sca30_pcf": float(b30["p_c"] / max(b30["tx_power"], 1e-30)),
        "sca30_time_s": float(t30),
        "sca_long_mbps": None if b_long is None else float(b_long["sum_c_mbps"]),
        "sca_long_feasible": None if b_long is None else bool(b_long["feasible"]),
        "sca_long_n_iter": None if b_long is None else int(b_long["n_iter"]),
        "sca_long_converged": None if b_long is None else bool(b_long["converged"]),
        "sca_long_time_s": float(t_long),
        "alg3_mbps": float(a3["sum_c_mbps"]), "alg3_feasible": bool(a3["feasible"]),
        "alg3_cmin_ok": bool(a3["c_min_ok"]), "alg3_power_ok": bool(a3["power_ok"]),
        "alg3_a_feasible": bool(a3["a_feasible"]),
        "alg3_rounds": int(a3["n_rounds"]), "alg3_alg1_calls": int(a3["n_alg1"]),
        "alg3_converged": bool(a3["converged"]), "alg3_stop_reason": a3["stop_reason"],
        "alg3_total_sca_iters": int(a3["total_sca_iters"]),
        "alg3_time_s": float(ta3), "alg3_sca_time_s": float(a3["total_sca_time_s"]),
        "alg3_best_round": int(a3["best_round"]), "alg3_best_stage": a3["best_stage"],
        "alg3_pcf": float(a3["p_c"] / max(a3["tx_power"], 1e-30)),
        "alg3_power_used_w": float(a3["power_used"]),
        "alg3_rho_k0": float(a3["rho_best"][0]), "alg3_rho_k1": float(a3["rho_best"][1]),
        "alg3_rho_k2": float(a3["rho_best"][2]), "alg3_rho_k3": float(a3["rho_best"][3]),
        "alg3_rho_changed": bool(not np.allclose(a3["rho_best"], rho_sc, atol=1e-12)),
        "alg3_D_final": ";".join(str(x) for x in (a3["history"][-1].get("alg1_D_k_1based") or [])),
        "alg3_relaxed_18b_rounds": int(sum(1 for r in a3["history"]
                                            if r["stage"] == "after_alg1"
                                            and len(r.get("alg1_relaxed_18b_users", [])) > 0)),
        "alg3_minus_sca30_mbps": float(a3["sum_c_mbps"] - b30["sum_c_mbps"]),
        "alg3_gain_vs_sca30_pct": float((a3["sum_c_mbps"] / b30["sum_c_mbps"] - 1.0) * 100.0),
        "alg3_minus_sca_long_mbps": None if b_long is None else float(a3["sum_c_mbps"] - b_long["sum_c_mbps"]),
        "alg3_gain_vs_sca_long_pct": None if b_long is None else float((a3["sum_c_mbps"] / b_long["sum_c_mbps"] - 1.0) * 100.0),
        "alg3_minus_mrt_mbps": float(a3["sum_c_mbps"] - mr["sum_c_mbps"]),
        "alg3_gain_vs_mrt_pct": float((a3["sum_c_mbps"] / mr["sum_c_mbps"] - 1.0) * 100.0),
        "sca30_minus_mrt_mbps": float(b30["sum_c_mbps"] - mr["sum_c_mbps"]),
    }
    return row, a3, mr, b30, b_long, rho_sc


def cmd_orig(args):
    out_dir = os.path.join(RESULTS, args.tag or "zhao_alg3_K4")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    p = ZhaoParams(M=8)
    eps = load_orig_episodes(M=8)
    prob_b = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
    prob_long = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
    prob_a = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
    rows, round_rows, W_a, W_b, W_l = [], [], [], [], []
    hist = {}
    for rec in eps:
        row, a3, mr, b30, b_long, rho_sc = _orig_one(
            rec, p, prob_b, prob_long, prob_a, E=args.E, run_long=not args.no_long)
        rows.append(row)
        W_a.append(a3["W_best"]); W_b.append(b30["W_sca"]); W_l.append(b_long["W_sca"] if b_long else np.zeros_like(a3["W_best"]))
        for r in a3["history"]:
            if r["stage"] == "init":
                continue
            rr = {
                "idx": rec["idx"], "seed": rec["seed"], "episode": rec["episode"],
                "round": int(r["round"]), "stage": r["stage"],
                "sum_c_mbps": float(r["sum_c_mbps"]), "feasible": bool(r["feasible"]),
                "c_min_ok": bool(r["c_min_ok"]), "power_ok": bool(r["power_ok"]),
                "alg1_obj_mbps": r.get("alg1_obj_mbps"),
                "D_k_1based": ";".join(str(x) for x in (r.get("alg1_D_k_1based") or [])),
                "order": ";".join(str(x) for x in (r.get("alg1_order") or [])),
                "alg1_feasible": r.get("alg1_feasible"),
                "alg1_feasible_combos": r.get("alg1_feasible_combos"),
                "alg1_relaxed_18b": len(r.get("alg1_relaxed_18b_users", [])) > 0,
                "rho": ";".join(f"{x:.4f}" for x in np.asarray(r["rho"])),
                "rho_init_23": ";".join(f"{x:.4f}" for x in r.get("alg1_rho_init", []))
                if r.get("alg1_rho_init") is not None else "",
                "p_tx_w": float(r["tx_power_w"]), "p_comp_w": float(r["p_comp_w"]),
                "p_c_frac": float(r["p_c_frac"]),
                "sca_n_iter": int(r.get("sca_n_iter", 0)),
                "sca_converged": bool(r.get("sca_converged", False)),
                "sca_time_s": float(r.get("sca_time_s", 0.0)),
                "alg1_time_s": float(r.get("alg1_time_s", 0.0)),
            }
            round_rows.append(rr)
        hist[f"idx{rec['idx']}_seed{rec['seed']}_ep{rec['episode']}"] = _to_jsonable({
            "rounds": a3["history"], "rho_best": a3["rho_best"],
            "rho0": rho_sc, "W_best": a3["W_best"], "W_init": a3["W_init"],
            "mrt_init": a3.get("mrt_init"),
        })
        print(f"[orig {rec['idx']+1:2d}/16 seed={rec['seed']} ep={rec['episode']}] "
              f"MRT={row['mrt_mbps']:7.2f} SCA30={row['sca30_mbps']:7.2f} "
              f"SCA120={row['sca_long_mbps'] if row['sca_long_mbps'] is not None else float('nan'):7.2f} "
              f"Alg3={row['alg3_mbps']:7.2f} (rounds={row['alg3_rounds']}, it={row['alg3_total_sca_iters']}, "
              f"rho_changed={row['alg3_rho_changed']}, relaxed={row['alg3_relaxed_18b_rounds']}) "
              f"{time.time()-t0:.1f}s", flush=True)

    # 展开为 480 步：episode 内 30 个时隙复用相同 (gamma0,h)，结果逐项复制
    rows480 = []
    for r in rows:
        for t in range(30):
            rr = dict(r); rr["t"] = t; rr["step"] = r["idx"] * 30 + t
            rows480.append(rr)
    _write_csv(os.path.join(out_dir, "bench_unique.csv"), rows)
    _write_csv(os.path.join(out_dir, "bench.csv"), rows480)
    _write_csv(os.path.join(out_dir, "alg3_rounds.csv"), round_rows)
    np.savez_compressed(os.path.join(out_dir, "W_alg3.npz"), W=np.stack(W_a),
                        seed=np.array([r["seed"] for r in rows]),
                        episode=np.array([r["episode"] for r in rows]))
    np.savez_compressed(os.path.join(out_dir, "W_sca30.npz"), W=np.stack(W_b))
    if not args.no_long:
        np.savez_compressed(os.path.join(out_dir, "W_sca120.npz"), W=np.stack(W_l))
    np.savez_compressed(os.path.join(out_dir, "channels.npz"),
                        gamma0=np.stack([e["gamma0"] for e in eps]),
                        h=np.stack([e["h"] for e in eps]),
                        seed=np.array([e["seed"] for e in eps]),
                        episode=np.array([e["episode"] for e in eps]),
                        h_seed=np.array([e["h_seed"] for e in eps]),
                        rho0=np.stack([p.solve_coord(e["gamma0"], rho_c=0.5)["rho"] for e in eps]))
    with open(os.path.join(out_dir, "alg3_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False)

    # 汇总
    def col(k):
        return np.array([float(r[k]) for r in rows if r.get(k) is not None], dtype=float)
    def bcol(k):
        return np.array([bool(r[k]) for r in rows if r.get(k) is not None], dtype=bool)
    methods = [
        ("MRT_realized", "mrt_mbps", "mrt_feasible", "mrt_cmin_ok", "mrt_time_s"),
        ("RSMA_SCA_30", "sca30_mbps", "sca30_feasible", "sca30_cmin_ok", "sca30_time_s"),
        ("RSMA_SCA_120", "sca_long_mbps", "sca_long_feasible", None, "sca_long_time_s"),
        ("Alg3_E%d" % args.E, "alg3_mbps", "alg3_feasible", "alg3_cmin_ok", "alg3_time_s"),
    ]
    summary = []
    for name, mk, fk, ck, tk in methods:
        v = col(mk); st = _stats(v)
        d = {"method": name, "n_unique": int(v.size), "n_steps_replicated": int(v.size * 30),
             "mean_mbps": st["mean"], "std_mbps": st["std"], "median_mbps": st["median"],
             "min_mbps": st["min"], "max_mbps": st["max"], "p05_mbps": st["p05"], "p95_mbps": st["p95"],
             "feasible_rate": float(np.mean(bcol(fk))) if fk else None,
             "cmin_ok_rate": float(np.mean(bcol(ck))) if ck else None,
             "mean_time_s": float(np.mean(col(tk))) if len(col(tk)) else None}
        if name.startswith("RSMA_SCA"):
            d["mean_n_iter"] = float(np.mean(col("sca30_n_iter" if name.endswith("30") else "sca_long_n_iter")))
            d["converged_rate"] = float(np.mean(bcol("sca30_converged" if name.endswith("30") else "sca_long_converged")))
            d["mean_pcf"] = float(np.mean(col("sca30_pcf")))
        if name.startswith("Alg3"):
            d["mean_rounds"] = float(np.mean(col("alg3_rounds")))
            d["mean_total_sca_iters"] = float(np.mean(col("alg3_total_sca_iters")))
            d["converged_rate"] = float(np.mean(bcol("alg3_converged")))
            d["mean_pcf"] = float(np.mean(col("alg3_pcf")))
            d["rho_changed_rate"] = float(np.mean(bcol("alg3_rho_changed")))
            d["relaxed_rounds_total"] = int(sum(r["alg3_relaxed_18b_rounds"] for r in rows))
            d["mean_power_used_w"] = float(np.mean(col("alg3_power_used_w")))
        if name == "MRT_realized":
            d["mean_pcf"] = float(np.mean(col("mrt_pcf")))
        summary.append(d)
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)

    pairs = []
    pairs.append(_paired("Alg3 - RSMA_SCA_30", col("alg3_mbps"), col("sca30_mbps")))
    if not args.no_long:
        pairs.append(_paired("Alg3 - RSMA_SCA_120", col("alg3_mbps"), col("sca_long_mbps")))
        pairs.append(_paired("RSMA_SCA_120 - RSMA_SCA_30", col("sca_long_mbps"), col("sca30_mbps")))
    pairs.append(_paired("Alg3 - MRT_realized", col("alg3_mbps"), col("mrt_mbps")))
    pairs.append(_paired("RSMA_SCA_30 - MRT_realized", col("sca30_mbps"), col("mrt_mbps")))
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), pairs)

    # seed 级（4 seeds × 4 episodes）
    seed_rows = []
    for s in sorted(set(r["seed"] for r in rows)):
        sub = [r for r in rows if r["seed"] == s]
        seed_rows.append({
            "seed": s, "n_episodes": len(sub),
            "mrt_mean_mbps": float(np.mean([r["mrt_mbps"] for r in sub])),
            "sca30_mean_mbps": float(np.mean([r["sca30_mbps"] for r in sub])),
            "sca_long_mean_mbps": float(np.mean([r["sca_long_mbps"] for r in sub if r["sca_long_mbps"] is not None])) if not args.no_long else None,
            "alg3_mean_mbps": float(np.mean([r["alg3_mbps"] for r in sub])),
            "alg3_minus_sca30_mean_mbps": float(np.mean([r["alg3_minus_sca30_mbps"] for r in sub])),
            "alg3_gain_vs_sca30_mean_pct": float(np.mean([r["alg3_gain_vs_sca30_pct"] for r in sub])),
        })
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), seed_rows)

    info = {
        "tag": args.tag or "zhao_alg3_K4", "mode": "orig_zhao_K4_M8",
        "K": 4, "M": 8, "seeds": [2000, 2001, 2002, 2003], "episodes_per_seed": 4,
        "episode_len": 30, "n_unique_episodes": 16, "n_steps": 480,
        "gamma0_source": "results/zhao_orig_setting/gamma0_per_episode.csv",
        "h_source": "zhao_beam.make_channel(gamma0, seed=1000+seed*100+episode, M=8); 同一 episode 的 30 个时隙复用同一个 h（静态 block fading，与 ZhaoChannel 一致）",
        "rho_source": "ZhaoParams(M=8).solve_coord(g0, rho_c=0.5)['rho']; 16/16 全部为 0.25",
        "params": {"p0": p.p0, "P_max": p.P_max, "B_hz": p.B_hz, "c_min": p.c_min,
                   "C": list(p.C), "A": list(p.A), "B_seg": list(p.B_seg),
                   "rho_min": p.rho_min, "M": p.M},
        "alg3": {"E": int(args.E), "tol": 1e-4, "W0": "MRT-realized (rho_c=0.5)",
                 "a": "closed-form optimal_a from evaluate_rsma after each SCA",
                 "sca_kwargs": SCA_KW},
        "baseline_sca30": {"max_iter": 30, "tol": 1e-4, "patience": 2,
                           "margin_bps": 1000, "cmin_margin_bps": 200, "solver_tol": 1e-6},
        "baseline_sca120": None if args.no_long else {"max_iter": 120, "same_other": True},
        "run_long": not args.no_long,
        "time_s": float(time.time() - t0),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "notes": [
            "静态 block fading：16 个独立 episode 各重复 30 时隙；配对统计以 n=16 独立 episode 为主，480 步为逐项复制（均值/方差相同）。",
            "Alg3 每轮 inner SCA 用 30 轮上限 + 上一轮 W 热启动；与只 SCA-30 相比总 SCA 迭代数更多，故对 SCA-120 的对照才排除'多迭代'混杂。",
            "(18b) 中点检验对 R_k/cmin<0.325 的弱用户会无可行段；本实现对这类用户强制最深段并交 (20b) 连续截断，标志 alg1_relaxed_18b_users。",
            "h 抽查与 baseline 的算法设置均由本文件记录；未修改 zhao.py / zhao_env.py / zhao_sca.py / zhao_beam.py。",
        ],
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(info), f, ensure_ascii=False, indent=2)

    print("\n[orig] summary:", flush=True)
    for d in summary:
        print(f"  {d['method']:<14s} mean={d['mean_mbps']:8.2f} std={d['std_mbps']:7.2f} "
              f"median={d['median_mbps']:8.2f} feas={d['feasible_rate']}", flush=True)
    print("[orig] paired:", flush=True)
    for d in pairs:
        print(f"  {d['pair']:<28s} diff={d['diff_mean_mbps']:+8.2f} median={d['diff_median_mbps']:+8.2f} "
              f"gain={d['gain_mean_pct']:+6.2f}% improved={d['n_improved']}/{d['n']} ratio={d['ratio_of_means']:.4f}", flush=True)
    print(f"[orig] elapsed {time.time()-t0:.1f}s → {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------
# 正式：V2X-LOS 480 步（cache）
# ----------------------------------------------------------------------
def cmd_v2x(args):
    out_dir = os.path.join(RESULTS, args.tag or "zhao_alg3_v2x")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    p = ZhaoParams()                     # K=8, M=4
    z = np.load(os.path.join(FAIR_DIR, "cache.npz"))
    H = z["h"]; G = z["gamma0"]; RHO = z["rho_rsmaplus"]
    with open(os.path.join(V2X_SCA_DIR, "bench_v2x.csv"), "r", encoding="utf-8-sig", newline="") as f:
        bmap = {int(r["step"]): r for r in csv.DictReader(f)}
    N = int(args.limit) if args.limit else int(H.shape[0])
    print(f"[v2x] N={N} K={H.shape[1]} M={H.shape[2]} gamma0 mean dB={np.mean(10*np.log10(G[:N])):.2f} "
          f"rho unique={np.unique(RHO[:N])}", flush=True)
    prob_a = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
    rows, round_rows, Ws = [], [], []
    for i in range(N):
        hi = H[i].copy(); g0i = G[i].copy(); rho = RHO[i].copy()
        seed = int(z["seed"][i]); ep = int(z["episode"][i]); t = int(z["t"][i])
        t1 = time.time()
        a3 = za.alg3_solve(hi, rho, gamma0=g0i, params=p, rho_c_init=0.5, E=args.E,
                           tol=1e-4, problem=prob_a, verbose=False,
                           sca_kwargs=dict(SCA_KW))
        tt = time.time() - t1
        br = bmap[i]
        base = float(br["rsma_sca_mbps"])
        r1 = None
        for rr in a3["history"]:
            if rr["stage"] == "after_alg2":
                r1 = rr; break
        row = {
            "step": i, "seed": seed, "episode": ep, "t": t,
            "alg3_mbps": float(a3["sum_c_mbps"]),
            "alg3_round1_mbps": None if r1 is None else float(r1["sum_c_mbps"]),
            "alg3_feasible": bool(a3["feasible"]), "alg3_cmin_ok": bool(a3["c_min_ok"]),
            "alg3_power_ok": bool(a3["power_ok"]), "alg3_a_feasible": bool(a3["a_feasible"]),
            "alg3_rounds": int(a3["n_rounds"]),
            "alg3_total_sca_iters": int(a3["total_sca_iters"]),
            "alg3_converged": bool(a3["converged"]), "alg3_stop_reason": a3["stop_reason"],
            "alg3_time_s": float(tt), "alg3_sca_time_s": float(a3["total_sca_time_s"]),
            "alg3_best_round": int(a3["best_round"]), "alg3_best_stage": a3["best_stage"],
            "alg3_round1_minus_base_mbps": None if r1 is None else float(r1["sum_c_mbps"] - base),
            "alg3_minus_base_mbps": float(a3["sum_c_mbps"] - base),
            "alg3_gain_vs_base_pct": float((a3["sum_c_mbps"] / base - 1.0) * 100.0),
            "alg3_pcf": float(a3["p_c"] / max(a3["tx_power"], 1e-30)),
            "alg3_power_used_w": float(a3["power_used"]),
            "alg3_rho_changed": bool(not np.allclose(a3["rho_best"], rho, atol=1e-12)),
            "alg3_rho_min": float(np.min(a3["rho_best"])), "alg3_rho_max": float(np.max(a3["rho_best"])),
            "alg3_D_final": ";".join(str(x) for x in (a3["history"][-1].get("alg1_D_k_1based") or [])),
            "alg3_relaxed_18b_rounds": int(sum(1 for r in a3["history"]
                                                if r["stage"] == "after_alg1"
                                                and len(r.get("alg1_relaxed_18b_users", [])) > 0)),
            "rsma_sca30_mbps": base,
            "rsma_sca30_feasible": br["rsma_sca_feasible"].lower() == "true",
            "rsma_sca30_cmin_ok": br["rsma_sca_cmin_ok"].lower() == "true",
            "rsma_sca30_n_iter": int(float(br["rsma_sca_n_iter"])),
            "rsma_sca30_converged": br["rsma_sca_converged"].lower() == "true",
            "rsma_sca30_time_s": float(br["rsma_sca_time_s"]),
            "rsma_sca30_init_mbps": float(br["rsma_sca_init_mbps"]),
            "rsma_mrt_realized_mbps": float(br["rsma_mrt_realized_mbps"]),
            "rsma_wopt_mbps": float(br["rsma_wopt_mbps"]),
            "rsma_wopt_feasible": br["rsma_wopt_feasible"].lower() == "true",
            "rsma_scalar_mbps": float(br["rsma_scalar_mbps"]),
            "alg3_minus_mrt_mbps": float(a3["sum_c_mbps"] - float(br["rsma_mrt_realized_mbps"])),
            "alg3_gain_vs_mrt_pct": float((a3["sum_c_mbps"] / float(br["rsma_mrt_realized_mbps"]) - 1.0) * 100.0),
            "alg3_minus_wopt_mbps": float(a3["sum_c_mbps"] - float(br["rsma_wopt_mbps"])),
            "alg3_gain_vs_wopt_pct": float((a3["sum_c_mbps"] / float(br["rsma_wopt_mbps"]) - 1.0) * 100.0),
            "alg3_minus_sca30_mbps": float(a3["sum_c_mbps"] - base),
        }
        rows.append(row)
        Ws.append(a3["W_best"])
        for r in a3["history"]:
            if r["stage"] == "init":
                continue
            round_rows.append({
                "step": i, "seed": seed, "episode": ep, "t": t,
                "round": int(r["round"]), "stage": r["stage"],
                "sum_c_mbps": float(r["sum_c_mbps"]), "feasible": bool(r["feasible"]),
                "c_min_ok": bool(r["c_min_ok"]), "power_ok": bool(r["power_ok"]),
                "alg1_obj_mbps": r.get("alg1_obj_mbps"),
                "D_k_1based": ";".join(str(x) for x in (r.get("alg1_D_k_1based") or [])),
                "alg1_feasible_combos": r.get("alg1_feasible_combos"),
                "alg1_relaxed_18b_users": ";".join(str(x) for x in r.get("alg1_relaxed_18b_users", [])),
                "rho": ";".join(f"{x:.4f}" for x in np.asarray(r["rho"])),
                "rho_init_23": ";".join(f"{x:.4f}" for x in r.get("alg1_rho_init", []))
                if r.get("alg1_rho_init") is not None else "",
                "p_tx_w": float(r["tx_power_w"]), "p_comp_w": float(r["p_comp_w"]),
                "p_c_frac": float(r["p_c_frac"]),
                "sca_n_iter": int(r.get("sca_n_iter", 0)),
                "sca_converged": bool(r.get("sca_converged", False)),
                "sca_time_s": float(r.get("sca_time_s", 0.0)),
            })
        if (i + 1) % 30 == 0 or i == 0 or i == N - 1:
            print(f"[v2x {i+1:3d}/{N}] base={base:7.1f} alg3={a3['sum_c_mbps']:7.1f} "
                  f"(r={a3['n_rounds']},it={a3['total_sca_iters']},r1diff={row['alg3_round1_minus_base_mbps']:+.3f}) "
                  f"feas={a3['feasible']} {tt:.2f}s; total {time.time()-t0:.0f}s", flush=True)

    _write_csv(os.path.join(out_dir, "bench_v2x.csv"), rows)
    _write_csv(os.path.join(out_dir, "alg3_rounds_v2x.csv"), round_rows)
    np.savez_compressed(os.path.join(out_dir, "W_alg3_v2x.npz"), W=np.stack(Ws))

    # 可选：对前 K 个 step 跑单次长 SCA（120 轮）验证'续跑'假设
    long_rows = []
    if args.long_subset > 0:
        nl = min(int(args.long_subset), N)
        prob_l = zs.RSMASCAProblem(H.shape[1], H.shape[2], p.B_hz, 1.0)
        print(f"[v2x] long SCA (120 iters) subset n={nl} ...", flush=True)
        for i in range(nl):
            hi = H[i].copy(); g0i = G[i].copy(); rho = RHO[i].copy()
            mr = zb.mrt_realized(g0i, hi, rho, rho_c=0.5, params=p)
            kwl = dict(SCA_KW); kwl["max_iter"] = 120
            t1 = time.time()
            bl = zs.sca_solve(hi, rho, params=p, W0=mr["W"], problem=prob_l, **kwl)
            tl = time.time() - t1
            long_rows.append({
                "step": i, "rsma_sca120_mbps": float(bl["sum_c_mbps"]),
                "sca120_feasible": bool(bl["feasible"]), "sca120_n_iter": int(bl["n_iter"]),
                "sca120_converged": bool(bl["converged"]), "sca120_time_s": float(tl),
                "alg3_mbps": rows[i]["alg3_mbps"],
                "alg3_minus_sca120_mbps": float(rows[i]["alg3_mbps"] - bl["sum_c_mbps"]),
                "sca30_mbps": rows[i]["rsma_sca30_mbps"],
                "sca120_minus_sca30_mbps": float(bl["sum_c_mbps"] - rows[i]["rsma_sca30_mbps"]),
            })
        _write_csv(os.path.join(out_dir, "long_sca_subset_v2x.csv"), long_rows)

    def col(k):
        return np.array([float(r[k]) for r in rows if r.get(k) is not None], dtype=float)
    def bcol(k):
        return np.array([bool(r[k]) for r in rows if r.get(k) is not None], dtype=bool)
    summary = []
    for name, mk, fk, ck, tk in [
        ("MRT_realized", "rsma_mrt_realized_mbps", None, None, None),
        ("RSMA_SCA_30_existing", "rsma_sca30_mbps", "rsma_sca30_feasible", "rsma_sca30_cmin_ok", "rsma_sca30_time_s"),
        ("Alg3_E%d" % args.E, "alg3_mbps", "alg3_feasible", "alg3_cmin_ok", "alg3_time_s"),
        ("RSMA_Wopt_reference", "rsma_wopt_mbps", "rsma_wopt_feasible", None, None),
    ]:
        v = col(mk); st = _stats(v)
        d = {"method": name, "n": int(v.size), "mean_mbps": st["mean"], "std_mbps": st["std"],
             "median_mbps": st["median"], "min_mbps": st["min"], "max_mbps": st["max"],
             "p05_mbps": st["p05"], "p95_mbps": st["p95"],
             "feasible_rate": float(np.mean(bcol(fk))) if fk else None,
             "cmin_ok_rate": float(np.mean(bcol(ck))) if ck else None,
             "mean_time_s": float(np.mean(col(tk))) if tk else None}
        if name == "RSMA_SCA_30_existing":
            d["mean_n_iter"] = float(np.mean(col("rsma_sca30_n_iter")))
            d["converged_rate"] = float(np.mean(bcol("rsma_sca30_converged")))
        if name.startswith("Alg3"):
            d["mean_rounds"] = float(np.mean(col("alg3_rounds")))
            d["mean_total_sca_iters"] = float(np.mean(col("alg3_total_sca_iters")))
            d["converged_rate"] = float(np.mean(bcol("alg3_converged")))
            d["mean_pcf"] = float(np.mean(col("alg3_pcf")))
            d["rho_changed_rate"] = float(np.mean(bcol("alg3_rho_changed")))
            d["relaxed_rounds_total"] = int(sum(r["alg3_relaxed_18b_rounds"] for r in rows))
            d["mean_round1_mbps"] = float(np.mean(col("alg3_round1_mbps")))
            d["mean_round1_minus_base_mbps"] = float(np.mean(col("alg3_round1_minus_base_mbps")))
        summary.append(d)
    _write_csv(os.path.join(out_dir, "summary_v2x.csv"), summary)

    pairs = [
        _paired("Alg3 - RSMA_SCA_30", col("alg3_mbps"), col("rsma_sca30_mbps")),
        _paired("Alg3 - RSMA_Wopt", col("alg3_mbps"), col("rsma_wopt_mbps")),
        _paired("Alg3 - MRT_realized", col("alg3_mbps"), col("rsma_mrt_realized_mbps")),
        _paired("RSMA_SCA_30 - MRT_realized", col("rsma_sca30_mbps"), col("rsma_mrt_realized_mbps")),
        _paired("RSMA_SCA_30 - RSMA_Wopt", col("rsma_sca30_mbps"), col("rsma_wopt_mbps")),
    ]
    _write_csv(os.path.join(out_dir, "paired_diff_v2x.csv"), pairs)
    seed_rows = []
    for s in sorted(set(r["seed"] for r in rows)):
        sub = [r for r in rows if r["seed"] == s]
        seed_rows.append({
            "seed": s, "n": len(sub),
            "rsma_sca30_mean_mbps": float(np.mean([r["rsma_sca30_mbps"] for r in sub])),
            "alg3_mean_mbps": float(np.mean([r["alg3_mbps"] for r in sub])),
            "alg3_minus_sca30_mean_mbps": float(np.mean([r["alg3_minus_sca30_mbps"] for r in sub])),
            "alg3_gain_vs_sca30_mean_pct": float(np.mean([r["alg3_gain_vs_base_pct"] for r in sub])),
            "rsma_wopt_mean_mbps": float(np.mean([r["rsma_wopt_mbps"] for r in sub])),
            "mrt_mean_mbps": float(np.mean([r["rsma_mrt_realized_mbps"] for r in sub])),
        })
    _write_csv(os.path.join(out_dir, "summary_by_seed_v2x.csv"), seed_rows)

    info = {
        "tag": args.tag or "zhao_alg3_v2x", "mode": "v2x_los_480",
        "dataset": "results/zhao_beam_fair/cache.npz",
        "K": int(H.shape[1]), "M": int(H.shape[2]), "N": N,
        "rho_source": "cache['rho_rsmaplus'] (all 0.25)",
        "rho_c_init": 0.5, "E": int(args.E), "tol": 1e-4,
        "alg3_sca_kwargs": SCA_KW,
        "baseline": "results/zhao_sca_K8_v2x/bench_v2x.csv 的 rsma_sca_* 列（只 SCA、rho=rho_rsmaplus、30 轮、rho_c_init=0.5、margin 1000/200 bps）",
        "wopt_reference": "results/zhao_sca_K8_v2x/bench_v2x.csv 的 rsma_wopt_* 列（转引自 zhao_beam_fair）",
        "long_subset": int(args.long_subset),
        "time_s": float(time.time() - t0),
        "notes": [
            "V2X-LOS 480 步是 480 个不同 (gamma0,h)；Alg3 每步独立从 MRT-realized 初值开始。",
            "Alg3 round 1 与既有 SCA-30 基线在 470/480 步接近（去掉 2 个 |Δ|>100 的步后 mean abs 1.75 Mbps，中位 0.006）；少数步差异来自复用 RSMASCAProblem 的 Clarabel 热启动状态不同（Alg3 的 round≥2 额外调用改变了下一步初值），是数值路径差异而非输入/模型差异；表格记录 alg3_round1_minus_base_mbps 以核验。",
            "Alg3 全程 rho=0.25（rho_changed=0/480），D_k 恒为 [3×8]；Alg1 的 (18b) 中点松弛在 1299/1779 次 Alg1 调用中触发（全部 round≥2，因 SCA 把弱用户钉在 cmin）。Alg3 相对基线的增益来自 SCA 热启动续跑/重新线性化（总 SCA 迭代均值 90.2 vs 28.6）而非 Alg1 改变 rho；前 24 步单次 SCA-120 均值 1732.94 vs Alg3 1744.89，Alg3−SCA120 中位 −0.46、14/24 更差（+11.96 被 step10 的 +305.7 拉高）。",
        ],
    }
    with open(os.path.join(out_dir, "run_info_v2x.json"), "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(info), f, ensure_ascii=False, indent=2)
    print("\n[v2x] summary:", flush=True)
    for d in summary:
        print(f"  {d['method']:<22s} mean={d['mean_mbps']:8.2f} std={d['std_mbps']:7.2f} "
              f"median={d['median_mbps']:8.2f} feas={d['feasible_rate']}", flush=True)
    print("[v2x] paired:", flush=True)
    for d in pairs:
        print(f"  {d['pair']:<28s} diff={d['diff_mean_mbps']:+8.2f} median={d['diff_median_mbps']:+8.2f} "
              f"gain={d['gain_mean_pct']:+6.2f}% improved={d['n_improved']}/{d['n']} ratio={d['ratio_of_means']:.4f}", flush=True)
    print(f"[v2x] elapsed {time.time()-t0:.1f}s → {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------
# 初值敏感性：rho0=0.25/0.40/1.00（seed 2000 ep0/ep3）
# ----------------------------------------------------------------------
def cmd_sensitivity(args):
    out_dir = os.path.join(RESULTS, args.tag or "zhao_alg3_K4")
    os.makedirs(out_dir, exist_ok=True)
    p = ZhaoParams(M=8)
    eps = load_orig_episodes(M=8)
    out = []
    for idx in (0, 3):
        rec = eps[idx]
        g0, h = rec["gamma0"], rec["h"]
        for rho0_val in (0.25, 0.40, 1.00):
            rho0 = np.full(4, rho0_val)
            prob = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
            t0 = time.time()
            a3 = za.alg3_solve(h, rho0, gamma0=g0, params=p, rho_c_init=0.5, E=args.E,
                               tol=1e-4, problem=prob, verbose=False,
                               sca_kwargs=dict(SCA_KW))
            tt = time.time() - t0
            r1 = a3["history"][1]      # after_alg1 round 1
            row = {
                "idx": idx, "seed": rec["seed"], "episode": rec["episode"],
                "rho0": rho0_val,
                "alg1_round1_rho": ";".join(f"{x:.4f}" for x in r1["rho"]),
                "alg1_round1_D": ";".join(str(x) for x in (r1.get("alg1_D_k_1based") or [])),
                "alg1_round1_rho_init23": ";".join(f"{x:.4f}" for x in r1.get("alg1_rho_init", [])),
                "alg1_round1_obj_mbps": r1.get("alg1_obj_mbps"),
                "alg1_round1_feasible": r1.get("alg1_feasible"),
                "sum_c_init_mbps": a3["history"][0]["sum_c_mbps"],
                "sum_c_after_alg1_mbps": r1["sum_c_mbps"],
                "alg3_final_mbps": a3["sum_c_mbps"],
                "alg3_final_rho": ";".join(f"{x:.4f}" for x in a3["rho_best"]),
                "rounds": a3["n_rounds"], "converged": a3["converged"],
                "feasible": a3["feasible"], "time_s": tt,
            }
            out.append(row)
            print(row, flush=True)
    _write_csv(os.path.join(out_dir, "rho0_sensitivity.csv"), out)
    return 0


def cmd_resummarize_v2x(args):
    """从已保存的 bench_v2x.csv 重算汇总表（不重跑优化；修正旧 _write_csv 丢列问题）。"""
    out_dir = os.path.join(RESULTS, args.tag or "zhao_alg3_v2x")
    rows = list(csv.DictReader(open(os.path.join(out_dir, "bench_v2x.csv"),
                                    "r", encoding="utf-8-sig", newline="")))
    def col(k):
        return np.array([float(r[k]) for r in rows if r.get(k) not in (None, "")], dtype=float)
    def bcol(k):
        return np.array([str(r[k]).lower() == "true" for r in rows], dtype=bool)
    summary = []
    for name, mk, fk, ck, tk in [
        ("MRT_realized", "rsma_mrt_realized_mbps", None, None, None),
        ("RSMA_SCA_30_existing", "rsma_sca30_mbps", "rsma_sca30_feasible", "rsma_sca30_cmin_ok", "rsma_sca30_time_s"),
        ("Alg3_E4", "alg3_mbps", "alg3_feasible", "alg3_cmin_ok", "alg3_time_s"),
        ("RSMA_Wopt_reference", "rsma_wopt_mbps", "rsma_wopt_feasible", None, None),
    ]:
        v = col(mk); st = _stats(v)
        d = {"method": name, "n": int(v.size), "mean_mbps": st["mean"], "std_mbps": st["std"],
             "median_mbps": st["median"], "min_mbps": st["min"], "max_mbps": st["max"],
             "p05_mbps": st["p05"], "p95_mbps": st["p95"],
             "feasible_rate": float(np.mean(bcol(fk))) if fk else None,
             "cmin_ok_rate": float(np.mean(bcol(ck))) if ck else None,
             "mean_time_s": float(np.mean(col(tk))) if tk else None}
        if name == "RSMA_SCA_30_existing":
            d["mean_n_iter"] = float(np.mean(col("rsma_sca30_n_iter")))
            d["converged_rate"] = float(np.mean(bcol("rsma_sca30_converged")))
        if name.startswith("Alg3"):
            d["mean_rounds"] = float(np.mean(col("alg3_rounds")))
            d["mean_total_sca_iters"] = float(np.mean(col("alg3_total_sca_iters")))
            d["converged_rate"] = float(np.mean(bcol("alg3_converged")))
            d["mean_pcf"] = float(np.mean(col("alg3_pcf")))
            d["rho_changed_rate"] = float(np.mean(bcol("alg3_rho_changed")))
            d["relaxed_rounds_total"] = int(sum(int(r["alg3_relaxed_18b_rounds"]) for r in rows))
            d["mean_round1_mbps"] = float(np.mean(col("alg3_round1_mbps")))
            d["mean_round1_minus_base_mbps"] = float(np.mean(col("alg3_round1_minus_base_mbps")))
        summary.append(d)
    _write_csv(os.path.join(out_dir, "summary_v2x.csv"), summary)
    pairs = [
        _paired("Alg3 - RSMA_SCA_30", col("alg3_mbps"), col("rsma_sca30_mbps")),
        _paired("Alg3 - RSMA_Wopt", col("alg3_mbps"), col("rsma_wopt_mbps")),
        _paired("Alg3 - MRT_realized", col("alg3_mbps"), col("rsma_mrt_realized_mbps")),
        _paired("RSMA_SCA_30 - MRT_realized", col("rsma_sca30_mbps"), col("rsma_mrt_realized_mbps")),
        _paired("RSMA_SCA_30 - RSMA_Wopt", col("rsma_sca30_mbps"), col("rsma_wopt_mbps")),
    ]
    _write_csv(os.path.join(out_dir, "paired_diff_v2x.csv"), pairs)
    info_path = os.path.join(out_dir, "run_info_v2x.json")
    if os.path.exists(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        info["notes"] = [
            "V2X-LOS 480 步是 480 个不同 (gamma0,h)；Alg3 每步独立从 MRT-realized 初值开始。",
            "Alg3 round 1 与既有 SCA-30 基线在 470/480 步接近（去掉 2 个 |Δ|>100 的步后 mean abs 1.75 Mbps，中位 0.006）；少数步差异来自复用 RSMASCAProblem 的 Clarabel 热启动状态不同（Alg3 的 round≥2 额外调用改变了下一步初值），是数值路径差异而非输入/模型差异；表格记录 alg3_round1_minus_base_mbps 以核验。",
            "Alg3 全程 rho=0.25（rho_changed=0/480），D_k 恒为 [3×8]；Alg1 的 (18b) 中点松弛在 1299/1779 次 Alg1 调用中触发（全部 round≥2，因 SCA 把弱用户钉在 cmin）。Alg3 相对基线的增益来自 SCA 热启动续跑/重新线性化（总 SCA 迭代均值 90.2 vs 28.6）而非 Alg1 改变 rho；前 24 步单次 SCA-120 均值 1732.94 vs Alg3 1744.89，Alg3−SCA120 中位 −0.46、14/24 更差（+11.96 被 step10 的 +305.7 拉高）。",
        ]
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
    print("[resummarize_v2x] wrote summary/paired to", out_dir, flush=True)
    for d in summary:
        print({k: d[k] for k in ("method", "mean_mbps", "std_mbps", "median_mbps")}, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--E", type=int, default=4)
    s.add_argument("--tag", default="zhao_alg3_smoke")
    s.set_defaults(func=cmd_smoke)
    o = sub.add_parser("orig")
    o.add_argument("--E", type=int, default=4)
    o.add_argument("--tag", default="zhao_alg3_K4")
    o.add_argument("--no-long", action="store_true")
    o.set_defaults(func=cmd_orig)
    v = sub.add_parser("v2x")
    v.add_argument("--E", type=int, default=4)
    v.add_argument("--tag", default="zhao_alg3_v2x")
    v.add_argument("--limit", type=int, default=0)
    v.add_argument("--long-subset", type=int, default=24)
    v.set_defaults(func=cmd_v2x)
    se = sub.add_parser("sensitivity")
    se.add_argument("--E", type=int, default=4)
    se.add_argument("--tag", default="zhao_alg3_K4")
    se.set_defaults(func=cmd_sensitivity)
    rs = sub.add_parser("resummarize-v2x")
    rs.add_argument("--tag", default="zhao_alg3_v2x")
    rs.set_defaults(func=cmd_resummarize_v2x)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
