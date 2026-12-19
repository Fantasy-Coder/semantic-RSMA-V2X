# -*- coding: utf-8 -*-
"""zhao_beam_fair.py —— V2X highway-LOS 下 W 波束优化的公平对比（480 步，4 seed × 4 ep）。

背景：旧 `zhao_beam_full.py` 用的是 `configs/default.yaml`（UMa-NLOS 压力场景），
MRT 标量 97.06 → W-opt 373.44 Mbps；修复后的主表（结果-Zhao-第十三批）用的是
`configs/v2x_los.yaml`（V2X highway-LOS），RSMA+ = 6.0698e8 bps。两者场景不同。
本脚本在当前主协议（v2x_los、K=8、v=50 km/h、seeds 2000–2003、4 ep × 30 步 = 480 步、
p_c∈[0,1] 24 点网格、ρ 7 点坐标搜索、闭式 a、c_min=2e5 bps、Pmax=1 W、p0=0.005 W）
下重做 W 优化对照，并给 SDMA/NOMA 相同的 W 自由度：

  A. RSMA+ W-opt：ρ 取 RSMA+（24 点 p_c 网格 × ρ 坐标搜索）选出的 ρ，W 自由优化
     （预算 4 restarts × 300 Adam，与旧 W-opt 相同）。
  B. RSMA(0.2) W-opt：ρ 取 solve_coord(g0, rho_c=0.2) 的 ρ（旧协议同款，用于连续性）。
  C. SDMA W-opt：ρ 取 `zhao_baselines.solve_sdma`（MRT 标量 SDMA 的 ρ），p_c=0,w0=0,a=0，
     优化 K 条私有波束 W_k 最大化 Σ r_p,k/ρ_k，约束 c_k>=c_min。
  D. NOMA W-opt：ρ 取 `zhao_baselines.solve_noma` 的 ρ，p_k=0，优化 w0 最大化
     r_0c=min_k r_c,k（a 闭式）；另做固定方向后的 ρ 坐标搜索（免费，无内层 W 优化）。
  对每个方案都同时算：
     scalar MRT（修复后主表的标量解析值；本脚本直接重算并核对锚点）
     MRT-realized（同一真实 h、同 ρ、MRT 等功率、最优 w0 目标）
     W-opt（完整 h 上的数值优化）
  480 步共用同一 gamma0 / h / 时间索引；四 seed 与主表一致。

用法（在 code/ 下）：
  python scripts/zhao_beam_fair.py --stage prep
  python scripts/zhao_beam_fair.py --stage run --workers 10 --n-restarts 4 --n-iter 300 --tag zhao_beam_fair
  python scripts/zhao_beam_fair.py --stage all ...
  # smoke（只跑前 N 步）：
  python scripts/zhao_beam_fair.py --stage run --max-steps 4 --tag zhao_beam_fair_smoke
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_beam_baselines as zbb  # noqa: E402
from src import zhao_baselines as zbl  # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS  # noqa: E402

H_SEED_BASE = 20261218
CONFIG = "configs/v2x_los.yaml"
METHODS = ("rsma_wopt_plus", "rsma_wopt_02", "sdma_wopt", "noma_wopt")
METHOD_LABEL = {
    "rsma_wopt_plus": "PSCom-RSMA+ W-opt (rho from 24-pc RSMA+ solver)",
    "rsma_wopt_02": "PSCom-RSMA(0.2) W-opt (rho from solve_coord pc=0.2)",
    "sdma_wopt": "PSCom-SDMA W-opt (p_c=0, K private beams)",
    "noma_wopt": "PSCom-NOMA W-opt (p_k=0, one common beam)",
}
# 修复后主表登记值（docs/结果-Zhao-第十三批、zhao_los2_A）：用于锚点核对
PUBLISHED_SCALAR = {
    "rsma_wopt_plus": 606979399.4913722,   # PSCom-RSMA+
    "rsma_wopt_02": 248298693.30924377,    # PSCom-RSMA(0.2)
    "sdma_wopt": 208389931.01990134,       # PSCom-SDMA
    "noma_wopt": 484770280.7556298,        # PSCom-NOMA
}


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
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
        "n": int(v.size), "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
        "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
    }


# ======================================================================
# Stage 1: 复现 480 步 gamma0/h，并重算四个标量 MRT 解
# ======================================================================
def stage_prep(args):
    t0 = time.time()
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config(CONFIG)
    p = ZhaoParams()
    seeds = [args.seed_base + i for i in range(args.seeds)]
    K = args.K
    arr = {k: [] for k in [
        "step", "seed", "episode", "t", "gamma0", "h",
        "rho_rsmaplus", "pc_rsmaplus", "sum_rsmaplus_scalar_bps", "r0c_rsmaplus_scalar_bps",
        "rp_rsmaplus_scalar_bps",
        "rho_rsma02", "sum_rsma02_scalar_bps",
        "rho_sdma", "sum_sdma_scalar_bps",
        "rho_noma", "sum_noma_scalar_bps",
    ]}
    step = 0
    t_start = time.time()
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        for ep in range(args.episodes):
            env.reset(K, args.speed)
            h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + ep)
            for t in range(env.episode_len):
                g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                h = zb.make_channel(g0, rng=h_rng, M=int(p.M))
                # --- RSMA+（24 点 p_c × solve_coord）---
                best = None
                for pc in PC_FRAC_GRID_RSMAPLUS:
                    sol = p.solve_coord(g0, rho_c=float(pc))
                    if sol is not None and (best is None or float(sol["sum_c"]) > best[0]):
                        best = (float(sol["sum_c"]), float(pc), sol)
                if best is None:
                    raise RuntimeError(f"RSMA+ infeasible at step {step}")
                # --- RSMA(0.2) ---
                s02 = p.solve_coord(g0, rho_c=0.2)
                if s02 is None:
                    raise RuntimeError(f"RSMA(0.2) infeasible at step {step}")
                # --- SDMA / NOMA scalar MRT ---
                sd = zbl.solve_sdma(p, g0)
                nm = zbl.solve_noma(p, g0)
                arr["step"].append(step)
                arr["seed"].append(seed); arr["episode"].append(ep); arr["t"].append(t)
                arr["gamma0"].append(g0); arr["h"].append(h)
                arr["rho_rsmaplus"].append(np.asarray(best[2]["rho"], dtype=float))
                arr["pc_rsmaplus"].append(best[1])
                arr["sum_rsmaplus_scalar_bps"].append(best[0])
                arr["r0c_rsmaplus_scalar_bps"].append(float(best[2]["r_0c"]))
                arr["rp_rsmaplus_scalar_bps"].append(np.asarray(best[2]["r_p"], dtype=float))
                arr["rho_rsma02"].append(np.asarray(s02["rho"], dtype=float))
                arr["sum_rsma02_scalar_bps"].append(float(s02["sum_c"]))
                arr["rho_sdma"].append(np.asarray(sd["rho"], dtype=float))
                arr["sum_sdma_scalar_bps"].append(float(sd["sum_c"]))
                arr["rho_noma"].append(np.asarray(nm["rho"], dtype=float))
                arr["sum_noma_scalar_bps"].append(float(nm["sum_c"]))
                step += 1
                if (step % 60 == 0) or step == 1:
                    print(f"[prep {step:3d}] seed={seed} ep={ep} t={t} "
                          f"RSMA+={best[0]/1e6:7.2f} NOMA={nm['sum_c']/1e6:7.2f} "
                          f"SDMA={sd['sum_c']/1e6:7.2f} rsma02={s02['sum_c']/1e6:7.2f}", flush=True)
                env.channel.step(env.slot_s)
    for k in arr:
        arr[k] = np.asarray(arr[k])
    cache_path = os.path.join(out_dir, "cache.npz")
    np.savez_compressed(cache_path, **arr)
    print(f"[prep] saved {cache_path} shape={step} elapsed={time.time()-t0:.1f}s", flush=True)

    # --- sanity: make_channel 的范数/交叉干扰 ---
    g = arr["gamma0"]; h = arr["h"]
    norm_err = float(np.max(np.abs(np.sum(np.abs(h) ** 2, axis=(1, 2)) / g.sum(axis=1) - 1.0)))
    u = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1e-30)
    cross_vals = []
    for i in range(0, len(h), max(1, len(h) // 120)):
        S = np.abs(h[i].conj() @ u[i].T) ** 2 / g[i][:, None]
        K_ = h.shape[1]
        cross_vals.append(S[~np.eye(K_, dtype=bool)])
    cross = np.concatenate(cross_vals)
    sanity = {
        "n_steps": int(step),
        "n_cross_samples": int(cross.size),
        "h_norm_max_abs_rel_err": norm_err,
        "cross_interference_mean_over_gamma0": float(np.mean(cross)),
        "cross_interference_std_over_gamma0": float(np.std(cross)),
        "expected_1_over_M": 1.0 / float(p.M),
        "MRT_signal_gain_over_gamma0": 1.0,
        "note": "h_k=sqrt(gamma0_k)u_k/||u_k||；非目标私有 MRT 交叉干扰 E|h_k^H u_i|^2/gamma0_k=1/M；"
                "但单个 w0 不可能对所有 k 同时达到 |h_k^H w0|^2=p_c*gamma0_k（公共流信号项在标量模型中等增益）。",
    }
    scalar_summary = []
    for key, name in [
        ("sum_rsmaplus_scalar_bps", "PSCom-RSMA+ (24-pc x rho coord, scalar MRT)"),
        ("sum_rsma02_scalar_bps", "PSCom-RSMA(0.2) (scalar MRT)"),
        ("sum_noma_scalar_bps", "PSCom-NOMA (scalar MRT)"),
        ("sum_sdma_scalar_bps", "PSCom-SDMA (scalar MRT)"),
    ]:
        st = _stats(arr[key])
        pub = next((v for k, v in PUBLISHED_SCALAR.items() if k in key), None)
        scalar_summary.append({
            "name": name, "n": st["n"], "mean_bps": st["mean"], "std_bps": st["std"],
            "mean_mbps": st["mean"] / 1e6, "std_mbps": st["std"] / 1e6,
            "published_env_mean_bps": pub,
            "rel_diff_vs_published": None if pub is None else (st["mean"] - pub) / pub,
        })
    _write_csv(os.path.join(out_dir, "scalar_summary.csv"), scalar_summary)
    pc_counts = {str(float(v)): int(np.sum(arr["pc_rsmaplus"] == v))
                 for v in np.unique(arr["pc_rsmaplus"])}
    rho_stats = {}
    for key in ["rho_rsmaplus", "rho_rsma02", "rho_sdma", "rho_noma"]:
        vals, cnts = np.unique(np.round(arr[key], 5), return_counts=True)
        rho_stats[key] = {str(float(v)): int(c) for v, c in zip(vals, cnts)}
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": CONFIG, "K": K, "speed_kmh": args.speed, "seeds": seeds,
        "episodes": args.episodes, "episode_len": int(arr["seed"].size // (len(seeds) * args.episodes)),
        "n_steps": int(step), "elapsed_s": float(time.time() - t0),
        "h_seed_base": H_SEED_BASE,
        "pc_rsmaplus_counts": pc_counts,
        "rho_stats": rho_stats,
        "sanity": sanity,
        "scalar_summary": scalar_summary,
    }
    with open(os.path.join(out_dir, "prep_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[prep] scalar means (Mbps):")
    for row in scalar_summary:
        print(f"  {row['name']:<48s} {row['mean_mbps']:8.2f}  published={row['published_env_mean_bps']} "
              f"rel_diff={row['rel_diff_vs_published']}")
    print(f"[prep] pc counts={pc_counts}")
    print(f"[prep] rho stats={rho_stats}")
    print(f"[prep] sanity={sanity}")
    return cache_path


# ======================================================================
# Stage 2: 并行 W-opt（每个 (method, step chunk) 一个任务）
# ======================================================================
_CACHE = None


def _load_cache(cache_path):
    global _CACHE
    d = np.load(cache_path)
    _CACHE = {k: d[k] for k in d.files}


def _worker(task):
    method, indices, n_restarts, n_iter = task
    p = ZhaoParams()
    out = []
    for i in indices:
        i = int(i)
        g = np.asarray(_CACHE["gamma0"][i], dtype=float)
        h = np.asarray(_CACHE["h"][i], dtype=complex)
        seed = int(_CACHE["seed"][i]); ep = int(_CACHE["episode"][i]); t = int(_CACHE["t"][i])
        opt_seed = 1000 + seed * 100 + ep + 100000 * t
        row = {"method": method, "step": i, "seed": seed, "episode": ep, "t": t}
        t0 = time.time()
        if method in ("rsma_wopt_plus", "rsma_wopt_02"):
            if method == "rsma_wopt_plus":
                rho = np.asarray(_CACHE["rho_rsmaplus"][i], dtype=float)
                rho_c = float(_CACHE["pc_rsmaplus"][i])
                scalar = float(_CACHE["sum_rsmaplus_scalar_bps"][i])
            else:
                rho = np.asarray(_CACHE["rho_rsma02"][i], dtype=float)
                rho_c = 0.2
                scalar = float(_CACHE["sum_rsma02_scalar_bps"][i])
            mrt = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p)
            opt = zb.optimize(g, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                              n_restarts=n_restarts, n_iter=n_iter)
            row.update({
                "scalar_sum_c_bps": scalar,
                "rho_c_init": rho_c,
                "mrt_realized_sum_c_bps": mrt["sum_c"],
                "mrt_realized_feasible": mrt["feasible"],
                "mrt_realized_c_min_ok": mrt["c_min_ok"],
                "mrt_target": int(mrt.get("mrt_target", -1)),
                "wopt_sum_c_bps": opt["sum_c"],
                "wopt_feasible": opt["feasible"],
                "wopt_c_min_ok": opt["c_min_ok"],
                "wopt_min_c_bps": float(opt["c_min"]),
                "wopt_r0c_bps": float(opt["r_0c"]),
                "wopt_p_c_w": float(opt["p_c"]),
                "wopt_p_c_frac": float(opt["p_c"] / max(opt["tx_power"], 1e-12)),
                "wopt_power_w": float(opt["power_used"]),
                "wopt_repair_used": bool(opt["repair_used"]),
                "wopt_time_s": float(opt["time_s"]),
            })
        elif method == "sdma_wopt":
            rho = np.asarray(_CACHE["rho_sdma"][i], dtype=float)
            scalar = float(_CACHE["sum_sdma_scalar_bps"][i])
            mrt = zbb.mrt_sdma(g, h, rho, params=p)
            opt = zbb.optimize_sdma(g, rho, params=p, h=h, seed=opt_seed,
                                    n_restarts=n_restarts, n_iter=n_iter)
            row.update({
                "scalar_sum_c_bps": scalar,
                "rho_c_init": 0.0,
                "mrt_realized_sum_c_bps": mrt["sum_c"],
                "mrt_realized_feasible": mrt["feasible"],
                "mrt_realized_c_min_ok": mrt["c_min_ok"],
                "mrt_target": -1,
                "wopt_sum_c_bps": opt["sum_c"],
                "wopt_feasible": opt["feasible"],
                "wopt_c_min_ok": opt["c_min_ok"],
                "wopt_min_c_bps": float(opt["c_min"]),
                "wopt_r0c_bps": 0.0,
                "wopt_p_c_w": 0.0,
                "wopt_p_c_frac": 0.0,
                "wopt_power_w": float(opt["power_used"]),
                "wopt_repair_used": bool(opt["repair_used"]),
                "wopt_time_s": float(opt["time_s"]),
            })
        elif method == "noma_wopt":
            rho = np.asarray(_CACHE["rho_noma"][i], dtype=float)
            scalar = float(_CACHE["sum_noma_scalar_bps"][i])
            mrt = zbb.mrt_noma(g, h, rho, params=p)
            opt = zbb.optimize_noma(g, rho, params=p, h=h, seed=opt_seed,
                                    n_restarts=n_restarts, n_iter=n_iter)
            opt_rho = zbb.noma_rho_coord(p, h, opt["unit_dir"])
            row.update({
                "scalar_sum_c_bps": scalar,
                "rho_c_init": 1.0,
                "mrt_realized_sum_c_bps": mrt["sum_c"],
                "mrt_realized_feasible": mrt["feasible"],
                "mrt_realized_c_min_ok": mrt["c_min_ok"],
                "mrt_target": int(mrt.get("mrt_target", -1)),
                "wopt_sum_c_bps": opt["sum_c"],
                "wopt_feasible": opt["feasible"],
                "wopt_c_min_ok": opt["c_min_ok"],
                "wopt_min_c_bps": float(opt["c_min"]),
                "wopt_r0c_bps": float(opt["r_0c"]),
                "wopt_p_c_w": float(opt["p_c"]),
                "wopt_p_c_frac": 1.0,
                "wopt_power_w": float(opt["power_used"]),
                "wopt_repair_used": bool(opt["repair_used"]),
                "wopt_time_s": float(opt["time_s"]),
                "wopt_rho_sum_c_bps": opt_rho["sum_c"],
                "wopt_rho_feasible": opt_rho["feasible"],
                "wopt_rho_c_min_ok": opt_rho["c_min_ok"],
                "wopt_rho_min_c_bps": float(opt_rho["c_min"]),
                "wopt_rho_p_c_w": float(opt_rho["p_c"]),
                "wopt_rho_json": json.dumps([float(x) for x in opt_rho["rho"]]),
            })
        else:
            raise ValueError(method)
        row["worker_elapsed_s"] = float(time.time() - t0)
        out.append(row)
    return method, out


# ======================================================================
# Stage 3: 汇总 / 方案间对比
# ======================================================================
def stage_summarize(args):
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    rows = []
    with open(os.path.join(out_dir, "bench.csv"), "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("step", "seed", "episode", "t", "mrt_target"):
            r[k] = int(float(r.get(k, -1) or -1))
        for k in list(r.keys()):
            if k in ("method", "wopt_rho_json") or k.startswith("_") or k.endswith("_used") or r[k] in ("True", "False", ""):
                continue
            try:
                r[k] = float(r[k])
            except Exception:
                pass
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    summary, paired, by_seed = [], [], []
    for m in methods:
        sub = sorted([r for r in rows if r["method"] == m], key=lambda r: r["step"])
        n = len(sub)
        sc = np.array([float(r["scalar_sum_c_bps"]) for r in sub])
        mrt = np.array([float(r["mrt_realized_sum_c_bps"]) for r in sub])
        wo = np.array([float(r["wopt_sum_c_bps"]) for r in sub])
        d_sc = wo - sc
        d_mrt = wo - mrt
        rec = {
            "method": m, "label": METHOD_LABEL[m], "n": n,
            "scalar_mean_bps": float(sc.mean()), "scalar_std_bps": float(sc.std(ddof=1)),
            "scalar_mean_mbps": float(sc.mean() / 1e6), "scalar_std_mbps": float(sc.std(ddof=1) / 1e6),
            "mrt_realized_mean_bps": float(mrt.mean()), "mrt_realized_std_bps": float(mrt.std(ddof=1)),
            "mrt_realized_mean_mbps": float(mrt.mean() / 1e6),
            "mrt_realized_feasible_rate": float(np.mean([r["mrt_realized_feasible"] in (True, "True", 1, "1") for r in sub])),
            "wopt_mean_bps": float(wo.mean()), "wopt_std_bps": float(wo.std(ddof=1)),
            "wopt_mean_mbps": float(wo.mean() / 1e6), "wopt_std_mbps": float(wo.std(ddof=1) / 1e6),
            "wopt_median_mbps": float(np.median(wo) / 1e6),
            "wopt_min_mbps": float(wo.min() / 1e6), "wopt_max_mbps": float(wo.max() / 1e6),
            "wopt_feasible_rate": float(np.mean([r["wopt_feasible"] in (True, "True", 1, "1") for r in sub])),
            "wopt_c_min_ok_rate": float(np.mean([r["wopt_c_min_ok"] in (True, "True", 1, "1") for r in sub])),
            "wopt_repair_count": int(sum(1 for r in sub if r["wopt_repair_used"] in (True, "True", 1, "1"))),
            "wopt_mean_time_s": float(np.mean([r["wopt_time_s"] for r in sub])),
            "wopt_mean_power_w": float(np.mean([r["wopt_power_w"] for r in sub])),
            "wopt_mean_p_c_frac": float(np.mean([r["wopt_p_c_frac"] for r in sub])),
            "ratio_wopt_over_scalar": float(wo.mean() / sc.mean()),
            "ratio_wopt_over_mrt_realized": float(wo.mean() / mrt.mean()),
            "gain_pct_vs_scalar": float((wo.mean() / sc.mean() - 1.0) * 100.0),
            "gain_pct_vs_mrt_realized": float((wo.mean() / mrt.mean() - 1.0) * 100.0),
            "ratio_mrt_realized_over_scalar": float(mrt.mean() / sc.mean()),
        }
        if m == "noma_wopt":
            wr = np.array([float(r["wopt_rho_sum_c_bps"]) for r in sub])
            rec.update({
                "wopt_rho_mean_bps": float(wr.mean()), "wopt_rho_mean_mbps": float(wr.mean() / 1e6),
                "wopt_rho_std_mbps": float(wr.std(ddof=1) / 1e6),
                "wopt_rho_feasible_rate": float(np.mean([r["wopt_rho_feasible"] in (True, "True", 1, "1") for r in sub])),
                "wopt_rho_c_min_ok_rate": float(np.mean([r["wopt_rho_c_min_ok"] in (True, "True", 1, "1") for r in sub])),
                "wopt_rho_mean_p_c_w": float(np.mean([r["wopt_rho_p_c_w"] for r in sub])),
                "ratio_wopt_rho_over_scalar": float(wr.mean() / sc.mean()),
                "ratio_wopt_rho_over_mrt_realized": float(wr.mean() / mrt.mean()),
                "gain_pct_wopt_rho_vs_scalar": float((wr.mean() / sc.mean() - 1.0) * 100.0),
            })
        summary.append(rec)

        diff = {
            "method": m, "n": n,
            "wopt_minus_scalar_mean_mbps": float(d_sc.mean() / 1e6),
            "wopt_minus_scalar_std_mbps": float(d_sc.std(ddof=1) / 1e6),
            "wopt_minus_scalar_median_mbps": float(np.median(d_sc) / 1e6),
            "wopt_minus_scalar_min_mbps": float(d_sc.min() / 1e6),
            "wopt_minus_scalar_max_mbps": float(d_sc.max() / 1e6),
            "n_improved_vs_scalar": int(np.sum(d_sc > 0)), "n_degraded_vs_scalar": int(np.sum(d_sc < 0)),
            "wopt_minus_mrt_realized_mean_mbps": float(d_mrt.mean() / 1e6),
            "wopt_minus_mrt_realized_std_mbps": float(d_mrt.std(ddof=1) / 1e6),
            "n_improved_vs_mrt_realized": int(np.sum(d_mrt > 0)),
            "n_degraded_vs_mrt_realized": int(np.sum(d_mrt < 0)),
            "ratio_of_means_wopt_over_scalar": float(wo.mean() / sc.mean()),
            "ratio_of_means_wopt_over_mrt_realized": float(wo.mean() / mrt.mean()),
        }
        if m == "noma_wopt":
            wr = np.array([float(r["wopt_rho_sum_c_bps"]) for r in sub])
            diff["wopt_rho_minus_scalar_mean_mbps"] = float((wr - sc).mean() / 1e6)
            diff["ratio_of_means_wopt_rho_over_scalar"] = float(wr.mean() / sc.mean())
            diff["wopt_rho_minus_wopt_mean_mbps"] = float((wr - wo).mean() / 1e6)
        paired.append(diff)

    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        for sd in sorted(set(int(r["seed"]) for r in sub)):
            ss = [r for r in sub if int(r["seed"]) == sd]
            sc = np.array([float(r["scalar_sum_c_bps"]) for r in ss])
            mrt = np.array([float(r["mrt_realized_sum_c_bps"]) for r in ss])
            wo = np.array([float(r["wopt_sum_c_bps"]) for r in ss])
            rec = {"method": m, "seed": sd, "n": len(ss),
                   "scalar_mean_mbps": float(sc.mean() / 1e6),
                   "mrt_realized_mean_mbps": float(mrt.mean() / 1e6),
                   "wopt_mean_mbps": float(wo.mean() / 1e6),
                   "wopt_std_mbps": float(wo.std(ddof=1) / 1e6),
                   "ratio_wopt_over_scalar": float(wo.mean() / sc.mean()),
                   "ratio_wopt_over_mrt_realized": float(wo.mean() / mrt.mean())}
            if m == "noma_wopt":
                wr = np.array([float(r["wopt_rho_sum_c_bps"]) for r in ss])
                rec["wopt_rho_mean_mbps"] = float(wr.mean() / 1e6)
            by_seed.append(rec)

    _write_csv(os.path.join(out_dir, "summary.csv"), summary)
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), paired)
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # --- 方案间对比（W-opt 下 RSMA+ vs SDMA vs NOMA；同 480 步配对）---
    by = {}
    for m in methods:
        sub = sorted([r for r in rows if r["method"] == m], key=lambda r: r["step"])
        by[m] = {int(r["step"]): r for r in sub}
    scheme = []
    pairs = [("rsma_wopt_plus", "sdma_wopt"), ("rsma_wopt_plus", "noma_wopt"),
             ("noma_wopt", "sdma_wopt")]
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        steps = sorted(set(by[a]) & set(by[b]))
        va = np.array([float(by[a][s]["wopt_sum_c_bps"]) for s in steps])
        vb = np.array([float(by[b][s]["wopt_sum_c_bps"]) for s in steps])
        sa = np.array([float(by[a][s]["scalar_sum_c_bps"]) for s in steps])
        sb = np.array([float(by[b][s]["scalar_sum_c_bps"]) for s in steps])
        ma = np.array([float(by[a][s]["mrt_realized_sum_c_bps"]) for s in steps])
        mb = np.array([float(by[b][s]["mrt_realized_sum_c_bps"]) for s in steps])
        scheme.append({
            "comparison": f"{a} vs {b}", "n": len(steps),
            "a_wopt_mean_mbps": float(va.mean() / 1e6), "b_wopt_mean_mbps": float(vb.mean() / 1e6),
            "wopt_ratio_a_over_b": float(va.mean() / vb.mean()),
            "wopt_gap_pct_a_over_b": float((va.mean() / vb.mean() - 1.0) * 100.0),
            "wopt_a_higher_steps": int(np.sum(va > vb)), "wopt_a_lower_steps": int(np.sum(va < vb)),
            "a_scalar_mean_mbps": float(sa.mean() / 1e6), "b_scalar_mean_mbps": float(sb.mean() / 1e6),
            "scalar_ratio_a_over_b": float(sa.mean() / sb.mean()),
            "scalar_gap_pct_a_over_b": float((sa.mean() / sb.mean() - 1.0) * 100.0),
            "a_mrt_realized_mean_mbps": float(ma.mean() / 1e6),
            "b_mrt_realized_mean_mbps": float(mb.mean() / 1e6),
            "mrt_realized_ratio_a_over_b": float(ma.mean() / mb.mean()),
        })
    _write_csv(os.path.join(out_dir, "scheme_compare.csv"), scheme)
    print("\n=== summary (Mbps) ===")
    for s in summary:
        print(f"{s['method']:<18s} scalar={s['scalar_mean_mbps']:8.2f} "
              f"MRT-real={s['mrt_realized_mean_mbps']:8.2f} Wopt={s['wopt_mean_mbps']:8.2f} "
              f"Wopt/scalar={s['ratio_wopt_over_scalar']:.3f} Wopt/MRT-real={s['ratio_wopt_over_mrt_realized']:.3f} "
              f"feas={s['wopt_feasible_rate']:.3f} cmin={s['wopt_c_min_ok_rate']:.3f} repair={s['wopt_repair_count']}")
    print("\n=== scheme compare ===")
    for s in scheme:
        print(s)
    return summary, paired, scheme


def stage_budget(args):
    """在均匀抽样的 32 个 step 上，用 8 restart × 600 iter 完整预算复核 4×300 的偏差。"""
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    cache_path = os.path.join(out_dir, "cache.npz")
    with np.load(cache_path) as d:
        n_total = int(d["gamma0"].shape[0])
    with open(os.path.join(out_dir, "bench.csv"), "r", encoding="utf-8-sig", newline="") as f:
        rec_rows = list(csv.DictReader(f))
    recorded = {(r["method"], int(float(r["step"]))): r for r in rec_rows}
    n = args.budget_n
    sel = sorted(set(int(round(i * (n_total - 1) / max(n - 1, 1))) for i in range(n)))
    methods = [m for m in args.methods.split(",") if m]
    tasks = []
    for m in methods:
        for st in range(0, len(sel), 4):
            tasks.append((m, sel[st:st + 4], args.budget_restarts, args.budget_iters))
    print(f"[budget] steps={len(sel)} methods={methods} tasks={len(tasks)} "
          f"budget={args.budget_restarts}x{args.budget_iters}", flush=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                             initargs=(cache_path,)) as ex:
        futs = [ex.submit(_worker, task) for task in tasks]
        for fut in as_completed(futs):
            _, out = fut.result()
            rows.extend(out)
    out_rows = []
    for r in rows:
        m = r["method"]; st = int(r["step"])
        rec = recorded.get((m, st))
        if rec is None:
            continue
        rec_w = float(rec["wopt_sum_c_bps"]); full_w = float(r["wopt_sum_c_bps"])
        out_rows.append({
            "method": m, "step": st, "seed": r["seed"],
            "recorded_4x300_bps": rec_w, "full_8x600_bps": full_w,
            "ratio_full_over_recorded": full_w / rec_w,
            "rel_diff": (full_w - rec_w) / rec_w,
            "recorded_feasible": rec["wopt_feasible"], "full_feasible": r["wopt_feasible"],
            "recorded_c_min_ok": rec["wopt_c_min_ok"], "full_c_min_ok": r["wopt_c_min_ok"],
        })
    out_rows.sort(key=lambda r: (r["method"], r["step"]))
    _write_csv(os.path.join(out_dir, "budget_check.csv"), out_rows)
    print(f"[budget] n={len(out_rows)} elapsed={time.time()-t0:.1f}s")
    for m in methods:
        sub = [r for r in out_rows if r["method"] == m]
        if not sub:
            continue
        ratio = np.array([r["ratio_full_over_recorded"] for r in sub])
        rel = np.array([r["rel_diff"] for r in sub])
        print(f"  {m:<18s} full/recorded mean={ratio.mean():.4f} min={ratio.min():.4f} "
              f"max={ratio.max():.4f} mean_abs_rel={np.mean(np.abs(rel)):.4f}")
    info = {}
    ip = os.path.join(out_dir, "run_info.json")
    if os.path.exists(ip):
        with open(ip, "r", encoding="utf-8") as f:
            info = json.load(f)
    info["budget_validation"] = {
        "n_steps": len(sel), "steps": sel,
        "recorded_budget": "4x300", "full_budget": f"{args.budget_restarts}x{args.budget_iters}",
        "per_method": {},
    }
    for m in methods:
        sub = [r for r in out_rows if r["method"] == m]
        if sub:
            ratio = np.array([r["ratio_full_over_recorded"] for r in sub])
            rel = np.array([r["rel_diff"] for r in sub])
            info["budget_validation"]["per_method"][m] = {
                "n": len(sub), "mean_ratio_full_over_recorded": float(ratio.mean()),
                "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max()),
                "mean_abs_rel_diff": float(np.mean(np.abs(rel))),
                "max_abs_rel_diff": float(np.max(np.abs(rel))),
            }
    with open(ip, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "run", "summarize", "budget", "all"], default="all")
    ap.add_argument("--tag", default="zhao_beam_fair")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--n-restarts", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke: 只跑前 N 步")
    ap.add_argument("--budget-n", type=int, default=32)
    ap.add_argument("--budget-restarts", type=int, default=8)
    ap.add_argument("--budget-iters", type=int, default=600)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    if args.stage in ("prep", "all"):
        stage_prep(args)
    if args.stage in ("run", "all"):
        cache_path = os.path.join(out_dir, "cache.npz")
        if not os.path.exists(cache_path):
            raise SystemExit("cache.npz 不存在；先 --stage prep")
        with np.load(cache_path) as d:
            n_total = int(d["gamma0"].shape[0])
        n_run = n_total if args.max_steps <= 0 else min(args.max_steps, n_total)
        methods = [m for m in args.methods.split(",") if m]
        tasks = []
        for m in methods:
            for st in range(0, n_run, args.chunk):
                tasks.append((m, list(range(st, min(st + args.chunk, n_run))),
                              args.n_restarts, args.n_iter))
        print(f"[run] {len(tasks)} tasks methods={methods} steps={n_run} workers={args.workers} "
              f"budget={args.n_restarts}x{args.n_iter}", flush=True)
        rows = []
        done_steps = 0
        t_run = time.time()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                                 initargs=(cache_path,)) as ex:
            futs = [ex.submit(_worker, task) for task in tasks]
            for fut in as_completed(futs):
                method, out = fut.result()
                rows.extend(out)
                done_steps += len(out)
                print(f"[run] {done_steps}/{len(tasks) and n_run * len(methods)} rows "
                      f"(last {method} n={len(out)}) elapsed={time.time()-t_run:.1f}s", flush=True)
        rows.sort(key=lambda r: (r["method"], r["step"]))
        bench_path = os.path.join(out_dir, "bench.csv")
        _write_csv(bench_path, rows)
        print(f"[run] saved {bench_path} ({len(rows)} rows) elapsed={time.time()-t_run:.1f}s", flush=True)
    if args.stage in ("summarize", "all"):
        summary, paired, scheme = stage_summarize(args)
        info_path = os.path.join(out_dir, "run_info.json")
        info = {}
        if os.path.exists(info_path):
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
        prep_path = os.path.join(out_dir, "prep_info.json")
        if os.path.exists(prep_path):
            with open(prep_path, "r", encoding="utf-8") as f:
                info["prep"] = json.load(f)
        info.update({
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": float(time.time() - t_start),
            "args": vars(args),
            "config": CONFIG,
            "protocol": "V2X highway-LOS; K=8, v=50 km/h, seeds 2000-2003, 4 episodes × 30 steps = 480; "
                        "same gamma0/h/step index; rho per scheme from its repaired scalar MRT solver "
                        "(RSMA+: 24-pc grid x rho coord; RSMA(0.2): rho coord pc=0.2; SDMA/NOMA: zhao_baselines "
                        "solve_sdma/solve_noma rho coord); W-opt budget 4 restarts x 300 Adam (same as old zhao_beam_full), "
                        "1 MRT init + 3 random; repair if all infeasible.",
            "budget": {"n_restarts": args.n_restarts, "n_iter": args.n_iter},
            "scalar_vs_published": {k: v for k, v in PUBLISHED_SCALAR.items()},
            "summary": summary, "paired_diff": paired, "scheme_compare": scheme,
        })
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
    if args.stage == "budget":
        stage_budget(args)
    print(f"[done] total elapsed={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
