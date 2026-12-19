# -*- coding: utf-8 -*-
"""zhao_orig_sca_fair.py —— Zhao 原设置（K=4, M=8, Pmax=1 W, B=10 MHz）下补齐 V4 的缺口：

  1) 原设置 480 步的 SCA 基线（同一 `zhao_orig_fixed/cache.npz` 的 h，同各方案 rho/P_tx）：
       RSMA-SCA (Alg 2, eq.(43))、SDMA-SCA、NOMA-SCA，并附 NonSem-SCA（rho=1, p_comp=0 的
       RSMA-SCA 特例，仅作补充；NonSem 的 W-opt 才属必做项）。
       另做同 h 的 MRT-realized（RSMA 用 rho_c=0.5 初值，与 zhao_alg3_K4 一致；SDMA/NOMA/NonSem
       用各自定义）与标量 MRT（cache 内规划值）对照。
  2) 原设置 NonSem W-opt：rho=1、p_comp=0（ZhaoParams(M=8, p0=0.0)）、P_tx=1.0 W；
       W 为 (K+1, M) 公共+私有波束，预算 4 restarts × 300 Adam，同 h、同 opt_seed 公式；
       同 h 的 MRT-realized（rho_c=pc_nonsem=0.4）与标量值 9.848e7 bps 对照。
  3) 原设置 RSMA(0.2) W-opt：rho=rho_rsma02（全 0.25）、rho_c_init=0.2、P_comp=0.062 W、
       P_tx=0.938 W，预算 4×300；与 RSMA+ W-opt（1286.62）同问题对照。
       另可选 `rsma02_wopt_plusinit`：用 RSMA+ 每步选中的 p_c 作 MRT 初值，验证与 RSMA+ W-opt
       逐点一致（同一 rho、同一问题，仅 MRT 初值不同）。
  4) 汇总、配对差、seed 级配对 t、与既有 W-opt / 标量 / MRT-realized 的对照表。

只新增本脚本；不改 `src/zhao.py` / `zhao_sca.py` / `zhao_beam.py` / `zhao_beam_baselines.py` /
`zhao_baselines.py` / `zhao_orig_fixed.py` 等既有文件；不 commit。

用法（在 code/ 下，$env:PYTHONIOENCODING='utf-8'）：
  python scripts/zhao_orig_sca_fair.py --stage all --workers 10
  python scripts/zhao_orig_sca_fair.py --stage sca --workers 10
  python scripts/zhao_orig_sca_fair.py --stage wopt --workers 10 --wopt-methods nonsem_wopt,rsma02_wopt
  python scripts/zhao_orig_sca_fair.py --stage summarize
  # smoke（只跑前 N 步）：
  python scripts/zhao_orig_sca_fair.py --stage all --max-steps 8 --tag zhao_orig_sca_fair_smoke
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

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
for _p in (HERE, CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_sca as zs  # noqa: E402

REF_DIR = os.path.join(CODE_DIR, "results", "zhao_orig_fixed")
CACHE_PATH = os.path.join(REF_DIR, "cache.npz")

SCA_SINGLE_METHODS = ("rsma_sca", "sdma_sca", "noma_sca", "noma_sca_wc", "nonsem_sca")
SCA_MS_METHODS = ("rsma_sca_ms", "sdma_sca_ms", "nonsem_sca_ms")
SCA_METHODS = SCA_SINGLE_METHODS + SCA_MS_METHODS
WOPT_METHODS = ("nonsem_wopt", "rsma02_wopt", "rsma02_wopt_plusinit")
SCA_KW = dict(max_iter=30, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6, solver="CLARABEL")
NOMA_START_NAMES = ("best_mrt", "mrt_weakest", "sum_unit", "sum_invsqrt")

METHOD_LABEL = {
    "rsma_sca": "PSCom-RSMA(0.2) SCA (rho=0.25; Alg2 eq.(43), W0=MRT rho_c=0.5)",
    "sdma_sca": "PSCom-SDMA SCA (rho=0.25; private beams only)",
    "noma_sca": "PSCom-NOMA SCA (rho=[.7,.7,.7,.25]; common beam only; 4 starts, best feasible)",
    "noma_sca_wc": "PSCom-NOMA SCA, well-conditioned max-min reformulation (same objective; CLARABEL; 1 start)",
    "nonsem_sca": "NonSem SCA (rho=1, p_comp=0; RSMA-SCA special case, supplementary)",
    "rsma_sca_ms": "PSCom-RSMA(0.2) SCA multi-start (MRT rho_c=0.5/0.2/0.3; best feasible)",
    "sdma_sca_ms": "PSCom-SDMA SCA multi-start (MRT + ZF + 3 random beams; best feasible)",
    "nonsem_sca_ms": "NonSem SCA multi-start (MRT rho_c=0.4/0.2/0.1; best feasible)",
    "nonsem_wopt": "NonSem W-opt (rho=1, p_comp=0, Ptx=1 W; common+private W; 4x300)",
    "rsma02_wopt": "PSCom-RSMA(0.2) W-opt (rho=0.25, rho_c_init=0.2; 4x300)",
    "rsma02_wopt_plusinit": "PSCom-RSMA(0.2) W-opt with RSMA+ per-step pc as MRT init (same rho; equivalence check)",
}


# ======================================================================
# I/O 与统计
# ======================================================================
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
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"),
                "min": float("nan"), "max": float("nan"), "p05": float("nan"), "p95": float("nan")}
    return {
        "n": int(v.size), "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
        "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
    }


def _as_bool(x):
    return x in (True, "True", 1, "1", 1.0)


def _as_float(x, default=float("nan")):
    try:
        v = float(x)
        return v
    except Exception:
        return default


def _read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_bench_numeric(path):
    rows = _read_csv(path)
    for r in rows:
        for k in ("step", "seed", "episode", "t", "mrt_target"):
            if k in r and r[k] not in ("", None):
                try:
                    r[k] = int(float(r[k]))
                except Exception:
                    pass
        for k in list(r.keys()):
            if k in ("method", "rho_json", "wopt_rho_json", "rho_c_init_str",
                     "last_status", "best_start", "start_summary_json") or r[k] in ("True", "False", ""):
                if r[k] == "True":
                    r[k] = True
                elif r[k] == "False":
                    r[k] = False
                continue
            try:
                r[k] = float(r[k])
            except Exception:
                pass
    return rows


def _paired_t(a, b, steps=None):
    """seed 级配对 t（n=4 seeds）。a,b 与 steps 对齐；先按 seed 求均值再配对。"""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if steps is None:
        step_arr = np.arange(a.size)
    else:
        step_arr = np.asarray(steps, dtype=int)
    seed_arr = np.asarray(_CACHE["seed"])[step_arr]
    seeds = [s for s in (_CUR_SEEDS if _CUR_SEEDS is not None else np.unique(seed_arr))
             if np.any(seed_arr == s)]
    am = np.array([float(np.mean(a[seed_arr == s])) for s in seeds])
    bm = np.array([float(np.mean(b[seed_arr == s])) for s in seeds])
    d = am - bm
    out = {"n_seeds": int(d.size), "mean_diff_bps": float(d.mean()),
           "rel_diff_pct": float((a.mean() / b.mean() - 1.0) * 100.0) if b.mean() else float("nan")}
    if d.size >= 2 and float(np.std(d, ddof=1)) > 0:
        try:
            from scipy import stats
            tt = stats.ttest_rel(am, bm)
            out["t"] = float(tt.statistic); out["p"] = float(tt.pvalue)
        except Exception:
            out["t"] = float(d.mean() / (np.std(d, ddof=1) / np.sqrt(d.size)))
            out["p"] = float("nan")
    else:
        out["t"] = float("nan"); out["p"] = float("nan")
    out["seed_mean_a_mbps"] = [float(x / 1e6) for x in am]
    out["seed_mean_b_mbps"] = [float(x / 1e6) for x in bm]
    return out


def _paired(a, b, name, label, steps=None):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = a - b
    g = (a / np.maximum(np.abs(b), 1e-12) - 1.0) * 100.0
    st, gst = _stats(d), _stats(g)
    tt = _paired_t(a, b, steps=steps)
    return {
        "pair": name, "label": label, "n": int(len(d)),
        "diff_mean_mbps": st["mean"], "diff_std_mbps": st["std"],
        "diff_median_mbps": st["median"], "diff_min_mbps": st["min"],
        "diff_max_mbps": st["max"], "diff_p05_mbps": st["p05"], "diff_p95_mbps": st["p95"],
        "gain_mean_pct": gst["mean"], "gain_std_pct": gst["std"],
        "gain_median_pct": gst["median"], "gain_min_pct": gst["min"], "gain_max_pct": gst["max"],
        "n_improved": int(np.sum(d > 1e-6)), "n_degraded": int(np.sum(d < -1e-6)),
        "n_equal": int(np.sum(np.abs(d) <= 1e-6)),
        "ratio_of_means": float(np.mean(a) / np.mean(b)),
        "seed_t": tt["t"], "seed_p": tt["p"],
        "seed_mean_a_mbps": json.dumps(tt["seed_mean_a_mbps"]),
        "seed_mean_b_mbps": json.dumps(tt["seed_mean_b_mbps"]),
    }


# ======================================================================
# cache
# ======================================================================
_CACHE = None
_CUR_SEEDS = None


def _load_cache(path):
    global _CACHE, _CUR_SEEDS
    d = np.load(path, allow_pickle=False)
    _CACHE = {k: d[k] for k in d.files}
    _CUR_SEEDS = np.unique(_CACHE["seed"])


def _resolve_cache_path(tag):
    p = os.path.join(CODE_DIR, "results", tag, "cache.npz")
    return p if os.path.exists(p) else CACHE_PATH


# ======================================================================
# SCA helpers
# ======================================================================
def _noma_candidates(h, rho, params, Ptx):
    """NOMA 的 3 个确定性初始波束：最弱用户 MRT、等权单位方向之和、1/sqrt(gamma0) 加权和。"""
    h = np.asarray(h, dtype=complex)
    g = np.sum(np.abs(h) ** 2, axis=1)
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    cands = []
    j = int(np.argmin(g))
    cands.append(("mrt_weakest", np.sqrt(Ptx) * hn[j]))
    v = hn.sum(axis=0)
    cands.append(("sum_unit", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    wgt = 1.0 / np.sqrt(np.maximum(g, 1e-12))
    v = (hn * wgt[:, None]).sum(axis=0)
    cands.append(("sum_invsqrt", np.sqrt(Ptx) * v / max(float(np.linalg.norm(v)), 1e-30)))
    return cands


def _run_noma_multistart(h, rho, params, problem, max_iter=30, tol=1e-4, patience=2,
                         solver_tol=1e-6, include_best_mrt=True):
    """4 个确定性初值（best_mrt + 3 个）分别跑 NOMA-SCA，取可行且 sum_c 最大者。"""
    Ptx = params.P_max - params.p0 * float(np.sum(params.load(rho)))
    cands = []
    if include_best_mrt:
        w0_best, _ = zs._mrt_noma_init(h, rho, params, Ptx, 1.0)
        cands.append(("best_mrt", w0_best))
    cands += _noma_candidates(h, rho, params, Ptx)
    results, t0 = [], time.time()
    for name, w0 in cands:
        o = zs.noma_sca_solve(h, rho, params=params, problem=problem, W0=w0,
                              max_iter=max_iter, tol=tol, patience=patience,
                              margin_bps=0.0, cmin_margin_bps=0.0,
                              solver_tol=solver_tol, verbose=False)
        o["start_name"] = name
        results.append(o)
    feas = [o for o in results if o["feasible"]]
    best = max(feas, key=lambda o: o["sum_c_mbps"]) if feas else max(results, key=lambda o: o["sum_c_mbps"])
    out = dict(best)
    out["n_starts"] = len(results)
    out["n_feasible_starts"] = len(feas)
    out["start_name"] = best["start_name"]
    out["time_s_total_starts"] = float(time.time() - t0)
    out["starts"] = [{
        "name": o["start_name"], "sum_c_mbps": float(o["sum_c_mbps"]),
        "feasible": bool(o["feasible"]), "c_min_ok": bool(o["c_min_ok"]),
        "r_0c_mbps": float(o["r_0c"]) / 1e6,
        "n_iter": int(o["n_iter"]), "converged": bool(o["converged"]),
        "init_sum_c_mbps": float(o["history"][0]["sum_c_mbps"]),
        "time_s": float(o["time_s"]),
    } for o in results]
    return out


def _noma_wc_sca_solve(h, rho, params, max_iter=30, tol=1e-4, patience=2,
                       W0=None, sigma2=1.0, margin_mbps=0.001):
    """Well-conditioned NOMA-SCA（max-min 速率等价形式；因 zhao_sca.noma_sca_solve 的
    (42) 在 K=4/M=8 高 SNR 下 beta0=1、delta0=|z|^2~2.5e4 时 CLARABEL 首解全部失败）。

    对 NOMA（无私有流），r_k = B/ln2 * ln(1 + |h_k^H w0|^2)。用凸下界
        |z_k|^2 >= 2 Re(z_k0^* z_k) - |z_k0|^2,
        ln(1+x) 递增 ⇒ ln(1+|z_k|^2) >= ln(1 + 2Re(z_k0^* z_k) - |z_k0|^2),
    每轮解 max t s.t. t <= B/ln2 * ln(1 + 2Re(z_k0^* z_k) - |z_k0|^2), ||w0||^2<=Ptx。
    在 NOMA 的 a 分配规则下（余额给 1/rho 最大者），Σc 是 r_0c 的严格增仿射函数，
    故 max-min t 与 max Σa/rho 等价。解出 w0 后用 `zhao_sca.evaluate_noma` 精确重算。
    """
    import cvxpy as cp
    t_start = time.time()
    p = params
    h = np.asarray(h, dtype=complex)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K, M = h.shape
    Ptx = float(p.P_max - p.p0 * float(np.sum(p.load(rho))))
    if W0 is None:
        w0, _ = zs._mrt_noma_init(h, rho, p, Ptx, sigma2)
    else:
        w0 = np.asarray(W0, dtype=complex).reshape(-1).copy()
    w_init = w0.copy()
    ev0 = zs.evaluate_noma(h, w0, rho, p, sigma2)
    history = [{"iter": 0, "sum_c_mbps": float(ev0["sum_c_mbps"]),
                "feasible": bool(ev0["feasible"]), "t_mbps": float(ev0["r_0c"]) / 1e6}]
    best, best_w, best_row = dict(ev0), w0.copy(), history[0]
    converged, small = False, 0
    prev_exact = prev_t = None
    last_status = None
    solve_wall = 0.0
    tmin = float(p.c_min) / 1e6 * float(np.sum(rho)) + float(margin_mbps)
    Bm = float(p.B_hz) / 1e6
    for it in range(1, int(max_iter) + 1):
        wv = cp.Variable(M, complex=True)
        t = cp.Variable()
        cons = [cp.sum_squares(cp.real(wv)) + cp.sum_squares(cp.imag(wv)) <= Ptx,
                t >= float(tmin)]
        for k in range(K):
            z0 = complex(h[k].conj() @ w0)
            lin = 2.0 * cp.real(np.conj(z0) * (h[k].conj() @ wv)) - (abs(z0) ** 2)
            cons.append(t <= (Bm / np.log(2.0)) * cp.log(1.0 + lin))
        prob = cp.Problem(cp.Maximize(t), cons)
        t_solve = time.time()
        try:
            prob.solve(solver="CLARABEL")
        except Exception as e:  # pragma: no cover
            last_status = f"{type(e).__name__}: {e}"
            break
        solve_wall += time.time() - t_solve
        st = prob.status
        if st not in ("optimal", "optimal_inaccurate"):
            last_status = f"status={st}"
            break
        last_status = st
        wn = np.asarray(wv.value, dtype=complex).reshape(-1)
        evn = zs.evaluate_noma(h, wn, rho, p, sigma2)
        tval = float(prob.value)
        row = {"iter": it, "sum_c_mbps": float(evn["sum_c_mbps"]),
               "feasible": bool(evn["feasible"]), "t_mbps": tval,
               "sca_obj_mbps": tval}
        history.append(row)
        if evn["feasible"] and ((not best["feasible"]) or evn["sum_c_mbps"] > best["sum_c_mbps"]):
            best, best_w, best_row = dict(evn), wn.copy(), row
        if prev_exact is not None:
            rel_e = abs(evn["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
            rel_t = abs(tval - prev_t) / max(abs(prev_t), 1e-15) if prev_t is not None else 1.0
            if rel_e < tol and rel_t < tol:
                small += 1
            else:
                small = 0
            if small >= int(patience):
                converged = True
                w0 = wn
                break
        prev_exact, prev_t = evn["sum_c_mbps"], tval
        w0 = wn
    final_eval = zs.evaluate_noma(h, best_w, rho, p, sigma2)
    out = dict(final_eval)
    out.update({
        "method": "noma_sca_wc", "sum_c_bps": final_eval["sum_c"],
        "sum_c_mbps": final_eval["sum_c_mbps"],
        "n_iter": int(len(history) - 1), "converged": bool(converged),
        "tol": float(tol), "patience": int(patience),
        "margin_bps": 0.0, "cmin_margin_bps": 0.0,
        "solver": "CLARABEL", "solver_tol": 1e-8,
        "is_dcp": True, "is_dpp": False,
        "Pcomp_w": float(final_eval["P_comp"]), "Ptx_w": float(Ptx),
        "sigma2": float(sigma2),
        "W_sca": best_w.reshape(1, M),
        "W_init": w_init.reshape(1, M),
        "best_iter": int(best_row["iter"]), "history": history,
        "last_status": last_status, "solve_wall_s": float(solve_wall),
        "time_s": float(time.time() - t_start),
    })
    return out


def _last_rels(hist):
    if len(hist) < 2:
        return None, None
    a, b = hist[-2], hist[-1]
    sa = a.get("sca_obj_mbps"); sb = b.get("sca_obj_mbps")
    rs = abs(sb - sa) / max(abs(sa), 1e-15) if sa is not None and sb is not None else None
    re_ = abs(b["sum_c_mbps"] - a["sum_c_mbps"]) / max(abs(a["sum_c_mbps"]), 1e-15)
    return (None if rs is None else float(rs)), float(re_)


def _sca_common_fields(out):
    rs, re_ = _last_rels(out["history"])
    return {
        "n_iter": int(out["n_iter"]), "converged": bool(out["converged"]),
        "best_iter": int(out.get("best_iter", 0)),
        "init_sum_c_mbps": float(out["history"][0]["sum_c_mbps"]),
        "time_s": float(out["time_s"]),
        "solve_wall_s": float(out.get("solve_wall_s", float("nan"))),
        "last_rel_surr": rs, "last_rel_exact": re_,
        "last_status": out.get("last_status", ""),
        "sum_c_mbps": float(out["sum_c_mbps"]),
        "feasible": bool(out["feasible"]), "c_min_ok": bool(out["c_min_ok"]),
        "a_feasible": bool(out.get("a_feasible", True)),
        "power_ok": bool(out.get("power_ok", True)),
        "power_used_w": float(out["power_used"]),
        "tx_power_w": float(out["tx_power"]),
        "p_comp_w": float(out["P_comp"]),
        "p_c_frac": float(out["p_c"] / max(out["tx_power"], 1e-30)),
        "r0c_mbps": float(out["r_0c"]) / 1e6,
        "min_c_mbps": float(out["c_min"]) / 1e6,
        "a_slack_mbps": float(out["a_slack"]) / 1e6,
        "is_dcp": bool(out.get("is_dcp", True)), "is_dpp": bool(out.get("is_dpp", True)),
    }


# ======================================================================
# Stage 1: SCA（按方法分 chunk 并行）
# ======================================================================
def _sca_worker(task):
    method, indices = task
    p = ZhaoParams(M=8)
    out = []
    for i in indices:
        i = int(i)
        g = np.asarray(_CACHE["gamma0"][i], dtype=float)
        h = np.asarray(_CACHE["h"][i], dtype=complex)
        seed = int(_CACHE["seed"][i]); ep = int(_CACHE["episode"][i]); t = int(_CACHE["t"][i])
        row = {"method": method, "step": i, "seed": seed, "episode": ep, "t": t}
        t0 = time.time()
        if method == "rsma_sca":
            rho = np.asarray(_CACHE["rho_rsma02"][i], dtype=float)
            rho_c = 0.5
            mr = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p)
            problem = zs.RSMASCAProblem(4, 8, p.B_hz, 1.0)
            res = zs.sca_solve(h, rho, params=p, W0=mr["W"], problem=problem,
                               max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                               patience=SCA_KW["patience"], margin_bps=SCA_KW["margin_bps"],
                               cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                               solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
            scalar = float(_CACHE["sum_rsma02_scalar_bps"][i])
            row["W_sca"] = res["W_sca"]
        elif method == "sdma_sca":
            rho = np.asarray(_CACHE["rho_sdma"][i], dtype=float)
            rho_c = 0.0
            mr = zs.mrt_sdma(h, rho, params=p)
            problem = zs.SDMASCAProblem(4, 8, p.B_hz, 1.0)
            res = zs.sdma_sca_solve(h, rho, params=p, problem=problem,
                                    max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                    patience=SCA_KW["patience"], margin_bps=0.0,
                                    cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                                    solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
            scalar = float(_CACHE["sum_sdma_scalar_bps"][i])
            row["W_sca"] = res["W_sca"]
        elif method == "noma_sca":
            rho = np.asarray(_CACHE["rho_noma"][i], dtype=float)
            rho_c = 1.0
            mr = zs.mrt_noma(h, rho, params=p)
            problem = zs.NOMASCAProblem(4, 8, p.B_hz, 1.0)
            res = _run_noma_multistart(h, rho, p, problem,
                                       max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                       patience=SCA_KW["patience"],
                                       solver_tol=SCA_KW["solver_tol"], include_best_mrt=True)
            scalar = float(_CACHE["sum_noma_scalar_bps"][i])
            row["W_sca"] = res["W_sca"]
            row["n_starts"] = int(res["n_starts"])
            row["n_feasible_starts"] = int(res["n_feasible_starts"])
            row["best_start"] = res["start_name"]
            row["start_summary_json"] = json.dumps(res["starts"], ensure_ascii=False)
        elif method == "noma_sca_wc":
            rho = np.asarray(_CACHE["rho_noma"][i], dtype=float)
            rho_c = 1.0
            mr = zs.mrt_noma(h, rho, params=p)
            res = _noma_wc_sca_solve(h, rho, p, max_iter=SCA_KW["max_iter"],
                                     tol=SCA_KW["tol"], patience=SCA_KW["patience"])
            scalar = float(_CACHE["sum_noma_scalar_bps"][i])
            row["W_sca"] = res["W_sca"]
            row["n_starts"] = 1
            row["n_feasible_starts"] = 1 if res["feasible"] else 0
            row["best_start"] = "mrt_best"
            row["start_summary_json"] = "[]"
        elif method == "nonsem_sca":
            rho = np.asarray(_CACHE["rho_nonsem"][i], dtype=float)
            p_ns = ZhaoParams(M=8, p0=0.0)
            rho_c = float(_CACHE["pc_nonsem"][i])
            mr = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p_ns)
            problem = zs.RSMASCAProblem(4, 8, p_ns.B_hz, 1.0)
            res = zs.sca_solve(h, rho, params=p_ns, W0=mr["W"], problem=problem,
                               max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                               patience=SCA_KW["patience"], margin_bps=SCA_KW["margin_bps"],
                               cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                               solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
            scalar = float(_CACHE["sum_nonsem_scalar_bps"][i])
            row["W_sca"] = res["W_sca"]
        elif method == "rsma_sca_ms":
            rho = np.asarray(_CACHE["rho_rsma02"][i], dtype=float)
            scalar = float(_CACHE["sum_rsma02_scalar_bps"][i])
            starts, t_ms = [], time.time()
            for rc in (0.5, 0.2, 0.3):
                mr_s = zb.mrt_realized(g, h, rho, rho_c=rc, params=p)
                o = zs.sca_solve(h, rho, params=p, W0=mr_s["W"],
                                 max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                 patience=SCA_KW["patience"], margin_bps=SCA_KW["margin_bps"],
                                 cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                                 solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
                o["_start"] = f"mrt_rc{rc}"
                starts.append(o)
            feas = [o for o in starts if o["feasible"]]
            res = dict(max(feas, key=lambda o: o["sum_c_mbps"]) if feas
                       else max(starts, key=lambda o: o["sum_c_mbps"]))
            res["time_s"] = float(time.time() - t_ms)
            row["W_sca"] = res["W_sca"]
            row["n_starts"] = len(starts)
            row["n_feasible_starts"] = len(feas)
            row["best_start"] = res["_start"]
            row["start_summary_json"] = json.dumps([{
                "name": o["_start"], "sum_c_mbps": float(o["sum_c_mbps"]),
                "feasible": bool(o["feasible"]), "n_iter": int(o["n_iter"]),
                "converged": bool(o["converged"]), "time_s": float(o["time_s"])} for o in starts])
            mr = zb.mrt_realized(g, h, rho, rho_c=0.5, params=p)
            rho_c = 0.5
        elif method == "sdma_sca_ms":
            rho = np.asarray(_CACHE["rho_sdma"][i], dtype=float)
            scalar = float(_CACHE["sum_sdma_scalar_bps"][i])
            Ptx = float(p.P_max - p.p0 * float(np.sum(p.load(rho))))
            mr = zs.mrt_sdma(h, rho, params=p)
            cands = [("mrt", np.asarray(mr["W"], dtype=complex).copy())]
            try:
                Hzf = h.conj().T @ np.linalg.pinv(h @ h.conj().T)
                Hzf = Hzf / np.maximum(np.linalg.norm(Hzf, axis=0, keepdims=True), 1e-30) * np.sqrt(Ptx / 4.0)
                cands.append(("zf", Hzf.T.copy()))
            except Exception:
                pass
            for j in range(3):
                rng = np.random.default_rng(20261219 + 1000 * i + j)
                Wj = (rng.standard_normal((4, 8)) + 1j * rng.standard_normal((4, 8))) / np.sqrt(2.0)
                Wj = Wj * np.sqrt(Ptx / max(float(np.sum(np.abs(Wj) ** 2)), 1e-30))
                cands.append((f"rand{j}", Wj))
            starts, t_ms = [], time.time()
            for nm, W0 in cands:
                o = zs.sdma_sca_solve(h, rho, params=p, W0=W0,
                                      max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                      patience=SCA_KW["patience"], margin_bps=0.0,
                                      cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                                      solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
                o["_start"] = nm
                starts.append(o)
            feas = [o for o in starts if o["feasible"]]
            res = dict(max(feas, key=lambda o: o["sum_c_mbps"]) if feas
                       else max(starts, key=lambda o: o["sum_c_mbps"]))
            res["time_s"] = float(time.time() - t_ms)
            row["W_sca"] = res["W_sca"]
            row["n_starts"] = len(starts)
            row["n_feasible_starts"] = len(feas)
            row["best_start"] = res["_start"]
            row["start_summary_json"] = json.dumps([{
                "name": o["_start"], "sum_c_mbps": float(o["sum_c_mbps"]),
                "feasible": bool(o["feasible"]), "n_iter": int(o["n_iter"]),
                "converged": bool(o["converged"]), "time_s": float(o["time_s"])} for o in starts])
            rho_c = 0.0
        elif method == "nonsem_sca_ms":
            rho = np.asarray(_CACHE["rho_nonsem"][i], dtype=float)
            p_ns = ZhaoParams(M=8, p0=0.0)
            scalar = float(_CACHE["sum_nonsem_scalar_bps"][i])
            starts, t_ms = [], time.time()
            for rc in (0.4, 0.2, 0.1):
                mr_s = zb.mrt_realized(g, h, rho, rho_c=rc, params=p_ns)
                o = zs.sca_solve(h, rho, params=p_ns, W0=mr_s["W"],
                                 max_iter=SCA_KW["max_iter"], tol=SCA_KW["tol"],
                                 patience=SCA_KW["patience"], margin_bps=SCA_KW["margin_bps"],
                                 cmin_margin_bps=SCA_KW["cmin_margin_bps"],
                                 solver_tol=SCA_KW["solver_tol"], solver=SCA_KW["solver"])
                o["_start"] = f"mrt_rc{rc}"
                starts.append(o)
            feas = [o for o in starts if o["feasible"]]
            res = dict(max(feas, key=lambda o: o["sum_c_mbps"]) if feas
                       else max(starts, key=lambda o: o["sum_c_mbps"]))
            res["time_s"] = float(time.time() - t_ms)
            row["W_sca"] = res["W_sca"]
            row["n_starts"] = len(starts)
            row["n_feasible_starts"] = len(feas)
            row["best_start"] = res["_start"]
            row["start_summary_json"] = json.dumps([{
                "name": o["_start"], "sum_c_mbps": float(o["sum_c_mbps"]),
                "feasible": bool(o["feasible"]), "n_iter": int(o["n_iter"]),
                "converged": bool(o["converged"]), "time_s": float(o["time_s"])} for o in starts])
            mr = zb.mrt_realized(g, h, rho, rho_c=0.4, params=p_ns)
            rho_c = 0.4
        else:
            raise ValueError(method)
        row.update(_sca_common_fields(res))
        row["rho_c_init"] = float(rho_c)
        row["scalar_sum_c_mbps"] = scalar / 1e6
        row["mrt_realized_sum_c_mbps"] = float(mr["sum_c"]) / 1e6
        row["mrt_realized_feasible"] = bool(mr["feasible"])
        row["mrt_realized_c_min_ok"] = bool(mr.get("c_min_ok", True))
        row["rho_json"] = json.dumps([float(x) for x in rho])
        row["wall_s"] = float(time.time() - t0)
        out.append(row)
    return method, out


def stage_sca(args, ms=False):
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    cache_path = _resolve_cache_path(args.cache_tag)
    with np.load(cache_path) as d:
        n_total = int(d["gamma0"].shape[0])
    n_run = n_total if args.max_steps <= 0 else min(n_total, args.max_steps)
    methods = [m for m in (args.sca_ms_methods if ms else args.sca_methods).split(",") if m]
    chunk = int(args.sca_chunk)
    tasks = []
    for m in methods:
        for st in range(0, n_run, chunk):
            tasks.append((m, list(range(st, min(st + chunk, n_run)))))
    tagx = "sca_ms" if ms else "sca"
    print(f"[{tagx}] N={n_run} methods={methods} tasks={len(tasks)} workers={args.workers} "
          f"max_iter={SCA_KW['max_iter']} tol={SCA_KW['tol']} patience={SCA_KW['patience']} "
          f"margin_bps={SCA_KW['margin_bps']} cmin_margin_bps={SCA_KW['cmin_margin_bps']}", flush=True)
    rows = []
    W = {m: [] for m in methods}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                             initargs=(cache_path,)) as ex:
        futs = [ex.submit(_sca_worker, task) for task in tasks]
        for fut in as_completed(futs):
            m, out = fut.result()
            rows.extend(out)
            print(f"[{tagx}] done {m} n={len(out)} total={len(rows)}/{n_run*len(methods)} "
                  f"elapsed={time.time()-t_start:.1f}s", flush=True)
            for r in out:
                W[m].append((r["step"], r["W_sca"]))
    rows.sort(key=lambda r: (methods.index(r["method"]), r["step"]))
    for r in rows:
        r.pop("W_sca", None)
    bench_name = "bench_sca_ms.csv" if ms else "bench_sca.csv"
    _write_csv(os.path.join(out_dir, bench_name), rows)
    npz = {}
    for m in methods:
        W[m].sort(key=lambda x: x[0])
        if len(W[m]) == n_run:
            npz[f"W_{m}"] = np.stack([w for _, w in W[m]])
    if npz:
        np.savez_compressed(os.path.join(out_dir, "W_sca_ms.npz" if ms else "W_sca.npz"), **npz)
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": tagx, "cache": cache_path, "n_steps": n_run,
        "methods": methods, "sca_settings": SCA_KW,
        "noma_starts": list(NOMA_START_NAMES), "elapsed_s": float(time.time() - t_start),
    }
    with open(os.path.join(out_dir, "sca_ms_run_info.json" if ms else "sca_run_info.json"),
              "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[{tagx}] saved {bench_name} ({len(rows)} rows) elapsed={time.time()-t_start:.1f}s -> {out_dir}",
          flush=True)
    return rows


# ======================================================================
# Stage 2: W-opt（NonSem, RSMA(0.2)）
# ======================================================================
def _wopt_worker(task):
    method, indices, n_restarts, n_iter = task
    out = []
    for i in indices:
        i = int(i)
        g = np.asarray(_CACHE["gamma0"][i], dtype=float)
        h = np.asarray(_CACHE["h"][i], dtype=complex)
        seed = int(_CACHE["seed"][i]); ep = int(_CACHE["episode"][i]); t = int(_CACHE["t"][i])
        opt_seed = 1000 + seed * 100 + ep + 100000 * t
        row = {"method": method, "step": i, "seed": seed, "episode": ep, "t": t,
               "opt_seed": int(opt_seed)}
        t0 = time.time()
        if method == "nonsem_wopt":
            p = ZhaoParams(M=8, p0=0.0)          # 非语义：p_comp=0, P_tx=Pmax=1.0 W
            rho = np.asarray(_CACHE["rho_nonsem"][i], dtype=float)
            rho_c = float(_CACHE["pc_nonsem"][i])  # 标量 NonSem 选中的 p_c_frac=0.4
            scalar = float(_CACHE["sum_nonsem_scalar_bps"][i])
            mrt = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p)
            opt = zb.optimize(g, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                              n_restarts=n_restarts, n_iter=n_iter)
            note = "rho=1, p0=0 (p_comp=0), Ptx=Pmax=1.0 W; same h; 4x300"
        elif method in ("rsma02_wopt", "rsma02_wopt_plusinit"):
            p = ZhaoParams(M=8)
            rho = np.asarray(_CACHE["rho_rsma02"][i], dtype=float)
            rho_c = 0.2 if method == "rsma02_wopt" else float(_CACHE["pc_rsmaplus"][i])
            scalar = float(_CACHE["sum_rsma02_scalar_bps"][i])
            mrt = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p)
            opt = zb.optimize(g, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                              n_restarts=n_restarts, n_iter=n_iter)
            note = ("rho=0.25, p_comp=0.062 W, Ptx=0.938 W; same h; 4x300; "
                    + ("rho_c_init=0.2 (solve_coord pc=0.2)" if method == "rsma02_wopt"
                       else "rho_c_init=RSMA+ per-step selected pc (equivalence check)"))
        else:
            raise ValueError(method)
        row.update({
            "rho_c_init": float(rho_c),
            "rho_json": json.dumps([float(x) for x in rho]),
            "P_comp_w": float(opt["P_comp"]),
            "P_tx_max_w": float(opt["P_tx_max"]),
            "scalar_sum_c_bps": scalar,
            "mrt_realized_sum_c_bps": float(mrt["sum_c"]),
            "mrt_realized_feasible": bool(mrt["feasible"]),
            "mrt_realized_c_min_ok": bool(mrt.get("c_min_ok", True)),
            "mrt_target": int(mrt.get("mrt_target", -1)),
            "mrt_p_c_w": float(mrt.get("p_c", 0.0)),
            "mrt_power_w": float(mrt.get("power_used", 0.0)),
            "wopt_sum_c_bps": float(opt["sum_c"]),
            "wopt_sum_c_mbps": float(opt["sum_c"]) / 1e6,
            "wopt_feasible": bool(opt["feasible"]),
            "wopt_c_min_ok": bool(opt["c_min_ok"]),
            "wopt_a_feasible": bool(opt.get("a_feasible", True)),
            "wopt_min_c_bps": float(opt["c_min"]),
            "wopt_r0c_bps": float(opt["r_0c"]),
            "wopt_p_c_w": float(opt["p_c"]),
            "wopt_p_c_frac": float(opt["p_c"] / max(opt["tx_power"], 1e-12)),
            "wopt_power_w": float(opt["power_used"]),
            "wopt_tx_power_w": float(opt["tx_power"]),
            "wopt_p_comp_w": float(opt["P_comp"]),
            "wopt_repair_used": bool(opt["repair_used"]),
            "wopt_time_s": float(opt["time_s"]),
            "wopt_r0c_mbps": float(opt["r_0c"]) / 1e6,
            "wopt_min_c_mbps": float(opt["c_min"]) / 1e6,
            "n_restarts": int(opt.get("n_restarts", n_restarts)),
            "n_iter_adam": int(opt.get("n_iter", n_iter)),
            "all_feasible_json": json.dumps(opt.get("all_feasible", [])),
            "all_sum_c_mbps_json": json.dumps([float(x) / 1e6 for x in opt.get("all_sum_c", [])]),
            "worker_elapsed_s": float(time.time() - t0),
            "note": note,
        })
        row["W_wopt"] = opt["W"]
        out.append(row)
    return method, out


def stage_wopt(args):
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    cache_path = _resolve_cache_path(args.cache_tag)
    with np.load(cache_path) as d:
        n_total = int(d["gamma0"].shape[0])
    n_run = n_total if args.max_steps <= 0 else min(n_total, args.max_steps)
    methods = [m for m in args.wopt_methods.split(",") if m]
    tasks = []
    for m in methods:
        for st in range(0, n_run, int(args.wopt_chunk)):
            tasks.append((m, list(range(st, min(st + int(args.wopt_chunk), n_run))),
                          int(args.n_restarts), int(args.n_iter)))
    print(f"[wopt] N={n_run} methods={methods} tasks={len(tasks)} workers={args.workers} "
          f"budget={args.n_restarts}x{args.n_iter}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                             initargs=(cache_path,)) as ex:
        futs = [ex.submit(_wopt_worker, task) for task in tasks]
        for fut in as_completed(futs):
            m, out = fut.result()
            rows.extend(out)
            print(f"[wopt] done {m} n={len(out)} total={len(rows)}/{n_run*len(methods)} "
                  f"elapsed={time.time()-t_start:.1f}s", flush=True)
    rows.sort(key=lambda r: (methods.index(r["method"]), r["step"]))
    Ws = {}
    for r in rows:
        Ws.setdefault(r["method"], []).append((r["step"], r.pop("W_wopt")))
    _write_csv(os.path.join(out_dir, "bench_wopt.csv"), rows)
    npz = {}
    for m in methods:
        Ws[m].sort(key=lambda x: x[0])
        if len(Ws[m]) == n_run:
            npz[f"W_{m}"] = np.stack([w for _, w in Ws[m]])
    if npz:
        np.savez_compressed(os.path.join(out_dir, "W_wopt.npz"), **npz)
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "wopt", "cache": cache_path, "n_steps": n_run,
        "methods": methods, "n_restarts": int(args.n_restarts), "n_iter": int(args.n_iter),
        "elapsed_s": float(time.time() - t_start),
    }
    with open(os.path.join(out_dir, "wopt_run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[wopt] saved bench_wopt.csv ({len(rows)} rows) elapsed={time.time()-t_start:.1f}s -> {out_dir}",
          flush=True)
    return rows


# ======================================================================
# Stage 3: 汇总 / 对照
# ======================================================================
def _summary_row(method, label, vals, feas, cmin, times, extra=None):
    st = _stats(vals)
    row = {
        "method": method, "label": label, "n": int(st["n"]),
        "sum_c_mean_mbps": st["mean"], "sum_c_std_mbps": st["std"],
        "sum_c_median_mbps": st["median"], "sum_c_min_mbps": st["min"],
        "sum_c_max_mbps": st["max"], "sum_c_p05_mbps": st["p05"], "sum_c_p95_mbps": st["p95"],
        "feasible_rate": float(np.mean(feas)) if len(feas) else 0.0,
        "c_min_ok_rate": float(np.mean(cmin)) if len(cmin) else 0.0,
        "mean_time_s": float(np.mean(times)) if len(times) else float("nan"),
    }
    if extra:
        row.update(extra)
    return row


def _seed_std(vals, seeds, steps=None):
    vals = np.asarray(vals, dtype=float)
    if steps is None:
        step_arr = np.arange(vals.size)
    else:
        step_arr = np.asarray(steps, dtype=int)
    seed_arr = np.asarray(_CACHE["seed"])[step_arr]
    m = [float(np.mean(vals[seed_arr == s])) for s in seeds if np.any(seed_arr == s)]
    return float(np.std(m, ddof=1)) if len(m) > 1 else 0.0


def stage_summarize(args):
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    cache_path = _resolve_cache_path(args.cache_tag)
    _load_cache(cache_path)
    N = int(_CACHE["gamma0"].shape[0])
    seeds = list(_CUR_SEEDS)

    sca_rows = []
    for _fn in ("bench_sca.csv", "bench_sca_ms.csv"):
        _p = os.path.join(out_dir, _fn)
        if os.path.exists(_p):
            sca_rows += _read_bench_numeric(_p)
    wopt_rows = _read_bench_numeric(os.path.join(out_dir, "bench_wopt.csv")) if os.path.exists(
        os.path.join(out_dir, "bench_wopt.csv")) else []

    # 既有参考 W-opt（zhao_orig_fixed）
    ref_bench = _read_bench_numeric(os.path.join(REF_DIR, "bench.csv"))
    ref_by = {}
    for r in ref_bench:
        ref_by.setdefault(r["method"], {})[int(r["step"])] = r

    summary_sca, summary_wopt, paired = [], [], []
    by_seed = []

    # ---------------- SCA summary ----------------
    for m in SCA_METHODS:
        sub = sorted([r for r in sca_rows if r["method"] == m], key=lambda r: r["step"])
        if not sub:
            continue
        vals = np.array([r["sum_c_mbps"] for r in sub])
        feas = [bool(r["feasible"]) for r in sub]
        cmin = [bool(r["c_min_ok"]) for r in sub]
        times = [r["time_s"] for r in sub]
        extra = {
            "method_family": "SCA",
            "mean_n_iter": float(np.mean([r["n_iter"] for r in sub])),
            "median_n_iter": float(np.median([r["n_iter"] for r in sub])),
            "min_n_iter": int(np.min([r["n_iter"] for r in sub])),
            "max_n_iter": int(np.max([r["n_iter"] for r in sub])),
            "converged_rate": float(np.mean([bool(r["converged"]) for r in sub])),
            "a_feasible_rate": float(np.mean([bool(r["a_feasible"]) for r in sub])),
            "power_ok_rate": float(np.mean([bool(r["power_ok"]) for r in sub])),
            "mean_p_c_frac": float(np.mean([r["p_c_frac"] for r in sub])),
            "mean_r0c_mbps": float(np.mean([r["r0c_mbps"] for r in sub])),
            "mean_init_sum_c_mbps": float(np.mean([r["init_sum_c_mbps"] for r in sub])),
            "mean_power_used_w": float(np.mean([r["power_used_w"] for r in sub])),
            "mean_tx_power_w": float(np.mean([r["tx_power_w"] for r in sub])),
            "mean_p_comp_w": float(np.mean([r["p_comp_w"] for r in sub])),
            "min_a_slack_mbps": float(np.min([r["a_slack_mbps"] for r in sub])),
            "scalar_mean_mbps": float(np.mean([r["scalar_sum_c_mbps"] for r in sub])),
            "mrt_realized_mean_mbps": float(np.mean([r["mrt_realized_sum_c_mbps"] for r in sub])),
            "mrt_realized_feasible_rate": float(np.mean([bool(r["mrt_realized_feasible"]) for r in sub])),
            "ratio_sca_over_scalar": float(vals.mean() / np.mean([r["scalar_sum_c_mbps"] for r in sub])),
            "ratio_sca_over_mrt_realized": float(vals.mean() / np.mean([r["mrt_realized_sum_c_mbps"] for r in sub])),
            "seed_std_mbps": _seed_std(vals, seeds, [int(r["step"]) for r in sub]),
        }
        if m == "noma_sca":
            extra.update({
                "n_starts": int(sub[0].get("n_starts", 4)),
                "mean_n_feasible_starts": float(np.mean([r.get("n_feasible_starts", 0) for r in sub])),
                "best_start_counts_json": json.dumps({k: int(sum(1 for r in sub if r.get("best_start") == k))
                                                      for k in sorted(set(r.get("best_start", "") for r in sub))}),
            })
        if m == "nonsem_sca":
            extra["note"] = "supplementary: rho=1, p0=0, Ptx=1 W; RSMA-SCA with NonSem parameters"
        summary_sca.append(_summary_row(m, METHOD_LABEL[m], vals, feas, cmin, times, extra))
        for sd in seeds:
            ss = [r for r in sub if int(r["seed"]) == sd]
            by_seed.append({
                "family": "sca", "method": m, "seed": int(sd), "n": len(ss),
                "sum_c_mean_mbps": float(np.mean([r["sum_c_mbps"] for r in ss])),
                "sum_c_std_mbps": float(np.std([r["sum_c_mbps"] for r in ss], ddof=1)),
                "feasible_rate": float(np.mean([bool(r["feasible"]) for r in ss])),
                "converged_rate": float(np.mean([bool(r["converged"]) for r in ss])),
                "mean_n_iter": float(np.mean([r["n_iter"] for r in ss])),
                "mean_time_s": float(np.mean([r["time_s"] for r in ss])),
            })

    # ---------------- W-opt summary ----------------
    for m in WOPT_METHODS:
        sub = sorted([r for r in wopt_rows if r["method"] == m], key=lambda r: r["step"])
        if not sub:
            continue
        vals = np.array([r["wopt_sum_c_bps"] for r in sub]) / 1e6
        feas = [bool(r["wopt_feasible"]) for r in sub]
        cmin = [bool(r["wopt_c_min_ok"]) for r in sub]
        times = [r["wopt_time_s"] for r in sub]
        extra = {
            "method_family": "W-opt",
            "scalar_mean_mbps": float(np.mean([r["scalar_sum_c_bps"] for r in sub]) / 1e6),
            "mrt_realized_mean_mbps": float(np.mean([r["mrt_realized_sum_c_bps"] for r in sub]) / 1e6),
            "mrt_realized_feasible_rate": float(np.mean([bool(r["mrt_realized_feasible"]) for r in sub])),
            "mrt_realized_c_min_ok_rate": float(np.mean([bool(r["mrt_realized_c_min_ok"]) for r in sub])),
            "wopt_a_feasible_rate": float(np.mean([bool(r["wopt_a_feasible"]) for r in sub])),
            "wopt_mean_p_c_frac": float(np.mean([r["wopt_p_c_frac"] for r in sub])),
            "wopt_mean_power_w": float(np.mean([r["wopt_power_w"] for r in sub])),
            "wopt_mean_tx_power_w": float(np.mean([r["wopt_tx_power_w"] for r in sub])),
            "wopt_mean_p_comp_w": float(np.mean([r["wopt_p_comp_w"] for r in sub])),
            "wopt_mean_r0c_mbps": float(np.mean([r["wopt_r0c_mbps"] for r in sub])),
            "wopt_min_c_min_mbps": float(np.min([r["wopt_min_c_mbps"] for r in sub])),
            "wopt_mean_min_c_mbps": float(np.mean([r["wopt_min_c_mbps"] for r in sub])),
            "wopt_repair_count": int(sum(1 for r in sub if bool(r["wopt_repair_used"]))),
            "ratio_wopt_over_scalar": float(vals.mean() / np.mean([r["scalar_sum_c_bps"] for r in sub]) * 1e6),
            "ratio_wopt_over_mrt_realized": float(vals.mean() / np.mean([r["mrt_realized_sum_c_bps"] for r in sub]) * 1e6),
            "seed_std_mbps": _seed_std(vals, seeds, [int(r["step"]) for r in sub]),
            "n_restarts": int(sub[0].get("n_restarts", 4)),
            "n_iter_adam": int(sub[0].get("n_iter_adam", 300)),
        }
        summary_wopt.append(_summary_row(m, METHOD_LABEL[m], vals, feas, cmin, times, extra))
        for sd in seeds:
            ss = [r for r in sub if int(r["seed"]) == sd]
            by_seed.append({
                "family": "wopt", "method": m, "seed": int(sd), "n": len(ss),
                "sum_c_mean_mbps": float(np.mean([r["wopt_sum_c_bps"] for r in ss]) / 1e6),
                "sum_c_std_mbps": float(np.std([r["wopt_sum_c_bps"] for r in ss], ddof=1) / 1e6),
                "feasible_rate": float(np.mean([bool(r["wopt_feasible"]) for r in ss])),
                "mean_p_c_frac": float(np.mean([r["wopt_p_c_frac"] for r in ss])),
                "mean_time_s": float(np.mean([r["wopt_time_s"] for r in ss])),
            })

    # 参考汇总行（既有 W-opt 三线，方便直接对照）
    ref_summary = []
    ref_sum_path = os.path.join(REF_DIR, "summary.csv")
    if os.path.exists(ref_sum_path):
        for r in _read_csv(ref_sum_path):
            ref_summary.append({
                "method": r["method"], "label": r["label"], "n": int(float(r["n"])),
                "wopt_mean_mbps": float(r["wopt_mean_bps"]) / 1e6,
                "wopt_seed_std_mbps": float(r["wopt_seed_std_bps"]) / 1e6,
                "wopt_median_mbps": float(r["wopt_median_bps"]) / 1e6,
                "wopt_min_mbps": float(r["wopt_min_bps"]) / 1e6,
                "wopt_max_mbps": float(r["wopt_max_bps"]) / 1e6,
                "wopt_feasible_rate": float(r["wopt_feasible_rate"]),
                "wopt_c_min_ok_rate": float(r["wopt_c_min_ok_rate"]),
                "wopt_repair_count": int(float(r["wopt_repair_count"])),
                "wopt_mean_time_s": float(r["wopt_mean_time_s"]),
                "wopt_mean_power_w": float(r["wopt_mean_power_w"]),
                "wopt_mean_p_c_frac": float(r["wopt_mean_p_c_frac"]),
                "scalar_mean_mbps": float(r["scalar_mean_bps"]) / 1e6,
                "mrt_realized_mean_mbps": float(r["mrt_realized_mean_bps"]) / 1e6,
                "ratio_wopt_over_scalar": float(r["ratio_wopt_over_scalar"]),
                "ratio_wopt_over_mrt_realized": float(r["ratio_wopt_over_mrt_realized"]),
            })

    # ---------------- 配对差 ----------------
    def arr(rows, method, key):
        sub = sorted([r for r in rows if r["method"] == method], key=lambda r: r["step"])
        return {int(r["step"]): float(r[key]) for r in sub}

    def pair_sca(m, key="sum_c_mbps"):
        return arr(sca_rows, m, key)

    def pair_wopt(m, key="wopt_sum_c_bps"):
        return arr(wopt_rows, m, key)

    def pair_ref(m, key="wopt_sum_c_bps"):
        return {int(r["step"]): float(r[key]) for r in ref_by.get(m, {}).values()}

    def add_pair(name, label, a, b, to_bps=False, steps=None):
        if not a or not b:
            return
        if steps is None:
            steps = sorted(set(a) & set(b))
        va = np.array([a[s] for s in steps]); vb = np.array([b[s] for s in steps])
        if to_bps:
            va = va * 1e6; vb = vb * 1e6
        paired.append(_paired(va, vb, name, label, steps=steps))

    # SCA vs W-opt / scalar / MRT-realized (same h/rho)
    for sm, wm in [("sdma_sca", "sdma_wopt"), ("noma_sca_wc", "noma_wopt"),
                   ("rsma_sca", "rsma_wopt_plus"), ("rsma_sca", "rsma02_wopt")]:
        wc = pair_wopt(wm) if wm in WOPT_METHODS else pair_ref(wm)
        sc = {k: v * 1e6 for k, v in pair_sca(sm).items()}
        add_pair(f"{sm} - {wm}", f"{sm} − {wm} (same h/rho, 480 steps)", sc, wc)
    add_pair("rsma_sca - sdma_sca", "RSMA-SCA − SDMA-SCA (same 480 h)", pair_sca("rsma_sca"), pair_sca("sdma_sca"))
    add_pair("rsma_sca - noma_sca_wc", "RSMA-SCA − NOMA-SCA (well-conditioned; same 480 h)", pair_sca("rsma_sca"), pair_sca("noma_sca_wc"))
    add_pair("sdma_sca - noma_sca_wc", "SDMA-SCA − NOMA-SCA (well-conditioned; same 480 h)", pair_sca("sdma_sca"), pair_sca("noma_sca_wc"))
    add_pair("sdma_sca - sdma_scalar", "SDMA-SCA − SDMA scalar MRT", pair_sca("sdma_sca"), pair_sca("sdma_sca", "scalar_sum_c_mbps"))
    add_pair("noma_sca_wc - noma_scalar", "NOMA-SCA (well-conditioned) − NOMA scalar MRT", pair_sca("noma_sca_wc"), pair_sca("noma_sca_wc", "scalar_sum_c_mbps"))
    add_pair("rsma_sca - rsma_scalar", "RSMA-SCA − RSMA(0.2) scalar MRT", pair_sca("rsma_sca"), pair_sca("rsma_sca", "scalar_sum_c_mbps"))
    add_pair("sdma_sca - mrt_sdma", "SDMA-SCA − same-h SDMA MRT", pair_sca("sdma_sca"), pair_sca("sdma_sca", "mrt_realized_sum_c_mbps"))
    add_pair("noma_sca_wc - mrt_noma", "NOMA-SCA (well-conditioned) − same-h NOMA MRT", pair_sca("noma_sca_wc"), pair_sca("noma_sca_wc", "mrt_realized_sum_c_mbps"))
    add_pair("rsma_sca - mrt_rsma", "RSMA-SCA − same-h RSMA MRT-realized (rho_c=0.5)", pair_sca("rsma_sca"), pair_sca("rsma_sca", "mrt_realized_sum_c_mbps"))
    # raw noma_sca (CLARABEL failure → best-MRT fallback) diagnostics
    if pair_sca("noma_sca"):
        add_pair("noma_sca - noma_scalar", "RAW noma_sca (CLARABEL fail→best-MRT) − NOMA scalar", pair_sca("noma_sca"), pair_sca("noma_sca", "scalar_sum_c_mbps"))
        add_pair("noma_sca - noma_sca_wc", "RAW noma_sca (fallback) − well-conditioned NOMA-SCA", pair_sca("noma_sca"), pair_sca("noma_sca_wc"))
    # multi-start SCA（修复单起点坏点后的稳健 SCA 基线）
    if pair_sca("rsma_sca_ms"):
        add_pair("rsma_sca_ms - rsma_sca", "RSMA-SCA multi-start − single-start", pair_sca("rsma_sca_ms"), pair_sca("rsma_sca"))
        add_pair("rsma_sca_ms - rsma_wopt_plus", "RSMA-SCA multi-start − RSMA+ W-opt",
                 {k: v * 1e6 for k, v in pair_sca("rsma_sca_ms").items()}, pair_ref("rsma_wopt_plus"))
        add_pair("rsma_sca_ms - sdma_sca_ms", "RSMA-SCA multi-start − SDMA-SCA multi-start", pair_sca("rsma_sca_ms"), pair_sca("sdma_sca_ms"))
        add_pair("rsma_sca_ms - noma_sca_wc", "RSMA-SCA multi-start − NOMA-SCA", pair_sca("rsma_sca_ms"), pair_sca("noma_sca_wc"))
    if pair_sca("sdma_sca_ms"):
        add_pair("sdma_sca_ms - sdma_sca", "SDMA-SCA multi-start − single-start", pair_sca("sdma_sca_ms"), pair_sca("sdma_sca"))
        add_pair("sdma_sca_ms - sdma_wopt", "SDMA-SCA multi-start − SDMA W-opt",
                 {k: v * 1e6 for k, v in pair_sca("sdma_sca_ms").items()}, pair_ref("sdma_wopt"))
        add_pair("sdma_sca_ms - noma_sca_wc", "SDMA-SCA multi-start − NOMA-SCA", pair_sca("sdma_sca_ms"), pair_sca("noma_sca_wc"))
    if pair_sca("nonsem_sca_ms"):
        add_pair("nonsem_sca_ms - nonsem_sca", "NonSem-SCA multi-start − single-start", pair_sca("nonsem_sca_ms"), pair_sca("nonsem_sca"))
        add_pair("nonsem_sca_ms - nonsem_wopt", "NonSem-SCA multi-start − NonSem W-opt",
                 {k: v * 1e6 for k, v in pair_sca("nonsem_sca_ms").items()}, pair_wopt("nonsem_wopt"))
    if pair_sca("nonsem_sca"):
        add_pair("nonsem_sca - nonsem_scalar", "NonSem-SCA − NonSem scalar MRT", pair_sca("nonsem_sca"), pair_sca("nonsem_sca", "scalar_sum_c_mbps"))
        add_pair("nonsem_sca - mrt_nonsem", "NonSem-SCA − same-h NonSem MRT-realized", pair_sca("nonsem_sca"), pair_sca("nonsem_sca", "mrt_realized_sum_c_mbps"))
        add_pair("nonsem_sca - nonsem_wopt", "NonSem-SCA − NonSem W-opt",
                 {k: v * 1e6 for k, v in pair_sca("nonsem_sca").items()}, pair_wopt("nonsem_wopt"))
        add_pair("nonsem_sca - sdma_sca", "NonSem-SCA − SDMA-SCA (supplementary)", pair_sca("nonsem_sca"), pair_sca("sdma_sca"))

    # W-opt comparisons
    for wm in [m for m in WOPT_METHODS if pair_wopt(m)]:
        add_pair(f"{wm} - scalar", f"{wm} − scalar MRT", pair_wopt(wm), {
            s: r["scalar_sum_c_bps"] for s, r in
            {int(x["step"]): x for x in wopt_rows if x["method"] == wm}.items()})
        add_pair(f"{wm} - mrt_realized", f"{wm} − same-h MRT-realized", pair_wopt(wm), {
            s: r["mrt_realized_sum_c_bps"] for s, r in
            {int(x["step"]): x for x in wopt_rows if x["method"] == wm}.items()})
    add_pair("nonsem_wopt - sdma_wopt", "NonSem W-opt − SDMA W-opt (different rho; diagnostic)", pair_wopt("nonsem_wopt"), pair_ref("sdma_wopt"))
    add_pair("nonsem_wopt - noma_wopt", "NonSem W-opt − NOMA W-opt (different rho; diagnostic)", pair_wopt("nonsem_wopt"), pair_ref("noma_wopt"))
    add_pair("nonsem_wopt - rsma_wopt_plus", "NonSem W-opt − RSMA+ W-opt (different rho; diagnostic)", pair_wopt("nonsem_wopt"), pair_ref("rsma_wopt_plus"))
    add_pair("rsma02_wopt - rsma_wopt_plus", "RSMA(0.2) W-opt − RSMA+ W-opt (same rho=0.25; init differs)", pair_wopt("rsma02_wopt"), pair_ref("rsma_wopt_plus"))
    if pair_wopt("rsma02_wopt_plusinit"):
        add_pair("rsma02_wopt_plusinit - rsma_wopt_plus",
                 "RSMA(0.2) W-opt with RSMA+ init − RSMA+ W-opt (equivalence check)",
                 pair_wopt("rsma02_wopt_plusinit"), pair_ref("rsma_wopt_plus"))
        add_pair("rsma02_wopt - rsma02_wopt_plusinit",
                 "RSMA(0.2) W-opt (pc=0.2 init) − RSMA(0.2) W-opt (RSMA+ init)",
                 pair_wopt("rsma02_wopt"), pair_wopt("rsma02_wopt_plusinit"))

    _write_csv(os.path.join(out_dir, "summary_sca.csv"), summary_sca)
    _write_csv(os.path.join(out_dir, "summary_wopt.csv"), summary_wopt)
    _write_csv(os.path.join(out_dir, "summary_wopt_reference.csv"), ref_summary)
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), paired)
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # 对照总表（Markdown 便于直接抄入报告）
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag, "cache": cache_path, "n_steps": N, "seeds": [int(x) for x in seeds],
        "sca_settings": SCA_KW, "summary_sca": summary_sca,
        "summary_wopt": summary_wopt, "summary_wopt_reference": ref_summary,
        "paired_diff": paired,
        "notes": [
            "所有 SCA 与 W-opt 共用 zhao_orig_fixed/cache.npz 的同一批 h（480 个不同 h，gamma0 在 episode 内恒定）。",
            "SCA: max_iter=30, tol=1e-4, patience=2, solver_tol=1e-6, margin_bps=1000, cmin_margin_bps=200；SDMA margin_bps=0；NOMA margin_bps=0/cmin_margin_bps=0，4 初值取可行最优。",
            "NOMA-SCA 注意：zhao_sca.noma_sca_solve（(43) 的 beta/delta 形式）在 K=4/M=8 高 SNR 下 CLARABEL 首解全部失败（beta0=1, delta0=|z|^2~1e4–1e5），raw noma_sca 退化为 4 个 MRT 初值中的 best-MRT；因此另给 noma_sca_wc：等价的 max-min 速率 SCA（|z|^2 的切线凸下界 + log 凹性），用同一 CLARABEL 收敛，作为有效的 NOMA-SCA 基线。",
            "RSMA-SCA 用 rho_rsma02=0.25，W0=MRT-realized(rho_c=0.5)（与 zhao_alg3_K4 的只 SCA-30 设置一致）；同 h 重跑以与本批 SDMA/NOMA-SCA 严格配对。",
            "NonSem: rho=1, ZhaoParams(M=8, p0=0.0) ⇒ p_comp=0, P_tx=Pmax=1.0 W; W is (K+1,M) common+private; rho_c_init=pc_nonsem=0.4; W-opt 4x300, same opt_seed formula as zhao_orig_fixed.",
            "RSMA(0.2): rho=rho_rsma02=0.25 (all 480), P_comp=0.062 W, P_tx=0.938 W; rho_c_init=0.2; W-opt 4x300; same problem as RSMA+ W-opt (rho identical), only MRT init differs.",
            "W-opt budget 4 restarts x 300 Adam; same h / opt_seed formula as zhao_orig_fixed (opt_seed=1000+seed*100+ep+100000*t).",
        ],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)

    # ---------------- 控制台输出 ----------------
    print("\n" + "=" * 130)
    print(f"[summarize] SCA 主表（N={N} 步，Mbps；std 为 480 步 std，seed_std 为 4 seed 均值 std）")
    print("=" * 130)
    hdr = f"{'method':<12s} {'mean':>9s} {'std':>8s} {'seed_std':>8s} {'median':>9s} {'min':>9s} {'max':>9s} {'feas':>6s} {'cmin':>6s} {'n_iter':>6s} {'conv':>6s} {'time_s':>8s} {'p_cf':>7s}"
    print(hdr)
    for s in summary_sca:
        print(f"{s['method']:<12s} {s['sum_c_mean_mbps']:9.2f} {s['sum_c_std_mbps']:8.2f} {s['seed_std_mbps']:8.2f} "
              f"{s['sum_c_median_mbps']:9.2f} {s['sum_c_min_mbps']:9.2f} {s['sum_c_max_mbps']:9.2f} "
              f"{s['feasible_rate']:6.3f} {s['c_min_ok_rate']:6.3f} {s['mean_n_iter']:6.2f} "
              f"{s['converged_rate']:6.3f} {s['mean_time_s']:8.4f} {s['mean_p_c_frac']:7.4f}")
    print("-" * 130)
    print(f"{'method':<12s} {'scalar':>9s} {'MRT-real':>9s} {'SCA/MRT':>8s} {'(SCA/MRT-real)':>14s} {'a_slack_min':>11s}")
    for s in summary_sca:
        print(f"{s['method']:<12s} {s['scalar_mean_mbps']:9.2f} {s['mrt_realized_mean_mbps']:9.2f} "
              f"{s['ratio_sca_over_scalar']:8.3f}x {s['ratio_sca_over_mrt_realized']:14.3f}x {s['min_a_slack_mbps']:11.2e}")

    print("\n" + "=" * 130)
    print(f"[summarize] W-opt 主表（N={N} 步，Mbps；4x300 Adam）")
    print("=" * 130)
    print(f"{'method':<24s} {'mean':>9s} {'std':>8s} {'seed_std':>8s} {'median':>9s} {'min':>9s} {'max':>9s} {'feas':>6s} {'cmin':>6s} {'repair':>6s} {'time_s':>8s} {'p_cf':>7s} {'scalar':>9s} {'MRT-real':>9s}")
    for s in summary_wopt:
        print(f"{s['method']:<24s} {s['sum_c_mean_mbps']:9.2f} {s['sum_c_std_mbps']:8.2f} {s['seed_std_mbps']:8.2f} "
              f"{s['sum_c_median_mbps']:9.2f} {s['sum_c_min_mbps']:9.2f} {s['sum_c_max_mbps']:9.2f} "
              f"{s['feasible_rate']:6.3f} {s['c_min_ok_rate']:6.3f} {s['wopt_repair_count']:6d} "
              f"{s['mean_time_s']:8.3f} {s['wopt_mean_p_c_frac']:7.4f} {s['scalar_mean_mbps']:9.2f} {s['mrt_realized_mean_mbps']:9.2f}")
    print("-" * 130)
    print("参考（既有 zhao_orig_fixed/summary.csv）:")
    for s in ref_summary:
        print(f"{s['method']:<24s} {s['wopt_mean_mbps']:9.2f} {s['wopt_seed_std_mbps']:8.2f} "
              f"{'':8s} {s['wopt_median_mbps']:9.2f} {s['wopt_min_mbps']:9.2f} {s['wopt_max_mbps']:9.2f} "
              f"{s['wopt_feasible_rate']:6.3f} {s['wopt_c_min_ok_rate']:6.3f} {s['wopt_repair_count']:6d} "
              f"{s['wopt_mean_time_s']:8.3f} {s['wopt_mean_p_c_frac']:7.4f} {s['scalar_mean_mbps']:9.2f} {s['mrt_realized_mean_mbps']:9.2f}")

    print("\n" + "=" * 130)
    print("[summarize] 配对差（480 步；seed_t 为 4 seed 均值的配对 t）")
    print("=" * 130)
    for p in paired:
        print(f"{p['pair']:<38s} Δmean={p['diff_mean_mbps']:+9.2f} Δmed={p['diff_median_mbps']:+9.2f} "
              f"gain={p['gain_mean_pct']:+8.2f}% (med {p['gain_median_pct']:+7.2f}%) "
              f"better/worse/eq={p['n_improved']}/{p['n_degraded']}/{p['n_equal']} "
              f"ratio={p['ratio_of_means']:.4f} seed_t={p['seed_t']:.2f} p={p['seed_p']:.3g}")

    # 写一份简要 markdown 汇总，方便脚本再读/人工抄数
    md = []
    md.append(f"# zhao_orig_sca_fair 自动汇总（{info['generated_at']}；N={N}）\n")
    md.append("## SCA\n")
    md.append("| method | mean Mbps | step std | seed std | median | min | max | feasible | cmin_ok | mean n_iter | converged | time s/step | p_c frac | scalar | MRT-realized |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for s in summary_sca:
        md.append(f"| {s['method']} | {s['sum_c_mean_mbps']:.2f} | {s['sum_c_std_mbps']:.2f} | {s['seed_std_mbps']:.2f} | {s['sum_c_median_mbps']:.2f} | {s['sum_c_min_mbps']:.2f} | {s['sum_c_max_mbps']:.2f} | {s['feasible_rate']:.3f} | {s['c_min_ok_rate']:.3f} | {s['mean_n_iter']:.2f} | {s['converged_rate']:.3f} | {s['mean_time_s']:.4f} | {s['mean_p_c_frac']:.4f} | {s['scalar_mean_mbps']:.2f} | {s['mrt_realized_mean_mbps']:.2f} |\n")
    md.append("\n## W-opt\n")
    md.append("| method | mean Mbps | step std | seed std | median | min | max | feasible | cmin_ok | repair | time s/step | p_c frac | scalar | MRT-realized |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for s in summary_wopt:
        md.append(f"| {s['method']} | {s['sum_c_mean_mbps']:.2f} | {s['sum_c_std_mbps']:.2f} | {s['seed_std_mbps']:.2f} | {s['sum_c_median_mbps']:.2f} | {s['sum_c_min_mbps']:.2f} | {s['sum_c_max_mbps']:.2f} | {s['feasible_rate']:.3f} | {s['c_min_ok_rate']:.3f} | {s['wopt_repair_count']} | {s['mean_time_s']:.3f} | {s['wopt_mean_p_c_frac']:.4f} | {s['scalar_mean_mbps']:.2f} | {s['mrt_realized_mean_mbps']:.2f} |\n")
    md.append("\n## 配对差\n")
    md.append("| pair | Δmean Mbps | Δmedian | gain mean % | better/worse | ratio | seed t | seed p |\n|---|---:|---:|---:|---|---:|---:|---:|\n")
    for p in paired:
        md.append(f"| {p['pair']} | {p['diff_mean_mbps']:+.2f} | {p['diff_median_mbps']:+.2f} | {p['gain_mean_pct']:+.2f} | {p['n_improved']}/{p['n_degraded']} | {p['ratio_of_means']:.4f} | {p['seed_t']:.2f} | {p['seed_p']:.3g} |\n")
    with open(os.path.join(out_dir, "summary_auto.md"), "w", encoding="utf-8") as f:
        f.write("".join(md))
    print(f"\n[summarize] saved summary_sca.csv / summary_wopt.csv / paired_diff.csv / summary.json -> {out_dir}")
    return summary_sca, summary_wopt, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sca", "sca_ms", "wopt", "summarize", "all"], default="all")
    ap.add_argument("--tag", default="zhao_orig_sca_fair")
    ap.add_argument("--cache-tag", default="zhao_orig_fixed")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sca-methods", default=",".join(SCA_SINGLE_METHODS))
    ap.add_argument("--sca-ms-methods", default=",".join(SCA_MS_METHODS))
    ap.add_argument("--sca-chunk", type=int, default=40)
    ap.add_argument("--wopt-methods", default=",".join(WOPT_METHODS))
    ap.add_argument("--wopt-chunk", type=int, default=20)
    ap.add_argument("--n-restarts", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if args.stage in ("sca", "all"):
        stage_sca(args)
    if args.stage in ("sca_ms", "all"):
        stage_sca(args, ms=True)
    if args.stage in ("wopt", "all"):
        stage_wopt(args)
    if args.stage in ("summarize", "all"):
        stage_summarize(args)
    print(f"[done] stage={args.stage} total elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
