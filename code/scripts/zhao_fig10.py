# -*- coding: utf-8 -*-
"""zhao_fig10.py —— Zhao 2025 原文 Fig.10 补做：Σc vs 计算功率占比（K=4, M=8 原设置）。

【口径（先读；报告 §口径 同文）】
  · 计算功率 p_comp = p0·Σ_k f(ρ_k)（原文式 (11)），占比 s = p_comp / Pmax。
  · 本扫描把 s 当作「分配给计算的功率份额」：给定 (p0, s)，
        p_comp ≤ s·Pmax，P_tx ≤ (1−s)·Pmax，
    在 ρ_k∈[ρ_min,1]、c_k≥c_min 下最大化 Σc（原文式 (12) 的其余约束不变）。
    最优解处两条功率约束都取等号（Σc 对 P_tx 单调增、对 ρ_k 单调减），
    所以 share_actual = p_comp/Pmax = s（端点处实测值记入 CSV）。
  · 这不是「只给 p_comp 加 cap=s·Pmax、发射功率仍可取 Pmax−p_comp」的上限扫描：
    后者的最优值 = 本曲线 F(s) 的前缀最大值 max_{c≤s} F(c)，只会先升后平，
    不会出现原文 Fig.10 的「先升后急降」。原文那样画，说明其横轴是分配给
    计算的功率百分比（否则不会在高端下降）。
  · 发射功率分配沿用既有标量 MRT 口径：私有流等功率 p_k=(P_tx−p_c)/K；
    公共流占比 p_c 在网格（绝对 1% ∪ 相对 P_tx 1% ∪ RSMA+ 原 24 点）上取最优；
    不做 W 优化、不做 SCA。c_min=2e5、ρ_min=0.25、f(ρ) 的 A/B/C 是本文设定
    （原文只说 "same as [23]" 未给数值）。
  · 给定 (p_c, P_tx)，ρ 的求解：a 取闭式 optimal_a（式 (12b)(12c)(12e) 下的最优
    a 分配）。本设置下 c_min 不紧（a_lo=0，见 summary.json 的 max_a_lo），于是
        Σc(ρ) = Σ_k r_k^p/ρ_k + r_0^c / min_k ρ_k,
    它是 ρ 的凸函数（R/ρ 凸；1/min ρ = max_k 1/ρ_k 凸），而可行集
    {ρ∈[ρ_min,1]^K : p0 Σ f(ρ_k) ≤ cap} 是凸多面体（f 凸、逐段线性）。
    凸函数在多面体上的最大值必在顶点取得。K=4、断点 {0.25,0.40,0.70,1.0}：
    顶点 = 每个用户都取断点（4^4），或恰有一个用户在段内、由预算等式定出
    （4·4^3）。枚举全部 ~512 个候选并过滤 p_comp≤cap → 给定 p_c 的**全局最优**。
    对 p_c 是网格最优 → 整体是「ρ 预算受限全局最优 + p_c 网格最优」的次优解
    （次优仅来自 p_c 离散网格、私有流等功率、无 W 优化）。
  · 验证：(a) p0=0.005、s=6.2%（=12.4·p0，ρ≡0.25，P_tx=0.938）应与
    results/zhao_orig_fixed/cache.npz 中 RSMA+ 的逐信道 Σc 一致或略优（本脚本
    p_c 网格更密）；(b) 随机可行 ρ 采样不得优于顶点枚举。

用法（在 code/ 下）：
    python scripts/zhao_fig10.py
    python scripts/zhao_fig10.py --p0s 0.005,0.02,0.05,0.1 --nshare 9 --tag zhao_fig10_smoke
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.zhao import ZhaoParams  # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS  # noqa: E402

# ---- Zhao 原文 §IV 设置（与 zhao_orig_fixed/cache.npz 同一批信道）----
K_USERS = 4
M_ANT = 8
PMAX_W = 1.0                 # 30 dBm
B_HZ = 10.0e6                # 10 MHz
RHO_BREAKS = (0.25, 0.40, 0.70, 1.00)   # 本文设定 C=(1,.7,.4,.25)、ρmin=.25
DEFAULT_P0S = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_N_SHARE = 9          # 均匀补点数（另外还有 f 角点与相邻角点中点）
CACHE_REL = os.path.join("results", "zhao_orig_fixed", "cache.npz")


# ---------------------------------------------------------------------------
# f(ρ) 与其反函数（只用 ZhaoParams 的 A/B/C，不修改 src）
# ---------------------------------------------------------------------------
def _p0_params(p0: float) -> ZhaoParams:
    return ZhaoParams(p0=float(p0), M=M_ANT, P_max=PMAX_W, B_hz=B_HZ)


def _load(p: ZhaoParams, rho) -> np.ndarray:
    """逐元素算 f(ρ)（p.load 只接受 1-D；这里支持 (N,K)）。"""
    r = np.asarray(rho, dtype=float)
    out = np.empty_like(r)
    for i, rk in enumerate(r.reshape(-1)):
        d = p.segment(float(rk))
        out.flat[i] = p.A[d] * rk + p.B_seg[d]
    return out.reshape(r.shape)


def _f_inverse(p: ZhaoParams, v: float) -> float:
    """解 f(ρ)=v（v ∈ [f(1), f(ρ_min)]，f 连续分段线性）。"""
    for d in range(len(p.A)):
        lo = p.A[d] * p.C[d + 1] + p.B_seg[d]     # f(C_{d+1})（大）
        hi = p.A[d] * p.C[d] + p.B_seg[d]         # f(C_d)（小）
        if hi - 1e-12 <= v <= lo + 1e-12:
            return float((v - p.B_seg[d]) / p.A[d])
    # 数值兜底：夹到端点
    fmin = p.A[-1] * p.C[-1] + p.B_seg[-1]
    fmax = p.A[0] * p.C[0] + p.B_seg[0]
    if v <= fmin:
        return float(p.C[0])
    if v >= fmax:
        return float(p.C[-1])
    return float(np.clip((v - p.B_seg[-1]) / p.A[-1], p.rho_min, 1.0))


def rho_candidates(p: ZhaoParams, cap: float) -> np.ndarray:
    """枚举 {ρ∈[ρmin,1]^K : p0 Σf(ρ)≤cap} 的全部顶点候选。"""
    K = K_USERS
    bps = np.array(sorted(set([float(p.rho_min)] + [float(x) for x in p.C])), dtype=float)
    fmin = float(_load(p, np.array([1.0]))[0])
    fmax = float(_load(p, np.array([p.rho_min]))[0])
    budget = cap / p.p0
    cands: list[np.ndarray] = []
    # (1) 全部取断点
    for combo in itertools.product(range(len(bps)), repeat=K):
        cands.append(bps[list(combo)].copy())
    # (2) 恰有一个用户在段内，由预算等式定出
    for j in range(K):
        for combo in itertools.product(range(len(bps)), repeat=K - 1):
            others = bps[list(combo)]
            rem = budget - float(np.sum(_load(p, others)))
            if rem < fmin - 1e-9:
                continue
            rj = _f_inverse(p, min(rem, fmax))
            row = np.empty(K, dtype=float)
            row[:j] = others[:j]
            row[j] = rj
            row[j + 1:] = others[j:]
            cands.append(row)
    arr = np.unique(np.round(np.array(cands, dtype=float), 10), axis=0)
    arr = np.clip(arr, p.rho_min, 1.0)
    pcomp = p.p0 * _load(p, arr).sum(axis=1)
    return arr[pcomp <= cap + 1e-8]


def _pc_grid_for(p_tx: float) -> np.ndarray:
    """p_c 候选：绝对 1% 步长 ∪ 相对 p_tx 的 1% 步长 ∪ RSMA+ 原 24 点（均 ≤ p_tx）。"""
    abs_grid = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 10)
    rel_grid = np.round(p_tx * np.arange(0.0, 1.0 + 1e-9, 0.01), 10)
    rsma = np.asarray(PC_FRAC_GRID_RSMAPLUS, dtype=float)
    grid = np.unique(np.round(np.concatenate([abs_grid, rel_grid, rsma]), 10))
    return grid[grid <= p_tx + 1e-12]


def eval_fixed_share(p: ZhaoParams, g: np.ndarray, rho_cand: np.ndarray,
                     pc_grid: np.ndarray, p_tx: float):
    """给定 p0/份额（→cap、p_tx）与信道 g，评估全部 (ρ候选, p_c) 组合。

    返回 (best dict, n_cand, max_a_lo)；best 为 None 表示不可行。
    """
    N, K = rho_cand.shape
    P = len(pc_grid)
    im = float(p.M)
    pcomp = p.p0 * _load(p, rho_cand).sum(axis=1)               # (N,)
    p_k = ((p_tx - pc_grid) / K)[:, None]                       # (P,1) 等功率私有流
    p_tot_priv = p_tx - pc_grid                                 # (P,)
    r_c = p.B_hz * np.log2(1.0 + pc_grid[:, None] * g[None, :] /
                           (p_tot_priv[:, None] * g[None, :] / im + 1.0))     # (P,K)
    r_0c = r_c.min(axis=1)                                      # (P,)
    others = p_tot_priv[:, None] - p_k                           # (P,K) = (K−1)·p_k
    r_p = p.B_hz * np.log2(1.0 + p_k * g[None, :] /
                           (others * g[None, :] / im + 1.0))     # (P,K)

    a_lo = np.maximum(0.0, p.c_min * rho_cand[:, None, :] - r_p[None, :, :])  # (N,P,K)
    sum_lo = a_lo.sum(axis=2)                                   # (N,P)
    feas = sum_lo <= r_0c[None, :] + 1e-6
    kstar = np.argmin(rho_cand, axis=1)                         # (N,)
    a = a_lo.copy()
    rem = np.maximum(0.0, r_0c[None, :] - sum_lo)
    a[np.arange(N)[:, None], np.arange(P)[None, :], kstar[:, None]] += rem
    c = (a + r_p[None, :, :]) / rho_cand[:, None, :]            # (N,P,K)
    sum_c = c.sum(axis=2)                                       # (N,P)
    ok = feas & np.all(c >= p.c_min - 1e-6, axis=2)
    score = np.where(ok, sum_c, -np.inf)
    if not np.isfinite(score).any():
        return None, int(N * P), float(sum_lo.max())
    flat = int(np.argmax(score))
    n_i, p_i = np.unravel_index(flat, score.shape)
    best = {
        "sum_c": float(sum_c[n_i, p_i]),
        "rho": rho_cand[n_i].copy(),
        "p_c": float(pc_grid[p_i]),
        "p_comp": float(pcomp[n_i]),
        "p_tx": float(p_tx),
        "r_0c": float(r_0c[p_i]),
        "r_p": r_p[p_i].copy(),
        "a": a[n_i, p_i].copy(),
        "c": c[n_i, p_i].copy(),
        "c_min_ok": bool(ok[n_i, p_i]),
        "max_a_lo": float(a_lo[n_i, p_i].max()),
    }
    return best, int(N * P), float(a_lo.max())


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fmt_rho(r):
    return ";".join(f"{x:.4f}" for x in np.asarray(r, dtype=float))


F_BREAK_VALS = (1.0, 1.3, 2.2, 3.1)      # f(ρ) 在断点 ρ=1, .7, .4, .25 的值（本文设定）


def default_share_grid(p0: float, n_uniform: int = 9):
    """份额网格：f 断点组合的角点（Σf 角点 × p0）∪ 相邻角点中点 ∪ n_uniform 个均匀补点。

    角点 = 四个用户的 ρ 都取断点 {1,.7,.4,.25} 时的 p_comp/Pmax；
    这些正是凸目标顶点最优解发生结构切换的地方（分段折点），
    把它们显式放进网格，曲线上的「分段」才不会因采样而漏掉。
    """
    lo = K_USERS * 1.0 * p0 / PMAX_W
    hi = min(0.995, K_USERS * F_BREAK_VALS[-1] * p0 / PMAX_W)
    all_corners = np.array(sorted(set(
        round(sum(c), 6) for c in itertools.combinations_with_replacement(F_BREAK_VALS, K_USERS))))
    cs = all_corners * p0 / PMAX_W
    keep = cs[(cs >= lo - 1e-12) & (cs <= hi + 1e-12)]
    mids = []
    for a, b in zip(all_corners[:-1], all_corners[1:]):
        m = 0.5 * (a + b) * p0 / PMAX_W
        if lo - 1e-12 <= m <= hi + 1e-12:
            mids.append(m)
    unif = np.linspace(lo, hi, n_uniform) if n_uniform > 1 else np.array([])
    grid = np.unique(np.round(np.concatenate([keep, np.array(mids), unif, [lo, hi]]), 6))
    return grid, {"lo": float(lo), "hi": float(hi), "n_corners": int(len(keep)),
                  "corner_sums_all": all_corners.tolist()}


def solve_channel(p: ZhaoParams, g: np.ndarray, s: float, cand=None, pcg=None, refine=True):
    """一个 (p0, s, 信道) 的最优解：粗 p_c 网格 + 两轮局部细化；ρ 为顶点枚举。"""
    cap = float(s) * PMAX_W
    p_tx = (1.0 - float(s)) * PMAX_W
    if cand is None:
        cand = rho_candidates(p, cap)
    if pcg is None:
        pcg = _pc_grid_for(p_tx)
    best, ncp, malo = eval_fixed_share(p, g, cand, pcg, p_tx)
    if best is None:
        return None, float(malo), len(cand), len(pcg)
    if refine:
        for w in (0.01, 0.001):          # 相对 P_tx 的 ±1% → ±0.1%，步长 0.1% → 0.01%
            loc = np.unique(np.round(np.clip(best["p_c"] + p_tx * np.linspace(-w, w, 21), 0.0, p_tx), 10))
            b2, _, m2 = eval_fixed_share(p, g, cand, loc, p_tx)
            malo = max(malo, m2)
            if b2 is not None and b2["sum_c"] > best["sum_c"]:
                best = b2
    return best, float(malo), len(cand), len(pcg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0s", default=",".join(f"{x:g}" for x in DEFAULT_P0S))
    ap.add_argument("--nshare", type=int, default=DEFAULT_N_SHARE)
    ap.add_argument("--tag", default="zhao_fig10")
    ap.add_argument("--no-sanity", action="store_true")
    args = ap.parse_args()
    p0s = [float(x) for x in args.p0s.split(",") if x.strip()]
    out_dir = os.path.join(ROOT, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    cache = np.load(os.path.join(ROOT, CACHE_REL), allow_pickle=True)
    g_all = np.asarray(cache["gamma0"], dtype=float)
    idx16, seen = [], set()
    for i, (s, e) in enumerate(zip(cache["seed"], cache["episode"])):
        key = (int(s), int(e))
        if key not in seen:
            seen.add(key)
            idx16.append(i)
    g16 = g_all[idx16]                       # (16,4)：4 seed × 4 episode 的静态信道
    cache_rsmaplus = np.asarray(cache["sum_rsmaplus_scalar_bps"], dtype=float)[idx16]
    cache_rho = np.asarray(cache["rho_rsmaplus"], dtype=float)[idx16]
    cache_pc = np.asarray(cache["pc_rsmaplus"], dtype=float)[idx16]
    n_ch = len(idx16)
    print(f"[fig10] channels: {n_ch} unique (4 seed × 4 ep; 480 steps collapse to 16 static channels); "
          f"p0s={p0s}; uniform-fill nshare={args.nshare}; share grid = f-corner shares ∪ midpoints ∪ uniform fill",
          flush=True)

    agg_rows, ch_rows = [], []
    per_p0 = {}
    sanity_rows = []
    grid_meta_all = {}
    max_a_lo_all = 0.0
    max_a_lo_selected = 0.0
    for p0 in p0s:
        p = _p0_params(p0)
        shares, gmeta = default_share_grid(p0, args.nshare)
        grid_meta_all[f"{p0:g}"] = {"n_points": int(len(shares)), **gmeta}
        print(f"\n[fig10] p0={p0:g}: feasible share range [{gmeta['lo']*100:.2f}%, {gmeta['hi']*100:.2f}%], "
              f"{len(shares)} share points ({gmeta['n_corners']} f-corner shares + midpoints + uniform fill)",
              flush=True)
        for si, s in enumerate(shares):
            cap = float(s) * PMAX_W
            p_tx = (1.0 - float(s)) * PMAX_W
            cand = rho_candidates(p, cap)
            pc_grid = _pc_grid_for(p_tx)
            vals, rhos, pcs, pcomps, oks, max_alo = [], [], [], [], [], 0.0
            for ci in range(n_ch):
                best, malo, ncp, ncp_used = solve_channel(p, g16[ci], s, cand, pc_grid, refine=True)
                max_alo = max(max_alo, malo)
                max_a_lo_all = max(max_a_lo_all, malo)
                if best is None:
                    continue
                max_a_lo_selected = max(max_a_lo_selected, float(best["max_a_lo"]))
                vals.append(best["sum_c"]); rhos.append(best["rho"]); pcs.append(best["p_c"])
                pcomps.append(best["p_comp"]); oks.append(best["c_min_ok"])
                ch_rows.append({
                    "p0": p0, "share_cap": float(s), "share_actual": best["p_comp"] / PMAX_W,
                    "seed": int(cache["seed"][idx16[ci]]), "episode": int(cache["episode"][idx16[ci]]),
                    "sum_c": best["sum_c"], "p_c": best["p_c"], "p_tx": p_tx,
                    "p_comp": best["p_comp"], "r_0c": best["r_0c"],
                    **{f"rho_k{k}": float(best["rho"][k]) for k in range(K_USERS)},
                    **{f"c_k{k}": float(best["c"][k]) for k in range(K_USERS)},
                    "c_min_ok": int(best["c_min_ok"]),
                })
            if not vals:
                print(f"  share={s*100:6.2f}%  INFEASIBLE (all {n_ch} channels)", flush=True)
                agg_rows.append({"p0": p0, "share_cap": float(s), "share_actual": float("nan"),
                                 "sum_c": float("nan"), "sum_c_std": float("nan"),
                                 "c_min_ok": float("nan"), "rho": "", "p_c": float("nan"),
                                 "n_channels": 0, "feasible": 0})
                continue
            vals_a = np.asarray(vals); rhos_a = np.asarray(rhos); pcs_a = np.asarray(pcs)
            rho_mean = rhos_a.mean(axis=0)
            row = {
                "p0": p0, "share_cap": float(s),
                "share_actual": float(np.mean(pcomps) / PMAX_W),
                "sum_c": float(vals_a.mean()), "sum_c_std": float(vals_a.std(ddof=1)) if len(vals_a) > 1 else 0.0,
                "sum_c_min": float(vals_a.min()), "sum_c_max": float(vals_a.max()),
                "c_min_ok": float(np.mean(oks)), "rho": _fmt_rho(rho_mean),
                "p_c": float(pcs_a.mean()), "p_c_min": float(pcs_a.min()), "p_c_max": float(pcs_a.max()),
                "n_channels": int(len(vals_a)), "feasible": 1,
                "rho_k0": float(rho_mean[0]), "rho_k1": float(rho_mean[1]),
                "rho_k2": float(rho_mean[2]), "rho_k3": float(rho_mean[3]),
                "segments": "/".join("".join(str(p.segment(float(x))) for x in r) for r in rhos_a),
            }
            agg_rows.append(row)
            print(f"  share={s*100:6.2f}% actual={row['share_actual']*100:6.2f}%  "
                  f"sum_c={row['sum_c']/1e7:8.3f}e7  std={row['sum_c_std']/1e7:5.3f}e7  "
                  f"rho_mean=[{rho_mean[0]:.3f},{rho_mean[1]:.3f},{rho_mean[2]:.3f},{rho_mean[3]:.3f}]  "
                  f"p_c={row['p_c']:.4f} ok={row['c_min_ok']:.2f} ncand={len(cand)} ncp={len(pc_grid)} "
                  f"({time.time()-t0:.1f}s)", flush=True)

        # ---- 每 p0 的汇总（峰、起止、斜率）----
        rs = [r for r in agg_rows if r["p0"] == p0 and r.get("feasible", 0)]
        if rs:
            sc = np.array([r["sum_c"] for r in rs]); sh = np.array([r["share_cap"] for r in rs])
            i_best = int(np.argmax(sc))
            slopes = np.diff(sc) / np.diff(sh) if len(rs) > 1 else np.array([])
            per_p0[f"{p0:g}"] = {
                "share_min": float(sh[0]), "share_max": float(sh[-1]),
                "share_at_peak": float(sh[i_best]), "sum_c_peak": float(sc[i_best]),
                "sum_c_first": float(sc[0]), "sum_c_last": float(sc[-1]),
                "sum_c_mean_over_points": float(sc.mean()),
                "rise_pct_of_peak": float((sc[i_best] - sc[0]) / sc[i_best] * 100.0),
                "drop_pct_from_peak": float((sc.max() - sc[-1]) / sc.max() * 100.0),
                "slopes_first3": [float(x) for x in slopes[:3]],
                "slopes_last3": [float(x) for x in slopes[-3:]],
            }
        print(f"  p0={p0:g} done ({time.time()-t0:.1f}s)", flush=True)

    fields = ["p0", "share_cap", "share_actual", "sum_c", "sum_c_std", "sum_c_min", "sum_c_max",
              "c_min_ok", "rho", "p_c", "p_c_min", "p_c_max", "n_channels", "feasible",
              "rho_k0", "rho_k1", "rho_k2", "rho_k3", "segments"]
    _write_csv(os.path.join(out_dir, "fig10_share_scan.csv"), fields, agg_rows)
    ch_fields = ["p0", "share_cap", "share_actual", "seed", "episode", "sum_c", "p_c", "p_tx",
                 "p_comp", "r_0c", "rho_k0", "rho_k1", "rho_k2", "rho_k3",
                 "c_k0", "c_k1", "c_k2", "c_k3", "c_min_ok"]
    _write_csv(os.path.join(out_dir, "fig10_share_scan_per_channel.csv"), ch_fields, ch_rows)

    # ---- 验证 1：与 zhao_orig_fixed/cache.npz 的 RSMA+ 对照（p0=0.005, s=6.2%）----
    validation = {"cache_compare": None, "random_check": []}
    if 0.005 in p0s:
        hit = [r for r in agg_rows if abs(r["p0"] - 0.005) < 1e-12 and abs(r["share_cap"] - 0.062) < 1e-6]
        if hit:
            ours = np.array([r["sum_c"] for r in ch_rows
                             if abs(r["p0"] - 0.005) < 1e-12 and abs(r["share_cap"] - 0.062) < 1e-6])
            validation["cache_compare"] = {
                "p0": 0.005, "share": 0.062, "n_channels": int(len(ours)),
                "ours_mean_sum_c": float(ours.mean()), "cache_rsmaplus_mean_sum_c": float(cache_rsmaplus.mean()),
                "cache_rsmaplus_pc_mean": float(cache_pc.mean()),
                "ours_ge_cache_all": bool(np.all(ours >= cache_rsmaplus - 1e-3)),
                "delta_mean": float(ours.mean() - cache_rsmaplus.mean()),
                "cache_rho_all_025": bool(np.allclose(cache_rho, 0.25)),
            }
            print(f"[fig10][validate] cache RSMA+ (rho=.25, p0=.005): cache={cache_rsmaplus.mean():.6e} "
                  f"ours={ours.mean():.6e} ge_all={validation['cache_compare']['ours_ge_cache_all']}", flush=True)

    # ---- 验证 2：随机可行 ρ 采样不超过顶点枚举（同 4 信道、同粗 pc 网格；抽查 3 个点）----
    if not args.no_sanity:
        rng = np.random.default_rng(0)
        for p0v, frac in [(0.02, 0.35), (0.05, 0.45), (0.10, 0.60)]:
            if p0v not in p0s:
                continue
            p = _p0_params(p0v)
            shares_v, _ = default_share_grid(p0v, args.nshare)
            sv = float(shares_v[int(round(frac * (len(shares_v) - 1)))])
            cap = sv * PMAX_W
            p_tx = (1.0 - sv) * PMAX_W
            pcg = _pc_grid_for(p_tx)
            cand = rho_candidates(p, cap)
            chs = list(range(0, n_ch, 4))          # 4 个信道抽查：0,4,8,12
            rand_vals = []
            vert = []
            for ci in chs:
                b, _, _, _ = solve_channel(p, g16[ci], sv, cand, pcg, refine=True)
                vert.append(float(b["sum_c"]))
                U = rng.uniform(p.rho_min, 1.0, size=(6000, K_USERS))
                okc = p.p0 * _load(p, U).sum(axis=1) <= cap + 1e-12
                U = U[okc][:1500]
                if len(U) == 0:
                    continue
                Pn = len(pcg); NN = len(U)
                p_k = ((p_tx - pcg) / K_USERS)[:, None]; p_tot = p_tx - pcg
                r_c = p.B_hz * np.log2(1.0 + pcg[:, None] * g16[ci][None, :] / (p_tot[:, None] * g16[ci][None, :] / M_ANT + 1.0))
                r_0c = r_c.min(axis=1)
                others = p_tot[:, None] - p_k
                r_p = p.B_hz * np.log2(1.0 + p_k * g16[ci][None, :] / (others * g16[ci][None, :] / M_ANT + 1.0))
                a_lo = np.maximum(0.0, p.c_min * U[:, None, :] - r_p[None, :, :])
                sum_lo = a_lo.sum(axis=2)
                a = a_lo.copy(); ks = np.argmin(U, axis=1)
                a[np.arange(NN)[:, None], np.arange(Pn)[None, :], ks[:, None]] += np.maximum(0.0, r_0c[None, :] - sum_lo)
                c = (a + r_p[None, :, :]) / U[:, None, :]
                sc = np.where(sum_lo <= r_0c[None, :] + 1e-6, c.sum(axis=2), -np.inf)
                rand_vals.append(float(sc.max()))
            best_rand = float(np.mean(rand_vals))
            vertex_mean = float(np.mean(vert))
            sanity_rows.append({"p0": p0v, "share": sv, "channels": chs,
                                "best_random_4ch_mean": best_rand,
                                "vertex_enum_4ch_mean": vertex_mean,
                                "vertex_minus_random_pct": float((vertex_mean - best_rand) / best_rand * 100.0),
                                "vertex_ge_random": bool(vertex_mean >= best_rand - 1e-3)})
            print(f"[fig10][sanity] p0={p0v} s={sv*100:.2f}%: vertex={vertex_mean:.5e} "
                  f"random4ch={best_rand:.5e} (+{(vertex_mean-best_rand)/best_rand*100:.2f}%) "
                  f"ok={vertex_mean >= best_rand - 1e-3}", flush=True)
        validation["random_check"] = sanity_rows

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "setting": {
            "K": K_USERS, "M": M_ANT, "Pmax_W": PMAX_W, "B_hz": B_HZ,
            "p0s": p0s, "nshare": args.nshare,
            "semantic_params": "ZhaoParams defaults: c_min=2e5, rho_min=0.25, C=(1,.7,.4,.25), A=(-1,-3,-6); 本文设定",
            "channels": "zhao_orig_fixed/cache.npz, 16 unique static channels (4 seed × 4 ep), gamma0; MRT scalar, equal private power",
            "f_values_at_breaks": {"1.0": 1.0, "0.7": 1.3, "0.4": 2.2, "0.25": 3.1},
        },
        "definition": {
            "share": "p_comp/Pmax, p_comp=p0*sum f(rho)",
            "scan": "fixed allocation: p_comp<=s*Pmax AND P_tx<=(1-s)*Pmax; both bind at optimum; share_actual recorded",
            "not_cap_only": "cap-only scan = prefix max of this F(s) => rises then plateaus, no drop",
            "algorithm": "rho: exact vertex enumeration of convex-max polytope for fixed pc and ptx; pc: coarse grid (abs 1% ∪ rel 1% ∪ RSMA+ 24pt) + 2-round local refinement (±1%→±0.1% of ptx); a: closed-form optimal_a; suboptimal only via pc grid / equal private power / no W-opt",
            "rho_vertex_count": "4^4 + 4*4^3 candidates before dedupe/filter (~<=512)",
            "share_grid": "f-breakpoint corner shares (Σf for rho_k∈{1,.7,.4,.25} × p0) ∪ midpoints ∪ uniform fill",
        },
        "share_grid": grid_meta_all,
        "a_lo_check": {"max_a_lo_all_candidates": float(max_a_lo_all),
                       "max_a_lo_selected": float(max_a_lo_selected),
                       "min_c_k_selected": float(min(min(r[f"c_k{k}"] for k in range(K_USERS)) for r in ch_rows))},
        "per_p0": per_p0,
        "validation": validation,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 小型 md 摘要（正式报告在 docs/）
    L = ["# Zhao Fig.10 补做 —— 计算功率占比扫描（自动生成摘要）\n",
         f"- 生成：{summary['generated_at']}；K=4、M=8、Pmax=1 W、B=10 MHz；16 条唯一静态信道（来自 zhao_orig_fixed/cache.npz）",
         "- 口径：固定份额 s → p_comp≤s·Pmax 且 P_tx≤(1−s)·Pmax；ρ 顶点枚举（给定 p_c 全局最优）；p_c 网格最优；标量 MRT、私有等功率、无 W 优化。\n"]
    for p0 in p0s:
        rs = [r for r in agg_rows if r["p0"] == p0 and r.get("feasible", 0)]
        if not rs:
            continue
        L.append(f"## p0 = {p0:g} W\n")
        L.append("| share_cap | share_actual | Σc (×10⁷ bps) | std | c_min_ok | mean ρ | mean p_c |")
        L.append("|---:|---:|---:|---:|---:|---|---:|")
        for r in rs:
            L.append(f"| {r['share_cap']*100:.2f}% | {r['share_actual']*100:.2f}% | {r['sum_c']/1e7:.4f} | "
                     f"{r['sum_c_std']/1e7:.4f} | {r['c_min_ok']:.2f} | {r['rho']} | {r['p_c']:.4f} |")
        L.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n[fig10] ALL DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
