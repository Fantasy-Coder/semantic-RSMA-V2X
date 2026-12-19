# -*- coding: utf-8 -*-
"""zhao_v2x_recal_smoke.py —— Stage 1 定标 smoke（V2X K=8/M=4）。

用户已拍板的五项之一～之三：p0 对标 Fig.10（计算占比）、c_min 提到弱用户贴边、
NOMA 修为功率域 SIC。本脚本在真实 V2X 信道状态上一次性回答：

  Q1  p0 多大 → ρ 逐用户动态（预算稀缺）？计算占比多少？
  Q2  c_min 多大 → 弱用户贴边、由公共流 a 服务（RSMA 故事核心）？
  Q3  NOMA-SIC 修完后 NOMA/RSMA 比值是否回到 ~0.9 量级？
  Q4  各方案可行性（RSMA 公共流服务弱 QoS vs SDMA/NOMA 只能压缩）？

口径：标量 MRT 等功率模型（与主场景一致）；ρ 用 7 点坐标搜索找**最优结构**
（定标依据）；正式主线 Algorithm 1 在 Stage 2 实现并与本定标对照。
NOMA-SIC：原文未给 PSCom-NOMA 公式，本文按标准功率域 NOMA-SIC 实现——
同束（与 SDMA 相同的每用户 MRT 假设）、按信道增益降序、强用户先解调并消除
更弱用户的流，自身只受更强用户干扰；功率序 q（q>1 = 弱用户更多功率）。

结果：results/zhao_v2x_recal_smoke/{calibration.csv, smoke_report.md}
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402

CACHE = os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz")
OUT = os.path.join(CODE, "results", "zhao_v2x_recal_smoke")
os.makedirs(OUT, exist_ok=True)

N_STATES = 24                       # 取 cache 前 24 个 V2X 状态
RHO_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)
PC_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99,
           0.995, 0.998, 0.999, 1.0)
P0_GRID = (0.005, 0.02, 0.03, 0.04, 0.05)         # W（0.005=现状参照）
CMIN_GRID = (2e5, 5e6, 1e7, 2e7)                   # bps（2e5=现状参照）
NOMA_Q = (1.0, 1.5, 2.0)                           # 功率序：q>1 弱用户更多


# ------------------------------------------------------------------ NOMA-SIC
def noma_sic_rates(params: ZhaoParams, g: np.ndarray, p_k: np.ndarray):
    """功率域 NOMA-SIC（标量模型）：按 γ 降序，强用户先解调并消除所有更弱
    用户的流；自身流只受更强用户干扰。噪声按标量模型归一为 1。"""
    K = len(g)
    order = np.argsort(-g)                     # 强 → 弱
    r = np.zeros(K)
    for rank in range(K):
        k = order[rank]
        intr = 1.0                             # 噪声
        for i in range(rank):                  # 更强用户
            intr += p_k[order[i]] * g[k] / params.M
        r[k] = params.B_hz * np.log2(1.0 + p_k[k] * g[k] / intr)
    return r


def nomad_powers(g: np.ndarray, p_tx: float, q: float) -> np.ndarray:
    """NOMA 功率序：q=1 等功率；q>1 时越弱功率越大（经典 NOMA 方向）。"""
    K = len(g)
    rank = np.empty(K, dtype=float)
    order = np.argsort(-g)
    for i, k in enumerate(order):
        rank[k] = i
    w = q ** rank
    return p_tx * w / float(np.sum(w))


# ------------------------------------------------------------------ 打包
def pack_rsma(params: ZhaoParams, g, rho, pc):
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_c = pc * p_tx
    p_k = np.full(len(g), (p_tx - p_c) / len(g))
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
    a = params.optimal_a(rho, r_p, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_p, rho)
    return {"sum_c": float(np.sum(c)), "c": c, "rho": np.array(rho),
            "a": a, "r_p": r_p, "r_0c": r_0c, "p_comp": p_comp,
            "pc_frac": p_c / max(p_tx, 1e-12)}


def pack_noma(params: ZhaoParams, g, rho, q):
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_k = nomad_powers(g, p_tx, q) if q != 1.0 else np.full(len(g), p_tx / len(g))
    r = noma_sic_rates(params, g, p_k)
    c = r / np.asarray(rho)
    if not np.all(c >= params.c_min - 1e-6):
        return None
    return {"sum_c": float(np.sum(c)), "c": c, "rho": np.array(rho),
            "p_comp": p_comp}


def pack_sdma(params: ZhaoParams, g, rho):
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_k = np.full(len(g), p_tx / len(g))
    _, r_p, _ = params.rsma_rates(g, 0.0, p_k)
    c = r_p / np.asarray(rho)
    if not np.all(c >= params.c_min - 1e-6):
        return None
    return {"sum_c": float(np.sum(c)), "c": c, "rho": np.array(rho),
            "p_comp": p_comp}


def pack_nonsem(params: ZhaoParams, g, pc):
    """Non-semantic-RSMA：ρ=1、p_comp=0，保留 RSMA 公共流结构。"""
    rho = np.ones(len(g))
    p_tx = params.P_max
    p_c = pc * p_tx
    p_k = np.full(len(g), (p_tx - p_c) / len(g))
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
    a = params.optimal_a(rho, r_p, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_p, rho)
    return {"sum_c": float(np.sum(c))}


# ------------------------------------------------------------------ 坐标搜索
def coord_search(pack_fn, K: int, n_pass: int = 1):
    best = None
    for r in RHO_GRID:
        cand = pack_fn(np.full(K, r))
        if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
            best = cand
    if best is None:
        return None
    rho = best["rho"].copy()
    for _ in range(n_pass):
        for k in range(K):
            cur = best
            for r in RHO_GRID:
                trial = rho.copy()
                trial[k] = r
                cand = pack_fn(trial)
                if cand is not None and cand["sum_c"] > cur["sum_c"]:
                    cur = cand
            if cur is not best:
                best = cur
                rho = best["rho"].copy()
    return best


def solve_rsma(params, g):
    """RSMA：24→14 点 p_c 网格 × ρ 坐标搜索（定标用最优结构）。"""
    K = len(g)
    best = None
    for pc in PC_GRID:
        cand = coord_search(lambda rho: pack_rsma(params, g, rho, pc), K)
        if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
            cand["pc"] = pc
            best = cand
    return best


# ------------------------------------------------------------------ 主流程
def main() -> int:
    d = np.load(CACHE)
    g_all = d["gamma0"][:N_STATES]
    K = g_all.shape[1]
    print(f"[smoke] V2X states={N_STATES} K={K} M={ZhaoParams().M}")
    print(f"[smoke] gamma dB: min {10*np.log10(g_all.min()):.1f} "
          f"median {10*np.log10(np.median(g_all)):.1f} "
          f"max {10*np.log10(g_all.max()):.1f}")

    rows = []
    for p0 in P0_GRID:
        for cmin in CMIN_GRID:
            params = ZhaoParams(p0=p0, c_min=cmin)
            acc = {"rsma": [], "noma": {q: [] for q in NOMA_Q},
                   "sdma": [], "nonsem": [], "rsma_infeas": 0,
                   "sdma_infeas": 0, "noma_infeas": 0}
            struct = {"rho_uniq": [], "rho_minfrac": [], "share": [],
                      "bind": [], "a_cover": [], "pc": [], "weak": []}
            for g in g_all:
                b = solve_rsma(params, g)
                if b is None:
                    acc["rsma_infeas"] += 1
                    continue
                acc["rsma"].append(b["sum_c"])
                # ---- 结构指标 ----
                ru = np.unique(np.round(b["rho"], 2))
                struct["rho_uniq"].append(len(ru))
                struct["rho_minfrac"].append(float(np.mean(b["rho"] <= 0.2501)))
                struct["share"].append(b["p_comp"] / params.P_max)
                struct["bind"].append(float(np.mean(b["c"] <= 1.05 * cmin)))
                a_lo = np.maximum(0.0, cmin * b["rho"] - b["r_p"])
                struct["a_cover"].append(float(np.sum(a_lo)) / max(b["r_0c"], 1e-9))
                struct["pc"].append(b["pc"])
                wi = int(np.argmin(g))
                struct["weak"].append((b["rho"][wi], b["a"][wi], b["c"][wi]))
                # ---- 基线 ----
                for q in NOMA_Q:
                    nb = coord_search(lambda rho: pack_noma(params, g, rho, q), K)
                    if nb is None:
                        acc["noma_infeas"] += 1
                    else:
                        acc["noma"][q].append(nb["sum_c"])
                sb = coord_search(lambda rho: pack_sdma(params, g, rho), K)
                if sb is None:
                    acc["sdma_infeas"] += 1
                else:
                    acc["sdma"].append(sb["sum_c"])
                ns_best = None
                for pc in PC_GRID:
                    nc = pack_nonsem(params, g, pc)
                    if nc is not None and (ns_best is None or nc["sum_c"] > ns_best):
                        ns_best = nc["sum_c"]
                if ns_best is not None:
                    acc["nonsem"].append(ns_best)

            rsma = float(np.mean(acc["rsma"])) if acc["rsma"] else float("nan")
            noma_q_mean = {q: (float(np.mean(acc["noma"][q])) if acc["noma"][q]
                                else float("nan")) for q in NOMA_Q}
            sdma = float(np.mean(acc["sdma"])) if acc["sdma"] else float("nan")
            nonsem = float(np.mean(acc["nonsem"])) if acc["nonsem"] else float("nan")
            best_q = max(NOMA_Q, key=lambda q: (noma_q_mean[q] if not np.isnan(noma_q_mean[q]) else -1))
            weak = np.array([w for w in struct["weak"]]) if struct["weak"] else np.zeros((0, 3))
            row = {
                "p0": p0, "cmin": cmin,
                "rsma_mbps": rsma / 1e6,
                "share_pct": 100 * float(np.mean(struct["share"])) if struct["share"] else float("nan"),
                "rho_uniq": float(np.mean(struct["rho_uniq"])) if struct["rho_uniq"] else float("nan"),
                "rho_minfrac": float(np.mean(struct["rho_minfrac"])) if struct["rho_minfrac"] else float("nan"),
                "bind_frac": float(np.mean(struct["bind"])) if struct["bind"] else float("nan"),
                "a_cover": float(np.mean(struct["a_cover"])) if struct["a_cover"] else float("nan"),
                "pc_mean": float(np.mean(struct["pc"])) if struct["pc"] else float("nan"),
                "weak_rho": float(np.mean(weak[:, 0])) if len(weak) else float("nan"),
                "weak_a_mbps": float(np.mean(weak[:, 1])) / 1e6 if len(weak) else float("nan"),
                "weak_c_over_cmin": float(np.mean(weak[:, 2] / cmin)) if len(weak) else float("nan"),
                "noma_eq_mbps": noma_q_mean[1.0] / 1e6,
                "noma_best_q": best_q,
                "noma_best_mbps": noma_q_mean[best_q] / 1e6,
                "noma_ratio": noma_q_mean[best_q] / rsma if rsma else float("nan"),
                "sdma_mbps": sdma / 1e6,
                "sdma_ratio": sdma / rsma if rsma else float("nan"),
                "nonsem_mbps": nonsem / 1e6,
                "rsma_infeas": acc["rsma_infeas"],
                "sdma_infeas": acc["sdma_infeas"],
                "noma_infeas": acc["noma_infeas"] // len(NOMA_Q),
            }
            rows.append(row)
            print(f"p0={p0:<5} cmin={cmin/1e6:<4.1f}M | RSMA {row['rsma_mbps']:7.1f} "
                  f"share {row['share_pct']:5.1f}% rhoU {row['rho_uniq']:.1f} "
                  f"minF {row['rho_minfrac']:.2f} bind {row['bind_frac']:.2f} "
                  f"aCov {row['a_cover']:.2f} pc {row['pc_mean']:.3f} | "
                  f"wρ {row['weak_rho']:.2f} wa {row['weak_a_mbps']:.1f} "
                  f"wc/cmin {row['weak_c_over_cmin']:.2f} | "
                  f"NOMA {row['noma_best_mbps']:7.1f} (q{best_q}) r {row['noma_ratio']:.2f} | "
                  f"SDMA {row['sdma_mbps']:7.1f} r {row['sdma_ratio']:.2f} | "
                  f"NonSem {row['nonsem_mbps']:6.1f} | inf R{row['rsma_infeas']}/S{row['sdma_infeas']}/N{row['noma_infeas']}",
                  flush=True)

    csv_path = os.path.join(OUT, "calibration.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("[smoke] saved →", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
