# -*- coding: utf-8 -*-
"""v2x_accuracy_aware_rsma.py —— 创新模块：精度感知的 RSMA 资源分配。

核心创新（文献空白）：
  将 DeepSC 实测的精度-压缩比曲线 A(ρ) 耦合到 RSMA 功率分配中，
  使语义速率的优化不再是自由浮动的标量乘子，而是与任务精度挂钩。

数学公式：
  原始 Zhao 2025:  c_k = (a_k + r_k^p) / ρ_k           （无精度权重）
  本文创新:       c_k = A(ρ_k) · (a_k + r_k^p) / ρ_k   （精度加权语义速率）

  其中 A(ρ) 来自 DeepSC 可变压缩模型的实测曲线（word accuracy vs compression ratio）。

效果：
  - 当 ρ 小（高压缩）时 A(ρ) 低 → 语义速率被精度折扣
  - 当 ρ 大（低压缩）时 A(ρ) 高 → 语义速率全额
  - 优化器在"压缩增益（1/ρ）"与"精度损失（A(ρ)）"之间权衡 → 内点最优

来源文献：
  - Zhao 2025 (TCOM): ρ 为自由速率乘子，无精度耦合
  - Zhang 2023 (TCOM): η 与任务精度 A(η) 耦合（BKB 数据集实测）
  - Xie 2021 (TSP): DeepSC 语义编码器（Transformer + 可变压缩）
  - 本文: 首次将 DeepSC 实测 A(ρ) 接入 RSMA 功率分配
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams  # noqa: E402

OUT = os.path.join(CODE, "results", "sem_rsma_fusion")
os.makedirs(OUT, exist_ok=True)

P0, CMIN = 0.04, 1e7
K, M = 8, 4
B_HZ = 10e6
P_MAX = 1.0
PC_GRID = tuple([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0])
RHO_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)


# ======================================================================
# 1. 精度曲线 A(ρ)：从 DeepSC 实测加载，或用文献标准的假想曲线
# ======================================================================
def load_measured_curve():
    """加载 DeepSC 实测的 A(ρ) 曲线。"""
    path = os.path.join(CODE, "results", "sem_deepsc_big", "accuracy_curve.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        grid = data.get("fit_grid", {})
        if grid:
            return np.array(grid["rho"]), np.array(grid["A"]), "measured"
    return None, None, None


def hypothetical_curve():
    """假想的 A(ρ) 曲线（基于 Zhang 2023 BKB 实测的典型形状）。

    Zhang 2023 Table II: 压缩从 0 到 0.8 时分类精度从 ~0.95 降到 ~0.60。
    映射到我们的 ρ ∈ [0.25, 1.0]：
      ρ=1.0 → A=0.95（不压缩，全精度）
      ρ=0.5 → A=0.85（2×压缩，精度降 10pp）
      ρ=0.25 → A=0.70（4×压缩，精度降 25pp）
    """
    rho = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
                    0.95, 1.0])
    # 幂律拟合：A(ρ) = 0.60 + 0.35 * ρ^0.5
    A = 0.60 + 0.35 * np.sqrt(rho)
    return rho, A, "hypothetical_zhang2023"


def get_accuracy_fn(mode="hypothetical"):
    """返回 A(ρ) 插值函数。"""
    if mode == "measured":
        rho, A, src = load_measured_curve()
        if rho is None:
            mode = "hypothetical"
    if mode == "hypothetical":
        rho, A, src = hypothetical_curve()

    def A_fn(rho_val):
        return np.interp(rho_val, rho, A, left=A[0], right=A[-1])

    return A_fn, src


# ======================================================================
# 2. 精度感知的 RSMA 打包
# ======================================================================
def pack_accuracy_aware(params, g, rho, pc, A_fn):
    """给定 (ρ, p_c)：计算精度加权的语义速率。"""
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_c = pc * p_tx
    p_k = np.full(len(g), (p_tx - p_c) / len(g))
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

    # 精度权重
    acc = np.array([A_fn(r) for r in rho])

    # 闭式 a（精度加权版）
    a_lo = np.maximum(0.0, params.c_min * rho / np.maximum(acc, 1e-6) - r_p / np.maximum(acc, 1e-6))
    if float(np.sum(a_lo)) > r_0c + 1e-6:
        return None  # 不可行

    a = a_lo.copy()
    # 余额给 1/(ρ_k·A_k) 最大的用户（精度加权的最优分配）
    weight = 1.0 / (rho * np.maximum(acc, 1e-6))
    k_best = int(np.argmax(weight))
    a[k_best] += r_0c - float(np.sum(a_lo))

    # 精度加权语义速率
    c = acc * (a + r_p) / rho
    return {
        "a": a, "rho": np.asarray(rho), "c": c,
        "sum_c": float(np.sum(c)),
        "acc": acc, "p_comp": p_comp, "p_tx": p_tx, "pc": pc,
        "c_min_ok": bool(np.all(c >= params.c_min - 1e-6)),
    }


def pack_baseline(params, g, rho, pc):
    """基线：Zhao 2025 的原始模型（无精度权重）。"""
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_c = pc * p_tx
    p_k = np.full(len(g), (p_tx - p_c) / len(g))
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
    a = params.optimal_a(rho, r_p, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_p, rho)
    return {
        "a": a, "rho": np.asarray(rho), "c": c,
        "sum_c": float(np.sum(c)),
        "acc": np.ones(len(g)), "p_comp": p_comp, "p_tx": p_tx,
        "pc": pc,
        "c_min_ok": bool(np.all(c >= params.c_min - 1e-6)),
    }


# ======================================================================
# 3. 坐标搜索
# ======================================================================
def solve_accuracy_aware(params, g, A_fn, n_pass=1):
    """ρ 坐标搜索 × p_c 网格，最大化精度加权语义速率。"""
    best = None
    for pc in PC_GRID:
        for r in RHO_GRID:
            cand = pack_accuracy_aware(params, g, np.full(K, r), pc, A_fn)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
        if best is None:
            continue
        rho = best["rho"].copy()
        for _ in range(n_pass):
            for k in range(K):
                cur = best
                for r in RHO_GRID:
                    trial = rho.copy()
                    trial[k] = r
                    cand = pack_accuracy_aware(params, g, trial, best["pc"], A_fn)
                    if cand is not None and cand["sum_c"] > cur["sum_c"]:
                        cur = cand
                if cur is not best:
                    best = cur
                    rho = best["rho"].copy()
    return best


def solve_baseline(params, g):
    """基线：Zhao 2025 原始模型。"""
    best = None
    for pc in PC_GRID:
        for r in RHO_GRID:
            cand = pack_baseline(params, g, np.full(K, r), pc)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
        if best is None:
            continue
        rho = best["rho"].copy()
        for _ in range(1):
            for k in range(K):
                cur = best
                for r in RHO_GRID:
                    trial = rho.copy()
                    trial[k] = r
                    cand = pack_baseline(params, g, trial, best["pc"])
                    if cand is not None and cand["sum_c"] > cur["sum_c"]:
                        cur = cand
                if cur is not best:
                    best = cur
                    rho = best["rho"].copy()
    return best


# ======================================================================
# 4. 主程序：对比实验
# ======================================================================
def main():
    # 加载信道
    cache = os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz")
    if not os.path.exists(cache):
        print("ERROR: no channel cache found")
        return 1
    d = np.load(cache)
    g_all = d["gamma0"][:24]  # 24 个状态
    print(f"[fusion] states={len(g_all)}, K={K}, M={M}")

    # 参数
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 精度曲线
    results = {}
    for mode in ["hypothetical", "measured"]:
        A_fn, src = get_accuracy_fn(mode)
        print(f"\n=== A(ρ) 来源: {src} ===")

        # 打印曲线
        for r in [0.25, 0.50, 0.75, 1.0]:
            print(f"  A(ρ={r:.2f}) = {A_fn(r):.4f}")

        # 逐状态求解
        sums_acc, sums_base = [], []
        rho_prof, acc_prof = [], []
        for gi, g in enumerate(g_all):
            # 精度感知
            sol_acc = solve_accuracy_aware(params, g, A_fn)
            # 基线
            sol_base = solve_baseline(params, g)

            if sol_acc:
                sums_acc.append(sol_acc["sum_c"])
                rho_prof.append(sol_acc["rho"].copy())
                acc_prof.append(sol_acc["acc"].copy())
            if sol_base:
                sums_base.append(sol_base["sum_c"])

        mean_acc = np.mean(sums_acc) / 1e6 if sums_acc else 0
        mean_base = np.mean(sums_base) / 1e6 if sums_base else 0
        rho_arr = np.array(rho_prof) if rho_prof else np.zeros((0, K))
        acc_arr = np.array(acc_prof) if acc_prof else np.zeros((0, K))

        print(f"\n  精度感知 RSMA:  Σc = {mean_acc:.1f} Mbps")
        print(f"  基线 (Zhao):     Σc = {mean_base:.1f} Mbps")
        print(f"  比值: {mean_acc/max(mean_base,1e-9):.3f}×")
        if len(rho_arr) > 0:
            print(f"  ρ 均值: {np.mean(rho_arr):.3f}")
            print(f"  ρ 唯一值（均值）: {np.mean([len(np.unique(np.round(r,2))) for r in rho_arr]):.1f}")
            print(f"  ρ 贴下界比例: {np.mean(rho_arr <= 0.2501):.2f}")
            print(f"  A(ρ) 均值: {np.mean(acc_arr):.3f}")
            print(f"  最弱用户 ρ: {np.mean(rho_arr[:, np.argmin(g_all[0])]):.3f}")
            # 展示一个代表性解
            print(f"  代表性 ρ 剖面: {np.round(rho_arr[0], 2)}")

        results[mode] = {
            "accuracy_aware_mbps": mean_acc,
            "baseline_mbps": mean_base,
            "ratio": mean_acc / max(mean_base, 1e-9),
            "rho_mean": float(np.mean(rho_arr)) if len(rho_arr) else None,
            "rho_unique": float(np.mean([len(np.unique(np.round(r,2))) for r in rho_arr])) if len(rho_arr) else None,
            "rho_min_frac": float(np.mean(rho_arr <= 0.2501)) if len(rho_arr) else None,
            "acc_mean": float(np.mean(acc_arr)) if len(acc_arr) else None,
            "sample_rho": rho_arr[0].tolist() if len(rho_arr) else None,
        }

    # 保存
    out_path = os.path.join(OUT, "fusion_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[fusion] saved → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
