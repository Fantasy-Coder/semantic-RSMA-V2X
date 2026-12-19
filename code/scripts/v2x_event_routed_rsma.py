# -*- coding: utf-8 -*-
"""v2x_event_routed_rsma.py —— 创新 2：事件相关度路由的 RSMA。

核心创新（文献空白，Hasan 2026 综述 p.10568–10569 列为公开挑战）：
  用 V2X 事件的"信息-用户需求矩阵" R(m,u) 约束 RSMA 的公共/私有流分配，
  使 p_c 不再是自由的优化变量（→0.995 退化），而是被信息结构约束到内点。

动机（用户的车道例子）：
  - 左车道前车减速 → 只影响左车道后车 + 中间车 → 私有流（定向）
  - 高速限速 → 所有车都需要 → 公共流（广播）
  - RSMA 天然支持这种分层，但 Zhao 2025 的模型里没有信息路由概念

数学：
  事件集 M = {m₁, ..., m_N}，每个事件有相关度向量 r_m = [R(m,u₁),...,R(m,u_K)]
  公共流速率需求：D_common = Σ_{m∈common} size(m) / (slot_time)
  私有流 k 速率需求：D_k = Σ_{m: R(m,u_k)>θ} size(m)·R(m,u_k) / slot_time

  新约束：
    r_0^c ≥ D_common    （公共流必须能承载所有广播事件）
    r_k^p ≥ D_k           （私有流 k 必须能承载定向事件）

  效果：p_c 被事件结构约束在内点，不再是退化边界解。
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

OUT = os.path.join(CODE, "results", "sem_event_rsma")
os.makedirs(OUT, exist_ok=True)

P0, CMIN = 0.04, 1e7
K, M = 8, 4
SLOT_S = 5e-3  # 5 ms slot
PC_GRID = tuple([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0])
RHO_GRID = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25)


# ======================================================================
# 1. V2X 事件模型（用户的车道例子）
# ======================================================================
def build_v2x_events(K=8):
    """构建 V2X 事件集，每个事件有相关度向量 [R(m,u_1),...,R(m,u_K)]。

    车道假设（用户的例子）：8 辆车，3 条车道
      左车道：车辆 0（前）、1（后）
      中间车道：车辆 2、3
      右车道：车辆 4（前）、5（后）
      路肩/汇入：车辆 6、7
    """
    events = []

    # ---- 公共事件（所有车都需要）----
    events.append({
        "name": "speed_limit_change",
        "type": "common",
        "size_bits": 200,       # ~25 bytes
        "relevance": np.ones(K),
    })
    events.append({
        "name": "traffic_signal_state",
        "type": "common",
        "size_bits": 300,
        "relevance": np.ones(K),
    })
    events.append({
        "name": "weather_alert",
        "type": "common",
        "size_bits": 400,
        "relevance": np.ones(K),
    })
    events.append({
        "name": "road_work_ahead",
        "type": "common",
        "size_bits": 350,
        "relevance": np.ones(K),
    })

    # ---- 私有事件（定向：只发给相关车辆）----
    # 左车道前车（车0）减速 → 影响左后车（1）+ 可能变道的中间车（2,3）
    r = np.zeros(K); r[1] = 1.0; r[2] = 0.5; r[3] = 0.5
    events.append({
        "name": "front_brake_left",
        "type": "private",
        "size_bits": 150,
        "relevance": r,
    })

    # 右车道前车（车4）减速 → 影响右后车（5）+ 可能变道的中间车（3）
    r = np.zeros(K); r[3] = 0.5; r[5] = 1.0
    events.append({
        "name": "front_brake_right",
        "type": "private",
        "size_bits": 150,
        "relevance": r,
    })

    # 中间车道有障碍 → 影响中间车（2,3）+ 可能变道的左右车（1,4）
    r = np.zeros(K); r[1] = 0.5; r[2] = 1.0; r[3] = 1.0; r[4] = 0.5
    events.append({
        "name": "obstacle_center",
        "type": "private",
        "size_bits": 200,
        "relevance": r,
    })

    # 紧急车辆接近 → 所有车（但优先给前方车辆）
    r = np.array([1.0, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0, 1.0])
    events.append({
        "name": "emergency_approach",
        "type": "common",
        "size_bits": 250,
        "relevance": r,
    })

    # 车辆变道意图 → 只影响相邻车道
    r = np.zeros(K); r[1] = 0.3; r[2] = 1.0; r[3] = 1.0; r[5] = 0.3
    events.append({
        "name": "lane_change_center",
        "type": "private",
        "size_bits": 100,
        "relevance": r,
    })

    return events


def compute_rate_demands(events, K, slot_s, rho_avg=0.4):
    """从事件相关度矩阵计算公共/私有流的速率需求（bps）。

    返回：
      D_common: 公共流必须承载的最低速率
      D_private: 每个用户的私有流必须承载的最低速率
    """
    D_common = 0.0
    D_private = np.zeros(K)

    for ev in events:
        size = ev["size_bits"]
        rel = ev["relevance"]

        if ev["type"] == "common":
            # 公共事件：公共流必须承载（压缩后的有效大小）
            D_common += size / rho_avg  # 压缩后需要更多符号
        else:
            # 私有事件：发给相关度 > 0.3 的用户
            for k in range(K):
                if rel[k] > 0.3:
                    D_private[k] += size * rel[k] / rho_avg

    # 转换为 per-slot 速率需求（bps）
    D_common /= slot_s
    D_private /= slot_s

    return D_common, D_private


# ======================================================================
# 2. 事件路由约束的 RSMA
# ======================================================================
def pack_event_routed(params, g, rho, pc, D_common, D_private):
    """带事件路由约束的 RSMA 打包。

    额外约束：
      r_0c ≥ D_common （公共流必须承载广播事件）
      r_k^p ≥ D_k     （私有流 k 必须承载定向事件）
    """
    p_comp = params.p0 * float(np.sum(params.load(rho)))
    p_tx = max(params.P_max - p_comp, 1e-9)
    p_c = pc * p_tx
    p_k = np.full(len(g), (p_tx - p_c) / len(g))
    r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

    # ---- 事件路由约束 ----
    # 公共流必须足够快
    if r_0c < D_common:
        return None  # 公共流太慢，广播事件无法及时送达

    # 私有流 k 必须足够快
    for k in range(len(g)):
        if r_p[k] < D_private[k]:
            return None  # 私有流太慢，定向事件无法及时送达

    # ---- 正常的 RSMA 优化 ----
    a = params.optimal_a(rho, r_p, r_0c)
    if a is None:
        return None
    c = params.semantic_rate(a, r_p, rho)
    return {
        "a": a, "rho": np.asarray(rho), "c": c,
        "sum_c": float(np.sum(c)),
        "r_0c": r_0c, "r_p": r_p,
        "p_comp": p_comp, "p_tx": p_tx, "pc": pc,
        "c_min_ok": bool(np.all(c >= params.c_min - 1e-6)),
    }


def pack_baseline(params, g, rho, pc):
    """基线（Zhao 2025）：无事件路由约束。"""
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
        "r_0c": r_0c, "r_p": r_p,
        "p_comp": p_comp, "p_tx": p_tx, "pc": pc,
        "c_min_ok": bool(np.all(c >= params.c_min - 1e-6)),
    }


def solve_event_routed(params, g, D_common, D_private, n_pass=1):
    """事件路由 RSMA：坐标搜索 + 事件约束。"""
    best = None
    # 均匀起点
    for pc in PC_GRID:
        for r in RHO_GRID:
            cand = pack_event_routed(params, g, np.full(K, r), pc, D_common, D_private)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
    if best is None:
        return None
    # 逐用户搜索
    rho = best["rho"].copy()
    for _ in range(n_pass):
        for k in range(K):
            cur = best
            for r in RHO_GRID:
                trial = rho.copy()
                trial[k] = r
                cand = pack_event_routed(params, g, trial, best["pc"], D_common, D_private)
                if cand is not None and cand["sum_c"] > cur["sum_c"]:
                    cur = cand
            if cur is not best:
                best = cur
                rho = best["rho"].copy()
    return best


def solve_baseline(params, g):
    """基线 RSMA（无事件约束）。"""
    best = None
    for pc in PC_GRID:
        for r in RHO_GRID:
            cand = pack_baseline(params, g, np.full(K, r), pc)
            if cand is not None and (best is None or cand["sum_c"] > best["sum_c"]):
                best = cand
    if best is None:
        return None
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
# 3. 主程序
# ======================================================================
def main():
    cache = os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz")
    if not os.path.exists(cache):
        print("ERROR: no channel cache")
        return 1
    d = np.load(cache)
    g_all = d["gamma0"][:24]
    print(f"[event-rsma] states={len(g_all)}, K={K}")

    # 事件模型
    events = build_v2x_events(K)
    print(f"[event-rsma] {len(events)} events:")
    for ev in events:
        rel_str = "".join("█" if r > 0.5 else ("▓" if r > 0.3 else "·") for r in ev["relevance"])
        print(f"  {ev['name']:<22} {ev['type']:<8} {ev['size_bits']:>4} bits  {rel_str}")

    # 计算速率需求
    for rho_avg in [0.4, 0.5]:
        D_common, D_private = compute_rate_demands(events, K, SLOT_S, rho_avg)
        print(f"\n[event-rsma] ρ_avg={rho_avg}:")
        print(f"  D_common = {D_common/1e6:.1f} Mbps (公共流最低需求)")
        print(f"  D_private = {np.array2string(D_private/1e6, precision=1)} Mbps (各私有流最低需求)")

    # 用 ρ_avg=0.5 的需求（保守估计）
    D_common, D_private = compute_rate_demands(events, K, SLOT_S, rho_avg=0.5)
    params = ZhaoParams(p0=P0, c_min=CMIN)
    params.M = M

    # 逐状态求解
    sums_event, sums_base = [], []
    pcs_event, pcs_base = [], []
    rho_prof_event, rho_prof_base = [], []
    feasible_event, feasible_base = 0, 0
    infeasible_reason = {"common_too_slow": 0, "private_too_slow": 0, "cmin": 0}

    for gi, g in enumerate(g_all):
        # 事件路由 RSMA
        sol_e = solve_event_routed(params, g, D_common, D_private)
        if sol_e:
            sums_event.append(sol_e["sum_c"])
            pcs_event.append(sol_e["pc"])
            rho_prof_event.append(sol_e["rho"].copy())
            feasible_event += 1
        else:
            # 检查不可行原因
            p_comp_min = params.p0 * K * 3.1
            p_tx = max(1.0 - p_comp_min, 1e-9)
            _, r_p_test, r_0c_test = params.rsma_rates(g, 0.5 * p_tx, np.full(K, 0.5 * p_tx / K))
            if r_0c_test < D_common:
                infeasible_reason["common_too_slow"] += 1
            elif np.any(r_p_test < D_private):
                infeasible_reason["private_too_slow"] += 1
            else:
                infeasible_reason["cmin"] += 1

        # 基线 RSMA
        sol_b = solve_baseline(params, g)
        if sol_b:
            sums_base.append(sol_b["sum_c"])
            pcs_base.append(sol_b["pc"])
            rho_prof_base.append(sol_b["rho"].copy())
            feasible_base += 1

    # 汇总
    print(f"\n{'='*60}")
    print(f"{'事件路由 RSMA':>30} | {'基线 (Zhao)':>15}")
    print(f"{'='*60}")
    me = np.mean(sums_event) / 1e6 if sums_event else 0
    mb = np.mean(sums_base) / 1e6 if sums_base else 0
    pe = np.mean(pcs_event) if pcs_event else 0
    pb = np.mean(pcs_base) if pcs_base else 0
    print(f"{'Σc (Mbps)':>30} | {me:>15.1f}")
    print(f"{'可行步数':>30} | {feasible_base:>15d}")
    print(f"{'p_c 均值':>30} | {pb:>15.3f}")
    if rho_prof_event:
        re = np.array(rho_prof_event)
        print(f"{'ρ 均值':>30} | {np.mean(np.array(rho_prof_base)):>15.3f}")
        print(f"{'ρ 唯一值':>30} | {np.mean([len(np.unique(np.round(r,2))) for r in rho_prof_base]):>15.1f}")
    print(f"{'='*60}")
    if feasible_event < len(g_all):
        print(f"\n事件路由不可行原因: {infeasible_reason}")
    if sums_event:
        print(f"\n代表性 ρ 剖面 (事件路由): {np.round(rho_prof_event[0], 2)}")
        print(f"代表性 p_c (事件路由): {pcs_event[0]:.3f}")
    if sums_base:
        print(f"代表性 ρ 剖面 (基线):   {np.round(rho_prof_base[0], 2)}")
        print(f"代表性 p_c (基线):   {pcs_base[0]:.3f}")

    # 保存
    results = {
        "event_routed": {
            "mean_mbps": me, "feasible": feasible_event, "total": len(g_all),
            "p_c_mean": pe,
            "rho_mean": float(np.mean(rho_prof_event)) if rho_prof_event else None,
            "sample_rho": rho_prof_event[0].tolist() if rho_prof_event else None,
        },
        "baseline": {
            "mean_mbps": mb, "feasible": feasible_base, "total": len(g_all),
            "p_c_mean": pb,
            "rho_mean": float(np.mean(rho_prof_base)) if rho_prof_base else None,
            "sample_rho": rho_prof_base[0].tolist() if rho_prof_base else None,
        },
        "demands": {
            "D_common_mbps": D_common / 1e6,
            "D_private_mbps": (D_private / 1e6).tolist(),
        },
        "infeasible_reasons": infeasible_reason,
    }
    out_path = os.path.join(OUT, "event_rsma_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[event-rsma] saved → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
