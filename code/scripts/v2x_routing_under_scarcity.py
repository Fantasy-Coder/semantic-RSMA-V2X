# -*- coding: utf-8 -*-
"""v2x_routing_under_scarcity.py —— 感知级路由的优化决策实验。

当感知级需求（250 Mbps）超过流容量（61 Mbps）时，
优化器必须做"信息取舍"——这就是事件路由真正发挥作用的场景。

实验设计：
  1. 感知级事件集（12 个事件，总需求 250+ Mbps）
  2. 可用容量：公共流 ~61 Mbps + 私有流 ~50 Mbps
  3. 优化器决定：哪些事件走公共流、哪些走私有流、哪些被丢弃
  4. 输出：最优路由策略 + 交付的事件价值
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "routing_scarcity")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
SLOT_S = 5e-3


def build_events_with_priority(K=8):
    """构建带优先级的感知级事件集。"""
    events = [
        # (name, type, size_bits, priority, relevance_vector)
        # 公共事件（广播给所有车）
        ("speed_limit", "common", 200_000, 10, np.ones(K)),       # 安全关键
        ("traffic_signal", "common", 300_000, 9, np.ones(K)),    # 安全关键
        ("road_hazard", "common", 250_000, 10, np.ones(K)),       # 安全关键
        ("weather_alert", "common", 150_000, 5, np.ones(K)),     # 信息性

        # 组播事件（车道定向）
        ("front_brake_L", "group", 100_000, 10, np.array([1,1,1,0.5,0,0,0,0])),
        ("front_brake_R", "group", 100_000, 10, np.array([0,0,0,0.5,1,1,0,0])),
        ("obstacle_center", "group", 150_000, 8, np.array([0,0.5,1,1,0.5,0,0,0])),
        ("lane_change_C", "group", 80_000, 7, np.array([0,0,1,1,0,0.5,0,0])),

        # 私有事件（点对点）
        ("veh_state_0", "private", 50_000, 6, np.array([1,0,0,0,0,0,0,0])),
        ("veh_state_1", "private", 50_000, 6, np.array([0,1,0,0,0,0,0,0])),
        ("veh_state_2", "private", 50_000, 6, np.array([0,0,1,0,0,0,0,0])),
        ("veh_state_3", "private", 50_000, 6, np.array([0,0,0,1,0,0,0,0])),
        ("veh_state_4", "private", 50_000, 6, np.array([0,0,0,0,1,0,0,0])),
        ("veh_state_5", "private", 50_000, 6, np.array([0,0,0,0,0,1,0,0])),
        ("veh_state_6", "private", 50_000, 6, np.array([0,0,0,0,0,0,1,0])),
        ("veh_state_7", "private", 50_000, 6, np.array([0,0,0,0,0,0,0,1])),
    ]
    return events


def optimize_routing(events, r_0c, r_p, K, rho=0.4):
    """贪心路由优化：按优先级 × 受影响人数排序，依次分配到流。

    策略：
    1. 每个事件计算"价值密度" = priority × 受影响人数 / size
    2. 公共事件 → 公共流（如果剩余容量够）
    3. 组播/私有事件 → 私有流（如果对应用户的剩余容量够）
    4. 放不下的被丢弃
    """
    common_capacity = r_0c  # 原始比特容量（bps）
    priv_capacity = np.asarray(r_p).flatten()[:K]  # 各用户私有流容量
    remaining_common = float(common_capacity)
    remaining_priv = priv_capacity.astype(float).copy()

    # 计算每个事件的价值密度
    scored = []
    for ev in events:
        name, etype, size, priority, rel = ev
        n_affected = int(np.sum(rel > 0.3))
        value = priority * n_affected
        density = value / max(size, 1)
        scored.append((name, etype, size, priority, rel, value, density))

    # 按价值密度降序排序
    scored.sort(key=lambda x: -x[6])

    routed = []
    dropped = []
    total_value_delivered = 0
    total_value_all = 0

    for name, etype, size, priority, rel, value, density in scored:
        total_value_all += value

        if etype == "common":
            # 尝试放公共流
            if remaining_common >= size / SLOT_S:
                remaining_common -= size / SLOT_S
                routed.append({"name": name, "stream": "common", "size_bits": size})
                total_value_delivered += value
            else:
                dropped.append({"name": name, "stream": "common", "size_bits": size,
                                "reason": "common capacity insufficient"})
        elif etype == "group":
            # 组播：需要所有相关用户的私有流都有容量
            can_route = True
            for k in range(K):
                if rel[k] > 0.3 and remaining_priv[k] < size / SLOT_S:
                    can_route = False
                    break
            if can_route:
                for k in range(K):
                    if rel[k] > 0.3:
                        remaining_priv[k] -= size / SLOT_S
                routed.append({"name": name, "stream": "private(group)", "size_bits": size})
                total_value_delivered += value
            else:
                dropped.append({"name": name, "stream": "private(group)", "size_bits": size,
                                "reason": "group private capacity insufficient"})
        else:  # private
            target = int(np.argmax(rel))
            if remaining_priv[target] >= size / SLOT_S:
                remaining_priv[target] -= size / SLOT_S
                routed.append({"name": name, "stream": f"private(u{target})",
                               "size_bits": size})
                total_value_delivered += value
            else:
                dropped.append({"name": name, "stream": f"private(u{target})",
                                 "size_bits": size,
                                 "reason": "user private capacity insufficient"})

    return {
        "routed": routed, "dropped": dropped,
        "value_delivered": total_value_delivered,
        "value_total": total_value_all,
        "delivery_rate": total_value_delivered / max(total_value_all, 1),
        "remaining_common_mbps": remaining_common / 1e6,
        "remaining_priv_mbps": (remaining_priv / 1e6).tolist(),
    }


def main():
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    g = cache["gamma0"][0]
    rho = np.full(K, 0.4)

    # 获取流速率
    p_comp = params.p0 * np.sum(params.load(rho))
    p_tx = max(1.0 - p_comp, 1e-9)

    events = build_events_with_priority(K)

    print("=== 感知级路由的优化决策（需求 > 容量）===\n")

    for pc in [0.5, 0.8, 0.95]:
        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

        result = optimize_routing(events, r_0c, r_p, K, rho)

        print(f"--- p_c = {pc:.2f} (公共流容量 {float(r_0c)/1e6:.0f} Mbps) ---")
        print(f"  交付率: {result['delivery_rate']:.1%}")
        print(f"  路由事件: {len(result['routed'])}/{len(result['routed'])+len(result['dropped'])}")

        # 展示路由决策
        for r in result["routed"][:5]:
            print(f"    ✓ {r['name']:<20} → {r['stream']}")
        if len(result["routed"]) > 5:
            print(f"    ... (+{len(result['routed'])-5} more)")
        for d in result["dropped"][:3]:
            print(f"    ✗ {d['name']:<20} ({d['reason']})")
        if len(result["dropped"]) > 3:
            print(f"    ... (+{len(result['dropped'])-3} more dropped)")
        print()

    # 保存
    final = {}
    for pc in [0.5, 0.8, 0.95]:
        p_c = pc * p_tx
        p_k = np.full(K, (p_tx - p_c) / K)
        _, r_p, r_0c = params.rsma_rates(g, p_c, p_k)
        result = optimize_routing(events, r_0c, r_p, K, rho)
        final[f"pc_{pc}"] = {
            "delivery_rate": result["delivery_rate"],
            "n_routed": len(result["routed"]),
            "n_dropped": len(result["dropped"]),
        }

    with open(os.path.join(OUT, "routing_scarcity.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[routing-scarcity] saved → {OUT}")


if __name__ == "__main__":
    main()
