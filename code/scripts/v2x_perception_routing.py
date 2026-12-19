# -*- coding: utf-8 -*-
"""v2x_perception_routing.py —— 感知级（BEV特征）事件路由实验。

背景：文本级 V2X 事件（0.6 Mbps）远小于流容量（400+ Mbps），路由约束不绑定。
感知级（BEV协作感知特征）负载大得多——每车 10 Hz × 50 KB = 4 Mbps，
8 车共享 → 总需求 32 Mbps，开始接近流容量。

实验：把事件大小从文本级（100-400 bits）缩放到感知级（50-500 KB），
观察路由约束什么时候开始绑定。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams

OUT = os.path.join(CODE, "results", "perception_routing")
os.makedirs(OUT, exist_ok=True)

K, M = 8, 4
SLOT_S = 5e-3  # 5 ms slot


def build_perception_events(K=8, level="perception"):
    """构建感知级 V2X 事件（BEV 协作感知特征）。

    感知级数据量（Shi 2025 AccBEV、Where2comm 文献）：
    - 单帧 BEV 特征：~50 KB（压缩后）
    - 发送频率：10 Hz
    - 每车需求：50 KB × 10 Hz = 500 KB/s = 4 Mbps
    """
    if level == "text":
        scale = 1  # 原始文本级
    elif level == "light_perception":
        scale = 1000  # 轻量感知（关键特征）
    elif level == "full_perception":
        scale = 10000  # 全感知（完整 BEV）
    else:
        scale = 1

    events = []
    # 公共事件（广播给所有车）
    common_events = [
        ("speed_limit", 200 * scale),        # 200 bits → 200 KB → 2 MB
        ("traffic_signal", 300 * scale),
        ("weather_alert", 400 * scale),
        ("road_work", 350 * scale),
    ]
    for name, size in common_events:
        events.append({"name": name, "type": "common", "size_bits": size,
                       "relevance": np.ones(K)})

    # 组播事件（发给车道组）
    group_events = [
        ("front_brake_left", 150 * scale, [0, 1, 2, 3]),
        ("front_brake_right", 150 * scale, [3, 4, 5]),
        ("obstacle_center", 200 * scale, [1, 2, 3, 4]),
        ("lane_change", 100 * scale, [2, 3, 5]),
    ]
    for name, size, affected in group_events:
        r = np.zeros(K)
        for u in affected:
            r[u] = 1.0
        events.append({"name": name, "type": "group", "size_bits": size,
                       "relevance": r})

    # 私有事件（点对点）
    private_events = [
        ("vehicle_state_k", 50 * scale, k) for k in range(K)
    ]
    for name, size, target in private_events:
        r = np.zeros(K)
        r[target] = 1.0
        events.append({"name": name, "type": "private", "size_bits": size,
                       "relevance": r})

    return events


def compute_demands(events, K, slot_s, n_frames_per_slot=1):
    """计算各层的速率需求（bps）。"""
    D_common = 0.0
    D_group = {}  # 组播需求（按组）
    D_private = np.zeros(K)

    for ev in events:
        size = ev["size_bits"] * n_frames_per_slot  # 每时隙的比特数
        rel = ev["relevance"]

        if ev["type"] == "common":
            D_common += size / slot_s
        elif ev["type"] == "group":
            # 组播：发给所有相关用户
            group_key = tuple(np.where(rel > 0.5)[0])
            if group_key not in D_group:
                D_group[group_key] = 0
            D_group[group_key] += size / slot_s
        else:  # private
            target = int(np.argmax(rel))
            D_private[target] += size / slot_s

    return D_common, D_group, D_private


def check_binding(D_common, D_group, D_private, r_0c, r_p, K):
    """检查路由约束是否绑定。"""
    binding = {
        "common": D_common > r_0c,
        "groups": {},
        "private": {},
    }
    for g, demand in D_group.items():
        # 组播需求与组内最差私有流比较
        min_r_p = min(r_p[k] for k in g)
        binding["groups"][str(g)] = demand > min_r_p
    for k in range(K):
        binding["private"][k] = D_private[k] > r_p[k]
    return binding


def main():
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = M

    cache = np.load(os.path.join(CODE, "results", "zhao_beam_fair", "cache.npz"))
    gamma0 = cache["gamma0"][:8]

    # 获取典型的流速率（用标量 MRT 估算）
    g = gamma0[0]
    rho = np.full(K, 0.4)
    p_comp = params.p0 * np.sum(params.load(rho))
    p_tx = max(1.0 - p_comp, 1e-9)

    # 在不同 p_c 下的流速率
    print("=== 感知级事件路由：约束什么时候绑定？ ===\n")

    for level_name, scale_label in [
        ("text", "文本级 (100-400 bits/event)"),
        ("light_perception", "轻量感知 (100-400 KB/event)"),
        ("full_perception", "全感知 (1-4 MB/event)"),
    ]:
        events = build_perception_events(K, level_name)
        D_common, D_group, D_private = compute_demands(events, K, SLOT_S)

        print(f"--- {scale_label} ---")
        print(f"  公共流需求: {D_common/1e6:.1f} Mbps")
        for g_key, demand in D_group.items():
            print(f"  组播需求 {g_key}: {demand/1e6:.1f} Mbps")
        print(f"  私有流需求: {np.array2string(D_private/1e6, precision=1)} Mbps")

        # 检查在不同 p_c 下的可用流速率
        for pc in [0.3, 0.5, 0.8, 0.95]:
            p_c = pc * p_tx
            p_k = np.full(K, (p_tx - p_c) / K)
            r_c, r_p, r_0c = params.rsma_rates(g, p_c, p_k)

            bind = check_binding(D_common, D_group, D_private, r_0c, r_p, K)
            any_bind = bind["common"] or any(bind["groups"].values()) or any(bind["private"].values())
            status = "BINDING" if any_bind else "not binding"
            print(f"  p_c={pc:.2f}: r_0c={r_0c/1e6:.1f} r_p[min]={np.min(r_p)/1e6:.1f} → {status}")
        print()

    # 保存结果
    results = {}
    for level in ["text", "light_perception", "full_perception"]:
        events = build_perception_events(K, level)
        D_common, D_group, D_private = compute_demands(events, K, SLOT_S)
        results[level] = {
            "D_common_mbps": D_common / 1e6,
            "D_group_mbps": {str(k): v/1e6 for k, v in D_group.items()},
            "D_private_mbps": (D_private / 1e6).tolist(),
        }

    with open(os.path.join(OUT, "perception_routing.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[perception] saved → {OUT}")


if __name__ == "__main__":
    main()
