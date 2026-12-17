"""
  d6_calibrate.py —— 业务量 N0 标定（NOMA 口径修复 + min_rate 落地后重跑）
---------------------------------------------------------------------
  目的：
    1) 观察四方法（RSMA-Sem / RSMA-Bit / NOMA-Sem / OMA-Sem）在不同负载
       下的送达率 / 达标率 / 最弱用户表现；
    2) 验证 NOMA 修复后 owed_cap 回升、公共流账目修复后 RSMA 优势区；
    3) 为 default.yaml 的 semantic_units_per_slot（N0）选值：
       轻载（N0=20：论证最弱用户达标率 / 公平性 / κ 自适应）
       vs 中载（N0≈60–100：制造"带宽紧张区"，方法分化更明显）。

  实验控制：
    · 每个 (K, N0) 新建同 seed 实例再 reset —— 各 N0 / 各方法在
      **完全相同的信道**上比较（s1_smoke T5 已验证同 seed 逐位一致）；
    · 负载按 env 的拥塞结构 N(K) = N0·(1+0.8·(K−1)/K) 扫描；
    · 两个 EvenPolicy 变体：κ≈1（不压缩，看裸紧张度）与 κ=0.35
      （压缩救援上限：紧张区是否能靠压包救回来）。

  输出：终端精简表 + results/d6_calibration.csv（后续画图可直接用）

  运行：python scripts/d6_calibrate.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import EvenPolicy, RSMAV2XEnv, load_config

N0_GRID = [8, 12, 16, 20, 24, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500]
K_GRID = [3, 5, 8, 12]
LOAD_GAIN = 0.8                              # 与 env.reset 的 load_gain 一致
POLICIES = [("k1.0", 1.0), ("k0.35", 0.35)]  # (标签, EvenPolicy.kappa_mid)


def evaluate_grid(cfg) -> list:
    """扫 (K, N0, 策略, 方法)，返回行字典列表。"""
    rows = []
    for K in K_GRID:
        for n0 in N0_GRID:
            N = n0 * (1.0 + LOAD_GAIN * (K - 1) / K)
            # 同 seed 新实例 → reset 撒点相同 → 跨 N0 / 跨方法同信道
            env = RSMAV2XEnv(cfg, seed=0)
            env.reset(K, speed_kmh=50, override={"num_units": N})
            env.freeze(True)
            for tag, km in POLICIES:
                a = EvenPolicy(kappa_mid=km).act(env._obs(), env)
                for method in RSMAV2XEnv.ALL_METHODS:
                    info = env.evaluate(a, method=method)
                    sat = np.asarray(info.satisfaction, dtype=float)
                    uok = np.asarray(info.user_ok, dtype=bool)
                    delay_ok = np.asarray(info.delay_ms) <= 20.0 + 1e-6
                    rel_ok = np.asarray(info.success_prob) >= env.stop_prob
                    rate_ok = np.asarray(info.rate_sem) >= env.min_rate - 1e-9
                    weakest = int(uok[int(np.argmin(sat))])   # 最弱用户是否达标
                    rows.append({
                        "K": K, "n0": n0, "N": round(N, 2), "policy": tag,
                        "method": method,
                        "sat_mean": round(float(sat.mean()), 4),
                        "sat_min": round(float(sat.min()), 4),
                        "uok": round(float(uok.mean()), 4),
                        "delay_ok": round(float(delay_ok.mean()), 4),
                        "rel_ok": round(float(rel_ok.mean()), 4),
                        "rate_ok": round(float(rate_ok.mean()), 4),
                        "weakest_uok": weakest,
                        "sse_net": round(float(info.s_se_net), 2),
                        "reward": round(float(info.reward), 4),
                    })
    return rows


def print_table(rows: list, K: int, tag: str) -> None:
    """打印一张 精简表：行=N0，列=四方法，单元 = sat均值/sat最弱/uok。"""
    sub = [r for r in rows if r["K"] == K and r["policy"] == tag]
    methods = list(RSMAV2XEnv.ALL_METHODS)
    print(f"\n--- K={K} 策略 {tag}（单元: sat均值/sat最弱/uok）---")
    head = "  N0  N(K) |" + "|".join(f"{m:^16s}" for m in methods)
    print(head)
    print("-" * len(head))
    for n0 in N0_GRID:
        cells = []
        for m in methods:
            r = next(x for x in sub if x["n0"] == n0 and x["method"] == m)
            cells.append(f"{r['sat_mean']:4.2f}/{r['sat_min']:4.2f}/{r['uok']:4.2f}")
        N = next(x for x in sub if x["n0"] == n0)["N"]
        print(f"{n0:4d} {N:6.1f} | " + " | ".join(cells))


def print_tension(rows: list) -> None:
    """自动标出各 K 的"紧张起点"：κ≈1 下 OMA-Sem sat_mean 首次跌破 0.99 的 N0。"""
    print("\n=== 紧张区自动判读（OMA-Sem κ=1 组 sat_mean 首次 < 0.99） ===")
    for K in K_GRID:
        sub = [r for r in rows if r["K"] == K and r["policy"] == "k1.0"
               and r["method"] == RSMAV2XEnv.METHOD_OMA_SEM]
        hit = next((r["n0"] for r in sub if r["sat_mean"] < 0.99), None)
        print(f"  K={K:2d}: 紧张起点 N0 = {hit if hit is not None else '>'+str(N0_GRID[-1])}"
              f"   （κ=0.35 可救回: "
              f"{next((r['sat_mean'] for r in rows if r['K'] == K and r['n0'] == hit and r['policy'] == 'k0.35' and r['method'] == RSMAV2XEnv.METHOD_OMA_SEM), None) if hit is not None else '-'}）")


def main() -> None:
    cfg = load_config()
    rows = evaluate_grid(cfg)

    for K in K_GRID:
        for tag, _ in POLICIES:
            print_table(rows, K, tag)
    print_tension(rows)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "d6_calibration.csv")
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[已保存] {out_path}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
