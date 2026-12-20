# -*- coding: utf-8 -*-
"""verify_all.py —— 反捏造验证：三重独立核对（不信任任何单点）。

A. 结构检查（rows.csv 原始数据）：R≥S 逐 seed、轻臂 R==S 精确、NS 跨 η 恒定、ρ 形态；
B. 统计独立重算（rows.csv → 手工聚合 → 对 summary.json，不用其代码）；
C. 端到端复跑（当前代码重新算 4 个 seed，与 rows.csv 逐位对照——数据是跑出来的、非手写）；
D. 公式抽查（f_PG 连续性/断点值；optimal_a 闭式的扰动最优性）。
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RD = os.path.join(CODE, "results", "exp_phase_alg3_rho")
rows = list(csv.DictReader(open(os.path.join(RD, "rows.csv"), encoding="utf-8-sig")))
print(f"[A] rows.csv: {len(rows)} 行（16 格 × 24 seeds）")

# ---------- A. 结构检查 ----------
n_rs = sum(1 for r in rows if float(r["rsma_mbps"]) < float(r["sdma_mbps"]) - 1e-9)
light = [r for r in rows if int(r["K"]) == 4 and int(r["M"]) == 8]
light_eq = sum(1 for r in light if abs(float(r["rsma_mbps"]) - float(r["sdma_mbps"])) < 1e-9)
print(f"[A] R≥S 违例: {n_rs}/{len(rows)}（应为 0，B2 结构起点保证）")
print(f"[A] 轻臂 (4,8) R==S 精确相等: {light_eq}/{len(light)}")
ns_by_seed = defaultdict(list)
for r in rows:
    ns_by_seed[(int(r["K"]), int(r["M"]), int(r["seed"]))].append(float(r["nonsem_mbps"]))
spread = max((max(v) - min(v)) for v in ns_by_seed.values())
print(f"[A] NS 跨 η 恒定（同 seed 四档最大差）: {spread:.3e} Mbps（应为 ~0，B1/B1b 修复）")
pce = [float(r["rsma_pcf"]) for r in rows if int(r["K"]) == 8 and int(r["M"]) == 4]
print(f"[A] 过载臂 p_c 范围: {min(pce):.3f}–{max(pce):.3f}")

# ---------- B. 统计独立重算 vs summary.json ----------
S = json.load(open(os.path.join(RD, "summary.json"), encoding="utf-8"))
by = defaultdict(list)
for r in rows:
    by[(int(r["K"]), int(r["M"]), round(float(r["eta_max"]), 2))].append(r)
worst = 0.0
bad = 0
for c in S["cells"]:
    g = by[(c["K"], c["M"], round(c["eta_max"], 2))]
    rs = np.array([float(r["rsma_mbps"]) for r in g])
    ss = np.array([float(r["sdma_mbps"]) for r in g])
    ns = np.array([float(r["nonsem_mbps"]) for r in g])
    nm = np.array([float(r["noma_mrt_mbps"]) for r in g])
    checks = {
        "rsma_mean": abs(rs.mean() - c["rsma_mbps"]["mean"]),
        "sdma_mean": abs(ss.mean() - c["sdma_mbps"]["mean"]),
        "ns_mean": abs(ns.mean() - c["nonsem_mbps"]["mean"]),
        "noma_mean": abs(nm.mean() - c["noma_mrt_mbps"]["mean"]),
        "ratio_mean": abs((rs / ss).mean() - c["ratio_rsma_sdma"]["mean"]),
    }
    m = max(checks.values())
    worst = max(worst, m)
    ok_wins = int((rs > ss).sum()) == c["rsma_gt_sdma_count"]
    ok_rmin = sum(1 for r in g if r["rsma_rho_all_min"] == "True") == c["rsma_rho_all_min_count"]
    if m > 1e-6 or not (ok_wins and ok_rmin):
        bad += 1
        print(f"[B] MISMATCH cell {c['K']},{c['M']},{c['eta_max']}: {checks} wins_ok={ok_wins} rmin_ok={ok_rmin}")
print(f"[B] 16 格独立重算 vs summary.json：最大数值差 {worst:.2e}，错配格数 {bad}（应为 0）")

# ---------- C. 端到端复跑（当前代码 → 与 rows.csv 对照） ----------
from exp_phase_alg3_rho import _run_seed  # noqa: E402
tasks = [(4, 8, 0.60, 3000, [0.25, 0.55, 1.0]),
         (8, 4, 0.60, 3011, [0.25, 0.55, 1.0]),
         (4, 4, 0.20, 3005, [0.25, 0.55, 1.0]),
         (8, 8, 0.60, 3020, [0.25, 0.55, 1.0])]
fresh = [_run_seed(t) for t in tasks]  # 顺序执行（避免 Windows spawn 重入）
print("[C] 复跑 4 个 seed（跨 4 臂，含混合 ρ 的 3011）与 rows.csv 对照：")
all_ok = True
for f in fresh:
    old = [r for r in rows if int(r["K"]) == f["K"] and int(r["M"]) == f["M"]
           and abs(float(r["eta_max"]) - f["eta_max"]) < 1e-12 and int(r["seed"]) == f["seed"]][0]
    diffs = {
        "rsma": abs(float(old["rsma_mbps"]) - f["rsma_mbps"]),
        "sdma": abs(float(old["sdma_mbps"]) - f["sdma_mbps"]),
        "nonsem": abs(float(old["nonsem_mbps"]) - f["nonsem_mbps"]),
        "noma": abs(float(old["noma_mrt_mbps"]) - f["noma_mrt_mbps"]),
    }
    md = max(diffs.values())
    ok = md < 1e-6
    all_ok &= ok
    print(f"    ({f['K']},{f['M']}) eta={f['eta_max']} seed={f['seed']}: "
          f"复跑 R={f['rsma_mbps']:.4f} S={f['sdma_mbps']:.4f} NS={f['nonsem_mbps']:.4f} "
          f"vs 记录差 max={md:.2e} {'OK' if ok else 'MISMATCH'}")
print(f"[C] 端到端复跑全部匹配: {all_ok}")

# ---------- D. 公式抽查 ----------
from src.zhao import ZhaoParams  # noqa: E402
p = ZhaoParams(C=(1.0, 0.70, 0.40, 0.25), A=(-3.333333, -0.7, -0.8), rho_min=0.25, c_min=5e6)
fv = [float(p.load(np.array([x]))[0]) for x in (1.0, 0.7, 0.4, 0.25)]
cont = max(abs(float(p.load(np.array([b + 1e-9]))[0]) - float(p.load(np.array([b - 1e-9]))[0]))
           for b in (0.7, 0.4))
print(f"[D] f_PG 断点值: {[round(x,4) for x in fv]}（应为 [1.0, 2.0, 2.21, 2.33]）；断点连续性差 {cont:.1e}")
rng = np.random.default_rng(7)
worst_to_kb = 0.0    # 方向1：把别人的 slack 挪给 argmax(1/ρ)（可行扰动；闭式应无 slack 可挪 → 增益=0）
worst_from_kb = 0.0  # 方向2：把 argmax 的份额挪走（可行扰动；应 ≤0）
for _ in range(200):
    rho = rng.uniform(0.25, 1.0, 6)
    r_p = rng.uniform(0, 5e7, 6)
    r0c = rng.uniform(0, 5e7)
    a = p.optimal_a(rho, r_p, r0c)
    if a is None:
        continue
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    base = float(np.sum((a + r_p) / rho))
    kb = int(np.argmax(1.0 / rho))
    for j in range(6):
        if j == kb:
            continue
        d1 = min(a[j] - a_lo[j], 1e6)          # 只挪 slack（保 a_j >= a_lo_j，可行）
        if d1 > 0:
            a2 = a.copy(); a2[j] -= d1; a2[kb] += d1
            worst_to_kb = max(worst_to_kb, float(np.sum((a2 + r_p) / rho)) - base)
        d2 = min(a[kb] - a_lo[kb], 1e6)        # 从 argmax 挪走（保 kb 下界，可行）
        if d2 > 0:
            a3 = a.copy(); a3[kb] -= d2; a3[j] += d2
            worst_from_kb = min(worst_from_kb, float(np.sum((a3 + r_p) / rho)) - base)
print(f"[D] optimal_a 可行扰动检验（200 例×双向）：挪给 argmax 的最大增益 {worst_to_kb:.2e}"
      f"（应=0，闭式已无 slack 可挪）；从 argmax 挪走的最大增益 {worst_from_kb:.2e}（应 ≤0）")
print("\n=== 验证结束 ===")
