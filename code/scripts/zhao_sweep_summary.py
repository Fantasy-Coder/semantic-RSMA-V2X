# -*- coding: utf-8 -*-
"""zhao_sweep_summary.py —— 汇总 Zhao 第六批 K / 车速扫描（只读 CSV，不重跑）。

读取：
  results/zhao_sweepK_<K>/bench.csv      （K ∈ 2,3,4,5,6,7,8,10,12；v=50）
  results/zhao_sweepv_<v>/bench.csv      （v ∈ 20,35,50,65,80,100；K=8）
  results/zhao_sweep{K,v}_*/per_seed.csv / seed_summary.csv（若存在）
校验锚点：zhao_sweepK_8 == zhao_sweepv_50 == zhao_bench_K8_M_repair（逐位）。

用法（在 code/ 下）：
    python scripts/zhao_sweep_summary.py
    python scripts/zhao_sweep_summary.py --md > ../docs/_tables.md
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

KS = [2, 3, 4, 5, 6, 7, 8, 10, 12]
VS = [20, 35, 50, 65, 80, 100]
POLS = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
ANCHOR = "zhao_bench_K8_M_repair"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_bench(tag, kind, val):
    path = os.path.join(ROOT, "results", tag, "bench.csv")
    if not os.path.exists(path):
        return None, f"MISSING {tag}"
    rows = {r["policy"]: r for r in read_csv(path)}
    errs = []
    if set(rows) != set(POLS):
        errs.append(f"{tag}: policies={sorted(rows)}")
    for p in POLS:
        if p not in rows:
            continue
        r = rows[p]
        if int(r["n_steps"]) != 480:
            errs.append(f"{tag}/{p}: n_steps={r['n_steps']}")
        if abs(float(r["power_mean"]) - 1.0) > 1e-6:
            errs.append(f"{tag}/{p}: power_mean={r['power_mean']}")
        if kind == "K" and (int(r["K"]) != val or abs(float(r["speed_kmh"]) - 50.0) > 1e-9):
            errs.append(f"{tag}/{p}: K={r['K']} speed={r['speed_kmh']}")
        if kind == "v" and (int(r["K"]) != 8 or abs(float(r["speed_kmh"]) - val) > 1e-9):
            errs.append(f"{tag}/{p}: K={r['K']} speed={r['speed_kmh']}")
    return rows, errs


def fmt_e7(x, nd=4):
    return f"{float(x) / 1e7:.{nd}f}"


def fmt_ok(x):
    return f"{float(x):.3f}"


def get(rows, p, col):
    return float(rows[p][col])


def print_table(kind, data, tagfmt):
    if kind == "K":
        head = ["K", "Zhao-Ref+ Σc", "Random Σc", "Even Σc", "Zhao-Ref Σc", "Ref+ c_min_ok"]
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---:"] * len(head)) + "|")
    else:
        head = ["车速 (km/h)", "Zhao-Ref+ Σc", "Random Σc", "Even Σc", "Zhao-Ref Σc", "Ref+ c_min_ok"]
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---:"] * len(head)) + "|")
    for val, rows in data:
        if rows is None:
            print(f"| {val} | — | — | — | — | — |")
            continue
        cells = [str(val)]
        for p in POLS:
            cells.append(fmt_e7(get(rows, p, "sum_c_mean")))
        cells.append(fmt_ok(get(rows, "Zhao-Ref+", "c_min_ok_rate")))
        print("| " + " | ".join(cells) + " |")


def print_extra(kind, data):
    """seed 级波动 + 相对优势 + c_min_ok 全策略。"""
    print(f"\n### {kind} 扫描：seed 级均值±std（n=4，单位 1e7 bps；来自 per_seed.csv）\n")
    head = ["值"] + POLS
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(["---:"] * len(head)) + "|")
    for val, rows in data:
        if rows is None:
            continue
        tag = (f"zhao_sweepK_{val}" if kind == "K" else f"zhao_sweepv_{val}")
        p = os.path.join(ROOT, "results", tag, "seed_summary.csv")
        if not os.path.exists(p):
            continue
        ss = {r["policy"]: r for r in read_csv(p)}
        cells = [str(val)]
        for pol in POLS:
            s = ss[pol]
            cells.append(f"{fmt_e7(s['seed_sum_c_mean'], 3)} ± {fmt_e7(s['seed_sum_c_std'], 3)}")
        print("| " + " | ".join(cells) + " |")

    print(f"\n### {kind} 扫描：Ref+ 相对基线倍数、全策略 c_min_ok\n")
    print("| 值 | Ref+/Random | Ref+/Even | cmin_ok Ref+ | Random | Even | Ref |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for val, rows in data:
        if rows is None:
            continue
        rp = get(rows, "Zhao-Ref+", "sum_c_mean")
        print(
            f"| {val} | {rp / get(rows, 'Random', 'sum_c_mean'):.3f} | "
            f"{rp / get(rows, 'Even', 'sum_c_mean'):.3f} | "
            f"{fmt_ok(get(rows, 'Zhao-Ref+', 'c_min_ok_rate'))} | "
            f"{fmt_ok(get(rows, 'Random', 'c_min_ok_rate'))} | "
            f"{fmt_ok(get(rows, 'Even', 'c_min_ok_rate'))} | "
            f"{fmt_ok(get(rows, 'Zhao-Ref', 'c_min_ok_rate'))} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="输出 markdown（默认也是 markdown）")
    args = ap.parse_args()

    errors = []
    kdata, vdata = [], []
    for K in KS:
        rows, err = load_bench(f"zhao_sweepK_{K}", "K", K)
        kdata.append((K, rows))
        errors += err if isinstance(err, list) else ([err] if err else [])
    for v in VS:
        rows, err = load_bench(f"zhao_sweepv_{v}", "v", v)
        vdata.append((v, rows))
        errors += err if isinstance(err, list) else ([err] if err else [])

    print("# Zhao 第六批 K / 车速扫描 —— 自动汇总（单位：Σc × 1e7 bps）\n")
    print("## 表 1：K 扫描（v=50 km/h，4 seed × 4 episode = 480 步，repair_cmin 开）\n")
    print_table("K", kdata, "zhao_sweepK_{}")
    print("\n## 表 2：车速扫描（K=8，4 seed × 4 episode = 480 步，repair_cmin 开）\n")
    print_table("v", vdata, "zhao_sweepv_{}")
    print_extra("K", kdata)
    print_extra("v", vdata)

    # 单调性 / 拐点诊断
    print("\n## 自动诊断\n")
    for kind, data in [("K", kdata), ("v", vdata)]:
        print(f"### {kind}")
        for p in POLS:
            xs = [v for v, r in data if r is not None]
            ys = [get(r, p, "sum_c_mean") for v, r in data if r is not None]
            diffs = np.diff(ys)
            inc = int(np.sum(diffs > 0))
            dec = int(np.sum(diffs < 0))
            imax = int(np.argmax(ys))
            imin = int(np.argmin(ys))
            print(f"- {p}: 最大 {ys[imax]/1e7:.4f}e7 @ {xs[imax]}；最小 {ys[imin]/1e7:.4f}e7 @ {xs[imin]}；"
                  f"相邻上升 {inc}/{len(diffs)}、下降 {dec}/{len(diffs)}")
            print("  相邻差值(1e7): " + ", ".join(
                f"{xs[i]}→{xs[i+1]}: {diffs[i]/1e7:+.4f}" for i in range(len(diffs))))

    # 锚点一致性
    print("\n### 锚点校验")
    anchor_path = os.path.join(ROOT, "results", ANCHOR, "bench.csv")
    if os.path.exists(anchor_path):
        anchor = {r["policy"]: r for r in read_csv(anchor_path)}
        k8 = dict(kdata)[8]
        v50 = dict(vdata)[50]
        for tag, rows in [("zhao_sweepK_8", k8), ("zhao_sweepv_50", v50)]:
            if rows is None:
                print(f"- {tag}: MISSING")
                continue
            md = max(
                abs(float(anchor[p][c]) - float(rows[p][c]))
                for p in POLS for c in ["sum_c_mean", "sum_c_std", "c_min_ok_rate",
                                        "power_mean", "reward_mean"]
            )
            print(f"- {tag} vs {ANCHOR}: max abs diff = {md:.3g}")
    else:
        print(f"- anchor {ANCHOR} not found")

    # 旧（无 repair）K=4/12 对照：看 repair 对 Σc 与 c_min_ok 的影响
    print("\n### 旧无 repair K=4 / K=12 对照")
    for tag, K in [("zhao_bench_K4_M", 4), ("zhao_bench_K12_M", 12)]:
        oldp = os.path.join(ROOT, "results", tag, "bench.csv")
        if not os.path.exists(oldp):
            continue
        old = {r["policy"]: r for r in read_csv(oldp)}
        new = dict(kdata)[K]
        if new is None:
            continue
        print(f"- K={K} ({tag} → zhao_sweepK_{K})")
        for p in POLS:
            print(f"  - {p:10s} Σc: {float(old[p]['sum_c_mean'])/1e7:.4f} → "
                  f"{get(new, p, 'sum_c_mean')/1e7:.4f} e7 | "
                  f"c_min_ok: {float(old[p]['c_min_ok_rate']):.3f} → "
                  f"{get(new, p, 'c_min_ok_rate'):.3f} | "
                  f"reward: {float(old[p]['reward_mean']):+.3f} → "
                  f"{get(new, p, 'reward_mean'):+.3f}")

    # per-seed 逐 seed 的 v 趋势（看提速的 +1% 是否每个 seed 都成立）
    print("\n### v 扫描逐 seed Ref+ Σc（1e7）与单调性")
    for seed in [2000, 2001, 2002, 2003]:
        vals = []
        for v in VS:
            p = os.path.join(ROOT, "results", f"zhao_sweepv_{v}", "per_seed.csv")
            if not os.path.exists(p):
                vals.append(None); continue
            rr = [r for r in read_csv(p) if r["policy"] == "Zhao-Ref+" and int(r["seed"]) == seed]
            vals.append(float(rr[0]["sum_c_mean"]) / 1e7 if rr else None)
        if all(x is not None for x in vals):
            mono = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
            print(f"- seed {seed}: " + " → ".join(f"{x:.3f}" for x in vals) + f" | 严格递增={mono}")

    print("\n### 校验结果")
    if errors:
        for e in errors:
            print("- ERROR: " + e)
    else:
        print(f"- 全部 15 个 run 的 bench.csv 完整：4 policy/run，n_steps=480，power=1.000，K/speed 匹配；0 失败")
    # per_seed 对账（seed_summary 的 seed 均值应与 bench.csv 的 pooled mean 一致）
    print("### per-seed 对账")
    n_pass = 0
    for kind, data in [("K", kdata), ("v", vdata)]:
        for val, rows in data:
            tag = f"zhao_sweep{kind}_{val}"
            spp = os.path.join(ROOT, "results", tag, "seed_summary.csv")
            psp = os.path.join(ROOT, "results", tag, "per_seed.csv")
            if rows is None or not os.path.exists(spp) or not os.path.exists(psp):
                print(f"- WARN: {tag} per_seed/seed_summary 缺失")
                continue
            raw = read_csv(psp)
            nrows = len(raw)
            if nrows != 4 * len(POLS):
                print(f"- WARN: {tag} per_seed rows={nrows} (期望 16)")
            ss = {r["policy"]: r for r in read_csv(spp)}
            ok = True
            maxd = 0.0
            for p in POLS:
                if p not in ss:
                    print(f"- WARN: {tag} seed_summary 缺 {p}")
                    ok = False
                    continue
                maxd = max(
                    maxd,
                    abs(float(ss[p]["seed_sum_c_mean"]) - get(rows, p, "sum_c_mean")),
                    abs(float(ss[p]["seed_cmin_ok_mean"]) - get(rows, p, "c_min_ok_rate")),
                    abs(float(ss[p]["seed_reward_mean"]) - get(rows, p, "reward_mean")),
                )
            if ok and maxd <= 1e-6:
                n_pass += 1
            else:
                print(f"- MISMATCH: {tag} max|diff|={maxd:.3g}")
    print(f"- 对账 PASS {n_pass}/15（阈值 1e-6；逐 seed 重跑与 bench 的 Σc/c_min_ok/reward 一致）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
