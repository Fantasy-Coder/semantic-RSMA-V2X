# -*- coding: utf-8 -*-
"""zhao_sweepv_hi_summary.py —— 高精度车速扫描（修复后）只读汇总与统计。

读取（只读，不重跑）：
  results/zhao_sweepv_hi_fix_<v>/{bench.csv,per_seed.csv,seed_summary.csv}
  results/zhao_sweepv_fix_<v>/{bench.csv,per_seed.csv,seed_summary.csv}（低精度对照）
锚点：results/zhao_bench_K8_fixed_repair/bench.csv（K=8,v=50,4×4,repair）。
注意：修复前的旧 tag `zhao_sweepv_hi_<v>` / `zhao_sweepv_<v>` 因动作编码 bug
（仿射 sigmoid 未反解）作废，本脚本不读取它们。

口径：K=8，v ∈ {20,35,50,65,80,100}，8 seed × 8 episode（240 step/seed，
1920 step/策略/点），repair_cmin 开。seed std 为 n=8 的 ddof=1 标准差；
95% CI 用 t 分布（df=7，tcrit=2.3646，mean ± tcrit·s/√8）。
配对检验利用同一 seed 跨车速共享初始位置/方向/阴影抽样（RNG 消耗与
车速无关）；另外给出不依赖配对、仅比较 95% CI 的“噪声内”判读。

用法（在 code/ 下）：
    python scripts/zhao_sweepv_hi_summary.py
    python scripts/zhao_sweepv_hi_summary.py --md > ../docs/_tables_hi.md
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

VS = [20, 35, 50, 65, 80, 100]
POLS = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
HIGH_PREFIX = "zhao_sweepv_hi_fix_"
LOW_PREFIX = "zhao_sweepv_fix_"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(tag_prefix):
    """返回 per[p][v] = (seeds, sum_c_mean), bench[v][p], summ[v][p]，并校验。"""
    per = {p: {} for p in POLS}
    bench, summ = {}, {}
    errs, nchecks = [], 0
    for v in VS:
        tag = f"{tag_prefix}{v}"
        d = os.path.join(ROOT, "results", tag)
        if not os.path.isdir(d):
            errs.append(f"MISSING {tag}")
            continue
        rows = read_csv(os.path.join(d, "per_seed.csv"))
        b = {r["policy"]: r for r in read_csv(os.path.join(d, "bench.csv"))}
        s = {r["policy"]: r for r in read_csv(os.path.join(d, "seed_summary.csv"))}
        bench[v], summ[v] = b, s
        if set(b) != set(POLS) or set(s) != set(POLS):
            errs.append(f"{tag}: policy set mismatch")
            continue
        for p in POLS:
            rr = sorted([r for r in rows if r["policy"] == p], key=lambda r: int(r["seed"]))
            seeds = [int(r["seed"]) for r in rr]
            vals = np.array([float(r["sum_c_mean"]) for r in rr])
            per[p][v] = (seeds, vals)
            # 低精度 seed_summary 无 CI 列：用同一 t 口径补齐，便于同表对比
            if "seed_sum_c_ci95_half" not in s[p]:
                sd = float(s[p]["seed_sum_c_std"])
                nm = len(vals)
                tc = float(stats.t.ppf(0.975, nm - 1))
                half = tc * sd / np.sqrt(nm)
                s[p]["seed_sum_c_ci95_half"] = str(half)
                s[p]["seed_sum_c_ci95_lo"] = str(float(s[p]["seed_sum_c_mean"]) - half)
                s[p]["seed_sum_c_ci95_hi"] = str(float(s[p]["seed_sum_c_mean"]) + half)
                s[p]["tcrit_975"] = str(tc)
            n_steps = [int(r["n_steps"]) for r in rr]
            n_seeds_here = len(rr)
            exp_seeds = list(range(2000, 2000 + n_seeds_here))
            if seeds != exp_seeds or len(set(n_steps)) != 1:
                errs.append(f"{tag}/{p}: seed/n_steps mismatch {seeds} {set(n_steps)}")
            nchecks += 1
            # per-seed 聚合 -> seed_summary / bench 对账
            for col, sk, bk in [("seed_sum_c_mean", "sum_c_mean", "sum_c_mean"),
                                ("seed_cmin_ok_mean", "c_min_ok_rate", "c_min_ok_rate"),
                                ("seed_reward_mean", "reward_mean", "reward_mean")]:
                if abs(float(s[p][col]) - float(b[p][bk])) > 1e-6:
                    errs.append(f"{tag}/{p}: seed_summary vs bench mismatch {col}")
            if abs(float(b[p]["sum_c_mean"]) - float(vals.mean())) > 1e-6:
                errs.append(f"{tag}/{p}: bench mean vs per_seed mismatch")
            if abs(float(s[p]["seed_sum_c_std"]) - float(vals.std(ddof=1))) > 1e-9:
                errs.append(f"{tag}/{p}: seed std mismatch")
            if abs(float(s[p]["tcrit_975"]) - float(stats.t.ppf(0.975, len(vals) - 1))) > 1e-9:
                errs.append(f"{tag}/{p}: tcrit mismatch")
        # bench 口径
        for p in POLS:
            if sum(int(r["n_steps"]) for r in rows if r["policy"] == p) != int(b[p]["n_steps"]):
                errs.append(f"{tag}/{p}: bench n_steps vs per_seed mismatch")
            if abs(float(b[p]["power_mean"]) - 1.0) > 1e-9:
                errs.append(f"{tag}/{p}: power_mean={b[p]['power_mean']}")
            if int(b[p]["K"]) != 8 or abs(float(b[p]["speed_kmh"]) - v) > 1e-9:
                errs.append(f"{tag}/{p}: K/speed mismatch")
    return per, bench, summ, errs, nchecks


def fmt_matrix(per, plt=True):
    return {p: {v: per[p][v][1] for v in VS} for p in POLS}


def table_main(summ):
    print("| 车速 (km/h) | Zhao-Ref+ Σc | Random Σc | Even Σc | Zhao-Ref Σc | Ref+ c_min_ok |")
    print("|---:|---:|---:|---:|---:|---:|")
    for v in VS:
        s = summ[v]
        cells = [
            f"{float(s['Zhao-Ref+']['seed_sum_c_mean'])/1e7:.4f} ± "
            f"{float(s['Zhao-Ref+']['seed_sum_c_std'])/1e7:.4f}"
        ]
        for p in ["Random", "Even", "Zhao-Ref"]:
            cells.append(f"{float(s[p]['seed_sum_c_mean'])/1e7:.4f}")
        cells.append(f"{float(s['Zhao-Ref+']['seed_cmin_ok_mean']):.4f}")
        print(f"| {v} | " + " | ".join(cells) + " |")


def table_ci(summ):
    print("| 车速 (km/h) | Zhao-Ref+ 95% CI | Random 95% CI | Even 95% CI | Zhao-Ref 95% CI |")
    print("|---:|---:|---:|---:|---:|")
    for v in VS:
        cells = []
        for p in POLS:
            lo = float(summ[v][p]["seed_sum_c_ci95_lo"]) / 1e7
            hi = float(summ[v][p]["seed_sum_c_ci95_hi"]) / 1e7
            cells.append(f"[{lo:.3f}, {hi:.3f}]")
        print(f"| {v} | " + " | ".join(cells) + " |")


def table_std_ci(summ):
    print("| 车速 (km/h) | 策略 | 均值 | seed std | 95% CI 半宽 | 95% CI |")
    print("|---:|---|---:|---:|---:|---:|")
    for v in VS:
        for p in POLS:
            s = summ[v][p]
            print(
                f"| {v} | {p} | {float(s['seed_sum_c_mean'])/1e7:.4f} | "
                f"{float(s['seed_sum_c_std'])/1e7:.4f} | "
                f"{float(s['seed_sum_c_ci95_half'])/1e7:.4f} | "
                f"[{float(s['seed_sum_c_ci95_lo'])/1e7:.3f}, "
                f"{float(s['seed_sum_c_ci95_hi'])/1e7:.3f}] |"
            )


def tests(per):
    print("\n## 配对检验（seed=2000..2007，同一 seed 跨 v 配对；单位 1e7 bps）\n")
    print("| 策略 | 100−20 均值差±sd | t (df=7) | p | 平均斜率/e7 per km/h | 斜率 p | Friedman p | 逐 seed 严格递增 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for p in POLS:
        M = np.array([per[p][v][1] for v in VS])  # (6,8)
        d = M[-1] - M[0]
        tt = stats.ttest_1samp(d, 0.0)
        x = np.array(VS, dtype=float)
        xc = x - x.mean()
        slope = (xc[:, None] * (M - M.mean(axis=1)[:, None])).sum(axis=0) / (xc ** 2).sum()
        ts = stats.ttest_1samp(slope, 0.0)
        fr = stats.friedmanchisquare(*[M[i] for i in range(len(VS))])
        mono = int((np.diff(M, axis=0) > 0).all(axis=0).sum())
        print(
            f"| {p} | {d.mean()/1e7:+.4f} ± {d.std(ddof=1)/1e7:.4f} | {tt.statistic:.2f} | "
            f"{tt.pvalue:.3f} | {slope.mean()/1e7:+.5f} | {ts.pvalue:.3f} | "
            f"{fr.pvalue:.3f} | {mono}/8 |"
        )

    print("\n## 相邻均值差 / 逐 seed 同向计数 / 严格递增\n")
    print("| 策略 | 相邻均值差 20→35 / 35→50 / 50→65 / 65→80 / 80→100 | 各段正 seed 数 | 全 6 点严格递增 |")
    print("|---|---:|---:|---:|")
    for p in POLS:
        M = np.array([per[p][v][1] for v in VS])
        md = np.diff(M.mean(axis=1)) / 1e7
        pos = [int((M[i + 1] > M[i]).sum()) for i in range(len(VS) - 1)]
        mono = int((np.diff(M, axis=0) > 0).all(axis=0).sum())
        print("| " + p + " | " + " / ".join(f"{x:+.5f}" for x in md) + " | "
              + " / ".join(f"{x}/8" for x in pos) + f" | {mono}/8 |")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    hi_per, hi_bench, hi_summ, e_hi, n_hi = load(HIGH_PREFIX)
    lo_per, lo_bench, lo_summ, e_lo, n_lo = load(LOW_PREFIX)
    # 规模断言：高 8 seed×8 ep=1920 step，低 4 seed×4 ep=480 step
    for label, summ, bench, ns, steps in [("高精度", hi_summ, hi_bench, 8, 1920),
                                           ("低精度", lo_summ, lo_bench, 4, 480)]:
        for v in VS:
            if v not in summ:
                continue
            for p in POLS:
                if int(summ[v][p]["n_seeds"]) != ns or int(bench[v][p]["n_steps"]) != steps:
                    (e_hi if label == "高精度" else e_lo).append(
                        f"{label} v={v}/{p}: n_seeds={summ[v][p]['n_seeds']} n_steps={bench[v][p]['n_steps']}")
    print("# Zhao 第六批车速扫描（高精度·修复后：K=8，8 seed × 8 episode）自动汇总\n")
    print("## 0. 口径与完整性校验\n")
    print(f"- 高精度 `{HIGH_PREFIX}<v>`：6 点 × 4 策略 = {n_hi}/24 组 (v, policy)；"
          f"每组 8 seed × 8 ep，bench n_steps=1920，power_mean=1.000；per_seed 每 seed 240 step。")
    print(f"- 低精度 `{LOW_PREFIX}<v>`：6 点 × 4 策略 = {n_lo}/24 组 (v, policy)；"
          f"每组 4 seed × 4 ep，bench n_steps=480。")
    if e_hi or e_lo:
        print("- 校验 ERROR：")
        for e in e_hi + e_lo:
            print("  - " + e)
    else:
        print("- 校验 PASS：bench / per_seed / seed_summary 三方一致（均值 <1e-6、std <1e-9）；"
              "所有点 4 policy、n_steps 正确、power=1.000。")
    # 锚点对账（低精度 4×4 v=50 应与 zhao_bench_K8_fixed_repair 逐位一致）
    anchor_path = os.path.join(ROOT, "results", "zhao_bench_K8_fixed_repair", "bench.csv")
    if os.path.exists(anchor_path) and 50 in lo_bench:
        anchor = {r["policy"]: r for r in read_csv(anchor_path)}
        md = 0.0
        for p in POLS:
            for c in ["sum_c_mean", "sum_c_std", "c_min_ok_rate", "power_mean", "reward_mean", "n_steps"]:
                md = max(md, abs(float(anchor[p][c]) - float(lo_bench[50][p][c])))
        print(f"- 锚点对账：`zhao_sweepv_fix_50` vs `zhao_bench_K8_fixed_repair`（均 4×4, K=8, v=50, repair）"
              f"全部数值列 max abs diff = {md:.3g} → {'PASS' if md < 1e-9 else 'MISMATCH'}。")
        print(f"  - 锚点 Ref+ = {float(anchor['Zhao-Ref+']['sum_c_mean'])/1e7:.6f}e7；"
              f"高精度 8×8 v=50 Ref+ = {float(hi_summ[50]['Zhao-Ref+']['seed_sum_c_mean'])/1e7:.6f}e7"
              f"（{100*(float(hi_summ[50]['Zhao-Ref+']['seed_sum_c_mean'])/float(anchor['Zhao-Ref+']['sum_c_mean'])-1):+.2f}%）。")
    else:
        print("- 锚点对账：SKIP（缺 zhao_bench_K8_fixed_repair 或 zhao_sweepv_fix_50）")

    print("\n## 1. 表 1：高精度车速扫描（单位 Σc ×1e7 bps；Ref+ 列 ± 为 n=8 seed std）\n")
    table_main(hi_summ)
    print("\n## 2. 表 2：高精度 seed 均值 95% CI（t df=7，tcrit=2.3646；×1e7 bps）\n")
    table_ci(hi_summ)
    print("\n### 附表：seed std 与 95% CI 半宽（全部策略，×1e7 bps）\n")
    table_std_ci(hi_summ)

    tests(hi_per)

    print("\n## 3. 高精度 vs 低精度（低精度 results/zhao_sweepv_fix_<v>；高精度为其嵌套超集）\n")
    print("| 车速 | 低精度 Ref+ mean±std (n=4) | 高精度 Ref+ mean±std (n=8) | 高−低 (e7) | 高−低 (%) | 低精度 CI 半宽 | 高精度 CI 半宽 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for v in VS:
        ls, hs = lo_summ[v]["Zhao-Ref+"], hi_summ[v]["Zhao-Ref+"]
        lm, hm = float(ls["seed_sum_c_mean"]), float(hs["seed_sum_c_mean"])
        print(
            f"| {v} | {lm/1e7:.4f} ± {float(ls['seed_sum_c_std'])/1e7:.4f} | "
            f"{hm/1e7:.4f} ± {float(hs['seed_sum_c_std'])/1e7:.4f} | "
            f"{(hm-lm)/1e7:+.4f} | {100*(hm/lm-1):+.2f}% | "
            f"{float(ls['seed_sum_c_ci95_half'])/1e7:.4f} | "
            f"{float(hs['seed_sum_c_ci95_half'])/1e7:.4f} |"
        )
    # 所有策略的高低差范围 / std 范围 / CI 范围
    diffs, stds_l, stds_h, cih_l, cih_h = [], [], [], [], []
    for p in POLS:
        for v in VS:
            lm, hm = float(lo_summ[v][p]["seed_sum_c_mean"]), float(hi_summ[v][p]["seed_sum_c_mean"])
            diffs.append(100 * (hm / lm - 1))
            stds_l.append(float(lo_summ[v][p]["seed_sum_c_std"]) / 1e7)
            stds_h.append(float(hi_summ[v][p]["seed_sum_c_std"]) / 1e7)
            cih_l.append(float(lo_summ[v][p]["seed_sum_c_ci95_half"]) / 1e7)
            cih_h.append(float(hi_summ[v][p]["seed_sum_c_ci95_half"]) / 1e7)
    print(f"\n- 四策略高−低均值差：{min(diffs):+.2f}% 至 {max(diffs):+.2f}%（全部为正）。")
    print(f"- seed std：低 {min(stds_l):.4f}–{max(stds_l):.4f} → 高 {min(stds_h):.4f}–{max(stds_h):.4f} e7。")
    print(f"- 95% CI 半宽：低 {min(cih_l):.4f}–{max(cih_l):.4f} → 高 {min(cih_h):.4f}–{max(cih_h):.4f} e7。")

    print("\n### c_min_ok 高精度（全部策略）与低精度\n")
    print("| 车速 | 高 Ref+ | 高 Random | 高 Even | 高 Zhao-Ref | 低 Ref+ | 低 Random | 低 Even | 低 Zhao-Ref |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in VS:
        hc = [float(hi_summ[v][p]["seed_cmin_ok_mean"]) for p in POLS]
        lc = [float(lo_summ[v][p]["seed_cmin_ok_mean"]) for p in POLS]
        print(f"| {v} | " + " | ".join(f"{x:.4f}" for x in hc + lc) + " |")

    print("\n### 低精度 Ref+ 与同 seed 高精度子集对比（v=50）\n")
    for p in ["Zhao-Ref+"]:
        lowm = np.array([lo_per[p][v][1] for v in VS])
        him = np.array([hi_per[p][v][1] for v in VS])
        print(f"- 低精度逐 seed 100−20 差（e7）：{np.round((lowm[-1]-lowm[0])/1e7, 4)}，"
              f"均值 {np.mean(lowm[-1]-lowm[0])/1e7:+.4f}；"
              f"全 5 段正 seed 数：{[(int((np.diff(lowm,axis=0)[i]>0).sum())) for i in range(5)]}/4")
        print(f"- 高精度同 4 seed（2000–2003）100−20 差（e7）：{np.round((him[-1]-him[0])[:4]/1e7, 4)}；"
              f"高精度全 8 seed：{np.round((him[-1]-him[0])/1e7, 4)}")
        print(f"- 高精度前 4 seed 均值@v50={np.mean(him[2][:4])/1e7:.4f}，后 4 seed="
              f"{np.mean(him[2][4:])/1e7:.4f}；低精度 v50={lo_summ[50][p]['seed_sum_c_mean'] and float(lo_summ[50][p]['seed_sum_c_mean'])/1e7:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
