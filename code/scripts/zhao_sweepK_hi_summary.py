# -*- coding: utf-8 -*-
"""zhao_sweepK_hi_summary.py —— 只读 CSV，汇总修复后高精度 K 扫描并做统计判断。

读取：
  · results/zhao_sweepK_hi_fix_<K>/  （修复后高精度 8 seed×8 ep）
  · results/zhao_sweepK_fix_<K>/     （修复后低精度 4 seed×4 ep，另一代理产出，含 bench/per_seed/seed_summary）
  · results/zhao_sweepK_<K>/         （修复前旧低精度 4 seed×4 ep，仅作 bug 历史对照）
不重跑实验，不修改任何结果文件。K∈{2,3,4,5,6,7,8,10,12}。
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KS = [2, 3, 4, 5, 6, 7, 8, 10, 12]
POLS = ["Zhao-Ref+", "Random", "Even", "Zhao-Ref"]
HI = "zhao_sweepK_hi_fix_{}"
LO_OLD = "zhao_sweepK_{}"
LO_FIX = "zhao_sweepK_fix_{}"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(tag):
    d = os.path.join(ROOT, "results", tag)
    bench = {r["policy"]: r for r in read_csv(os.path.join(d, "bench.csv"))}
    ps = read_csv(os.path.join(d, "per_seed.csv"))
    by = {p: sorted([r for r in ps if r["policy"] == p], key=lambda r: int(r["seed"])) for p in POLS}
    return bench, by


def load_bench(tag):
    d = os.path.join(ROOT, "results", tag)
    return {r["policy"]: r for r in read_csv(os.path.join(d, "bench.csv"))}


def vals(by, p):
    return np.array([float(r["sum_c_mean"]) for r in by[p]], dtype=float)


def ms(v):
    v = np.asarray(v, dtype=float)
    n = len(v)
    return float(v.mean()), float(v.std(ddof=1)), float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))


def welch(a, b):
    """Welch t：差值 a−b、95% CI、双侧 p、Welch df。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tcrit = stats.t.ppf(0.975, df)
    t = d / se if se > 0 else np.sign(d) * np.inf
    p = 2 * stats.t.sf(abs(t), df) if se > 0 else 1.0
    return float(d), float(tcrit * se), float(p), float(df)


def e7(x, nd=4):
    return f"{x / 1e7:.{nd}f}"


def main():
    high = {K: load(HI.format(K)) for K in KS}
    low_old = {K: load(LO_OLD.format(K)) for K in KS}
    low_fix = {K: load_bench(LO_FIX.format(K)) for K in KS}
    low_fix_ps = {K: load(LO_FIX.format(K))[1] for K in KS}

    print("=" * 78)
    print("0. 数据完整性与对账")
    print("=" * 78)
    ok_all = True
    for K in KS:
        bench, by = high[K]
        nrows = sum(len(by[p]) for p in POLS)
        nsteps = {int(float(bench[p]["n_steps"])) for p in POLS}
        pwr = max(abs(float(bench[p]["power_mean"]) - 1.0) for p in POLS)
        md = max(
            abs(vals(by, p).mean() - float(bench[p]["sum_c_mean"])) for p in POLS
        )
        ok = nrows == 32 and nsteps == {1920} and pwr < 1e-9 and md < 1e-6
        ok_all &= ok
        print(f"K={K:>2}: rows={nrows} n_steps={sorted(nsteps)} max|seedmean-bench mean|={md:.2e} "
              f"|power-1|={pwr:.1e} -> {'OK' if ok else 'FAIL'}")
    print("全部通过" if ok_all else "存在失败项")
    print("seeds:", [int(r["seed"]) for r in high[KS[0]][1]["Zhao-Ref+"]])
    for K in KS:
        md = max(abs(vals(low_fix_ps[K], p).mean() - float(low_fix[K][p]["sum_c_mean"])) for p in POLS)
        nrow = sum(len(low_fix_ps[K][p]) for p in POLS)
        if md >= 1e-6 or nrow != 16:
            print(f"WARN low-fix K={K}: rows={nrow}, max|seedmean-bench|={md:.2e}")
    print("修后低精度 zhao_sweepK_fix_<K> per_seed 完整（16 行/点=4 policy×4 seed），与 bench 均值对账通过（阈值 1e-6）")

    print("\n" + "=" * 78)
    print("1. 主表：高精度 K 扫描（8 seed × 8 episode = 1920 step/策略；单位 Σc×1e7 bps）")
    print("=" * 78)
    print("| K | Zhao-Ref+ Σc（均值±seed std） | Random Σc | Even Σc | Zhao-Ref Σc | Ref+ c_min_ok | Ref+ 人均 Σc/K |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for K in KS:
        bench, by = high[K]
        m, sd, _ = ms(vals(by, "Zhao-Ref+"))
        rm = vals(by, "Random").mean()
        em = vals(by, "Even").mean()
        zm = vals(by, "Zhao-Ref").mean()
        ok = float(bench["Zhao-Ref+"]["c_min_ok_rate"])
        print(f"| {K} | {e7(m)} ± {e7(sd)} | {e7(rm)} | {e7(em)} | {e7(zm)} | {ok:.4f} | {e7(m / K, 4)} ± {e7(sd / K, 4)} |")

    print("\n" + "=" * 78)
    print("2. 全部策略 seed 级均值 ± std 与 95% CI（t, df=7；单位 1e7）")
    print("=" * 78)
    for title, key in [("均值 ± seed std", "ms"), ("95% CI 半宽", "ci")]:
        print(f"\n### {title}\n")
        print("| K | " + " | ".join(POLS) + " |")
        print("|---:|" + "---:|" * len(POLS))
        for K in KS:
            _, by = high[K]
            cells = []
            for p in POLS:
                m, sd, half = ms(vals(by, p))
                cells.append(f"{e7(m)} ± {e7(sd)}" if key == "ms" else f"{e7(half)}")
            print(f"| {K} | " + " | ".join(cells) + " |")

    print("\n### Ref+ 95% CI 区间与 c_min_ok（全部策略）\n")
    print("| K | Ref+ 95% CI (1e7) | cmin_ok Ref+ | Random | Even | Zhao-Ref |")
    print("|---:|---:|---:|---:|---:|---:|")
    for K in KS:
        bench, by = high[K]
        m, sd, half = ms(vals(by, "Zhao-Ref+"))
        cells = [f"[{e7(m - half)}, {e7(m + half)}]"]
        for p in POLS:
            cells.append(f"{float(bench[p]['c_min_ok_rate']):.4f}")
        print(f"| {K} | " + " | ".join(cells) + " |")

    print("\n" + "=" * 78)
    print("3. K 曲线诊断（Ref+ 为主，兼看四策略）")
    print("=" * 78)
    for p in POLS:
        mu = np.array([vals(high[K][1], p).mean() for K in KS])
        dif = np.diff(mu)
        imax, imin = int(np.argmax(mu)), int(np.argmin(mu))
        print(f"\n[{p}] 最大 {mu[imax]/1e7:.4f} @ K={KS[imax]}；最小 {mu[imin]/1e7:.4f} @ K={KS[imin]}；"
              f"相邻上升 {int((dif > 0).sum())}/8，下降 {int((dif < 0).sum())}/8，"
              f"符号变化 {int((np.diff(np.sign(dif)) != 0).sum())} 次")
        print("  相邻差(1e7): " + ", ".join(f"{KS[i]}→{KS[i+1]}: {d/1e7:+.4f}" for i, d in enumerate(dif)))
        groups = [vals(high[K][1], p) for K in KS]
        f, pf = stats.f_oneway(*groups)
        h, ph = stats.kruskal(*groups)
        print(f"  单因素 ANOVA F={f:.3f}, p={pf:.4g}；Kruskal-Wallis H={h:.3f}, p={ph:.4g}")
        amax, amin = groups[imax], groups[imin]
        d, ci, pv, df = welch(amax, amin)
        print(f"  极差 {KS[imin]}→{KS[imax]}: Δ={d/1e7:+.4f}e7, Welch 95%CI ±{ci/1e7:.4f}, p={pv:.4g}, df={df:.1f}")

    ref = {K: vals(high[K][1], "Zhao-Ref+") for K in KS}
    print("\n--- Ref+：每个 K 与 K=8 的 Welch 检验（Δ=K−8） ---")
    rows8 = []
    for K in KS:
        if K == 8:
            continue
        d, ci, pv, df = welch(ref[K], ref[8])
        rows8.append((K, d, ci, pv))
    # Holm 校正
    order = np.argsort([r[3] for r in rows8])
    holm = np.empty(len(rows8))
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, rows8[idx][3] * (len(rows8) - rank)))
        holm[idx] = prev
    print("| K | Δ=K−8 (e7) | 95% CI 半宽 (e7) | p（Welch） | p_Holm |")
    print("|---:|---:|---:|---:|---:|")
    for i, (K, d, ci, pv) in enumerate(rows8):
        print(f"| {K} | {d/1e7:+.4f} | {ci/1e7:.4f} | {pv:.4g} | {holm[i]:.4g} |")

    print("\n--- Ref+：相邻 K 两两 Welch 检验 ---")
    print("| 对比 | Δ (e7) | 95% CI 半宽 (e7) | p |")
    print("|---|---:|---:|---:|")
    for i in range(len(KS) - 1):
        d, ci, pv, df = welch(ref[KS[i + 1]], ref[KS[i]])
        print(f"| {KS[i]}→{KS[i+1]} | {d/1e7:+.4f} | {ci/1e7:.4f} | {pv:.4g} |")

    print("\n--- 各策略 K 曲线之间的相关（9 点均值） ---")
    print("| | " + " | ".join(POLS) + " |")
    print("|---|" + "---|" * len(POLS))
    for p in POLS:
        mp = np.array([vals(high[K][1], p).mean() for K in KS])
        cells = []
        for q in POLS:
            mq = np.array([vals(high[K][1], q).mean() for K in KS])
            cells.append(f"{np.corrcoef(mp, mq)[0,1]:.3f}/{(stats.spearmanr(mp, mq).statistic):.3f}")
        print(f"| {p} | " + " | ".join(cells) + " |")
    print("（每格：Pearson/Spearman）")

    print("\n--- 相对优势（逐 seed 配对，mean±std；比值用各策略同 seed） ---")
    for base in ["Even", "Random"]:
        print(f"\nRef+ / {base}:")
        print("| K | 比值均值±std | 95% CI 半宽 | Ref+/Even 均值比 |")
        print("|---:|---:|---:|---:|")
        for K in KS:
            rp = vals(high[K][1], "Zhao-Ref+")
            bp = vals(high[K][1], base)
            ratio = rp / bp
            m, sd, half = ms(ratio)
            print(f"| {K} | {m:.3f} ± {sd:.3f} | {half:.3f} | {rp.mean()/bp.mean():.3f} |")

    print("\n--- 人均 Σc/K（Ref+） ---")
    per = np.array([vals(high[K][1], "Zhao-Ref+").mean() / K for K in KS])
    print("homogeneous:", " ".join(f"{K}:{x/1e7:.4f}" for K, x in zip(KS, per)))
    print("严格递减:", all(per[i] > per[i + 1] for i in range(len(per) - 1)))

    print("\n" + "=" * 78)
    print("4. K=2 单点杠杆；K=10 c_min_ok；K=8 谷底")
    print("=" * 78)
    for K in [2, 8]:
        v = ref[K]
        print(f"\nRef+ K={K}: 逐 seed (e7) = " + ", ".join(f"{x/1e7:.4f}" for x in v))
        print(f"  mean={v.mean()/1e7:.4f}, median={np.median(v)/1e7:.4f}, std={v.std(ddof=1)/1e7:.4f}, CV={v.std(ddof=1)/v.mean()*100:.1f}%")
        loo = [(v.sum() - x) / (len(v) - 1) for x in v]
        imax = int(np.argmax(v))
        print(f"  最大 seed={int(high[K][1]['Zhao-Ref+'][imax]['seed'])}: {v[imax]/1e7:.4f}；去该点均值 {loo[imax]/1e7:.4f}（−{(v.mean()-loo[imax])/v.mean()*100:.1f}%）；"
              f"LOO 范围 [{min(loo)/1e7:.4f}, {max(loo)/1e7:.4f}]")
    v2 = ref[2]
    lo = vals(low_old[2][1], "Zhao-Ref+")
    print(f"旧低精度(bug) K=2: seeds={', '.join(f'{x/1e7:.4f}' for x in lo)} mean={lo.mean()/1e7:.4f} std={lo.std(ddof=1)/1e7:.4f} "
          f"去最大(seed 2001)均值={(lo.sum()-lo.max())/(len(lo)-1)/1e7:.4f}（−{(lo.mean()-(lo.sum()-lo.max())/(len(lo)-1))/lo.mean()*100:.1f}%）")
    print("\nK=10 Ref+ c_min_ok 逐 seed:", [round(float(r["c_min_ok_rate"]), 4) for r in high[10][1]["Zhao-Ref+"]])
    print("K=10 各策略 cmin_ok:", {p: round(float(high[10][0][p]["c_min_ok_rate"]), 4) for p in POLS})
    kmin_ok = min(KS, key=lambda K: float(high[K][0]["Zhao-Ref+"]["c_min_ok_rate"]))
    print("Ref+ c_min_ok 最低的 K:", kmin_ok, float(high[kmin_ok][0]["Zhao-Ref+"]["c_min_ok_rate"]))

    print("\n" + "=" * 78)
    print("5. 修复效果：旧低精度(bug) vs 修后低精度(fix) 4seed×4ep 同 K 均值（e7）")
    print("=" * 78)
    print("| K | 策略 | 旧低精度(bug) | 修后低精度(fix) | 修复后−旧 | 相对旧 % |")
    print("|---:|---|---:|---:|---:|---:|")
    for K in KS:
        for p in POLS:
            oldm = float(low_old[K][0][p]["sum_c_mean"])
            fixm = float(low_fix[K][p]["sum_c_mean"])
            print(f"| {K} | {p} | {e7(oldm)} | {e7(fixm)} | {e7(fixm-oldm)} | {(fixm-oldm)/oldm*100:+.2f}% |")

    print("\n--- 旧低精度(bug) 与高精度(fix) 的同 K 均值差异（历史对照，整列作废，仅说明 bug 影响） ---")
    print("| K | 旧低精度 Ref+ | 高精度(fix) Ref+ | Δ=高fix−旧低 | Δ% | 修复后低精度 Ref+ |")
    print("|---:|---:|---:|---:|---:|---:|")
    for K in KS:
        oldm = float(low_old[K][0]["Zhao-Ref+"]["sum_c_mean"])
        hm = vals(high[K][1], "Zhao-Ref+").mean()
        fixm = float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"])
        print(f"| {K} | {e7(oldm)} | {e7(hm)} | {e7(hm-oldm)} | {(hm-oldm)/oldm*100:+.2f}% | {e7(fixm)} |")

    print("\n" + "=" * 78)
    print("6. 干净精度对比：高精度(fix, 8×8) vs 修后低精度(fix, 4×4)；Δ=高−低")
    print("=" * 78)
    print("| K | 策略 | 高精度 8×8 均值±seed std | 修后低精度 4×4 均值±seed std | Δ=高−低 | Δ% of 低 | Welch p | 高CI半宽 | |Δ|≤高CI? |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    n_within = n_total = 0
    pvals = []
    for K in KS:
        for p in POLS:
            hv = vals(high[K][1], p)
            hm, hsd, hhalf = ms(hv)
            lv = vals(low_fix_ps[K], p)
            lm, lsd, lhalf = ms(lv)
            d, wci, pv, wdf = welch(hv, lv)
            pvals.append(pv)
            n_total += 1
            inside = abs(hm - lm) <= hhalf
            n_within += int(inside)
            print(f"| {K} | {p} | {e7(hm)} ± {e7(hsd)} | {e7(lm)} ± {e7(lsd)} | {e7(hm-lm)} | {(hm-lm)/lm*100:+.2f}% | {pv:.4g} | {e7(hhalf)} | {'是' if inside else '否'} |")
    print(f"\n|高−低| ≤ 高精度95%CI半宽：{n_within}/{n_total} 个 (K,策略) 单元")
    print(f"Welch p<0.05 的单元数：{sum(1 for pv in pvals if pv < 0.05)}/{n_total}；"
          f"最小 p={min(pvals):.4g}；最大 p={max(pvals):.4g}")
    ref_deltas = [vals(high[K][1], "Zhao-Ref+").mean() - float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"]) for K in KS]
    print("Ref+ 绝对差范围(e7): [{:+.4f}, {:+.4f}]；相对差范围: [{:+.2f}%, {:+.2f}%]".format(
        min(ref_deltas) / 1e7, max(ref_deltas) / 1e7,
        min((vals(high[K][1], "Zhao-Ref+").mean() - float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"]))
            / float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"]) * 100 for K in KS),
        max((vals(high[K][1], "Zhao-Ref+").mean() - float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"]))
            / float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"]) * 100 for K in KS)))

    print("\n--- 高精度 fix 的 Ref+ 前4 seed(2000–2003)均值 vs 修后低精度 4×4（同 seed、不同 episode 数） ---")
    print("| K | 修后低精度 4×4 | 高精度前4 seed(×8ep) | 高精度后4 seed | 高精度全8 seed |")
    print("|---:|---:|---:|---:|---:|")
    for K in KS:
        lv = float(low_fix[K]["Zhao-Ref+"]["sum_c_mean"])
        hv = vals(high[K][1], "Zhao-Ref+")
        print(f"| {K} | {lv/1e7:.4f} | {hv[:4].mean()/1e7:.4f} | {hv[4:].mean()/1e7:.4f} | {hv.mean()/1e7:.4f} |")

    print("\n" + "=" * 78)
    print("7. Anchor 对账")
    print("=" * 78)
    anchor_path = os.path.join(ROOT, "results", "zhao_bench_K8_fixed_repair", "bench.csv")
    anchor = {r["policy"]: r for r in read_csv(anchor_path)}
    print("anchor zhao_bench_K8_fixed_repair（4seed×4ep）:")
    for p in POLS:
        print(f"  {p:10s} mean={e7(float(anchor[p]['sum_c_mean']))} cmin_ok={float(anchor[p]['c_min_ok_rate']):.4f} "
              f"n_steps={anchor[p]['n_steps']}")
    ac_path = os.path.join(ROOT, "results", "zhao_sweepK_hi_fix_anchor_K8", "bench.csv")
    if os.path.exists(ac_path):
        ac = {r["policy"]: r for r in read_csv(ac_path)}
        md = 0.0
        for p in POLS:
            for c in ["sum_c_mean", "sum_c_std", "c_min_ok_rate", "power_mean", "reward_mean", "n_steps"]:
                md = max(md, abs(float(ac[p][c]) - float(anchor[p][c])))
        print(f"复跑 zhao_sweepK_hi_fix_anchor_K8（4seed×4ep）vs 锚点：max abs diff = {md:.3g} -> {'逐位一致' if md == 0 else '有差异'}")
    else:
        print("未找到 zhao_sweepK_hi_fix_anchor_K8 复跑")
    h8 = vals(high[8][1], "Zhao-Ref+")
    m8, s8, half8 = ms(h8)
    am = float(anchor["Zhao-Ref+"]["sum_c_mean"])
    print(f"高精度 8×8 K=8 Ref+ = {m8/1e7:.4f} ± {s8/1e7:.4f} (95%CI ±{half8/1e7:.4f})；4×4 anchor = {am/1e7:.4f}；"
          f"Δ={((m8-am)/1e7):+.4f}e7（{(m8-am)/am*100:+.2f}%），anchor 落于高精度95%CI: {abs(m8-am)<=half8}")
    d, wci, pv, wdf = welch(h8, vals(low_fix_ps[8], "Zhao-Ref+"))
    print(f"高精度 8×8 vs 修后低精度 4×4 (K=8 Ref+) Welch：Δ={d/1e7:+.4f}e7, 95%CI半宽={wci/1e7:.4f}, p={pv:.4g}, df={wdf:.1f}")
    md_fix = max(abs(float(low_fix[8][p]["sum_c_mean"]) - float(anchor[p]["sum_c_mean"])) for p in POLS)
    print(f"zhao_sweepK_fix_8 vs anchor zhao_bench_K8_fixed_repair：max|Δmean|={md_fix:.3g}")
    print("高精度 K=8 其它策略：" + ", ".join(f"{p}={vals(high[8][1], p).mean()/1e7:.4f}" for p in POLS))


if __name__ == "__main__":
    main()
