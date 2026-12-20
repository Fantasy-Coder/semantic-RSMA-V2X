# -*- coding: utf-8 -*-
"""kappa_all_stats.py —— 汇总所有 κ 实验的 24-seed 统计（含 v1 基线、κ=.25、κ=.5、holdout）。"""
import csv
import glob
import json
import os

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"


def boot_ci(x, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load_results(tag):
    p = os.path.join(V2, "code", "results", tag, "summary.json")
    if not os.path.exists(p):
        return []
    d = json.load(open(p, encoding="utf-8"))
    return d.get("results", [])


def cell_stats(results, K, M, kap, sb, v1r):
    g = [r for r in results if r["K"] == K and r["M"] == M and r["kappa"] == kap
         and abs(r["s_bar"] - sb) < 1]
    if not g:
        return None
    R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
    S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
    pcf = np.array([r["rsma"]["pcf"] if r["rsma"] else np.nan for r in g])
    nR = int(np.isfinite(R).sum())
    nS = int(np.isfinite(S).sum())
    okR = R[np.isfinite(R)]
    okS = S[np.isfinite(S)]
    out = {"n_seeds": len(g), "nR": nR, "nS": nS}
    if nR:
        try:
            Rv1 = np.array([float(v1r[(K, M, 0.6, int(r["seed"]))]["rsma_mbps"]) for r in g])
            dR = (okR - Rv1[np.isfinite(R)]).mean()
        except KeyError:
            dR = float("nan")  # holdout seeds 无 v1 基线
        out["rsma"] = {"mean": float(okR.mean()), "sd": float(okR.std(ddof=1)), "delta": float(dR)}
    if nS:
        try:
            Sv1 = np.array([float(v1r[(K, M, 0.6, int(r["seed"]))]["sdma_mbps"]) for r in g])
            dS = (okS - Sv1[np.isfinite(S)]).mean()
        except KeyError:
            dS = float("nan")
        out["sdma"] = {"mean": float(okS.mean()), "sd": float(okS.std(ddof=1)), "delta": float(dS)}
    if nR > 0 and nS > 0:
        both = np.isfinite(R) & np.isfinite(S)
        if both.sum() > 0:
            ratio = R[both] / S[both]
            ci = boot_ci(ratio)
            out["ratio"] = {"mean": float(ratio.mean()), "ci": ci, "n_both": int(both.sum())}
    out["pcf"] = float(np.nanmean(pcf)) if nR else None
    return out


def main():
    v1r = {}
    for row in csv.DictReader(open(os.path.join(V2, "code", "results", "exp_phase_alg3_rho", "rows.csv"),
                                   encoding="utf-8-sig")):
        v1r[(int(row["K"]), int(row["M"]), round(float(row["eta_max"]), 2), int(row["seed"]))] = row

    # 只用 dev seeds (3000-3023) 做主表（holdout 单独报）
    sources = {
        "dev_k025": load_results("exp_kappa_24seed_k025"),    # κ=.25 s̄=50M/100M, seeds 3000-3023
    }
    all_results = []
    for src in sources.values():
        all_results.extend(src)

    print("=" * 90)
    print("完整 (κ, K/M, s̄) 24-seed 统计表（η=0.6）")
    print("=" * 90)
    print(f"{'(K,M)':<8} {'κ':>4} {'s̄':>6} {'RSMA':>20} {'SDMA':>20} {'R/S [CI]':>25} {'p_c':>5}")
    print("-" * 90)

    # v1 基线（κ=0，从 phase rows 直接算）
    for (K, M) in [(4, 8), (8, 4)]:
        g = [v1r[k] for k in v1r if k[0] == K and k[1] == M and k[2] == 0.6]
        Rv1 = np.array([float(r["rsma_mbps"]) for r in g])
        Sv1 = np.array([float(r["sdma_mbps"]) for r in g])
        ratio = Rv1 / Sv1
        ci = boot_ci(ratio)
        print(f"({K},{M})  {0.0:>4} {'—':>6} {Rv1.mean():>8.1f}±{Rv1.std(ddof=1):.1f}    "
              f"{Sv1.mean():>8.1f}±{Sv1.std(ddof=1):.1f}    "
              f"{ratio.mean():.4f} [{ci[0]:.4f},{ci[1]:.4f}]   "
              f"{np.mean([float(r.get('pcf', r.get('rsma_pcf', 0))) for r in g]):.3f}")

    for (K, M) in [(4, 8), (8, 4)]:
        for kap in [0.25, 0.5]:
            for sb in [50e6, 100e6]:
                st = cell_stats(all_results, K, M, kap, sb, v1r)
                if st is None:
                    continue
                rs = st.get("rsma", {})
                sd = st.get("sdma", {})
                rt = st.get("ratio", {})
                rs_str = f"{rs['mean']:>8.1f}±{rs['sd']:.1f}(+{rs['delta']:.0f})" if rs else "—"
                sd_str = f"{sd['mean']:>8.1f}±{sd['sd']:.1f}({sd['delta']:+.0f})" if sd else f"无可行({st['nS']}/{st['n_seeds']})"
                rt_str = f"{rt['mean']:.3f} [{rt['ci'][0]:.3f},{rt['ci'][1]:.3f}]" if rt else "—"
                pcf_str = f"{st['pcf']:.3f}" if st.get("pcf") is not None else "—"
                feas_note = f" R:{st['nR']}/{st['n_seeds']} S:{st['nS']}/{st['n_seeds']}"
                print(f"({K},{M})  {kap:>4} {sb/1e6:>4.0f}M {rs_str:>20} {sd_str:>20} {rt_str:>25} {pcf_str:>5}{feas_note}")

    # 合并已有 κ=.5 24-seed 数据
    for src in [load_results("exp_kappa_24seed")]:
        all_results.extend(src)
    print("\n" + "=" * 90)
    print("独立 holdout（seeds 4000-4023，未参与任何诊断/调参）")
    print("=" * 90)
    ho = load_results("exp_kappa_holdout")
    if ho:
        for (K, M) in [(4, 8), (8, 4)]:
            g = [r for r in ho if r["K"] == K and r["M"] == M]
            if not g:
                continue
            R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
            S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
            nR = int(np.isfinite(R).sum())
            nS = int(np.isfinite(S).sum())
            okR = R[np.isfinite(R)]
            okS = S[np.isfinite(S)]
            print(f"({K},{M}) κ=0.5 s̄=50M holdout: R={okR.mean():.1f}±{okR.std(ddof=1):.1f} [{nR}/{len(g)}]  "
                  f"S={'无可行' if nS == 0 else f'{okS.mean():.1f}±{okS.std(ddof=1):.1f}'} [{nS}/{len(g)}]")
            if nR > 0 and nS > 0:
                both = np.isfinite(R) & np.isfinite(S)
                if both.sum() > 0:
                    ratio = R[both] / S[both]
                    ci = boot_ci(ratio)
                    print(f"  R/S = {ratio.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}] ({int(both.sum())} 共同可行)")


if __name__ == "__main__":
    main()
