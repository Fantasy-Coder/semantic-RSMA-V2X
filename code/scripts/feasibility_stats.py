# -*- coding: utf-8 -*-
"""feasibility_stats.py —— (κ, A_min) 可行域统计表。"""
import glob
import json
import os

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"
OUT = os.path.join(V2, "code", "results", "exp_feasibility_stats")
os.makedirs(OUT, exist_ok=True)


def boot_ci(x, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    arms = [(8, 4), (4, 8)]
    kappas = [0.0, 0.25, 0.5]
    amins = [0.60, 0.65, 0.70]
    atags = {"0.60": "a060", "0.65": "a065", "0.70": "a070"}
    lines = []

    for (K, M) in arms:
        arm_name = f"({K},{M}) {'过载' if K > M else '轻载'}"
        lines.append(f"\n{'='*70}")
        lines.append(f"{arm_name}")
        lines.append(f"{'='*70}")
        lines.append(f"{'κ':>5} {'A_min':>6} {'R可行':>8} {'S可行':>8} {'R/S':>12} {'R均值':>10} {'S均值':>10}")
        lines.append("-" * 70)
        for am in amins:
            tag = f"exp_kappa_feasibility_{atags.get(f'{am:.2f}', f'a{am:.0f}')}"
            path = os.path.join(V2, "code", "results", tag, "summary.json")
            if not os.path.exists(path):
                lines.append(f"  (missing: {tag})")
                continue
            d = json.load(open(path, encoding="utf-8"))
            for kap in kappas:
                g = [r for r in d["results"] if r["K"] == K and r["M"] == M
                     and abs(r["kappa"] - kap) < 0.01 and r["s_bar"] == 50e6]
                if not g:
                    continue
                R = np.array([r["rsma"]["value"] if r["rsma"] else np.nan for r in g])
                S = np.array([r["sdma"]["value"] if r["sdma"] else np.nan for r in g])
                nR = int(np.isfinite(R).sum())
                nS = int(np.isfinite(S).sum())
                n = len(g)
                okR = R[np.isfinite(R)]
                okS = S[np.isfinite(S)]
                rs_str = "—"
                if nR > 0 and nS > 0:
                    both = np.isfinite(R) & np.isfinite(S)
                    if both.sum() > 0:
                        ratio = R[both] / S[both]
                        ci = boot_ci(ratio)
                        rs_str = f"{ratio.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
                r_str = f"{okR.mean():.1f}" if nR else "无可行"
                s_str = f"{okS.mean():.1f}" if nS else "无可行"
                lines.append(f"{kap:>5} {am:>6} {nR}/{n:>6} {nS}/{n:>7} {rs_str:>12} {r_str:>10} {s_str:>10}")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "feasibility_table.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
