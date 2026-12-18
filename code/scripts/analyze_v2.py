# -*- coding: utf-8 -*-
"""analyze_v2.py —— v2 主表的配对统计（逐 seed 差 + bootstrap CI）

用法（在 code/ 下）：
    python scripts/analyze_v2.py --a results/methods_K8_v2/bench.csv \
        --b results/methods_K8_legacy_r3/bench.csv --out results/analysis_v2.md

做的事：
  1. 按 (method, policy) 汇总 reward / s_se_net / uok / fid 的 seed 均值与标准差；
  2. 对同一评测 seed 做**配对差**（共同随机数，配对能消掉信道波动）；
  3. 给配对差的 bootstrap 95% 置信区间，避免用 4 个种子拍脑袋说"显著"。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def group(rows, key=("method", "policy"), val="reward"):
    out = {}
    for r in rows:
        k = tuple(r[x] for x in key)
        out.setdefault(k, {})[r["seed"]] = _f(r[val])
    return out


def paired(a, b, key=("method", "policy"), val="reward"):
    """同一 (method,policy) 下按 seed 配对的差值。"""
    ga, gb = group(a, key, val), group(b, key, val)
    out = {}
    for k in sorted(set(ga) & set(gb)):
        seeds = sorted(set(ga[k]) & set(gb[k]), key=float)
        d = np.array([ga[k][s] - gb[k][s] for s in seeds], dtype=float)
        out[k] = d
    return out


def boot_ci(x, n=5000, rng=None):
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = rng or np.random.default_rng(0)
    bs = np.array([np.mean(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def agg(rows, val):
    g = group(rows, ("method", "policy"), val)
    return {k: (float(np.mean(list(v.values()))), float(np.std(list(v.values()), ddof=1))
                if len(v) > 1 else 0.0) for k, v in g.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    A = read_csv(args.a)
    methods = sorted({r["method"] for r in A})
    policies = sorted({r["policy"] for r in A})

    lines = ["# v2 主表统计", "", f"数据：`{args.a}`", ""]
    lines += ["## 1. 各策略均值 ± seed 标准差（4 个评测 seed）", "",
              "| method | policy | reward | s_se_net | uok | fid |",
              "|---|---|---|---|---|---|"]
    ra, sa = agg(A, "reward"), agg(A, "s_se_net")
    ua, fa = agg(A, "uok_rate"), agg(A, "fid")
    for m in methods:
        for p in policies:
            k = (m, p)
            if k not in ra:
                continue
            lines.append("| %s | %s | %.4f ± %.4f | %.1f | %.3f ± %.3f | %.3f ± %.3f |"
                         % (m, p, ra[k][0], ra[k][1], sa[k][0], ua[k][0], ua[k][1],
                            fa[k][0], fa[k][1]))
    lines.append("")

    if args.b:
        B = read_csv(args.b)
        lines += [f"## 2. 与 `{args.b}` 的配对差（同 seed，bootstrap 95% CI）", ""]
        for val in ("reward", "s_se_net", "uok_rate"):
            lines += [f"### {val}", "", "| method | policy | 配对差均值 | 95% CI | 方向 |",
                      "|---|---|---|---|---|"]
            for k, d in paired(A, B, val=val).items():
                lo, hi = boot_ci(d)
                direction = "A>B" if lo > 0 else ("A<B" if hi < 0 else "不显著")
                lines.append("| %s | %s | %+.4f | [%+.4f, %+.4f] | %s |"
                             % (k[0], k[1], float(np.mean(d)), lo, hi, direction))
            lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[analyze_v2] 写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
