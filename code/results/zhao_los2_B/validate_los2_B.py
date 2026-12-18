# -*- coding: utf-8 -*-
import csv
import hashlib
from pathlib import Path

ROOT = Path(r"E:\Graduation_project\mid-term\code\results")
OLD = ROOT / "zhao_los_B"
NEW = ROOT / "zhao_los2_B"
A = ROOT / "zhao_los2_A"
POLS = ["PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-NOMA", "PSCom-SDMA", "Non-semantic-RSMA"]


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def idx(rs):
    return {(float(r["param_value"]), r["policy"]): r for r in rs}


print("== backup vs current: non-RSMA+ main rows ==")
for scan in ("bandwidth", "noise"):
    cur = rows(NEW / f"sweep_{scan}.csv")
    bak = rows(NEW / "prior_5line_backup" / f"sweep_{scan}.csv")
    cur5 = [r for r in cur if r["policy"] != "PSCom-RSMA+"]
    bak5 = [r for r in bak if r["policy"] != "PSCom-RSMA+"]
    same = cur5 == bak5
    print(scan, "5-line rows identical to backup:", same, "| rows:", len(cur5), len(bak5))

print("\n== NEW default five lines: main vs summary, B=10 vs noise=1 ==")
bm = idx(rows(NEW / "sweep_bandwidth.csv"))
nm = idx(rows(NEW / "sweep_noise.csv"))
bs = idx(rows(NEW / "sweep_bandwidth_summary.csv"))
ns = idx(rows(NEW / "sweep_noise_summary.csv"))
for p in POLS:
    b, n = bm[(10.0, p)], nm[(1.0, p)]
    s = bs[(10.0, p)]
    print(f"{p:20s} B10={float(b['sum_c_mean']):.10e} noise1={float(n['sum_c_mean']):.10e} "
          f"summary={float(s['sum_c_mean']):.10e} std={float(s['sum_c_seed_std']):.6e} "
          f"bit-eq-main-summary={float(b['sum_c_mean']) == float(s['sum_c_mean'])}")

print("\n== cross-tag: NEW B10/noise1 vs zhao_los2_A p0=0.005 / pmax=1.0 ==")
for scan, val in (("p0", 0.005), ("pmax", 1.0)):
    fp = A / f"sweep_{scan}.csv"
    if not fp.exists():
        print(scan, "missing"); continue
    aa = idx(rows(fp))
    for p in POLS:
        if (val, p) not in aa:
            print(f"{scan}={val} {p}: missing (A RSMA+ pending?)")
            continue
        ours = bm[(10.0, p)]
        diffs = {}
        for c in ("sum_c_mean", "c_min_ok", "reward", "n_steps"):
            diffs[c] = abs(float(ours[c]) - float(aa[(val, p)][c]))
        print(f"{scan}={val} {p:20s} maxdiff={max(diffs.values()):.3e} "
              f"(sum_c={diffs['sum_c_mean']:.3e}, reward={diffs['reward']:.3e})")

print("\n== new bench Ref+ vs NEW B10 RSMA(0.2) ==")
bench = {r["policy"]: r for r in rows(ROOT / "zhao_bench_los2_repair" / "bench.csv")}
r02 = bm[(10.0, "PSCom-RSMA(0.2)")]
print("bench Ref+ sum_c:", bench["Zhao-Ref+"]["sum_c_mean"], "sweep RSMA(0.2):", r02["sum_c_mean"],
      "equal:", float(bench["Zhao-Ref+"]["sum_c_mean"]) == float(r02["sum_c_mean"]),
      "reward diff:", abs(float(bench["Zhao-Ref+"]["reward_mean"]) - float(r02["reward"])))

print("\n== NonSem old vs new exact equality ==")
for scan in ("bandwidth", "noise"):
    om = idx(rows(OLD / f"sweep_{scan}.csv")); nmn = idx(rows(NEW / f"sweep_{scan}.csv"))
    vals = sorted({k[0] for k in om if k[1] == "Non-semantic-RSMA"})
    maxd = max(abs(float(om[(v, "Non-semantic-RSMA")]["sum_c_mean"]) -
                   float(nmn[(v, "Non-semantic-RSMA")]["sum_c_mean"])) for v in vals)
    maxrel = max(abs(float(om[(v, "Non-semantic-RSMA")]["sum_c_mean"]) -
                     float(nmn[(v, "Non-semantic-RSMA")]["sum_c_mean"])) /
                 float(nmn[(v, "Non-semantic-RSMA")]["sum_c_mean"]) for v in vals)
    rew = max(abs(float(om[(v, "Non-semantic-RSMA")]["reward"]) -
                  float(nmn[(v, "Non-semantic-RSMA")]["reward"])) for v in vals)
    print(scan, "max |sum_c diff| =", maxd, "max rel =", maxrel, "max |reward diff| =", rew)

print("\n== exact ratios for RSMA(0.2)/SDMA/NOMA/RSMA+ old->new at each point ==")
for scan in ("bandwidth", "noise"):
    om = idx(rows(OLD / f"sweep_{scan}.csv")); nmn = idx(rows(NEW / f"sweep_{scan}.csv"))
    vals = sorted({k[0] for k in om})
    for p in POLS:
        rr = [float(nmn[(v, p)]["sum_c_mean"]) / float(om[(v, p)]["sum_c_mean"]) for v in vals]
        print(f"{scan:9s} {p:20s} ratios: " + " ".join(f"{x:.6f}" for x in rr))

print("\n== RSMA+ new sums vs 2x noise counterpart (homogeneity check) ==")
for scan in ("bandwidth", "noise"):
    for v in (5.0, 10.0, 20.0, 40.0):
        if scan == "bandwidth":
            b_val, n_val = v, 1.0
        else:
            if v in (0.5,):
                continue
            b_val, n_val = 10.0, v
        # compare with noise=B/10 * noise_scan factor; only print points where noise factor exists
    print(scan, "B=5 RSMA+", bm[(5.0, "PSCom-RSMA+")]["sum_c_mean"],
          "noise0.5/2", float(nm[(0.5, "PSCom-RSMA+")]["sum_c_mean"]) / 2)
    print(scan, "B=20 RSMA+", bm[(20.0, "PSCom-RSMA+")]["sum_c_mean"],
          "noise2*2", float(nm[(2.0, "PSCom-RSMA+")]["sum_c_mean"]) * 2)
    print(scan, "B=40 RSMA+", bm[(40.0, "PSCom-RSMA+")]["sum_c_mean"],
          "noise4*4", float(nm[(4.0, "PSCom-RSMA+")]["sum_c_mean"]) * 4)

print("\n== pc nonzero (new) ==")
for r in rows(NEW / "rsmaplus_pc_choice.csv"):
    nz = {k: int(v) for k, v in r.items() if k.startswith("pc_") and int(float(v))}
    print(r["scan"], r["param_value"], "fallback", r["fallback_steps"], "mean_feasible", r["mean_feasible_pc"], nz)
