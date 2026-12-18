# -*- coding: utf-8 -*-
"""Compare zhao_los_B (old, clip +/-3, 13-pt pc grid) with zhao_los2_B (new, clip +/-8, 24-pt grid)."""
import csv
import os
import sys
from collections import OrderedDict

ROOT = r"E:\Graduation_project\mid-term\code\results"
OLD = os.path.join(ROOT, "zhao_los_B")
NEW = os.path.join(ROOT, "zhao_los2_B")
POLS = ["PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-NOMA", "PSCom-SDMA", "Non-semantic-RSMA"]
SCANS = ["bandwidth", "noise"]


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return (float(row["param_value"]), row["policy"])


def index(rows):
    return {key(r): r for r in rows}


def fnum(x):
    return float(x)


def main():
    for scan in SCANS:
        om = index(read(os.path.join(OLD, f"sweep_{scan}.csv")))
        nm = index(read(os.path.join(NEW, f"sweep_{scan}.csv")))
        os_ = index(read(os.path.join(OLD, f"sweep_{scan}_summary.csv")))
        ns = index(read(os.path.join(NEW, f"sweep_{scan}_summary.csv")))
        ops = read(os.path.join(OLD, f"sweep_{scan}_per_seed.csv"))
        nps = read(os.path.join(NEW, f"sweep_{scan}_per_seed.csv"))
        vals = sorted({k[0] for k in nm})
        print(f"\n######## SCAN {scan} ########")
        print("old rows:", len(read(os.path.join(OLD, f"sweep_{scan}.csv"))),
              "new rows:", len(read(os.path.join(NEW, f"sweep_{scan}.csv"))),
              "old summary rows:", len(os_), "new summary rows:", len(ns),
              "old per_seed:", len(ops), "new per_seed:", len(nps))
        print("values:", vals)

        print("\n-- NEW table (mean +/- seed std, x1e8 bps) --")
        hdr = "| value | " + " | ".join(POLS) + " |"
        print(hdr)
        print("|---:|" + "---:|" * len(POLS))
        for v in vals:
            cells = []
            for p in POLS:
                r = ns[(v, p)]
                cells.append(f"{fnum(r['sum_c_mean'])/1e8:.4f} ± {fnum(r['sum_c_seed_std'])/1e8:.4f}")
            print(f"| {v:g} | " + " | ".join(cells) + " |")

        print("\n-- OLD table (mean +/- seed std, x1e8 bps) --")
        print(hdr)
        print("|---:|" + "---:|" * len(POLS))
        for v in vals:
            cells = []
            for p in POLS:
                r = os_[(v, p)]
                cells.append(f"{fnum(r['sum_c_mean'])/1e8:.4f} ± {fnum(r['sum_c_seed_std'])/1e8:.4f}")
            print(f"| {v:g} | " + " | ".join(cells) + " |")

        print("\n-- OLD -> NEW, sum_c_mean x1e8 (delta %, ratio) --")
        print("| value | policy | old | new | delta | delta% | new/old |")
        print("|---:|---|---:|---:|---:|---:|---:|")
        for v in vals:
            for p in POLS:
                o = fnum(os_[(v, p)]["sum_c_mean"])
                n = fnum(ns[(v, p)]["sum_c_mean"])
                print(f"| {v:g} | {p} | {o/1e8:.6f} | {n/1e8:.6f} | {(n-o)/1e8:+.6f} | "
                      f"{(n/o-1)*100:+.3f}% | {n/o:.4f} |")

        print("\n-- per-policy step ratios (new / old) --")
        for p in POLS:
            nr = [fnum(ns[(v, p)]["sum_c_mean"]) for v in vals]
            orr = [fnum(os_[(v, p)]["sum_c_mean"]) for v in vals]
            print(f"{p}:")
            print("  new values x1e8:", " ".join(f"{x/1e8:.4f}" for x in nr))
            print("  new consecutive ratios:", " ".join(f"{nr[i+1]/nr[i]:.4f}" for i in range(len(vals)-1)),
                  f"| 5->40={nr[-1]/nr[0]:.4f}")
            print("  old values x1e8:", " ".join(f"{x/1e8:.4f}" for x in orr))
            print("  old consecutive ratios:", " ".join(f"{orr[i+1]/orr[i]:.4f}" for i in range(len(vals)-1)),
                  f"| 5->40={orr[-1]/orr[0]:.4f}")

        if scan == "noise":
            print("\n-- noise: relative to value 1.0 --")
            for p in POLS:
                n1 = fnum(ns[(1.0, p)]["sum_c_mean"])
                o1 = fnum(os_[(1.0, p)]["sum_c_mean"])
                nv = [fnum(ns[(v, p)]["sum_c_mean"]) for v in vals]
                ov = [fnum(os_[(v, p)]["sum_c_mean"]) for v in vals]
                print(f"{p}: new rel% " + " ".join(f"{x/n1*100-100:+.3f}%" for x in nv) +
                      " | old rel% " + " ".join(f"{x/o1*100-100:+.3f}%" for x in ov))
                print(f"   new monotonic non-increasing: {all(nv[i+1] <= nv[i] for i in range(len(nv)-1))}; "
                      f"old: {all(ov[i+1] <= ov[i] for i in range(len(ov)-1))}")

        print("\n-- rank order each point (new) --")
        for v in vals:
            rr = sorted(POLS, key=lambda p: -fnum(ns[(v, p)]["sum_c_mean"]))
            print(f"{v:g}: " + " > ".join(rr))

        print("\n-- RSMA+ vs NOMA gap --")
        for v in vals:
            ng = fnum(ns[(v, "PSCom-RSMA+")]["sum_c_mean"])
            nn = fnum(ns[(v, "PSCom-NOMA")]["sum_c_mean"])
            og = fnum(os_[(v, "PSCom-RSMA+")]["sum_c_mean"])
            on = fnum(os_[(v, "PSCom-NOMA")]["sum_c_mean"])
            print(f"{v:g}: old gap={(og/on-1)*100:+.3f}%  new gap={(ng/nn-1)*100:+.3f}%  "
                  f"new RSMA+ ratio vs NOMA={ng/nn:.4f}")

        print("\n-- checks: c_min_ok, power_mean, n_steps, n_seeds, fallback --")
        for v in vals:
            for p in POLS:
                r = ns[(v, p)]
                if abs(fnum(r["c_min_ok"]) - 1.0) > 1e-12 or abs(fnum(r["power_mean"]) - 1.0) > 1e-12 \
                        or int(r["n_steps"]) != 480 or int(r["n_seeds"]) != 4:
                    print("  ISSUE new", v, p, r)
        print("  all new summary c_min_ok=1, power_mean=1, n_steps=480, n_seeds=4 (unless issues above)")

        print("\n-- per_seed recompute check --")
        for label, ps, sm in (("old", ops, os_), ("new", nps, ns)):
            maxdiff = 0.0
            for v in vals:
                for p in POLS:
                    rows = [r for r in ps if abs(fnum(r["param_value"]) - v) < 1e-12 and r["policy"] == p]
                    if len(rows) != 4:
                        print("  seed rows missing", label, v, p, len(rows))
                        continue
                    m = sum(fnum(r["sum_c_mean"]) for r in rows) / len(rows)
                    maxdiff = max(maxdiff, abs(m - fnum(sm[(v, p)]["sum_c_mean"])))
            print(f"  {label}: max |mean(per_seed)-summary| = {maxdiff:.3e}")

    print("\n######## DEFAULT POINT CROSS-SCAN CHECK ########")
    for label, base in (("old", OLD), ("new", NEW)):
        bm = index(read(os.path.join(base, "sweep_bandwidth.csv")))
        nm = index(read(os.path.join(base, "sweep_noise.csv")))
        maxd = 0.0
        for p in POLS:
            a = bm[(10.0, p)]
            b = nm[(1.0, p)]
            for c in ("sum_c_mean", "c_min_ok", "reward", "n_steps"):
                maxd = max(maxd, abs(fnum(a[c]) - fnum(b[c])))
        print(f"{label}: max |B=10 - noise=1| over 5 lines x [sum_c,c_min,reward,n_steps] = {maxd:.3e}")

    print("\n######## PC CHOICE ########")
    for label, base, grid in (("old", OLD, [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0]),
                              ("new", NEW, None)):
        p = os.path.join(base, "rsmaplus_pc_choice.csv")
        rows = read(p)
        print(f"-- {label}: {len(rows)} rows, columns={len(rows[0]) if rows else 0}")
        for r in rows:
            pc_cols = OrderedDict((k, int(float(v))) for k, v in r.items() if k.startswith("pc_"))
            nz = {k: v for k, v in pc_cols.items() if v != 0}
            print(f"  {r['scan']}={float(r['param_value']):g}: n_steps={r['n_steps']} "
                  f"fallback={r['fallback_steps']} mean_feasible_pc={r['mean_feasible_pc']} "
                  f"nonzero={nz} sum_pc={sum(nz.values())}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.stdout = open(sys.argv[1], "w", encoding="utf-8")
    main()
