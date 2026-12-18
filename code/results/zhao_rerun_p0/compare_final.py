# -*- coding: utf-8 -*-
"""Anchor checks: main_table, four-scan default point, DDPG-24k, hybrid bench."""
import csv
import hashlib
import json
import os
from datetime import datetime

CODE = r"E:\Graduation_project\mid-term\code"
RES = os.path.join(CODE, "results")
A = os.path.join(RES, "zhao_los_A")
B = os.path.join(RES, "zhao_los_B")
RERUN = os.path.join(RES, "zhao_rerun_p0")
HREF = os.path.join(RES, "zhao_hybrid_ddpg_los")
HNEW = os.path.join(RES, "zhao_hybrid_rerun")
OUT = os.path.join(RERUN, "comparison_final.json")


def rd(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def num_diffs(a, b, cols):
    out = {}
    for c in cols:
        x, y = float(a[c]), float(b[c])
        out[c] = abs(x - y)
    return out


def main():
    out = {"generated_at": datetime.now().isoformat(timespec="seconds")}

    # ------------------------------------------------------------------
    # 1) main_table.csv 5 analytic rows vs rerun p0=0.005 summary rows
    # ------------------------------------------------------------------
    mt = rd(os.path.join(RES, "los10_summary", "main_table.csv"))
    p0s = rd(os.path.join(RERUN, "sweep_p0_summary.csv"))
    dflt = {r["policy"]: r for r in p0s if abs(float(r["param_value"]) - 0.005) < 1e-12}
    cols_main = ["sum_c_mean", "sum_c_seed_std", "c_min_ok", "c_min_ok_seed_std",
                 "reward", "reward_seed_std", "n_steps"]
    mt_rows = {}
    for r in mt:
        if r["policy"] in dflt:
            diffs = num_diffs(r, dflt[r["policy"]], cols_main)
            mt_rows[r["policy"]] = {"diffs": diffs, "max_abs_diff": max(diffs.values())}
    out["main_table_vs_rerun_p0_summary"] = {
        "policies": sorted(mt_rows),
        "rows": mt_rows,
        "max_abs_diff": max(v["max_abs_diff"] for v in mt_rows.values()) if mt_rows else None,
        "pass": bool(mt_rows) and all(v["max_abs_diff"] == 0.0 for v in mt_rows.values()),
    }

    # ------------------------------------------------------------------
    # 2) four-scan default point equality (analytic 5 lines)
    # ------------------------------------------------------------------
    specs = [
        ("zhao_los_A/p0[0.005]", A, "sweep_p0", 0.005),
        ("zhao_los_A/pmax[1.0]", A, "sweep_pmax", 1.0),
        ("zhao_los_B/bandwidth[10.0]", B, "sweep_bandwidth", 10.0),
        ("zhao_los_B/noise[1.0]", B, "sweep_noise", 1.0),
        ("zhao_rerun_p0/p0[0.005]", RERUN, "sweep_p0", 0.005),
    ]
    scan_main = {}
    scan_sum = {}
    for name, d, stem, val in specs:
        main_p = os.path.join(d, stem + ".csv")
        sum_p = os.path.join(d, stem + "_summary.csv")
        scan_main[name] = {r["policy"]: r for r in rd(main_p)
                           if abs(float(r["param_value"]) - val) < 1e-12}
        scan_sum[name] = {r["policy"]: r for r in rd(sum_p)
                          if abs(float(r["param_value"]) - val) < 1e-12}
    base_m = scan_main["zhao_los_A/p0[0.005]"]
    base_s = scan_sum["zhao_los_A/p0[0.005]"]
    cols_m = ["sum_c_mean", "c_min_ok", "reward", "n_steps"]
    cols_s = ["sum_c_mean", "sum_c_seed_std", "c_min_ok", "c_min_ok_seed_std",
              "reward", "reward_seed_std", "power_mean", "p_comp_share_mean",
              "n_steps", "n_seeds"]
    scan_cmp = {}
    for name in scan_main:
        md = {p: max(num_diffs(scan_main[name][p], base_m[p], cols_m).values())
              for p in base_m}
        sd = {p: max(num_diffs(scan_sum[name][p], base_s[p], cols_s).values())
              for p in base_s}
        scan_cmp[name] = {"main_row_max_abs_diff": md, "summary_row_max_abs_diff": sd,
                          "policies_match": set(scan_main[name]) == set(base_m)
                          and set(scan_sum[name]) == set(base_s)}
    out["four_scan_default_point"] = {
        "values": {"p0": 0.005, "pmax": 1.0, "bandwidth": 10.0, "noise": 1.0},
        "policies": sorted(base_m),
        "per_scan": scan_cmp,
        "max_abs_diff": max(max(max(v["main_row_max_abs_diff"].values()),
                                max(v["summary_row_max_abs_diff"].values()))
                            for v in scan_cmp.values()),
        "pass": all(v["policies_match"] and all(x == 0.0 for x in v["main_row_max_abs_diff"].values())
                    and all(x == 0.0 for x in v["summary_row_max_abs_diff"].values())
                    for v in scan_cmp.values()),
    }

    # DDPG-24k rows in the four sweep files?
    out["four_scan_default_point"]["ddpg24k_rows_present"] = {
        name: ("DDPG-24k" in scan_main[name]) for name in scan_main
    }
    out["four_scan_default_point"]["ddpg24k_note"] = (
        "All four reference sweeps and the rerun were executed with --no-ddpg; "
        "the analytic sweep CSVs contain 5 lines only. The DDPG-24k default point is "
        "anchored separately via eval_quick (4 ckpts), hybrid bench DDPG row, and main_table."
    )

    # ------------------------------------------------------------------
    # 3) DDPG-24k anchors: eval_quick 4 ckpt -> aggregate -> main_table/hybrid
    # ------------------------------------------------------------------
    ev = []
    for s in range(4):
        rows = rd(os.path.join(RES, f"zhao_ddpg_los_s{s}", "eval_quick.csv"))
        ev.append([r for r in rows if r["policy"] == "DDPG"][0])
    # use rerun-derived aggregate from ddpg_eval_rerun.json
    dd = json.load(open(os.path.join(RERUN, "ddpg_eval_rerun.json"), encoding="utf-8"))
    agg = dd["aggregate_4ckpt"]
    mt_d = [r for r in mt if r["policy"] == "DDPG-24k"][0]
    href = rd(os.path.join(HREF, "bench.csv"))
    hnew = rd(os.path.join(HNEW, "bench.csv"))
    href_d = [r for r in href if r["policy"] == "DDPG"][0]
    hnew_d = [r for r in hnew if r["policy"] == "DDPG"][0]

    def mt_ddpg_diffs():
        return {
            "sum_c_mean": abs(agg["sum_c_mean"] - float(mt_d["sum_c_mean"])),
            "sum_c_ckpt_std(or sum_c_seed_std)": abs(agg["sum_c_ckpt_std_ddof1"] - float(mt_d["sum_c_seed_std"])),
            "c_min_ok": abs(agg["c_min_ok_mean"] - float(mt_d["c_min_ok"])),
            "reward": abs(agg["reward_mean"] - float(mt_d["reward"])),
            "reward_ckpt_std(or reward_seed_std)": abs(agg["reward_ckpt_std_ddof1"] - float(mt_d["reward_seed_std"])),
            "n_steps": abs(agg["n_steps"] - int(mt_d["n_steps"])),
        }

    def hybrid_ddpg_diffs(h):
        return {
            "sum_c_mean": abs(agg["sum_c_mean"] - float(h["sum_c_mean"])),
            "sum_c_ckpt_std": abs(agg["sum_c_ckpt_std_ddof1"] - float(h["sum_c_ckpt_std"])),
            "c_min_ok": abs(agg["c_min_ok_mean"] - float(h["c_min_ok"])),
            "reward": abs(agg["reward_mean"] - float(h["reward"])),
            "n_steps": abs(agg["n_steps"] - int(h["n_steps"])),
        }

    # hybrid DDPG row vs main_table DDPG-24k
    def hybrid_vs_main(h):
        return {
            "sum_c_mean": abs(float(h["sum_c_mean"]) - float(mt_d["sum_c_mean"])),
            "sum_c_ckpt_std_vs_sum_c_seed_std": abs(float(h["sum_c_ckpt_std"]) - float(mt_d["sum_c_seed_std"])),
            "c_min_ok": abs(float(h["c_min_ok"]) - float(mt_d["c_min_ok"])),
            "reward": abs(float(h["reward"]) - float(mt_d["reward"])),
            "n_steps": abs(float(h["n_steps"]) - float(mt_d["n_steps"])),
        }

    out["ddpg24k_anchor"] = {
        "eval_quick_4ckpt": {
            "sum_c_mean": [float(r["sum_c_mean"]) for r in ev],
            "reward_mean": [float(r["reward_mean"]) for r in ev],
            "c_min_ok_rate": [float(r["c_min_ok_rate"]) for r in ev],
        },
        "rerun_aggregate_4ckpt": agg,
        "rerun_aggregate_vs_main_table_DDPG24k": mt_ddpg_diffs(),
        "rerun_aggregate_vs_hybrid_ref_DDPG_row": hybrid_ddpg_diffs(href_d),
        "rerun_aggregate_vs_hybrid_rerun_DDPG_row": hybrid_ddpg_diffs(hnew_d),
        "hybrid_ref_DDPG_vs_main_table": hybrid_vs_main(href_d),
        "hybrid_rerun_DDPG_vs_main_table": hybrid_vs_main(hnew_d),
        "pass": (
            max(mt_ddpg_diffs().values()) <= 1e-12
            and max(hybrid_ddpg_diffs(href_d).values()) <= 1e-12
            and max(hybrid_vs_main(href_d).values()) <= 1e-12
        ),
    }

    # ------------------------------------------------------------------
    # 4) hybrid bench: rerun vs reference (3 rows, 7 numeric columns)
    # ------------------------------------------------------------------
    cols_h = ["sum_c_mean", "sum_c_seed_std", "sum_c_ckpt_std", "c_min_ok",
              "reward", "p_c_frac_mean", "n_steps"]
    if os.path.exists(os.path.join(HNEW, "bench.csv")):
        hr = {r["policy"]: r for r in href}
        hn = {r["policy"]: r for r in hnew}
        per_pol = {}
        for p in hr:
            if p not in hn:
                per_pol[p] = {"missing": True}
                continue
            diffs = num_diffs(hr[p], hn[p], cols_h)
            per_pol[p] = {"diffs": diffs, "max_abs_diff": max(diffs.values())}
        out["hybrid_bench_vs_ref"] = {
            "policies_ref": list(hr), "policies_new": list(hn),
            "per_policy": per_pol,
            "max_abs_diff": max(v.get("max_abs_diff", float("inf")) for v in per_pol.values()),
            "sha256_ref": sha(os.path.join(HREF, "bench.csv")),
            "sha256_new": sha(os.path.join(HNEW, "bench.csv")),
            "sha256_equal": sha(os.path.join(HREF, "bench.csv")) == sha(os.path.join(HNEW, "bench.csv")),
            "pass": set(hr) == set(hn) and all(v.get("max_abs_diff", 1.0) == 0.0
                                               for v in per_pol.values()),
        }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("main_table vs rerun p0 summary:",
          out["main_table_vs_rerun_p0_summary"]["max_abs_diff"],
          out["main_table_vs_rerun_p0_summary"]["pass"])
    print("four-scan default point:",
          out["four_scan_default_point"]["max_abs_diff"],
          out["four_scan_default_point"]["pass"],
          "DDPG rows present:", out["four_scan_default_point"]["ddpg24k_rows_present"])
    print("DDPG anchor pass:", out["ddpg24k_anchor"]["pass"])
    for k in ["rerun_aggregate_vs_main_table_DDPG24k",
              "rerun_aggregate_vs_hybrid_ref_DDPG_row",
              "hybrid_ref_DDPG_vs_main_table"]:
        print(" ", k, out["ddpg24k_anchor"][k])
    if "hybrid_bench_vs_ref" in out:
        hb = out["hybrid_bench_vs_ref"]
        print("hybrid bench: max_abs_diff=", hb["max_abs_diff"],
              "sha256_equal=", hb["sha256_equal"], "pass=", hb["pass"])
        for p, v in hb["per_policy"].items():
            print("  ", p, v.get("max_abs_diff"))
    print("->", OUT)


if __name__ == "__main__":
    main()
