# -*- coding: utf-8 -*-
"""Compare cold-rerun p0 sweep against reference zhao_los_A, column by column."""
import csv
import hashlib
import json
import math
import os
from datetime import datetime

CODE = r"E:\Graduation_project\mid-term\code"
REF = os.path.join(CODE, "results", "zhao_los_A")
NEW = os.path.join(CODE, "results", "zhao_rerun_p0")
OUT = os.path.join(NEW, "comparison_p0.json")


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames), list(rd)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_num(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def key_of(row, keys):
    return tuple(row[k] for k in keys)


def compare_csv(fname, keys, ref_filter=None):
    ref_path = os.path.join(REF, fname)
    new_path = os.path.join(NEW, fname)
    out = {"ref": ref_path, "new": new_path}
    if not (os.path.exists(ref_path) and os.path.exists(new_path)):
        out.update({"pass": False, "error": "missing file"})
        return out
    rh, rr = read_csv(ref_path)
    nh, nr = read_csv(new_path)
    if ref_filter is not None:
        rr = [r for r in rr if ref_filter(r)]
    out["headers_equal"] = rh == nh
    out["ref_rows"] = len(rr)
    out["new_rows"] = len(nr)
    out["sha256_ref"] = sha256(ref_path)
    out["sha256_new"] = sha256(new_path)
    out["sha256_equal"] = out["sha256_ref"] == out["sha256_new"]

    # sort both by key (deterministic order independent of file order)
    try:
        a = sorted(rr, key=lambda r: key_of(r, keys))
        b = sorted(nr, key=lambda r: key_of(r, keys))
    except KeyError as e:
        out.update({"pass": False, "error": f"missing key column: {e}"})
        return out
    out["keys_unique_ref"] = len({key_of(r, keys) for r in a}) == len(a)
    out["keys_unique_new"] = len({key_of(r, keys) for r in b}) == len(b)
    out["keys_equal"] = [key_of(r, keys) for r in a] == [key_of(r, keys) for r in b]
    out["file_order_equal"] = (
        [key_of(r, keys) for r in (rr if ref_filter is None else rr)]
        == [key_of(r, keys) for r in nr]
    )

    numeric = {}
    non_numeric = {}
    rowwise_exact = out["headers_equal"] and out["keys_equal"]
    if out["headers_equal"] and out["keys_equal"]:
        for col in rh:
            if col in keys:
                continue
            rv = [r[col] for r in a]
            nv = [r[col] for r in b]
            if all(is_num(x) for x in rv + nv):
                x = [float(v) for v in rv]
                y = [float(v) for v in nv]
                diffs = [abs(p - q) for p, q in zip(x, y)]
                rels = [abs(p - q) / max(1.0, abs(q)) for p, q in zip(x, y)]
                n_mis = sum(1 for p, q in zip(x, y) if p != q and not (math.isnan(p) and math.isnan(q)))
                numeric[col] = {
                    "max_abs_diff": max(diffs) if diffs else 0.0,
                    "max_rel_diff": max(rels) if rels else 0.0,
                    "n_mismatch": n_mis,
                }
            else:
                n_mis = sum(1 for p, q in zip(rv, nv) if p != q)
                non_numeric[col] = {"n_mismatch": n_mis,
                                    "ref_unique": sorted(set(rv)) if len(set(rv)) < 12 else None,
                                    "new_unique": sorted(set(nv)) if len(set(nv)) < 12 else None}
            if any(r[col] != s[col] for r, s in zip(a, b)):
                rowwise_exact = False
    out["numeric"] = numeric
    out["non_numeric"] = non_numeric
    out["rowwise_exact"] = bool(rowwise_exact)
    out["pass"] = bool(
        out["headers_equal"]
        and out["keys_equal"]
        and out["keys_unique_ref"]
        and out["keys_unique_new"]
        and all(v["max_abs_diff"] == 0.0 for v in numeric.values())
        and all(v["n_mismatch"] == 0 for v in non_numeric.values())
    )
    return out


def main():
    files = {
        "sweep_p0.csv": (["param_value", "policy"], None),
        "sweep_p0_per_seed.csv": (["param_value", "policy", "seed"], None),
        "sweep_p0_summary.csv": (["param_value", "policy"], None),
        "sweep_p0_rsmaplus.csv": (["param_value", "policy"], None),
        "rsmaplus_pc_choice.csv": (["scan", "param_value"], lambda r: r.get("scan") == "p0"),
        "fig10_realized_comp_share_from_p0.csv": (["p0_W", "policy"], None),
    }
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ref_dir": REF,
        "new_dir": NEW,
        "files": {},
    }
    for fn, (keys, flt) in files.items():
        result["files"][fn] = compare_csv(fn, keys, flt)

    # anchor_check.json: reference contains p0+pmax; rerun (only p0 scan) contains p0.
    ar = os.path.join(REF, "anchor_check.json")
    an = os.path.join(NEW, "anchor_check.json")
    if os.path.exists(ar) and os.path.exists(an):
        with open(ar, encoding="utf-8") as f:
            ja = json.load(f)
        with open(an, encoding="utf-8") as f:
            jb = json.load(f)
        ca = [c for c in ja.get("checks", []) if c.get("scan") == "p0"]
        cb = [c for c in jb.get("checks", []) if c.get("scan") == "p0"]
        result["anchor_check"] = {
            "ref_status": ja.get("status"),
            "new_status": jb.get("status"),
            "ref_n_checks": len(ja.get("checks", [])),
            "new_n_checks": len(jb.get("checks", [])),
            "p0_check_exact_equal": ca == cb,
            "p0_ref_check": ca[0] if ca else None,
            "p0_new_check": cb[0] if cb else None,
            "note": "Both compare the V2X-LOS default point with the default.yaml anchor "
                    "results/zhao_bench_K8_fixed_repair/bench.csv; FAIL is expected and "
                    "identical to the reference run (cross-scenario check, not a regression).",
        }

    all_pass = all(v.get("pass", False) for v in result["files"].values())
    result["all_pass"] = all_pass
    os.makedirs(NEW, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"all_pass={all_pass} -> {OUT}")
    for fn, r in result["files"].items():
        print(f"\n== {fn} == pass={r.get('pass')} rows={r.get('ref_rows')}/{r.get('new_rows')} "
              f"headers={r.get('headers_equal')} keys={r.get('keys_equal')} "
              f"sha256_equal={r.get('sha256_equal')} rowwise_exact={r.get('rowwise_exact')}")
        for col, v in r.get("numeric", {}).items():
            print(f"   {col:24s} max_abs_diff={v['max_abs_diff']:.17g} "
                  f"max_rel_diff={v['max_rel_diff']:.3g} n_mismatch={v['n_mismatch']}")
        for col, v in r.get("non_numeric", {}).items():
            print(f"   {col:24s} n_mismatch={v['n_mismatch']}")
        if r.get("error"):
            print("   error:", r["error"])
    if "anchor_check" in result:
        a = result["anchor_check"]
        print(f"\nanchor_check: ref_status={a['ref_status']} new_status={a['new_status']} "
              f"p0_check_exact_equal={a['p0_check_exact_equal']}")


if __name__ == "__main__":
    main()
