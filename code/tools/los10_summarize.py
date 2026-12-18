# -*- coding: utf-8 -*-
"""第十批汇总：V2X highway-LOS 主场景 K=8 默认点主表 + DDPG 4 seed 聚合 + 对比。

输入（均为本批/同协议落盘）：
    results/zhao_bench_los_repair/bench.csv      （本批，4 seed × 4 ep = 480 step/策略）
    results/zhao_bench_los_norep/bench.csv       （本批，无 repair 对照）
    results/zhao_ddpg_los_s{0..3}/eval_quick.csv （本批重训 DDPG-24k 快评）
    results/zhao_ddpg_los_s{0..3}/train_curve.csv
    results/zhao_los_default_self/bench_default_summary.csv （默认点 5 条解析线 4×4 复算）
    results/los10_diag/summary.json              （动作分布诊断，可选）
    results/zhao_los_B/sweep_bandwidth.csv       （跨扫描默认行对账，可选）
    results/zhao_los_A/sweep_p0.csv              （若已完成，默认行对账，可选）

输出：results/los10_summary/{main_table.csv, comparison_vs_ddpg.csv,
                            ddpg_per_seed.csv, summary.json, summary.md}

用法（在 code/ 下）：
    python tools/los10_summarize.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "los10_summary")


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def stats(a):
    a = np.asarray(a, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "cv_pct": float(100.0 * a.std(ddof=1) / a.mean()) if len(a) > 1 else 0.0,
    }


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    out = {}

    # ---------- 1) bench: repair vs norep ----------
    rep_path = os.path.join(RES, "zhao_bench_los_repair", "bench.csv")
    nor_path = os.path.join(RES, "zhao_bench_los_norep", "bench.csv")
    rep = read_rows(rep_path)
    nor = read_rows(nor_path)
    rep_by = {r["policy"]: r for r in rep}
    nor_by = {r["policy"]: r for r in nor}
    bench_diff = {}
    for pol in rep_by:
        a, b = rep_by[pol], nor_by[pol]
        bench_diff[pol] = {
            "sum_c_mean_absdiff": abs(fnum(a["sum_c_mean"]) - fnum(b["sum_c_mean"])),
            "c_min_ok_absdiff": abs(fnum(a["c_min_ok_rate"]) - fnum(b["c_min_ok_rate"])),
            "reward_absdiff": abs(fnum(a["reward_mean"]) - fnum(b["reward_mean"])),
        }
    out["bench_repair_vs_norep"] = {
        "sha256_repair": sha256(rep_path),
        "sha256_norep": sha256(nor_path),
        "byte_identical": sha256(rep_path) == sha256(nor_path),
        "max_abs_diff": max(v["sum_c_mean_absdiff"] for v in bench_diff.values()),
        "per_policy": bench_diff,
        "repair": rep,
    }

    # ---------- 2) DDPG per-seed + aggregate ----------
    dd_rows = []
    for s in range(4):
        ev = read_rows(os.path.join(RES, f"zhao_ddpg_los_s{s}", "eval_quick.csv"))
        d = [r for r in ev if r["policy"] == "DDPG"][0]
        e = [r for r in ev if r["policy"] == "Even"][0]
        curve = read_rows(os.path.join(RES, f"zhao_ddpg_los_s{s}", "train_curve.csv"))
        last = curve[-100:]
        dd_rows.append({
            "ckpt_seed": s,
            "sum_c_mean": fnum(d["sum_c_mean"]),
            "sum_c_step_std": fnum(d["sum_c_std"]),
            "c_min_ok": fnum(d["c_min_ok_rate"]),
            "reward": fnum(d["reward_mean"]),
            "power": fnum(d["power_mean"]),
            "n_steps": int(float(d["n_steps"])),
            "even_sum_c_mean": fnum(e["sum_c_mean"]),
            "ratio_vs_even": fnum(d["sum_c_mean"]) / fnum(e["sum_c_mean"]),
            "train_last100_ep_ret": float(np.mean([fnum(r["ep_ret"]) for r in last])),
            "train_last100_sum_c": float(np.mean([fnum(r["sum_c"]) for r in last])),
            "train_last100_ok": float(np.mean([fnum(r["c_min_ok"]) for r in last])),
            "n_episodes": len(curve),
        })
    agg = {
        "sum_c": stats([r["sum_c_mean"] for r in dd_rows]),
        "c_min_ok": stats([r["c_min_ok"] for r in dd_rows]),
        "reward": stats([r["reward"] for r in dd_rows]),
        "power": stats([r["power"] for r in dd_rows]),
        "ratio_vs_even": stats([r["ratio_vs_even"] for r in dd_rows]),
    }
    out["ddpg_per_seed"] = dd_rows
    out["ddpg_aggregate"] = agg

    # ---------- 3) 默认点 5 条解析线（自算 4×4）----------
    self_sum_path = os.path.join(RES, "zhao_los_default_self", "bench_default_summary.csv")
    self_sum = read_rows(self_sum_path)
    self_by = {r["policy"]: r for r in self_sum}
    # 正式来源：zhao_los_A 的 p0 扫描默认行（4 seed × 4 ep = 480 step/线）；
    # 若尚未落盘则退到自己的默认点复算；两者同协议同函数，落盘后应逐位一致。
    a_p0_path = os.path.join(RES, "zhao_los_A", "sweep_p0_summary.csv")
    a_by = {}
    if os.path.exists(a_p0_path):
        for r in read_rows(a_p0_path):
            if abs(fnum(r["param_value"]) - 0.005) < 1e-12:
                a_by[r["policy"]] = r
    default_source = ("results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行）"
                      if a_by else "results/zhao_los_default_self/bench_default_summary.csv")
    out["default_point_source"] = default_source

    # 主表 8 行：按 Σc 降序
    lines = []
    for pol in self_by:
        r = a_by.get(pol, self_by[pol])
        lines.append({
            "policy": pol, "group": "analytic",
            "sum_c_mean": fnum(r["sum_c_mean"]),
            "sum_c_seed_std": fnum(r["sum_c_seed_std"]),
            "sum_c_step_std": "",
            "c_min_ok": fnum(r["c_min_ok"]),
            "c_min_ok_seed_std": fnum(r["c_min_ok_seed_std"]),
            "reward": fnum(r["reward"]),
            "reward_seed_std": fnum(r["reward_seed_std"]),
            "source": default_source,
            "n_steps": int(float(r["n_steps"])),
        })
    lines.append({
        "policy": "DDPG-24k", "group": "learning",
        "sum_c_mean": agg["sum_c"]["mean"], "sum_c_seed_std": agg["sum_c"]["std"],
        "sum_c_step_std": "",
        "c_min_ok": agg["c_min_ok"]["mean"], "c_min_ok_seed_std": agg["c_min_ok"]["std"],
        "reward": agg["reward"]["mean"], "reward_seed_std": agg["reward"]["std"],
        "source": "results/zhao_ddpg_los_s{0..3}/eval_quick.csv（4 ckpt 聚合）",
        "n_steps": 1920,
    })
    for pol in ("Even", "Random"):
        r = rep_by[pol]
        lines.append({
            "policy": pol, "group": "bench",
            "sum_c_mean": fnum(r["sum_c_mean"]), "sum_c_seed_std": "",
            "sum_c_step_std": fnum(r["sum_c_std"]),
            "c_min_ok": fnum(r["c_min_ok_rate"]), "c_min_ok_seed_std": "",
            "reward": fnum(r["reward_mean"]), "reward_seed_std": "",
            "source": "results/zhao_bench_los_repair/bench.csv",
            "n_steps": int(float(r["n_steps"])),
        })
    lines.sort(key=lambda r: -r["sum_c_mean"])
    even = next(r["sum_c_mean"] for r in lines if r["policy"] == "Even")
    for i, r in enumerate(lines, 1):
        r["rank"] = i
        r["ratio_vs_even"] = r["sum_c_mean"] / even
        r["delta_vs_even_pct"] = 100.0 * (r["sum_c_mean"] / even - 1.0)
    out["main_table"] = lines

    # 附加 Zhao-Ref（不放入 8 行主表）
    zr = rep_by["Zhao-Ref"]
    out["zhao_ref_extra"] = {
        "sum_c_mean": fnum(zr["sum_c_mean"]), "sum_c_step_std": fnum(zr["sum_c_std"]),
        "c_min_ok": fnum(zr["c_min_ok_rate"]), "reward": fnum(zr["reward_mean"]),
        "ratio_vs_even": fnum(zr["sum_c_mean"]) / even,
        "source": "results/zhao_bench_los_repair/bench.csv",
    }

    # ---------- 4) DDPG 与各解析线 / 基线的对比 ----------
    dd_mean = agg["sum_c"]["mean"]
    refs = list(lines) + [{
        "policy": "Zhao-Ref", "sum_c_mean": fnum(zr["sum_c_mean"]),
        "c_min_ok": fnum(zr["c_min_ok_rate"]), "reward": fnum(zr["reward_mean"]),
    }]
    comp = []
    for r in refs:
        if r["policy"] == "DDPG-24k":
            continue
        comp.append({
            "ref_policy": r["policy"],
            "ref_sum_c": r["sum_c_mean"],
            "ddpg_sum_c": dd_mean,
            "ddpg_minus_ref": dd_mean - r["sum_c_mean"],
            "ddpg_over_ref_pct": 100.0 * (dd_mean / r["sum_c_mean"] - 1.0),
            "ddpg_over_ref_ratio": dd_mean / r["sum_c_mean"],
            "ref_reward": r["reward"],
            "ddpg_minus_ref_reward": agg["reward"]["mean"] - r["reward"],
        })
    comp.sort(key=lambda r: -r["ref_sum_c"])
    out["comparison_vs_ddpg"] = comp

    # ---------- 5) 对账 ----------
    xcheck = {}
    # 5.1 DDPG fast-eval Even vs bench Even
    ev_even = [r["even_sum_c_mean"] for r in dd_rows]
    xcheck["ddpg_eval_even_vs_bench_even"] = {
        "eval_quick_even": ev_even,
        "bench_even": fnum(rep_by["Even"]["sum_c_mean"]),
        "max_abs_diff": max(abs(x - fnum(rep_by["Even"]["sum_c_mean"])) for x in ev_even),
    }
    # 5.2 self RSMA(0.2) vs bench Zhao-Ref+
    xcheck["self_rsma02_vs_bench_refplus"] = {
        "self": fnum(self_by["PSCom-RSMA(0.2)"]["sum_c_mean"]),
        "bench": fnum(rep_by["Zhao-Ref+"]["sum_c_mean"]),
        "absdiff": abs(fnum(self_by["PSCom-RSMA(0.2)"]["sum_c_mean"])
                       - fnum(rep_by["Zhao-Ref+"]["sum_c_mean"])),
    }
    if a_by:
        diffs = []
        for pol, r in a_by.items():
            if pol in self_by:
                diffs.append(abs(fnum(r["sum_c_mean"])
                                 - fnum(self_by[pol]["sum_c_mean"])))
        xcheck["self_default_vs_A_p0_0005"] = {
            "available": True, "n_policies_compared": len(diffs),
            "max_abs_diff": max(diffs) if diffs else None,
        }
    # 5.3 cross-check with los-sweep-b B=10 row / los-sweep-a p0=0.005 row if present
    for tag, path, key, val in [
        ("los_B_bandwidth_B10", os.path.join(RES, "zhao_los_B", "sweep_bandwidth.csv"),
         "param_value", 10.0),
        ("los_A_p0_0005", os.path.join(RES, "zhao_los_A", "sweep_p0.csv"),
         "param_value", 0.005),
        ("los_A_pmax_1", os.path.join(RES, "zhao_los_A", "sweep_pmax.csv"),
         "param_value", 1.0),
    ]:
        if not os.path.exists(path):
            xcheck[tag] = {"available": False}
            continue
        rows = [r for r in read_rows(path) if abs(fnum(r[key]) - val) < 1e-12]
        if not rows:
            xcheck[tag] = {"available": False, "reason": "file exists but row missing"}
            continue
        diffs = []
        detail = []
        for r in rows:
            pol = r["policy"]
            if pol in self_by:
                a = fnum(self_by[pol]["sum_c_mean"])
                b = fnum(r["sum_c_mean"])
                diffs.append(abs(a - b))
                detail.append({"policy": pol, "self": a, "ref": b, "absdiff": abs(a - b)})
        xcheck[tag] = {"available": True, "path": os.path.relpath(path, ROOT),
                       "n_policies_compared": len(detail), "max_abs_diff": max(diffs) if diffs else None,
                       "detail": detail}
    out["crosschecks"] = xcheck

    # 5.4 diag summary
    diag_path = os.path.join(RES, "los10_diag", "summary.json")
    if os.path.exists(diag_path):
        with open(diag_path, encoding="utf-8") as f:
            out["diag"] = json.load(f)
    pccap_path = os.path.join(RES, "los10_diag", "pccap_rsmaplus.json")
    if os.path.exists(pccap_path):
        with open(pccap_path, encoding="utf-8") as f:
            out["pccap"] = json.load(f)

    # ---------- write ----------
    write_csv(os.path.join(OUT, "main_table.csv"), out["main_table"], [
        "rank", "policy", "group", "sum_c_mean", "sum_c_seed_std", "sum_c_step_std",
        "c_min_ok", "c_min_ok_seed_std", "reward", "reward_seed_std",
        "ratio_vs_even", "delta_vs_even_pct", "n_steps", "source",
    ])
    write_csv(os.path.join(OUT, "comparison_vs_ddpg.csv"), comp)
    write_csv(os.path.join(OUT, "ddpg_per_seed.csv"), dd_rows)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # markdown summary
    md = []
    md.append("# LOS 第十批汇总（auto）\n")
    md.append("## 主表（K=8, v=50, default point, 按 Σc 降序）\n")
    md.append("| # | 策略 | Σc (bps) | seed std | c_min_ok | reward | /Even | 来源 |")
    md.append("|---:|---|---:|---:|---:|---:|---:|---|")
    for r in lines:
        std = f"{r['sum_c_seed_std']:.3e}" if r["sum_c_seed_std"] != "" else f"(step {r['sum_c_step_std']:.2e})"
        md.append(f"| {r['rank']} | {r['policy']} | {r['sum_c_mean']:.4e} | {std} | "
                  f"{r['c_min_ok']:.4f} | {r['reward']:+.4f} | {r['ratio_vs_even']:.3f}× | {r['source']} |")
    md.append("\n## DDPG 聚合（4 ckpt 的 eval_quick mean 再取均值±样本 std）\n")
    for k in ("sum_c", "c_min_ok", "reward", "power"):
        s = agg[k]
        md.append(f"- **{k}**: mean={s['mean']:.6g}, std={s['std']:.4g}, min={s['min']:.6g}, max={s['max']:.6g}, CV={s['cv_pct']:.2f}%")
    md.append("\n## DDPG vs 参照线\n")
    md.append("| 参照 | Σc (bps) | DDPG−参照 | DDPG/参照 | 相对 |")
    md.append("|---|---:|---:|---:|---:|")
    for c in comp:
        md.append(f"| {c['ref_policy']} | {c['ref_sum_c']:.4e} | {c['ddpg_minus_ref']:+.3e} | "
                  f"{c['ddpg_over_ref_ratio']:.4f}× | {c['ddpg_over_ref_pct']:+.2f}% |")
    md.append("\n## 对账\n")
    md.append(f"- bench repair vs norep byte-identical: **{out['bench_repair_vs_norep']['byte_identical']}** "
              f"(sha256 {out['bench_repair_vs_norep']['sha256_repair']})")
    md.append(f"- DDPG eval Even vs bench Even max_abs_diff: {xcheck['ddpg_eval_even_vs_bench_even']['max_abs_diff']:.3e}")
    md.append(f"- self RSMA(0.2) vs bench Ref+ absdiff: {xcheck['self_rsma02_vs_bench_refplus']['absdiff']:.3e}")
    for k in ("los_B_bandwidth_B10", "los_A_p0_0005", "los_A_pmax_1",
              "self_default_vs_A_p0_0005"):
        v = xcheck.get(k, {})
        md.append(f"- {k}: available={v.get('available')}, max_abs_diff={v.get('max_abs_diff')}")
    if "pccap" in out:
        p = out["pccap"]
        md.append(f"- p_c-cap 诊断：RSMA+ pc≤0.88 Σc={p['sum_c_mean']:.6e}，"
                  f"pc 选择={p['pc_counts']}（DDPG 的 p_c 上界 sigmoid(2.0)=0.8808）")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\n[summarize] → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
