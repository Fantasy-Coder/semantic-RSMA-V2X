# -*- coding: utf-8 -*-
"""zhao_sweep_rsmaplus.py —— 只补算 PSCom-RSMA+，并与已落盘的 5 条线结果合并。

背景：首轮 `PSCom-RSMA` = Ref+ 固定 p_c_frac=0.2；SDMA 是 p_c=0 的特例。为回应
"RSMA 应 ≥ SDMA（可行集包含 SDMA）"，新增 proposed 线

    PSCom-RSMA+ = argmax_{pc∈{0.05,0.10,0.20,0.30,0.40,0.50}} solve_coord(g0, rho_c=pc)

与 Ref+ 完全相同的 solve_coord、闭式 a、ρ 网格；取 Σc 最大；编码
`_encode_solver_action(env, sol, rho_c=sol['p_c_frac'])`（pc 都在默认 env 可表示区间内，
不改 env 的 p_c 映射）。本脚本：

1) 先备份首轮 5 线结果到 `prior_5line_backup/`；
2) 并行（multiprocessing，16 核可开 8 worker）补算 4 个扫描全部点的 PSCom-RSMA+；
   其余 5 条线复用已有 per_seed/summary，不重跑；
3) 覆盖写 `sweep_<scan>.csv` / `_per_seed.csv` / `_summary.csv`，共 **6 条线**：
   PSCom-RSMA+（新 proposed）、PSCom-RSMA(0.2)（旧 Ref+，保留对照）、
   PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA、DDPG-24k；
   另写 RSMA+ 单独文件 `sweep_<scan>_rsmaplus.csv`（6 列）；
4) 写 `rsmaplus_pc_choice.csv`（每点 480 拍选中的 pc 分布、回退拍数）与
   `anchor_check.json` / `fig10_realized_comp_share_from_p0.csv` / `manifest.json`。

用法（在 code/ 下）：
    python scripts/zhao_sweep_rsmaplus.py --workers 8
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zhao_sweep_zhao import (  # noqa: E402
    POLICY_ORDER,
    REQUIRED_FIELDS,
    SCAN_SPECS,
    _write_csv,
    verify_anchor,
)
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS  # noqa: E402

OLD_LABEL = "PSCom-RSMA"
OLD_RENAMED = "PSCom-RSMA(0.2)"
NEW_LABEL = "PSCom-RSMA+"


def _run_one(task):
    """worker：只算一个 (scan, value) 的 PSCom-RSMA+（480 步）。"""
    scan, value, seeds, episodes, K, speed, cfg_path = task
    from src import load_config
    from src.zhao_rsmaplus import PSComRSMAPlusPolicy
    from zhao_sweep_zhao import SCAN_SPECS as SPECS, evaluate_policy

    spec = SPECS[scan]
    pol = PSComRSMAPlusPolicy()
    agg, ps = evaluate_policy(
        pol, load_config(cfg_path), K, speed, seeds, episodes,
        overrides=spec["overrides"](value), env_setup=spec["env_setup"],
        value=value, repair_cmin=True,
    )
    sel = pol.pc_selected
    counts = {}
    for p in sel:
        # 24 点网格含 0.995/0.998/0.999：保留 3 位小数，避免 2 位格式把近 1 候选并成一档。
        key = "fallback" if p is None else f"{p:.3f}"
        counts[key] = counts.get(key, 0) + 1
    return {
        "scan": scan, "value": float(value), "agg": agg, "per_seed": ps,
        "pc_counts": counts, "fallback": int(pol.fallback_count),
        "feasible_mean": float(np.mean(pol.feasible_pc_counts)) if pol.feasible_pc_counts else 0.0,
    }


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _policy_rank(label):
    return POLICY_ORDER.index(label) if label in POLICY_ORDER else 99


def _sort_key(r):
    return (float(r["param_value"]), _policy_rank(r["policy"]), int(r.get("seed", 0)))


def _merge_old(rows):
    """旧 5 线行：PSCom-RSMA → PSCom-RSMA(0.2)；丢弃任何已存在的 RSMA+ 行。"""
    out = []
    for r in rows:
        r = dict(r)
        if r.get("policy") == NEW_LABEL:
            continue
        if r.get("policy") == OLD_LABEL:
            r["policy"] = OLD_RENAMED
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--scans", default="p0,pmax,bandwidth,noise")
    ap.add_argument("--tag", default="zhao_zhao_style")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--config", default="configs/default.yaml",
                    help="场景配置（V2X highway-LOS: configs/v2x_los.yaml）")
    ap.add_argument("--no-anchor-check", action="store_true",
                    help="跳过 default.yaml 锚点对账（非默认场景如 v2x_los 无该锚点可比）")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    seeds = [args.seed_base + i for i in range(args.seeds)]
    for s in scans:
        if s not in SCAN_SPECS:
            raise SystemExit(f"unknown scan: {s}")

    # 1) 备份首轮 5 线结果（只第一次）
    backup_dir = os.path.join(out_dir, "prior_5line_backup")
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir, exist_ok=True)
        for s in scans:
            for suf in ("", "_per_seed", "_summary"):
                src = os.path.join(out_dir, f"sweep_{s}{suf}.csv")
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(backup_dir, os.path.basename(src)))
        for fn in ("anchor_check.json", "fig10_realized_comp_share_from_p0.csv",
                   "run_log.txt", "manifest.json"):
            src = os.path.join(out_dir, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(backup_dir, fn))
        print(f"[rsmaplus] 首轮 5 线备份 → {backup_dir}", flush=True)

    # 2) 读取首轮 5 线（旧文件或已合并文件都可重入）
    old_main, old_ps, old_sum = {}, {}, {}
    for s in scans:
        old_main[s] = _merge_old(_read_rows(os.path.join(out_dir, f"sweep_{s}.csv")))
        old_ps[s] = _merge_old(_read_rows(os.path.join(out_dir, f"sweep_{s}_per_seed.csv")))
        old_sum[s] = _merge_old(_read_rows(os.path.join(out_dir, f"sweep_{s}_summary.csv")))
        if not old_ps[s]:
            raise SystemExit(f"缺少首轮 5 线 per_seed：{out_dir}/sweep_{s}_per_seed.csv；"
                             "请先跑 zhao_sweep_zhao.py（旧版或新版）")

    # 3) 并行补算 RSMA+
    tasks = [(s, float(v), seeds, args.episodes, args.K, args.speed, args.config)
             for s in scans for v in SCAN_SPECS[s]["values"]]
    print(f"[rsmaplus] {len(tasks)} points × ({args.seeds} seeds × {args.episodes} ep × 30 step), "
          f"workers={args.workers}, PC grid={PC_FRAC_GRID_RSMAPLUS}", flush=True)
    t0 = time.time()
    results = []
    if args.workers <= 1:
        for t in tasks:
            r = _run_one(t)
            results.append(r)
            print(f"  [{r['scan']}={r['value']:g}] RSMA+ sum_c={r['agg']['sum_c_mean']:.6e} "
                  f"ok={r['agg']['c_min_ok']:.4f} pc={r['pc_counts']}", flush=True)
    else:
        with mp.Pool(processes=args.workers) as pool:
            for r in pool.imap_unordered(_run_one, tasks):
                results.append(r)
                print(f"  [{r['scan']}={r['value']:g}] RSMA+ sum_c={r['agg']['sum_c_mean']:.6e} "
                      f"ok={r['agg']['c_min_ok']:.4f} pc={r['pc_counts']}", flush=True)
    print(f"[rsmaplus] 计算完成 {time.time() - t0:.1f}s", flush=True)

    by_scan = {s: {} for s in scans}
    for r in results:
        by_scan[r["scan"]][r["value"]] = r

    # 4) 合并并写回
    pc_diag_rows = []
    pc_grid_keys = [f"{float(p):.3f}" for p in PC_FRAC_GRID_RSMAPLUS]
    for s in scans:
        main_rows = list(old_main[s])
        ps_rows = list(old_ps[s])
        sum_rows = list(old_sum[s])
        for val in SCAN_SPECS[s]["values"]:
            r = by_scan[s][float(val)]
            agg = r["agg"]
            main_rows.append({
                "param_value": val, "policy": NEW_LABEL,
                "sum_c_mean": agg["sum_c_mean"], "c_min_ok": agg["c_min_ok"],
                "reward": agg["reward"], "n_steps": agg["n_steps"],
            })
            for row in r["per_seed"]:
                ps_rows.append({"param_value": val, "policy": NEW_LABEL, **row})
            sum_rows.append({"param_value": val, "policy": NEW_LABEL, **agg})
            pc_diag_rows.append({
                "scan": s, "param_value": val, "n_steps": agg["n_steps"],
                "fallback_steps": r["fallback"], "mean_feasible_pc": r["feasible_mean"],
                **{f"pc_{p}": int(r["pc_counts"].get(p, 0)) for p in pc_grid_keys},
            })
        main_rows = sorted(main_rows, key=_sort_key)
        ps_rows = sorted(ps_rows, key=_sort_key)
        sum_rows = sorted(sum_rows, key=_sort_key)
        _write_csv(os.path.join(out_dir, f"sweep_{s}.csv"), REQUIRED_FIELDS, main_rows)
        fields_ps = ["param_value", "policy", "seed", "sum_c_mean", "c_min_ok", "reward",
                     "n_steps", "power_mean", "p_comp_share_mean"]
        _write_csv(os.path.join(out_dir, f"sweep_{s}_per_seed.csv"), fields_ps, ps_rows)
        fields_sum = ["param_value", "policy", "sum_c_mean", "sum_c_seed_std", "c_min_ok",
                      "c_min_ok_seed_std", "reward", "reward_seed_std", "power_mean",
                      "p_comp_share_mean", "n_steps", "n_seeds"]
        _write_csv(os.path.join(out_dir, f"sweep_{s}_summary.csv"), fields_sum, sum_rows)
        # RSMA+ 单独文件（只 6 列）
        _write_csv(os.path.join(out_dir, f"sweep_{s}_rsmaplus.csv"), REQUIRED_FIELDS,
                   [x for x in main_rows if x["policy"] == NEW_LABEL])
        print(f"[rsmaplus] {s}: 合并写完 {len(main_rows)} 行（6 条线）→ sweep_{s}.csv", flush=True)

    # 5) 诊断表
    _write_csv(os.path.join(out_dir, "rsmaplus_pc_choice.csv"), list(pc_diag_rows[0].keys()), pc_diag_rows)

    # 6) 锚点对账（updated verify_anchor 处理新标签），另存 _rsmaplus 文件名
    #    非默认场景（如 configs/v2x_los.yaml）与 default.yaml 锚点不可比，可显式跳过。
    anchor = None
    if not args.no_anchor_check:
        anchor = verify_anchor(out_dir, scans, True, seeds, args.episodes)
        with open(os.path.join(out_dir, "anchor_check.json"), "w", encoding="utf-8") as f:
            json.dump(anchor, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "anchor_check_rsmaplus.json"), "w", encoding="utf-8") as f:
            json.dump(anchor, f, ensure_ascii=False, indent=2)
        print(f"[anchor] {anchor['status']}", flush=True)
        for c in anchor.get("checks", []):
            print(f"  {c['scan']}: old(0.2) diff={c['max_abs_diff']:.3g} pass={c['pass']} | "
                  f"RSMA+ sum={c.get('rsmaplus', {}).get('sum_c_mean')} "
                  f"delta={c.get('rsmaplus', {}).get('delta_vs_anchor'):+.6e} "
                  f"pass={c.get('rsmaplus', {}).get('pass')}", flush=True)
    else:
        print("[anchor] skipped (--no-anchor-check)", flush=True)

    # 7) fig10 诊断表（6 条线，从 p0 summary 生成）
    p0sum = _read_rows(os.path.join(out_dir, "sweep_p0_summary.csv"))
    if p0sum:
        fig_rows = [{
            "p0_W": r["param_value"], "policy": r["policy"],
            "realized_p_comp_share": r["p_comp_share_mean"],
            "sum_c_mean": r["sum_c_mean"], "c_min_ok": r["c_min_ok"],
            "reward": r["reward"], "n_steps": r["n_steps"],
        } for r in p0sum]
        _write_csv(os.path.join(out_dir, "fig10_realized_comp_share_from_p0.csv"),
                   list(fig_rows[0].keys()), fig_rows)
    else:
        print("[rsmaplus] 无 sweep_p0_summary.csv（本 tag 未跑 p0 扫描），跳过 fig10 诊断表",
              flush=True)

    # 8) manifest
    man_path = os.path.join(out_dir, "manifest.json")
    old_man = {}
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as f:
            old_man = json.load(f)
    manifest = {
        "tag": args.tag, "K": args.K, "speed_kmh": args.speed,
        "seeds": seeds, "episodes_per_seed": args.episodes,
        "episode_len": 30, "repair_cmin": True,
        "policies": POLICY_ORDER,
        "rsmaplus": {
            "added": True,
            "definition": "argmax over pc in PC_FRAC_GRID_RSMAPLUS of "
                          "ZhaoParams.solve_coord(g0, rho_c=pc); encode with "
                          "_encode_solver_action(env, sol, rho_c=best_pc); "
                          "pc=0 and pc=1 endpoints are pinned via env.rho_c_min/max",
            "pc_grid": [float(x) for x in PC_FRAC_GRID_RSMAPLUS],
            "env_modified": False,
            "old_label_renamed": "PSCom-RSMA(0.2)",
            "backup": "prior_5line_backup/",
        },
        "scans": {s: {"values": SCAN_SPECS[s]["values"],
                      "default": SCAN_SPECS[s]["default"]} for s in scans},
        "anchor_check": anchor,
    }
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 9) 留日志
    with open(os.path.join(out_dir, "run_log_rsmaplus.txt"), "w", encoding="utf-8") as f:
        f.write(f"RSMA+ 补算 log  workers={args.workers} seeds={seeds} episodes={args.episodes}\n")
        for r in sorted(results, key=lambda x: (scans.index(x["scan"]), x["value"])):
            f.write(f"[{r['scan']}={r['value']:g}] sum_c={r['agg']['sum_c_mean']:.10e} "
                    f"ok={r['agg']['c_min_ok']:.6f} reward={r['agg']['reward']:+.6f} "
                    f"pc={r['pc_counts']} fallback={r['fallback']}\n")
        f.write(f"\nanchor: {anchor['status'] if anchor else 'skipped'}\n")
    print(f"[rsmaplus] 完成 → {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
