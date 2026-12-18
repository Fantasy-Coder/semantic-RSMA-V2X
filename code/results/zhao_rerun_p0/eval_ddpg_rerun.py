# -*- coding: utf-8 -*-
"""Cold re-evaluation of checkpoints/zhao_ddpg_los_s0..3 with zhao_train.evaluate.

Loads each checkpoint into a fresh DDPGAgent (which restores the stored
online obs-normalization statistics) and calls scripts/zhao_train.py's
evaluate() exactly as quick_eval() does: deterministic actor, repair_cmin=True,
4 eval seeds (2000..2003) x 4 episodes x 30 steps = 480 steps per checkpoint.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

CODE = r"E:\Graduation_project\mid-term\code"
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
os.chdir(CODE)

from src import load_config  # noqa: E402
from src.drl import DDPGAgent  # noqa: E402
from zhao_train import evaluate, even_action  # noqa: E402

OUT_DIR = os.path.join(CODE, "results", "zhao_rerun_p0")
K = 8
SPEED = 50.0
SEEDS = [2000, 2001, 2002, 2003]
EPISODES = 4


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    t_start = time.time()
    cfg = load_config("configs/v2x_los.yaml")
    per_ckpt = []
    timings = {}
    for s in range(4):
        tag = f"zhao_ddpg_los_s{s}"
        ckpt_path = os.path.join(CODE, "checkpoints", tag, "agent.pt")
        agent = DDPGAgent(3 * K + 3, 2 * K + 1, cfg, seed=0)
        agent.load(ckpt_path)
        t0 = time.time()
        r = evaluate(
            lambda o, e: agent.select(o, deterministic=True)[0],
            cfg, K, SPEED, SEEDS, EPISODES, repair_cmin=True, dist_power=False,
        )
        dt = time.time() - t0
        timings[tag] = dt
        r.update({"ckpt": tag, "policy": "DDPG", "K": K, "speed_kmh": SPEED,
                  "eval_seeds": len(SEEDS), "episodes_per_seed": EPISODES})
        per_ckpt.append(r)
        print(f"[ddpg-rerun] {tag}: sum_c_mean={r['sum_c_mean']:.10f} "
              f"c_min_ok={r['c_min_ok_rate']:.6f} reward={r['reward_mean']:.10f} "
              f"n={r['n_steps']} ({dt:.1f}s)", flush=True)

    # Even baseline, same evaluation loop (sanity check of the environment / repair path)
    t0 = time.time()
    even = evaluate(
        lambda o, e: even_action(e),
        cfg, K, SPEED, SEEDS, EPISODES, repair_cmin=True, dist_power=False,
    )
    timings["Even"] = time.time() - t0
    even.update({"ckpt": "even", "policy": "Even", "K": K, "speed_kmh": SPEED,
                 "eval_seeds": len(SEEDS), "episodes_per_seed": EPISODES})
    print(f"[ddpg-rerun] Even: sum_c_mean={even['sum_c_mean']:.10f} "
          f"c_min_ok={even['c_min_ok_rate']:.6f} reward={even['reward_mean']:.10f} "
          f"n={even['n_steps']} ({timings['Even']:.1f}s)", flush=True)

    fields = ["ckpt", "policy", "sum_c_mean", "sum_c_std", "c_min_ok_rate",
              "reward_mean", "power_mean", "n_steps", "K", "speed_kmh",
              "eval_seeds", "episodes_per_seed"]
    out_csv = os.path.join(OUT_DIR, "ddpg_eval_rerun_per_ckpt.csv")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in per_ckpt + [even]:
            row = {k: r[k] for k in fields if k in r}
            w.writerow(row)

    # ---- compare against the original per-checkpoint eval_quick.csv ----
    cmp_rows = []
    max_abs = 0.0
    max_rel = 0.0
    cols = ["sum_c_mean", "sum_c_std", "c_min_ok_rate", "reward_mean", "power_mean"]
    for s, r in enumerate(per_ckpt):
        ref = read_csv(os.path.join(CODE, "results", f"zhao_ddpg_los_s{s}", "eval_quick.csv"))
        d = [x for x in ref if x["policy"] == "DDPG"][0]
        diffs = {}
        for c in cols:
            a, b = float(r[c]), float(d[c])
            diffs[c] = abs(a - b)
            max_abs = max(max_abs, abs(a - b))
            max_rel = max(max_rel, abs(a - b) / max(1.0, abs(b)))
        # structural fields should match exactly
        struct = {
            "n_steps": (int(r["n_steps"]), int(d["n_steps"])),
            "K": (int(r["K"]), int(d["K"])),
            "speed_kmh": (float(r["speed_kmh"]), float(d["speed_kmh"])),
            "eval_seeds": (int(r["eval_seeds"]), int(d["eval_seeds"])),
            "episodes_per_seed": (int(r["episodes_per_seed"]), int(d["episodes_per_seed"])),
        }
        cmp_rows.append({
            "ckpt": f"zhao_ddpg_los_s{s}",
            "rerun_sum_c_mean": float(r["sum_c_mean"]),
            "ref_sum_c_mean": float(d["sum_c_mean"]),
            "abs_diff": diffs,
            "struct": {k: [list(map(float, v))] for k, v in struct.items()},
            "struct_equal": all(a == b for a, b in struct.values()),
        })
    # Even rerun vs original Even row (identical in all four files)
    even_refs = []
    for s in range(4):
        ref = read_csv(os.path.join(CODE, "results", f"zhao_ddpg_los_s{s}", "eval_quick.csv"))
        even_refs.append([x for x in ref if x["policy"] == "Even"][0])
    even_diffs = {c: abs(float(even[c]) - float(even_refs[0][c])) for c in cols}
    even_all_equal = all(all(float(x[c]) == float(even_refs[0][c]) for c in cols) for x in even_refs)
    even_struct_equal = (int(even["n_steps"]) == 480 and even["K"] == 8
                         and even["speed_kmh"] == 50.0 and even["eval_seeds"] == 4
                         and even["episodes_per_seed"] == 4)

    # ---- aggregate across 4 checkpoints, compare with main_table DDPG-24k row ----
    sum_c_means = [float(r["sum_c_mean"]) for r in per_ckpt]
    rewards = [float(r["reward_mean"]) for r in per_ckpt]
    oks = [float(r["c_min_ok_rate"]) for r in per_ckpt]
    agg = {
        "n_ckpt": len(per_ckpt),
        "sum_c_mean": float(np.mean(sum_c_means)),
        "sum_c_ckpt_std_ddof1": float(np.std(sum_c_means, ddof=1)),
        "c_min_ok_mean": float(np.mean(oks)),
        "reward_mean": float(np.mean(rewards)),
        "reward_ckpt_std_ddof1": float(np.std(rewards, ddof=1)),
        "n_steps": sum(int(r["n_steps"]) for r in per_ckpt),
    }
    mt = read_csv(os.path.join(CODE, "results", "los10_summary", "main_table.csv"))
    mt_d = [x for x in mt if x["policy"] == "DDPG-24k"][0]
    mt_cmp = {
        "sum_c_mean": abs(agg["sum_c_mean"] - float(mt_d["sum_c_mean"])),
        "sum_c_seed_std": abs(agg["sum_c_ckpt_std_ddof1"] - float(mt_d["sum_c_seed_std"])),
        "c_min_ok": abs(agg["c_min_ok_mean"] - float(mt_d["c_min_ok"])),
        "reward": abs(agg["reward_mean"] - float(mt_d["reward"])),
        "reward_seed_std": abs(agg["reward_ckpt_std_ddof1"] - float(mt_d["reward_seed_std"])),
        "n_steps": abs(agg["n_steps"] - int(mt_d["n_steps"])),
    }
    hy = read_csv(os.path.join(CODE, "results", "zhao_hybrid_ddpg_los", "bench.csv"))
    hy_d = [x for x in hy if x["policy"] == "DDPG"][0]
    hy_cmp = {
        "sum_c_mean": abs(agg["sum_c_mean"] - float(hy_d["sum_c_mean"])),
        "sum_c_ckpt_std": abs(agg["sum_c_ckpt_std_ddof1"] - float(hy_d["sum_c_ckpt_std"])),
        "c_min_ok": abs(agg["c_min_ok_mean"] - float(hy_d["c_min_ok"])),
        "reward": abs(agg["reward_mean"] - float(hy_d["reward"])),
        "n_steps": abs(agg["n_steps"] - int(hy_d["n_steps"])),
    }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {"K": K, "speed_kmh": SPEED, "seeds": SEEDS, "episodes": EPISODES,
                     "repair_cmin": True, "dist_power": False,
                     "make_act": "agent.select(o, deterministic=True)[0] via zhao_train.evaluate"},
        "timing_sec": timings,
        "total_sec": time.time() - t_start,
        "per_ckpt": per_ckpt,
        "even": even,
        "compare_eval_quick": {
            "per_ckpt_rows": cmp_rows,
            "numeric_max_abs_diff": max_abs,
            "numeric_max_rel_diff": max_rel,
            "struct_all_equal": all(x["struct_equal"] for x in cmp_rows),
            "pass": max_abs == 0.0 and all(x["struct_equal"] for x in cmp_rows),
            "even_diffs": even_diffs,
            "even_original_rows_identical": even_all_equal,
            "even_struct_equal": bool(even_struct_equal),
            "even_pass": all(v == 0.0 for v in even_diffs.values()) and even_struct_equal,
        },
        "aggregate_4ckpt": agg,
        "vs_main_table_DDPG24k": mt_cmp,
        "vs_hybrid_ref_DDPG_row": hy_cmp,
    }
    with open(os.path.join(OUT_DIR, "ddpg_eval_rerun.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[ddpg-rerun] compare eval_quick: max_abs_diff={max_abs:.17g} "
          f"pass={summary['compare_eval_quick']['pass']}; Even max_abs_diff="
          f"{max(even_diffs.values()):.17g} pass={summary['compare_eval_quick']['even_pass']}")
    print(f"[ddpg-rerun] aggregate: sum_c_mean={agg['sum_c_mean']:.10f} "
          f"ckpt_std={agg['sum_c_ckpt_std_ddof1']:.10f} reward={agg['reward_mean']:.12f}")
    print(f"[ddpg-rerun] vs main_table: {mt_cmp}")
    print(f"[ddpg-rerun] vs hybrid DDPG row: {hy_cmp}")
    print(f"[ddpg-rerun] total {summary['total_sec']:.1f}s -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
