# -*- coding: utf-8 -*-
"""ordinary-load calibration helper for the kappa=0 (ordinary PSCom-RSMA) task.

Subcommands
-----------
capacity
    Compute the kappa=0 static SCA expert E1 (hdrl.expert.expert_multistart,
    12 starts per seed) and the raw MRT/RZF multi-start E2
    (hdrl.expert.raw_multistart) for the 24 evaluation seeds 3000..3023,
    then write results/ordinary_capacity.json.

aggregate
    Aggregate the per-load benchmark JSONs written by
    scripts/benchmark_dynamic_baselines.py (results/ordinary_load_m*.json)
    into results/ordinary_load_calibration.json, pick the recommended load,
    and write the draft config runs/ordinary_calibration/recommended.yaml.
    If results/ordinary_load_recommended_n4.json exists, its 4-episode check
    is embedded too.

The script only writes the requested calibration artifacts (and disables
bytecode writing). It never modifies hdrl/, official configs/, or existing
results/scripts.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import time
import warnings

sys.dont_write_bytecode = True

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

CAPACITY_KW = dict(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5.0e7, rho_c=0.25)
SEEDS = list(range(3000, 3024))


def _capacity_worker(task):
    """Compute E1/E2 for one evaluation seed (runs in a spawned worker)."""
    seed = int(task["seed"])
    warnings.filterwarnings("ignore")
    sys.dont_write_bytecode = True
    from hdrl.common import CellSpec, build_params, eval_channel
    from hdrl.expert import expert_multistart, raw_multistart

    spec = CellSpec(**task["spec"])
    t0 = time.time()
    g0, h, p = eval_channel(seed, spec)
    e1 = expert_multistart(g0, h, p, spec)
    t_e1 = time.time() - t0
    t1 = time.time()
    e2 = raw_multistart(g0, h, p, spec)
    t_e2 = time.time() - t1
    return {
        "seed": seed,
        "E1": None if e1 is None else float(e1["value"]),
        "E1_kind": None if e1 is None else str(e1.get("kind")),
        "E1_rho0": None if e1 is None else float(e1.get("rho0")),
        "E1_round": None if e1 is None else int(e1.get("round", -1)),
        "E1_pcf": None if e1 is None else float(e1.get("pcf", float("nan"))),
        "E2": None if e2 is None else float(e2["sum_c_mbps"]),
        "E2_feasible": None if e2 is None else bool(e2.get("feasible", False)),
        "E2_pcf": None if e2 is None else float(e2.get("p_c", float("nan"))),
        "elapsed_e1_s": float(t_e1),
        "elapsed_e2_s": float(t_e2),
    }


def _stats(values):
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    out = {
        "n": int(arr.size),
        "mean_mbps": float(np.mean(arr)),
        "std_mbps": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min_mbps": float(np.min(arr)),
        "max_mbps": float(np.max(arr)),
        "median_mbps": float(np.median(arr)),
        "mean_gbps": float(np.mean(arr) / 1000.0),
        "std_gbps": float(np.std(arr, ddof=1) / 1000.0) if arr.size > 1 else 0.0,
        "min_gbps": float(np.min(arr) / 1000.0),
        "max_gbps": float(np.max(arr) / 1000.0),
        "median_gbps": float(np.median(arr) / 1000.0),
    }
    return out


def cmd_capacity(args):
    from hdrl.common import CellSpec

    spec = CellSpec(**CAPACITY_KW)
    seeds = [int(s) for s in args.seeds]
    tasks = [{"seed": s, "spec": CAPACITY_KW} for s in seeds]
    t0 = time.time()
    print(
        f"[capacity] seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) "
        f"workers={args.workers} spec={CAPACITY_KW}",
        flush=True,
    )
    rows = []
    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            row = _capacity_worker(task)
            rows.append(row)
            print(
                f"[capacity {i}/{len(tasks)}] seed={row['seed']} E1={row['E1']} "
                f"E2={row['E2']} t={row['elapsed_e1_s']:.1f}s",
                flush=True,
            )
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(args.workers)) as pool:
            for i, row in enumerate(
                pool.imap_unordered(_capacity_worker, tasks), 1
            ):
                rows.append(row)
                print(
                    f"[capacity {i}/{len(tasks)}] seed={row['seed']} E1={row['E1']} "
                    f"E2={row['E2']} t={row['elapsed_e1_s']:.1f}s",
                    flush=True,
                )
    rows.sort(key=lambda r: r["seed"])
    elapsed = time.time() - t0

    e1_stats = _stats([r["E1"] for r in rows])
    e2_stats = _stats([r["E2"] for r in rows])
    records = [
        {
            "seed": r["seed"],
            "E1": r["E1"],
            "E1_kind": r["E1_kind"],
            "E1_rho0": r["E1_rho0"],
            "E2": r["E2"],
        }
        for r in rows
    ]
    from importlib.metadata import version as _pkg_version

    payload = {
        "meta": {
            "script": "scripts/benchmark_ordinary_loads.py",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": _pkg_version("scipy"),
            "cvxpy_version": _pkg_version("cvxpy"),
            "elapsed_s": float(elapsed),
            "workers": int(args.workers),
            "seeds": seeds,
            "cell_spec": dict(CAPACITY_KW),
            "cell_tag": spec.tag,
            "method": {
                "E1": (
                    "hdrl.expert.expert_multistart(g0,h,p,spec): 12 starts "
                    "(MRT/RZF x rho_c in PC_INITS x rho0 in {0.25,0.55}), "
                    "Alg1<->SCA-B alternating lineage, E_ROUNDS=4, "
                    "SCA_KW_B max_iter=600 tol=1e-4 patience=2; best feasible "
                    "sum_c_mbps. Note: pure expert_multistart, therefore no "
                    "extra SDMA-seed candidate (as in run_kappa joint mode)."
                ),
                "E2": (
                    "hdrl.expert.raw_multistart(g0,h,p,spec): same 12 starting "
                    "W (MRT/RZF subspace, rho0 in {0.25,0.55}) evaluated "
                    "directly with hdrl.common.evaluate (no SCA), best "
                    "feasible sum_c_mbps."
                ),
                "channel": (
                    "hdrl.common.eval_channel(seed, spec): env seed=seed, "
                    "h seed=H_SEED_BASE+seed*100+K*10+M, speed=50 km/h"
                ),
                "units": "sum_c_mbps is the static per-slot semantic sum rate in Mbps; Gbps = Mbps/1000.",
            },
            "notes": [
                "CVXPY may emit 'Solution may be inaccurate' warnings on some SCA subproblems; warnings are suppressed in workers. A lineage solution is only kept when the exact evaluate_rsma_b check reports feasible.",
                "E1 is the static single-slot capacity reference for kappa=0 ordinary PSCom-RSMA (no dynamic arrivals/deadlines, no per-user fairness constraint).",
            ],
        },
        "spec": dict(CAPACITY_KW),
        "E1": e1_stats,
        "E2": e2_stats,
        "E1_mean_mbps": e1_stats.get("mean_mbps"),
        "E1_std_mbps": e1_stats.get("std_mbps"),
        "E1_gbps_mean": e1_stats.get("mean_gbps"),
        "E1_gbps_std": e1_stats.get("std_gbps"),
        "E2_mean_mbps": e2_stats.get("mean_mbps"),
        "E2_std_mbps": e2_stats.get("std_mbps"),
        "E2_gbps_mean": e2_stats.get("mean_gbps"),
        "E2_gbps_std": e2_stats.get("std_gbps"),
        "records": records,
        "per_seed": rows,
    }
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(
        f"[capacity] DONE wall={elapsed:.1f}s E1 mean={e1_stats['mean_mbps']:.3f} "
        f"Mbps std={e1_stats['std_mbps']:.3f} ({e1_stats['mean_gbps']:.4f} Gbps) "
        f"E2 mean={e2_stats['mean_mbps']:.3f} Mbps -> {out_path}",
        flush=True,
    )


_AGG_POLICY_KEYS = (
    "n_episodes",
    "reward_mean",
    "reward_std",
    "served_mbps_mean",
    "served_mbps_std",
    "dropped_mbps_mean",
    "dropped_mbps_std",
    "drop_ratio_mean",
    "drop_ratio_std",
    "drop_ratio_max",
    "episodes_le_1pct",
    "feasible_rate",
    "feasible_rate_min",
    "offered_mbps_mean",
    "mean_queue_mbit_mean",
    "deadline_miss_events_total",
    "mean_rho_mean",
    "mean_pcf_mean",
    "worker_elapsed_s_sum",
    "worker_elapsed_s_max",
)


def _aggregate_episode_rows(rows):
    """Keep the compact per-episode metrics; drop verbose per-slot traces."""
    keys = (
        "episode_index",
        "env_seed",
        "h_seed",
        "arrival_seed",
        "reward",
        "served_mbps",
        "dropped_mbps",
        "offered_mbps_realized",
        "drop_ratio",
        "delivered_ratio",
        "mean_queue_mbit",
        "feasible_rate",
        "deadline_miss_events",
        "mean_pcf",
    )
    return [{k: r[k] for k in keys if k in r} for r in rows]


def cmd_aggregate(args):
    """Aggregate ordinary_load_m*.json into the calibration JSON + draft YAML."""
    import yaml

    loads = [int(x) for x in args.loads.split(",")]
    cap_path = os.path.join(_DRL, "results", "ordinary_capacity.json")
    e1_mean = None
    if os.path.exists(cap_path):
        with open(cap_path, "r", encoding="utf-8") as f:
            cap = json.load(f)
        e1_mean = float(cap["E1"]["mean_mbps"])

    points = []
    for m in loads:
        path = os.path.join(_DRL, "results", f"ordinary_load_m{m}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cfg_path = raw["meta"]["cfg_path"]
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        arrival = float(cfg["dynamics"]["arrival_mean_mbps"])
        if abs(arrival - float(m)) > 1e-9:
            raise ValueError(f"{path}: cfg arrival {arrival} != requested {m}")
        policies = {}
        for name, blob in raw["policies"].items():
            agg = {k: blob[k] for k in _AGG_POLICY_KEYS if k in blob}
            agg["episode_rows"] = _aggregate_episode_rows(blob.get("episode_rows", []))
            policies[name] = agg
        sca = policies.get("myopic_sca_3start")
        gaps = {}
        if sca is not None:
            for name, blob in policies.items():
                if name == "myopic_sca_3start":
                    continue
                gaps[name] = {
                    "sca_minus_heuristic_served_mbps_mean": float(
                        sca["served_mbps_mean"] - blob["served_mbps_mean"]
                    ),
                    "sca_minus_heuristic_drop_ratio_mean": float(
                        sca["drop_ratio_mean"] - blob["drop_ratio_mean"]
                    ),
                    "served_ratio_sca_over_heuristic": (
                        float(sca["served_mbps_mean"] / blob["served_mbps_mean"])
                        if blob["served_mbps_mean"] > 0
                        else None
                    ),
                }
        total = arrival * int(raw["meta"]["spec"]["K"])
        point = {
            "arrival_mean_mbps_per_user": arrival,
            "total_offered_mean_mbps": float(total),
            "source_result": f"results/ordinary_load_m{m}.json",
            "config_yaml": os.path.relpath(cfg_path, _DRL).replace("\\", "/"),
            "n_episodes": int(raw["meta"]["n_episodes"]),
            "workers": int(raw["meta"]["workers"]),
            "total_elapsed_s": float(raw["meta"]["total_elapsed_s"]),
            "spec": raw["meta"]["spec"],
            "dynamics": raw["meta"]["dynamics"],
            "policies": policies,
            "sca_vs_heuristics": gaps,
        }
        if e1_mean is not None:
            point["total_offered_over_E1_mean"] = float(total / e1_mean)
        points.append(point)

    # Selection rule: prefer the highest load whose mean myopic-SCA drop ratio
    # lies in the requested "non-zero but not too high" band [2%, 8%]. If
    # none qualifies, take the load closest to the band midpoint 5%.
    band = (0.02, 0.08)
    candidates = []
    for p in points:
        sca = p["policies"].get("myopic_sca_3start")
        if sca is None:
            continue
        drop = float(sca["drop_ratio_mean"])
        candidates.append((p, drop))
    in_band = [(p, d) for p, d in candidates if band[0] <= d <= band[1]]
    if args.recommend is not None:
        chosen = next(p for p, _ in candidates if abs(
            p["arrival_mean_mbps_per_user"] - float(args.recommend)
        ) < 1e-9)
        rule = "explicit --recommend override"
    elif in_band:
        chosen, chosen_drop = max(
            in_band, key=lambda item: item[0]["arrival_mean_mbps_per_user"]
        )
        rule = (
            "highest arrival load with mean myopic_sca_3start drop_ratio_mean "
            "in [0.02, 0.08]"
        )
    else:
        chosen, chosen_drop = min(candidates, key=lambda item: abs(item[1] - 0.05))
        rule = (
            "no load in [0.02, 0.08]; load closest to 0.05 "
            "(explicit --recommend recommended)"
        )
    rec_sca = chosen["policies"]["myopic_sca_3start"]
    rec_drop = float(rec_sca["drop_ratio_mean"])
    rec = {
        "arrival_mean_mbps_per_user": chosen["arrival_mean_mbps_per_user"],
        "total_offered_mean_mbps": chosen["total_offered_mean_mbps"],
        "config_yaml": "runs/ordinary_calibration/recommended.yaml",
        "source_config": chosen["config_yaml"],
        "selection_rule": rule,
        "myopic_sca_3start_drop_ratio_mean": rec_drop,
        "myopic_sca_3start_served_mbps_mean": float(rec_sca["served_mbps_mean"]),
        "reason": args.reason or (
            f"At {chosen['arrival_mean_mbps_per_user']:g} Mbps/user "
            f"(total {chosen['total_offered_mean_mbps']:g} Mbps), 3-episode "
            f"myopic_sca_3start gives served {rec_sca['served_mbps_mean']:.1f} "
            f"Mbps and drop {100.0 * rec_drop:.2f}% "
            f"(feasible {rec_sca['feasible_rate']:.3f}); this is non-zero "
            "deadline pressure while the heuristic baselines remain far behind, "
            "leaving visible optimization room."
        ),
    }

    rec_cfg_path = os.path.join(
        _DRL, "runs", "ordinary_calibration", "recommended.yaml"
    )
    os.makedirs(os.path.dirname(rec_cfg_path), exist_ok=True)
    with open(os.path.join(_DRL, chosen["config_yaml"]), "r", encoding="utf-8") as f:
        rec_cfg = yaml.safe_load(f)
    header = [
        "# Recommended ordinary PSCom-RSMA (kappa=0) dynamic URLLC load.",
        "# Draft generated by scripts/benchmark_ordinary_loads.py aggregate.",
        f"# Selected arrival_mean_mbps per user = {chosen['arrival_mean_mbps_per_user']:g} "
        f"(total {chosen['total_offered_mean_mbps']:g} Mbps; K=8).",
        f"# Rule: {rule}.",
        "# All other fields are copied unchanged from the official config",
        f"# {chosen['config_yaml']}.",
        "",
    ]
    with open(rec_cfg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header))
        yaml.safe_dump(rec_cfg, f, allow_unicode=True, sort_keys=False)

    n4_check = None
    n4_path = os.path.join(_DRL, "results", "ordinary_load_recommended_n4.json")
    if os.path.exists(n4_path):
        with open(n4_path, "r", encoding="utf-8") as f:
            n4_raw = json.load(f)
        n4_policies = {}
        for name, blob in n4_raw["policies"].items():
            agg = {k: blob[k] for k in _AGG_POLICY_KEYS if k in blob}
            agg["episode_rows"] = _aggregate_episode_rows(blob.get("episode_rows", []))
            n4_policies[name] = agg
        n4_check = {
            "source_result": "results/ordinary_load_recommended_n4.json",
            "config_yaml": "runs/ordinary_calibration/recommended.yaml",
            "n_episodes": int(n4_raw["meta"]["n_episodes"]),
            "workers": int(n4_raw["meta"]["workers"]),
            "total_elapsed_s": float(n4_raw["meta"]["total_elapsed_s"]),
            "arrival_mean_mbps_per_user": float(
                n4_raw["meta"]["dynamics"]["arrival_mean_mbps"]
            ),
            "policies": n4_policies,
            "note": (
                "Independent 4-episode run at the recommended load; episodes 0..2 "
                "reuse the same seed protocol and reproduce the screening point "
                "(the 3-episode m130 row), episode 3 is the additional episode."
            ),
        }

    out_path = os.path.abspath(args.out)
    payload = {
        "meta": {
            "script": "scripts/benchmark_ordinary_loads.py aggregate",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_script": "scripts/benchmark_dynamic_baselines.py",
            "source_results": [p["source_result"] for p in points],
            "evaluation": {
                "n_episodes": int(points[0]["n_episodes"]),
                "workers": int(points[0]["workers"]),
                "env_seed_base": 7000,
                "h_seed_base": 2700000,
                "arrival_seed_base": 3700000,
                "note": (
                    "Episode indices 0..n_episodes-1, identical seeds across loads "
                    "and policies; official config files untouched, each load used "
                    "a temporary copy under runs/ordinary_calibration/."
                ),
            },
            "policies": list(points[0]["policies"].keys()),
            "selection_rule": (
                "highest per-user arrival mean in {90,110,130,160} Mbps whose "
                "mean myopic_sca_3start drop ratio is in [2%, 8%]."
            ),
            "capacity_reference": {
                "source": "results/ordinary_capacity.json",
                "E1_mean_mbps": e1_mean,
            },
            "caveats": [
                "n_episodes=3 is a small calibration screen, not a final evaluation; per-episode variance can be large.",
                "myopic SCA optimizes current-slot sum rate only (queue/deadline agnostic); urgency grid uses a structured action grid whose p_c grid {0.80,0.90,0.95} was tuned for kappa=0.5 shared semantics and is out-of-distribution for kappa=0.",
                "The static E1 capacity ignores dynamic arrivals, deadline_slots=4, channel ageing (rho=0.8), queue cap and per-user fairness; offered/E1 is only a coarse load indicator.",
            ],
        },
        "load_points": points,
        "recommended": rec,
        "recommended_load_n4_check": n4_check,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(
        f"[aggregate] loads={loads} recommended={chosen['arrival_mean_mbps_per_user']:g} "
        f"Mbps/user (SCA drop {100.0 * rec_drop:.2f}%) -> {out_path}; "
        f"draft {rec_cfg_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Ordinary kappa=0 load calibration helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capacity")
    cap.add_argument(
        "--seeds",
        default="3000-3023",
        help="Inclusive range A-B or comma-separated seeds (default 3000-3023)",
    )
    cap.add_argument("--workers", type=int, default=12)
    cap.add_argument(
        "--out",
        default=os.path.join(_DRL, "results", "ordinary_capacity.json"),
    )
    agg = sub.add_parser("aggregate")
    agg.add_argument("--loads", default="90,110,130,160")
    agg.add_argument(
        "--recommend",
        type=float,
        default=None,
        help="Optional explicit per-user arrival Mbps to recommend",
    )
    agg.add_argument("--reason", default=None)
    agg.add_argument(
        "--out",
        default=os.path.join(_DRL, "results", "ordinary_load_calibration.json"),
    )
    args = ap.parse_args()
    if args.cmd == "capacity":
        if "-" in args.seeds and "," not in args.seeds:
            a, b = args.seeds.split("-", 1)
            args.seeds = list(range(int(a), int(b) + 1))
        else:
            args.seeds = [int(x) for x in args.seeds.split(",")]
        cmd_capacity(args)
    elif args.cmd == "aggregate":
        cmd_aggregate(args)


if __name__ == "__main__":
    main()
