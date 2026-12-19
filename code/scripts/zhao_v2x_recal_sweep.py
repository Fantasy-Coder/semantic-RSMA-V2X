# -*- coding: utf-8 -*-
"""zhao_v2x_recal_sweep.py —— Stage 2b：V2X 重校准四类扫描 + c_min 扫描。

复用 zhao_v2x_recal_main.py 的求解器（Alg-1 多起点 + 坐标搜索参照 + NOMA-B +
SDMA + NonSem）。协议：4 评测 seed × 1 episode × 30 步 = 120 步/点/方案（扫描
点数多，与主表的 480 步相比缩减 episode 数；seed std 仍按 4 seed 计）。

扫描维度（默认点 p0=0.04, c_min=1e7, Pmax=1W, B=10MHz, noise=1×）：
  p0    ∈ {0.01, 0.02, 0.03, 0.04, 0.05}      （Fig.6：PSCom 随 p0 降）
  pmax  ∈ {0.25, 0.5, 1, 2, 4} W              （Fig.7）
  B     ∈ {5, 10, 20, 40} MHz                 （Fig.8）
  noise ∈ {0.5, 1, 2, 4} ×                    （Fig.9）
  cmin  ∈ {5e6, 1e7, 1.5e7, 2e7}              （QoS 敏感性——重校准新增）
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import load_config                       # noqa: E402
from src.zhao_env import ZhaoSemanticEnv          # noqa: E402
from src.zhao import ZhaoParams                   # noqa: E402
from zhao_v2x_recal_main import (                 # noqa: E402
    solve_scheme, SCHEMES, SEEDS,
)

OUT = os.path.join(CODE, "results", "zhao_v2x_recal")
os.makedirs(OUT, exist_ok=True)

EPISODES, STEPS = 1, 30                       # 扫描用 4 seed × 1 ep = 120 步/点
SWEEPS = {
    "p0":    {"values": [0.01, 0.02, 0.03, 0.04, 0.05], "attr": "p0"},
    "pmax":  {"values": [0.25, 0.5, 1.0, 2.0, 4.0], "attr": "P_max"},
    "cmin":  {"values": [5e6, 1e7, 1.5e7, 2e7], "attr": "c_min"},
}
BW_VALUES = [5.0, 10.0, 20.0, 40.0]
NOISE_VALUES = [0.5, 1.0, 2.0, 4.0]
DEFAULTS = {"p0": 0.04, "P_max": 1.0, "c_min": 1e7, "B_hz": 10e6}


def run_point(overrides, tag, rows):
    cfg = load_config(os.path.join(CODE, "configs", "v2x_los.yaml"))
    for seed in SEEDS:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.p0 = overrides.get("p0", DEFAULTS["p0"])
        env.p.c_min = overrides.get("c_min", DEFAULTS["c_min"])
        env.p.P_max = overrides.get("P_max", DEFAULTS["P_max"])
        if "B_hz" in overrides:
            env.p.B_hz = overrides["B_hz"]
            env.channel.bw_hz = overrides["B_hz"]
            env.channel.noise_w = env.channel.n0_w_per_hz * overrides["B_hz"]
        if "noise_mult" in overrides:
            env.channel.n0_w_per_hz = env.channel.n0_w_per_hz / overrides.get("noise_base", 1.0)
            base_n0 = 10 ** ((-174 + 7 - 30) / 10.0)   # −174 dBm/Hz + 7 dB NF
            env.channel.n0_w_per_hz = base_n0 * overrides["noise_mult"]
            env.channel.noise_w = env.channel.n0_w_per_hz * env.channel.bw_hz
        params = env.p
        for ep in range(EPISODES):
            env.reset(K=8, speed_kmh=50.0)
            for t in range(STEPS):
                g = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                for scheme in SCHEMES:
                    if scheme == "Even":
                        continue        # 扫描不含 Even（奖励基准无信息量）
                    sol = solve_scheme(params, g, scheme)
                    if sol is None:
                        rows.append({"sweep": tag[0], "value": tag[1], "seed": seed,
                                     "scheme": scheme, "sum_c": "", "c_min_ok": "",
                                     "share": "", "rho_uniq": "", "bind_frac": ""})
                        continue
                    rho = np.asarray(sol["rho"])
                    c = np.asarray(sol["c"])
                    rows.append({"sweep": tag[0], "value": tag[1], "seed": seed,
                                 "scheme": scheme, "sum_c": float(sol["sum_c"]),
                                 "c_min_ok": bool(sol["c_min_ok"]),
                                 "share": sol["p_comp"] / params.P_max,
                                 "rho_uniq": len(np.unique(np.round(rho, 2))),
                                 "bind_frac": float(np.mean(c <= 1.05 * params.c_min))})
                env.step(np.zeros(env.act_dim))


def summarize(rows, sweep, fname):
    pts = sorted({float(r["value"]) for r in rows if r["sweep"] == sweep})
    schemes = [s for s in SCHEMES if s != "Even"]
    with open(os.path.join(OUT, fname), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["value"] + [f"{s}|mean_mbps" for s in schemes]
                   + [f"{s}|seed_std" for s in schemes] + [f"{s}|infeas" for s in schemes])
        for v in pts:
            line = [v]
            stds, infs = [], []
            for s in schemes:
                ss = [float(r["sum_c"]) for r in rows
                      if r["sweep"] == sweep and abs(float(r["value"]) - v) < 1e-12
                      and r["scheme"] == s and r["sum_c"] != ""]
                seed_means = [np.mean([float(r["sum_c"]) for r in rows
                                       if r["sweep"] == sweep and abs(float(r["value"]) - v) < 1e-12
                                       and r["scheme"] == s and r["seed"] == sd
                                       and r["sum_c"] != ""]) for sd in SEEDS]
                seed_means = [x for x in seed_means if len(x) > 0] if all(
                    hasattr(x, '__len__') for x in seed_means) else seed_means
                # fix: seed_means elements are floats (np.mean of list) or nan
                sm = []
                for sd in SEEDS:
                    vals = [float(r["sum_c"]) for r in rows
                            if r["sweep"] == sweep and abs(float(r["value"]) - v) < 1e-12
                            and r["scheme"] == s and r["seed"] == sd and r["sum_c"] != ""]
                    if vals:
                        sm.append(np.mean(vals))
                line.append(f"{np.mean(ss)/1e6:.1f}" if ss else "nan")
                stds.append(f"{np.std(sm, ddof=1)/1e6:.1f}" if len(sm) > 1 else "nan")
                infs.append(sum(1 for r in rows
                                if r["sweep"] == sweep and abs(float(r["value"]) - v) < 1e-12
                                and r["scheme"] == s and r["sum_c"] == ""))
            w.writerow(line + stds + infs)
    print(f"[sweep] {sweep} → {fname}")


def main() -> int:
    rows = []
    for name, spec in SWEEPS.items():
        for v in spec["values"]:
            print(f"[sweep] {name} = {v}", flush=True)
            run_point({spec["attr"]: v}, (name, v), rows)
        summarize(rows, name, f"sweep_{name}.csv")
    for v in BW_VALUES:
        print(f"[sweep] bandwidth = {v} MHz", flush=True)
        run_point({"B_hz": v * 1e6}, ("bandwidth", v), rows)
    summarize(rows, "bandwidth", "sweep_bandwidth.csv")
    for v in NOISE_VALUES:
        print(f"[sweep] noise = {v}x", flush=True)
        run_point({"noise_mult": v}, ("noise", v), rows)
    summarize(rows, "noise", "sweep_noise.csv")
    with open(os.path.join(OUT, "sweep_steps.csv"), "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("[sweep] all done →", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
