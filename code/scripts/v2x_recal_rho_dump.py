# -*- coding: utf-8 -*-
"""v2x_recal_rho_dump.py —— 重校准标量解的逐状态 ρ/p_c 导出（供 SCA 主表使用）。

重校准主表（zhao_v2x_recal_main.py）只保存了汇总统计，没有存逐用户 ρ 向量。
本脚本按同一环境/同一种子序列重算 480 个状态的标量解，把每个方案的 ρ、p_c、
Σc 存成 npz，供「重校准 SCA / W-opt 主表」使用。

只重算 3 个方案（SCA 主表对照用）：
  PSCom-RSMA+ (ref)  —— 用作 RSMA-SCA 的 ρ（与旧主表 RSMA+ 的用法一致）
  PSCom-SDMA          —— SDMA-SCA 的 ρ
  PSCom-NOMA-B        —— NOMA-SCA 的 ρ（重校准下的 NOMA 标量解）
可选 --with-alg1 时额外算 PSCom-RSMA (Alg.1)（主线）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from zhao_v2x_recal_main import solve_scheme  # noqa: E402

OUT = os.path.join(CODE, "results", "zhao_v2x_recal")
os.makedirs(OUT, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-alg1", action="store_true")
    ap.add_argument("--seeds", default="2000,2001,2002,2003")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    schemes = ["PSCom-RSMA+ (ref)", "PSCom-SDMA", "PSCom-NOMA-B"]
    if args.with_alg1:
        schemes = ["PSCom-RSMA (Alg.1)"] + schemes

    keymap = {
        "PSCom-RSMA (Alg.1)": "rsma_alg1",
        "PSCom-RSMA+ (ref)": "rsmaplus",
        "PSCom-SDMA": "sdma",
        "PSCom-NOMA-B": "noma_b",
    }

    cfg = load_config(os.path.join(CODE, "configs", "v2x_los.yaml"))
    params = ZhaoParams(p0=0.04, c_min=1e7)
    params.M = 4

    n = len(seeds) * 4 * 30
    rhos = {k: np.full((n, 8), np.nan) for k in keymap.values()}
    pcs = {k: np.full(n, np.nan) for k in keymap.values()}
    sums = {k: np.full(n, np.nan) for k in keymap.values()}

    i = 0
    t_start = time.time()
    for seed in seeds:
        env = ZhaoSemanticEnv(cfg, seed=seed)
        env.p.p0 = 0.04
        env.p.c_min = 1e7
        for ep in range(4):
            env.reset(K=8, speed_kmh=50.0)
            for t in range(30):
                g = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                for scheme in schemes:
                    sol = solve_scheme(params, g, scheme)
                    k = keymap[scheme]
                    if sol is not None:
                        rhos[k][i] = np.asarray(sol["rho"], dtype=float)
                        pc_val = sol.get("pc", np.nan)
                        try:
                            pcs[k][i] = float(pc_val)
                        except (TypeError, ValueError):
                            pcs[k][i] = np.nan
                        sums[k][i] = float(sol["sum_c"])
                env.step(np.zeros(env.act_dim))
                i += 1
                if i % 60 == 0:
                    print(f"[rho-dump] {i}/{n} ({time.time()-t_start:.0f}s)", flush=True)

    # 完整性检查：与 main_summary 的均值对齐
    print("\n=== 检查（与 main_summary 对照, Mbps）===")
    import csv
    with open(os.path.join(OUT, "main_summary.csv"), encoding="utf-8-sig") as f:
        summ = {r["scheme"]: r for r in csv.DictReader(f)}
    for scheme in schemes:
        k = keymap[scheme]
        mean = np.nanmean(sums[k]) / 1e6
        ref = float(summ[scheme]["mean_mmbps"]) if "mean_mmbps" in summ[scheme] else float(summ[scheme]["mean_mbps"])
        print(f"  {scheme:<22} dump={mean:7.2f}  main_summary={ref:7.2f}  "
              f"diff={mean-ref:+.3f}  nan={int(np.isnan(sums[k]).sum())}")

    np.savez_compressed(
        os.path.join(OUT, "rho_profiles.npz"),
        **{f"rho_{k}": v for k, v in rhos.items()},
        **{f"pc_{k}": v for k, v in pcs.items()},
        **{f"sum_{k}": v for k, v in sums.items()},
    )
    print(f"\n[rho-dump] saved → {OUT}/rho_profiles.npz  ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
