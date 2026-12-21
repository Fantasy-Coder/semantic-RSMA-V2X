# -*- coding: utf-8 -*-
"""_inspect_state.py —— 临时检查脚本（跑完即删）。"""
import csv
import json
import os

import numpy as np

V2 = r"E:\Graduation_project\mid-term-v2"

# v1 rows.csv 的 mean_g0 与 η 分布
rows = list(csv.DictReader(open(os.path.join(V2, "code/results/exp_phase_alg3_rho/rows.csv"),
                                encoding="utf-8-sig")))
print("rows:", len(rows))
print("cols sample:", rows[0].keys())
for arm in [(4, 8), (4, 4), (8, 8), (8, 4)]:
    g = [r for r in rows if int(r["K"]) == arm[0] and int(r["M"]) == arm[1]
         and round(float(r["eta_max"]), 2) == 0.6]
    g0 = [float(r["mean_g0"]) for r in g]
    print(f"arm {arm}: mean_g0 mean={np.mean(g0):.4g} dB={10*np.log10(np.mean(g0)):.2f} "
          f"feasR={np.mean([r['rsma_feas']=='True' for r in g]):.2f} "
          f"feasS={np.mean([r['sdma_feas']=='True' for r in g]):.2f} "
          f"feasNS={np.mean([r['nonsem_feas']=='True' for r in g]):.2f}")

print("\neta sweep check (v1):")
for arm in [(4, 8), (8, 4)]:
    for eta in [0.2, 0.4, 0.6, 0.8]:
        g = [r for r in rows if int(r["K"]) == arm[0] and int(r["M"]) == arm[1]
             and round(float(r["eta_max"]), 2) == eta]
        def m(col):
            v = [float(r[col]) for r in g if r[col] not in ("", "nan")]
            return np.mean(v) if v else float("nan")
        print(f"  {arm} eta={eta}: R={m('rsma_mbps'):.0f} S={m('sdma_mbps'):.0f} "
              f"NS={m('nonsem_mbps'):.0f} feasR={np.mean([r['rsma_feas']=='True' for r in g]):.2f} "
              f"feasS={np.mean([r['sdma_feas']=='True' for r in g]):.2f}")

# config noise
import yaml
cfg = yaml.safe_load(open(os.path.join(V2, "code/configs/v2x_los.yaml"), encoding="utf-8"))
sc = cfg["scenario"]
n0 = 10 ** ((sc["noise_psd_dbm_hz"] + sc["noise_figure_db"] - 30) / 10.0)
bw = sc["bandwidth_mhz"] * 1e6
noise_w = n0 * bw
print(f"\nnoise_psd={sc['noise_psd_dbm_hz']} dBm/Hz NF={sc['noise_figure_db']} dB bw={bw/1e6}MHz")
print(f"noise_total = {noise_w:.4e} W = {10*np.log10(noise_w*1000):.2f} dBm")

# pmax_dense summary overview
d = json.load(open(os.path.join(V2, "code/results/exp_pmax_dense/summary.json"), encoding="utf-8"))
print("\npmax_dense recs:", len(d["results"]), "keys:", list(d["results"][0].keys()))
r0 = d["results"][0]
print("sample:", {k: (v if not isinstance(v, list) else f"list[{len(v)}]") for k, v in r0.items()})

# check fig file mtimes etc
for f in sorted(os.listdir(os.path.join(V2, "paper", "figures"))):
    print("fig:", f)
