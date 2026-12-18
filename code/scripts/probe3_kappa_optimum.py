# -*- coding: utf-8 -*-
"""
probe3_kappa_optimum.py —— 只读探针：κ 的最优解到底在边界还是内点？

目的（不改任何 src 代码，只调用现有 env.evaluate）：
  对每个信噪比档位，沿 κ 做一维扫描，回答两个问题：

  Q1  当前语义模型下，"压缩比 κ"的最优解在不在边界？
      · 当前模型 ρ_eff = ρ_snr(γ)·κ^{γ_hi·σ((γ−12)/6)}
        —— 压缩只做**乘法衰减**，不改变保真度的天花板；
        吞吐侧则近似 ∝ 1/κ（包越小、同样带宽送得越多）。
      · 若 fid 随 κ 单调升、吞吐随 κ 单调降，则乘积的最优解只能落在
        κ=κ_min 或 κ=κ_max（bang-bang）。这时"每拍都在连续域里选 κ"
        本质是在逼近一个只随 SNR 切换的角点，27 维连续动作没有意义。

  Q2  若按文献给保真度加一个"随压缩程度下沉的天花板"（Liu & Clerckx
      TCOM 2026 式(3) 的 A_{k,2} 随 K 变化；K 是每词符号数，与压缩比
      单调对应），最优解会不会移到内点？移动方向是否随 γ 改变？

  天花板形式（本文假设，非实测数据）：
        A2(κ) = A_min + (1−A_min)·((κ−κ_min)/(1−κ_min))^η,  A2(1)=1
      于是归一化因子 A2n(κ) = A2(κ)/A2(1) = A2(κ)，κ=1 时与原模型完全一致，
      所以"加不加天花板"只影响 κ<1 的那一段，可比性干净。

输出：results/<tag>/probe3.csv + 控制台表格。

用法：
    python scripts/probe3_kappa_optimum.py --K 8 --speed 50 --seeds 3
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src import RSMAV2XEnv, build_cfg_from_args, get_parser, results_dir  # noqa: E402


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def build_action(env, kappa: float, rho: float, g: float) -> np.ndarray:
    """把 (κ 全用户统一, ρ, g) 拼成一条合法动作（β、w 取均分）。"""
    a = np.zeros(env.act_dim, dtype=float)
    t = (kappa - env.kappa_min) / (env.kappa_max - env.kappa_min)
    a[0] = _logit((rho - 0.05) / (0.90 - 0.05))       # ρ ∈ [0.05,0.90]
    a[1] = _logit(t)                                  # κ 公共均值
    # a[1+1 : 1+K] 偏差维保持 0 ⇒ 全体用户 κ 相同
    a[env.g_index] = _logit((g - env.g_min) / max(env.g_max - env.g_min, 1e-9))   # g ∈ [g_min,g_max]
    return a


def ceiling(kappa: float, kappa_min: float, a_min: float, eta: float) -> float:
    t = (kappa - kappa_min) / (1.0 - kappa_min)
    return a_min + (1.0 - a_min) * (t ** eta)


def main() -> int:
    ap = get_parser("probe3: κ 一维最优解结构（只读）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=3, help="种子个数（2000+i）")
    ap.add_argument("--rho", type=float, default=0.6)
    ap.add_argument("--g", type=float, default=0.65)
    ap.add_argument("--a-min", type=float, default=0.70,
                    help="κ=κ_min 时的保真度天花板（κ=1 恒为 1.0）")
    ap.add_argument("--eta", type=float, default=1.0, help="天花板随 κ 回升的指数")
    ap.add_argument("--tag", default="probe3_kappa")
    args = ap.parse_args()

    base_cfg = build_cfg_from_args(args)
    nf0 = float(base_cfg.get("scenario", {}).get("noise_figure_db", 7.0))

    kappas = np.round(np.arange(0.25, 1.0 + 1e-9, 0.05), 3)
    nf_list = [nf0 - 6.0, nf0, nf0 + 6.0]   # nf 越大 ⇒ SNR 越差

    rows = []
    for nf in nf_list:
        for kappa in kappas:
            acc = {k: [] for k in ("fid", "sse", "uok", "delay", "pcomp", "bw")}
            for i in range(args.seeds):
                cfg = dict(base_cfg)
                cfg["scenario"] = dict(base_cfg.get("scenario", {}))
                cfg["scenario"]["noise_figure_db"] = nf
                cfg["rl"] = dict(base_cfg.get("rl", {}))
                cfg["rl"]["g_dim_mode"] = "last"     # 新口径：g 独占末维
                env = RSMAV2XEnv(cfg, seed=2000 + i)
                env.reset(num_users=args.K, speed_kmh=args.speed)
                a = build_action(env, float(kappa), args.rho, args.g)
                info = env.evaluate(a)
                acc["fid"].append(float(np.mean(info.fidelity)))
                acc["sse"].append(float(info.s_se_net))
                acc["uok"].append(float(info.ok_rate))
                acc["delay"].append(float(np.mean(info.delay_ms)))
                acc["pcomp"].append(float(np.mean(info.comp_power)))
                acc["bw"].append(float(np.sum(info.bandwidth)))
            fid = float(np.mean(acc["fid"]))
            sse = float(np.mean(acc["sse"]))
            ceil = ceiling(float(kappa), float(env.kappa_min), args.a_min, args.eta)
            rows.append(dict(
                noise_figure_db=nf, kappa=float(kappa),
                fid=fid, sse_net=sse, sse_ceiling=sse * ceil,
                ceiling=ceil, ok_rate=float(np.mean(acc["uok"])),
                delay_ms=float(np.mean(acc["delay"])),
                comp_power_w=float(np.mean(acc["pcomp"])),
                bw_sum=float(np.mean(acc["bw"])),
            ))

    p_dir = results_dir(base_cfg, args.tag)
    out_csv = os.path.join(p_dir, "probe3.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== κ 扫描（K=%d, v=%.0f km/h, rho=%.2f, g=%.2f, %d seed, "
          "天花板 A_min=%.2f/eta=%.2f）==="
          % (args.K, args.speed, args.rho, args.g, args.seeds,
             args.a_min, args.eta))
    for nf in nf_list:
        sub = [r for r in rows if abs(r["noise_figure_db"] - nf) < 1e-9]
        print("\n-- noise_figure_db=%.0f（相对基准 %+.0f dB）" % (nf, nf0 - nf))
        print("   κ     fid      s_se_net   sse×天花板   ceiling   uok    delay")
        for r in sub:
            print("  %.2f %9.4f %10.4f %12.4f   %7.4f   %.3f %6.2f" % (
                r["kappa"], r["fid"], r["sse_net"], r["sse_ceiling"],
                r["ceiling"], r["ok_rate"], r["delay_ms"]))
        best_old = max(sub, key=lambda r: r["sse_net"])
        best_new = max(sub, key=lambda r: r["sse_ceiling"])
        best_fid = max(sub, key=lambda r: r["fid"])
        print("  => argmax(s_se_net)      κ=%.2f" % best_old["kappa"])
        print("  => argmax(sse×天花板)    κ=%.2f" % best_new["kappa"])
        print("  => argmax(fid)           κ=%.2f（fid=%.4f）"
              % (best_fid["kappa"], best_fid["fid"]))
        corner = best_old["kappa"] in (float(kappas[0]), float(kappas[-1]))
        print("  => 现模型最优在角点?      %s" % ("是" if corner else "否"))
    print("\nsaved: %s" % out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
