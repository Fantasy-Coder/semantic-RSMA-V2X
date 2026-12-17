"""
  diag_constraints.py —— user_ok 四条约束分解诊断
---------------------------------------------------------------------
  user_ok = (sat≥1−ε) & delay_ok & rel_ok & rate_ok 四条硬约束的与：
      ① sat_ok    : owed ≥ N（送达满额）
      ② delay_ok  : delay_ms ≤ deadline (20 ms)
      ③ rel_ok    : success_prob ≥ stop_prob (0.90)
      ④ rate_ok   : rate_sem ≥ min_rate
  （fidelity 不进 user_ok，只进 S-SE 分子——留参考列）
  本脚本对给定 (K, N0, κ) 打印各方法四条分量通过率，定位"κ 压缩
  救吞吐但杀达标"现象的具体卡点。

  运行：python scripts/diag_constraints.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import EvenPolicy, RSMAV2XEnv, load_config

CASES = [  # (K, N0, κ)——聚焦 K=12 OMA 反常现象 + 对照组
    (12, 8, 1.0), (12, 8, 0.35),
    (12, 30, 1.0), (12, 30, 0.35),
    (8, 30, 1.0), (8, 30, 0.35),
]


def main() -> None:
    cfg = load_config()
    print(f"约束阈值: stop_prob={cfg['resource']['stop_prob']}, "
          f"deadline={cfg['resource']['deadline_ms']}ms, "
          f"min_rate={cfg['resource'].get('min_rate_bps_hz', 0.6)}")
    for K, n0, km in CASES:
        N = n0 * (1.0 + 0.8 * (K - 1) / K)
        env = RSMAV2XEnv(cfg, seed=0)
        env.reset(K, speed_kmh=50, override={"num_units": N})
        env.freeze(True)
        a = EvenPolicy(kappa_mid=km).act(env._obs(), env)
        print(f"\n=== K={K} N0={n0} (N={N:.1f}) κ={km} ===")
        print(f"{'method':10s} {'sat_ok':>7s} {'delay':>7s} {'rel':>7s} "
              f"{'rate':>7s} {'uok':>6s} | {'sat_min':>7s} {'dly_max':>7s} "
              f"{'psuc_min':>8s} {'rate_min':>8s} {'fid_min':>7s} {'owed_min':>8s}")
        for method in RSMAV2XEnv.ALL_METHODS:
            info = env.evaluate(a, method=method)
            sat = np.clip(np.asarray(info.owed_units) / max(env.num_units, 1e-9), 0, 1)
            sat_ok = float((sat >= 1.0 - 1e-6).mean())
            dly = float((np.asarray(info.delay_ms) <= 20.0 + 1e-6).mean())
            rel = float((np.asarray(info.success_prob) >= env.stop_prob).mean())
            rat = float((np.asarray(info.rate_sem) >= env.min_rate - 1e-9).mean())
            uok = float(np.asarray(info.user_ok, dtype=bool).mean())
            print(f"{method:10s} {sat_ok:7.2f} {dly:7.2f} {rel:7.2f} {rat:7.2f} "
                  f"{uok:6.2f} | {sat.min():7.3f} {np.max(info.delay_ms):7.1f} "
                  f"{np.min(info.success_prob):8.3f} {np.min(info.rate_sem):8.3f} "
                  f"{np.min(info.fidelity):7.3f} {np.min(info.owed_units):8.2f}")


if __name__ == "__main__":
    main()
