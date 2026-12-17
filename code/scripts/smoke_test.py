"""
  smoke_test.py —— 冒烟测试：检查各模块接口与数值范围是否合理
---------------------------------------------------------------------
  不训练、不出图，只验证：
    · 环境能 reset / step；
    · 不同多址方式的 SINR、语义速率、S-SE 落在合理量级；
    · 语义模型曲线单调性正确（SNR↑ 保真度↑，κ↓ 压缩功耗↑）；
    · 基线策略都能产出合法动作。

  运行：python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import EvenPolicy, ModelBasedPolicy, RandomPolicy, RSMAV2XEnv, SNRGreedyPolicy, load_config


def main():
    cfg = load_config()
    print("=" * 70)
    print("0) 信道量级检查（K=5，单位功率 SNR）")
    env = RSMAV2XEnv(cfg, seed=0)
    for spd in (20, 50, 100):
        env.reset(5, speed_kmh=spd)
        g = env.channel.snr_linear(1.0)
        print(f"  speed={spd:3d} km/h  snr0_dB={np.round(10*np.log10(g), 1)}")

    print("=" * 70)
    print("1) 环境基本接口")
    for K in (3, 5, 8, 12):
        obs = env.reset(K, speed_kmh=50)
        a = np.zeros(env.act_dim)
        obs2, r, done, info = env.step(a)
        print(f"  K={K:2d} obs_dim={obs.shape[0]:3d} act_dim={env.act_dim:3d} "
              f"snr_dB={np.round(info.snr_db, 1)}")
        print(f"        sinr_dB={np.round(info.sinr_db, 1)}")
        print(f"        bit_rate={np.round(info.bit_rate, 2)} (bps/Hz)")
        print(f"        delivered={np.round(info.delivered_units, 2)} / {env.num_units}")
        print(f"        delay_ms={np.round(info.delay_ms, 2)} succ={np.round(info.success_prob, 4)}")
        print(f"        s_se={np.round(info.s_se, 2)} viol={info.violation:.3f} reward={info.reward:.3f}")

    print("=" * 70)
    print("2) 不同多址方式对比（同一信道、同一均匀动作，K=5）")
    env.reset(5, speed_kmh=50)
    env.freeze(True)
    for method in RSMAV2XEnv.ALL_METHODS:
        _, r, _, info = env.step(np.zeros(env.act_dim), method=method)
        print(f"  {method:10s} sse={info.s_se.mean():8.2f} viol={info.violation:.3f} "
              f"delay={info.delay_ms.mean():6.2f}ms succ={info.success_prob.mean():.3f} reward={r:8.2f}")
    env.freeze(False)

    print("=" * 70)
    print("3) 语义模型单调性检查")
    sem = env.sem
    snr = np.array([-5, 0, 5, 10, 20, 30])
    print("  fidelity(SNR_dB):", np.round(sem.fidelity(snr), 3))
    k = np.array([0.25, 0.5, 0.75, 1.0])
    print("  comp_power(kappa):", np.round(sem.compute_power(k), 4), "(应随 κ 增大而减小)")
    print("  payload_bits(kappa):", np.round(sem.payload_bits(k), 1))
    print("  enc_delay(kappa)ms:", np.round(sem.encoding_delay_s(k) * 1e3, 3))

    print("=" * 70)
    print("4) 基线策略输出合法性（K=5，冻结信道）")
    env.reset(5, speed_kmh=50)
    env.freeze(True)
    for pol in (RandomPolicy(0), EvenPolicy(), SNRGreedyPolicy(), ModelBasedPolicy(16, 8, 0)):
        a = pol.act(env._obs(), env)
        info = env.evaluate(a)
        print(f"  {pol.name:12s} |a|={np.linalg.norm(a):6.2f} p_pub={info.p_public:.3f} "
              f"kappa={np.round(info.kappa, 2)} sse={info.s_se.mean():7.3f} viol={info.violation:.2f}")

    print("=" * 70)
    print("5) 极端压缩比扫描（K=5，均匀功率/带宽，RSMA-Sem）")
    for kk in (0.26, 0.35, 0.5, 0.65, 0.8, 0.99):
        a = np.zeros(env.act_dim)
        a[1:1 + 5] = np.log(kk / (1 - kk))       # sigmoid 反解
        info = env.evaluate(a)
        print(f"  kappa={kk:.2f} sse={info.s_se_raw.mean():8.3f} viol={info.violation:.2f} "
              f"delay={info.delay_ms.mean():6.2f}ms p_comp={info.comp_power.sum():.3f}W")
    print("冒烟测试完成。")


if __name__ == "__main__":
    main()
