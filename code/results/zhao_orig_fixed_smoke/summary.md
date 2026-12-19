# Zhao 原设置 · 修复后实现重跑 —— 自动汇总

- 生成时间：2026-12-19T10:24:27
- 设置：K=4，M=8，Pmax=30 dBm=1 W，B=10 MHz，PL=128.1+37.6log10(d_km)，shadow σ=4 dB，d~U(50,500) m，静态 block fading；N0=−174 dBm/Hz、NF=7 dB
- 修复后编码：decode logit clip ±8；RSMA+ 24 点 p_c 网格（含 0/1 端点）；SDMA/NOMA/NonSem 同一 `_encode_solver_action`；repair_cmin=True
- 协议：seeds 2000–2003 × 4 episode × 30 step = 480 步/方案；标量主表 = env 实际 rollout（解码后）；规划值见 scalar_planning_summary.csv

## 1. 标量 MRT 五线（env rollout，均值 ± seed std，n=4；×10⁷ bps）

| 排名 | 策略 | Σc (×10⁷ bps) | Σc (bps) | c_min_ok | reward | p_comp share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | PSCom-RSMA+ | 52.4058 ± 1.1548 | 524058047.1 | 1.0000 | +3.9779 | 6.20% |
| 2 | PSCom-RSMA(0.2) | 35.4430 ± 0.4216 | 354430454.3 | 1.0000 | +2.3760 | 6.20% |
| 3 | PSCom-NOMA | 32.5954 ± 1.7054 | 325954080.5 | 1.0000 | +2.0886 | 3.50% |
| 4 | PSCom-SDMA | 29.4887 ± 0.2339 | 294887012.7 | 1.0000 | +1.8094 | 6.20% |
| 5 | Non-semantic-RSMA | 9.8766 ± 0.1385 | 98765843.2 | 1.0000 | -0.0594 | 0.00% |

**规划值（未编码）→ env 实现保留率**

| 策略 | 规划均值 (×10⁷) | 实现均值 (×10⁷) | 保留率 mean | min | max |
|---|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 52.4583 | 52.4058 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-RSMA(0.2) | 35.4787 | 35.4430 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-SDMA | 29.5184 | 29.4887 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-NOMA | 32.7354 | 32.5954 | 0.99550 | 0.9942 | 0.9966 |
| Non-semantic-RSMA | 9.8766 | 9.8766 | 1.00000 | 1.0000 | 1.0000 |

## 2. W-opt（4×300，同 h / 各方案自己的 ρ / 同 P_tx）与真-h MRT-realized

| 方案 | 标量 MRT (Mbps) | 真-h MRT-realized (Mbps) | W-opt (Mbps) | W-opt/MRT-realized | W-opt/标量种子std (Mbps) | feasible | c_min_ok | repair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 522.09 | 346.99 | 1220.79 ± 36.81 | 3.518× | 2.338× | 1.000 | 1.000 | 0 |
| PSCom-SDMA | 296.93 | 282.20 | 1193.49 ± 66.40 | 4.229× | 4.019× | 1.000 | 1.000 | 0 |
| PSCom-NOMA | 337.77 | 236.68 | 314.68 ± 5.66 | 1.330× | 0.932× | 1.000 | 1.000 | 0 |

**方案间对比（480 步配对）**

| 对比 | W-opt 均值比 | W-opt 差% | W-opt a>b 步数 | 标量比 | MRT-realized 比 |
|---|---:|---:|---:|---:|---:|
| rsma_wopt_plus vs sdma_wopt | 1.023× | +2.3% | 4/6 | 1.758× | 1.230× |
| rsma_wopt_plus vs noma_wopt | 3.879× | +287.9% | 6/6 | 1.546× | 1.466× |
| noma_wopt vs sdma_wopt | 0.264× | -73.6% | 0/6 | 1.138× | 0.839× |

**排名**

- scalar_mrt: PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA
- mrt_realized: PSCom-RSMA+ > PSCom-SDMA > PSCom-NOMA
- wopt: PSCom-RSMA+ > PSCom-SDMA > PSCom-NOMA

