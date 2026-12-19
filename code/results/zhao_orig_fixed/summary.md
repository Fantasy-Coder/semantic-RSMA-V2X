# Zhao 原设置 · 修复后实现重跑 —— 自动汇总

- 生成时间：2026-12-19T10:28:10
- 设置：K=4，M=8，Pmax=30 dBm=1 W，B=10 MHz，PL=128.1+37.6log10(d_km)，shadow σ=4 dB，d~U(50,500) m，静态 block fading；N0=−174 dBm/Hz、NF=7 dB
- 修复后编码：decode logit clip ±8；RSMA+ 24 点 p_c 网格（含 0/1 端点）；SDMA/NOMA/NonSem 同一 `_encode_solver_action`；repair_cmin=True
- 协议：seeds 2000–2003 × 4 episode × 30 step = 480 步/方案；标量主表 = env 实际 rollout（解码后）；规划值见 scalar_planning_summary.csv

## 1. 标量 MRT 五线（env rollout，均值 ± seed std，n=4；×10⁷ bps）

| 排名 | 策略 | Σc (×10⁷ bps) | Σc (bps) | c_min_ok | reward | p_comp share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | PSCom-RSMA+ | 50.7509 ± 1.0889 | 507508753.1 | 1.0000 | +3.8360 | 6.20% |
| 2 | PSCom-RSMA(0.2) | 35.3582 ± 0.2824 | 353581654.7 | 1.0000 | +2.3769 | 6.20% |
| 3 | PSCom-NOMA | 30.8200 ± 1.2097 | 308200234.8 | 1.0000 | +1.9296 | 3.50% |
| 4 | PSCom-SDMA | 29.4474 ± 0.1410 | 294473588.1 | 1.0000 | +1.8130 | 6.20% |
| 5 | Non-semantic-RSMA | 9.8480 ± 0.0941 | 98479960.3 | 1.0000 | -0.0596 | 0.00% |

**规划值（未编码）→ env 实现保留率**

| 策略 | 规划均值 (×10⁷) | 实现均值 (×10⁷) | 保留率 mean | min | max |
|---|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 50.8017 | 50.7509 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-RSMA(0.2) | 35.3937 | 35.3582 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-SDMA | 29.4770 | 29.4474 | 0.99900 | 0.9990 | 0.9990 |
| PSCom-NOMA | 30.9582 | 30.8200 | 0.99535 | 0.9933 | 0.9966 |
| Non-semantic-RSMA | 9.8480 | 9.8480 | 1.00000 | 1.0000 | 1.0000 |

## 2. W-opt（4×300，同 h / 各方案自己的 ρ / 同 P_tx）与真-h MRT-realized

| 方案 | 标量 MRT (Mbps) | 真-h MRT-realized (Mbps) | W-opt (Mbps) | W-opt / MRT-realized | W-opt / 标量 | feasible | c_min_ok | repair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 508.02 | 364.37 ± 7.96 | 1286.62 ± 22.86 | 3.531× | 2.533× | 1.000 | 1.000 | 0 |
| PSCom-SDMA | 294.77 | 320.61 ± 4.29 | 1279.70 ± 26.13 | 3.991× | 4.341× | 1.000 | 1.000 | 0 |
| PSCom-NOMA | 309.58 | 224.26 ± 9.76 | 295.94 ± 10.42 | 1.320× | 0.956× | 1.000 | 1.000 | 0 |

**方案间对比（480 步配对）**

| 对比 | W-opt 均值比 | W-opt 差% | W-opt a>b 步数 | 标量比 | MRT-realized 比 |
|---|---:|---:|---:|---:|---:|
| rsma_wopt_plus vs sdma_wopt | 1.005× | +0.5% | 254/480 | 1.723× | 1.136× |
| rsma_wopt_plus vs noma_wopt | 4.348× | +334.8% | 480/480 | 1.641× | 1.625× |
| noma_wopt vs sdma_wopt | 0.231× | -76.9% | 0/480 | 1.050× | 0.699× |

**排名**

- scalar_mrt: PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA
- mrt_realized: PSCom-RSMA+ > PSCom-SDMA > PSCom-NOMA
- wopt: PSCom-RSMA+ > PSCom-SDMA > PSCom-NOMA

