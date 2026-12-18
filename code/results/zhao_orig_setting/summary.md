# Zhao 原设置复现 —— 结果 summary（自动生成）

- 生成时间：2026-12-18 22:54:58
- 设置：K=4，M=8，Pmax=30 dBm=1 W，B=10 MHz，PL=128.1+37.6·log10(d_km)，shadow σ=4 dB，d~U(50,500) m，静态 block fading
- 噪声：N0=−174 dBm/Hz、NF=7 dB；B=10 MHz 时 N0B=1.995e-13 W
- 协议：seeds=[2000, 2001, 2002, 2003]，4 episode/seed，30 step/episode，repair_cmin=True；每点 480 step/策略。
- 线：PSCom-RSMA+, PSCom-RSMA(0.2), PSCom-SDMA, PSCom-NOMA, Non-semantic-RSMA（DDPG-24k 省略：无可用的 K=4 zero-shot 权重：全部 DDPG ckpt 的 obs_dim=27/act_dim=17 或 25（K=8 训练），K=4 需 obs_dim=15/act_dim=9；且信道/γ0 分布已变。）

## 0. 默认点跨扫描一致性

`default_consistency.json`: status = **PASS**，max_abs_diff = 0.000e+00

## 1. 默认点排序（取 `p0` 扫描的默认点；4 扫描默认点应一致）

| 排名 | 策略 | Σc (bps) | Σc (×10⁷) | c_min_ok | reward |
|---:|---|---:|---:|---:|---:|
| 1 | PSCom-RSMA+ | 359705309.917 | 35.9705 | 1.0000 | +2.4344 |
| 2 | PSCom-RSMA(0.2) | 309885463.218 | 30.9885 | 1.0000 | +1.9596 |
| 3 | PSCom-SDMA | 258073027.822 | 25.8073 | 1.0000 | +1.4653 |
| 4 | PSCom-NOMA | 250253208.367 | 25.0253 | 1.0000 | +1.3789 |
| 5 | Non-semantic-RSMA | 98479964.951 | 9.8480 | 1.0000 | -0.0596 |

## 2. 扫描 `p0`（单位 W）

**Σc（×10⁷ bps，均值 ± seed std，n=4）**

| p0 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 36.0268 ± 0.3905 | 31.0230 ± 0.2379 | 25.8266 ± 0.1185 | 27.3170 ± 1.0605 | 9.8480 ± 0.0941 |
| 0.002 | 36.0132 ± 0.3937 | 31.0147 ± 0.2400 | 25.8219 ± 0.1197 | 27.2581 ± 1.0603 | 9.8480 ± 0.0941 |
| 0.005 | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 0.01 | 35.8929 ± 0.4211 | 30.9409 ± 0.2586 | 25.7806 ± 0.1293 | 24.8600 ± 0.9780 | 9.8480 ± 0.0941 |
| 0.02 | 35.7077 ± 0.4612 | 30.8267 ± 0.2863 | 25.7163 ± 0.1438 | 24.1513 ± 0.9617 | 9.8480 ± 0.0941 |
| 0.05 | 34.6751 ± 0.6423 | 30.1750 ± 0.4200 | 25.3436 ± 0.2165 | 23.1135 ± 0.9576 | 9.8480 ± 0.0941 |

**每点排序（Σc 降序）**

| p0 | 排序（Σc 降序） |
|---:|---|
| 0.001 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.002 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.005 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 0.01 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 0.02 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 0.05 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |

## 3. 扫描 `pmax`（单位 W）

**Σc（×10⁷ bps，均值 ± seed std，n=4）**

| pmax | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.01（10 dBm） | 0.0334 ± 0.0268 | 0.0334 ± 0.0268 | 0.1468 ± 0.1160 | 0.0024 ± 0.0012 | 5.2415 ± 0.1317 |
| 0.03162（15 dBm） | 7.7708 ± 0.2464 | 7.3129 ± 0.0826 | 6.8668 ± 0.1782 | 2.9637 ± 0.3454 | 6.9109 ± 0.1539 |
| 0.1（20 dBm） | 26.0841 ± 0.6632 | 24.1336 ± 0.5439 | 21.5008 ± 0.3669 | 12.9834 ± 0.8178 | 8.3793 ± 0.2316 |
| 0.3162（25 dBm） | 33.4843 ± 0.7768 | 29.3977 ± 0.5330 | 24.8866 ± 0.2828 | 19.0839 ± 0.9299 | 9.3506 ± 0.1843 |
| 1（30 dBm） | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 3.162（35 dBm） | 36.8883 ± 0.1573 | 31.5378 ± 0.0902 | 26.1108 ± 0.0440 | 33.0697 ± 1.0715 | 10.0528 ± 0.0366 |
| 10（40 dBm） | 37.2044 ± 0.0537 | 31.7200 ± 0.0300 | 26.2096 ± 0.0145 | 38.9405 ± 1.0751 | 10.1256 ± 0.0125 |

**每点排序（Σc 降序）**

| pmax | 排序（Σc 降序） |
|---:|---|
| 0.01 | Non-semantic-RSMA > PSCom-SDMA > PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA |
| 0.03162 | PSCom-RSMA+ > PSCom-RSMA(0.2) > Non-semantic-RSMA > PSCom-SDMA > PSCom-NOMA |
| 0.1 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 0.3162 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 1 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 3.162 | PSCom-RSMA+ > PSCom-NOMA > PSCom-RSMA(0.2) > PSCom-SDMA > Non-semantic-RSMA |
| 10 | PSCom-NOMA > PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > Non-semantic-RSMA |

## 4. 扫描 `bandwidth`（单位 MHz）

**Σc（×10⁷ bps，均值 ± seed std，n=4）**

| bandwidth | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 5 | 18.3052 ± 0.1199 | 15.6872 ± 0.0703 | 13.0107 ± 0.0345 | 14.7138 ± 0.5143 | 4.9972 ± 0.0272 |
| 10 | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 20 | 69.7879 ± 1.2190 | 60.6300 ± 0.7891 | 50.8490 ± 0.4046 | 43.7494 ± 1.9277 | 19.1927 ± 0.2945 |
| 40 | 132.8821 ± 3.1904 | 116.8895 ± 2.2097 | 99.1270 ± 1.1801 | 73.7985 ± 3.6877 | 36.7811 ± 0.8051 |

**每点排序（Σc 降序）**

| bandwidth | 排序（Σc 降序） |
|---:|---|
| 5 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 10 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 20 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 40 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |

## 5. 扫描 `noise`（单位 x）

**Σc（×10⁷ bps，均值 ± seed std，n=4）**

| noise | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 36.6104 ± 0.2398 | 31.3744 ± 0.1405 | 26.0214 ± 0.0690 | 28.2375 ± 0.9861 | 9.9944 ± 0.0545 |
| 1 | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 2 | 34.8940 ± 0.6095 | 30.3150 ± 0.3945 | 25.4245 ± 0.2023 | 21.8327 ± 0.9639 | 9.5963 ± 0.1473 |
| 4 | 33.2205 ± 0.7976 | 29.2224 ± 0.5524 | 24.7818 ± 0.2950 | 18.7029 ± 0.9026 | 9.1953 ± 0.2013 |

**每点排序（Σc 降序）**

| noise | 排序（Σc 降序） |
|---:|---|
| 0.5 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 1 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 2 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |
| 4 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |

## 6. RSMA+（含 p_c=0 边界）每点 pc 选择

| scan | param_value | 选 pc=0 | pc=0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 回退 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p0 | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| p0 | 0.002 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| p0 | 0.005 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| p0 | 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| p0 | 0.02 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| p0 | 0.05 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| pmax | 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 480 |
| pmax | 0.03162 | 60 | 0 | 30 | 90 | 60 | 90 | 150 | 0 |
| pmax | 0.1 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| pmax | 0.3162 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| pmax | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| pmax | 3.162 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| pmax | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| bandwidth | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| bandwidth | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| bandwidth | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| bandwidth | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| noise | 0.5 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| noise | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| noise | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |
| noise | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 480 | 0 |

## 7. γ0 分布（1 W、独占全带宽口径）

| 对象 | n | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部用户 γ0 (dB) | 64 | 14.25 | 19.43 | 25.40 | 31.74 | 39.71 | 48.74 | 59.82 |
| 每 episode 最弱用户 γ0 (dB) | 16 | 14.25 | 16.17 | 20.51 | 23.25 | 26.46 | 32.77 | 34.55 |

线性 γ0：用户 min=26.6, mean=3.25e+04, max=9.59e+05；每 episode 最小 γ0 的线性均值=485。

## 8. 默认点 p_c 规划剖面 & 宽 p_c 诊断

- 规划剖面（16 个 episode，`solve_coord` 未编码值）：最优 pc 均值 50.6649×10⁷；pc=0 时 29.4770×10⁷；pc=0.5 时 41.0821×10⁷；pc=0.9 时 48.8555×10⁷；pc=1.0 时 30.9582×10⁷。
- 最优 pc（剖面网格）直方图：{'0.00': 0, '0.05': 0, '0.10': 0, '0.20': 0, '0.30': 0, '0.40': 0, '0.50': 0, '0.60': 0, '0.70': 0, '0.80': 1, '0.90': 4, '0.95': 8, '0.99': 3, '1.00': 0}
- 宽 pc 诊断线（pc∈{0,.05,…,95} 且选中后 pin env 映射，zero-shot 无 repair 差异）：Σc=438120847.0（43.8121×10⁷），c_min_ok=1.0000；pc 选择直方图：{'0.85': 60, '0.9': 90, '0.95': 330}
  - 对比：同一默认点主 RSMA+（pc≤0.5）=359705309.9。

