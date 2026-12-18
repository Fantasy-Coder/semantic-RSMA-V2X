# Zhao 原设置复现 —— 结果 summary（自动生成）

- 生成时间：2026-12-18 22:51:30
- 设置：K=4，M=8，Pmax=30 dBm=1 W，B=10 MHz，PL=128.1+37.6·log10(d_km)，shadow σ=4 dB，d~U(50,500) m，静态 block fading
- 噪声：N0=−174 dBm/Hz、NF=7 dB；B=10 MHz 时 N0B=1.995e-13 W
- 协议：seeds=[2000]，1 episode/seed，30 step/episode，repair_cmin=True；每点 30 step/策略。
- 线：PSCom-RSMA+, PSCom-RSMA(0.2), PSCom-SDMA, PSCom-NOMA, Non-semantic-RSMA（DDPG-24k 省略：无可用的 K=4 zero-shot 权重：全部 DDPG ckpt 的 obs_dim=27/act_dim=17 或 25（K=8 训练），K=4 需 obs_dim=15/act_dim=9；且信道/γ0 分布已变。）

## 0. 默认点跨扫描一致性

`default_consistency.json`: status = **SKIP**，max_abs_diff = nan

## 1. 默认点排序（取 `p0` 扫描的默认点；4 扫描默认点应一致）

| 排名 | 策略 | Σc (bps) | Σc (×10⁷) | c_min_ok | reward |
|---:|---|---:|---:|---:|---:|
| 1 | PSCom-RSMA+ | 366411417.310 | 36.6411 | 1.0000 | +2.4499 |
| 2 | PSCom-RSMA(0.2) | 313864349.157 | 31.3864 | 1.0000 | +1.9552 |
| 3 | PSCom-NOMA | 273030938.855 | 27.3031 | 1.0000 | +1.5707 |
| 4 | PSCom-SDMA | 259956524.174 | 25.9957 | 1.0000 | +1.4476 |
| 5 | Non-semantic-RSMA | 100019159.714 | 10.0019 | 1.0000 | -0.0583 |

## 2. 扫描 `p0`（单位 W）

**Σc（×10⁷ bps，均值 ± seed std，n=1）**

| p0 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 36.6736 ± nan | 31.4057 ± nan | 26.0076 ± nan | 29.7853 ± nan | 10.0019 ± nan |
| 0.002 | 36.6658 ± nan | 31.4010 ± nan | 26.0047 ± nan | 29.7261 ± nan | 10.0019 ± nan |
| 0.005 | 36.6411 ± nan | 31.3864 ± nan | 25.9957 ± nan | 27.3031 ± nan | 10.0019 ± nan |
| 0.01 | 36.5959 ± nan | 31.3596 ± nan | 25.9790 ± nan | 27.1368 ± nan | 10.0019 ± nan |
| 0.02 | 36.4858 ± nan | 31.2942 ± nan | 25.9382 ± nan | 26.3906 ± nan | 10.0019 ± nan |
| 0.05 | 35.8171 ± nan | 30.8924 ± nan | 25.6868 ± nan | 25.3453 ± nan | 10.0019 ± nan |

**每点排序（Σc 降序）**

| p0 | 排序（Σc 降序） |
|---:|---|
| 0.001 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.002 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.005 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.01 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.02 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-NOMA > PSCom-SDMA > Non-semantic-RSMA |
| 0.05 | PSCom-RSMA+ > PSCom-RSMA(0.2) > PSCom-SDMA > PSCom-NOMA > Non-semantic-RSMA |

## 6. RSMA+（含 p_c=0 边界）每点 pc 选择

| scan | param_value | 选 pc=0 | pc=0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 回退 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p0 | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |
| p0 | 0.002 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |
| p0 | 0.005 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |
| p0 | 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |
| p0 | 0.02 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |
| p0 | 0.05 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 |

## 7. γ0 分布（1 W、独占全带宽口径）

| 对象 | n | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部用户 γ0 (dB) | 4 | 25.64 | 25.78 | 26.35 | 27.53 | 33.57 | 45.78 | 48.84 |
| 每 episode 最弱用户 γ0 (dB) | 1 | 25.64 | 25.64 | 25.64 | 25.64 | 25.64 | 25.64 | 25.64 |

线性 γ0：用户 min=367, mean=1.95e+04, max=7.66e+04；每 episode 最小 γ0 的线性均值=367。

## 8. 默认点 p_c 规划剖面 & 宽 p_c 诊断

- 规划剖面（1 个 episode，`solve_coord` 未编码值）：最优 pc 均值 52.2094×10⁷；pc=0 时 29.6929×10⁷；pc=0.5 时 41.8507×10⁷；pc=0.9 时 50.9441×10⁷；pc=1.0 时 33.7769×10⁷。
- 最优 pc（剖面网格）直方图：{'0.00': 0, '0.05': 0, '0.10': 0, '0.20': 0, '0.30': 0, '0.40': 0, '0.50': 0, '0.60': 0, '0.70': 0, '0.80': 0, '0.90': 0, '0.95': 1, '0.99': 0, '1.00': 0}

