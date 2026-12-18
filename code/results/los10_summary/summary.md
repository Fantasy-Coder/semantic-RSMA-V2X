# LOS 第十批汇总（auto）

## 主表（K=8, v=50, default point, 按 Σc 降序）

| # | 策略 | Σc (bps) | seed std | c_min_ok | reward | /Even | 来源 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | PSCom-RSMA+ | 3.7086e+08 | 4.823e+06 | 1.0000 | +3.9838 | 4.984× | results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行） |
| 2 | PSCom-NOMA | 3.6172e+08 | 8.405e+06 | 1.0000 | +3.8610 | 4.861× | results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行） |
| 3 | DDPG-24k | 2.5098e+08 | 9.964e+06 | 1.0000 | +2.3728 | 3.373× | results/zhao_ddpg_los_s{0..3}/eval_quick.csv（4 ckpt 聚合） |
| 4 | PSCom-RSMA(0.2) | 2.1759e+08 | 1.620e+04 | 1.0000 | +1.9241 | 2.924× | results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行） |
| 5 | PSCom-SDMA | 1.8262e+08 | 7.293e+03 | 1.0000 | +1.4541 | 2.454× | results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行） |
| 6 | Random | 1.3676e+08 | (step 2.93e+07) | 1.0000 | +0.8379 | 1.838× | results/zhao_bench_los_repair/bench.csv |
| 7 | Even | 7.4413e+07 | (step 1.36e+04) | 1.0000 | +0.0000 | 1.000× | results/zhao_bench_los_repair/bench.csv |
| 8 | Non-semantic-RSMA | 7.0872e+07 | 6.543e+03 | 1.0000 | -0.0476 | 0.952× | results/zhao_los_A/sweep_p0_summary.csv（p0=0.005 行） |

## DDPG 聚合（4 ckpt 的 eval_quick mean 再取均值±样本 std）

- **sum_c**: mean=2.5098e+08, std=9.964e+06, min=2.36664e+08, max=2.57937e+08, CV=3.97%
- **c_min_ok**: mean=1, std=0, min=1, max=1, CV=0.00%
- **reward**: mean=2.37283, std=0.1339, min=2.18044, max=2.46631, CV=5.64%
- **power**: mean=1, std=0, min=1, max=1, CV=0.00%

## DDPG vs 参照线

| 参照 | Σc (bps) | DDPG−参照 | DDPG/参照 | 相对 |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 3.7086e+08 | -1.199e+08 | 0.6768× | -32.32% |
| PSCom-NOMA | 3.6172e+08 | -1.107e+08 | 0.6939× | -30.61% |
| PSCom-RSMA(0.2) | 2.1759e+08 | +3.339e+07 | 1.1534× | +15.34% |
| PSCom-SDMA | 1.8262e+08 | +6.836e+07 | 1.3743× | +37.43% |
| Random | 1.3676e+08 | +1.142e+08 | 1.8352× | +83.52% |
| Even | 7.4413e+07 | +1.766e+08 | 3.3728× | +237.28% |
| Non-semantic-RSMA | 7.0872e+07 | +1.801e+08 | 3.5413× | +254.13% |
| Zhao-Ref | 6.4431e+07 | +1.865e+08 | 3.8953× | +289.53% |

## 对账

- bench repair vs norep byte-identical: **True** (sha256 a42671839b56cf8ed1ad30137411efa86c972995cdb41f6cf1e1a4adc18a0fbd)
- DDPG eval Even vs bench Even max_abs_diff: 0.000e+00
- self RSMA(0.2) vs bench Ref+ absdiff: 0.000e+00
- los_B_bandwidth_B10: available=True, max_abs_diff=0.0
- los_A_p0_0005: available=True, max_abs_diff=0.0
- los_A_pmax_1: available=True, max_abs_diff=0.0
- self_default_vs_A_p0_0005: available=True, max_abs_diff=0.0
- p_c-cap 诊断：RSMA+ pc≤0.88 Σc=3.542052e+08，pc 选择={'0.88': 480}（DDPG 的 p_c 上界 sigmoid(2.0)=0.8808）
