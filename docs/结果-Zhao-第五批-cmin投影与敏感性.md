# Zhao 口径第五批：c_min 可行性投影 + 敏感性（p0 / c_min）

> 2026-12-18 晚。新增 `ZhaoParams.repair_cmin`（默认关闭）与 `zhao_bench/zhao_train --repair-cmin`。

## 1. c_min 可行性投影（本文实现，非 Zhao 原文）

给定动作解码出的 `a_frac`、`ρ` 与当前信道：记 `a_lo,k = max(0, c_min·ρ_k − r_k^p)`。
若 `Σ a_lo ≤ r_0^c`，把 `a` 投影为 `a = a_lo + (r_0^c − Σa_lo)·a_frac`（Σa=r_0c 与 a_k≥0 仍成立，
且 c_k≥c_min 硬满足）；若 `Σa_lo > r_0^c` 则该拍无可行投影，保持原 `a`（由罚项处理）。
这是对式 (12e) 的**动作修复层**，不是新模型；记为 "repair"。

### K=8，4 seed × 4 episode，1/M 口径（有 repair）

| 策略 | Σc_k | c_min_ok | reward |
|---|---:|---:|---:|
| **DDPG-24k + repair（4 seed）** | **5.920e7 ± 1.91e6** | **0.994 ± 0.005** | **+1.314 ± 0.067** |
| Zhao-Ref+ | 5.702e7 | 1.000 | +1.237 |
| Random | 4.220e7 | 0.994 | +0.629 |
| Zhao-Ref（Alg1） | 2.631e7 | 0.919 | −0.075 |
| Even | 2.516e7 | 0.998 | −0.023 |

（对照：无 repair 的 DDPG-24k 为 5.669e7 / 0.880 / +1.070；Ref+ 0.815。）
→ repair 把 c_min 满足率 **0.880→0.994（DDPG）**、**0.815→1.000（Ref+）**，sum_c 基本不降（甚至略升）；
**repair 后的 DDPG-24k 均值 5.920e7 反超 Ref+ 5.702e7（103.8%）**。

## 2. p0 敏感性（repair 开；K=8，4 seed × 4 ep）

| p0 (W) | Ref+ Σc | Random Σc | Even Σc | Ref+ c_min_ok | Even c_min_ok |
|---:|---:|---:|---:|---:|---:|
| 0.002 | 5.794e7 | 4.279e7 | 2.537e7 | 1.000 | 1.000 |
| 0.005（默认） | 5.702e7 | 4.220e7 | 2.516e7 | 1.000 | 0.998 |
| 0.010 | 5.535e7 | 4.117e7 | 2.480e7 | 0.946 | 0.998 |
| 0.020 | 5.155e7 | 3.890e7 | 2.403e7 | 0.887 | 0.996 |

排序不变（Ref+ > Random > Even）；p0 越大（压缩越费功率）Σc 越低、c_min_ok 也越低；
p0 从 0.002→0.02，Ref+ 的 Σc 降 11%、c_min_ok 降 11pp —— 结论对 p0 稳健。

## 3. c_min 敏感性（repair 开；K=8，4 seed × 4 ep）

| c_min (bps) | Ref+ Σc | Random Σc | Even Σc | Ref+ c_min_ok | Random c_min_ok | Even c_min_ok |
|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 5.702e7 | 4.221e7 | 2.516e7 | 1.000 | 1.000 | 1.000 |
| 2e5（默认） | 5.702e7 | 4.220e7 | 2.516e7 | 1.000 | 0.994 | 0.998 |
| 4e5 | 5.702e7 | 4.220e7 | 2.516e7 | 0.927 | 0.904 | 0.742 |
| 8e5 | 5.534e7 | 4.219e7 | 2.516e7 | 0.617 | 0.652 | 0.450 |

- c_min ≤ 2e5 时 repair 后基本全满足；4e5 起 c_min_ok 开始掉（8e5 掉到 0.62）。
- Σc 在 c_min 1e5–4e5 基本不变（repair 只是重分配 a，总量接近），8e5 时 Ref+ 略降。
- 结论：默认 c_min=2e5 处于"约束开始咬住但还可满足"的合理区间。

## 4. 代码改动

- `src/zhao.py`: `ZhaoParams.repair_cmin: bool=False`；`solve_coord` 全候选不可行时返回 `None`（修 bug：c_min=8e5 时曾 `TypeError`）。
- `src/zhao_env.py::step`: repair 投影。
- `scripts/zhao_bench.py`: `--repair-cmin --p0 --cmin --rho-min --interference-legacy`。
- `scripts/zhao_train.py`: `--repair-cmin`。
- 结果：`results/zhao_bench_K8_M_repair`、`zhao_sens_p0_*`、`zhao_sens_cmin_*`、`zhao_ddpg_MR_s0..s3`。

## 5. 复现

```powershell
python scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --repair-cmin --tag zhao_bench_K8_M_repair
python scripts/zhao_train.py --K 8 --speed 50 --seed 0 --steps 24000 --repair-cmin --tag zhao_ddpg_MR_s0
python scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --repair-cmin --p0 0.01 --tag zhao_sens_p0_0.01
python scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --repair-cmin --cmin 400000 --tag zhao_sens_cmin_400000
```
