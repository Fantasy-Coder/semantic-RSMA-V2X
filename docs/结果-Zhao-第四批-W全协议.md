# Zhao 口径第四批：W 波束优化的全协议（480 步）对照

> `scripts/zhao_beam_full.py` → `results/zhao_beam_K8_full/`。
> 协议与 `zhao_bench.py` 完全一致：K=8、v=50 km/h、seed 2000–2003、每 seed 4 episode × 30 步 = 480 步；
> 逐 step 重放 `env.step`（480 步 γ0 与 bench 完全一致，max abs diff = 0）。
> 每步都重新做 W 优化（4 次 restart × 300 步 Adam，平均 0.579 s/步，共 284.6 s）。

## 1. 结果（480 步，同一 γ0、同一完整 h、同一 ρ）

| 方法 | Σc_k 均值 ± std (Mbps) | 中位 | 最小 | 最大 | 可行率 | c_min_ok |
|---|---:|---:|---:|---:|---:|---:|
| MRT-legacy（同 ρ，`rsma_rates` 标量式 + 闭式 a） | **97.06 ± 19.73** | 93.25 | 59.26 | 133.20 | 480/480 | 480/480 |
| **W-opt（同 ρ，自由功率分配）** | **373.44 ± 126.14** | 359.91 | 131.47 | 647.70 | 480/480 | 480/480 |

配对差（W-opt − MRT-legacy，逐 step）：
- **+276.38 ± 118.27 Mbps**，中位 +266.89，范围 +64.68 ～ +540.00；
- 相对增益 **+287.64% ± 117.78%**，中位 +300.32%，范围 +84.17% ～ +526.53%；**480/480 步提升**；
- W-opt 的平均公共功率占比 5.39%，平均功率 1.0 W；repair 0/480。
- 按 seed 的 W-opt 均值：2000 → 461.83、2001 → 336.48、2002 → 338.31、2003 → 357.13 Mbps。

## 2. 与上一批（16 样本）的关系

上一批 16 样本（4 seed × 4 个 episode 初态）：MRT 105.55 → W-opt 422.76（+310%）。
本批 480 步（含 episode 中后段信道）：MRT 97.06 → W-opt 373.44（+287.6%）。
结论一致：**W 优化把 Σc_k 提高约 3.8–4 倍，且逐 step 全部提升**（480/480）。

## 3. 口径脚注（必须写进论文）

- 本表 MRT-legacy 是**直接标量式** `rsma_rates` + 闭式 `optimal_a` 算的 97.06 Mbps；
  而 `zhao_bench_K8_M` 里 Zhao-Ref+ 的 57.02 Mbps 是**经 env 动作接口**（logits 截断 ±3、softmax 参数化、固定 ρ_c=0.2、ρ 坐标搜索）后的值。
  两者不可直接混比：W-opt 的 **+287.6% 是相对"同协议的直接标量 MRT 基线"**，不是相对 57.02 Mbps。
- W-opt 需要完整 CSI 向量 h（M=4 复向量 × K），是"完整信道 oracle"；DDPG 用标量 γ0 与 MRT 动作。
- W-opt 的解高度偏向强用户（平均公共功率 5.4%），弱用户私有速率被压到 c_min 边界 —— Σc_k 最大不等于逐用户公平。
- W-opt 仍是**独立模型级实验**，未接入 DRL 动作空间。

## 4. 文件

`results/zhao_beam_K8_full/{bench.csv(480行), summary.csv, paired_diff.csv, summary_by_seed.csv, budget_check.csv, channels.npz, README.md}`；
脚本 `scripts/zhao_beam_full.py`。
