# Zhao 口径第二批结果：1/M 干扰修正（MRT 独立瑞利）

> 2026-12-18 晚。改动：`src/zhao.py::rsma_rates` 的私有流/公共流干扰项由
> `p_i·γ0_k`（等增益最坏假设，等价信道全相关）改为 `p_i·γ0_k/M`（M=4）。
> 理由：MRT 波束 `w_i=√p_i h_i/‖h_i‖` 下 `|h_k^H w_i|² = p_i|h_k^H h_i|²/‖h_i‖²`，
> 独立瑞利 `h` 时 `E|h_k^H h_i|²/‖h_i‖² = 1`，而 `γ0_k = ‖h_k‖²/σ² = M/(PL·N0B)`，
> 按 γ0 归一后干扰应为 `p_i·γ0_k/M`（详见审计结论）。
> 开关：`ZhaoParams.interference_exact=True`（默认）；设 False 回到第一批的等增益版本。

## 1. 主表（K=8，4 seed × 4 episode = 480 步/策略）

| 策略 | Σc_k | c_min 满足率 | reward（相对 Even） | 功率 |
|---|---|---|---|---|
| **Zhao-Ref+**（ρ 坐标搜索 + 闭式 a） | **5.702e7** | 0.815 | **+1.062** | 1.000 |
| **DDPG（4 seed 均值±std）** | **5.245e7 ± 4.79e6** | **0.832 ± 0.049** | **+0.806 ± 0.166** | 1.000 |
| Random | 4.221e7 | 0.756 | +0.270 | 1.000 |
| Zhao-Ref（照抄 Algorithm 1） | 2.631e7 | 0.615 | −0.271 | 1.000 |
| Even | 2.516e7 | 0.629 | −0.640 | 1.000 |

DDPG 4 seed 的 Σc_k：4.763 / 4.916 / 5.743 / 5.559 ×10⁷；均值 = Ref+ 的 92.0%，比 Even 高 108.5%，
比 Random 高 24.3%；c_min 满足率 0.832（Even 0.629）。

## 2. K 扫描（4 seed × 4 episode，Zhao-Ref+ / Random / Even）

| K | Zhao-Ref+ | Random | Zhao-Ref(Alg1) | Even | c_min_ok(Ref+) |
|---|---|---|---|---|---|
| 4 | 6.236e7 | 4.922e7 | 2.848e7 | 2.894e7 | 1.000 |
| 8 | 5.702e7 | 4.221e7 | 2.631e7 | 2.516e7 | 0.815 |
| 12 | 6.099e7 | 4.551e7 | 2.866e7 | 2.724e7 | 0.677 |

- 排序在 K=4/8/12 上一致：**Ref+ > Random > Even ≈ 照抄的 Algorithm 1**；
- K 越大 c_min 越难满足（K=12 时 Ref+ 只有 0.677）；与"用户数增加→每用户可用功率/公共速率下降"一致。

## 3. 读数

1. **1/M 修正后排序不变、绝对量级约 ×2.3**：Ref+ 2.337e7→5.702e7、Even 1.074e7→2.516e7、DDPG 均值 2.273e7→5.245e7。
   说明第一批的定性结论不是由"等增益最坏假设"造成的。
2. DDPG 与 Ref+ 的相对位置：1/M 前 97.3%，1/M 后 92.0%——差距略拉大但仍同量级；
3. 照抄的 Algorithm 1 仍 ≈ Even（2.631e7 vs 2.516e7）：原因同第一批——W 固定 MRT 等功率后，
   算法 1 的压缩收益被计算功耗抵消（Zhao 原文的算法 1 是与其 §III-B 的 SCA 波束优化交替的）。
4. 下一步：补 W 波束优化（子代理进行中）→ 若成功，Zhao 的完整求解器才闭环；
   若失败，论文写"固定 MRT 等功率 W 的退化 + 坐标搜索参照解"。

## 4. 复现

```powershell
python scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --tag zhao_bench_K8_M
python scripts/zhao_train.py --K 8 --speed 50 --seed 0 --steps 12000 --tag zhao_ddpg_M_s0
```
（`zhao_train.py` 的 eval 用 4 seed × 4 episode；与 bench 同协议。）
