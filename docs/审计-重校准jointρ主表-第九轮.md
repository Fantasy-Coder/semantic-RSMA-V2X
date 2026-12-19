# 重校准 joint ρ 主表（第九轮）——multi-start（ρ → SCA）

> 2026-12-20 00:40。第八轮暴露「ρ 外生」不公平（SDMA 被 0.25 锁死、RSMA 的标量 ρ 也不是 SCA 最优），
> 且 Alg1↔SCA 交替是局部不动点。按「不能用局部最优当最优」重做：三个方案用**同一套多起点 ρ 搜索**。

## 一、协议（三方案完全一致）

- 标定：`ZhaoParams(p0=0.04, c_min=1e7)`，K=8、M=4、B=10 MHz、Pmax=1 W；480 状态同 h。
- 候选 ρ（每状态、每方案，9 个）：
  **该方案在该状态的标量解 ρ** + **uniform** {0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60}
- 每个候选 → SCA（同参数：max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200,
  solver_tol=1e-6；RSMA 的 W0=MRT-realized(ρ_c=0.5)，SDMA/NOMA 同旧实现）；
- 每状态取 **feasible 且 Σc 最大** 的候选。
- 数据：`results/zhao_recal_joint_rho/`（part_0..7.csv = 12960 候选级行；bench.csv = 480 状态最优；
  summary.json）脚本 `v2x_recal_joint_rho.py`（8 分片并行，~5 min，16 核）→ `v2x_recal_joint_rho_merge.py`。

## 二、结果（重校准 joint ρ + SCA 主表，480 步）

| 方案 | Σc (Mbps) | ±步 std | ±seed std (4 seed) | 被选候选分布 |
|---|---:|---:|---:|---|
| **RSMA-SCA（joint ρ）** | **995.9** | 127.6 | 34.0 | scalar 290、u.30 151、u.35 38、u.40 1 |
| SDMA-SCA（joint ρ） | 588.8 | 103.8 | 14.0 | u.35 224、u.40 189、u.45 45、u.30 13、u.50 9 |
| NOMA-SCA（joint ρ） | 293.7 | 30.2 | 6.7 | scalar 480/480 |

- **RSMA/SDMA = 1.691×（+69.1%）**；逐状态比值：mean 1.73、median 1.66、min 1.15、max 2.97，**480/480 > 1**
- RSMA/NOMA = 3.39×
- per-seed means：RSMA 1042.0 / 973.8 / 1000.7 / 967.2；SDMA 603.1 / 570.0 / 588.2 / 594.1；
  NOMA 285.1 / 295.3 / 293.1 / 301.2

## 三、和之前两张表的关系（这是重点）

| 口径 | RSMA | SDMA | NOMA | RSMA/SDMA |
|---|---:|---:|---:|---:|
| 旧主表（定标前 p0=.005, 外生 ρ） | 1750.2 | 1526.5 | 421.0 | 1.147× |
| 重校准、外生 ρ（第八轮） | 953.4 | 215.4 | 293.7 | **4.43×** ← 假象 |
| **重校准、multi-start joint ρ（本轮）** | **995.9** | **588.8** | **293.7** | **1.69×** |

**外生 ρ 的 4.43× 是假的**：SDMA 被标量解锁在 ρ=0.25（p_tx=0.008 W）→ 215；同协议给它选 ρ（0.35/0.40）
→ 588.8。RSMA 自己也从 953.4 → 995.9（60% 状态仍是标量混合解，31% 换 uniform 0.30）。
**1.69× 是"同一套 multi-start 协议"下 RSMA 对 SDMA 的领先，比旧表的 1.147× 大，但远小于 4.43×。**

## 四、仍存在的问题（不能自称"无暇"）

1. **SCA converged 率低**（最优候选：RSMA 5.2%、SDMA 93.8%、NOMA 0%）——tol=1e-4 的停止判据基本达不到，
   被 patience 停掉；现在只能报 feasible=100%。**"收敛率"这条要单独说清或改停止判据/加迭代**。
2. **候选集只是网格（9 个），不是全局最优**：只能称"multi-start 下界"；per-user 非均匀 ρ 的进一步精修
   （如坐标搜索）没做。
3. **NOMA-SCA 0% 收敛**、且 NOMA 用 NOMA-B 的 ρ（定义与 NOMA-B 标量线不同，需要交代）。
4. **W-opt 交叉验证尚未在重校准标定下重做**（旧 W-opt 是定标前）。
5. 统计（seed 级 CI / 块 bootstrap / 更多 seeds）尚未做。

## 五、下一步（按序）

a. 收敛问题：加大 max_iter 或放宽 tol；或改为报 feasible + SCA 目标史；
b. W-opt 重校准交叉验证（同 h、同 joint-ρ 候选？至少同 ρ）；
c. 统计：seed 级均值（n=4 太少，需扩种子）与块 bootstrap，替换 480 步当 n 的 t 检验；
d. 再回到其余 IEEE 清单（参数量稳健性、A(ρ) 等）。
