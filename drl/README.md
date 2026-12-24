# DRL：RSMA-V2X 任务级语义通信的在线资源分配

本科毕设（王江涛）的 DRL 补充工作。问题设定：单 RSU、K=8 用户、M=4 天线的普通
1-layer PSCom-RSMA（κ=0，无共享语义）；任务级语义 URLLC——Poisson 任务到达、
有限缓冲、整任务 FIFO、4 时隙截止期、离散 7 档压缩比 ρ、实测语义精度面
A(ρ,γ)（V2X 领域语料重训 DeepSC，见 [`../semantic/README.md`](../semantic/README.md)）。
ZT 传输层为闭式 ZF 活跃集（教科书零干扰预编码 + 注水功率）。

## 最终结果（ZF 活跃集族，λ=16 tasks/slot/user，held-out 96–143，48 episodes，new_v2x_domain）

| 方法 | reward/ep | 丢包 | wcr | 最差用户 | 每时隙计算 | 5ms 预算 |
|---|---:|---:|---:|---:|---|:---:|
| maxweight_zf（Lyapunov 穷举） | **13.08** | **1.30%** | **.690** | **3.9%** | ~1198 评估 ≈268ms | ✗ |
| mpc1_zf（滚动时域穷举） | 12.87 | 1.74% | .689 | 6.7% | ~1200 ≈316ms | ✗ |
| **DRL（5-seed，本工作）** | 11.71±0.26 | 2.42% | .646 | 8.3% | 1 次前向 ≈1.2ms | **✓** |
| urgency_zf（一步前瞻启发式） | 11.61 | 3.54% | .664 | 8.5% | ≈5.2ms | ✗(贴线) |
| queue_top4（轮换规则） | 11.17 | **0.88%** | .586 | **2.6%** | ≈0.75ms | ✓ |
| myopic_rate_zf（队列盲贪心） | −5.29 | 31.8% | .389 | 86.6% | ≈4.7ms | ✓ |
| random_zf / fixed_zf | −1.1 / −12.4 | 26/45% | .48/.31 | 45/92% | ≈0.8ms | ✓ |

**结论（每格有 48-episode 配对检验支撑）**：
- 质量-算力前沿上，穷举优化最优（maxweight 对 DRL 四指标 5/5 seed 显著胜），但超实时预算 50–60 倍，不可在线部署；
- **满足 5ms 预算的方法中，DRL 综合效用与精度加权完成率最高**（对 queue_top4：reward +0.545、wcr +0.059，均 5/5 seed 显著），代价是丢包与公平性低于轮换规则；
- 不宣称全面最优；DRL 定位为**实时可行集合中的最优综合质量策略**。

阶段一（MRT/RZF 动作族 @ λ=8，held-out 48–95）作为**动作族消融**保留：
DRL drop 4.92%/wcr .318/reward 3.66，γ 瓶颈诊断与两族对照见
[`results/task_drl_FINAL_REPORT.md`](results/task_drl_FINAL_REPORT.md)。

## 目录（清理后）

```
drl/
├── hdrl/            环境与算法（task_env.py、task_env_zf.py、task_ppo*.py、semantic_accuracy.py）
├── scripts/         训练/评估/基线/冒烟入口
├── configs/         各实验配置
├── results/         最终报告与最终数据（见下）
└── runs/            最终 checkpoint（.pt 不入 git）
```

## 复现（最终主线）

```powershell
cd E:\Graduation_project\project-main\drl
..\envs\rsma_sem\python.exe scripts\smoke_task_env_zf.py          # 环境自检（50 checks）
..\envs\rsma_sem\python.exe scripts\task_baselines_zf.py --stage extended      # 基线（含负载校准）
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage all    # 强优化基线
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0 --set dynamics.arrival_mean_mbps=80.0
..\envs\rsma_sem\python.exe scripts\eval_task_zf.py --ckpt runs\task_drl_zf_final_s0\ckpt_best.pt --tag final_s0 --seeds 96-143
```

## 关键文档

- [`results/task_zf_FINAL_REPORT.md`](results/task_zf_FINAL_REPORT.md) — **ZF 族最终报告（主结果，含强基线更正）**
- [`results/task_zf_strong_notes.md`](results/task_zf_strong_notes.md) — 强基线（MaxWeight/MPC-1）方法与红线
- [`results/task_drl_FINAL_REPORT.md`](results/task_drl_FINAL_REPORT.md) — 阶段一报告（MRT/RZF 族，动作族消融）
- [`results/task_business_weight_sensitivity.json`](results/task_business_weight_sensitivity.json) — 丢包定价/精度权重敏感性
- [`results/modeling_review.md`](results/modeling_review.md) — 建模判断与文献对照
- [`../semantic/README.md`](../semantic/README.md) — V2X 领域语义精度面重建（32 本书、新 A(ρ,γ) 表）

## 历史与负结果

完整探索历史（κ=0.5 共享语义时代、静态 DRL、残差/全波束负结果、SCA 引导选择器
及其更正、开发集复用审计等）保存在 git 历史与 tag `task-mrtrz-final`、
`task-zf-final` 中；本 README 只保留最终状态。

## 诚实局限（摘要）

- reward 对最强启发式的优势在 seed 方差内；wcr 显著低于穷举优化与最强启发式；
  最差 episode 公平性（max 28%）仍差；
- 单小区 K8M4、48 未见 episodes、5 训练 seeds、一种 PPO 实现（未与 SAC/DDPG 对照）；
- A(ρ,γ) 为小 DeepSC BLEU-1、AWGN 平均 SNR、γ 多在 20dB 行饱和；
  耗时为 Python/NumPy 同机同实现口径，搜索类方法的评估次数是其固有成本。
