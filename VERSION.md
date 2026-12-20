# VERSION — 三代工作区关系

| 版本 | 路径 | 状态 | tag | 内容 |
|---|---|---|---|---|
| **v1** | `E:\Graduation_project\mid-term` | 冻结只读 | `v1-final` @ `c020eef` | Zhao 2025 PSCom-RSMA 公平复现 + 4 臂全因子主表（16 格 × 24 seeds） |
| **v2** | `E:\Graduation_project\mid-term-v2` | 冻结只读 | `v2-clean` | 干净的 B+A+D 主线快照（无方案 C 杂物）；方案 C 归档在 `archive/scheme-c-urgency` 分支 |
| **v3** | `E:\Graduation_project\mid-term-v3` | 活跃 | — | 论文定稿与审稿级修补工作区 |

## v2 的核心产出（冻结在 `v2-clean`）

- **方案 B（κ-参数化语义源分解）**：$D_k = \kappa\bar{s}$（共享）$+ (1-\kappa)\bar{s}$（个人）；公共流固定预留 $R_{c,0}=\kappa\bar{s}\rho_c$；κ=0 逐位退化回 v1。24-seed 统计 + 独立 holdout 复现。轻臂 R/S 1.0000→1.075/1.105；过载 1.196→2.941/SDMA 全灭。
- **方案 A（逐用户精度门槛）**：$A(\rho_k,\gamma_k)\ge A_{\min}$，实测 DeepSC 精度面驱动的动态压缩比下界。4-seed 试点级。
- **方案 D（联合 vs 两段式 ablation）**：κ=0 相等；κ>0 联合 +154~+386 或两段式不可行。填补文献空隙。
- **论文 DEMO 三章**：第 1/6 章（绪论+结论+摘要）、第 2-3 章（系统模型+求解）、第 4-5 章（实验+结果）。数字全部从审计文档/JSON 逐条核对。

## 方案 C（时效-重要性调度）的处置

已探索、已证伪、已归档至 `archive/scheme-c-urgency` 分支（commit `79c5932`）。24-seed 判生死实验：27 格中仅 1 格显著正向。**不进 v2/v3 主线**。论文定稿时在"未来工作"用 2-3 句话诚实带过。
