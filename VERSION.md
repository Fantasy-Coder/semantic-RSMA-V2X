# VERSION — 工作区版本信息

| 版本 | 路径 | 状态 | tag | 内容 |
|---|---|---|---|---|
| **v1** | `E:\Graduation_project\mid-term` | 冻结只读 | `v1-final` @ `c020eef` | Zhao 2025 PSCom-RSMA 公平复现 + 4 臂全因子主表（16 格 × 24 seeds） |
| **v2** | `E:\Graduation_project\mid-term-v2` | 最终交付（2026-12-21） | `v2-final` | κ-参数化语义源分解主线（方案 B+A+D）+ 四张 Zhao 风格主图 + 论文定稿 + 加密补点 |

## v2 的核心产出

- **方案 B（κ-参数化语义源分解）**：$D_k = \kappa\bar{s}$（共享）$+ (1-\kappa)\bar{s}$（个人）；公共流固定预留 $R_{c,0}=\kappa\bar{s}\rho_c$；κ=0 逐位退化回 v1。24-seed 统计 + 独立 holdout 复现。
- **方案 A（逐用户精度门槛）**：$A(\rho_k,\gamma_k)\ge A_{\min}$，DeepSC 实测精度面驱动的动态压缩比下界；4-seed 试点级。
- **方案 D（联合 vs 两段式 ablation）**：κ=0 相等；κ>0 联合 +154~+386 或两段式不可行。
- **最终论文**：`paper/论文-v2.md`（唯一主稿，含 4 张 main 主图 + 辅助图 + 补充/探索图引用）。
- **最终图集**：`paper/figures/main/` 4 张（4 曲线 × 9–10 点、全员 24/24、Zhao 单栏风格）、`supplementary/` 13 张、`exploratory/` 10 张；溯源见 `figure_data_audit.txt`。
- **加密补点**：`exp_kappa_fine_24seed`（240 任务）、`exp_k_sweep_fine_24seed`（360 任务）、`exp_k_sweep_kappa01_24seed`（216 任务），全部 24 seeds、协议同原实验。

## 方案 C（时效-重要性调度）的处置

已探索、已证伪、已归档至 `archive/scheme-c-urgency` 分支（commit `79c5932`）。24-seed 判生死实验：27 格中仅 1 格显著正向。**不进 v2 主线**。论文"未来工作"用 2-3 句话诚实带过。
