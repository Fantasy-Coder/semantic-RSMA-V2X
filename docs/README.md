# docs 索引（v2-final 交付面）

> 本目录只保留**最终论文直接引用或用于复核的权威材料**。  
> 早期工作日志、阶段交接、被推翻的中间讨论稿已从交付树移出；Git 历史中仍完整保留（如需追溯：`git show 7c33461:docs/<文件名>` 或 `git log -- docs/`）。

## 保留的权威文档

### 1. 模型与复现口径
- `Zhao2025-精读-可执行规格.md` — Zhao 2025 逐方程规格（问题 (12)、Algorithm 1/2/3、SCA (43)），标注“照抄 / 自设 / 没做”的边界
- `Zhao2025-图读数与对比.md` — 原文图读数与我们结果对照（RSMA/SDMA 比值等）
- `论文-参考文献-Zhao口径.md` — 引用编号、作者/年份口径
- `建模-§II-语义通信链.md` — 语义通信链建模推导
- `建模-§II-计算负载fρ的概率图推导.md` — f_PG(ρ)（概率图范式）推导与斜率

### 2. 方案 B/A/D 审计
- `审计-v2r1-精度门槛诊断.md` — 方案 A（逐用户精度门槛）诊断
- `审计-v2r2-方案B-fixed试点.md` — 方案 B（κ 语义源分解）24-seed 主线结果与诚实清单
- `审计-v2r2b-AxB叠加试点.md` — 方案 A×B 过约束试点
- `验证-主线冻结前-2315.md` — v2 冻结前完整性验证（κ=0 退化、holdout 独立、论文数字 vs raw JSON）

### 3. 文献学习
- `学习/` — 20 篇文献精读/仿真惯例/图表规范/理论根基笔记（供论文参考文献与设计依据溯源）

## 最终成果与数据在哪

- 论文：`paper/论文-v2.md`
- 图集与图注/溯源：`paper/figures/README.md`、`paper/figures/main/`（4 张主图）、`supplementary/`、`exploratory/`、`figure_data_audit.txt`
- 原始结果：`code/results/`（`exp_kappa*` / `exp_k_sweep*` / `exp_pmax_dense` / `exp_phase_alg3_rho` 等）
- 重生成图：`cd code && ..\envs\rsma_sem\python.exe scripts\make_figures_paper.py`

## 说明

- 本文件是 docs 的**唯一入口**；早期 `00-唯一主线.md` 等带“作废旧结论/进行中记录”的运行日志已不在交付工作树，避免与最终论文口径混淆。
- 历史过程可从 Git 历史查阅（`git log --oneline`）；最终交付版本以 `v2-final` 为准。
