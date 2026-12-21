# 面向 RSMA-V2X 网络的语义通信策略研究

> 本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）。
> 以 Zhao 2025 (IEEE TCOM, PSCom-RSMA) 的模型为起点（式 (2)–(12)、Algorithm 1–3、SCA (43)），
> 在 V2X highway-LOS 场景做**受控的建模与实验**。

## 当前状态（2026-12-21，v2-final 最终交付）

- **唯一论文主稿**：`paper/论文-v2.md`
- **最终图集**：`paper/figures/`（`main/` 4 张 Zhao 风格四曲线主图、`supplementary/` 13 张、`exploratory/` 10 张 + `figure_data_audit.txt` + `README.md`）
- **模型**：Zhao 2025 问题 (12) + `f_PG(ρ)`（概率图推导版） + 无量纲 `η_max` + `c_min=5e6`
- **主线**：方案 B（κ-参数化语义源分解）为核心；方案 A（逐用户精度门槛）与方案 D（联合 vs 两段式 ablation）为补充/消融
- **数据**：`code/results/`（24-seed 主表 + 独立 holdout 4000–4023 + 三批加密补点）；全部图点可溯源到 `paper/figures/figure_data_audit.txt`

## 快速开始

```powershell
cd E:\Graduation_project\mid-term-v2\code
..\envs\rsma_sem\python.exe scripts\make_figures_paper.py     # 重新生成全部图 + 审计（约 30 秒）
```

其他入口：

- `code/src/`：模型与求解器（`zhao.py` / `zhao_sca.py` / `zhao_alg3.py` / `zhao_sca_b.py` / `zhao_acc.py` / `zhao_beam.py` / `zhao_baselines.py` / `zhao_env.py` / `channel.py` / `config.py`）
- `code/scripts/`：实验/复核/验证/绘图脚本
- `code/results/`：各实验的 `summary.json` / `rows.csv` / `run.log`（原始逐 seed 数据在 `summary.json` 的 `results` 中）
- `docs/README.md`：当前保留的权威参考/审计/验证文档索引；历史过程记录在 Git 历史中查阅
- `paper/figures/README.md`：图集清单、Zhao 实测风格参数、数据来源与防捏造审计

## 诚实性声明

所有结论均为**条件性数值结论**：SCA + 多起点的启发式解，不宣称全局最优；统计单元为 seed（24 seeds + 独立 holdout 24）；κ=0 基线与 v2 的逐位退化验证、已知局限（NonSem/NOMA 基线收敛瑕疵、A_min 与 s̄ 为自设扫描参数等）均如实写入论文 §6.2 与审计文档。
