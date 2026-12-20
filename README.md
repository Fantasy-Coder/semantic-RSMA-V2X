# 面向 RSMA-V2X 网络的语义通信策略研究

> 本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）。
> 以 Zhao 2025 (IEEE TCOM, PSCom-RSMA) 的模型为起点（式 (2)–(12)、Algorithm 1–3、SCA (43)），
> 在 V2X highway-LOS 场景做**受控的建模与实验**。

> **当前状态（2026-12-20 16:30，先读 `docs/00-唯一主线.md`）**：
> - 模型：Zhao 2025 问题 (12) + **f_PG(ρ)（概率图范式推导版）** + **无量纲 η_max** + c_min=5e6；
> - 求解：Alg1↔SCA 逐用户 ρ 优化，RSMA/SDMA 各 6 个独立 W 起点（对称、同预算、SCA 600 轮）；
> - **核心结论（条件性）**：论文原设置（K=4, M=8）公平优化下 **RSMA ≈ SDMA 打平**（SCA 0.9996 / W-opt 1.0028，p_c→0）；
>   自设过载 V2X 场景（K=8, M=4）**R/S ≈ 1.18–1.20**（η 相图四档 CI 全>1；独立 seeds 4000–4023 复现 1.19/1.22）；
> - 历史旧数字（1750.2/+14.7%、1.691×、1.3848×、SAA+56% 等）**全部作废**，见 `docs/00-唯一主线.md` §三。

## 快速开始

```bash
PY=envs/rsma_sem/python.exe   # cwd=code/，PYTHONIOENCODING=utf-8

# 当前主线实验（η 相图，8 格 × 24 seeds，约 12 min）
$PY scripts/exp_phase_alg3_rho.py

# 论文原设置（K=4, M=8）公平复核
$PY scripts/recheck_k4m8_fair.py

# 2×2 多初值（对称 6 起点）+ ρ 优化验证
$PY scripts/recheck_2x2_multistart_v2.py
$PY scripts/exp_2x2_alg3_rho.py
```

## 结构

- `code/src/`：模型（`zhao.py`）、SCA（`zhao_sca.py`）、Alg1/Alg3（`zhao_alg3.py`）、W-opt 基线（`zhao_beam*.py`）等 13 个模块。
- `code/scripts/`：当前主线 13 个实验脚本（见 `docs/清理清单.md` §二）。
- `code/results/`：当前主线 15 个结果目录。
- `docs/`：`00-唯一主线.md`（唯一真相表）、建模文档、文献精读（`学习/`）、清理清单。

## 诚实性声明

所有结论均为**条件性数值结论**：不证 K>M 因果（需 (4,4)/(8,8) 因子对照）、不证全局最优（SCA+多起点为启发式）、
统计单元为 seed（24 + 独立 holdout 24），已作废结论清单见 `docs/00-唯一主线.md` §三。
