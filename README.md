# 面向 RSMA-V2X 的语义通信策略研究

本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）的后续研究代码仓库。

本仓库只保留可继续开发的研究代码、实验入口与结果数据。中期提交包（论文、图集、答辩文档与旧版绘图脚本）已单独归档于 `../mid-term-final`，不再在本仓库重复保存。

**毕业论文正式结果**请见 [300 轮道路模型主表、机制对照与复现步骤](drl/results/calibrated/README.md)。下方 code 目录和中期归档仅用于追溯早期静态模型。

## 目录

- `code/src/`：系统模型、信道、RSMA/SDMA 求解器、语义源分解与基线实现。
- `code/scripts/`：κ、用户数、最大功率与零相关基线等实验入口。
- `code/results/`：实验汇总结果（`baseline.json`、`kappa.json`、`k_sweep.json`、`pmax.json`）。
- `code/configs/v2x_los.yaml`：V2X highway-LOS 主场景配置。
- [drl/](drl/README.md) 研究动态语义任务调度。主线为改进条件 PPO，基线为 MaxWeight 和四候选启发式。
- `semantic/`：V2X 领域真实文本语料（32 本汽车/驾驶/公路公版书）、DeepSC 领域重训脚本、新 `A(rho,SNR)` 表与旧表对照；说明见 [`semantic/README.md`](semantic/README.md)。
- `envs/`：本地 Python 环境（由 `.gitignore` 排除，不入库）。

## 早期静态模型快速开始

在 `code/` 下运行（具体入口与参数见 `code/README.md`）：

```powershell
cd E:\Graduation_project\project-main\code
..\envs\rsma_sem\python.exe scripts\run_kappa.py --grid 0.5:50e6 --seeds 3000 --arms 8_4 --eta 0.6 --out results/reruns/smoke.json
```

## 说明

- 研究结论均以实验数据为准；SCA 与多起点求解得到的是局部最优意义下的可行数值结果。
- `../mid-term-final` 仅对应中期检查。
- 历史中期版本可从 Git 历史或 `v2-final` 标签查看。
