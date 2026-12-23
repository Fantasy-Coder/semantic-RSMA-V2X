# 面向 RSMA-V2X 网络的语义通信研究

本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）的后续研究代码仓库。

本仓库只保留可继续开发的研究代码、实验入口与结果数据。中期提交包（论文、图集、答辩文档与旧版绘图脚本）已单独归档于 `../mid-term-final`，不再在本仓库重复保存。

## 目录

- `code/src/`：系统模型、信道、RSMA/SDMA 求解器、语义源分解与基线实现。
- `code/scripts/`：κ、用户数、最大功率与零相关基线等实验入口。
- `code/results/`：实验汇总结果（`baseline.json`、`kappa.json`、`k_sweep.json`、`pmax.json`）。
- `code/configs/v2x_los.yaml`：V2X highway-LOS 主场景配置。
- `drl/`：深度强化学习补充工作。当前主线为**任务级语义、离散压缩档位、动态 URLLC 的分层 PPO**（`hdrl/task_env.py`、`hdrl/task_ppo.py`），并保留了静态/连续速率/共享语义阶段的负结果与诊断。当前结论与复现入口见 [`drl/results/task_drl_FINAL_REPORT.md`](drl/results/task_drl_FINAL_REPORT.md)。
- `semantic/`：V2X 领域真实文本语料（32 本汽车/驾驶/公路公版书）、DeepSC 领域重训脚本、新 `A(rho,SNR)` 表与旧表对照；说明见 [`semantic/README.md`](semantic/README.md)。
- `envs/`：本地 Python 环境（由 `.gitignore` 排除，不入库）。

## 快速开始

在 `code/` 下运行（具体入口与参数见 `code/README.md`）：

```powershell
cd E:\Graduation_project\project-main\code
..\envs\rsma_sem\python.exe scripts\run_kappa.py --grid 0.5:50e6 --seeds 3000 --arms 8_4 --eta 0.6 --out results/reruns/smoke.json
```

## 说明

- 研究结论均以实验数据为准；SCA 与多起点求解得到的是局部最优意义下的可行数值结果。
- 最终论文与正式图集以 `../mid-term-final` 为准；本仓库用于后续模型扩展与算法研究。
- 历史中期版本可从 Git 历史或 `v2-final` 标签查看。
