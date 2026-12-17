# RSMA-V2X 语义通信资源分配仿真

面向 RSMA-V2X 网络的语义通信策略研究 —— 本科毕业设计（中期答辩）模块化仿真代码。

下行 1-layer RSMA，1 个 gNB 服务 K 辆车的 V2I 场景；在语义压缩比、功率分配、
RSMA 功率切分与带宽分配上做联合优化，主算法为 PPO，对比基线包括 OMA / NOMA /
RSMA 比特通信 / 随机 / SNR 贪心 / 模型驱动等。

> 本仓库代码由多篇公开论文的模型与算法模块拼装改造而成，具体借鉴来源记录在
> `docs/论文借鉴清单.md` 中。

## 目录结构

```
code/
├── configs/default.yaml    # 全局配置（场景、信道、RSMA、语义、资源、RL）
├── src/
│   ├── config.py           # 配置读取与命令行覆盖
│   ├── channel.py          # V2I 信道模型（3GPP TR 36.885 路损 + 阴影衰落）
│   ├── semantic.py         # 语义层：保真度、语义速率、压缩比与能耗
│   ├── rsma.py             # RSMA/NOMA/OMA 的 SINR 与容量计算
│   ├── env.py              # 强化学习环境（观测、动作、奖励、评估口径）
│   ├── baselines.py        # 对比基线策略
│   ├── drl.py              # PPO / DDPG 智能体
│   └── runner.py           # 训练与评估主循环
└── scripts/                # 实验脚本
docs/                       # 模块借鉴来源说明
paper/                      # 论文稿
```

## 环境准备

本机仅有 CPU，依赖只安装 CPU 版 PyTorch：

```bash
conda create -n rsma_sem python=3.10 -y
conda activate rsma_sem
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy matplotlib pandas pyyaml
```

## 快速开始

```bash
cd code
python scripts/train.py          # 训练 PPO
python scripts/evaluate.py       # 评估并对比基线
python scripts/plot.py           # 生成图表
```

也可以在命令行临时覆盖任意配置项，无需改文件：

```bash
python scripts/train.py --set scenario.car_speed_max_kmh=100
```

## 主要符号

| 符号 | 含义 |
| --- | --- |
| K | 车辆（用户）数 |
| κ | 语义压缩比（越小压缩越狠） |
| ρ | 公共流功率占比 |
| β | 私有流功率分配系数 |
| w | 各用户带宽份额 |

## 说明

- 语义层以离线解析代理函数代替 DeepSC 等真实语义编码器（CPU 环境下无法训练）。
- 所有结果均可由 `code/scripts/` 下的脚本复现，随机种子固定为 `seed: 2026`。
