# -*- coding: utf-8 -*-
"""hdrl —— v2RSMA 问题的分层双智能体 DRL 包（独立于 v2，只读复用其模型）。

包名刻意取 `hdrl`（hierarchical DRL），避免与 v2的 `code/src`（包名 `src`）冲突。

子模块：
  common   : v2只读桥接（SystemParams / 信道协议 / 波束构造 / 精确评估）
  env      : 分层双智能体环境（上层语义 ρ、下层通信功率）
  agents   : 高斯策略网络（上/下层）与集中 critic
  ppo      : CTDE PPO 训练器
  expert   : 多起点 SCA 专家 / 原始多起点基线 / DRL-init + SCA 精修
"""
