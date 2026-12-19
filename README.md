# 面向 RSMA-V2X 网络的语义通信策略研究

> 本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）。
> 以 Zhao 2025 (IEEE TCOM) 的概率语义通信—RSMA 模型为起点，在 V2X highway-LOS 场景下
> 做**复现 + 重校准 + 三个创新**。仓库包含全部代码、数据与论文。

## 快速开始

```bash
# Python 环境
PY=envs/rsma_sem/python.exe

# 1. 重校准主表（480 步，6 方案）
$PY scripts/zhao_v2x_recal_main.py

# 2. 四类扫描 + c_min 敏感性（各 120 步/点）
$PY scripts/zhao_v2x_recal_sweep.py

# 3. DDPG 训练（4 seed × 24k 步，需 os5 config）
$PY scripts/zhao_train.py --config configs/v2x_los_os5.yaml --K 8 --speed 50 \
  --seed 0 --steps 24000 --repair-cmin --p0 0.04 --cmin 1e7 --tag zhao_ddpg_recal_s0

# 4. Hybrid 评估（DDPG-A）
$PY scripts/zhao_hybrid_eval.py --config configs/v2x_los_os5.yaml \
  --ckpt-glob 'zhao_ddpg_recal_s*' --tag zhao_hybrid_recal --p0 0.04 --cmin 1e7

# 5. DeepSC 语义编码器（训练 + A(ρ) 曲线）
$PY scripts/v2x_semantic_deepsc.py --train --n-samples 5000 --epochs 60 \
  --d-model 64 --k-v 16 --rho-list "1.0,0.5,0.25" --clip-vocab 800

# 6. 精度感知 RSMA（创新 1）
$PY scripts/v2x_accuracy_aware_rsma.py

# 7. 事件路由 RSMA（创新 2）
$PY scripts/v2x_event_routed_rsma.py
```

## 重校准主表（p₀=0.04 W, c_min=10 Mbps；480 步 = 4 seed × 4 ep × 30）

| # | 方案 | Σc (Mbps) | ±seed | c_min_ok | 计算占比% | ρ唯一值 | QoS贴边 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA (Alg.1)** | **482.5** | 8.8 | 1.000 | 76.7 | **3.9** | 0.35 |
| 2 | PSCom-RSMA+ (ref) | 485.4 | 8.6 | 1.000 | 74.5 | 3.2 | 0.42 |
| 3 | **PSCom-NOMA-B** | **532.3** | 32.8 | 1.000 | 80.0 | 5.0 | 0.25 |
| 4 | PSCom-SDMA | 202.0 | 0.8 | 1.000 | 99.2 | 1.0 | 0.00 |
| 5 | Non-semantic-RSMA | 148.4 | 2.1 | 1.000 | 32.0 | 1.0 | 0.88 |
| 6 | Even | 74.4 | 0.0 | **0.000** | 35.2 | 1.0 | 1.00 |

**三个核心机制全部激活**（此前全在边界/失活）：
- ρ 动态（3.9 个唯一值，强用户 0.25 / 弱用户 0.55）
- QoS 贴边（35% 用户 c_k = c_min，公共流服务弱用户）
- 计算功率占比 76.7%（不再是 6%）

**排序**：NOMA-B (532.3) > RSMA+ (485.4) ≈ RSMA Alg.1 (482.5) >> SDMA (202.0) > NonSem (148.4)。
NOMA-B 高于 RSMA 是 K>M（空间过载）下 SC-SIC 的结构性效应，与 Zhao 原文 K<M 的排序不同。

## 三个创新

### 创新 1：精度感知压缩分配（HOW MUCH to compress）

**文献空白**：Zhao 2025 的 ρ 是自由速率乘子（无任务精度耦合）；Zhang 2023 有 A(η) 但无 RSMA。本文首次将 DeepSC 实测 A(ρ) 曲线耦合到 RSMA 功率分配。

$$c_k = A(\rho_k) \cdot \frac{a_k + r_k^p}{\rho_k}$$

| 模式 | A(ρ) 曲线 | Σc (Mbps) | 基线比 | ρ 剖面 |
|---|---|---:|---:|---|
| 假想（Zhang 型） | A(0.25)=0.78, A(1.0)=0.95 | 317.1 | 78.4% | **内点混合** |
| 实测（本文 DeepSC） | A(0.25)=0.46, A(1.0)=0.51 | 198.1 | 49.0% | **内点混合** |
| 基线（无精度权重） | A≡1 | 404.4 | 100% | 边界（全贴 0.25） |

**核心发现：加入精度权重后，ρ 从边界解（全 0.25）移到内点（强用户压缩、弱用户放松）。**

DeepSC 实测 A(ρ)：真实语料（Europarl + Gutenberg 5696 句 / 798 词表 / 60 epochs），
A(ρ) = 0.5074·ρ^0.0605（R²=0.931），4× 压缩精度降 8.2%。

### 创新 2：事件相关度流分配（WHERE to send）

**文献空白**：RSMA 公共/私有切分无信息论依据（Zhao 只说"内在相似性"）；Hasan 2026 综述列为公开挑战。

V2X 车道模型（9 事件 × R(m,u) 相关度矩阵）：
- 限速/红绿灯/天气 → 公共流（所有车需要）
- 左车道前车减速 → 私有流（发给后车 + 中间车）

**实验发现**（诚实报告）：文本级 V2X 消息需求（0.6–0.8 Mbps）远小于可用容量（400+ Mbps），
约束在任何带宽下不绑定。**事件路由在感知级（BEV 特征 ~32 Mbps）才有意义**；
RSMA 流分配的真正瓶颈是私有流 M/(K−1) SINR 封顶和计算功率，不在信息路由。

### 创新 3：学习—解析混合策略（DDPG-A）

DDPG 输出 p_c，解析层给 ρ/a。重校准后 DDPG = 425.2 Mbps（RSMA 的 88.1%）；DDPG-A = 474.8（98.4%）。
混合增益从旧 +31.8% 缩到 +11.7%（重校准后 DDPG 已接近最优）。

## 项目结构

```
mid-term/
├── code/
│   ├── src/                # 核心模块（13 个）
│   │   ├── zhao.py         # ZhaoParams（RSMA速率、Alg1贪心、闭式a）
│   │   ├── zhao_env.py     # 环境MDP（DDPG训练用）
│   │   ├── zhao_alg3.py    # Algorithm 1-3（0-1定段+贪心+交替）
│   │   ├── zhao_sca.py     # SCA式(43)（cvxpy波束优化）
│   │   ├── zhao_baselines.py # NOMA-B/SDMA/NonSem基线
│   │   ├── drl.py          # DDPG智能体
│   │   └── ...
│   ├── scripts/            # 实验脚本（17 个）
│   │   ├── zhao_v2x_recal_main.py   # 主表
│   │   ├── zhao_v2x_recal_sweep.py  # 扫描
│   │   ├── zhao_train.py            # DDPG训练
│   │   ├── zhao_hybrid_eval.py      # Hybrid评估
│   │   ├── v2x_semantic_deepsc.py   # DeepSC语义模块
│   │   ├── v2x_accuracy_aware_rsma.py # 创新1
│   │   ├── v2x_event_routed_rsma.py  # 创新2
│   │   └── ...
│   ├── results/            # 实验结果（30 个目录）
│   ├── data/               # 真实语料（Europarl等）
│   └── configs/            # 配置文件
├── docs/                   # 论文 + 反思 + 文献精读
├── paper/                  # 合并稿 docx
├── external/               # 第三方代码（DeepSC、RSMA-DDPG）
└── README.md
```

## 论文

- `docs/论文-摘要-V2X-LOS.md`（中英文摘要）
- `docs/论文-第1章-Zhao口径.md`（绪论）
- `docs/论文-第2章-Zhao口径.md`（系统模型）
- `docs/论文-第3-6章-V2X-LOS.md`（方法/设置/结果/结论；含 §3.8 创新1、§3.9 创新2、§3.6 创新3、§5.11 创新结果）
- `docs/论文-附录-V2X-LOS.md`（附录）
- `docs/论文-参考文献-Zhao口径.md`（18 条）
- 合并稿：`paper/论文初稿-V2X-LOS.docx`

## 复现验收（V1–V8）

| 验收项 | 判定 |
|---|---|
| V1 原文 §IV 设置对齐 | PASS（p0/A/B/C/cmin 仍本文设定） |
| V2 Algorithm 1 | PASS |
| V3 Algorithm 2+3（SCA） | PASS（实现；Alg3≈SCA） |
| V4 三基线同一框架 | PASS |
| V5 Fig.6–10 | PARTIAL |
| V6 排序 RSMA>NOMA>SDMA | PARTIAL（标量 PASS；W-opt FAIL） |
| V7 噪声优势收窄 | PASS |
| V8 Fig.10 凹形 | PARTIAL |

## 已知局限

- A(ρ) 绝对值偏低（0.50 vs DeepSC 论文的 0.85）——CPU 训练预算有限
- 事件路由在文本级不绑定——需感知级数据才有意义
- p_c 仍 ~0.995（标量 MRT 口径下私有流被封顶）——W-opt 口径下 0.7%（翻转）
- 单 K/M 配置（K=8/M=4）；无真实 V2X 小尺度信道
- [23] 参数永远缺失——f(ρ) 分段参数为本文设定

## 关键文档

| 文档 | 内容 |
|---|---|
| `docs/Zhao2025-精读-可执行规格.md` | 唯一权威规格（逐节式(1)–(43)、Alg1–3、V1–V8） |
| `docs/复现验收-V1-V8.md` | 验收判定表 |
| `docs/深度思考-论文创新的真正方向.md` | 创新设计的深度思考 |
| `docs/反思-我把复现做坏了.md` | 全过程反思 |
| `docs/教训-全过程记录.md` | 教训与 SOP |
| `docs/思考-RSMA优势为何只在退化边界出现.md` | p_c 与 ρ 边界效应分析 |
| `docs/思考-语义通信模块到底做了什么.md` | 语义模块的诚实评估 |
