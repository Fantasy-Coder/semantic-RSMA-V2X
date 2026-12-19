# 面向 RSMA-V2X 网络的语义通信策略研究

> 本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）。
> 以 Zhao 2025 (IEEE TCOM) 的概率语义通信—RSMA 模型为起点，在 V2X highway-LOS 场景下
> 做**复现 + 重校准 + 三个创新 + 不完美 CSIT 鲁棒性验证**。

> ⚠️ **本 README 已过时（2026-12-20 清理后未重写）**：下面“主表”的 1750.2/1526.5/421.0、+14.7% 是旧标定（p0=0.005）且 NOMA-SCA 是退化值，已被推翻。
> 当前状态请看 `docs/交接-给下一位AI.md`、`docs/阶段B-核心贡献与结论.md`、`docs/夜间工作记录-第十至十四轮.md`、`docs/清理清单.md`。
> **当前主表（2026-12-20，24-seed v3 精修）**：RSMA 1131.1 / SDMA 816.7 = **1.3848** [1.3750,1.3944]；CSIT 鲁棒（σ²=.25）：RSMA 278.9→434.7（+56.1%）；参数敏感性见第十三轮。

## 快速开始

```bash
PY=envs/rsma_sem/python.exe

# 1. 重校准主表（标量简化参照，480 步，6 方案）
$PY scripts/zhao_v2x_recal_main.py

# 2. 四类扫描 + c_min 敏感性
$PY scripts/zhao_v2x_recal_sweep.py

# 3. DDPG 训练（4 seed × 24k 步）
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

# 8. 不完美 CSIT 探针（主表同口径，12 状态 × 5 档 α）
$PY scripts/v2x_csit_main_setting.py

# 9. c_min 压力扫描 / Max-Min 公平探针
$PY scripts/v2x_cmin_pc.py
$PY scripts/v2x_maxmin_fair.py
```

## 主表（SCA/W-opt 联合波束+功率优化口径）

| # | 方案 | Σc (Mbps) | ± std | 说明 |
|---:|---|---:|---:|---|
| 1 | **PSCom-RSMA (SCA)** | **1750.2** | 170.5 | 联合波束+功率优化（式 43，cvxpy） |
| 2 | PSCom-SDMA (SCA) | 1526.5 | 115.0 | 同一 SCA 框架，无公共流 |
| 3 | PSCom-NOMA (SCA) | 421.0† | 30.3 | 同一 SCA 框架，无私有流 |
| 4 | PSCom-RSMA (W-opt) | 1724.6 | 178.9 | Adam 波束优化参照 |
| 5 | PSCom-SDMA (W-opt) | 1430.2 | 172.3 | |
| 6 | PSCom-NOMA (W-opt) | 469.7 | 22.8 | |

† NOMA-SCA 为 best-MRT 退化值（(43) 首解 480 步全部失败）

**RSMA/SDMA = 1.147×（+14.7%）；RSMA/NOMA = 4.16×**

### 标量简化参照（表 5-1b，重校准口径）

| 方案 | Σc (Mbps) | 说明 |
|---|---:|---|
| PSCom-NOMA-B | 532.3 | K>M 空间过载下 SC-SIC 结构性效应 |
| PSCom-RSMA+ (ref) | 485.4 | 坐标搜索上界参照 |
| PSCom-RSMA (Alg.1) | 482.5 | Algorithm 1 主线 |
| PSCom-SDMA | 202.0 | 仅私有流 |
| Non-semantic-RSMA | 148.4 | ρ=1 不压缩 |
| Even | 74.4 | QoS 不可行 |

### 不完美 CSIT 探针（主表同口径，12 状态）

| α (CSI 误差) | p_c | Σc (Mbps) | 满足全部约束 |
|---:|---:|---:|---:|
| 0.00 | 1.37% | 1790 | 12/12 |
| 0.10 | 1.65% | 1039 | 10/12 |
| 0.20 | 2.99% | 794 | 6/12 |
| 0.35 | 2.41% | 517 | 6/12 |
| 0.50 | 4.55% | 375 | 4/12 |

不完美 CSIT 使 p_c 由 1.37% 升至 4.55%（约 3.3×）但幅度很小，且性能/可行性明显劣化。
（注：早先 `csit_rsma` 探针把重校准 QoS 约束下的 49% 误读为 CSIT 效应，已撤；见
`docs/审计-自适应性口径复核-第六轮.md`。）

**p_c 的干净自适应谱来自 QoS 压力**：c_min 5→40 Mbps 使 p_c 35.2%→96.5%（16 状态 W-opt）；
Max-Min 公平下 p_c=49.0%（与 cmin=10M 点 48.6% 一致，总吞吐 +63%）。
主表 W-opt（p0=0.005, cmin=2e5）的 p_c=1.75% 是另一标定的近 SDMA 运行点，不与此谱混比。

## 三个创新

### 创新 1：精度感知压缩分配（HOW MUCH to compress）
- DeepSC 实测 A(ρ) × RSMA → 内点 ρ 解（不再全贴 0.25）
- A(ρ) = 0.5074·ρ^0.0605（R²=0.931），4× 压缩精度降 8.2%

### 创新 2：事件相关度流分配（WHERE to send）
- V2X 车道模型 R(m,u) → 定位瓶颈在私有流 SINR 封顶（不在信息路由）

### 创新 3：学习—解析混合策略（DDPG-A）
- DDPG 达 RSMA 的 88.1%；DDPG-A 达 98.4%

## 项目结构

```
mid-term/
├── code/
│   ├── src/            13 个核心模块
│   ├── scripts/        23 个脚本（主线 + 3 个创新 + 画图）
│   ├── results/        33 个目录（论文用到的）
│   ├── data/           真实语料（Europarl）
│   └── external/       DeepSC、RSMA-DDPG、ADJSCC
├── docs/               论文 + 反思 + 文献精读（18 份学习报告）
├── paper/              合并稿 docx
└── README.md
```

## 关键文档

| 文档 | 内容 |
|---|---|
| `docs/Zhao2025-精读-可执行规格.md` | 唯一权威规格 |
| `docs/学习/15-RSMA公共流功率占比-文献精读.md` | p_c 的文献典型值 |
| `docs/答辩总结-全部实验矩阵.md` | 主线结果一页纸（答辩用） |
| `docs/教训-全过程记录.md` | SOP 与教训 |
