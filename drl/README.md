# DRL：分层双智能体 PPO 求解 RSMA-B 问题

> **⚠️ 2026-12-24 13:10 重要更正**：已补上真正强的队列感知传统优化基线（Lyapunov-MaxWeight `maxweight_zf`、全ZF动作滚动时域 `mpc1_zf`）。在全新 held-out 96–143（48ep，λ=16）上：**maxweight_zf reward 13.082/drop 1.30%/wcr 0.6902，mpc1_zf 12.869/1.74%/.6886，均显著优于 DRL 5-seed 11.713/2.42%/.6456（四指标 5/5 seed 胜）**。此前“DRL 五个基线最高/最强”的结论作废；DRL 仅保留在线推理约1.2ms/时隙的成本优势。详见 `results/task_zf_strong_notes.md` 与 `results/task_zf_FINAL_REPORT.md` 顶部更新。
> **2026-12-24 最新结果入口（先读这个，下面旧章节均为历史）**
>
> 当前主线为 **任务级语义 + 离散压缩档位 + 动态 URLLC + ZF 活跃集传输层**。共两个阶段结果，均完整保留：
> - 最终报告：[`results/task_drl_FINAL_REPORT.md`](results/task_drl_FINAL_REPORT.md)
> - **ZF 族最终报告（当前主结果）**：[`results/task_zf_FINAL_REPORT.md`](results/task_zf_FINAL_REPORT.md)
> - 新精度面：[`../semantic/README.md`](../semantic/README.md)、`../semantic/results/v2x_domain/bleu_vs_rho_snr.json`
> - **阶段二（ZF 活跃集，当前主结果；held-out 96–143，48 episodes，5 seeds，λ=16=2× 负载）**：闭式 ZF 传输层 + DRL 学活跃集调度/压缩档/功率。DRL **reward 11.713±0.255（五个基线最高）**、**丢包 2.42%（显著低于最强启发式 3.54%，5/5 种子 p≤4e-4）**、wcr 0.646（vs 启发式 0.664 略低、vs queue_top4 0.586 显著高）、可行 100%。涌现行为：2-set 互补 TDMA 轮换、异质 ρ 分档、p_c 自发下探——全部纯奖励学出。跨族对照：同任务协议下丢包减半、wcr 翻倍、reward 3.2×（旧族 tag `task-mrtrz-final`）。
> - 阶段一（MRT/RZF 族，held-out 48–95）：DRL reward 3.66 vs 启发式 3.57（p=.50 平局）、丢包 4.92% vs 5.68%（显著低）、wcr .318 vs .330（显著低）；业务加权敏感性 `results/task_business_weight_sensitivity.json`。开发集 eval0–47 曾用于配方选择，不能当 held-out。
> - 汇总：`results/task_drl_zf_final_summary.json`（ZF 主）、`results/task_drl_final_5seed_heldout48_95_summary.json`（阶段一主确认）；图：`results/task_final_*.png`。
>
> 下面从“一句话”开始的内容是此前静态/连续速率/共享语义阶段的**历史记录**，仅作方法演进与负结果留档，不应作为当前主结论。

> **这是 `project-main` 下的 DRL 扩展实验目录**，与 `code/src/` 的 SCA 主线只读隔离，训练与评估产物均写入 `drl/`。
> 对 `code/src` 只读复用（零修改）：模型参数（f_PG 三段、η_max 参数化、c_min=5e6、κ/s̄ 口径）、
> 信道协议、闭式速率分配 `optimal_a_b` 与精确评估器 `evaluate_rsma_b` 全部来自 `code/src/`，与主线逐位一致。

## 一句话

在静态 RSMA-B 问题上（每 seed = 一次信道实现上的 ρ/a/W 联合优化），
用**分层双智能体 PPO（CTDE）**替代/辅助多起点 SCA：

```
上层语义智能体（Semantic Agent）      下层通信智能体（Comm Agent）
  obs: 信道特征 (3K+5)                 obs: 信道特征 ⊕ 上层输出的 ρ (4K+5)
  动作: 逐用户压缩比 ρ_k               动作: p_c 公共流功率占比
        ρ=clip(ρ_min+0.3·raw)                β_k  私有流功率分配 (softmax)
                                             α_j  公共波束 MRT 方向混合 (softmax)
                                             γ_k  每用户 MRT↔RZF 方向插值 (sigmoid)
                                            (1+3K 维连续；p_c=clip(0.2+0.25·raw,0,0.95))
                    └──── 联合 log-prob，集中 critic V(s) 训练（CTDE）────┘
执行链（全部只读复用 `code/src/`）：
  P_comp(B口径) → 功率拆分构造 W → 闭式 a (optimal_a_b)
  → evaluate_rsma_b 精确评估 → 奖励 = Σc/1000 − 不可行罚项
功率约束按构造满足：Σ|w_i|² = Ptx = P_max − P_comp（精确）。
```

**诚实定位**：单基站集中式场景下不存在真正的 N-agent 博弈，这里的"多智能体"
指**决策分层**（语义层 / 通信层两头策略 + 集中 critic 联合训练）；
将来多 RSU 场景才能升级为真正的 MARL。已在下方"局限"如实记录。

## 目录结构

```
drl/
├── README.md            本文件
├── configs/             drl_default.yaml（主 cell）、drl_cell_k025/light48、
│                        drl_attn_main.yaml（注意力+早停）、drl_main_es.yaml（早停对照）
├── hdrl/                Python 包（命名避开 主线的 src）
│   ├── common.py        主线只读桥接（信道协议/波束构造/精确评估）
│   ├── env.py           分层双智能体环境（episode = 一个信道实现）
│   ├── agents.py        上/下层高斯策略（MLP / 可选 AttentionGaussianPolicy）+ 集中 critic
│   ├── ppo.py           CTDE PPO 训练器（GAE=TE、clip、entropy、早停）
│   └── expert.py        E1 多起点 SCA 专家 / E2 原始子空间基线 / DRL+SCA 精修
├── scripts/
│   ├── train.py         训练入口（产物落 runs/<tag>/）
│   ├── evaluate.py      同 seed 3000-3023 与 SCA 专家对比（产物落 results/）
│   ├── make_figures.py  训练曲线与对比图（产物落 figures/）
│   ├── smoke_test.py     冒烟测试（9 项全过才允许长训练）
│   └── supervisor.py    看门狗：崩溃自动重启；5 次快速失败歇 15 分钟；--deadline 硬截止
├── runs/<tag>/          模型 checkpoint 与 train_log.csv
├── results/             expert_cache / eval 报告 JSON
├── figures/             训练曲线与对比图（全部写入 `drl/figures/`）
└── logs/                supervisor.log / train_stdout.log
```

## 版本管理约定

- 纳入 Git：`hdrl/`、`scripts/`、`configs/`、`results/`、`figures/` 与 `runs/*/train_log.csv`。
- 仅保留在本地：`runs/*/*.pt` 检查点、`logs/` 原始运行日志；这些文件不进入 Git，但可在本地直接用于继续训练或评估。
- 评估所需的专家缓存与评估 JSON 已保存在 `results/`；训练配置与随机种子在 `configs/` 及 `hdrl/common.py` 中固定。

## 普通 RSMA 高负载动态版本（2026-12-23，当前方向）

按讨论意见，DRL 补充已完全切回普通 PSCom-RSMA（κ=0）：$c_k=(a_k+r_k^p)/\rho_k$，公共流只做干扰管理与公共速率分配，无共享语义、无 $R_{c,0}$。旧 κ=0.5 共享语义结果全部归档，见下一节。

### 负载校准（`results/ordinary_capacity.json`、`ordinary_load_calibration.json`）

24 个静态 seed（3000–3023）上 κ=0 的容量：
- E1 多起点 SCA：**1634.04 ± 138.96 Mbps**（1.634 Gbps；median 1601.6）；
- E2 原始 MRT/RZF 12 起点：231.06 Mbps。

在动态环境（T=20、slot 0.5 ms、AR(1) 0.8、deadline 4 slots）上扫描每用户平均到达（n=3，episodes0–2）：

| arrival/user (total) | myopic SCA served / drop / reward | urgency-aware served / drop |
|---|---:|---:|
| 90 (720) | 631.0 / 6.09% / +3.81 | 304.2 / 40.87% |
| 110 (880) | 785.2 / 5.89% / +5.09 | 319.5 / 47.13% |
| **130 (1040)** | **898.3 / 7.18% / +2.73** | 317.7 / 54.19% |
| 160 (1280) | 1076.7 / 8.58% / −0.91 | 318.6 / 62.76% |

**选定主负载 130 Mbps/user（总 1.04 Gbps，约 0.636×静态 E1）**：SCA 已有非零但有界的截止期压力，reward 仍为正；4-episode 复核 SCA served 900.6±20.2 Mbps、drop 6.86%±1.77pp、reward 3.50±4.10、可行率 100%。正式配置：`configs/drl_urllc_ordinary_m130.yaml`；`configs/drl_urllc_ordinary_hi.yaml`（160/user）保留为压力上界探索。注意 SCA 丢包随负载不严格单调（逐 episode 波动大、总样本小）；且 SCA 是短视 sum-rate，不看队列/截止期，因此即使 90 Mbps 也有约 6% 丢包。

### 普通 κ=0 静态 DRL 训练（`ordinary-static-drl`）

- 修复共享 `HybridRSMAEnv.step_ctx` 在 κ=0 不可行分支读取不存在 `ev["rc0"]` 的 KeyError（改为 `.get("rc0", 0.0)`）。
- 配置 `configs/drl_ordinary_static.yaml`、训练/评估脚本 `scripts/train_ordinary_static*.py`；从 `main_v3` actor 迁移（warm）与从零（scratch）各训练 600 iter（约 7.5 min 并行）。
- **24-seed 确定性 raw（无 SCA）**：

| run | raw served Mbps | 可行率 | raw/E1 | pcf | rho |
|---|---:|---:|---:|---:|---:|
| scratch（选定 `runs/ordinary_static/ckpt_best.pt`） | **530.44** | 24/24 | 0.325 | 0.645（内点） | 0.250 |
| warm | 514.41 | 24/24 | 0.317 | 0.950（饱和） | 0.250 |

- raw 动作仍卡在 MRT/RZF 混合子空间：β/α 饱和为 one-hot、ρ 全部贴 0.25；粗网格启发式最好也只有 ~466 Mbps。DRL raw 已是 E2 的 2.3×，但只有 E1 的 32.5%。
- 诊断：warm 的 raw 输出经 SCA 单起点精修可得 1601.3 Mbps（0.981×E1），scratch 0.933×E1；raw 排序 ≠ 精修排序。

### 普通 κ=0 静态残差动作（`residual-static-action`，2026-12-23）

- `configs/drl_ordinary_residual.yaml`、`scripts/train_ordinary_residual*.py`：在现有动作上追加 72 维复数残差（`beam_residual_scale=0.5`，25→97 维），从零与从静态 warm-start 各训练500 iter。
- held-out 24 seeds：残差 scratch **536.0 Mbps**（仅 +5.5 Mbps vs 530.4，配对 p=0.82，不显著）、warm 524.5 Mbps（反而 −5.9）。残差确实被使用（活跃私有波束偏转约6–8°），但 β/ρ 仍饱和、有效自由度过低。
- 结论：单纯加残差动作不解决问题；需要结构化先验/显式活跃集/可行性层。详见 `results/ordinary_residual_eval.json`、`ordinary_residual_notes.md`。

> **方法论更正（2026-12-23）**：下述“结构化 ZF 活跃集选择器（1219.9 Mbps）”是**读取 SCA 教师解后反推的结构化候选族 + 用 SCA 候选速率软标签训练的监督选择器**，不是由任务奖励驱动的 DRL；推理中还用闭式 ZF/水注/二分及枚举候选，含有数学优化成分。它只能作为“SCA 解结构分析/学习型加速器”的探索，**不能作为 DRL 替代 SCA 的证据**，也不应与其他纯 DRL 结果直接比较。同理，后文 `ordinary_dynamic_v1_heur_pc080` 的先验 p_c=0.80 来自在 eval episodes0–3 上的试探，亦非干净的未见测试，只能作诊断。纯奖励驱动、不读 SCA 解的 DRL 结果仍是 poor（约 0.32×E1 / 动态高负载丢包 60%+）。

### 普通 κ=0 完整波束学习：v1 监督模仿与 v2 结构化 ZF 活跃集（`ordinary-fullbeam` / `fullbeam-arch-v2`）

**v1 端到端监督模仿（负结果）**：
- `hdrl/fullbeam_policy_ordinary.py` 等，teacher 2-start SCA≈1590.8 Mbps；
- `equiv_v1` held-out raw 572.1 Mbps（0.351×E1）、可行100%；动态 24ep 仅 398.7 Mbps、drop57.1%、reward−139；
- `topk_v2` raw 639.3 Mbps但仅62.5%可行；样本从300加到2000没有解决泛化。

**v2 关键结构发现（`ordinary_fullbeam_v2_NOTES.md`）**：teacher 解几乎总是
- ρ≡0.25；约4个活跃私有流，公共流功率占~18–29%；
- 活跃集 S 的私有波束方向精确等于 ZF 波束 `normalize_rows(inv(h_S^H)^T)`，|S|=M=4；
- 私有功率近似水注；公共波束为 √g0 加权 MRT 和，功率刚好补足非活跃用户的 QoS 缺口。

据此设计**闭式候选族 + 学习式活跃集选择器**（推理完全不用 SCA、不迭代）：
- 枚举 C(8,4)=70 个活跃集；每个候选由闭式 ZF 方向、水注私有功率、加权 MRT 公共波束、一维二分求最小公共功率构成（无参数 oracle 族）；
- 无参数 oracle：held-out 3000–3023 raw **1559.3 Mbps**、100%可行、0.9554×E1、1.038×2-start teacher；
- 学习选择器 `SubsetSelectorMLP`（77→128→128→70，36,038参数；KL软标签训练）：held-out raw **1219.9 Mbps**、100%可行、**0.7429×E1**、0.816×teacher。相比旧 `equiv_v1` 572.1 Mbps 提升 **2.13×**，首次达到0.6×E1门槛以上。
- 缺口主要来自70选1的离散活跃集选择（验证top-1命中~6%，学习器达oracle的83.7%）。仍是静态单时隙、监督式选择器（不是端到端RL）；下一步可做：队列/截止期条件下的学习活跃集选择并接动态 MDP，或直接在候选集上用策略梯度/分类改进。
- 代码 `hdrl/fullbeam_policy_v2.py`、`scripts/train_fullbeam_v2.py`、`scripts/eval_fullbeam_v2.py`；结果 `results/ordinary_fullbeam_v2_summary.json`、`ordinary_fullbeam_v2_static_zfsel_v1.json`、`ordinary_fullbeam_v2_static_zforacle.json`。

### 普通 κ=0 动态 DRL 训练（`ordinary-dynamic-drl`）

- 新增 `scripts/train_ordinary_dynamic.py`；v2 warm-start 形状验证通过，但静态 lower head 饱和（预-sigmoid ~13、β/α one-hot），官方配置直训 181 iter 仅 ~185 Mbps、drop 0.67 → 早停；改为 warm-start 后重置饱和 lower head/log_std 再 PPO。
- 最佳 run `runs/ordinary_dynamic_v1_heur_pc080`（seed0，220 iter，180s；lower head 以 p_c=0.80、mix≈0、β/α uniform 的结构先验初始化，推理纯 DRL 无 SCA）。
- **24 独立 eval episodes（env7000+、h2700000+、arrival3700000+）**：served **266.2 Mbps**，drop_ratio_mean **59.23%**，reward **−118.37**，feasible 1.000，episodes≤1% **0/24**，worst-user pooled drop **79.98%**。
- 同 episodes0–3 公平对照：

| 方法 | served Mbps | drop ratio | reward | feasible |
|---|---:|---:|---:|---:|
| myopic SCA 3-start | 900.6 | 6.86% | +3.50 | 100% |
| urgency-aware grid | 321.6 | 53.67% | −105.69 | 100% |
| ordinary dynamic DRL | 271.8 | 58.38% | −116.46 | 100% |
| frozen static initialization | 186.3 | 67.23% | — | — |

- 其它初始化/学习率变体同样 175–256 Mbps、drop 60–68%。诊断：结构化动作族 `(p_c,β,α,mix)→MRT/RZF` 固定启发式在360组网格中最好仅238.8 Mbps，而 urgency-aware 321.6；**当前动作参数化可能根本无法表达 SCA 所需的逐用户波束方向**，这是 DRL 上不去的结构性原因，不是简单训练不足。
- 详细结果：`results/ordinary_dynamic_eval.json`、`runs/ordinary_dynamic_eval_scripts/notes.md`。

### 当前结论（诚实）

1. 换回普通 κ=0 + 高负载后，DRL 的短处完全暴露：静态/动态 raw 都只有 SCA 的 ~0.2–0.35×，高负载动态丢包 ~59%，远不能替代数学方法。
2. 现有分层策略限制在 MRT/RZF 混合子空间，且 β/α/ρ 饱和到角点；关键瓶颈是**动作空间表达力 + 可行性约束**，不是简单增加训练时间。
3. 完整复波束监督预训练有过提升（572 Mbps vs 530），但可行性泛化差且仍远低于 SCA（1634）；暂不值得沿纯 MLP 继续加码。
4. 下一步若要做“替代”，需要结构化设计：SCA 活跃集/可行性投影作为动作层、可微分层/展开优化、或更强有约束的 actor；在未达到前应保留“学习辅助/快速近似”的定位，不能宣称替代。

## 已归档：κ=0.5 共享语义动态版本（2026-12-23，不再作为普通 RSMA 主结果）

静态单步 PPO 只能冻结在 p_c≈0.95、ρ≈0.25 的边界，无法体现序贯决策优势。为此新增最小动态 URLLC 版本，**推理阶段不调用 SCA**：

- `hdrl/dynamic_env.py`：T=20 时隙（0.5 ms/时隙），信道方向按 AR(1)（ρ=0.8）演化；每用户平均到达 50 Mbps（0.5 ms 内 Poisson 粒度 1 kbit），有限队列、FIFO 服务，超过 4 个时隙未送完的剩余量记截止期丢包；奖励 = 已服务语义速率/1000 − 10×丢包速率/1000 − 不可行/队列积压惩罚。
- `hdrl/dynamic_ppo.py`：多步 GAE 的 CTDE PPO，MLP 分层策略；可从 `runs/main_v3/ckpt_best.pt` 的 MLP 权重迁移初始化。
- `configs/drl_urllc_dynamic.yaml`：主 cell 为 $(8,4)$、η=0.6、κ=0.5、s̄=50 Mbps。
- `scripts/train_dynamic.py`、`scripts/evaluate_dynamic.py`：训练与独立评估。
- 改进版 `hdrl/dynamic_ppo_v2.py`、`scripts/train_dynamic_v2.py` 及 `configs/drl_urllc_dynamic_v2*.yaml`：熵系数校正、拉格朗日丢包约束、到达率课程、余弦学习率退火等对照。完整分析见 `runs/dynamic_v2_analysis/REPORT.md` 与 `results/dynamic_v2_summary.json`。

### 动态版本结果（不调用 SCA，独立评估 seeds 7000+）

24-episode 主结果：

| 方法 | served (Mbps) | drop ratio | ≤1% 的 episode | reward | feasible steps |
|---|---:|---:|---:|---:|---:|
| dynamic_v1 best | 367.6 | 1.27% | 19/24 | 4.513 | 88.3% |
| v2c_curr seed0（到达率课程） | 373.6 | 0.59% | 19/24 | 5.401 | 89.8% |
| v2d_lr seed0（余弦 LR） | 372.0 | 0.88% | 21/24 | 4.979 | 88.7% |
| 冻结静态初始化（未动态训练） | 343.0 | 4.44% | 3/24 | 1.420 | 88.1% |
| 常数边界动作 p_c=0.95, ρ=0.25 | 324.0 | 5.62% | 3/24 | 0.497 | 91.0% |

**鲁棒性检查（240 episodes，同分布扩展）**：

| run | reward | served (Mbps) | drop ratio | ≤1% episodes |
|---|---:|---:|---:|---:|
| dynamic_v1 best | 4.426 | 365.8 | 1.24% | 172/240 (71.7%) |
| v2c_curr seed0 | 4.655 | 369.8 | 1.15% | 153/240 (63.7%) |
| **v2d_lr seed0** | **5.109** | **372.7** | **0.67%** | **200/240 (83.3%)** |
| v2d_lr seed1 | 4.007 | 362.1 | 1.62% | 145/240 (60.4%) |

- v2d_lr seed0 是单一最佳配置：96-ep served 374.0、drop 0.65%、81/96 ≤1%；240-ep 较 v1 reward +15.4%、drop 1.24%→0.67%、≤1% 由 71.7%→83.3%，且 10 个 24-ep 分块中 9 个 reward 高于 v1。
- 但 **seed1 未复现**（240-ep reward 4.007、drop 1.62%），两训练种子平均仅比 v1 高约 3%。因此只能表述为“有希望的单次配置”，尚不能称为稳定优于 v1。
- 负结果：单纯修熵系数（v2a）在 240-ep 反而弱于 v1；拉格朗日丢包约束（v2b）未把 drop 压到 1% 且牺牲吞吐；v2c 对种子敏感。
- 确定性执行时 p_c 仍然全部饱和在 0.95，ρ 在 67%–100% 的步骤饱和在 0.25；有效变化主要来自 β/α/mix 的分配平衡，距离真正的队列驱动自适应仍有差距。

### 与数学/启发式基线比较（8 episodes，同一评估 seeds）

`scripts/benchmark_dynamic_baselines.py` 在同一组 8 个独立 episode 上给出：

| 方法 | reward | served (Mbps) | drop ratio | ≤1% | feasible |
|---|---:|---:|---:|---:|---:|
| urgency-aware grid（启发式） | 7.936 | 397.1 | 0.000% | 8/8 | 100% |
| myopic SCA 3-start | 7.525 | 388.2 | 0.248% | 8/8 | 100% |
| dynamic DRL v2d_lr（直接动作） | 6.038 | 378.1 | 0.072% | 8/8 | 90.6% |
| dynamic DRL v1 | 5.667 | 370.6 | 0.216% | 7/8 | 90.0% |
| frozen static initialization | 3.250 | 352.9 | 3.132% | 1/8 | 91.9% |
| constant p_c=0.95, ρ=0.25 | 0.434 | 324.7 | 5.755% | 3/8 | 91.3% |

结论：
1. 动态训练相对冻结初始化是明确有效的：v2d_lr 的 served 高约 7.2%，drop 由 3.13% 降至 0.072%，reward 由 3.25 提升到 6.04。
2. 但相对两种数学/启发式基线仍有明显差距：urgency-aware grid 与 myopic SCA 的 served 与 reward 都高于 DRL；DRL 的 drop 更低但吞吐更低，综合奖励仍落后。不能声称已替代数学方法。
3. 当前动作仍为 MRT/RZF 混合子空间（25 维，无残差），且 8-episode SCA 比较样本较小；`results/dynamic_baselines_n8.json` 与 `dynamic_baselines_n8_v2d.json` 保留逐 episode 明细。

### 未完成的完整波束探索

`hdrl/fullbeam_policy.py`、`scripts/pretrain_fullbeam.py`、`scripts/eval_fullbeam.py` 尝试了用 SCA 离线专家数据做监督预训练以直接输出完整复波束。已生成 300 训练/48 验证样本（teacher mean ≈1926 Mbps），但 MLP 模仿策略在验证集仅 476.5 Mbps（可行率 100%），远低于专家，也未完成与动态环境的结合；**该分支仅保留为探索脚本，不作为结论**。

## 运行（在 drl/ 目录下）

```powershell
# 冒烟测试（约 1-2 分钟）
..\envs\rsma_sem\python.exe scripts\smoke_test.py

# 训练（看门狗守护；崩溃自动 --resume 重启）
..\envs\rsma_sem\python.exe scripts\supervisor.py --run main --deadline "2026-12-22 11:00"

# 评估（自动先生成/复用专家缓存，然后对比）
..\envs\rsma_sem\python.exe scripts\evaluate.py --cfg configs\drl_default.yaml

# 增量实验：注意力+早停（或 MLP+早停），同样走看门狗
..\envs\rsma_sem\python.exe scripts\supervisor.py --run main_attn --deadline "2026-12-22 16:00" --train-extra "--cfg configs\drl_attn_main.yaml"
..\envs\rsma_sem\python.exe scripts\evaluate.py --cfg configs\drl_attn_main.yaml --n-starts 3 --out-suffix _n3
```

## 对比口径（全部同 seed 3000-3023、同信道、同 evaluate_rsma_b）

| 方法 | 说明 |
|---|---|
| E1 | 主线多起点 Alg1↔SCA-B 专家（12 起点 = MRT×3 ρc + RZF×3 ρc × ρ0∈{0.25,0.55}） |
| E2 | 同 12 个起始 W 直接精确评估取最优（无 SCA；与 DRL 原始策略**同子空间**的公平对照） |
| DRL_raw | 分层策略确定性前向（无 SCA） |
| DRL+SCA | DRL 的 (ρ, W) 作为**单起点**跑同款 Alg1↔SCA-B lineage（比初始化质量） |

诚实门槛：**DRL+SCA / E1 ≥ 0.95**（mean-of-ratio）且可行率不低于专家
→ PASS；否则 FAIL，如实写"试了什么、数据、为什么不行"，不硬凑。

## 跨 cell 汇总（24 seeds 3000-3023；主 cell 行为全修复版 main_v3）

| cell | DRL+SCA n=1 / E1 | n=3 / E1 | DRL 可行率 | E1_single / E1（可行率） | 结论 |
|---|---|---|---|---|---|
| 过载 (8,4) κ=0.5（main_v3） | 0.9795 [0.960,0.998] | **0.9951** [0.976,1.014] | 100% | 0.904（83%） | PASS |
| 过载 (8,4) κ=0.25 | 0.9796 [0.960,0.999] | **0.9957** [0.971,1.021] | 100% | 0.867（92%） | PASS |
| 轻载 (4,8) κ=0.25 | 0.9803 [0.959,0.995] | **0.9864** [0.968,0.996] | 100% | 0.906（**29%**） | PASS |
| 主 cell holdout 4000-4023 | 0.983（n=1，预修复版） | **1.0192** [0.993,1.046] | 100% | 0.913（92%） | PASS |

统一读法（条件性结论，限各 cell 参数与求解设置）：
1. **best-of-3 学习型起点稳定达到 12 固定起点专家的 98.6-100.7%**，且 24/24 全可行；
   SCA lineage 计算量 12→3 条（1/4）。
2. **固定单起点（E1_single）在三个 cell 上分别失败 17%/8%/71%**——轻载格最惨
   （MRT ρc=0.20 起点对 (4,8) 几乎全灭）；DRL 起点零失败。即"选哪个起点"
   本身是个 cell 相关难题，而学习型起点跨 cell 稳健。
3. DRL_raw 作为 anytime 解：三个 cell 均 100% 可行（n=1 确定性动作），
   1.5-2.9× 于 E2（主线原始多起点族的最优可行值）。

## 最终结论（2026-12-22 05:30，全部条件性结论）

回答最初的问题"**主线能不能换成 DRL（分层多智能体）求解**"：

1. **能，且值得——但角色是"起点发现器 + 可行性保障器"，不是替代 SCA 的求解器**。
   在与 主线完全相同的模型、参数、评估器与 seed 下，分层双智能体 PPO 学到的
   起点使 **3 条 SCA lineage 达到 12 条固定起点专家的 98.6-101.9%**（三 cell
   + holdout），全部 100% 可行；单起点（1 条 lineage）也稳定在 97.9-98.4%。
   SCA 计算量降至 1/12-1/4，且不损失可行性。
2. **直接用 DRL 替代 SCA 做求解器不行**：DRL_raw 只有 E1 的 20-31%（动作
   子空间受限），且按 raw 奖励训练会收敛到精修不友好的角点解（发现 1）。
   "半数学半 DRL"（DRL 出起点/可行性，SCA 出精度）是本问题上的正确分工。
3. **方法论教训（对同类"学习初始化"工作普适）**：checkpoint 必须按
   **精修后价值**选择，且选择准则必须**把精修失败记为零分**——两个教训都
   由本目录的负结果（0.59×E1、75% 可行率）实证并修复（main_v3 全 PASS）。
4. 所有结论限定于：主线的静态单步问题设定、MRT/RZF 功率子空间、三 cell
   参数、24+24 seeds、本求解设置；不称普适成立。

> **重要更正（2026-12-23）**：原 `AttentionGaussianPolicy._encode` 对 lower 输入按 `[逐用户状态, ρ, 全局5]` 解读，而 `env.lower_obs` 实际返回 `[逐用户状态, 全局5, ρ]`，两者错位。已修复 `hdrl/agents.py` 的布局解析。因此历史 `runs/main_attn`、`runs/main_rich` 及其 `eval_*attn*`、`eval_*rich*` 结果均由有缺陷的注意力输入产生，**仅保留作历史记录，不再作为 Attention 或增强动作的结论依据**；需重新训练后再评估。MLP 系列结果（main_v3/early-stop 等）不受影响，本文动态 URLLC 实验使用 MLP。

## 增量优化（2026-12-22 下午）：早停 + 注意力策略（不改任何假设）

按用户要求只改 DRL 侧训练/表征，**不改动作空间、不改观测特征、不改 PC_MAX=0.95、
不改奖励、不改任何 主线建模/实验参数假设**：

- **早停**（`hdrl/ppo.py`）：配置 `early_stop_patience`（连续多少次 `val_refine`
  未刷新即停）与 `early_stop_min_iters`（默认 0=关闭，向后兼容）；best 仍按
  `val_refine`、失败记 0 分。checkpoint 记录 `best_iter`/`stale_val_checks`。
- **注意力策略**（`hdrl/agents.py`）：`AttentionGaussianPolicy`——同样的观测布局
  下把每用户 3 个特征（下层再加 ρ）作为 K 个 token，CLS + 多头自注意力编码
  （K=8 时序列长度 9；d_model=64、4 头），上/下层各自输出原维度高斯均值；
  log_std、log-prob、熵、动作变换与 MLP 版完全一致。旧 checkpoint 仍按 mlp
  加载（configs 默认 `arch: mlp`）。
- 配置：`configs/drl_attn_main.yaml`（主 cell + attention + 早停）、
  `configs/drl_main_es.yaml`（主 cell + MLP + 早停对照）。
- 冒烟测试扩展到 **12/12 PASS**（新增注意力前向/反传、早停逻辑、信道观测与复数波束残差动作）。

### 结果（同主 cell、同训练种子、同评估 seeds 3000-3023 / holdout 4000-4023）

> 注意：Attention 行（`main_attn`）及后续 `main_rich` 受上述输入布局缺陷影响，结果作废；MLP 行（`main_v3`、`main_es`）仍有效。

| 实验 | 架构 | 早停 | best / 实际停止 iter | 训练耗时 | n=1 / E1 | n=3 / E1 | holdout n=3 / E1 |
|---|---|---|---|---|---|---|---|
| `runs/main_v3`（原） | MLP | 关 | 230 / 1500 | 2900s | 0.9795 | 0.9951 | 1.0192 |
| `runs/main_es`（新对照） | MLP | patience=25 | 230 / **480** | **1015s（-65%）** | **0.9795**（与 v3 同） | —（同 best checkpoint） | — |
| `runs/main_attn`（新） | Attention | patience=25 | 110 / **360** | **860s（-70%）** | **0.9811** | **0.9996** | **1.0106** |

读法（诚实解读）：
1. **早停是明确收益**：`main_es` 在 iter 480 自动停止（best 仍为 iter 230），
   训练时间 2900s→1015s（省 65%），n=1 评估与 `main_v3` 完全相同（0.9795），
   没有任何精度损失；`main_attn` 同样受益（iter 360 停止，860s）。
2. **注意力目前没有统计显著提升**：main n=1 +0.16pp、n=3 +0.45pp，但
   holdout n=3 1.0106 vs 1.0192（-0.86pp），bootstrap CI 都包含 1 且相互重叠——
   只能读作“与 MLP 相当”，不能宣称超过。注意力确定性动作在 24 个 seed 上
   同样是 `p_c=0.95、ρ=0.25`（与 MLP 相同的边界常数），**没有打破策略塌缩**；
   它只是多了一个可选的表征后端，暂未带来更好结果。
3. **假设未变**：动作空间（PC_MAX=0.95）、观测特征（每用户 3 特征+全局 5）、
   奖励、约束、专家基线与评估协议全部与 `main_v3` 相同；变化仅在网络编码器
   （MLP→Attention）与训练停止规则（固定 1500→val_refine 早停）。

产物：`runs/main_es`、`runs/main_attn`；`results/eval_main_es.json`、
`results/eval_main_attn.json`、`eval_main_attn_n3.json`、`eval_main_attn_holdout.json`；
图：`figures/train_curve_main_es.png`、`train_curve_main_attn.png`、
`eval_main_es_compare.png`、`eval_main_attn_compare.png`、
`eval_main_attn_n3_compare.png`、`eval_main_attn_holdout_compare.png`。

## 已作废实验：增强观测与复数波束残差动作（受注意力输入布局缺陷影响）

配置 `configs/drl_rich_main.yaml` 在 `main_v3` 的 PPO 设置上进一步加入：
- `obs_mode=channel`：在原观测（每用户 3 特征 + 全局 5 特征）基础上追加归一化复信道方向的实部与虚部（共 $2M$ 维）；
- `beam_residual_scale=0.35`：在原有 MRT/RZF 功率分配动作之外，增加每波束 $(K+1)\times 2M$ 维复数残差方向修正，并通过归一化保持总发射功率精确不变；
- 网络采用注意力编码器与早停，其余参数、约束与评估协议与主实验一致。

主 cell 结果（`runs/main_rich`，best iter 80，24 seeds）：

| 指标 | n=1 | n=3 | holdout n=3 |
|---|---:|---:|---:|
| DRL+SCA / E1 | 0.9586 | 1.0097 | 1.0288 |
| DRL+SCA 可行率 | 100% | 100% | 100% |
| DRL_raw 可行率 | 87.5% | 100% | 100% |

在单起点设置下，增强动作的均值略低于原 `main_v3`（0.9586 对 0.9795）；在 best-of-3 与独立 holdout 上则分别达到 1.0097 与 1.0288。该结果表明扩展动作空间具有潜力，但其对初始化质量的影响仍依赖于采样预算，不能据此宣称其稳定优于原始 MRT/RZF 动作子空间。相关报告为 `results/eval_main_rich{,_n3,_holdout}.json`。

## 结果（分 cell 明细）

### 主 cell（K=8, M=4 过载、η=0.6、κ=0.5、s̄=50M，24 seeds 3000-3023）

**发现 1（负结果，重要）：raw 最优 ≠ SCA 精修友好。**
按原始奖励（sum_c）选出的最优策略（iter 1490）收敛到**常数角点动作**：
所有 seed 上 ρ=0.812、p_c=0.95（近 NOMA 解）。该解在 MRT/RZF 功率子空间内
自洽（原始 740 Mbps、100% 可行、3× 优于全部 12 个原始多起点——后者 92% 不可行），
但其作为 SCA 单起点初始化只达专家 E1 的 **0.59×**；而训练早期（iter 60）的
"近 MRT 均匀"策略精修达 **0.97×E1**。教训：若 DRL 的角色是初始化器，
checkpoint 必须按**精修后价值**选择（本目录 `ppo.select_by=refine`），
不能按原始奖励选择。

**发现 2：分层策略是可行性与 anytime 解的有效来源。**
（以下为按 raw 奖励选择的 iter-1490 角点策略的原始性能；refine 选择的
iter-20 策略 raw 只有 380 Mbps/58% 可行——两版分工见发现 4。）
- DRL_raw（一次前向推理，~1ms）：**100% 可行**（24/24），mean 740 Mbps；
- E2（主线的 12 个 MRT/RZF 原始起点）：仅 8% 可行（2/24），mean 253 Mbps；
- 即：在 κ=0.5 过载格，主线的整套多起点**原始**起点几乎全部不可行，
  而学习到的 (ρ, p_c, β, α, γ) 策略能逐信道给出可行解——
  这正是"DRL 作为快速可行 anytime 解"的价值。

**发现 3（主结果）：DRL 发现的起点族 + SCA 单起点 ≈ 12 起点专家。**
训练 1500 iters 后按"精修后价值"选出 ckpt_best（iter 20，refine-val 2053.6 Mbps）。
其确定性动作形态：ρ=0.25（全员贴下界，与 主线实测最优一致）、p_c≈0.83±0.03——
**这个公共流功率占比远超 主线手工起点族 PC_INITS={0.01, 0.20, 0.40}**，
即一种"NOMA 倾斜的 MRT/RZF 混合起点"（主线从未尝试过的起点族），且 SCA 从它
出发收敛极好。24 seeds 全套对比（mean-of-ratio，全部同 seed 同信道同评估器）：

| 方法（每 seed 消耗 lineage 数） | 主 seeds 3000-3023 | holdout 4000-4023 | 可行率（主/holdout） |
|---|---|---|---|
| E1：12 固定起点专家（~7.5s/seed） | 1.000 | 1.000 | 100% / 100% |
| E1_single：固定 MRT ρc=0.20 单起点 | 0.904 | 0.913 | 83% / 92% |
| DRL 冻结常数起点（p_c=0.83, ρ=0.25，单 lineage，~1.8s/seed） | 0.982 | 0.972 | 100% / 100% |
| DRL 自适应单起点（n=1） | **0.984** | **0.983** | 100% / 100% |
| DRL 自适应 3 起点（best-of-3，~5.1s/seed） | **0.989** | **1.007** | 100% / 100% |

三条读法（全部条件性结论，限本 cell/参数/求解设置）：
1. **单起点效率**：DRL 单起点达到 12 起点专家的 98.4%（主）/98.3%（holdout），
   SCA 计算量 1/12（1.8s vs 7.5s per seed）；best-of-3 达 98.9%/100.7%。
2. **起点发现**：价值主要来自**学到的起点族本身**（冻结常数也有 0.98/0.97）——
   p_c≈0.83 的混合起点在 主线手工起点族之外、且远好于其中任何固定单起点
   （1.21×E1_single，且 E1_single 在 17%/8% 的 seed 上完全失败）。
3. **自适应的边际增益**：在未见过的 holdout 信道上自适应（0.983）> 冻结（0.972），
   best-of-3（1.007）> 单起点——自适应与采样多样性各有 ~1-3% 的真实但有限的增益。
   （本节数字来自预修复 runs/main；全修复 main_v3 同水平：0.980/0.995/1.019。）

**发现 4：raw 选择的策略作为 anytime 解仍有独立价值（归档对照）。**
按 raw 奖励选出的 iter-1490 策略（角点解）：DRL_raw=740 Mbps、**100% 可行**、
1.66×E2——远超 12 个原始多起点（E2 仅 8% 可行、253 Mbps）。作为"不跑 SCA 的
快速可行解"有独立价值，但其精修仅 0.59×E1（见发现 1）。两版对照完整保留：
`results/eval_main_rawselected.json`（角点）vs `results/eval_main.json`（refine 选择）。

- 训练曲线：figures/train_curve_main.png
- 对比图：figures/eval_main_compare.png（主）、eval_main_n3_compare.png（best-of-3）、
  eval_main_holdout_compare.png（holdout）
- 报告：results/eval_main{,_n3,_holdout,_holdout_n1,_rawselected,_drconst,_drconst_holdout}.json

### 稳健性链条：main（预修复）→ main_v2（暴露选择缺陷）→ main_v3（修复确认）

- **runs/main**（上表"主"列）：预修复代码（熵正则无梯度 + val 种子轻度重叠），
  结果 n=1 0.984 / n=3 0.989 / holdout 1.007，全 100% 可行——但实现有两处
  MAJOR 偏差（见审查节），不能单独作为最终结论。
- **runs/main_v2**（修复熵 + val 隔离后的重跑）：n=1 0.9818（mean-of-ratio，
  仅可行 seed 对）、**但精修可行率掉到 75%**（6/24 seed 的单起点 lineage
  找不到可行解）；n=3 = 0.9438（FAIL）；holdout n=3 = 1.0010（PASS）。
  混合结果——根因：`validate_refine` 对失败的 lineage **跳过而非罚零**，
  选择准则不惩罚"精修失败"，于是选出"幸存者均值高、部分 seed 必失败"的
  checkpoint。这是选择准则的第二个缺陷（第一个是 raw vs refine）。
- **runs/main_v3**（选择准则二次修复：精修失败记 0 分，全修复版）：
  **n=1 = 0.9795×E1（100% 可行）、n=3 = 0.9951×E1（100% 可行）、
  holdout n=3 = 1.0192×E1 [0.993, 1.046]（100% 可行）——三项全 PASS**，
  且 DRL_raw 可行率回升到 96%（n=1）/100%（n=3）。与预修复版 runs/main 的
  0.984/0.989/1.007 同水平——**结论对两处实现修复稳健**。
  报告：results/eval_main_v3{,_n3,_holdout}.json；
  图：figures/train_curve_main_v3.png、eval_main_v3{,_n3,_holdout}_compare.png。

**这暴露了一个普适教训**：DRL 作为 SCA 初始化器的评估里，"均值高"与
"不失败"是两个独立目标——选择准则必须同时惩罚失败率，否则在难 seed 上
策略会静默退化。主线自己的多起点（E1）通过"12 条 lineage 取最优"天然
规避了这个问题；单起点方案必须显式处理。

### κ=0.25 cell（K=8, M=4 过载、η=0.6、κ=0.25、s̄=50M）

- E1 mean 1822.9 Mbps；E1_single 1581.2（92% 可行）；E2 268.6（71% 可行）
- DRL+SCA：n=1 = 1784.2 Mbps（0.9796×E1），n=3 = **0.9957×E1**，均 100% 可行
- DRL_raw：389.0 Mbps，100% 可行（n=1 确定性），1.54×E2
- 图：figures/train_curve_k025.png、eval_k025{,_n3}_compare.png
- 报告：results/eval_k025{,_n3}.json

### 轻载 cell（K=4, M=8 轻载、η=0.6、κ=0.25、s̄=50M）

- E1 mean 1962.1 Mbps；E1_single 1637.2（**仅 29% 可行**）；E2 254.9（75% 可行）
- DRL+SCA：n=1 = 1927.0 Mbps（0.9803×E1），n=3 = **0.9864×E1**，均 100% 可行
- DRL_raw：597.1 Mbps，**100% 可行**，2.86×E2——轻载格上 DRL 原始策略
  本身就是高质量的 anytime 解（E2 只有 75% 可行）
- 图：figures/train_curve_light48.png、eval_light48{,_n3}_compare.png
- 报告：results/eval_light48{,_n3}.json

## 诚实性与代码审查（2026-12-22 02:34，独立审查员）

结论：**无 CRITICAL 问题，评估口径与 主线逐位一致、评估 seed 无泄漏、PPO 数学正确**。
发现的偏差与处置（全部已修复并重跑受影响的训练）：

| 级别 | 发现 | 处置 |
|---|---|---|
| MAJOR-1 | 熵正则经 `.item()` 脱离计算图 → `ent_coef=0.005` 实际无梯度（等价未启用） | 已修（`agents.py` 返回张量）；主 cell 用修复版重跑 `main_v2` 验证稳健性 |
| MAJOR-2 | 验证信道与训练信道部分重叠（训练 env seed 5000+i 在 i=1000..1063 时与 val 6000+ 的**大尺度 g0 相同**、方向不同；完整 (g0,方向) 对从不重合）→ ckpt 选择轻度乐观 | 已修（val 种子挪至 9000000+/9100000+，与训练 5000..2.25M 永不相交）；**评估 seed 3000-3023/4000-4023 全程无泄漏**（重点核验通过） |
| MINOR | supervisor 重启不校验 cfg（跨 cell 静默续训风险）；DRL_raw 均值口径与 E1/E2 不一致；E2 起点按 v1 功率预算构造（与 主线实际多起点协议一致，κ>0 时偏保守 → DRL_raw_over_E2 略偏袒 DRL，已如实标注）；ref_v=None 回退混尺度；make_figures 空列表 | 均已修复或如实标注 |

**口径备注**：DRL_raw 的 mean 为可行 episode 口径（与 E1/E2 一致）；
`DRL_raw_over_E1/E2` 比值含全部 24 行的数值（不可行 episode 也有诊断性 sum_c），
略低估 raw——主门槛 `DRL_SCA_over_E1` 不受影响。E2 按 主线自己的多起点协议构造
（v1 功率预算），非 B 口径重构造——保持与 主线实验的可比性。

**运行溯源**：
- `runs/main_v3`：**主 cell 旗舰结果**（全修复版：熵正则生效 + val 隔离 + 失败罚零选择）；
- `runs/main`：预修复版（两处 MAJOR 偏差，数字与 v3 同水平，作为稳健性对照保留）；
- `runs/main_v2`：修复#1 后暴露选择缺陷#2 的中间版（n=3 FAIL 0.944，见稳健性链条）；
- `runs/k025`、`runs/light48`：修复版训练（含熵正则 + val 隔离；选择准则修复#2
  在其之后引入——两 cell 的 ckpt_best 由旧选择准则选出，但其精修可行率实测均为
  100%，未受该缺陷影响）；
- `runs/main_rawselected`：按 raw 奖励选择的角点策略（发现 1/2 的归档对照）。

## 局限（诚实记录）

1. **per-cell 策略**：网络输入按固定 K 设计，主 cell 为 (8,4)；已加入固定 K 的
   token 自注意力编码器作为可选架构，但跨 K（变长用户数）的 Attention/GNN 泛化尚未做。
2. **子空间受限**：DRL 在 MRT/RZF 方向的功率/混合子空间内决策（不含任意复波束成形），
   其上限是"子空间最优 + 单起点 SCA 精修"，不是全空间最优。
3. **静态单步 episode**：与 主线一致的一次性优化，不是时变 MDP；DRL 的价值在
   推理速度与初始化质量，不在序贯决策。
4. **ρ_c 固定 0.25**、s̄/κ 为扫描参数——与 主线设定一致，不改建模假设。
5. 训练信道（env seed 5000+，h seed 710000+）与评估信道（3000-3023）严格隔离；
   holdout 4000-4023 已用于主 cell 的独立复验（见跨 cell 汇总表），
   修复版训练（k025/light48/main_v2）的验证集种子亦已与训练种子隔离。
6. **多起点对比的非对称性**：E1 的 12 起点为 主线手工设计的固定族；DRL 的
   n>1 起点来自同一策略的随机采样（共享网络）。二者的"多样性"来源不同，
   对比在"同样跑 N 条 lineage 的总预算"意义上公平，但族结构不同。
