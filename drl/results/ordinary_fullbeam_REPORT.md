# 普通 PSCom-RSMA (κ=0) 完整复波束监督预训练 —— 结果汇总（ordinary_fullbeam）

时间：2026-12-23。任务：把 κ=0.5 的完整复波束监督预训练尝试迁移到普通 RSMA（κ=0）。
**未修改**任何既有 `fullbeam_*`（κ=0.5）文件、`dynamic_env.py`、`agents.py`、`README.md` 或既有结果；
仅新增 `hdrl/fullbeam_policy_ordinary.py`、`scripts/pretrain_fullbeam_ordinary.py`、
`scripts/eval_fullbeam_ordinary.py`，产物写到 `results/ordinary_fullbeam_*` 与 `runs/ordinary_fullbeam_*`。

## 1. 口径与参照（同一 κ=0 评估器: evaluate_rsma_b(kappa=0)）

| 参照 | 均值 (Mbps) | 说明 / 来源 |
|---|---:|---|
| E1（12 起点多起点 SCA） | **1634.0** [1579.1, 1690.9] | seeds 3000-3023, `results/ordinary_capacity.json`（既有 teammate 结果） |
| E2（12 起点原始评估最优，无 SCA） | 231.1 | 同上 |
| 本实验 teacher（2 起点 MRT/RZF@rho_c=.40, rho0=.25，取优） | 1590.8 [1469.4, 1683.2] | seeds 3000-3023 重算缓存 `results/ordinary_fullbeam_teacher_2start.json`；teacher/E1=0.9718 |
| 教师（训练集） | 1609.6 (n=300) / 1610.3 (n=2000) | 本实验离线数据 |
| 教师（验证集） | 1590.6 (n=48) / 1610.1 (n=200) | 本实验离线数据 |
| 旧 MRT/RZF 子空间 DRL_raw（量级参考） | ~400 | 既有报告量级，**本次未重算**（κ=0 未训练旧式 DRL） |

* 数据：离线专家 = `hdrl.expert._lineage`（Alg1↔SCA-B, E_ROUNDS=4）在 canonical h 上跑
  MRT/RZF@rho_c=0.40 两起点取可行最优；教师记录 total semantic rate (`sum_c_mbps`)。
  训练 seeds: env 5000+i / h 710000+i；验证: 6000+j / 800000+j；全部有效（300/300, 48/48, 2000/2000, 200/200）。
  **教师 rho 100% 落在下界 0.25**（rho_all_equal_rho_min_frac=1.0）。
* 教师解结构：约 95.7% 样本有 4 个活跃私有流（其余功率≈0），公共流功率占比均值≈0.229；
  活跃集在用户间近乎任意（按 g0 秩的活跃频率 0.38~0.62；仅 2.7% 等于 top-4 g0），
  活跃私有流方向与 MRT/RZF 均非强对齐（|<d,mrt>|²≈0.53, |<d,rzf>|²≈0.37），
  且解贴着可行边界（r0c≈sum a_lo+~0.01 Mbps）。因此“直接回归教师 W*”的映射带离散任意性且极脆弱。

## 2. 模型结果

| run | arch | 训练样本 | n_params | 验证 raw mean (Mbps) | 验证可行率 | val best epoch | 训练耗时 | 静态 held-out raw mean (3000-3023) | 静态可行率 | raw/E1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **equiv_v1（最佳可用）** | equiv（逐用户共享 encoder/decoder + 置换不变上下文；功率 softmax over K+1, rho head） | 300 | 41,939 | 544.4 (teacher 1590.6) | 0.979 (47/48) | 50 (ft; sup best=20) | 36.0s (sup 17.3 + ft 18.6) | **572.1** CI [533.4, 609.7] | **1.000 (24/24)** | **0.3513** [0.3289,0.3752] |
| topk_v1 | equiv_topk（top-4 g0 活跃私有流 + 公共流 sigmoid 功率 [.05,.6]；直接 rate 损失训练） | 300 | 42,004 | 492.8 | 0.500 | 90 | 24.3s | （未做静态，验证已劣于 equiv_v1） | — | — |
| topk_v2 | equiv_topk（同上，2000 样本） | 2000 | 42,004 | 565.9 | 0.595 | 10 | 114.0s (sup 91.4 + ft 22.6) | 639.3 CI [586.9, 693.0]；仅可行子集 654.0 | 0.625 (15/24) | 0.3965 |

说明：
* `equiv_v1`：两阶段 = 监督模仿教师 (rho*, W*)（best val 280.9 Mbps @epoch 20）+ 精确 κ=0 可微速率微调
  （best val 544.4 Mbps @ft epoch 50；val feasible_frac=0.979）。静态 held-out 24 seeds 100% 可行
  （power_ok / a_feasible / c_min_ok 均 100%），raw mean 572.1 Mbps，2.51× E2，0.351× E1，0.388× 2-start teacher。
  行为诊断：rho 恒为 0.25；pcf = p_c/tx_power 均值 **0.9815**（范围 0.897~0.997），活跃私有流数均值 0.083，
  a_slack 均值 37.1 Mbps —— 策略塌缩到**公共流占满功率的角点解**（类似旧 DRL 的角点解发现），不是教师那种 4 活跃私有流结构；
  因此虽比旧 DRL_raw ~400 Mbps 高约 43%，但远未接近 SCA（~1600）。
* `topk_v2`：raw 均值更高（639.3）但 37.5% held-out seeds **不可行**（a_feasible 失败，共同流速率不足），
  可行子集均值 654.0；作为“可用策略”不如 equiv_v1。两个 topk run 在 rate-only 训练下验证可行率仅 0.50/0.595，
  说明强行锁定 top-4 活跃集 + 公共流功率约束并未解决可行性边界问题。
* 大样本（2000）rate-only topk 训练并未提升 val 可行率；equiv 架构在 300 样本上 sup 模仿即快速过拟合
  （train imitation loss 0.044 而 val imitation loss 1.24），ft 后同样过拟合（train rate 813 vs val 520 at ep300）。
  即：**瓶颈是泛化/可行性边界，不是数据量或参数量**（本实验未及系统调参）。

## 3. 动态评估（仅 equiv_v1，24 episodes）

配置 `configs/drl_urllc_ordinary_hi.yaml`（κ=0, T=20, slot 0.5ms, arrival 160 Mbps/user），
env_seed_base=7000，h_seed_base=2700000，arrival_seed_base=3700000；每时隙 policy_forward_np → step_ctx_w；不跑 PPO / 不跑 SCA。

| 指标 | equiv_v1 | 参照（`results/ordinary_hi_probe.json`，仅 1 episode） |
|---|---:|---:|
| served (Mbps) | **398.7** | myopic SCA 3-start 1043.5；urgency-aware grid 326.0；urgency-proportional 302.8 |
| dropped (Mbps) | 731.5 | myopic SCA 3-start drop 10.35%；urgency grid drop 62.05% |
| drop ratio | **57.11%** | — |
| episodes ≤1% drop | 0/24 | — |
| feasible steps | 99.17% | myopic SCA 100% |
| reward mean | **-139.09** | myopic SCA 3-start -6.18 |

动态结果差：该策略把功率几乎全给公共流、私有速率高度不均（静态仅 ~1 个用户拿到大部分速率，其余接近 c_min），
在每用户 160 Mbps 到达下大量排队超时。**不值得**把它用于动态 ordinary_hi；topk_v1/v2 未做动态评估。

## 4. 结论（诚实）

1. **迁移成功但水平有限**：κ=0 的完整复波束监督预训练（equiv_v1）零样本 raw 572.1 Mbps、24/24 可行，
   超过旧 MRT/RZF 子空间 DRL_raw ~400 Mbps 的参考量级（约 +17pp 于 E1 比例：0.351 vs ~0.245），也高于 κ=0.5
   旧 fullbeam 的 476.5 Mbps；但仅 **0.351×E1（1634）**，约为 2-start teacher 的 0.39×。**远未接近 SCA，不能声称超过/逼近 SCA。**
2. **纯模仿不可行、速率微调把策略带到公共流角点**：教师活跃集任意 + 贴着可行性边界（slack≈0.01 Mbps），
   直接回归教师 W 泛化很差；ft 虽把 val 从 280.9 提到 544.4 并保持可行，但收敛到 pcf≈0.98 的公共流角点解。
   结构化的 top-4 调度变体拿到了更高 raw（639.3）但可行率仅 62.5%——收益不足以抵消不可行风险。
3. **是否值得继续**：作为“SCA 替代的 raw anywhere 解”，**目前不值得加码**：即使最好可用模型也仅 ~35% E1，
   动态 served 398.7 Mbps / drop 57% 明显劣于短视 SCA（1043.5 / 10.35%）甚至不如 urgency 启发式；
   若继续，应优先解决**可行性边界 + 公共流/私有流联合结构化调度**（如可行性投影层、带约束的 top-k 调度/内点 penalty、
   teacher 改成一致活跃集的 SCA），而不是继续加大 MLP 或样本量。推理仍是一次前向（不调用 SCA），但当前质量不达部署门槛。

## 5. 产物

* 新代码：`hdrl/fullbeam_policy_ordinary.py`、`scripts/pretrain_fullbeam_ordinary.py`、`scripts/eval_fullbeam_ordinary.py`
* 数据/报告：
  * `results/ordinary_fullbeam_dataset_{train,val}.npz`（300/48）与 `results/ordinary_fullbeam_dataset_meta.json`
  * `results/ordinary_fullbeam_work/data_n2000/ordinary_fullbeam_dataset_{train,val}.npz`（2000/200）与 meta
  * `results/ordinary_fullbeam_train_report_ordinary_fullbeam_{equiv_v1,topk_v1,topk_v2}.json`
  * `results/ordinary_fullbeam_teacher_2start.json`
  * `results/ordinary_fullbeam_static_equiv_v1.json`、`results/ordinary_fullbeam_dynamic_equiv_v1.json`、
    `results/ordinary_fullbeam_report_equiv_v1.json`
  * `results/ordinary_fullbeam_static_topk_v2.json`、`results/ordinary_fullbeam_report_topk_v2.json`
  * `results/ordinary_fullbeam_work/`：探针脚本与训练日志（`*.log`）
  * `runs/ordinary_fullbeam_equiv_v1/`、`runs/ordinary_fullbeam_topk_v1/`、`runs/ordinary_fullbeam_topk_v2/`
    （`ckpt_sup.pt`、`ckpt_best.pt`、`train_log.json`）
