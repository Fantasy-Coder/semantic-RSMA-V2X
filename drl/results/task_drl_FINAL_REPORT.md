# 任务级语义动态 URLLC DRL 最终报告（2026-12-24）

## 0. 一句话结论

在普通 PSCom-RSMA（κ=0）、高负载、离散压缩档位与真实 V2X 领域语义精度面下，**从任务奖励直接训练的离散-连续混合 PPO 策略（5 个训练种子）平均 reward 高于最强的队列感知启发式 MPC（+5.8%，但48ep配对 p=.085 未达显著），显著降低任务丢包、提高完成任务数并降低最差用户平均丢包；但精度加权完成率（wcr）和完成任务平均精度仍显著低于该启发式，最坏 episode 最差用户丢包持平。** 不能宣称全面替代或超过 SCA/所有基线。

## 1. 最终模型

- RSMA：普通 1-layer PSCom-RSMA（κ=0，无共享语义；公共流只做干扰管理/公共速率分配）；K=8,M=4,η=0.6；`evaluate_rsma_b` 精确评估，不再强制每时隙 `c_k≥c_min`（`p.c_min=0`），但保留功率/公共层可行检查。
- 任务级语义：
  - 每用户独立 Poisson 到达任务，λ=8 tasks/slot/user（到达均值约40 Mbps/用户；T=20, slot=5 ms, S_sem=0.025 Mbit/task, deadline=4时隙=20 ms，queue cap=40 tasks）；
  - **ρ 离散 7 档**：{1,.85,.70,.55,.40,.30,.25}；每时隙每用户分类选择；
  - 真实 V2X 领域语义精度表 A(ρ,γ)（32 本汽车/公路公版书重训 DeepSC，BLEU-1；γ 为私有流 SINR，裁剪到 0–20 dB）；
  - 每时隙服务容量 `n_k=floor(c_k*slot_s/S_sem)` 整任务；按 FIFO 整任务服务；超期/队列溢出整任务丢弃；不记部分任务；`arrived = completed + dropped + pending_end` 守恒。
- 状态 77 维：每用户信道特征3 + 队列量 log + 队首年龄 + 4 个 deadline 桶 + global5。
- 动作：上层每用户7档 categorical（8×7 logits）；下层 Gaussian 25维→(p_c,β,α,mix)（MRT/RZF 混合）→W；总功率由构造约束。
- 奖励（默认）：
  `Σ served_tasks_k*A(rho_k,gamma_k)/N_arr -2*dropped_tasks/N_arr -0.02*queue_total_tasks/N_arr`，N_arr=Kλ=22.4，评估用同一环境奖励。
- 训练：纯环境奖励 PPO，**不使用 SCA 标签/解**；有工程先验 lower 初始化（p_c=.8,mix=0,β/α uniform，零权重+bias；不是拟合基线）；5 seeds（0–4）；每seed main 600 iter → LR restart +300 → +300 → +240（p4 final），共约1020–1340 iter/seed；原子 ckpt_latest/iter/best、断点续训；训练总计约 43 min wall（3并行前3seed+2并行seed3/4）。

## 2. 新 V2X 领域语义精度面

- 数据：`semantic/data/gutenberg_*.txt` 32 本真实汽车/驾驶/公路主题 Project Gutenberg 公版书（约16.8M字符），清洗后66,533句（3.9MB），top800词截断保留3,924句（原通用语料约5,000；`vocab=787`，参数量1,753,174 vs 原1.758M）。
- 网络/训练协议与中期一致：DeepSC variable Transformer d128/4层/4头/ff256、7档rho独立信道编解码头、200 epochs、Adam3e-4、prefix dropout .35、训练SNR0–12dB；评估SNR网格0–20dB。
- 结果：`semantic/results/v2x_domain/bleu_vs_rho_snr.json`；均值 A(ρ) 旧→新：ρ=1 .7534→.7133；.85 .7404→.7012；.70 .7365→.6958；.55 .7167→.6706；.40 .6988→.6546；.30 .6567→.5929；.25 .5992→.5374。总体 .7002→.6522（−4.8pp）；压缩精度代价更陡（低档 −6pp）。形状一致，说明机制方向稳健，但绝对精度下降；最终系统级结果全用新表。

## 3. 基线（新表，λ=8；快照）

新表下 48 eps：urgency_aware_grid reward 3.6999, completed 1047/ep, drop 5.40%, wcr .3314, worst-user drop .1262, feasible 100%；它用 rho 档0/1/2/3 = .699/.197/.048/.056，mean rho≈.284，mean pcf≈.873，beta明显向弱用户3–7倾斜，mix≈.016。它是3步以下的一步队列感知MPC网格搜索（224evals/slot，0.94s/ep），比普通固定/随机强得多。
其他48ep基线：rho_greedy reward−1.33 drop14.8%；fixed pc=.8 reward−3.18 drop18.5%；myopic_rate_grid −3.48 drop19.2%；fixed default −14.91 drop42.2%。myopic_rate_sca（4 eps，新表）：reward2.318, drop12.48%, wcr.3956；因SCA连续W投影到MRT/RZF结构化动作损失大（315–320 vs 1550–1645 Mbps），只能作弱下界；不作为最终上界。

## 4. 最终 DRL 结果（5 seeds 0–4，新表，eval seeds 0–47 = 48 episodes；确定性 argmax/mean）

| 方法 | reward/ep mean±std(seed) | completed/ep | drop | wcr | worst-user drop |
|---|---:|---:|---:|---:|---:|
| **DRL p4（5-seed mean）** | **3.9140 ± 0.1451** | **1057.22** | **4.46%** | 0.3206 | **0.1143** |
| urgency_aware_grid（启发式） | 3.6999 (ep std 1.25) | 1047.0 | 5.40% | **0.3314** | 0.1262 |
| rho_greedy_pc080_mrt | −1.33 | — | 14.8% | .2733 | .2802 |
| fixed_pc080_mrt_rho025 | −3.18 | — | 18.5% | .2557 | .2978 |
| myopic_rate_grid | −3.48 | — | 19.2% | .2539 | .3103 |
| fixed default | −14.91 | — | 42.2% | .1556 | .5121 |

- 每 seed reward：s0 4.0716, s1 3.7087, s2 3.9378, s3 3.8354, s4 4.0166（std across seeds .1451）；urgency 3.6999。5/5 seed 的 48ep 均值都高于 urgency（逐seed配对显著：s0 p=.0089、s4 p=.0276；其余不显著）。
- **配对统计（48 eps，seed-average vs urgency）**：
  - reward：urgency−DRL = −0.2141（DRL 高5.8%），paired t=−1.760，p=0.0850（未达0.05显著；28/48 DRL episodes胜，20/48 urgency胜）；
  - drop：urgency−DRL = +0.00928（DRL低0.93pp），t=4.265，p=9.6e−5（显著改善）；
  - wcr：urgency−DRL = +0.01084（DRL低1.08pp），t=6.419，p=6.2e−8（urgency显著高）；
  - completed：DRL 每ep多10.22个，t=−2.689，p=0.0099（显著）；
  - worst-user drop mean：urgency−DRL=+0.01198，t=2.201，p=0.0327（DRL显著更低）；
  - mean accuracy of completed：urgency .4045 vs DRL .3875，all 48 episodes urgency更高（p=3e−22）。
- 可靠性：DRL episodes drop≤1% 比例均值9.6%（4.6/48）vs urgency 1/48（2.1%）；最差用户≤1% DRL均值0.8% vs urgency0%。DRL feasibility 100%，nan_skips=0，accuracy_source=new_v2x_domain。
- **动作分布**：DRL 最终 rho 档约 level0 .8685 / level1 .1315（mean rho=.2566, pcf=.95）；未使用 level2–6。启发式用了 level0–3。DRL 的 wcr 差距主要来自只用低档 rho/较高公共流功率，导致完成任务平均精度 .3875 vs 启发式 .4045；训练期强制提高rho、降低drop penalty、增加熵等探针均未改善原reward，说明也是动作/功率结构与多步信用分配的局限，不是简单没训够。
- 12 eps（与早期基线同口径）：3-seed DRL p4 reward 4.3608±0.1932 vs urgency 4.3252；48eps 5seed 则 DRL 优势更明显但仍统计不显著。以48eps/5seed为主避免小样本。

## 5. 新表+新任务模型带出的研究结论

1. **把语义从理想 $1/\rho$ 改成离散档位+实测精度后，压缩比真正成为随用户/队列/时隙变化的决策**；DRL能学出非退化的档位策略（尽管本模型最优仍集中在低档0/1），奖励对精度/丢包权衡敏感。
2. **纯奖励 DRL 在任务级动态模型下可用**：从早期静态 raw 0.32×E1/动态丢包23%提升到48ep drop4.46%，5-seed reward 3.914，达到/略超强启发式MPC，完成数和可靠性更好；这比旧理想速率模型下 DRL 的负结果强得多。
3. **但并未全面超过强基线**：wcr仍显著低1.08pp、平均精度低；DRL倾向于更高公共功率/更低压缩档以保交付，启发式更会用精度换wcr。reward均值优势+5.8%但在48ep配对检验p=.085未达显著。应把结论写成“任务级可靠性/完成量上有竞争力，精度加权质量与最坏公平性仍有差距”。
4. **与SCA关系**：新任务模型含 floor/离散ρ/任务级队列，直接SCA不适用；我们把可执行投影版myopic SCA作参考（明显差），不宣称全局最优。旧普通κ0连续速率模型的SCA结论仍归旧章节，不混用。

## 6. 可复现文件

- 精度重训：`semantic/README.md`；数据 `semantic/data/`；脚本 `semantic/scripts/train_semantic.py`；新表 `semantic/results/v2x_domain/`；对比 `semantic/results/compare_old_new_accuracy.json`。
- 任务环境：`hdrl/task_env.py`、`hdrl/semantic_accuracy.py`、`scripts/smoke_task_env.py`；说明 `results/task_env_notes.md`。
- 基线：`scripts/task_baselines.py`；`results/task_baseline_recommended_48ep.json`、`task_baseline_summary.json`、`task_env_calibration.json`；旧表另存 `*_old.json`。
- DRL：`hdrl/task_ppo.py`、`scripts/train_task.py`、`scripts/eval_task.py`、`configs/drl_task_train*.yaml`；最终ckpt：`runs/task_drl_newtab_L8_s{0,1,2,3,4}_p4/ckpt_best.pt`；训练日志/阶段记录同目录；汇总：`results/task_drl_final_5seed_48ep_summary.json`、`results/task_drl_final_5seed_48ep_notes.md`、`results/task_drl_newtab_fair_summary.json`（调参轮）。
- 复现命令：
```powershell
cd E:\Graduation_project\project-main\semantic
..\envs\rsma_sem\python.exe scripts\train_semantic.py --train --n-samples 5000 --epochs 200 --batch-size 32 --d-model 128 --n-layers 4 --n-heads 4 --d-ff 256 --rho-list 1.0,0.85,0.70,0.55,0.40,0.30,0.25 --max-vocab 800 --clip-vocab 800 --save-every 5 --checkpoint results\v2x_domain\best.pth
cd ..\drl
..\envs\rsma_sem\python.exe scripts\smoke_task_env.py
..\envs\rsma_sem\python.exe scripts\task_baselines.py --stage extended
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s0_p4\ckpt_best.pt --tag task_drl_L8_p4_s0_48ep --seeds 0-47 --out results\task_drl_eval_newtab_L8_s0_p4_48ep.json
..\envs\rsma_sem\python.exe scripts\make_task_final_figures.py
```
- 图：`results/task_final_accuracy_compare.png`、`task_final_policy_compare.png`、`task_final_training_curve.png`。

## 7. 诚实局限

- 仅3训练 seeds、48 评估 episodes、单 cell K8M4；未做跨cell大小/多RSU/多智能体。
- A(ρ,γ) 仍为简化 DeepSC BLEU-1、AWGN 平均 SNR、gamma 仅私有流 SINR 且多数<0dB→被测表0dB行裁剪；因此 A 主要随ρ变化，瞬时信道对A影响被低估。下一步可用effective gamma/更宽SNR表或实测SINR面。
- 任务语义仍是文本重构，不涉及真实感知/图像/协同；语料是领域公版文本，不是实车通信日志。
- 动作下层仍为 MRT/RZF 混合 + 固定功率结构；未开放任意全波束（那会让动作维/样本复杂度大幅上升）。因此结论限于此动作族。
- 仍无有限块长误块率/HARQ/CSI误差；可靠性只是整任务截止期/队列溢出，不是标准3GPP URLLC。
- 旧表早期结果均保留为 `*_old` 后缀；所有最终结论只用 `new_v2x_domain`。旧理想速率模型/普通 κ=0 SCA 章节属于历史，不在此报告主结论中混用。
