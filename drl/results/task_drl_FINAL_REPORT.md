# 任务级语义动态 URLLC DRL 最终报告（2026-12-24）

## 0. 一句话结论

在普通 PSCom-RSMA（κ=0）、高负载、离散压缩档位与真实 V2X 领域语义精度面下，**纯任务奖励训练的离散-连续混合 PPO（5 seeds）在全新 held-out 48–95 episodes 上：任务丢包显著更低（4.92% vs 最强队列感知启发式 MPC 的 5.68%，p=.007）；但精度加权完成率显著更低（.3178 vs .3304，p=2e−10）、平均完成精度更低；平均 reward 高2.6%不显著（3.6607 vs3.5671,p=.50）、完成任务数与最坏用户平均丢包不显著占优。** 因此结论是：**DRL在任务可靠性/丢包上具备稳定竞争力，但以精度加权质量下降为代价，不能宣称全面超过启发式或替代SCA。**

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
- 训练：纯环境奖励 PPO，**不使用 SCA 标签/解**；有工程先验 lower 初始化（p_c=.8,mix=0,β/α uniform，零权重+bias；该先验来源于旧表纯奖励DRL的工程诊断，不是SCA解；旧表早期曾用eval0–3试过p_c=.8，特此披露）；5 seeds（0–4）；每seed实际执行 main 600 + p2 300 + p3 300 + p4 240 = **1440 次PPO更新**；最终迭代编号范围1020–1390，最佳选模iter范围800–1330；原子 ckpt_latest/iter/best、断点续训；有效训练墙钟约56.6 min（前3seed 3并行 + seed3/4 2并行）。

## 2. 新 V2X 领域语义精度面

- 数据：`semantic/data/gutenberg_*.txt` 32 本真实汽车/驾驶/公路主题 Project Gutenberg 公版书（约16.8M字符），清洗后66,533句（3.9MB），top800词截断保留3,924句（原通用语料约5,000；`vocab=787`，参数量1,753,174 vs 原1.758M）。
- 网络/训练协议与中期一致：DeepSC variable Transformer d128/4层/4头/ff256、7档rho独立信道编解码头、200 epochs、Adam3e-4、prefix dropout .35、训练SNR0–12dB；评估SNR网格0–20dB。
- 结果：`semantic/results/v2x_domain/bleu_vs_rho_snr.json`；均值 A(ρ) 旧→新：ρ=1 .7534→.7133；.85 .7404→.7012；.70 .7365→.6958；.55 .7167→.6706；.40 .6988→.6546；.30 .6567→.5929；.25 .5992→.5374。总体 .7002→.6522（−4.8pp）；压缩精度代价更陡（低档 −6pp）。形状一致，说明机制方向稳健，但绝对精度下降；最终系统级结果全用新表。

## 3. 基线（新表，λ=8；快照）

新表下 48 eps：urgency_aware_grid reward 3.6999, completed 1047/ep, drop 5.40%, wcr .3314, worst-user drop .1262, feasible 100%；它用 rho 档0/1/2/3 = .699/.197/.048/.056，mean rho≈.284，mean pcf≈.873，beta明显向弱用户3–7倾斜，mix≈.016。它是3步以下的一步队列感知MPC网格搜索（224evals/slot，0.94s/ep），比普通固定/随机强得多。
开发0–47的48ep基线：rho_greedy reward−1.33 drop14.8%；fixed pc=.8 reward−3.18 drop18.5%；myopic_rate_grid −3.48 drop19.2%；fixed default −14.91 drop42.2%。myopic_rate_sca（4 eps，新表）：reward2.318, drop12.48%, wcr.3956；因SCA连续W投影到MRT/RZF结构化动作损失大（约313–320 vs 1550–1645 Mbps），只能作弱参考基线，不是严格上下界。

## 4. 结果（5 seeds=0–4，新表，确定性 argmax/mean）

### 4.1 全新 held-out 48–95（主确认结果；未用于模型/配方/负载选择）

基线 λ=8 是在 0–3 上选的；训练 val 用 9000000+；**48–95 是最终模型冻结后一次性新评估的未见 episodes**（所有5个p4 ckpt与urgency同48个 episodes 配对）。基线 urgency 3.5671，DRL 3.6607。

| 方法 | reward/ep mean±std(seed) | completed/ep | drop | wcr | worst-user drop mean |
|---|---:|---:|---:|---:|---:|
| **DRL p4（5-seed）** | **3.6607 ± 0.1705** | **1049.91** | **4.92%** | 0.3178 | 0.1246 |
| urgency_aware_grid | 3.5671 (ep std 1.057) | 1044.0 | 5.68% | **0.3304** | 0.1270 |
| rho_greedy_pc080_mrt | −1.484 | — | 15.13% | .2721 | .2837 |
| fixed_pc080_mrt_rho025 | −3.367 | — | 18.91% | .2544 | .2993 |
| myopic_rate_grid | −3.671 | — | 19.59% | .2527 | .3073 |
| fixed default (`fixed_pc020_mix050_rho025`) | −14.850 | — | 42.04% | .1561 | .5171 |

- 每 seed reward：s0 3.7342, s1 3.4502, s2 3.6588, s3 3.8989, s4 3.5613；std across seeds .1705；urgency 3.5671。
- **episode-paired、seed-averaged（48 eps）**：
  - reward：DRL−urgency = +0.0936（+2.6%），paired t=0.676，p=.502（不显著；DRL 26/48 episodes胜，urgency 22/48）；seed-level 均值差0.0936，t=1.227,p=.287（df=4，不显著）；bootstrap 95%CI [−0.031,+0.231] 含0；
  - drop：DRL低0.76pp（4.92% vs 5.68%），t=2.815,p=.0071（显著）；
  - wcr：DRL低1.26pp（.3178 vs .3304），t=8.034,p=2.3e−10（urgency显著更高，43/48 episodes）；
  - completed：DRL多5.91/ep（1049.9 vs1044.0），p=.140（不显著）；
  - worst-user drop mean：DRL低0.0024（.1246 vs .1270），p=.714（不显著）；最差用户 max（seed mean）DRL .2688 vs urgency .2282（DRL tail 更差）；
  - mean accuracy of completed：.3869 vs .4045，48/48 episodes urgency更高（p=2.3e−24）。
- 可靠性：feasible 100%，P_comp/power 约束按构造；由于负荷高，远未达到每episode drop≤1%的严格URLLC目标（这是模型工作点性质，不是作成功宣称）。
- 结论：**未见复核确认了“DRL显著降低任务丢包，但显著牺牲精度加权完成率/平均精度；reward均值略高但不显著、完成数/最坏用户均值优势不稳健”。** 不能写成全面超过基线。

### 4.2 开发/选型使用过的 eval 0–47（探索性；结果偏乐观，不能当held-out）

在 0–47 上5-seed：DRL reward 3.9140±0.1451 vs urgency 3.6999（+5.8%，episode-paired p=.085；seed-level t=3.30,p=.030，但奖励选择看过了这组数据）；DRL completed1057.22 vs1047、drop4.46% vs5.40%、worst-user drop mean .1143 vs.1262，但 wcr .3206 vs .3314、平均精度 .3875 vs .4045。**这些优势在全新48–95上明显缩小/变得不显著**，因此应作为探索性结果；主结论以4.1为准。0–47其它基线同前：rho_greedy −1.33/drop14.8%；fixed pc=.8 −3.18/drop18.5%；myopic_rate_grid −3.48/drop19.2%；fixed default −14.91/drop42.2%。myopic_rate_sca（4 eps，新表，0–3）：reward2.318, drop12.48%, wcr.3956；SCA连续W投影到MRT/RZF结构化动作损失大（约313–320 vs 1550–1645 Mbps），只是弱参考基线，不是严格上下界。

### 4.3 动作分布与训练诊断

- 5-seed DRL 的 rho 档约 level0 .8685 / level1 .1315（mean rho=.2566, pcf=.95）；未使用 level2–6。启发式用 level0–3（heldout48–95 action fracs ≈[.6995,.2017,.0454,.0534,0,...]，mean rho=.2829,pcf=.8791）。DRL wcr差距主要来自以低档rho/较高公共功率保交付；训练期强制提高rho、降低drop penalty、增加熵等探针均未改善原reward；这说明动作/功率结构与多步信用分配的局限，不是简单没训够。
- 训练检查点选择：best仅按 val（9000000+）24ep选择；但**配方选择（p4 vs vA塑形）曾看eval0–23**，所以0–47属开发/复用；seeds3–4是对同配方的新复制，48–95才是最终未见集。lower先验 p_c=.8/mix0/β α uniform 来自旧表纯奖励DRL的工程初始化诊断（旧表早期曾用eval0–3试过p_c=.8），不是SCA解/标签，但也不是完全与eval独立；特此披露。基线urgency_aware_grid本身是预定义通用网格，未用eval调参；λ=8由eval0–3的负载校准选出。统计显著性为episode-paired、seed-averaged探索性p值，也报告seed-level敏感性。
- 额外p_c去饱和探针（pc正则/raw-pc hinge/直接平移bias）均未能持续降低pcf（回到.949）或提高wcr；sB续训变体reward3.9804、wcr.3214仍低于urgency，不替换主p4。
- 实跑更新数：每个seed实际执行 main600+p2 300+p3 300+p4 240 = **1440次PPO更新**；最终iteration编号/最佳选模编号范围1020–1390/800–1330（s1 p4未超越p3，最终best iter800）。墙钟约56.6min有效训练（前3seed 3并行+后2seed 2并行）；原子存档 ckpt_latest/iter/best。

## 5. 新表+新任务模型带出的研究结论

1. **把语义从理想 $1/\rho$ 改成离散档位+实测精度后，压缩比真正成为随用户/队列/时隙变化的决策**；DRL能学出非退化的档位策略（尽管本模型最优仍集中在低档0/1），奖励对精度/丢包权衡敏感。
2. **纯奖励 DRL 在任务级动态模型下可用，且可靠性收益在未见集上可复现**：全新48–95上 drop 4.92% vs 5.68%（p=.007）；开发集0–47上4.46% vs5.40%。但reward均值仅+2.6%（p=.50，不显著），completed +5.9/ep（p=.14）不显著；不能只挑0–47的较大点估计。
3. **但并未全面超过强基线**：全新未见集上wcr显著低1.26pp（.3178 vs .3304）、平均精度低；DRL倾向于更高公共功率/更低压缩档以保交付，启发式更会用精度换wcr。最坏用户平均丢包差异在未见集不显著，tail max略差。应把结论写成“任务级丢包可靠性有稳定优势，精度加权质量与部分完成/公平指标有差距”。
4. **与SCA关系**：新任务模型含 floor/离散ρ/任务级队列，直接SCA不适用；我们把可执行投影版myopic SCA作参考（明显差），不宣称全局最优。旧普通κ0连续速率模型的SCA结论仍归旧章节，不混用。

## 6. 可复现文件

- 精度重训：`semantic/README.md`；数据 `semantic/data/`；脚本 `semantic/scripts/train_semantic.py`；新表 `semantic/results/v2x_domain/`；对比 `semantic/results/compare_old_new_accuracy.json`。
- 任务环境：`hdrl/task_env.py`、`hdrl/semantic_accuracy.py`、`scripts/smoke_task_env.py`；说明 `results/task_env_notes.md`。
- 基线：`scripts/task_baselines.py`；`results/task_baseline_recommended_48ep.json`、`task_baseline_summary.json`、`task_env_calibration.json`；旧表另存 `*_old.json`。
- DRL：`hdrl/task_ppo.py`、`scripts/train_task.py`、`scripts/eval_task.py`、`configs/drl_task_train*.yaml`；最终ckpt：`runs/task_drl_newtab_L8_s{0,1,2,3,4}_p4/ckpt_best.pt`；训练日志/阶段记录同目录；汇总：`results/task_drl_final_5seed_heldout48_95_summary.json`（主确认结果）、`results/task_drl_final_5seed_48ep_summary.json`（开发0–47）、`results/task_baseline_heldout48_95_48ep.json`、`results/task_drl_newtab_fair_summary.json`（调参轮）。
- 复现命令：
```powershell
cd E:\Graduation_project\project-main\semantic
..\envs\rsma_sem\python.exe scripts\train_semantic.py --train --n-samples 5000 --epochs 200 --batch-size 32 --d-model 128 --n-layers 4 --n-heads 4 --d-ff 256 --rho-list 1.0,0.85,0.70,0.55,0.40,0.30,0.25 --max-vocab 800 --clip-vocab 800 --save-every 5 --checkpoint results\v2x_domain\best.pth
cd ..\drl
..\envs\rsma_sem\python.exe scripts\smoke_task_env.py
..\envs\rsma_sem\python.exe scripts\task_baselines.py --stage extended
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s0_p4\ckpt_best.pt --tag task_drl_L8_p4_s0_heldout48_95 --seeds 48-95 --out results\task_drl_eval_newtab_L8_s0_p4_heldout48_95.json
..\envs\rsma_sem\python.exe scripts\make_task_final_figures.py
```
- 图：`results/task_final_accuracy_compare.png`、`task_final_policy_compare.png`、`task_final_training_curve.png`。

## 7. 诚实局限

- 5训练 seeds（0–4）、开发集eval0–47 + 未见集eval48–95各48 episodes（主结论用48–95）、单 cell K8M4；未做跨cell大小/多RSU/多智能体。统计检验是episode-paired、seed-averaged；也报告seed-level敏感性（未见集reward p=.287，不显著）。
- A(ρ,γ) 仍为简化 DeepSC BLEU-1、AWGN 平均 SNR、gamma 仅私有流 SINR 且多数<0dB→被测表0dB行裁剪；因此 A 主要随ρ变化，瞬时信道对A影响被低估。下一步可用effective gamma/更宽SNR表或实测SINR面。
- 任务语义仍是文本重构，不涉及真实感知/图像/协同；语料是领域公版文本，不是实车通信日志。
- 动作下层仍为 MRT/RZF 混合 + 固定功率结构；未开放任意全波束（那会让动作维/样本复杂度大幅上升）。因此结论限于此动作族。
- 仍无有限块长误块率/HARQ/CSI误差；可靠性只是整任务截止期/队列溢出，不是标准3GPP URLLC。
- 旧表早期结果均保留为 `*_old` 后缀；所有最终结论只用 `new_v2x_domain`。旧理想速率模型/普通 κ=0 SCA 章节属于历史，不在此报告主结论中混用。
