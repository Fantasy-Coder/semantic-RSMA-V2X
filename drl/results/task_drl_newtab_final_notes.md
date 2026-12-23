# Final new-table training notes — task_drl_newtab_L8 (seeds 0,1,2)

日期：2026-12-24（UTC+8）。任务：新 V2X 领域精度表（`new_v2x_domain`, fallback=false, mtime 2026-12-24 01:40:51）下、推荐负载 **λ=8.0 tasks/slot/user（arrival_mean_mbps=40.0, T=20, D=4, slot_ms=5.0）** 的最终多 seed DRL 训练与评估。所有本文件涉及的训练/验证/评估 run 均在 01:40:51 之后新建并全程使用新表，**没有任何 old_archive_fallback 迭代**。

## 0. 结论（如实）

以最终主结果 **continuation_p3（3 seeds：main 600 + 2×300 LR-restart 续训；每 seed 按 val 选 best ckpt）** 在 eval seeds 0–11（与基线同 12 eps 口径，确定性）对比新表强基线 `urgency_aware_grid`：

| 指标（eval 0–11） | **DRL p3_final 3-seed mean ± std** | urgency_aware_grid（12 eps） | 对比 |
|---|---|---|---|
| reward | **4.3316 ± 0.1744** | 4.3252 | **均值基本持平（+0.006，远小于 seed std）**；逐 seed 2/3 高于基线（s0 4.4779、s2 4.3783 > 4.3252；s1 4.1386 <） |
| completed tasks / episode | **1064.53 ± 5.11** | 1057.92（total 12695） | 高 +6.61/ep |
| completion rate (pooled) | **0.8408 ± 0.0040** | 0.8356 | 高 +0.0052 |
| weighted completion rate (wcr) | **0.3261 ± 0.0024** | 0.3388 | **仍低 −0.0127（约 −3.7% 相对）** |
| drop ratio (pooled) | **0.0364 ± 0.0032** | 0.0414 | 低（更好）−0.0050 |
| worst-user drop mean | **0.0995 ± 0.0071** | 0.1074 | 低（更好）−0.0079 |
| worst-user drop max（逐 seed 的 episode 最大值，再跨 seed 统计） | **0.1941 ± 0.0192** | 0.1698 | **仍差 +0.024（个别 episode worst-user drop 偏大，最大 0.2088）** |
| mean accuracy of completed (weighted) | 0.3878 ± 0.0012 | 0.4054 | 低 −0.0175 → 这是 wcr 落后的直接原因 |
| feasible rate | **1.0000** | 1.000（240/240 步） | 相同 |
| mean_pcf / mean_level | 0.9500 / 0.142 | — | 见下 |
| accuracy_source | **new_v2x_domain** | new_v2x_domain | 一致 |

**结论措辞（不夸大）**：3-seed 平均 reward 与 urgency_aware_grid 打平（差值 +0.006，小于 seed 间 std 0.174），completion/drop/worst-user-drop 均值优于基线，**但 wcr 仍低约 3.7%（0.326 vs 0.339）、mean accuracy of completed 低（0.388 vs 0.405）、worst-episode worst-user drop 更差（0.194 vs 0.170）**；因此应表述为 **“3-seed 平均 reward 追平强启发式、完成率/丢包/用户均值公平性略优，但精度加权完成率与最坏 episode 公平性仍未超过”**，**不能宣称整体超过基线**。单 seed s0_p3 在 reward 及 completion/drop/wd 均值上高于基线（4.478 vs 4.325），但 s1_p3 低于基线；不是所有 seed 都超过。

（eval 0–23 的最终 3-seed 均值：reward 4.2600 ± 0.1766，completion 0.8374 ± 0.0041，wcr 0.3246 ± 0.0027，drop 0.0378 ± 0.0030，worst-user drop mean 0.1006 ± 0.0089，worst max 0.1987 ± 0.0116；全 24 eps。）


## 1. 主配置（configs/drl_task_train_newtable.yaml，纯奖励，无 SCA 标签/解）

- 环境：TaskDynamicEnv（K8M4, eta=.6, κ=0, s_bar=5e7, rho_c=.25），T20, slot5ms, S_sem=.025Mbit, D4, qcap40, arrival_mean_mbps=40.0（λ=8），drop_penalty=2.0, backlog_penalty=.02, terminal=infeasible=comp=0, gamma_mode=private, accuracy_path=null → new_v2x_domain。
- 上层：真正离散 per-user 7 档 categorical（TaskHybridPolicy.upper，state77→K×7 logits，零初始化分类头=均匀先验 / warm-upper 变体除外）；训练采样 level，评估 argmax。下层：GaussianPolicy(85→25) 经 lower_transform。
- **lower 通用工程先验初始化**：`p_c=0.8, mix=0.0, beta/alpha uniform`（lower.mu weight=0 + bias 对应 raw；非 SCA、非启发式标签），之后由任务奖励学习。
- **lower 探索**：`lower_log_std_init=-1.5`（pc/beta/alpha −1.5，mix −2.0；sd≈0.22/0.135）；`ent_coef_lower=0`。上层熵 `1e-3→1e-4 over 200 iters`。
- PPO：rollout 40, epochs 6, batch 256, clip .2, target_kl .05, vloss_coef .5, γ .95, GAE λ .95, hidden 128, max_grad_norm .5；main 600 iters：lr_policy 3e-4→3e-5 cosine /600，lr_critic 1e-3→1e-4。
- 训练种子：env 20000+i / h 2100000+i / arrival 3000000+i；验证 9000000+i / 9100000+i / 9200000+i（24 eps，每 10 iter；**best 仅按 val reward 选择**）；评估 7000+i / 2700000+i / 3700000+i（确定性）。**绝未用 eval seeds 调参/选模。**
- 训练期 reward shaping：**全 0，未使用**；所有报告数值均为 env 原始奖励口径（drop_penalty 2.0, backlog .02, new table A）。`gamma_mode=private`。
- 初始化：main_600 三分支均 **scratch + lower 工程先验（upper 零初始化均匀先验）**，无任何旧 ckpt 迁移。warm_upper_600 为独立次要变体（见 §4，`init_upper_from` 迁移旧表纯奖励 DRL 的 upper 头，summary/config 已标 `upper_init`）。

### 训练阶段（每 seed 单调累加；final=各 stage 中 val 最优 ckpt）
| stage | 说明 | 结果 ckpt（每 seed val 最优） |
|---|---|---|
| main_600 | 全新 run，600 iters | s0 iter570 (val 3.2166)；s1 iter580 (3.2579)；s2 iter600 (3.3463) |
| continuation_p2 | 从 main ckpt_best `--resume`，+300 iters；cosine LR restart 1.2e-4→1.2e-5/300（critic 4e-4→4e-5）；`lr_schedule_start_iter` = 570/580/600 | s0 iter870 (3.6025)；s1 iter720 (3.5266)；s2 iter780 (3.7893) |
| **continuation_p3_final** | 从 p2 ckpt_best `--resume`，+300 iters；LR restart 8e-5→8e-6/300（critic 2.8e-4→2.8e-5）；start = 870/720/780；每 seed 最终取 p3 val 最优（均优于 main/p2） | **s0 iter1100 (3.7442)；s1 iter800 (3.6124)；s2 iter1050 (3.7985)** |
| warm_upper_600（次要变体） | 新表 scratch + lower 先验；upper 用 `init_upper_from=runs/task_drl_L40_uold_prior_s0/ckpt_best.pt`（old_archive_fallback、旧表纯奖励任务 DRL，iter580 的 upper.* 权重）；600 iters；lower 不迁移、critic 新初始化；全程新表 | s0 iter570 (3.6044)；s1 iter600 (3.6276)；s2 iter440 (3.5709) |

注：p3 是同一训练轨迹的 val-based 续训，不是新配置；三 seed 总训练 iters 分别 1170/1020/1080（600+300+300；p3 起始自 p2 val 最优）。验证指标见 `runs/<run>/train_log.csv` 与 `train_summary.json`。

## 2. 最终（per-seed）结果 — eval seeds 0–23，确定性，accuracy_source=new_v2x_domain

| seed | run / ckpt | ckpt_iter | val_best | eval 0–11 reward | eval 0–11 wcr | eval 0–11 completion | eval 0–11 drop | eval 0–11 wd mean | eval 0–11 wd max | eval 0–23 reward | eval 0–23 wcr | eval 0–23 drop | eval 0–23 wd mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `runs/task_drl_newtab_L8_s0_p3/ckpt_best.pt` | 1100 | 3.7442 | **4.4779** | .3287 | .8446 | .0342 | .0955 | .2012 | 4.4538 | .3276 | .0346 | .0906 |
| 1 | `runs/task_drl_newtab_L8_s1_p3/ckpt_best.pt` | 800 | 3.6124 | **4.1386** | .3240 | .8366 | .0401 | .1077 | .2088 | 4.1081 | .3226 | .0405 | .1075 |
| 2 | `runs/task_drl_newtab_L8_s2_p3/ckpt_best.pt` | 1050 | 3.7985 | **4.3783** | .3255 | .8412 | .0348 | .0954 | .1724 | 4.2183 | .3235 | .0382 | .1038 |
| **mean±std** | 3 seeds | | 3.7184 | **4.3316 ± 0.1744** | .3261 ± .0024 | .8408 ± .0040 | .0364 ± .0032 | .0995 ± .0071 | .1941 ± .0192 | **4.2600 ± 0.1766** | .3246 ± .0027 | .0378 ± .0030 | .1006 ± .0089 |

补充（每 seed 的 p3 最终指标，eval 0–11 口径）：
- completed tasks/ep：s0 1069.33、s1 1059.17、s2 1065.08 → 1064.53 ± 5.11（12 eps total 12832 / 12710 / 12781）。
- feasible_rate(mean)：全部 1.000；frac episodes all feasible = 1.0。
- mean_pcf = 0.9500（全部 seed，p_c 学至上限 .95）；mean_rho ≈ 0.258/0.257/0.257；**mean_level = 0.155 / 0.137 / 0.134**；level fractions（0..6，eval 0–11 平均）：
  - s0: [0.8453, 0.1547, 0, 0, 0, 0, 0]
  - s1: [0.8625, 0.1375, 0, 0, 0, 0, 0]
  - s2: [0.8656, 0.1344, 0, 0, 0, 0, 0]
  - 3-seed mean: **[0.8578, 0.1422, 0, 0, 0, 0, 0]** → 上层仅使用 level 0/1（rho .25/.30），未使用 rho≥.40。
- mean accuracy of completed（weighted / completed）：s0 .3892、s1 .3873、s2 .3870 → 3-seed mean 0.3878 ± 0.0012。
- worst-user drop mean（eval 0–11）：.0955/.1077/.0954；wd max（每 seed 12 eps 最大）：.2012/.2088/.1724。

（main_600 与 p2 每 seed 数值见 `results/task_drl_newtab_final_summary.json` 的 `runs`。）

## 3. 各训练阶段 cross-seed（mean ± std，3 seeds）— eval 0–11 / 0–23

| family（3 seeds） | subset | reward | completed/ep | completion | wcr | drop | wd mean | wd max(seed mean) | mean_pcf | mean_level |
|---|---|---|---|---|---|---|---|---|---|---|
| main_600（0→600，fresh prior） | 0–11 | 4.0251 ± 0.3444 | 1057.56 ± 8.18 | .8353 ± .0065 | .3226 ± .0025 | .0421 ± .0073 | .1121 ± .0190 | .2271 ± .0257 | .9500 | .162 |
| main_600 | 0–23 | 3.8818 ± 0.2223 | 1054.54 ± 4.55 | .8312 ± .0036 | .3208 ± .0014 | .0451 ± .0048 | .1219 ± .0164 | .2295 ± .0232 | .9500 | .164 |
| continuation_p2（≈870–900） | 0–11 | 4.1354 ± 0.1190 | 1058.61 ± 2.28 | .8361 ± .0018 | .3238 ± .0009 | .0399 ± .0026 | .1140 ± .0047 | .2098 ± .0348 | .9500 | .156 |
| continuation_p2 | 0–23 | 4.1175 ± 0.0581 | 1059.22 ± 1.65 | .8349 ± .0013 | .3232 ± .0008 | .0405 ± .0011 | .1107 ± .0041 | .2156 ± .0299 | .9500 | .154 |
| **continuation_p3_final（≈1020–1170）** | 0–11 | **4.3316 ± 0.1744** | **1064.53 ± 5.11** | **.8408 ± .0040** | **.3261 ± .0024** | **.0364 ± .0032** | **.0995 ± .0071** | **.1941 ± .0192** | .9500 | .142 |
| **continuation_p3_final** | 0–23 | **4.2600 ± 0.1766** | **1062.36 ± 5.21** | **.8374 ± .0041** | **.3246 ± .0027** | **.0378 ± .0030** | **.1006 ± .0089** | **.1987 ± .0116** | .9500 | .141 |
| warm_upper_600（次要变体，旧表纯奖励 DRL upper init） | 0–11 | 4.1946 ± 0.0715 | 1060.06 ± 4.08 | .8373 ± .0032 | .3245 ± .0015 | .0389 ± .0012 | .1027 ± .0013 | .2053 ± .0267 | .9500 | .135 |
| warm_upper_600 | 0–23 | 4.1473 ± 0.1043 | 1060.17 ± 3.08 | .8357 ± .0024 | .3237 ± .0009 | .0401 ± .0024 | .1080 ± .0046 | .2493 ± .0416 | .9500 | .135 |

- 各阶段 val best（3 seeds 均值）：main 3.2736；p2 3.6395；p3 3.7184；wu 3.6010。LR-restart 续训在 val 上单调改善，且 eval 0–23 同步改善（main 3.88→p2 4.12→p3 4.26）；p3 在 0–11 上由 p2 4.135→4.332。
- warm_upper_600 为独立次要配置（upper 权重来自旧表纯奖励 DRL 的 `upper.*`，仅 600 iters、无续训），不是主结果；其 0–23 reward 4.147 ± .104 略高于 main_600（4.025 ± .344 含 s1 低分），但低于 p2/p3；0–11 4.195 ± .072 高于 main_600、低于 p2/p3。

## 4. 基线（新表，results/task_baseline_summary.json，baseline agent）
| policy | n eps | reward | completed/ep | completion | wcr | drop | wd mean | wd max | mean acc completed |
|---|---|---|---|---|---|---|---|---|---|
| **urgency_aware_grid** | 12（eval 0–11） | **4.3252**（std .8147） | 1057.92（total 12695） | .8356 | **.3388** | .0414 | .1074 | **.1698** | **.4054** |
| fixed_pc080_mrt_rho025 | 12 | −2.6739 | — | — | .2598 | .1750 | .2888 | — | — |
| myopic SCA (projected) | 4 | 2.318 | — | — | .3956 | .1248 | — | — | — |
| **DRL p3_final（3-seed mean）** | 12 | **4.3316 ± .1744** | **1064.53 ± 5.11** | **.8408 ± .0040** | .3261 ± .0024 | **.0364 ± .0032** | **.0995 ± .0071** | .1941 ± .0192 | .3878 ± .0012 |

（fixed_pc080 的完整 new-table 值：drop .17501, wcr .25983, reward −2.67390, wd .28884；见 baseline_summary comparison。）

## 5. 训练耗时与资源（单线程 torch；3 run 并行；i5-13500H 16 逻辑核；与其他 agent 共享机时）
| 阶段 | runs | 每 run elapsed（600 或 300 iters） | sec/iter | 并行 wall 约 |
|---|---|---|---|---|
| main_600 | s0/s1/s2 | 455.6 / 456.6 / 457.8 s | 0.76 / 0.76 / 0.76 | ~7.6 min |
| continuation_p2 | s0/s1/s2 | 221.0 / 221.6 / 222.4 s（各 +300） | 0.74 | ~3.7 min |
| continuation_p3 | s0/s1/s2 | 225.5 / 224.4 / 224.6 s（各 +300） | 0.75 | ~3.7 min |
| warm_upper_600 | wu_s0/s1/s2 | 443.6 / 445.3 / 444.4 s | 0.74 | ~7.4 min |
- 合计 12 个 run、约 22.4 min wall（3 并行），每次 val 24 eps 含在 iter 内（val 约 0.4–0.8 s/次）；无 NaN（`nan_skips=0` 全程）、feasible_rate=1.0、无崩溃；每 iter 原子 `ckpt_latest.pt`、每 10 iter `ckpt_iter_XXXX.pt`、`ckpt_best.pt`（val）。

## 6. 复现命令（PowerShell，在 E:\Graduation_project\project-main\drl 下）
```powershell
# main 600 iters × 3 seeds（并行 3）
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s0 --seed 0 --iters 600
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s1 --seed 1 --iters 600
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s2 --seed 2 --iters 600
# continuation p2: 先复制 runs\task_drl_newtab_L8_s<k>\ckpt_best.pt → runs\task_drl_newtab_L8_s<k>_p2\ckpt_latest.pt(及ckpt_best.pt)
#   start_iter = 570/580/600（= main best_iter）
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s0_p2 --resume --iters 300 --seed 0 --set ppo.lr_schedule_start_iter=570 --set ppo.lr_decay_iters=300 --set ppo.lr_policy=1.2e-4 --set ppo.lr_policy_final=1.2e-5 --set ppo.lr_critic=4.0e-4 --set ppo.lr_critic_final=4.0e-5 --set ppo.iters=300
# p3: 从 p2 ckpt_best 复制到 ..._p3\ckpt_latest.pt；start_iter = 870/720/780
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s0_p3 --resume --iters 300 --seed 0 --set ppo.lr_schedule_start_iter=870 --set ppo.lr_decay_iters=300 --set ppo.lr_policy=8.0e-5 --set ppo.lr_policy_final=8.0e-6 --set ppo.lr_critic=2.8e-4 --set ppo.lr_critic_final=2.8e-5 --set ppo.iters=300
# warm_upper 次要变体（旧表纯奖励 DRL 的 upper 头初始化；全 600 iters 新表）
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_wu_s0 --seed 0 --iters 600 --set train.init_upper_from=runs/task_drl_L40_uold_prior_s0/ckpt_best.pt
# 评估（eval seeds 0-23，确定性，默认 force_reload 新表）
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s0_p3\ckpt_best.pt --tag newtab_L8_s0_p3 --seeds 0-23
```
（`--cfg configs/drl_task_train_newtable.yaml` 内置 `arrival_mean_mbps=40.0` 即 λ=8；若换 λ 用 `--set dynamics.arrival_mean_mbps=5*λ`。所有 run 的 summary/config_used 的 `dynamics.arrival_mean_mbps` 均为 40.0，`accuracy_source=new_v2x_domain`。）

## 7. 文件路径
- 最终每 seed（主结果）：`runs/task_drl_newtab_L8_s0_p3/ckpt_best.pt`（iter1100）、`runs/task_drl_newtab_L8_s1_p3/ckpt_best.pt`（iter800）、`runs/task_drl_newtab_L8_s2_p3/ckpt_best.pt`（iter1050）；各 run 目录含 `ckpt_latest.pt`（最终 iter）、`ckpt_iter_*.pt`、`train_log.csv`、`train_summary.json`、`run_meta.json`、`config_used.yaml`。
- 阶段 ckpt：`runs/task_drl_newtab_L8_s{0,1,2}/ckpt_best.pt`（main600）、`..._p2/ckpt_best.pt`（p2）、`..._p3/ckpt_best.pt`（final）；`runs/task_drl_newtab_L8_wu_s{0,1,2}/ckpt_best.pt`（warm-upper 600）。
- 评估 JSON（每 ckpt，seeds 0–23，accuracy_source=new_v2x_domain）：`results/task_drl_eval_newtab_L8_s{0,1,2}.json`、`..._p2.json`、`..._p3.json`、`results/task_drl_eval_newtab_L8_wu_s{0,1,2}.json`。
- 汇总 JSON：**`results/task_drl_newtab_final_summary.json`**（per-run、families 3-seed mean±std、baseline、comparison、初始化/配置记录）。
- 本说明：`results/task_drl_newtab_final_notes.md`；旧表调优记录：`results/task_drl_L40_notes.md`（其中 mixed run 已标 DO_NOT_USE）。
- 代码/配置：`hdrl/task_ppo.py`、`scripts/train_task.py`、`scripts/eval_task.py`、`configs/drl_task_train_newtable.yaml`（主配置）、`configs/drl_task_train_L40_prior.yaml`（旧表调优）、`configs/drl_task_train.yaml`（base）。自检 `results/task_drl_selftest.json`（59/59，最新一次 2026-12-24 01:43 附近）。

## 8. 局限 / 观察（供 lead 决策）
1. 上层 categorical 在最终策略只显著用到 level 0/1（mean_level≈0.14，level fracs [0.858, 0.142, 0,…]）；mean accuracy of completed 0.388 低于 urgency_aware_grid 的 0.405，这是 wcr 仍低 3.7% 的直接原因。若进一步优化，应鼓励上层对高 SINR/队列不紧急用户探索 rho≥.40（例如更长熵退火/上层专用更高熵或按 val 选择更高 rho 利用），但当前 final 结果未使用此类未验证改动。
2. 所有结果 accuracy_source=new_v2x_domain、fallback=false；没有用旧表 ckpt 作最终结果。旧表阶段（runs/task_drl_L40_*）只作调参证据，见 `results/task_drl_L40_notes.md`；跨表被停止 run 已标 `MIXED_TABLE_DO_NOT_USE.txt`。
3. 主结果中 final=p3 的续训属于 val-only 选择（每 10 iter val 24 eps，选 val reward 最优），没有用 eval seeds 做任何选择。main_600/p2 数值单独列出以便审计；若 lead 只接受 600-iter 单阶段结果，请用 main_600（3-seed mean eval 0–11 reward 4.0251±0.3444、0–23 3.8818±0.2223）——它明显弱于 p3 且 reward 低于基线，因此本报告主推 p3 并如实说明其含 LR-restart 续训（总 1020–1170 iters）。
4. 训练耗时 ~22.4 min wall（3 并行，12 runs）；当前没有遗留 run 在运行；新表推荐 λ=8.0 与基线数字来自 task-baselines agent 的 `results/task_baseline_summary.json`（更新于 2026-12-24 ~01:45）。
