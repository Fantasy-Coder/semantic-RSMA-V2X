# 5-seed 48-episode final notes — task_drl_newtab_L8 (seeds 0–4, new_v2x_domain)

日期：2026-12-24（UTC+8）。本轮在已有 seeds 0,1,2 的 p4 best 基础上，按 lead 要求补训**两个额外独立种子 seed=3,4**，使用**完全相同的新表最终纯奖励配方**：`p4_pure_cont`（prior lower + 新表，scratch main 600 → LR-restart p2 300 → p3 300 → p4 240；同 config/超参/验证集选模）；选模仅用 val 9000000+（24 eps），**未用 eval seeds 调参**，无任何 SCA 标签、无训练期 shaping。随后在 eval seeds 0–47 上评估 5 个 seed 的 p4 best，生成 5-seed 汇总与 urgency_aware_grid（48 eps，新表）的 episode 配对检验。原有 3-seed 汇总 `results/task_drl_final_48ep_summary.json` **未覆盖**。

## 0. 结论（如实）

**5-seed DRL（p4_pure_cont，eval seeds 0–47，各 seed 48 eps，确定性，原 env reward）**：

| 指标 | **DRL 5-seed mean ± std（across seeds）** | urgency_aware_grid 48 eps | DRL − urgency |
|---|---|---|---|
| reward / episode | **3.9140 ± 0.1451** | 3.6999（std 1.2387） | **+0.2141（+5.8%）** |
| completed tasks / episode | **1057.22 ± 3.87** | 1047.00 | +10.22 |
| completion rate (pooled) | **0.8273 ± 0.0030** | 0.8193 | +0.0080 |
| weighted completion (wcr) | **0.3206 ± 0.0019** | **0.3314** | **−0.0108（仍低 3.3%）** |
| drop ratio (pooled) | **0.0446 ± 0.0027** | 0.0540 | −0.0094 |
| worst-user drop mean | **0.1143 ± 0.0055** | 0.1262 | −0.0120 |
| worst-user drop max（逐 seed 的 48-ep 最大值，再跨 seed mean±std） | 0.2579 ± 0.0377 | 0.2556 | +0.0024（基本持平） |
| mean accuracy of completed (weighted) | 0.3875 ± 0.0009 | **0.4045** | −0.0170 |
| feasible rate | **1.0000** | 1.000 | 相同 |
| mean_pcf / mean_rho / mean_level | 0.9500 / 0.2566 / 0.1315 | — | — |
| level fractions（0..6） | **[0.8685, 0.1315, 0, 0, 0, 0, 0]**（±0.0034） | [.6995,.1969,.0478,.0559,0,0,0]（48ep JSON action stats；mean rho .2838） | rho 仍仅 level0/1 |
| accuracy_source | **new_v2x_domain** | new_v2x_domain | 一致 |

**配对检验（48 个同 seed episodes，diff = urgency − DRL(5-seed seed-averaged)，双侧 paired t-test；first_wins=urgency 更高，second_wins=DRL 更高）**：
| 字段 | diff_mean | diff_std | t | p（双侧） | wins urgency / DRL | 解释 |
|---|---|---|---|---|---|---|
| reward | −0.21414 | 0.84305 | −1.7598 | **0.08495** | 20 / 28 | DRL 均值更高但配对检验未达 0.05 显著（趋势 favor DRL） |
| weighted_completion_rate (wcr) | +0.01084 | 0.01170 | 6.4189 | **6.24e-08** | 39 / 9 | **urgency 显著更高 wcr（更优）** |
| drop_ratio | +0.00928 | 0.01507 | 4.2652 | **9.57e-05** | 33 / 15 | urgency drop 更高（DRL 更优） |
| worst_user_drop_ratio | +0.01198 | 0.03771 | 2.2008 | **0.0327** | 34 / 14 | urgency worst-user drop 更高（DRL 更优） |
| completed_tasks | −10.2167 | 26.321 | −2.6892 | **0.00988** | 16 / 32 | DRL 完成更多 |
| completion_rate | −0.00797 | 0.02068 | −2.6712 | **0.01035** | 16 / 32 | DRL 完成率更高 |
| mean_accuracy_completed | +0.01693 | 0.00670 | 17.5096 | **3.15e-22** | 48 / 0 | **urgency 在全部 48 episodes 上 mean accuracy completed 更高** |
| mean_user_drop_ratio | +0.01014 | 0.01505 | 4.6672 | **2.57e-05** | 33 / 15 | urgency 平均用户 drop 更高（DRL 更优） |

逐 seed 配对检验（urgency − 单个 seed 的 48 ep）：
- reward：s0 diff −0.3717 (t −2.731, p **0.0089**)；s1 −0.0088 (p 0.9517)；s2 −0.2379 (p 0.0905)；s3 −0.1355 (p 0.3441)；s4 −0.3167 (t −2.273, p **0.0276**)。→ 5/5 seed 的均值都不低于 urgency（s1 基本持平），其中 s0、s4 单独显著高于 urgency。
- wcr：s0 +0.00868 (p 5.3e-05)；s1 +0.01320 (p 4.6e-09)；s2 +0.01149 (p 4.2e-08)；s3 +0.01158 (p 6.5e-08)；s4 +0.00922 (p 3.4e-06) → **urgency 在每个 seed 上 wcr 都显著更高**。

**总体结论（不夸大）**：扩展到 5 个独立 seed、48 episodes 后，DRL（p4_pure_cont）在 **reward（3.914 vs 3.700，+5.8%）、completed tasks、completion、drop、worst-user drop 均值、mean-user drop** 上优于 urgency_aware_grid；但 **wcr（0.3206 vs 0.3314）、mean accuracy of completed（0.3875 vs 0.4045）仍显著落后**（p 6e-8、3e-22；urgency 在 48/48 episodes 上 mean accuracy 更高），且 **reward 优势在 48-ep 配对检验中未达 0.05 显著（p=0.085；28/48 episodes DRL 更高）**。rho 使用仍仅 level0（86.9%）/level1（13.2%）。→ **5-seed 证据支持“平均 reward 更高、完成/丢包/公平性均值更好，但 wcr 与精度未超过强基线”，不能宣称全面超过**。

5-seed 与旧 3-seed（48 eps，参考值，不被覆盖）：3-seed mean reward 3.90603 ± 0.18350，wcr .32029，drop .04471，completion .82678，wd .11575；5-seed 3.91402 ± 0.14512，wcr .32057，drop .04460，completion .82728，wd .11427 → 新 seed 与既有 3 seed 高度一致，方差略降。

## 1. 新增 seeds 3,4：final ckpt / iter / val（全部 accuracy_source=new_v2x_domain，无 shaping）
| seed | final ckpt（p4 best） | final ckpt iter | p4 val best | p4 best_iter | 各阶段 best_iter（val best）：main → p2 → p3 → p4 |
|---|---|---|---|---|---|
| **3** | `runs/task_drl_newtab_L8_s3_p4/ckpt_best.pt` | **1240** | **3.9547** | 1240 | main 600 (3.3508) → p2 880 (3.6901) → p3 1150 (3.8808) → p4 1240 (3.9547) |
| **4** | `runs/task_drl_newtab_L8_s4_p4/ckpt_best.pt` | **1080** | **3.7808** | 1080 | main 520 (3.3694) → p2 820 (3.5295) → p3 1080 (3.7808) → p4 1080 (3.7808；p4 未超越 p3，沿用 p3 best ckpt) |

阶段详情（iter_start→iter_end，best_iter，best_val，elapsed，sec/it；均为 new_v2x_domain，shaping={}）：
- seed 3：main 0→600, best 600, val 3.3508, 425.5 s (0.709 s/it)；p2 600→900, best 880, val 3.6901, 227.9 s (0.760)；p3 880→1180, best 1150, val 3.8808, 211.1 s (0.704)；p4 1150→1390, best 1240, val 3.9547, 170.9 s (0.712)。
- seed 4：main 0→600, best 520, val 3.3694, 423.9 s (0.706)；p2 520→820, best 820, val 3.5295, 226.7 s (0.756)；p3 820→1120, best 1080, val 3.7808, 211.3 s (0.704)；p4 1080→1320, best 1080, val 3.7808, 172.1 s (0.717)。
- 总耗时（2 并行）：seed3 1035.4 s，seed4 1034.0 s；墙钟约 18.1 min（02:30:35→02:48:40），无 NaN（nan_skips=0），feasible 1.0。
- 说明：seed 3 的 p4 best val 3.9547 为 5 seed 中 val 最高；seed 4 p4 阶段未产生更优 val，`ckpt_best.pt` 保留 p3 的 iter1080 权重（best_val 3.7808），与主配方一致（p4 只是继续训练，val 不升则不替换）。

## 2. 5-seed per-seed final 指标（eval seeds 0–47，p4 best，确定性，原 env reward，new_v2x_domain）
| seed | ckpt_iter | val best | reward | reward std(ep) | completed/ep | completion | wcr | drop | wd mean | wd max | mean acc completed | mean_pcf | mean_level | level fracs (0/1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1330 | 3.8121 | 4.0716 | 1.4176 | 1060.75 | 0.8300 | 0.3227 | 0.0420 | 0.1132 | 0.2595 | 0.3888 | 0.950 | 0.134 | .8664/.1336 |
| 1 | 800 | 3.6124 | 3.7087 | 1.4942 | 1052.33 | 0.8235 | 0.3182 | 0.0485 | 0.1235 | 0.2342 | 0.3864 | 0.950 | 0.135 | .8648/.1352 |
| 2 | 1070 | 3.8041 | 3.9378 | 1.2591 | 1056.63 | 0.8268 | 0.3199 | 0.0437 | 0.1106 | 0.2146 | 0.3869 | 0.950 | 0.130 | .8698/.1302 |
| 3 | 1240 | 3.9547 | 3.8354 | 1.4318 | 1054.92 | 0.8255 | 0.3198 | 0.0460 | 0.1145 | 0.3140 | 0.3874 | 0.950 | 0.126 | .8737/.1263 |
| 4 | 1080 | 3.7808 | 4.0166 | 1.3760 | 1061.46 | 0.8306 | 0.3222 | 0.0428 | 0.1096 | 0.2674 | 0.3879 | 0.950 | 0.132 | .8678/.1322 |
| **mean±std** | | | **3.9140 ± 0.1451** | 1.3957 ± 0.0874 | **1057.22 ± 3.87** | **0.8273 ± 0.0030** | **0.3206 ± 0.0019** | **0.0446 ± 0.0027** | **0.1143 ± 0.0055** | **0.2579 ± 0.0377** | **0.3875 ± 0.0009** | 0.950 | **0.1315 ± 0.0034** | [.8685, .1315, 0,…] |
- 其他：feasible_rate mean=1.000（全部 240 episodes feasible）；frac_episodes_drop_le_1pct=0.0958；frac_episodes_worst_user_drop_le_1pct=0.0083；mean_drop_ratio .04437；max_drop_ratio .1135；mean_rho .25657。
- 所有 5 个 eval JSON 均 `accuracy_source=new_v2x_domain`，`dynamics.drop_penalty=2.0, backlog_penalty=0.02`（原 env reward；p4 无 shaping）。

## 3. 产物
- **5-seed 汇总 JSON**：`results/task_drl_final_5seed_48ep_summary.json`（含 per_seed、drl_5seed.cross_seed_mean_std、urgency_48ep、paired_reward_urgency_minus_drl、paired_fields_urgency_minus_drl、paired_reward_urgency_minus_each_seed、paired_wcr_urgency_minus_each_seed、seed_runs 的 final ckpt/iter/val 与各阶段、three_seed_reference、comparison_vs_urgency_48ep）。
- **seed3/4 eval 0–47 JSON**（lead 指定路径）：`results/task_drl_eval_newtab_L8_s3_p4_48ep.json`、`results/task_drl_eval_newtab_L8_s4_p4_48ep.json`。
- seeds 0–2 的 48-ep eval（已有，复用未改）：`results/task_drl_eval_newtab_L8_s{0,1,2}_p4_48ep.json`；原 3-seed 汇总 `results/task_drl_final_48ep_summary.json` 保留未覆盖（本文件重算前 3 seed reward mean 3.9060303170142436 与其完全一致）。
- 新训练 run：`runs/task_drl_newtab_L8_s3{,_p2,_p3,_p4}/`、`runs/task_drl_newtab_L8_s4{,_p2,_p3,_p4}/`（含 ckpt_best/ckpt_latest/ckpt_iter_*/train_log.csv/train_summary.json/run_meta.json/config_used.yaml，accuracy_source=new_v2x_domain，reward_shaping 全 0）。
- 流水线脚本（本人新增，位于 runs/ 下）：`runs/task_drl_newtab_seed_pipeline.ps1`（4 阶段顺序执行，从 ckpt_best 复制并自动读取 best_iter 作为 LR-restart 起点）；汇总重建脚本：`runs/task_drl_newtab_5seed_build.py`。
- 基线 48ep 来源：`results/task_baseline_recommended_48ep.json` 的 `final.urgency_aware_grid_per_episode` / `final.policies.urgency_aware_grid.summary`（task-baselines agent，新表 48 eps）。

## 4. 复现
```powershell
cd E:\Graduation_project\project-main\drl
& .\runs\task_drl_newtab_seed_pipeline.ps1 -Seed 3   # main600→p2 300→p3 300→p4 240；seed4 同
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s3_p4\ckpt_best.pt --tag newtab_L8_s3_p4_48ep --seeds 0-47
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s4_p4\ckpt_best.pt --tag newtab_L8_s4_p4_48ep --seeds 0-47
..\envs\rsma_sem\python.exe runs\task_drl_newtab_5seed_build.py   # 写 results\task_drl_final_5seed_48ep_summary.json
```
（配方/超参见 `configs/drl_task_train_newtable.yaml` 与 `results/task_drl_newtab_final_notes.md`/`results/task_drl_newtab_fair_notes.md`；p4 为纯奖励续训，p2/p3/p4 LR-restart 起点分别为上一阶段 ckpt_best 的 iter。）
> **重要更新（2026-12-24 02:55）**：本文件的 0–47 结果后来发现曾参与配方/选型（非严格 held-out），仅作开发/探索性结果。全新未见 eval seeds 48–95 的主确认结果见 `task_drl_final_5seed_heldout48_95_summary.json` 与 `task_drl_FINAL_REPORT.md` §4.1：reward 3.6607 vs urgency 3.5671（p=.50 不显著）、drop 4.92% vs 5.68%（p=.007 显著更低）、wcr .3178 vs .3304（p=2e−10 显著更低）。本文件旧结论不再作为主结论。
