# Task-level HRL 高负载 (λ=8, arrival_mean_mbps=40) 调优 notes — task-drl-trainer

日期：2026-12-24（UTC+8）。仅新增/修改本人文件：`hdrl/task_ppo.py`、`scripts/train_task.py`、`scripts/eval_task.py`、`configs/drl_task_train*.yaml`、`runs/task_drl_L40*/`、`runs/task_drl_newtab*/`、`results/task_drl_*`。未改旧文件/他人文件/README。

> **精度表切换事件**：新表 `semantic/results/v2x_domain/bleu_vs_rho_snr.json` 于 **2026-12-24 01:40:51** 落盘（source=`new_v2x_domain`, fallback=false）。本文件中每个 run/JSON 都标注 accuracy_source；**新表落地前结束的 clean old-fallback run 才可作为旧表结论；跨表在训 run 已全部停止并标记 `MIXED_TABLE_DO_NOT_USE.txt`，不作任何最终结果。**

## 1. 诊断 lead 的 `runs/task_drl_L40_old_s0`（old_archive_fallback，0→400 iter，458.85 s = 1.147 s/iter）
- val 仍在快速改善：val reward −8.17@300 → −7.54@350 → −5.45@380 → −4.915@400；train step reward 首行 −23.7 → −6.56@400；drop .41→.2295，wc .2642，val wd .3682，completion .6104。
- 但：LR 已到 3e-5 地板（cosine over 400 走完）；mean pcf 仅 **0.526**（仍在上升 .19@1→.39@250→.48@380→.52@400）；lower entropy ≈17.5（log_std≈−0.7→sd≈0.50，25 维探索噪声大）；upper mean level 3.0→0.21（rollout）。
- 结论：**主要是未收敛 + lower 探索/初始化问题**，不是方法上限。

## 2. 改进（均纯奖励、无 SCA 标签/解；训练期奖励塑形默认全 0，主结果未用）
| 改动 | 说明 |
|---|---|
| `train.init_lower_prior: {p_c: 0.8, mix: 0.0, beta_logit: 0.0, alpha_logit: 0.0}` | **通用工程先验初始化** lower 均值：`lower.mu.weight=0`, `bias=[pc_raw=2.4, 0*8, 0*8, −8*8]` → 初始确定性动作恰为 p_c=0.8、beta/alpha uniform、mix≈0.0003（全 MRT）。非 SCA 解、非启发式标签；之后仍由任务奖励学习状态依赖。 |
| `ppo.lower_log_std_init: -1.5`, `lower_log_std_blocks: {pc:-1.5, beta:-1.5, alpha:-1.5, mix:-2.0}`, `ent_coef_lower: 0` | 将 lower 探索 sd 从 0.50 降到 0.22（mix 0.135），去掉把 log_std 推大的 lower 熵奖励。upper 仍 Gaussian-free categorical。 |
| `ppo.lr_schedule_start_iter` / `ent_anneal_start_iter` | 支持续训时余弦 LR/熵退火相位重置（不改 ckpt）。例：从 iter400/590 续训 300–400 iter，lr 2e-4/1.2e-4→final。 |
| `train.init_upper_from: <ckpt>` | 只迁移纯奖励 DRL ckpt 的 `upper.*`（rho 分类头），lower 保持先验初始化、critic 新初始化。 |
| `train.init_model_from: <ckpt>` | **全新 run**（iter=0、全新优化器/选模）迁移整模型权重；用于新表落地后把旧表纯奖励 DRL 策略作为权重初始化，在新表下从头计 iter 训练（全部 rollout/val 都在新表下，不是中途换表）。来源写入 run_meta/train_summary/ckpt `model_init`。 |
| `train.reward_shaping`（可选，默认 0） | 训练期 GAE 目标可加 `extra_drop_penalty / extra_backlog_penalty / extra_expiring_penalty / extra_max_backlog_penalty`；验证/评估始终用 env 原始 reward；CSV 增列 `mean_train_reward`。**本报告所有 clean 结果 shaping 均为 0**（唯一下过的 shaping run 跨表被停止，未采用）。 |

新表（new_v2x_domain, mtime 2026-12-24 01:40:51, 35 entries）A(rho,SNR)：
| rho | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---|---|---|
| 0.25 | .3765 | .5196 | .5796 | .6008 | .6104 |
| 0.30 | .4270 | .5793 | .6424 | .6580 | .6576 |
| 0.40 | .5079 | .6483 | .6951 | .7081 | .7138 |
| 0.55 | .5469 | .6668 | .7061 | .7137 | .7192 |
| 0.70 | .5940 | .6932 | .7261 | .7307 | .7349 |
| 0.85 | .6154 | .7050 | .7233 | .7302 | .7317 |
| 1.00 | .6355 | .7142 | .7336 | .7401 | .7431 |

（旧表 fallback 值整体高约 4.8pp；新表 rho 低档降幅更大 → rho 的精度收益更陡。）

## 3. 实验清单（L40=arrival 40 Mbps；val=24 eps, 9000000/9100000/9200000+i；eval=保留 7000/2700000/3700000+i）
### 3.1 clean old_archive_fallback runs（新表落地前结束；ckpt/train_summary 内 accuracy_source=old_archive_fallback）
| run | 训练 | 耗时 | best_iter | val reward(best) | val drop | val wc | val comp | val wd(mean) | val pcf | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| `task_drl_L40_old_s0`（lead） | 0→400 | 458.9 s (1.15 s/it) | 400 | −4.9151 | .2295 | .2642 | .6104 | .3682 | .526 | scratch，基线 |
| `task_drl_L40_cont_old_s0` | 400→800（from old ckpt，LR 2e-4→2e-5/400，纯奖励） | 565.7 s (1.41 s/it) | 780 | 3.8348 (final 3.8283) | .0638 | .3556 | .8073 | .1480 | — | 证明旧 run 只是未收敛 |
| `task_drl_L40_prior_s0` | 0→600（scratch+先验 lower，lr 3e-4→3e-5/600） | 850.7 s (1.42 s/it，2–3 run 并行) | 590 | **4.1841** (final 4.1458) | .0572 | .3577 | .8121 | .1430 | .95 | 主方案 A |
| `task_drl_L40_uold_prior_s0` | 0→600（先验 lower + `init_upper_from=runs/task_drl_L40_old_s0/ckpt_latest.pt`） | 887.3 s (1.48 s/it) | 580 | **4.3462** (final 4.3040) | .0541 | .3593 | .8154 | .1205 | .95 | **旧表最佳** |
- 三 run 全程 `nan_skips=0`、feasible_rate=1.000、val_every=10；best 均按 val 选模。

### 3.2 保留 eval seeds 评估（确定性；old 表 ckpt 在 old 表落盘时评估）
| policy / ckpt | seeds | reward | completion | wcr | drop | worst-user drop mean | wd max | mean_level | source |
|---|---|---|---|---|---|---|---|---|---|
| **urgency_aware_grid**（baseline_summary, 12 eps） | eval 0–11 | **5.3702** | **.8389** | **.3867** | .0392 | **.1048** | .1950 | — | old fallback |
| `task_drl_L40_uold_prior_s0/ckpt_best.pt` (iter580) | eval 0–11 | 5.1535 | .8398 | .3706 | .0378 | .1096 | .1897 | .140 | old fallback |
| 同上 | eval 0–23 | 4.9401 | .8353 | .3683 | .0423 | .1153 | .2186 | .143 | old fallback |
| `task_drl_L40_prior_s0/ckpt_best.pt` (iter590) | eval 0–11 | 4.9708 | .8378 | .3697 | .0419 | .1070 | .1724 | .182 | old fallback |
| 同上 | eval 0–23 | 4.7623 | .8330 | .3671 | .0461 | .1272 | .2222 | .181 | old fallback |
| `task_drl_L40_prior_s0/ckpt_iter_0240.pt`（训练中途） | eval 0–23 | 3.6714 | .8107 | .3566 | .0675 | .2136 | .3430 | .248 | old fallback |
| `task_drl_L40_uold_prior_s0/ckpt_best.pt`（未重训，仅换新表评估） | eval 0–11 | 4.2535 | .8398 | .3251 | .0378 | .1096 | — | .140 | new_v2x_domain |
| 同上 | eval 0–23 | 4.0437 | .8353 | .3231 | .0423 | .1153 | — | .143 | new_v2x_domain |

对应 JSON：`results/task_drl_eval_L40_uold_prior_s0_best.json`（旧表）、`results/task_drl_eval_L40_uold_prior_s0_best_newtable.json`（新表未重训）、`results/task_drl_eval_L40_prior_s0_best.json`（旧表）、`results/task_drl_eval_L40_prior_s0_i240.json`（旧表）。

**对照结论（旧表，12 eps 同口径）**：最佳 DRL `uold_prior_s0` 在 reward (−0.22)、wcr (−0.016)、mean worst-user drop (+0.005) 上**仍略低于** urgency_aware_grid；在 completion (+0.0009)、drop (−0.0014)、wd_max (−0.005) 上略好。即 **“非常接近但未超过强启发式”**（reward 95.9%、wcr 95.8%），不宣称超过。旧表下从 −4.915 提升到 5.15（12 eps）/4.94（24 eps）。

### 3.3 跨表在训被停止（**不作结果**；目录已放 `MIXED_TABLE_DO_NOT_USE.txt`）
- `task_drl_L40_prior_s1`：旧表训到约 iter 300 后于 ~305 自动切新表，至 ~326 被停止；无 train_summary。
- `task_drl_L40_prior_s0_p2pure`、`..._p2shaped`：从 prior_s0 iter590 best 复制续训（LR 1.2e-4→1.2e-5/300；p2shaped 另加 shaping {expiring .6, max_backlog .08, drop .3}）；旧表到约 iter 700，~705 自动切新表，~710 起 val 显示 wcr 从 .36→.316（新表 A 较低）；被停止，无 summary；**不得使用其中 ckpt / 数值**。
- 注：`task_drl_L40_prior/` 是空的自检目录（`_sanity_no_save`，无 ckpt）。

## 4. 新表（new_v2x_domain）smoke（全 iter 均为新表，明确非最终结果）
| run | 配置 | iters | 耗时 | 说明 |
|---|---|---|---|---|
| `runs/task_drl_newtab_smoke_L40` | `drl_task_train_L40_prior.yaml`（scratch+先验 lower；arrival 40） | 40 | 28.7 s (0.72 s/it，空闲机) | source=new_v2x_domain；val 初始 **−3.4927**（wc .2530, comp .6675, drop .1911, wd .2978）→ iter20 −8.723 → iter30 −9.688 → iter40 **−8.4126**（wc .2304, drop .3006）；处于与旧表相同的“均匀探索先验瞬态”，已从 iter30 回升、无 NaN/崩溃。**只是 smoke，不是最终结果**（未收敛，best_iter=0）。 |
| `runs/task_drl_newtab_smoke_ft` | `drl_task_train_newtable.yaml` + `init_model_from=runs/task_drl_L40_uold_prior_s0/ckpt_best.pt` | 2 | 1.7 s | 验证新表下 clean 权重初始化机制：初始 val **3.4609**（wc .3154, comp .8164, drop .0531, wd .1161）→ iter2 3.4063；source=new_v2x_domain。**只是 smoke**。 |

## 5. 最终训练准备（等 lead 告知 task-baselines 重选后的推荐 λ）
- 新表已自动生效：`dynamics.accuracy_path: null` → `new_v2x_domain`（fallback=false），无需改代码。baselines 的 `results/task_baseline_summary.json` 在 01:43 时仍是旧表数字（旧 recommended λ=8）；等待其重选后的 λ。
- 已备好 `configs/drl_task_train_newtable.yaml`：与旧表最佳方案同超参（先验 lower p_c=.8/mix=0/uniform、lower_log_std −1.5/−2.0、ent_lower=0、rollout40、iters600、cosine 3e-4→3e-5、ent_upper 1e-3→1e-4 over 200、val24/every10/save10、select reward、纯 env reward/shaping 0），`arrival_mean_mbps` 为占位 40.0，**必须按推荐 λ 覆盖**（arrival_mean_mbps = 5·λ）。
- 最终训练命令（每 seed 独立 run；无中途换表；全 iter 新表）：
```powershell
cd E:\Graduation_project\project-main\drl
# λ = 推荐 tasks/slot/user；arrival_mean_mbps = 5*λ（例：λ=8 → 40）
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml `
    --out task_drl_newtab_L<λ>_s0 --seed 0 --iters 600 --set dynamics.arrival_mean_mbps=<5*λ>
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml `
    --out task_drl_newtab_L<λ>_s1 --seed 1 --iters 600 --set dynamics.arrival_mean_mbps=<5*λ>
# 若新表推荐奖励参数与默认不同：追加 --set dynamics.drop_penalty=... --set dynamics.backlog_penalty=...
# 可选 clean 权重初始化（旧表纯奖励 DRL → 新表从头计 iter，全 rollout/val 用新表；来源记录在 model_init）：
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml `
    --out task_drl_newtab_L<λ>_ft_s0 --seed 0 --iters 300 --set dynamics.arrival_mean_mbps=<5*λ> `
    --set train.init_model_from=runs/task_drl_L40_uold_prior_s0/ckpt_best.pt
# 可选：只迁旧表纯奖励 DRL 的 upper 头、lower 先验： --set train.init_upper_from=runs/task_drl_L40_old_s0/ckpt_latest.pt
# 断点续训（同一新表、同一 run）： --resume --iters <additional>
```
- 最终评估（每个 ckpt，保留 eval seeds；`--out` 自动写 `results/task_drl_eval_<tag>.json`；JSON 与输出会标 accuracy_source）：
```powershell
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L<λ>_s0\ckpt_best.pt --tag newtab_L<λ>_s0 --seeds 0-23
# 如需更多 eval episodes: --seeds 0-47；--split val 仅诊断
```
- 预计时间：空闲机 0.65–0.75 s/iter（新表 smoke 实测 0.72 s/it）；多 run 并行/其他 agent 负载下 1.2–1.5 s/iter → 600 iter ≈ 7.5–15 min/run（单线程 torch，1 核/run；16 逻辑核，建议 2–3 run 并行）。
- 注意：新表下旧表 ckpt 未重训时 eval 0–23 的 wcr 从 .3683 降到 .3231，reward 4.94→4.04；新表重训需重新学习 rho/奖励权衡（新表 rho 低档 A 更低、rho 的精度收益更陡），因此**最终数字必须以新表下重新训练/评估的 run 为准**。

## 6. 文件与 accuracy_source 一览
- 代码：`hdrl/task_ppo.py`（TaskHybridPolicy/TaskPPOTrainer/新先验与调度/init_upper_from/init_model_from/reward_shaping 选项）、`scripts/train_task.py`（自检+训练入口）、`scripts/eval_task.py`（评估）。
- 配置：`configs/drl_task_train.yaml`（base，默认 scratch，新选项默认关闭）、`configs/drl_task_train_L40_prior.yaml`（旧表 L40 调优配置）、`configs/drl_task_train_newtable.yaml`（新表最终配置，λ 待覆盖）。
- clean old-fallback runs：`runs/task_drl_L40_old_s0`（lead）、`runs/task_drl_L40_cont_old_s0`、`runs/task_drl_L40_prior_s0`、`runs/task_drl_L40_uold_prior_s0`；其 train_summary/ckpt 内 `accuracy_source=old_archive_fallback`。
- mixed（禁用）：`runs/task_drl_L40_prior_s1`、`runs/task_drl_L40_prior_s0_p2pure`、`runs/task_drl_L40_prior_s0_p2shaped`（含 `MIXED_TABLE_DO_NOT_USE.txt`）。
- new-table smokes：`runs/task_drl_newtab_smoke_L40`、`runs/task_drl_newtab_smoke_ft`（accuracy_source=new_v2x_domain；非最终）。
- results：`task_drl_selftest.json`、`task_drl_smoke.json`、`task_drl_notes.md`、`task_drl_eval_short*.json`（14 Mbps 旧表短训）、`task_drl_eval_L40_*.json`（见 §3.2）、`task_drl_L40_notes.md`（本文件）。
