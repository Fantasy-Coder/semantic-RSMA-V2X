# Task-level discrete-档位 HRL (PPO) — train/eval notes

日期：2026-12-24（UTC+8）。分工：task-drl-trainer。**仅新增**以下文件；未修改既有 `hdrl/`、README、旧 configs/runs/results，未删除任何文件。

## 0. 结论速览

- 已实现**真正离散上层** `TaskHybridPolicy`：state(77) → 每用户 7 档 categorical logits（K×7），训练采样 level index，评估 argmax；下层 Gaussian(85→25) 经 `lower_transform` 输出 p_c/beta/alpha/mix；`joint_log_prob` 用**采样 level 的 categorical log-prob + 下层 Gaussian** 精确重算（自检 maxdiff=0 / 2e-6）。`state_dim=77, lower_dim=25, lower_in_dim=85, upper_dim=8, n_levels=7`。
- 自检 **59/59 通过**（`results/task_drl_selftest.json`，约 4–5 s）：forward/backward/NaN、categorical 精确性、热启动 37→85 列映射、原子 checkpoint、resume 权重/优化器/CSV append、损坏 latest 回退。
- 默认配置（scratch，rollout40，T20，val24）：**60 iters 用时 66.7 s = 1.11 s/iter**（单线程；另一时段 1.3–1.4 s/iter，含竞争）。无 NaN（`nan_skips=0`）。
- 短训 val（9000000/9100000/9200000 + i, i=0..23）：reward **7.1235 → 8.3483**，completion **0.9292 → 0.9814**，drop **0.0141 → 0.0000**，worst-user drop **0.0769 → 0.0000**，accuracy-weighted completion **0.4003 → 0.4229**，feasible 1.000。
- 保留 eval seeds（7000+/2700000+/3700000+，24 eps，iter60 best ckpt，确定性）：completed **435.38/ep**（pooled 0.9826），accuracy-weighted completion **0.4233**，drop **0.0000**，worst-user drop mean/max **0.0000/0.0000**，reward **8.2513**，feasible **1.0000**，mean rho 0.250（level 0）。
- **重要发现**：从 `runs/ordinary_static/ckpt_best.pt` 热启动 *lower* 在任务级环境里**有害**（静态策略 beta/alpha 已饱和 one-hot、p_c 顶格/内点，整任务多用户服务下其余用户几乎无速率 → drop≈0.598）。30 iter 对照：scratch val 8.124 vs upper_trunk-only 8.078 vs lower+upper_trunk **−21.736（卡住）**。因此默认 config 改为 **scratch**；仍保留并验证 `lower` / `upper_trunk` / `lower+upper_trunk` 热启动能力（若需要可 `--set` 开启，推荐最多 `upper_trunk`）。
- 当前精度表 source=**old_archive_fallback**（测试时新表 `semantic/results/v2x_domain/bleu_vs_rho_snr.json` 尚不存在）。新表一旦生成：训练中 `_maybe_reload_accuracy` 每 iter 非强制加载探测（path+mtime+size 缓存键），训练/验证 env 自动切换并在日志 `accuracy_source` 列体现；评估 `eval_task.py` 每次 `force_reload_accuracy=True` 重新读取。已用临时表副本验证切换逻辑（见 §5）。
- 默认奖励（drop_penalty=2.0, backlog=0.02）+ fallback 表下，确定性策略收敛为**所有用户 rho=0.25（level 0）**；这是学出的选择（采样分布从均匀 H=15.57 收窄到 H≈9.8；训练 rollout mean level 2.99→0.86），不是硬编码。下层也学到改进（相对零动作 lower：加权完成 0.4032→0.4233，completion 0.9348→0.9826，reward 7.112→8.2513）。per-user 分类头/状态在更有利的精度-负载权衡下可产生不同档位；若 lead 希望更高 rho，可调 `dynamics.drop_penalty/backlog_penalty` 或等新表（无需改代码）。

## 1. 新增文件

| 文件 | 作用 |
|---|---|
| `hdrl/task_ppo.py` | `TaskHybridPolicy`（CategoricalUpper + GaussianPolicy lower）、`TaskPPOTrainer`（适配 TaskDynamicEnv、任务级统计、GAE/PPO、cosine LR/熵退火、val 选模、原子保存/容错 resume、精度表自动重载）、`atomic_torch_save` |
| `scripts/train_task.py` | 训练入口：`--cfg/--out/--iters/--rollout/--seed/--resume/--scratch/--set/--threads/--self-test`；写 `run_meta.json/config_used.yaml/train_summary.json`（原子） |
| `scripts/eval_task.py` | 评估入口：`--ckpt/--tag/--seeds/--split eval\|val\|train/--stochastic/--set/--out`；输出任务级指标 + 逐 episode rows → `results/task_drl_eval_<tag>.json` |
| `configs/drl_task_train.yaml` | 默认训练配置（见 §3 超参）；`init_from_static: null`（scratch 默认），注释含热启动用法与 30-iter 对照 |
| `runs/task_drl_short60/` | **主短训产物**：默认配置、scratch、seed0、60 iters；`ckpt_best.pt`（iter60）、`ckpt_iter_0010..0060.pt`、`ckpt_latest.pt`、`train_log.csv`(60行+header)、`train_summary.json`(含 val_initial/val_final) |
| `runs/task_drl_smoke/` | 2 iter + `--resume --iters 2` → iter4 的 resume 烟测（早期默认含 warm lower；仅作 resume 证据） |
| `runs/task_drl_short30_scratch/` | 30 iters scratch（later `--resume --iters 30` → 60；证明续训与确定性复现：和新 60-iter fresh run 的 val 曲线一致） |
| `runs/task_drl_short30_warm/`、`runs/task_drl_short30_utrunk/` | 30-iter 热启动对照（lower+upper_trunk / upper_trunk only） |
| `runs/task_drl_selftest/` | 自检临时 run 目录（含 `acc_reload/` 精度表重载测试；保留不删） |
| `runs/task_drl_*_stdout.log` | 各次训练 stdout 记录 |
| `results/task_drl_selftest.json` | 59 项自检证据 |
| `results/task_drl_smoke.json` | 聚合烟测证据（自检 + 60-iter val/eval + 热启动对照 + 固定动作诊断） |
| `results/task_drl_eval_short60.json` | **iter60 best ckpt 在保留 eval seeds 0–23 上的评估（主）** |
| `results/task_drl_eval_short30_scratch.json`、`results/task_drl_eval_short60_scratch.json`、`results/task_drl_eval_short60_val_check.json` | 评估脚本附加证据（iter30/iter60(resumed run)/val split 0–5 路径检查） |
| `results/task_drl_notes.md` | 本文件 |

## 2. 实现要点

### 2.1 策略（`hdrl/task_ppo.py::TaskHybridPolicy`）
- `upper = CategoricalUpper`: `Linear(77,128)-ReLU-Linear(128,128)-ReLU-Linear(128,K*7)`，zero-init 分类头 → 初始均匀先验（H=K·ln7=15.567）。输出 `[B,K,7]` logits。
- `lower = GaussianPolicy(77+8=85 → 25, hidden=128, log_std_init=-0.7)`（复用 `hdrl.agents.GaussianPolicy`）；输入 `[state, rho_table[levels]]`，即 `env.lower_obs(ctx, snapped_rho)` 布局。
- `sample(state, deterministic)`: 训练 `Categorical(logits).sample()` 得 level∈{0..6}^K → `rho=RHO_LEVELS[level]` → lower 采样 `u=mu+sd*randn`；评估 `level=argmax(logits)`, `u=mu`。
- `joint_log_prob(state, levels, u)` = `Σ_k log Cat(level_k)`（`F.cross_entropy` on `[B*K,7]`，等价 log_softmax gather，自检 maxdiff=0） + `lower.log_prob_raw([state, rho[level]], u)`。**不使用 env rounding 的连续 Gaussian 近似**。
- `joint_entropy(state)` = 上层每样本 `Σ_k H(Cat_k)` 的 batch 均值 + 下层高斯熵。
- 行动：`env.step_ctx_levels(ctx, levels[i], p_c, beta, alpha, mix)`，`lower_transform(u_raw[i],K,M,0.0)`（residual 关闭）。

### 2.2 训练器（`TaskPPOTrainer`）
- 环境：`TaskDynamicEnv(spec, TaskDynamicConfig(**cfg.dynamics), env_seed_base=20000,h=2100000,arrival=3000000)`；验证 `TaskDynamicEnv(...)` 用独立种子 `val_env=9000000/val_h=9100000/val_arrival=9200000`（不与训练、最终 eval 重叠）。`obs_mode=v1`，`T=20`，`state_dim=77, lower_dim=25, lower_in_dim=85, upper_dim=8`。
- rollout：`n=rollout` 个**顺序唯一** episode（train_ep_counter 持久化于 ckpt，resume 不重放）；每时隙批量采样上层/下层，逐步调用 `step_ctx_levels`；奖励 `info` 直接用 env reward；GAE(γ=.95, λ=.95) 终端 bootstrap 0；critic `CentralCritic(77,128)` 仅训练。
- PPO：epochs=6, batch=256, clip=.2, 自适应 `target_kl=.05` 早停 epoch（1.5×target），`vloss_coef=.5`，`max_grad_norm=.5`；loss/梯度非有限时跳过该 minibatch 并计 `nan_skips`（本次全部 0）。π/critic 各自 Adam；cosine LR `lr_policy 3e-4→3e-5`、`lr_critic 1e-3→1e-4`（`lr_decay_iters=400`）。熵：upper `1e-3→1e-4`、lower `5e-4→5e-5`，`ent_anneal_iters=200`线性退火。
- 统计（每 iter，来自终态 ctx）：mean reward/std、weighted_completed、completion_rate、accuracy_weighted_completion_rate、drop_ratio、drop_ratio_ep、worst-user drop（mean/max）、feasible_rate、mean_accuracy_of_completed、mean_rho、mean_level、mean_pcf、level_frac_0..6、各 loss/KL/clipfrac/熵/lr/grad_norm/nan_skips、val 指标、best、accuracy_source。CSV **追加写**（resume 不重复 header）。
- 验证 `validate()`：24 个 val episodes，确定性策略，任务级指标（`val_reward, val_weighted_completion_rate, val_completion_rate, val_drop_ratio, val_worst_user_drop_ratio, val_feasible_rate, val_mean_rho, val_mean_level, val_mean_pcf, ...`）；`select.metric=reward`（也支持 `constrained`/`weighted_completion`/`completion`）。`iter 1` 与每 `val_every=10` 做 val；新的 best 保存 `ckpt_best.pt`，同时单独保存 `ckpt_best_reward.pt`。初始 val（iter0）也参与选模并落盘。
- checkpoint：每 iter `ckpt_latest.pt`（原子）；每 `save_every=10` 存 `ckpt_iter_XXXX.pt`；best 存 `ckpt_best.pt`/`ckpt_best_reward.pt`。内容含 model/critic、opt states、iter、best_val/best_iter、stale、train_ep_counter、RNG(torch/numpy/python)、dims、accuracy meta、warmstart info、initial_val/last_val/elapsed_total_s。
- **原子 replace**：`atomic_torch_save` 同目录唯一临时文件 `.ckpt_latest.pt.tmp.<pid>.<ns>` → `flush+fsync` → `os.replace`（PermissionError 重试 5 次 backoff）；finally 清理残余 tmp。`--resume`：优先 `ckpt_latest.pt`；若损坏/不可读则按 iter 倒序回退 `ckpt_iter_*.pt` 并打印 WARN；全失败才报错。
- `--resume --iters N`：从 ckpt iter 继续跑 **N 个额外 iter**（与 train_dynamic_v2 语义一致）。`train_summary.json` 中 `iters_run` 为本次，`iter_end`/`iters_done_total` 为累计；`elapsed_total_s` 为跨调用累计（ckpt 持久化）。
- 精度表：每 iter 开始 `_maybe_reload_accuracy()` → `load_accuracy_table(path,archive,allow_fallback)`；若对象变化则同时替换 train/val env 的 `accuracy_table` 与 `accuracy_meta`（返回 meta 供打印）。`auto_reload_accuracy: true`（默认）；`--set train.auto_reload_accuracy=false` 可关。

### 2.3 热启动（可选；默认关闭）
- `train.init_from_static`（默认 null）+ `train.warmstart`（`lower+upper_trunk` / `upper_trunk` / `lower`；`--scratch` 等价 null）。
- 仅从**纯奖励**静态 actor `runs/ordinary_static/ckpt_best.pt`（κ=0 静态普通 RSMA，state_dim=29=K·3+5，lower_in=37=29+8）。**不读取任何 SCA 标签/解**。
- 映射（37→85）：旧 `[user_k(3) | glob(5) | rho(8)]` → 新 `[user_k(9) | glob(5) | rho(8)]`：通道 3 列拷贝到每用户前 3 列；新增队列 6 列（q、age、4 deadline buckets）**零初始化**；glob 5、rho 8 原位拷贝；`lower.trunk.2/mu/log_std/bias` 同形拷贝。`upper_trunk`：`upper.trunk.0`（29→77，同列映射）与 `upper.trunk.2` 拷贝；新分类头保持零初始化（不把旧 Gaussian rho 均值当标签）。critic 不迁移。
- 自检逐列验证了等值/零初始化（见 `results/task_drl_selftest.json`）。

## 3. 默认超参（`configs/drl_task_train.yaml`）与最终训练命令

| 项 | 默认值 |
|---|---|
| cell | K=8,M=4,eta=.6,kappa=0,s_bar=5e7,rho_c=.25 |
| dynamics | T=20, slot_ms=5.0, channel_rho=.8, task_sem_mbit=.025, deadline_slots=4, deadline_buckets=4, queue_cap_tasks=40, queue_scale_tasks=8, arrival_mean_mbps=14.0, drop_penalty=2.0, backlog_penalty=.02, terminal/comp/infeasible=0, gamma_mode=private, allow_archive_fallback=true |
| ppo | rollout=40, iters=400（建议 300–600）, epochs=6, batch=256, gamma=.95, gae=.95, clip=.2, target_kl=.05, vloss_coef=.5, hidden=128, log_std_init=-.7, max_grad_norm=.5 |
| 优化 | lr_policy 3e-4→3e-5, lr_critic 1e-3→1e-4, cosine, lr_decay_iters=400 |
| 熵 | ent_coef_upper 1e-3→1e-4, ent_coef_lower 5e-4→5e-5, ent_anneal_iters=200 |
| 验证/保存 | val_every=10, val_episodes=24, save_every=10, val_initial=true, print_every=5, early_stop_patience=0（关） |
| 选模 | select.metric=reward（best = val_reward；drop_target=.015/penalty=200 仅 constrained 时用） |
| 种子 | train 20000/2100000/3000000 + i；val 9000000/9100000/9200000 + i；eval 7000/2700000/3700000 + i |
| 初始化 | scratch（默认）；可选热启动见 §2.3 |

最终训练（等 lead 确认新精度表/负载后；每 run 单线程，建议并行 ≤ 可用核数；不要与此 smoke 目录混用）：

```powershell
cd E:\Graduation_project\project-main\drl
# 默认负载/奖励，多 seed（--seed 影响网络初始化与探索 RNG；episode 种子序列由 env bases 决定）
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train.yaml --out task_drl_final_s0 --seed 0
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train.yaml --out task_drl_final_s1 --seed 1 --iters 400
# 新负载/奖励点（示例；--set 覆盖 yaml，值按 YAML 字面量解析）：
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train.yaml --out task_drl_final_L20_s0 --seed 0 `
    --set dynamics.arrival_mean_mbps=20.0 --set dynamics.drop_penalty=2.0 --set dynamics.backlog_penalty=0.02
# 中断/分段续训（N 为本次额外 iter；ckpt_latest 损坏会自动回退 ckpt_iter_*）：
..\envs\rsma_sem\python.exe scripts\train_task.py --out task_drl_final_s0 --seed 0 --resume --iters 200
# 可选仅 upper trunk 热启动（30-iter 诊断与 scratch 接近：8.078 vs 8.124）：
..\envs\rsma_sem\python.exe scripts\train_task.py --out task_drl_final_warmut_s0 --seed 0 `
    --set train.init_from_static=runs/ordinary_static/ckpt_best.pt --set train.warmstart=upper_trunk
```

最终评估（保留 eval seeds，默认 `--seeds 0-23`；可 `0-47`）：

```powershell
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_final_s0\ckpt_best.pt --tag task_drl_final_s0 --seeds 0-23
# 可选：--split val（诊断，用 9000000+） / --stochastic / --set dynamics.arrival_mean_mbps=20.0 / --out 指定 JSON
```
输出 JSON：`results/task_drl_eval_<tag>.json`（summary + episodes）。summary 含：`pooled_completion_rate, pooled_accuracy_weighted_completion_rate, pooled_drop_ratio, mean_reward_per_episode, std_reward_per_episode, mean_worst_user_drop_ratio, max_worst_user_drop_ratio, max_drop_ratio, mean_completion_rate, frac_episodes_drop_le_1pct, frac_episodes_worst_user_drop_le_1pct, frac_episodes_drop_zero, mean_feasible_rate, frac_episodes_all_feasible, mean_accuracy_completed_weighted, mean_completed_tasks_per_episode, mean_weighted_completed_per_episode, mean_rho, mean_level, mean_level_fracs, mean_pcf, ...`（逐任务计数 `total_arrived/completed/dropped_tasks, total_weighted_completed` 来自 `task_env.summarize_episodes`）。feasible 口径：步级 `info["feasible"]`；另给 `power_infeasible_steps`/`infeasible_serve_steps`（本次均 0）。

## 4. Smoke / 短训结果

### 4.1 自检（`--self-test`）
`results/task_drl_selftest.json`：**59 checks, 0 failed, 4.1–4.9 s**。涵盖：
- dims：state 77 / lower 25 / lower_in 85 / upper 8 / 7 levels；
- upper logits `(B,8,7)`、levels dtype long & range 0..6、`rho_table[levels] == env.snap_rho_action(levels)`、lower 输入 `[state, rho]` 与 `env.lower_obs(ctx, snapped)` 一致、`lower_transform` 输出有限且 beta 和为 1；
- `upper.log_prob == log_softmax gather`（maxdiff 0.00e+00）；`joint == upper + lower Gaussian`（maxdiff 1.9e-06）；换 level 后 log_prob 改变（mean|Δ|≈0.116）→ 确认按采样 level 算；零头时 `H_upper == K·ln7 = 15.5673`；
- 确定性：upper=argmax、lower=mu；
- backward：梯度全部有限；upper head、lower trunk、lower log_std 有非零梯度；零头时 upper trunk 梯度为 0（预期，head.weight=0 阻断），更新 head 后 upper trunk 梯度非零；SGD 后参数有限；
- warmstart：37→85 形状、user 3 列/glob 5 列/rho 8 列逐位相等、queue 6 列零初始化、lower hidden/mu/log_std 拷贝、upper trunk 同映射、upper head 全零、不含旧 Gaussian head；
- ckpt：iter1 保存 latest+iter_0001、无 `.tmp.` 残留；新实例 `load_latest` 恢复 iter/权重/best/ep_counter/优化器 state；继续 1 iter → CSV 2 行→3 行且仅 1 个 header；**破坏 ckpt_latest.pt 后**回退 `ckpt_iter_0002.pt` 并 WARN；重写 latest 后可读。

### 4.2 主短训（fresh，default config/scratch，`runs/task_drl_short60`）
命令：`python scripts/train_task.py --cfg configs/drl_task_train.yaml --out task_drl_short60 --iters 60`
总耗时 **66.72 s → 1.11 s/iter**（单线程）；`nan_skips=0` 全程；`early_stopped=false`；best_iter=60；val 24 eps。

| iter | train mean_r | train mean_level | ent_upper | val reward | val wc | val completion | val drop | val worst-user drop | val mean rho |
|---|---|---|---|---|---|---|---|---|---|
| 0 (initial) | – | – | – | 7.1235 | 0.4003 | 0.9292 | 0.0141 | 0.0769 | 0.250 |
| 1 | -7.305 | 2.988 | 15.565 | -5.6835 | 0.3024 | 0.5900 | 0.2705 | 0.6358 | 0.493 |
| 10 | -5.101 | 2.698 | 15.352 | 6.6370 | 0.4051 | 0.9053 | 0.0271 | 0.1398 | 0.269 |
| 20 | -1.529 | 2.199 | 14.570 | 7.6808 | 0.4124 | 0.9452 | 0.0075 | 0.0431 | 0.256 |
| 30 | 3.966 | 1.497 | 12.959 | 8.1240 | 0.4164 | 0.9666 | 0.0004 | 0.0028 | 0.250 |
| 40 | 5.746 | 1.192 | 11.441 | 8.2399 | 0.4198 | 0.9745 | 0.0001 | 0.0007 | 0.250 |
| 50 | 6.558 | 0.987 | 10.479 | 8.3072 | 0.4217 | 0.9787 | 0.0000 | 0.0000 | 0.250 |
| 60 | 7.419 | 0.859 | 9.818 | **8.3483** | **0.4229** | **0.9814** | **0.0000** | **0.0000** | 0.250 |

- iter1 的 val 较差（-5.68）是均匀探索先验下 argmax 退化为 level0+早期训练扰动所致；第 10 iter 起单调改善。训练 rollout reward 从首行 -7.31 升至 iter60 +7.42（含探索熵），不再崩；val reward 7.12→8.35 高于初始（初始下层的随机扰动使 greedy 略低于固定零动作的 7.11）。
- feasible_rate 全程 1.000；`val_mean_accuracy_completed` 约 0.4308（weighted/completed）。

### 4.3 评估（保留 eval seeds 0–23，iter60 `ckpt_best.pt`，确定性）
`results/task_drl_eval_short60.json`（命令 `eval_task.py --ckpt runs\task_drl_short60\ckpt_best.pt --tag short60 --seeds 0-23`，0.6 s，24 eps，env 7000+ / h 2700000+ / arrival 3700000+）：

| 指标 | 值 |
|---|---|
| n_episodes | 24 |
| mean_reward_per_episode | **8.2513**（std 0.3565） |
| mean_completed_tasks_per_episode | **435.375**（arrived 约 443.04/ep） |
| pooled_completion_rate | **0.9826** |
| pooled_accuracy_weighted_completion_rate（weighted completion） | **0.42335** |
| mean_accuracy_completed_weighted | 0.43084 |
| pooled_drop_ratio | **0.0000** |
| mean_worst_user_drop_ratio / max | **0.0000 / 0.0000** |
| frac_episodes_drop_le_1pct / worst-user≤1% | 1.0 / 1.0 |
| mean_feasible_rate / frac_episodes_all_feasible | **1.0000 / 1.0** |
| mean_rho / mean_level | 0.250 / 0.00 |
| mean_pcf | 0.22186 |
| accuracy_source | old_archive_fallback |

对照（30 iter ckpt，同 eval seeds）：reward 7.9815，completed 428.50/ep，pooled completion 0.9671，wc 0.4166，drop 0.0013，worst-user drop mean 0.0083/max 0.0571 → **60 iter 继续提升**。固定零动作 lower（诊断，val seeds 0–5，level0）：reward 7.112，completion 0.9348，wc 0.4032，drop 0.0142，worst-user drop 0.0822 → 学到的策略优于该固定基准。

### 4.4 热启动 30-iter 对照（val 24 eps，seed0，rollout40）
| 初始化 | val reward iter0 → iter30 | val wc iter30 | val completion iter30 | val drop iter30 | val worst-user drop iter30 |
|---|---|---|---|---|---|
| scratch | 7.1235 → **8.1240** | 0.4164 | 0.9666 | 0.00037 | 0.0028 |
| upper_trunk only | 7.1235 → 8.0781 | 0.4155 | 0.9646 | 0.00102 | 0.0078 |
| lower+upper_trunk | −22.2725 → **−21.7362**（卡住；rollout reward −13.55→−11.80） | 0.1509 | 0.2500 | 0.5907 | 0.8508 |

固定 lower 诊断（val seeds 0–5）：静态热启动 lower 在所有 rho 档 completion 均 ≈0.2566、drop≈0.5978（rho 只影响 A，因为 c_k 低到 integer task 服务几乎只对少数用户发生）；零动作 lower 在 level0: completion 0.9348/drop 0.0142。这解释了为什么 warm lower 在任务级环境不适用，也说明默认必须 scratch。**结论：最终训练用 scratch（默认）；如 lead 坚持要 warm，请只用 `upper_trunk`。**

## 5. 精度表自动切换验证
- 测试时 `semantic/results/v2x_domain/bleu_vs_rho_snr.json` **不存在**（01:11 复查：`v2x_domain_train.log` 显示重训进行到 epoch 60/200，目录仅有 `ckpt_last.pth`，表尚未落盘）→ 所有日志/评估标记 `old_archive_fallback`（`fallback=true`）。
- 临时把旧表复制到 `runs/task_drl_selftest/acc_reload/fake_bleu_vs_rho_snr.json`，`dynamics.accuracy_path` 指向它；训练器构造后 source=new_v2x_domain；随后改写该文件（值×2、size/mtime 改变）→ `_maybe_reload_accuracy()` 返回新 meta，train/val env 的 `accuracy_table` 同时切到新对象（max value 1.0），再次调用返回 None（no-op）。说明真实新表落地后：新训练的首次环境构造即使用新表；运行中的训练每 iter 探测自动切换并记录 `accuracy_source`；eval 每次强制重读。
- 注意：切换发生在 iter 边界；同一 rollout 内不会变表；日志里该 iter 的 `accuracy_source` 列即当前表。

## 6. 注意事项 / 留待 lead 决定
1. 当前短训只是“可运行+能学”的证据（60 iters，fallback old A，默认负载 14 Mbps / 默认奖励）。**未跑最终 300–600 iters 多 seed**，等新表/负载点确认。
2. 确定性策略在默认 reward/负载下选 rho=0.25（level0）；若最终指标更看重 accuracy-weighted completion（fallback 表下 level1 的 wc 曾略高）或新表改变了精度-速率权衡，可调 `dynamics.drop_penalty`/`backlog_penalty`（奖励设计）或让新表驱动；分类头是 per-user 的，学到的档位可随状态分化。训练 wrap-up 后可检查 `results/task_drl_eval_*.json` 的 `mean_level_fracs` 与 `summary.mean_level`。
3. 我使用过保留 eval seeds（7000+/2700000+/3700000+，0–23）仅用于报告这个短训 ckpt 的任务级指标；**所有超参与配置选择仅基于 val 集（9000000+/9100000+/9200000+）**，未用 eval seeds 调参。
4. 新增与否决：我没有改 `configs/drl_task_baselines.yaml`（非我新增，未触碰）；我的 `configs/` 只有 `drl_task_train.yaml`。
5. 训练速度受同机其他 agent 负载影响：单线程 1.0–1.4 s/iter（rollout40），val 24 eps 约 0.5–0.9 s；60 iter 总 67–83 s。目标 <2 s/iter 达成。
6. `train_task.py --iters N` 是**额外**迭代数（与 `train_dynamic_v2.py` 一致）；分段续训时用 `--resume --iters N`。实际上确保 resume 后 `iter_end = 原 iter + N`。
7. 新表文件名/路径不变（`semantic/results/v2x_domain/bleu_vs_rho_snr.json`）无需改任何代码/配置；若 lead 把新表放到别处，请用 `--set dynamics.accuracy_path=<abs path>`。
