# 动态 URLLC v2（dynamic_ppo_v2）实验汇总

生成时间：2026-12-23T22:27:22；本文件由 `runs/dynamic_v2_analysis/make_summary.py` 自动生成，供 lead 整合。

## 1. 改动与配置

- 新训练器 `hdrl/dynamic_ppo_v2.py`（复制 v1 后扩展；未修改 dynamic_env/agents/common/env）、入口 `scripts/train_dynamic_v2.py`；`scripts/evaluate_dynamic.py` **未改动**。

- 4 个配置：`configs/drl_urllc_dynamic_v2a_ent.yaml`（熵系数 0.003→0.0002、rollout 32→48、val 16→48 episodes、约束化 checkpoint 选择、target_kl 早停）；`v2b_lag`（v2a+拉格朗日丢包约束 target 1%）；`v2c_curr`（v2a+到达率课程 32→50 Mbps/user，200 iters 线性升到目标）；`v2d_lr`（v2a+余弦学习率退火 policy 3e-4→3e-5 / critic 1e-3→1e-4，400 iters）。

- 环境物理/队列/动作/奖励定义与 v1 完全一致；评估使用同一批独立种子 (`env 7000+i, h 2700000+i, arrival 3700000+i`)。所有 ckpt 只按验证集 (48 episodes, 9000000+/9100000+/9200000+) 选择，**没有用 eval 种子选 ckpt**。

- 训练：每个 run 由 `dynamic_ppo_v2.py` 训练并按验证集自动保存 `ckpt_best.pt`；`ckpt_latest.pt` 为结束时权重；`results/dynamic_v2_eval_<run>.json` 为 `evaluate_dynamic.py --ckpt .../ckpt_best.pt --n-episodes 24` 的输出（与 `results/dynamic_eval.json` 同结构）。


## 2. 主结果（24 独立 episodes，同 dynamic_v1）

| 配置 / run | ckpt@iter | served Mbps | drop ratio | ≤1% episodes | reward | feas | ckpt 路径 |
|---|---|---|---|---|---|---|---|
| v1_best | 235 | 367.6 | 1.27% | 19/24 | 4.513 | 88.3% | `runs/dynamic_v1\ckpt_best.pt` |
| v2a_s0_best | 120 | 363.8 | 1.43% | 19/24 | 4.394 | 89.0% | `runs/dynamic_v2a_ent\ckpt_best.pt` |
| v2b_s0_best | 105 | 364.1 | 0.79% | 18/24 | 4.965 | 89.4% | `runs/dynamic_v2b_lag\ckpt_best.pt` |
| v2c_s0_best | 590 | 373.6 | 0.59% | 19/24 | 5.401 | 89.8% | `runs/dynamic_v2c_curr\ckpt_best.pt` |
| v2d_s0_best | 215 | 372.0 | 0.88% | 21/24 | 4.979 | 88.7% | `runs/dynamic_v2d_lr\ckpt_best.pt` |
| v2a_s1_best | 210 | 364.0 | 1.05% | 15/24 | 4.570 | 88.1% | `runs/dynamic_v2a_ent_seed1\ckpt_best.pt` |
| v2c_s1_best | 320 | 363.0 | 1.11% | 16/24 | 4.244 | 86.5% | `runs/dynamic_v2c_curr_seed1\ckpt_best.pt` |
| v2d_s1_best | 160 | 364.4 | 1.00% | 16/24 | 4.645 | 88.3% | `runs/dynamic_v2d_lr_seed1\ckpt_best.pt` |

## 3. 稳健性检查（96 / 240 episodes，嵌套同 eval 种子协议，仅用于评估噪声诊断）

| run | ckpt@iter | 24-ep reward / drop / ≤1% | 96-ep reward / drop / ≤1% | 240-ep reward / drop / ≤1% | 240-ep served | 240-ep feas |
|---|---|---|---|---|---|---|
| v1_best | 235 | 4.513 / 1.27% / 19/24 | 4.414 / 1.21% / 68/96 | 4.426 / 1.24% / 172/240 | 365.8 | 87.9% |
| v2a_s0_best | 120 | 4.394 / 1.43% / 19/24 | 4.264 / 1.43% / 60/96 | 3.954 / 1.69% / 150/240 | 361.3 | 87.8% |
| v2a_s1_best | 210 | 4.570 / 1.05% / 15/24 | 4.058 / 1.53% / 59/96 | 4.140 / 1.50% / 142/240 | 362.7 | 87.8% |
| v2b_s0_best | 105 | 4.965 / 0.79% / 18/24 | 4.423 / 1.31% / 60/96 | 3.755 / 1.80% / 137/240 | 358.0 | 87.6% |
| v2c_s0_best | 590 | 5.401 / 0.59% / 19/24 | 5.102 / 0.84% / 67/96 | 4.655 / 1.15% / 153/240 | 369.8 | 88.4% |
| v2c_s0_latest | 600 | 4.974 / 0.92% / 15/24 | - | 4.506 / 1.36% / 134/240 | 368.7 | 88.6% |
| v2c_s1_best | 320 | 4.244 / 1.11% / 16/24 | 4.145 / 1.55% / 63/96 | 4.139 / 1.53% / 161/240 | 367.0 | 87.4% |
| v2c_s1_latest | 570 | 4.982 / 0.68% / 18/24 | - | 4.406 / 1.25% / 165/240 | 368.2 | 87.5% |
| v2d_s0_best | 215 | 4.979 / 0.88% / 21/24 | 5.247 / 0.65% / 81/96 | 5.109 / 0.67% / 200/240 | 372.7 | 88.5% |
| v2d_s0_latest | 450 | 3.269 / 2.54% / 4/24 | - | 3.173 / 2.68% / 29/240 | 360.8 | 87.9% |
| v2d_s1_best | 160 | 4.645 / 1.00% / 16/24 | 4.304 / 1.44% / 61/96 | 4.007 / 1.62% / 145/240 | 362.1 | 87.7% |
| v2d_s1_latest | 410 | 3.991 / 1.67% / 10/24 | - | 3.681 / 2.09% / 70/240 | 364.1 | 87.7% |

### 240-episode 配对比较（对 v1_best）

| run | Δreward (95%CI) | paired t | wins/240 | Δserved Mbps | Δdrop (pp) | ≤1% v1→run | Δfeas (pp) |
|---|---|---|---|---|---|---|---|
| v2a_s0_best | -0.472 [-0.985, +0.040] | -1.81 | 100/240 | -4.4 | +0.45 | 172→150 | -0.13 |
| v2a_s1_best | -0.286 [-0.811, +0.239] | -1.07 | 100/240 | -3.0 | +0.26 | 172→142 | -0.10 |
| v2b_s0_best | -0.671 [-1.222, -0.120] | -2.39 | 87/240 | -7.8 | +0.57 | 172→137 | -0.33 |
| v2c_s0_best | +0.229 [-0.237, +0.695] | +0.96 | 118/240 | +4.0 | -0.09 | 172→153 | +0.46 |
| v2c_s0_latest | +0.080 [-0.393, +0.552] | +0.33 | 107/240 | +3.0 | +0.12 | 172→134 | +0.71 |
| v2c_s1_best | -0.287 [-0.804, +0.229] | -1.09 | 115/240 | +1.3 | +0.29 | 172→161 | -0.56 |
| v2c_s1_latest | -0.020 [-0.535, +0.494] | -0.08 | 111/240 | +2.4 | +0.01 | 172→165 | -0.44 |
| v2d_s0_best | +0.683 [+0.257, +1.109] | +3.14 | 145/240 | +7.0 | -0.56 | 172→200 | +0.54 |
| v2d_s0_latest | -1.253 [-1.708, -0.798] | -5.40 | 67/240 | -5.0 | +1.44 | 172→29 | +0.00 |
| v2d_s1_best | -0.419 [-0.931, +0.093] | -1.61 | 100/240 | -3.7 | +0.38 | 172→145 | -0.25 |
| v2d_s1_latest | -0.745 [-1.215, -0.276] | -3.11 | 93/240 | -1.6 | +0.86 | 172→70 | -0.21 |

## 4. 训练日志分析（v1 与 v2）

| run | iters done | early stop | best ckpt@iter | val48 reward / drop / served | ent first→last | KL mean | final λ |
|---|---|---|---|---|---|---|---|
| v1_best (16-ep val) | 340 | 是(patience 20) | 235 | 4.418 / 1.32% / 365.4 | 25.12→26.57 | 0.021 | 0 |
| dynamic_v2a_ent | 370 | 是 | 120 | 4.315 / 1.30% / 360.4 | 25.10→23.88 | 0.019 | 0.00 |
| dynamic_v2b_lag | 355 | 是 | 105 | 4.074 / 1.58% / 358.8 | 25.10→24.33 | 0.020 | 33.49 |
| dynamic_v2c_curr | 600 | 否 | 590 | 4.812 / 1.09% / 370.1 | 25.11→23.41 | 0.019 | 0.00 |
| dynamic_v2d_lr | 450 | 否 | 215 | 4.355 / 1.16% / 366.5 | 25.10→24.59 | 0.013 | 0.00 |
| dynamic_v2a_ent_seed1 | 460 | 是 | 210 | 4.647 / 1.11% / 365.2 | 25.11→24.15 | 0.020 | 0.00 |
| dynamic_v2c_curr_seed1 | 570 | 是 | 320 | 4.286 / 1.38% / 365.4 | 25.09→23.77 | 0.018 | 0.00 |
| dynamic_v2d_lr_seed1 | 410 | 是 | 160 | 4.320 / 1.46% / 363.5 | 25.11→24.87 | 0.014 | 0.00 |

## 5. 结论（供 lead 参考）

- v1 train_log: ent_coef=0.003 x joint entropy 25.1->26.6 gives an entropy bonus of ~0.075-0.080, larger than |pi_loss|~0.02, so log_std was pushed up over training; v2a reduces ent_coef to 0.0002 and entropy stays ~25.1 -> ~24.0.
- Evaluation noise is large: 24-episode eval is one 24-block of the 240-seed eval; for v1 reward across ten 24-blocks ranges 3.30..4.97 (std 0.53) and episodes<=1% ranges 14..19/24. v2b's 24-ep reward 4.965 drops to 3.755 over 240 episodes, v2c seed0 5.401 -> 4.655, v2d seed0 4.979 -> 5.109.
- Robust check on 240 eval episodes: v1_best reward 4.426, served 365.8, drop 1.24%, <=1% 172/240 (71.7%). v2d seed0 alone is clearly better on every metric: 5.109 / 372.7 / 0.67% / 200/240 (83.3%), paired t=+3.14 (reward +0.683, 95%CI +0.257..+1.109), better in 9/10 24-blocks. But v2d seed1 does not replicate (4.007 / 362.1 / 1.62% / 145/240); its two-seed average is ~4.56 vs 4.43 for v1 (+3%).
- v2c curriculum seed0: 240-ep 4.655 / 369.8 / 1.15% / 153/240 (63.7%); improves reward/served slightly but fewer episodes meet <=1% than v1; seed1 4.139 / 367.0 / 1.53% / 161/240. Not robust across seeds.
- v2b Lagrangian (target 1%, lambda 0->33.5): 24-ep reward 4.965 looked good but 240-ep 3.755 / 358.0 / 1.80% / 137/240 is worse than v1; over-tight extra drop penalty mostly reduced throughput. Negative result.
- v2a entropy fix alone did not beat v1 (240-ep: s0 3.954, s1 4.140). Its main value was faster/cleaner learning in early iterations; the good seed0 runs of v2c/v2d both build on it.
- All policies remain near-static: deterministic p_c=0.95 in 100% steps and rho=0.25 in 67-100% steps for all checkpoints; only beta/alpha/mix are effectively learned. Queue/age state dependence is weak (v2c seed0 has the largest across-state variation). This limits achievable gains; the learned improvement is mainly a better balanced allocation, not an SCA-like per-state optimizer.
- Conclusion: robust evidence for improvement over dynamic_v1 is limited and seed-dependent. The single clearly better completed checkpoint is v2d seed0 (runs/dynamic_v2d_lr/ckpt_best.pt): +15.4% reward, +1.9% served, drop 1.24%->0.67%, <=1% 71.7%->83.3% on 240 eval episodes; on the 24 primary episodes 4.979/372.0/0.88%/21/24. But replication on seed1 failed; multi-seed averaging shows no material gain, so this should not be claimed as a general improvement without more seeds.

## 6. 文件索引

- 训练器：`hdrl/dynamic_ppo_v2.py`；入口：`scripts/train_dynamic_v2.py`
- 配置：`configs/drl_urllc_dynamic_v2{a_ent,b_lag,c_curr,d_lr}.yaml`
- 训练记录：`runs/dynamic_v2a_ent/`、`runs/dynamic_v2a_ent_seed1/`、`runs/dynamic_v2b_lag/`、`runs/dynamic_v2c_curr/`、`runs/dynamic_v2c_curr_seed1/`、`runs/dynamic_v2d_lr/`、`runs/dynamic_v2d_lr_seed1/`（各含 `train_log.csv`, `train_summary.json`, `ckpt_best.pt`, `ckpt_latest.pt`, `ckpt_best_reward.pt`, `config_used.yaml`, `run_meta.json`）
- 评估：`results/dynamic_v2_eval_<run>.json`（24 eps，evaluate_dynamic.py 输出，7 个）；`results/dynamic_v2_eval_extra.json`（24/96 eps 明细 + per-episode）；`results/dynamic_v2_eval_largeN.json`（240 eps + 分块）；`results/dynamic_v2_summary.json`（汇总）；分析脚本在 `runs/dynamic_v2_analysis/`。
- 未完成/中止的探索运行移至 `runs/dynamic_v2_analysis/partial_runs/`（不计入结果）：smoke 12 iters 以及 seed2/3 训练在 iter≈56 按要求中止。
