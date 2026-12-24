> **实验更正**　λ=16 自适应 Queue Top-4 的 13.668 来自 λ=2.8，正确值为 11.208。下文旧排名和“负载反转”结论作废。原 PPO 与新增混合方案的区别及复核结果见[实验更新](ppo_match.md)。

# λ=18 容量边界最终结果（heldout 144-191，一次性）

目标 "升负载到容量边界"（tree-807fb302929a4587 / boundary-load，2026-12-24）。
λ=18 由 eval episodes 0-3 校准确认（**MaxWeight drop 4.26% ∈ [2,10]% 带、reward 比 q4_adapt 高 +1.12 ≥ 1**，results/task_zf18_calibration_check.json），与 lead 初步探测一致（λ=18：q4 10.24/2.6%、MaxWeight 11.80/3.7%）。held-out 使用全新 episodes **144-191**（48ep，一次性，绝不触碰 96-143——那是 λ=16 主结果）。MaxWeight 权重在 λ=18 操作点上于**训练种子 episodes 0-1** 重调（best cu=2/ca=0/cf=0，即无 virtual queue；λ=16 时最优 cf=1，边界区不再需要饥饿补偿），urgency_zf 规则沿用 λ=16 调参版，queue_top4 自适应三行规则为审计修正值（未搜索）。

## 最终表（λ=18，heldout 144-191，48ep 一次性）

| 策略 | reward/ep | drop | wcr | worst-user drop | completed/ep | A_act | s/ep | evals/slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| queue_top4_adapt | 9.991 | 3.17% | 0.5735 | 6.27% | 2713.2 | 0.608 | 0.018 | 0.0 |
| urgency_zf | 9.010 | 8.17% | 0.6274 | 15.41% | 2546.7 | 0.712 | 0.121 | 9.2 |
| maxweight_zf | 11.877 | 3.45% | 0.6729 | 8.06% | 2707.2 | 0.718 | 6.598 | 1199.1 |
| mpc1_zf | 11.048 | 4.99% | 0.6628 | 14.52% | 2658.5 | 0.720 | 9.170 | 1200.1 |
| myopic_rate_zf | -6.600 | 34.46% | 0.3753 | 86.18% | 1771.3 | 0.610 | 0.209 | 8.3 |
| random_zf | -3.138 | 29.54% | 0.4528 | 48.88% | 1885.5 | 0.698 | 0.034 | 0.0 |
| fixed_zf | -12.736 | 46.22% | 0.3052 | 93.67% | 1443.3 | 0.609 | 0.033 | 0.0 |
| DRL (5-seed mean±std) | 10.190±0.165 | 4.73% | 0.6153 | 12.32% | 2661.3 | 0.666 | 0.040 | 0.0 |
| DRL s0 (per-seed) | 9.928±1.226 | 5.11% | 0.6099 | 13.95% | 2656.7 | 0.661 | 0.042 | 0.0 |
| DRL s1 (per-seed) | 10.226±1.158 | 4.15% | 0.6054 | 9.71% | 2676.6 | 0.651 | 0.047 | 0.0 |
| DRL s2 (per-seed) | 10.251±1.389 | 4.70% | 0.6177 | 12.57% | 2661.9 | 0.668 | 0.048 | 0.0 |
| DRL s3 (per-seed) | 10.375±1.080 | 4.39% | 0.6179 | 11.50% | 2669.8 | 0.666 | 0.037 | 0.0 |
| DRL s4 (per-seed) | 10.168±1.253 | 5.28% | 0.6257 | 13.86% | 2641.5 | 0.681 | 0.028 | 0.0 |

DRL 5-seed（scratch 600 iter/seed，协议与 λ=16 task_drl_zf_final 完全一致，best 仅按 val 9000000+ 选）：reward 10.190±0.165、drop 4.73%、wcr 0.6153、worst-user 12.32%、mean p_c 0.235、set 覆盖 2.4。学到的行为与 λ=16 一致（2-set 50/50 轮换 + 异质 ρ 档，从纯奖励涌现）。

## 配对检验（同 48 episodes，per-episode paired t）

- **MaxWeight vs q4_adapt**：reward **+1.886（p=8.6e-26，win 100%）**、wcr +0.0995（p=2e-52）；drop +0.27pp（p=0.1）、worst-user +1.79pp（p=7.5e-05）。

- **DRL vs q4_adapt**：reward mean_diff +0.199（4/5 seeds 胜，逐 seed p：0.714 0.112 0.201 0.0172 0.327）；drop +1.55pp；wcr +0.0419；worst-user +6.05pp。

- **DRL vs MaxWeight**：reward mean_diff -1.687（0/5 seeds 胜，逐 seed p：2.05e-17 3.47e-15 1.73e-11 6.73e-14 2.27e-13）；drop +1.27pp；wcr -0.0576。

## 与 λ=16 主结果的对照（一句话）

λ=16（容量富余）时自适应三行规则全场最优（q4_adapt 13.67 > MaxWeight 13.08 > DRL 11.71）；把负载升到容量边界 λ=18 后排序反转为 **MaxWeight 11.88 > MPC-1 11.05 > DRL ~10.1 ≈ q4_adapt 9.99 > urgency 9.01**——队列感知的组合优化重新拉开 1.9 reward 的显著差距，而 DRL 与简单规则一起失去空间。

## 红线遵守

无 SCA / 无 cvxpy；全部方法共用同一闭式 ZF 波束层（env.step_ctx_zf）；MaxWeight 权重仅在训练种子 episodes 0-1 小搜索（λ=18 操作点）；urgency_zf 沿用 λ=16 调参（未在 λ=18 重调，如实披露）；queue_top4 阈值为审计固定值；DRL scratch 训练（无 warmstart）、best 仅按 val 选；heldout 144-191 一次性（评估后未回改任何训练/超参/选模）。

## Reproduce

```powershell
cd E:\Graduation_project\project-main\drl
..\envs\rsma_sem\python.exe scripts\task_zf18_baselines.py --stage calib --load 18
..\envs\rsma_sem\python.exe scripts\task_zf18_baselines.py --stage mw_tune --load 18
..\envs\rsma_sem\python.exe scripts\task_zf18_baselines.py --stage heldout --load 18
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf18_s0 --seed 0 --iters 600 --set dynamics.arrival_mean_mbps=90.0 --set ppo.lr_decay_iters=600   # s1..s4 同理（3 并行）
..\envs\rsma_sem\python.exe scripts\eval_task_zf.py --ckpt runs\task_drl_zf18_s0\ckpt_best.pt --tag zf18_s0_heldout --split eval --seeds 144-191 --out results\task_drl_zf18_eval_s0_heldout.json
..\envs\rsma_sem\python.exe scripts\task_zf18_final_summary.py
```

证据：results/task_zf18_calibration_check.json、task_zf18_maxweight_tuning.json、task_zf18_baseline_heldout144_191.json、task_drl_zf18_eval_s{0..4}_heldout.json、task_drl_zf18_final_summary.json、task_zf18_final_summary.json；训练产物 runs/task_drl_zf18_s{0..4}/；日志 runs/task_zf18_baselines/log_*.txt。
