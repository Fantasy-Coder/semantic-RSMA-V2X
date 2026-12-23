# runs/ordinary_static —— 选定静态 κ=0 策略（供下游动态 URLLC 训练/评估读取）

- `ckpt_best.pt`：`runs/ordinary_static_scratch/ckpt_best.pt` 的逐字节拷贝
  （SHA256 `788c1453d4f1aec05c3b61ebfe0207d1366cd3f1b69aff4d963f3e30239c354e`）。
- 来源 run：`runs/ordinary_static_scratch`（scratch 初始化，seed 0，600 iters，best_iter=570）。
- 选择规则：在两个最终 run（warm / scratch）中取 24 个评估 seed 上 **可行 raw 均值的较大者**。
  scratch 530.44 Mbps vs warm 514.41 Mbps（+3.1%）。
- 重要提醒：两者 raw 差 +16.0 Mbps（配对差 std 105.7 Mbps，scratch 在 15/24 seeds 上更高），
  **不构成统计上决定性的优劣**；warm 的 raw 方差更小（std 60.8 vs 79.8），且 DRL-init 单起点
  SCA 诊断更好（0.981×E1 vs 0.933×E1）。若下游更看重 SCA 精修/微调初始质量，可改用
  `runs/ordinary_static_warm/ckpt_best.pt`。
- 元数据：ckpt 内 `spec`/`cfg.cell` 均为 `K=8,M=4,eta=0.6,kappa=0.0,s_bar=5e7,rho_c=0.25`；
  v1 obs、MLP(128)、无波束残差（state_dim=29, upper_dim=8, lower_dim=25）。
- 完整评估见 `results/ordinary_static_eval.json`（runs.scratch 为选定策略的 24-seed rows），
  说明见 `results/ordinary_static_notes.md`。
