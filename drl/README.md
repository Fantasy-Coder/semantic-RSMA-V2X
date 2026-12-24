# 动态 RSMA-V2X 语义通信资源分配

本目录对应毕业设计的动态部分。静态部分在 [code](../code/README.md) 研究共享语义与迭代优化。动态部分固定 κ=0，保留 RSMA 公共流和私有流，研究任务随机到达时如何调度、压缩和分配功率。动态实验不能直接证明共享语义增益。两部分的优化目标和时间尺度不同，不跨场景比较奖励。

## 正式阅读顺序

1. [语义精度表](../semantic/README.md) 给出 DeepSC 在不同压缩档和信噪比下的文本重构表现。系统仿真用简化 BLEU-1 查表，不能直接解释为驾驶安全概率。
2. [任务环境](hdrl/task_env.py) 负责 Poisson 到达、FIFO、超时、溢出和奖励。[ZF 物理层](hdrl/task_env_zf.py) 负责实际注水与传输。
3. [条件 PPO](hdrl/conditional_zf.py) 依次决定活跃集、各用户压缩档和公共流功率。训练和验证沿用 [原 PPO 框架](hdrl/task_ppo_zf.py)。
4. [改进条件 PPO 与训练增益](results/service_zf.md) 是本阶段主要结果，含新样本配对评估和论文用图。
5. [上一版条件 PPO](results/conditional_zf.md) 汇总两档负载、训练前后对照与原有强基线。[逐轮数据](results/conditional_zf.json) 可用于作图。

## 复现

在 drl 目录运行。已有同名训练目录时，先保留原实验，使用独立工作副本复现。模型权重由本地训练生成，Git 只记录配置、日志、摘要和评估结果。

~~~powershell
$python = '..\envs\rsma_sem\python.exe'
& $python -B scripts/check_conditional.py
foreach ($load in 16,18) {
    foreach ($seed in 0,1,2) {
        & $python -B scripts/train_task_zf.py --cfg configs/conditional_zf.yaml --out "conditional${load}_s${seed}" --seed $seed --set "dynamics.arrival_mean_mbps=$($load * 5).0"
    }
}
& $python -B scripts/compare_conditional.py
~~~

上方步骤复现上一版并生成对照模型。以下命令使用相同训练预算跑改进版。已有相应权重、日志和上一版评估数据时可直接运行比较与绘图脚本。

~~~powershell
foreach ($load in 16,18) {
    foreach ($seed in 0,1,2) {
        & $python -B scripts/train_task_zf.py --cfg configs/service_zf.yaml --out "service${load}_s${seed}" --seed $seed --set "dynamics.arrival_mean_mbps=$($load * 5).0"
    }
}
& $python -B scripts/compare_service.py
& $python -B scripts/plot_service.py
~~~

## 历史实验索引

以下保留原路径，便于追溯，旧文档中的阶段性排名以最新配对复核为准。

| 阶段 | 用途 |
|---|---|
| [建模复核](results/modeling_review.md) | 记录静态与动态场景的选择 |
| [MRT/RZF](results/task_drl_FINAL_REPORT.md) | 解释改用 ZF 的动机 |
| [独立动作头 PPO](results/task_zf_FINAL_REPORT.md) | 旧策略与探索历史。第 8 节的 13.668 对应 λ=2.8，不能用于 λ=16 |
| [MaxWeight 与 MPC-1](results/task_zf_strong_notes.md) | 传统强基线的搜索范围与调参说明 |
| [高负载复核](results/task_zf18_notes.md) | λ=18 基线和原始 PPO 数据。跨负载排序解释已失效 |
| [四候选混合方案](results/ppo_match.md) | 对照实验，纯规则替代 PPO 后表现接近 |

其余静态强化学习、全波束、残差学习和教师引导脚本保留作历史记录。无需运行这些脚本来复现条件 PPO。
