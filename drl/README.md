# RSMA-V2X 动态语义通信策略

[在线决策耗时与任务完成时延](results/latency.md) · [三种方法的实验结果](results/comparison.md) · [逐回合数据](results/comparison.json) · [唯一训练配置](configs/service_zf.yaml)

| 角色 | 方法 | 决策过程 |
|---|---|---|
| 传统数学优化基线 | MaxWeight | 以积压、紧急任务和虚拟队列加权，枚举活跃集和候选功率，逐用户搜索压缩档。 |
| 启发式基线 | 四候选队列调度 | 由队列排序生成四个集合，按估算速率匹配压缩档，以即时收益和预期溢出选择动作。 |
| DRL 主线 | 改进条件 PPO | 根据当前信道和队列，依次学习活跃用户集合、语义压缩档和公共流功率。 |

两种基线共用 [baselines.py](hdrl/baselines.py)。PPO 使用 [条件策略](hdrl/conditional_zf.py) 和 [训练器](hdrl/task_ppo_zf.py)，通过语义收益、积压与未完成任务特征学习调度权重，并按时隙对优势值做中心化。策略使用当前信道估算 70 个集合的等功率 ZF 增益，实际传输统一使用注水功率分配。

PPO 仅对当隙有私有流的四个用户学习压缩档。其余四个用户设为 ρ=1，仍参与公共流服务，按原公式计入计算功率。该动作限制只适用于本实验，未修改通信模型。单独的[功率分配复核](results/power_check.md)也将同一处理应用到启发式，以区分压缩规则和学习策略的影响。

## 统一实验设置

同一 RSU、8 用户、4 天线、κ=0，保留公共流和私有流。每回合 20 个 5 ms 时隙，每用户缓冲 40 个任务，截止期 4 时隙。两档负载为每用户每时隙期望到达 16 或 18 个任务。三种方法共用 [任务模型](hdrl/task_env.py)、[ZF 层](hdrl/task_env_zf.py)、[语义精度表](../semantic/README.md) 及奖励函数。

MaxWeight 权重沿用历史训练回合 0–1 的选择，紧急任务系数为 2，最老任务年龄系数为 0，虚拟队列系数在 λ=16 和 18 时分别为 1 和 0。功率网格为 0.05、0.10、0.20、0.35、0.50。公共波束方向只在同一时隙内缓存。启发式按积压降序选排名 1234、1235、1245、1236 的四种组合，公共功率占比固定 0.05。PPO 每档使用三个训练种子，按独立验证集奖励选模。

## 复现

在 drl 目录下运行。Git 保存配置、训练日志和结果，权重在本地 runs/power* 目录。缺少权重时先在独立工作副本中训练，避免覆盖已有运行。

~~~powershell
$python = '..\envs\rsma_sem\python.exe'
& $python -B scripts/check_conditional.py
foreach ($load in 16,18) {
    foreach ($seed in 0,1,2) {
        & $python -B scripts/train_task_zf.py --cfg configs/service_zf.yaml --out "power${load}_s${seed}" --seed $seed --set "dynamics.arrival_mean_mbps=$($load * 5).0"
    }
}
~~~

已有权重时可直接验证或重评。第一条命令只复跑每档首回合并核对结果。第二条命令重新生成全部 96 个回合的三方法数据，第三条更新表格。

~~~powershell
$python = '..\envs\rsma_sem\python.exe'
& $python -B scripts/compare.py --verify
& $python -B scripts/compare.py --workers 4 --out results/comparison.json
& $python -B scripts/report.py
~~~

在线耗时单独串行测量。建议在机器空闲时运行，避免与训练、并行复评同时进行。保留主实验的逐回合数据用于自动核对。

~~~powershell
& $python -B scripts/latency.py
& $python -B scripts/report_latency.py
~~~

静态共享语义优化保留在 [code](../code/README.md)，与动态对照分开。旧实验可从 Git 提交 `a7d5134` 追溯。旧版 MaxWeight 可能跨时隙复用公共波束方向，动态实验以本目录重评结果为准。
