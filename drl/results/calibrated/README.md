# 校准后的道路场景与复现

正式数字见 [结果表](metrics.md)，配对原始记录见 [paired.json](paired.json)，串行计时样本见 [timing.json](timing.json)。

- [三种算法的负载扫描](road300_loads_main.pdf)
- [RSMA 与 SDMA 对照](road300_loads_rsma.pdf)
- [动态与固定压缩对照](road300_loads_rho.pdf)
- [语义质量曲线](road300_semantic.pdf)
- [训练曲线](road300_training.pdf)
- [决策耗时](road300_latency.pdf)

## 主场景结论

- 与受零公共功率约束并独立训练的 SDMA-PPO 相比，RSMA-PPO 在 λ=12、14 下分别降低 4.57、8.04 个百分点的丢包率，提高 1.76、3.26 个百分点的语义加权完成率。四项差值的配对区间均高于零。差值体现两套完整策略的表现。RSMA-PPO 在 82.44%、94.14% 的时隙分配公共速率，平均公共功率比为 67.47%、78.94%。公共功率占比与公共流承载的任务份额是两个指标。
- 与四候选启发式相比，PPO 两档主负载的丢包差值区间均跨零，语义加权完成率低 1.32、0.66 个百分点。与 MaxWeight 相比，PPO 两档丢包率更低，语义加权完成率也更低。PPO 的 CPU 决策 P95 为 1.52、1.48 ms，四候选启发式为 7.03、8.35 ms，MaxWeight 约为 70 ms。
- 动态压缩相对 ρ=0.25 提升 1.56、0.63 个百分点的语义加权完成率，同期丢包点估计增加 0.27、0.20 个百分点。固定中档和不压缩在主场景均更容易积压。λ=16 和 18 用于展示高负载边界。

## 模型口径

8 辆车、4 根发射天线，每时隙调度 4 辆。时隙 5 ms、队列上限 40 个任务、任务大小 25 kbit、截止期 4 时隙。道路几何决定 LoS 阵列响应，散射分量在归一化之前以系数 0.8 做复高斯 AR 演化。公共波束由被调度用户共同确定，私有流采用 ZF。估计 CSI 决定波束和发送决策，实际 CSI 决定服务能力。调度集合无公共任务可承载时，公共功率归还私有流。公私速率用各自的 SINR 查表，再按承载的比特率加权。

语义压缩比例来自真实潜变量维度除以 16，取 0.25、0.3125、0.4375、0.5625、0.75、0.875、1。DeepSC 冻结，AWGN 以每个实坐标的平均信号功率为基准，重新测量 BLEU-1。BLEU-1 表作为车联网任务语义质量代理。离线文本在同一语料内划分，词汇筛选范围包含整份语料。通信与计算合计预算 1 W，计算功耗按当时隙有待服务任务的被调度车辆计入。该功耗使用任务抽象下的参数化模型。

## 对照与统计

- 训练负载 λ=12、14 交替，使用种子 0、1、2 各从头运行 300 轮。每轮采 16×20 时隙，总计每种子 96,000 时隙。验证集平均奖励决定检查点。训练奖励包含丢包和积压软惩罚。SDMA 对照使用相同配置并约束公共功率为零。
- 离散 PPO 与四候选启发式使用同样的八档公共功率。MaxWeight 使用同档功率，枚举 70 个调度组并交替更新压缩策略。两种基线的候选预测使用同一批量计算实现。
- 固定压缩对照保留已训练 RSMA-PPO 的调度头，将指定压缩比例传入同一个功率头。用于检验动态策略的压缩决策，数值对应同一策略下的干预。
- λ=8、10、12、14、16、18 每档使用相同的 30 个配对回合（41000–41029）。预热 20 时隙，纳入随后 40 时隙的到达任务，仿真继续至这些任务全部到达截止期。分母为到达任务数，溢出和过期都计入丢包。语义加权完成率为完成任务的 BLEU-1 权重之和除以到达数。先对训练种子取平均，再合计回合。95% 区间对配对回合重采样，条件于这三组训练检查点。
- λ=12、14 各串行重放前 6 回合作 CPU 单线程计时。统计从环境状态到动作输出的开销。5 ms 是时隙参考值，计时未计入编码、传输和协议栈。

## 复现

在 `drl` 目录执行。若只复现评估，直接使用现有校准训练目录中的检查点。 DeepSC 权重与六个所选 PPO 检查点均随仓库保存。只重建图表时可直接运行最后一行，使用已保存的评估数据。

```powershell
$python = '..\envs\rsma_sem\python.exe'
$env:OMP_NUM_THREADS='3'
$env:MKL_NUM_THREADS='3'
& $python -B -X utf8 ../semantic/scripts/train_semantic.py --calibrate-road --checkpoint ../semantic/results/v2x_domain/best.pth --n-samples 5000 --batch-size 128 --d-model 128 --n-layers 4 --n-heads 4 --d-ff 256 --rho-list 1.0,0.85,0.70,0.55,0.40,0.30,0.25
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($seed in 0..2) {
    & $python -B -X utf8 scripts/train_task_zf.py --cfg configs/road_calibrated.yaml --out "calPPO16_s$seed" --seed $seed --threads 1
    & $python -B -X utf8 scripts/train_task_zf.py --cfg configs/road_calibrated.yaml --out "calSDMA16_s$seed" --seed $seed --threads 1 --set ppo.sdma_only=true
}
& $python -B -X utf8 scripts/eval_calibrated.py
& $python -B -X utf8 scripts/report_calibrated.py
```

复训使用空的输出目录，以防覆盖已有检查点。CUDA 与 CPU 的数值实现可能导致训练轨迹变化。
