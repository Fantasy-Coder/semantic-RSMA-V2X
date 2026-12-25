# RSMA-V2X 动态语义通信

论文最终版本采用校准后的道路场景。主实验比较离散 PPO、MaxWeight 和四候选八档功率搜索启发式。

- [模型口径、结论与复现步骤](results/calibrated/README.md)
- [指标、配对区间与串行决策耗时](results/calibrated/metrics.md)
- [统一训练配置](configs/road_calibrated.yaml)
- [语义质量校准表](../semantic/results/v2x_domain/road_bleu1.json)

六个训练目录保留验证集选中的检查点、配置和完整训练记录。早期已提交的实验数据可通过 Git 历史查阅。
