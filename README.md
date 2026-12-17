# 面向 RSMA-V2X 网络的语义通信策略研究

本科毕业设计（中期答辩）的全部材料：模块化仿真代码、论文初稿、插图与答辩 PPT 的取材。

- **场景**：单 gNB 下行服务 K 辆车的 V2I，1-layer RSMA；语义层为"公共流承载共享语义基座 + 私有流承载用户专属增量"。
- **决策变量**：公共流功率占比、逐用户压缩比、私有流功率分配、带宽份额、共享语义占比。
- **主方法**：DDPG（在线学习，不需要实时信道信息）。
- **参照上界**：SCA-BCD（差分进化 + 交替优化，每次评估真实调用环境）。

## 目录

```
paper/
├── 论文初稿.md            # 唯一源文件，改稿只改这里
└── 论文初稿.docx          # 由 code/tools/md2docx.py 从 md 生成，不要手改

code/
├── configs/default.yaml   # 全部仿真参数，逐项带文献出处注释
├── src/                   # 信道 / 语义 / RSMA / 环境 / 智能体 / 基线
├── scripts/               # 实验与复现脚本（见 code/README.md）
├── tools/                 # md2docx.py 出稿、plot_paper.py 出图
├── figs/                  # 论文插图（png 已入库）
└── results/               # 结果目录；只有 csv 入库，模型权重不入库

docs/
├── 论文借鉴清单.md        # 哪个模块借自哪篇文献/哪个仓库，借了什么、没借什么
├── 文献考证-语义分流耦合.md  # 语义层与 RSMA 分流的文献依据、时延参数出处、待办
└── 实验记录-语义-分流耦合.md  # 消融、负面实验、长程训练的原始记录
```

复现命令、结果目录命名、`bench.csv` 列序与已知缺陷，见 `code/README.md`。
代码借用的具体位置见 `docs/论文借鉴清单.md`，不要只看这份根目录说明。

## 中期结论（一句话版）

在 K=8、v=50 m/s 的主表上，RSMA-Sem 的 DDPG 跑出 0.9216，追平 Even 缺省（0.9160），
但低于 SCA-BCD 的 1.0687 与 Even@best-g 的 0.9685；NOMA-Sem 在 Random 与 SNR-Greedy
两格上反超 RSMA-Sem，RSMA 的优势只在语义送达量与达标率上成立。
论文把这些不利结果原样写出（§5、§6），没有通过削弱基线来取得优势。

## 环境

本机只有 CPU，PyTorch 装 CPU 版；Anaconda 环境在 `envs/` 内，已被 git 忽略。

```bash
conda create -n rsma_sem python=3.10 -y
conda activate rsma_sem
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy matplotlib pandas pyyaml python-docx
```
