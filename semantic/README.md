# 校准后的语义质量表

道路调度使用 [road_bleu1.json](results/v2x_domain/road_bleu1.json)。校准使用冻结权重、修正后的实坐标 AWGN 方差和实际发送维度。运行命令见[正式结果复现说明](../drl/results/calibrated/README.md)。以下保留旧表及历史设置。

# V2X 领域语义精度面重训（2026-12-24）

## 目的

原精度面用 Europarl/Gutenberg 通用英文语料测量，与车载/交通领域不匹配；本目录以真实驾驶/机动车领域英文文本重训 DeepSC 变维链路，得到领域内 `A(rho, SNR)` 表，供 DRL 任务级语义环境使用。

## 数据

- 原始文本：`data/gutenberg_*.txt`，32 本 Project Gutenberg 公版书（汽车、驾驶、公路、交通、机动车旅行等），总计约 16.8M 字符（~16MB）；清单/标题见 `data/book_sources.json`。
  - 示例：Ford *My Life and Work* (#7213)、*British Highways and Byways from a Motor Car* (#17297)、*American Rural Highways* (#29420)、Oregon State Highway Commission 报告 (#35344)、*The Woman and the Car* (#58956)、*Ford Manual* (#46206)、多部 Motor Girls / Tom Swift 机动车题材小说。
  - 来源：`https://www.gutenberg.org/ebooks/<id>`；在 Gutenberg 仅取网页正文文本，文件为公版。
- 清洗：原脚本 `_clean_sentence`（小写、去标点、6–18 词、去重）→ `data/v2x_real_sentences.txt`，66,533 句，约 3.9 MB。
- 词表截断：为了让小模型 CPU 预算内可学，沿用原 `clip_vocab=800`，仅保留由最高频 800 词构成的句子 → **3,924 句**（原通用语料约 5,000；领域词更丰富，所以略少）。

## 模型/训练（与中期完全同协议，仅数据替换）

脚本：`scripts/train_semantic.py`（复制自 `_archive/.../v2x_semantic_deepsc.py`，仅加周期存档/续训）。
- DeepSC 变维 Transformer：d_model=128，4 层，4 头，d_ff=256；共享编码器/解码器 + 7 档 ρ 独立信道编解码头；参数量 1,753,174（原通用语料模型 ~1,758,179，差异来自 vocab=787 vs 800）。
- ρ 档：{1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25}，对应 channel code 维度 16,14,12,9,7,5,4。
- 训练：200 epochs，batch32，Adam lr3e-4，weight decay5e-4，prefix dropout0.35；SNR 训练 [0,12] dB，前 25% epochs 固定 12dB；按 token CE。
- 数据切分：3,139 train / 785 test（按 4:1），随机 seed42。
- 每 5 epoch 保存 `results/v2x_domain/ckpt_last.pth`（含 optimizer，原子写入），完成后存 `best.pth`；训练耗时 2,566s（单机 CPU，约 13s/epoch，期间有其他训练共享 CPU）。
- 评估：SNR {0,5,10,15,20} dB，简化 BLEU-1（词级 unigram 匹配率，与中期一致）。
- 评估脚本：`scripts/eval_multimetric.py`（复制自归档，可扩展 BLEU-1..4/exact）。

## 结果

主表：`results/v2x_domain/bleu_vs_rho_snr.json`（7×5），拟合：`results/v2x_domain/accuracy_curve.json`。
对比旧通用英文面：`results/compare_old_new_accuracy.json`。

| ρ | 旧通用面均值 | 新 V2X 面均值 | 差值 |
|---|---:|---:|---:|
| 1.00 | 0.7534 | 0.7133 | −0.0401 |
| 0.85 | 0.7404 | 0.7012 | −0.0392 |
| 0.70 | 0.7365 | 0.6958 | −0.0408 |
| 0.55 | 0.7167 | 0.6706 | −0.0462 |
| 0.40 | 0.6988 | 0.6546 | −0.0442 |
| 0.30 | 0.6567 | 0.5929 | −0.0638 |
| 0.25 | 0.5992 | 0.5374 | −0.0618 |
| **总体** | **0.7002** | **0.6522** | **−0.0480** |

- 新表整体低约 4.8 个百分点；压缩到 0.25 时下降约 6.2pp，说明领域语料下压缩的精度代价更陡。
- 形状一致：A 随 ρ 单调升、随 SNR 单调升（低 SNR 更敏感）；最差档 0.25@0dB = 0.3765，最佳档 1.0@20dB = 0.7431。
- 对任务级模型：ρ=.25/.30 档 A 下降最多，因此“总压到最小”更不利；动态调度中的压缩决策与对照结果见 [动态实验](../drl/README.md)。
- 多指标复核（`scripts/eval_multimetric.py` → `results/v2x_domain/multimetric.json`，标准 BLEU 含 brevity penalty + 句级 exact）：按 SNR 平均，ρ=1→0.25 时 BLEU-4 从 0.3884 降到 0.1530（−60.6%）、exact 从 0.1829 降到 0.0438（−76.1%）；说明压缩的语义损失在更严格指标下更大，不能只看简化 BLEU-1。

## 运行

```powershell
cd E:\Graduation_project\project-main\semantic
..\envs\rsma_sem\python.exe scripts\train_semantic.py --train --n-samples 5000 --epochs 200 --batch-size 32 --d-model 128 --n-layers 4 --n-heads 4 --d-ff 256 --rho-list 1.0,0.85,0.70,0.55,0.40,0.30,0.25 --max-vocab 800 --clip-vocab 800 --save-every 5 --checkpoint results\v2x_domain\best.pth
# 若中断：加 --resume results\v2x_domain\ckpt_last.pth 再运行
```

## 诚实局限

- 仍是小 DeepSC（1.75M 参数）、简化 BLEU-1、AWGN 平均 SNR 与瞬时 SINR 解耦（系统级 gamma 用私有流 SINR 近似）；
- 语料是真实公版驾驶/交通文本，但不是实车 V2X 通信日志或标注感知数据集；语义任务是英文句子重构；
- 与原协议唯一偏差：领域语料词表截断后 3,924 句（非 5,000）、vocab 787（原约 800）、模型参数少 0.3%；训练 200 epoch。
- 旧表结果保留作对照，未删除；最终系统级实验均以 `source=new_v2x_domain` 为准。
