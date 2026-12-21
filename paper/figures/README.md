# paper/figures 图集说明（2026-12-21 第三次收口 · Zhao 近正方形四曲线规格）

> 数据 100% 来自 `code/results/` 原始 JSON/CSV，**零手工数字、零捏造**。  
> 生成器：`code/scripts/make_figures_paper.py`；样式模块：`code/scripts/zhao_style.py`。  
> 重生成（约 30 秒）：
> ```powershell
> cd E:\Graduation_project\mid-term-v2\code
> ..\envs\rsma_sem\python.exe scripts\make_figures_paper.py
> ```

## 0. Zhao 真实规格（按左右栏分开重新实测）

第一次测错（把一页左右两张图合并成 6.41×2.06 in 宽扁框）。用 `code/scripts/_zhao_layout_probe.py` 从 Zhao 2025 PDF 矢量层逐图提取，真实规格：

| Zhao 原图 | 矢量框 | 宽高比 | 曲线数 | 每条曲线点数 |
|---|---|---|---|---|
| Fig.6 | 2.75×1.87 in | 1.47 | 3 | 8 |
| **Fig.7 (vs P_max)** | **2.76×1.98 in** | **1.39** | **4** | **9** |
| Fig.8 (vs bandwidth) | 2.76×2.01 in | 1.37 | 4 | 10 |
| Fig.9 (vs noise) | 2.75×2.03 in | 1.35 | 4 | 10 |
| Fig.10 (vs compute pct) | 2.76×1.99 in | 1.39 | 4 | 30 |

**结论：单栏近正方形、4 条曲线、每条 9–30 点、实心 marker、MATLAB 蓝橙黄紫、1.2 pt 实线、Times 8 pt、无 CI 带。** 我之前的 6 张 main 没有达到这个“英雄级”门槛——所以本版把不够格的移出 main，并用真实补点实验把能升级的图升级。

## 1. 目录

```
paper/figures/
├── main/            ★ 4 张英雄主图：全部 4 条曲线 + 9~10 点 + 全员 24/24 + 近正方形
├── supplementary/   13 张方形整洁辅助图（1~2 曲线或点少；不再冒充主图）
├── exploratory/     10 张全区间探索图（SDMA 塌缩/空心 marker/比值爆炸/100M 过载）
├── figure_data_audit.txt   552 点溯源（main 148 + supplementary 210 + exploratory 194）
├── README.md        本文件
```

**每张 PNG 都是单面板独立文件，没有任何子图合并。**

**旧草稿 / 参考截图 / 历史版本 / 未完成实验已移出交付目录**，统一放在仓库根目录 `_local_archive/v2_final/`（已加入 `.gitignore`，只在本地，不进远端 v2-final）：

```
_local_archive/v2_final/
├── paper_drafts/                 论文demo + 4 份早期分章草稿
├── reference_screenshots/        4 张 UUID 命名的参考文献截图（勿嵌入论文）
├── legacy_figures/old_versions/  6 张早期双面板 + wide_v2/ 宽扁整套
├── zhao_ref/pages/               Zhao 原文页面 3x 渲染（仅供风格对照）
└── incomplete_exp_noise_sweep/   未完成的 exp_noise_sweep（结果 + 脚本；不进 v2-final）
```

因此 `paper/` 下只剩唯一主稿 `论文-v2.md`；`paper/figures/` 下只剩 main / supplementary / exploratory 三套图 + 审计 + 本说明。

## 2. main/：四张英雄主图（4 曲线 × 9~10 点，全部 24/24）

| 文件 | 尺寸 | x | 四条曲线 | 点数 |
|---|---|---|---|---|
| `fig_sumrate_vs_pmax_overload.png` | 890×667 (1.33) | P_max 20→40 dBm 步长2.5，9 点 | RSMA κ=.25（蓝圆）· SDMA κ=.25（橙方）· RSMA κ=0（黄三角）· SDMA κ=0（紫菱形） | 9 |
| `fig_sumrate_vs_kappa_4curves.png` | 890×663 (1.34) | κ∈[0,0.4]：0,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4 | RSMA(4,8)（蓝圆）· SDMA(4,8)（橙方）· RSMA(8,4)（黄三角）· SDMA(8,4)（紫菱形） | 10 |
| `fig_sumrate_vs_K_4curves.png` | 890×667 (1.33) | K∈{2,3,4,5,6,7,8,10,12}，9 点 | RSMA κ=.5（蓝圆）· κ=.25（橙方）· κ=.1（黄三角）· κ=0（紫菱形） | 9 |
| `fig_ratio_vs_pmax_4curves.png` | 866×667 (1.30) | P_max 20→40 dBm 9 点 | Overload κ=.25（蓝圆）· Overload κ=0（橙方）· Light κ=.25（黄三角）· Light κ=0（紫菱形），y=R/S 增益比 | 9 |

- 图内无 CI 带、无阴影、无空心点、无数字标注；95% CI 写在 `figure_data_audit.txt`。
- 第 4 张 `fig_ratio_vs_pmax_4curves` 是 R/S 派生指标（ratio-of-means，与论文表 5-7 逐值一致：20 dBm 1.656/1.161/1.061/1.000 → 40 dBm 1.725/1.215/1.003/1.000）；**已嵌入论文图 6(c)**，图注明确标注 ratio-of-means。
- 2026-12-21 实图审阅后抛光：`fig_sumrate_vs_K_4curves` 图例从 `upper left` 改为 `lower right`（避开 K=5/6 处蓝线）；`zhao_style.py` 设 `patch.linewidth=0.5`，四张主图图例边框统一 0.5 pt 与坐标轴一致。

### 本轮新增真实实验（补密数据点）

| 数据目录 | 内容 | 任务/耗时 | 结果 |
|---|---|---|---|
| `exp_kappa_fine_24seed` | κ=0.025,0.05,0.15,0.35,0.45，s̄=50M，2臂×24 seeds | 240 任务 / 762 s | 0.45 过载 SDMA 22/24 → 主图前缀到 0.4（10 点） |
| `exp_k_sweep_fine_24seed` | 奇数 K=3,5,7（κ=0/.5）+ κ=.25 在 K=2,3,4,5,6,7,8,10,12 | 360 任务 / 1037 s | 9 个 K 点四曲线匹配 |
| `exp_k_sweep_kappa01_24seed` | RSMA κ=.1 的 K 扫描（K=2,3,4,5,6,7,8,10,12） | 216 任务 / 791 s | 与 κ=.5/.25/0 组成 K 主图四条 RSMA 曲线 |

全部使用与原始 `exp_kappa_dense_24seed` / `exp_k_sweep` 完全相同的 `_run_seed`、seed 3000–3023、η=0.6、起点/SCA 参数；独立目录，不覆盖任何旧数据。

## 3. supplementary/（13 张，方形整洁但不是英雄级）

`fig_sumrate_vs_pmax_light`（2 条可分辨曲线）、`fig_sumrate_vs_kappa_light`、`fig_sumrate_vs_kappa_overload`、`fig_sumrate_vs_kappa_overload_rsma`、`fig_ratio_vs_kappa_light`、`fig_ratio_vs_kappa_overload`、`fig_kappa_pc_50M`、`fig_eta_rates_overload`、`fig_eta_rates_K4M4`、`fig_eta_rates_K8M8`、`fig_eta_rates_light`、`fig_eta_ratio_allarms`、`fig_sumrate_vs_K_rsma`。

- 这些图只有 1–2 条曲线或数据点少（η 只有 4 档；light P_max 三条重合）；**不是画砸了，是物理上可分辨曲线只有 1–2 条，或现有实验网格较稀**。
- 若要把 η 也升成 9 点四曲线主图，需要再跑 2 臂 × 5 新 η 档 × 24 seeds 的真实实验（约 30–45 分钟）；本轮未跑，所以没放进 main。

## 4. exploratory/（10 张，全区间/不完美但诚实）

`exp_sumrate_vs_kappa_overload_full`、`exp_ratio_vs_kappa_overload_full`、`exp_sdma_feasibility_vs_kappa`、`exp_sumrate_vs_K_full`、`exp_sdma_feasibility_vs_K`、`exp_ratio_vs_K_full`、`exp_kappa_pc_100M`、`exp_sumrate_vs_kappa_100M_overload_full`、`exp_sumrate_vs_kappa_100M_light_full`、`exp_ratio_vs_kappa_100M_overload_full`。

包含 SDMA 塌缩（空心 marker + n 标注）、R/S 爆炸、100M 深层过载；κ 系列含加密点；K 系列现含 9 个 K 点（κ=.5 的 SDMA 在 K=8 21/24, K=10 8/24, K=12 0/24）。**严禁把这些图混入 main。**

## 5. 验收

- `figure_data_audit.txt` 共 552 点：`main=148`（全部 n=24/24，零例外）、`supplementary=210`、`exploratory=194`。
- 4 张主图尺寸 866–890 × 663–667 px，宽高比 1.30–1.34，与 Zhao 1.35–1.47 同规格。
- 论文 `paper/论文-v2.md` **9 处图片引用**：图3→main/κ四曲线；图6(b)→main/Pmax四曲线；图6(c)→main/R-S vs Pmax四曲线；图7→main/K四曲线；其余辅助图→supplementary/。图注已标注：图2(a) 14 点、图2(b) 10 点、图4 13 点的加密点数；warm-start 引起的 κ=0 基线差（1666.1 vs 1634.0，+1.96%）；两种 R/S 定义（mean-of-ratio vs ratio-of-means）；κ=0.025–0.1 SDMA 轻微非单调（±10 Mbps，远小于 CI）；κ/K 加密补点来源。
- 所有数值运行时从 raw JSON/CSV 计算；CI 只写入审计文件，不画在图上。
