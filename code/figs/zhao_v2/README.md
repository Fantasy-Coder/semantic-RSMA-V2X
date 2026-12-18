# Zhao 口径论文插图 · 出版级重绘（zhao_v2，**修复后第 2 版**）

> **版本说明（重要）**：独立审计发现旧 `zhao_bench` 的动作解码有 bug（仿射 sigmoid 未反解）。修复后全部基线与扫描已用修好的脚本重跑；**本目录已整体覆盖为第 2 版**，此前版本的所有 Ref+ / Zhao-Ref / Even 数字与结论一律作废。旧 `zhao_bench_K8_M*`、旧 `zhao_sweepK_*` / `zhao_sweepv_*`、旧 `zhao_sens_*` 不再读取。
>
> 本版数据来自：`zhao_bench_K8_fixed`、`zhao_bench_K8_fixed_repair`、`zhao_sweepK_hi_fix_*`、`zhao_sweepv_hi_fix_*`、`zhao_sweepK_fix_*`、`zhao_sweepv_fix_*`、`zhao_sens_p0_fix_*`、`zhao_sens_cmin_fix_*`、`zhao_evalrepair_M24`。DDPG 不受该 bug 影响，仍用 `zhao_ddpg_M24_s*`、`zhao_ddpg_MR_s*`、`zhao_ddpg_M_s*`。W 与掩码实验未重跑，沿用 `zhao_beam_K8_full`、`zhao_mask_K8`。

- **重画脚本**：`../scripts/zhao_plot2.py`
- **运行方式**（在 `code/` 下）：

  ```powershell
  $env:PYTHONIOENCODING='utf-8'
  E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot2.py
  # 只重画某几张（不覆盖 fig_data_summary.json）：
  # ... scripts\zhao_plot2.py --only fig1,fig2,fig3
  ```

- **输出**：9 张图，每张 PNG（300 dpi，宽 2155 px = 7.18 in，双栏）+ PDF（矢量、字体嵌入、`pdf.fonttype=42`）；`fig_data_summary.json` 保存全部关键数字（含 ANOVA / 配对 t 检验的统计量）。
- **数据快照**：2026-12-18 晚，修复后全部新数据落盘后重画（hi_fix 8 seed × 8 episode；低精度 fix 4 seed × 4 episode 仅作对照）。

## 0. 统一风格

| 项目 | 设定 |
|---|---|
| 尺寸 | 双栏宽 7.2 in；高 3.0–5.4 in（按面板内容）；PNG 2155 px 宽 @300 dpi |
| 字体 | 拉丁/数字 Arial，中文 Microsoft YaHei，下标等缺字回退 DejaVu Sans（`font.family` 列表回退）；脚本把 `Glyph ... missing` 警告升级为错误，成图无缺字 |
| 字号 | 正文 9 pt，轴标题 9.8 pt（左对齐加粗），轴标签 9 pt，刻度 8.3 pt，图例 7.5–7.9 pt |
| 版面 | 白底、去上/右边框、仅 y 向浅灰网格（横条图用 x 向）、刻度朝外；`constrained_layout`；图例统一置于图底部（`outside lower center`）或面板内空区 |
| 配色 | 全图统一语义色：Zhao-Ref+ 莓红 `#B5475B`；Zhao-Ref 琥珀 `#D89B3C`；Random 紫 `#8C74B8`；Even 灰蓝 `#7F919B`；DDPG-24k 深青蓝 `#1F6F8B`；DDPG-12k 浅青蓝 `#74B3C5`；DDPG+repair / W-opt 青绿 `#16857C` |
| 数学文本 | 不使用 mathtext（`$...$` 与中文混排会触发中文缺字），改用 Unicode `Σcₖ`、`cₘᵢₙ`、`×10⁷`，由 DejaVu Sans 回退补齐下标字形 |

## 1. 文件清单（修复后已整体覆盖）

| 文件 | 内容 | 对应正文/旧图 |
|---|---|---|
| `fig1_learning.png/.pdf` | DDPG-24k 学习曲线：4 seed 均值 ± std 阴影带、**修复后** Ref+/Even 基线、24k 评估星号 | 旧 fig1 |
| `fig2_main.png/.pdf` | K=8、v=50 主结果（**repair 开**，与 fig3–6 同口径）：按均值降序水平条 + seed std 误差棒 + 数值标注 + c_min 第二面板 | 新主表 |
| `fig2b_main_norepair.png/.pdf` | 同一主表的**无 repair** 版（含 DDPG-12k / 24k），与旧表 5-1、fig1 同口径 | 旧 fig2 的升级版（备选） |
| `fig3_k_sweep.png/.pdf` | 用户数 K 扫描（**hi_fix，8 seed × 8 episode**，K=2–12 共 9 点，repair 开）+ DDPG-24k+repair 的 4×4 锚点 | 旧 fig3（3 点旧数据作废） |
| `fig4_speed_sweep.png/.pdf` | 车速 v 扫描（**hi_fix，8 seed × 8 episode**，20–100 km/h 共 6 点，repair 开）+ DDPG-24k+repair 的 4×4 锚点 | 新增 |
| `fig5_w_opt.png/.pdf` | W 波束数值优化 vs MRT 等功率：480 步配对蝴蝶图 + 配对差直方图（KDE、均值/中位、480/480 步提升） | 旧 fig4（数据未变） |
| `fig6_sensitivity.png/.pdf` | 敏感性 2×2：p0 扫描、c_min 扫描（各看 Σc 与 c_min_ok），修复后数据 | 旧 fig5 |
| `fig7_mask_tradeoff.png/.pdf` | 掩码质量–速率权衡：Q–Σc、Q_ok_user–c_min_ok；点大小编码 N_eff；B0/B1 为阈值族 | 旧 fig6（数据未变） |
| `fig8_repair_projection.png/.pdf` | c_min 投影前后配对哑铃（Σc、c_min_ok 各一）+ **（c）DDPG-24k 三态：无 repair → 仅评测 repair → 重训 repair（MR）** | 旧 fig7 的升级版 |
| `fig_data_summary.json` | 脚本算出的全部关键数字（均值、seed std、锚点、ANOVA、配对 t 等） | — |
| `README.md` | 本文件 | — |

> 推荐 `fig2_main.png` 为正文主表（repair 开，和 K/v 扫描、敏感性、投影对照同一条线）；`fig2b_main_norepair.png` 保留无 repair 口径（含 12k/24k 训练步数对照）。二选一进正文，不要同时当主表。

## 2. 新口径与统计说明

### 2.1 为什么 Even 等数字也变了

修复前的 `zhao_bench` 动作解码有误（仿射 sigmoid 未反解），旧 Ref+（5.702e7）、Zhao-Ref（2.631e7）、Even（2.516e7）等数字**全部作废**；修复后重跑所有基线与扫描（Even 也随修复后的解码实现更新为 2.694e7）。DDPG 的动作空间/训练与评测未受该 bug 影响，数字不变；`zhao_evalrepair_M24` 是修复后新加的评测时 repair 对照。掩码实验（`zhao_mask_K8`）未重跑，其 B0 Even=2.516e7 是**掩码环境**的旧口径，与主表 Even=2.694e7 不可直接横向比较，仅在同一张 fig7 内自洽比较。

### 2.2 误差棒（**与旧版不同**）

1. **DDPG 4-seed 统计**：`zhao_ddpg_*_s{0..3}/eval_quick.csv` 的 `policy=="DDPG"` 行；每个训练 seed 在 4 个评测 seed（2000–2003）× 4 episode × 30 步上评估，先算 seed 均值，再跨 4 个训练 seed 求均值与 `ddof=1` 标准差。用于 fig1 星号、fig2/2b、fig3/4 锚点、fig8。
   - DDPG-24k：**5.6691±0.2404×10⁷，c_min 0.8797±0.0489**
   - DDPG-24k+repair（MR 重训）：**5.9201±0.1908×10⁷，c_min 0.99375±0.00538**
   - DDPG-12k：**5.2453±0.4786×10⁷，c_min 0.8318±0.0495**
2. **修复后解析基线（K=8 主表）**：
   - `zhao_bench_K8_fixed` / `_fixed_repair` 本身只有 4 行聚合（480 步 = 4 评测 seed × 4 episode），**没有 per-seed**；`sum_c_std` 是 480 步合并 step std（Ref+ 1.727e7），**不能当 seed std**。
   - fig2 主表（repair 开）的基线 seed std 取自 `zhao_sweepK_fix_8/per_seed.csv`（4 seeds × 4 episode；其均值与 `zhao_bench_K8_fixed_repair` 逐位一致）：Ref+ ±0.6806、Random ±0.3839、Even ±0.2243、Zhao-Ref ±0.1803×10⁷；c_min seed std：0 / 0.0125 / 0 / 0.0292。
   - fig2b（无 repair）的解析基线仍无 per-seed（旧无 repair 目录没有 per-seed），故不绘误差棒；DDPG 仍绘 4 训练 seed std。
3. **K/v 扫描（hi_fix 主图）**：每点用 `zhao_sweep{K,v}_hi_fix_*/per_seed.csv` 的 **8 行** per-seed 行（每 seed 8 episode × 30 步 = 240 步；合计 1920 步）→ 8 seed 均值 ± `ddof=1` seed std；n=8。低精度 `*_fix_*` 为 4 seed × 4 episode（每 seed 120 步；合计 480 步），仅写在本 README 第 5 节作稳健性对照，**不叠加、不画误差棒**。
   - **K=8、v=50 的 hi_fix Ref+ = 9.071±0.520×10⁷（8×8，n=8）**，与低精度 4×4 锚点 `zhao_bench_K8_fixed_repair` 的 **8.522±0.681×10⁷（n=4）** 不同；二者同 seed 2000–2003、episode 数不同且多出 seed 2004–2007，属嵌套抽样差异（+6.44%，Welch p≈0.217，不显著；见 `docs/结果-Zhao-第六批-Kv扫描-高精度.md`）。**图上两个锚点各自标注口径，不能互相替换**；DDPG 锚点 5.920±0.191 是 **4×4 评测**（DDPG 未做 K/v 扫描），不是 8×8。
4. **fig6 敏感性**：每点 4 评测 seed × 4 episode 聚合均值（`zhao_sens_*_fix_*`，只有 bench 聚合行，无 per-seed）→ **不绘误差棒**；不拿 step std 冒充 seed std。
5. **fig8 / evalrepair**：`zhao_evalrepair_M24/bench.csv` 2 行：`DDPG-24k`（repair 关）与 `DDPG-24k+evalrepair`（同 4 个 M24 ckpt，只在评测时开 repair）。其误差棒用 bench 的 `sum_c_std` / `c_min_ok_std`（4 ckpt 间 std，与 per_seed 一致）：无 repair 0.2404/0.0489；仅评测 repair 0.2465/0.0191；MR 重训 0.1908/0.00538。
6. **fig5 W 优化**：480 步逐 step 配对；均值 ± 的 std 是 480 步间 std（描述分布，不是 seed 误差）；4 个 seed 的配对均值见 `summary_by_seed.csv`（4/4 seed 均提升）。
7. **fig7 掩码**：横向误差棒 = `sum_c_std`（480 步逐 step std，**不是** seed std）；y 向 Q / Q_ok_user 无误差棒；点面积 ∝ `N_eff_mean`。
8. **fig1 学习曲线**：训练曲线为无 repair 的 DDPG-24k（`train_curve.csv` 800 episode）；每个 seed 先做尾部 25-episode 滑动平均，再跨 4 seed 求均值与 `ddof=1` std 作为阴影带；12k 竖虚线 = 训练预算检查点（`zhao_ddpg_M_s*` 的 12k 曲线与 24k 前 400 行逐位相同）。**基线取修复后无 repair 的 `zhao_bench_K8_fixed`**（Ref+ 8.522/0.912、Even 2.694/0.658）。

## 3. 每张图的数据来源与要点（全部按修复后新数字）

### fig1_learning — DDPG-24k 学习曲线

- **数据**：`zhao_ddpg_M24_s0..s3/train_curve.csv`；基线 `zhao_bench_K8_fixed/bench.csv`；评估星号 `zhao_ddpg_M24_s*/eval_quick.csv`。
- **要点**：
  - 4 seed 均值 ± 1 std 阴影带；早期 c_min 探索期（滑动均值起点约 0.28）→ 0.8–0.9；训练滚动末值 5.98±0.42×10⁷ bps、c_min 0.821±0.070。
  - 24k 评估星号：**5.669±0.240×10⁷，c_min 0.880±0.049**（与 fig2b/fig8 一致）。
  - **新基线**：Zhao-Ref+ 8.522±0.681×10⁷（c_min 0.912±0）；Even 2.694×10⁷（c_min 0.658）。因此 DDPG-24k 现在**低于 Ref+**（5.669/8.522 = 66.5%），高于 Random（4.221，134%）、Even（2.694，2.10×）和 Zhao-Ref（2.601，2.18×）；不再有“接近/反超 Ref+”的旧结论。c_min 也低于 Ref+ 的 0.912（0.880 vs 0.912）。
  - 训练滚动末值（5.98×10⁷）与评估值（5.669×10⁷）不是同一 seed 集/口径（训练 episode 逐步均值 vs 4 个独立评测 seed 的 480 步评估），图中用星号明确标出；正文以评估值为准。
- **坐标范围**：Σc 2.0–9.4×10⁷（含新 Ref+ 8.522 基线）；c_min 0–1.02（含早期 transient、Ref+ 0.912、Even 0.658）；x 0–25×10³ 步。

### fig2_main — K=8 主表（repair 开，按均值降序）

- **数据**：DDPG-24k+repair：`zhao_ddpg_MR_s*/eval_quick.csv`；基线：`zhao_bench_K8_fixed_repair/bench.csv`（均值/c_min）+ `zhao_sweepK_fix_8/per_seed.csv`（seed std）。
- **排序与数值**（Σc，×10⁷ bps ± 4-seed std；c_min_ok ± seed std；reward 来自 bench）：
  1. **Zhao-Ref+**：**8.522 ± 0.681**，c_min **1.000**，reward +2.336 → 第一，且 Σc 明显领先。
  2. **DDPG-24k + repair**：**5.920 ± 0.191**，c_min **0.994 ± 0.005**，reward +1.314 → 第二。
  3. Random：4.220 ± 0.384，c_min 0.994 ± 0.013，reward +0.629。
  4. Even：2.694 ± 0.224，c_min 1.000（±0），reward +0.053。
  5. Zhao-Ref（Alg.1）：2.601 ± 0.180，c_min 0.985 ± 0.029，reward +0.008。
- **要点**：**Ref+ 8.522 最大，DDPG-MR 5.920 第二**；DDPG-MR = Ref+ 的 **69.5%**，比 Random 高 40.3%，比 Even 高 **2.20×**，比 Zhao-Ref 高 2.28×。repair 开时所有策略 c_min_ok 0.985–1.000：Ref+/Even 1.000，DDPG-MR/Random 0.994，Zhao-Ref 0.985。**不再写“DDPG 超越/反超 Ref+”**；准确表述是“明显优于 Random/Even/Zhao-Ref，但仍低于数值参照 Ref+（69.5%）”。
- **误差棒**：4 seed 标准差（DDPG 为训练 seed；基线为评测 seed，来自 `per_seed`）；见 §2.2。

### fig2b_main_norepair — K=8 主表（无 repair，旧表 5-1 口径）

- **数据**：`zhao_bench_K8_fixed/bench.csv`（4 个解析基线）；`zhao_ddpg_M_s*/eval_quick.csv`（DDPG-12k）；`zhao_ddpg_M24_s*/eval_quick.csv`（DDPG-24k）。
- **排序与数值**（Σc，×10⁷ bps；c_min_ok）：
  1. Zhao-Ref+：**8.522**，**0.912**
  2. DDPG-24k：5.669 ± 0.240，0.880 ± 0.049
  3. DDPG-12k：5.245 ± 0.479，0.832 ± 0.049
  4. Random：4.221，0.756
  5. Even：2.694，0.658
  6. Zhao-Ref（Alg.1）：2.601，0.571
- **要点**：无 repair 时 Ref+ 在 **Σc 与 c_min 两项都第一**（8.522/0.912）；DDPG-24k 为 Ref+ 的 66.5%，c_min 0.880 **低于** Ref+ 0.912（不再有“c_min 反超”）；24k 较 12k：Σc +8.1%、seed std 0.479→0.240、c_min 0.832→0.880。误差棒仅 DDPG（无 repair 基线无 per-seed，不绘）；suptitle 已写明。
- **与 fig2_main 的关系**：repair 前后完整对照见 fig8；repair 开时基线 c_min 0.912→1.000、DDPG 0.880→0.994（重训）。

### fig3_k_sweep — 用户数 K 扫描（hi_fix，8×8，9 点，repair 开）

- **数据**：`zhao_sweepK_hi_fix_{2,3,4,5,6,7,8,10,12}/bench.csv` 与 `per_seed.csv`（32 行/点 = 4 policy × 8 seeds；每 seed 240 步；合计 1920 步）；锚点 `zhao_ddpg_MR_s*/eval_quick.csv`（4×4）。低精度 `zhao_sweepK_fix_*` 仅本 README §5 对照。
- **Ref+ 新数值**（×10⁷ bps，均值 ± 8-seed std；括号 c_min_ok）：
  K=2:**10.143±1.558**(1.000)；3:9.273±1.114(1.000)；4:8.922±0.908(1.000)；5:10.051±0.845(1.000)；6:9.325±0.851(1.000)；7:9.216±0.911(0.992)；8:**9.071±0.520**(1.000)；10:9.128±0.960(0.988)；12:9.019±0.507(0.984)。
  - 其它策略均值（×10⁷，仅均值）：Random 5.249/4.742/4.470/5.012/4.668/4.600/4.508/4.554/4.537；Even 3.353/2.999/2.858/3.221/2.965/2.946/2.878/2.912/2.907；Zhao-Ref 3.018/2.768/2.680/3.029/2.834/2.838/2.779/2.860/2.896。
- **要点（务必按审慎措辞）**：
  - **非单调但均在噪声内**。Ref+ 均值 K2→K12：10.143→9.273→8.922→10.051→9.325→9.216→9.071→9.128→9.019（K=2 样本最高、K=4 最低；K=8 9.071 是第 3 低，仅高于 K4、K12）。**单因素 ANOVA F=1.72，p=0.112**（Kruskal–Wallis p=0.164；Holm 校正后全不显著；仅 Even 未校正 p=0.042，但四策略同形，不足为据）。**不能写“K=2/K=5 最优”或“K=4/K=8 最差/谷底”**；只能写“K 间差异不显著，点估计呈锯齿；相对优势稳定”。
  - **相对优势稳定**：Ref+/Even = 3.03(K=2)→3.15(K=8)→3.10(K=12)（3.02–3.15）；Ref+/Random = 1.93–2.01；Ref+/Zhao-Ref = 3.11–3.36。排序（Ref+ > Random > Even ≈ Zhao-Ref）在所有 K 成立。
  - c_min_ok：Ref+ 在 K=2,3,4,5,6,8 为 1.000，K=7/10/12 为 0.992/0.988/0.984；Random 0.941–1.000（K=7 0.969、K10 0.953、K12 0.941）；Even 在 K=10/12 降到 0.936/0.901（其余 ≥0.96）；Zhao-Ref 在 K=7/8/10/12 为 0.934/0.966/0.903/0.898（后两点最低，seed std 0.06–0.08）。高 K 时各策略 c_min 均下降，Zhao-Ref 最低；K≤6 时四策略 c_min 都接近 1。
- **锚点与抽样说明（图内已注）**：DDPG-24k+repair 只做了 K=8 的 4×4 评测：**5.920±0.191 / c_min 0.994**（星号，不连线）。hi_fix 的 K=8 Ref+ = 9.071±0.520（8×8）与低精度 4×4 锚点 8.522 的差异属抽样（同 seed 2000–2003、episode 数不同 + 多 seed 2004–2007；Welch p≈0.217，不显著）。
- **坐标范围**：Σc 0–12.64×10⁷（涵盖 K2 Ref+ 上误差棒 11.70）；c_min 0–~1.06（涵盖误差棒）；x 为真实 K，刻度列出全部 9 个 K；无“默认竖线”（避免与底部注释相撞，星号+图例已指明 K=8 锚点）。

### fig4_speed_sweep — 车速 v 扫描（hi_fix，8×8，6 点，repair 开）

- **数据**：`zhao_sweepv_hi_fix_{20,35,50,65,80,100}/bench.csv` 与 `per_seed.csv`；锚点同上；v=50 与 hi_fix K=8 为同一批 8×8（Ref+ 9.071±0.520）。
- **Ref+ 新数值**（×10⁷ bps，均值 ± 8-seed std；c_min 全程 1.000）：20:**9.067±0.530**；35:9.070±0.525；50:**9.071±0.520**；65:9.072±0.516；80:9.073±0.513；100:**9.075±0.510**。其它策略：Random 4.506→4.510；Even 2.876→2.879；Zhao-Ref 2.782→2.778（均几乎不变；c_min：Random 0.992–0.993、Even 0.990–0.992、Zhao-Ref 0.964–0.970）。
- **要点（务必按审慎措辞）**：
  - Ref+ 20→100 仅 +0.081%（9.0673→9.0746；Δ=0.0073×10⁷），**配对 t 检验（同 seed，100 vs 20）p=0.79**（t=0.28；Friedman p=0.79），**无显著影响**；且 0.0073 仅为 seed std（0.51–0.53×10⁷）的约 1.4%。四策略 20→100 变化仅 −0.17%～+0.10%，均不显著。**正文写“几乎不变、排序稳定”，不能写“高速更好/更差”**。
  - 解释：5 ms 时隙内车辆移动 <0.14 m，多普勒可忽略（`docs/结果-Zhao-第六批-车速扫描-高精度.md`）。**低精度 4×4 的 +1.25%（p=0.038）是高精度下消失的嵌套子集波动**，不要引用为车速效应（见 §5）。
  - c_min_ok：Ref+ 全程 1.000；Random 0.992–0.993；Even 0.990–0.991；Zhao-Ref 0.964–0.970（seed std ~0.04–0.05）。
- **锚点说明**：DDPG-24k+repair 在 v=50 的 4×4 锚点 5.920±0.191 / 0.994（星号）；hi_fix v=50 Ref+ 9.071±0.520 与低精度 4×4 锚点 8.522 差异属抽样（图内已注）。
- **坐标范围**：Σc 0–10.35×10⁷（涵盖上误差棒 9.585）；c_min 0–~1.03（涵盖 Even 上误差棒 1.013）；x 20–100，刻度列出全部 6 个 v；无默认竖线。

### fig5_w_opt — W 波束数值优化 vs MRT 等功率（480 步全协议，不变）

- **数据**：`zhao_beam_K8_full/bench.csv`（480 行逐 step 配对：`sum_c_mrt_legacy_mbps`、`sum_c_wopt_mbps`、`repair_used_wopt` 等）；`summary.csv`、`paired_diff.csv`、`summary_by_seed.csv`。
- **要点**：MRT-legacy 97.06±19.73 Mbps → W-opt 373.44±126.14 Mbps；配对差 **+276.38±118.27 Mbps**，中位 +266.89；**480/480 步提升、4/4 seed 均提升**；P5–P95 = 102.3–466.1 Mbps（min +64.68、max +540.00）；平均增益 +287.64%；W-opt 可行 480/480、c_min_ok 480/480、repair 使用 0 次。图 (a) 背靠背直方图（蝴蝶图，共享 y=每步 Σc，虚线为均值）；(b) 配对差直方图 + KDE，实线均值、虚线中位，标题含 480/480 步、4/4 seed。
- **口径红线**：MRT 97.06 是**直接标量式**，与主表 Ref+ 经 env 动作接口得到的 8.522×10⁷ bps（=85.22 Mbps）口径不同（不同动作参数化、不同协议；W 是独立模型级实验，需完整 CSI 向量 h），**不可直接混比**；W-opt 尚未接入 DDPG 动作空间；W 解平均公共功率 5.39%、弱用户被压到 c_min 边界，Σc 最大不代表逐用户公平。这些写入正文。

### fig6_sensitivity — p0 与 c_min 敏感性（2×2，repair 开，修复后数据）

- **数据**：`zhao_sens_p0_fix_{0.002,0.005,0.01,0.02}/bench.csv`；`zhao_sens_cmin_fix_{100000,200000,400000,800000}/bench.csv`；各 4 policy × 4 评测 seed × 4 episode（480 步）；无 per-seed，不绘误差棒。
- **p0 扫描（0.002→0.02 W，对数轴）**：
  - Σc：Ref+ **8.73→7.35×10⁷（−15.7%）**；Random 4.28→3.89（−9.1%）；Even 2.72→2.56（−5.7%）；Zhao-Ref 2.62→2.52（−3.6%）；排序不变（Ref+ > Random > Even > Zhao-Ref）。p0 越大（压缩越耗功率）Σc 越低。
  - c_min_ok：**Ref+ 全程 1.000**；Even 1.000→0.998；Random 0.994→0.981；Zhao-Ref 0.990→0.931。**没有“Ref+ c_min 掉到 0.887”的旧结论**；p0 主要影响 Σc，对 Ref+ 的 c_min 不影响。
- **c_min 扫描（1→8×10⁵ bps，对数轴）**：
  - Σc：Ref+ 8.523→8.522→8.522→**8.223**（仅 8×10⁵ 降 3.5%）；Random 4.221→4.219、Even 2.694 全程几乎不变；Zhao-Ref **2.587→2.601→2.839→2.902**（4×10⁵ 起反升，是 repair 强制保底的重分配效应，不是性能提升）。
  - c_min_ok：1×10⁵ 时四策略均 1.000；2×10⁵ 时 Ref+ 1.000 / Even 1.000 / Random 0.994 / Zhao-Ref 0.985；4×10⁵ 时 Ref+ 1.000 / Random 0.904 / Even 0.773 / Zhao-Ref 0.688；**8×10⁵ 时 Ref+ 0.894 / Random 0.652 / Even 0.481 / Zhao-Ref 0.552**。即 c_min ≤2×10⁵ 时 repair 后基本全满足；4×10⁵ 起开始咬住；8×10⁵ 时连 Ref+ 也只有 0.894（该拍不可投影，由罚项兜底）。默认 c_min=2×10⁵ 仍处于“约束开始咬住但还可满足”的合理区间。
- **图注**：p0 期望下降用例已动态标在 (a)/(c)；c_min 扫描的 Σc / c_min_ok 动态标在 (b)/(d)；竖虚线为默认值（p0=0.005 W、c_min=2×10⁵ bps）；关键数字全部由数据算出。坐标：Σc 0–9.7×10⁷；c_min 0–1.06。

### fig7_mask_tradeoff — 语义掩码的质量–速率权衡（负结果，数据未重跑）

- **数据**：`zhao_mask_K8/bench.csv`（B0 Even 无掩码；B1 固定 θ=0.40/0.55/0.65；B2 R-SNR）；`summary.md`。**该实验未用修复后的基准重跑**，B0 Even=2.516×10⁷ 是掩码环境口径（与主表 Even=2.694 不可直接比较）；只在本图内部自洽比较。
- **要点**：mean Q 0.482→0.521→0.570→0.619（B2 最高 0.688），但 Σc 2.516→2.097→1.567→1.137×10⁷（B2 为 1.786，−29%），c_min_ok 0.629→0.550→0.490→0.375（B2 仅 **0.060**）。Q_ok（全体用户同时达标）**所有策略均为 0**（B0 有 47.4% 的 user-step 连 top1 都达不到）；Q_ok_user：B2 把 0.249 提到 0.526（+27.7 pp），代价 c_min_ok 跌到 0.060。按 Go/No-Go 判据（Q_ok 提升 0 pp < 10 pp；B2 c_min_ok < 0.60）判 **No-Go**，仅作负结果保留，不进入主贡献。
- **编码**：点大小 ∝ N_eff（B0 8.0 → θ0.40 6.66 → θ0.55 4.97 → θ0.65 3.66 → B2 3.76）；B0→B1 三点用虚线连成阈值族；B2 为独立菱形；(a) 横向误差棒 = 逐 step std（B0 0.530、θ0.40 0.431、θ0.55 0.321、θ0.65 0.258、B2 0.695×10⁷）。坐标：(a) x 0.85–3.08×10⁷，y 0.435–0.755；(b) x 0–0.80，y 0.21–0.595。

### fig8_repair_projection — c_min 可行性投影前后对照（含同 ckpt 仅评测 repair）

- **数据**：before：`zhao_bench_K8_fixed`（4 个解析基线）、`zhao_ddpg_M24_s*/eval_quick.csv`；after：`zhao_bench_K8_fixed_repair`、`zhao_ddpg_MR_s*/eval_quick.csv`；**同 ckpt 仅评测 repair**：`zhao_evalrepair_M24/bench.csv`（`DDPG-24k`、`DDPG-24k+evalrepair` 两行；per_seed 4 ckpt）。
- **（a）Σc 与（b）c_min_ok 的 before → after**（×10⁷ bps；c_min）：
  - **Zhao-Ref+**：8.522 → 8.522（Δ≈0）；c_min **0.912 → 1.000**
  - **DDPG-24k**：**5.669±0.240 → 5.920±0.191（+4.4%）**；c_min **0.880±0.049 → 0.994±0.005**
  - Random：4.221 → 4.220（Δ≈0）；c_min 0.756 → 0.994
  - Even：2.694 → 2.694（Δ≈0）；c_min 0.658 → 1.000
  - Zhao-Ref：2.601 → 2.601（Δ≈0）；c_min 0.571 → 0.985
  - 行顺序按 after 的 Σc 降序（Ref+ → DDPG-24k → Random → Even → Zhao-Ref）；空心环 = 无 repair，实心点 = +repair；面板 (b) 用箭头连接同一策略；(a) 除 DDPG 外 Δ≈0，DDPG 的 +0.25×10⁷ 用环/点相对位置 + 数值标注（不画被遮挡的箭头）。
- **（c）DDPG-24k 三态（同 ckpt 仅评测 repair vs 重训 repair）**：
  - 无 repair：Σc **5.669±0.240**，c_min **0.880±0.049**
  - **仅评测 repair（同 M24 ckpt，只在评测开 repair）**：Σc **5.672±0.247（+0.06%）**，c_min **0.986±0.019**
  - **重训 repair（MR）**：Σc **5.920±0.191（+4.4%）**，c_min **0.994±0.005**
- **要点**：投影是动作层修复（不改模型）：基线 c_min 全面提升（Ref+ 0.912→1.000；Random 0.756→0.994；Even 0.658→1.000；Zhao-Ref 0.571→0.985），Σc 基本不变。DDPG-24k 上，**同 ckpt 仅评测 repair 就把 c_min 从 0.880 提到 0.986（+0.107），Σc 只 +0.06%（5.669→5.672）**；MR 重训再提到 0.994（+0.007），并带来 Σc +4.4%（5.669→5.920）。即 **c_min 改善主要来自评测时投影，Σc 的提升来自重训**；两条路径要分开表述，不能用“重训 + repair 的提升”冒充“投影的贡献”，也不能把 evalrepair 的 Σc 写成 5.920。
- **误差棒**：DDPG 两端 4 训练 seed std；evalrepair 为 4 ckpt 间 std（0.2404/0.0489 vs 0.2465/0.0191 vs 0.1908/0.0054）；解析基线 before 无 per-seed、after 不绘（避免混口径）。**before 的 DDPG-24k 与 evalrepair 的 before 是同一组 4 个 ckpt**（5.669058/0.8796875 与 `zhao_evalrepair_M24` 的 `DDPG-24k` 行逐位一致）。

## 4. 本轮（修复后）检查记录与已修复问题

数据换新后对所有 9 张图重新 `read_image` 目检并修了以下版面问题（前一轮的字体/风格修复全部保留）：

1. **全量换数**：旧数据路径全部替换为 `*_fixed` / `*_fix_*` / `*_hi_fix_*` / `zhao_evalrepair_M24`；旧 README/JSON 整体覆盖；旧数值（5.702、2.516、99.4%、103.8%、反超 Ref+、−11.0%、Ref+ c_min 0.887 等）全部删除。
2. **fig1**：新 Ref+ 基线 8.522 超出旧 y 上限 7.05 → ylim 改 2.0–9.4（Even 2.694、Ref+ 8.522 均可见）；星号 5.669 现落在基线下方，仍清晰；无重叠。
3. **fig2**：排序变为 Ref+ 8.522 → DDPG-MR 5.920 → Random 4.220 → Even 2.694 → Zhao-Ref 2.601；x 上限动态到 10.35 以容纳 Ref+ 的 0.681 误差棒与数值；基线 seed std 改用 `zhao_sweepK_fix_8/per_seed.csv`（Ref+ 0.681 而非 0.433）；DDPG-MR 行加粗/青绿；无重叠。
4. **fig3/fig4 初版 suptitle 过长**：`bbox_inches="tight"` 把画布由 2155 撑到 2253/2282 px；缩短第二行（去掉“竖虚线=默认点”），恢复 2155 px。**去掉默认竖线**：其穿过底部注释（“K 间差异…”/“极差…”）显得脏；默认点改由星号 + 图例“K=8 锚点”/“v=50 锚点”标识（不再声称有竖线）。注释改为两行短句，避免穿过数据/相撞。
5. **fig3**：K 高精度锚点 9.071±0.520 vs 低精度 8.522 的抽样说明写入面板 (b) 底部；ANOVA 结果放在面板 (a) 底部（由 per_seed 重算 F=1.716、p=0.1122，与 lead 的 p=0.112 一致）；y 上限 12.64（含 K=2 Ref+ 上误差棒 11.70），c_min 上限 ~1.06；删去“K=2 方差最大”等误导性旧注。
6. **fig4**：配对 t 检验由 per_seed 重算（100 vs 20，Ref+）：t=0.282、**p=0.786**（与 lead 的 p=0.79 一致；注意这是**配对 t**，不是单因素 ANOVA——同 seed 跨 v 共享轨迹使单因素 ANOVA p≈1.0）；标注改为“配对 t 检验（100 vs 20 km/h，Ref+）：p=0.79，车速无显著影响”；增加“极差 0.1%，远小于 seed std ≈0.52×10⁷”与 hi/low 锚点抽样说明；y 上限 10.35，c_min ~1.05。
7. **fig6**：Σc 上限 6.85→9.7、刻度间隔 1→2；所有注释按新数据动态重写（旧 −11.0%/−2.9%/Ref+ c_min 0.887 等作废）；初版注释与默认竖虚线相交 → 改为 (a) 右上、(b)/(c)/(d) 右下（均为数据空白区），(d) 拆两行，避免竖线穿字与标签相撞；p0→c_min 的新事实（Ref+ 全程 1.000、Zhao-Ref 0.990→0.931、其余 ≥0.981）已写入。
8. **fig8 结构改造**：由 1×2 改为 2 行（上排 a/b 哑铃 + 下排通栏 c 三态柱状图）以容纳 evalrepair 对照。初版 (c) 顶部说明文字压住 0.986/0.994 数值标签 → 删除顶部文字，把“Σc 变化百分比 + Σc 值”并入 x 轴两行刻度标签（“仅评测 repair（Σcₖ +0.06%）/ Σcₖ=5.672×10⁷”等）；ylim 1.20→1.15。初版 (a) 中 DDPG 环/点相撞 → 该行改用小标记（s=12/8）+ 连接线，其余行保持 s=50/22；标签偏移重调（before −0.55、after +0.34、基线 +0.32、xlim 10.05）；(b) 的 before/after 标签偏移 −0.070/+0.034 复核无重叠。行顺序重排，底部注释“仅 DDPG-24k 的 Σcₖ 均值 +4.4%；其余策略 Δ≈0”仍在右上空白。
9. **fig7 / fig5**：数据未变，重绘后与上一版一致（fig5 完全同图；fig7 的 B0 标签、N_eff 图例、step std 说明保持）；已再次目检确认无缺字/重叠。
10. **数值校对**：fig2 主表 8.522/5.920/4.220/2.694/2.601 与 `zhao_bench_K8_fixed_repair`/`eval_quick` 一致；fig2b 的 8.522/5.669/5.245/4.221/2.694/2.601 与 `zhao_bench_K8_fixed`/`eval_quick` 一致；fig3 K=8 hi_fix 9.071±0.520、fig4 v=50 同；fig8 三态 5.669058/5.672209/5.920134 与 0.879688/0.986458/0.993750 与源 CSV 一致；ANOVA p=0.1122、配对 t p=0.7859 由 per_seed 重算；W 的 480/480、4/4 seed 不变。

## 5. 低精度（4×4 fix）稳健性对照（不入图）

> 低精度 `zhao_sweep{K,v}_fix_*` = 4 seed × 4 episode（480 步）；与 hi_fix 嵌套（同 seed 2000–2003，episode 数不同）。只作对照，**主图一律用 hi_fix 8×8**。

- **K（Ref+ 4-seed 均值，×10⁷ bps）**：K=2..12 → 9.529, 9.859, 9.586, 10.152, 9.483, 9.269, **8.522**, 9.129, 9.087；非单调同形；低精度 Ref+ 单因素 ANOVA p≈0.97（更不显著）。K=8 低精度 8.522 vs 高精度 9.071（+6.44%，Welch p≈0.217，嵌套不独立，不显著）；旧版 4×4 的“K=8 谷底”是高精度下不成立的抽样偏差——高精度下 K=8 为第 3 低（高于 K4、K12），但 K 间差异仍不显著，不能反过来说 K4 最优。
- **v（Ref+ 4-seed 均值）**：20→100：8.471, 8.500, 8.522, 8.541, 8.558, 8.577（+1.25%，配对 t p=0.038）。但高精度 8×8 下仅 +0.081%（p=0.79）；低精度是嵌套子集，**以高精度结论为准：车速无显著影响**（四策略均如此）。
- 低精度完整数值与 per-seed 都在 `results/zhao_sweepK_fix_*`、`zhao_sweepv_fix_*`；本 README 不引入图中。

## 6. 结论措辞红线（按新数字，务必替换正文旧句）

- **删除/改写所有旧结论**：“DDPG-24k 达 Ref+ 99.4%”“+repair 反超 Ref+（103.8%）”“c_min 反超 Ref+”“DDPG 可学习替代 SCA/与 Ref+ 持平”。新事实：**Ref+ 8.522 最大；DDPG-24k+repair 5.920 第二（=Ref+ 的 69.5%，比 Even 高 2.20×，比 Random 高 40.3%）**；无 repair 时 DDPG-24k 5.669（Ref+ 的 66.5%，c_min 0.880 < Ref+ 0.912）；DDPG-12k 5.245（61.5%）。Ref+ 的优势在小 K、高 p0、各车速下均明显。
- **K 扫描**：**K 间差异不显著（ANOVA p=0.112；Kruskal p=0.164；Holm 校正不显著）**；不能写“K=5/K=2 最优”“K=8/K=4 最差”；只能说“点估计非单调、相对优势稳定（Ref+/Even 3.0–3.2×；Ref+/Random 1.9–2.0×）”；K=2 的 seed std 最大（1.558×10⁷），K=8 9.071 为第 3 低，K=4 8.922 最低但不可区分；**高精度 K=8 9.071±0.520 与低精度 4×4 锚点 8.522 的差异是抽样**，不能混用。
- **车速**：**无显著影响（配对 t p=0.79；Friedman p=0.79）**；四策略 20→100 变化 −0.17%～+0.10%，远小于 seed std（Ref+ 0.51–0.53×10⁷）；不能写“高速更好”；低精度 +1.25%（p=0.038）不成立为结论。
- **fig8**：c_min 提升要拆成**评测时投影**（同 ckpt：0.880→0.986；Σc 5.669→5.672，+0.06%）与**重训 MR**（0.880→0.994；Σc 5.669→5.920，+4.4%）；不要用重训的 Σc 提升描述投影贡献。基线 c_min 提升而 Σc 基本不变（Ref+ 0.912→1.000；Random 0.756→0.994；Even 0.658→1.000；Zhao-Ref 0.571→0.985）。
- **敏感性**：p0 0.002→0.02：Ref+ Σc −15.7%，但 c_min 全程 1.000；Zhao-Ref c_min 0.990→0.931、其余 ≥0.981；c_min 8×10⁵：Ref+ c_min 0.894、Random 0.652、Even 0.481、Zhao-Ref 0.552；Ref+ Σc 仅 8×10⁵ 降 3.5%（8.523→8.223）；Zhao-Ref Σc 在 4×10⁵ 起反升（2.587→2.902）是 repair 重分配效应，不要写成性能提升。默认 c_min=2×10⁵ 合理。
- **W / 掩码**：W 的 MRT 97.06 Mbps 与主表 Ref+ 8.522×10⁷ bps（85.22 Mbps）口径不同（直接标量式 vs env 动作接口；W 独立模型级实验、需完整 CSI），不可混比；W 解公共功率 5.39%，Σc 最大不代表公平。掩码 Q 是代理、Q_ok 全 0、B2 c_min_ok 0.060 → No-Go；mask 数据未重跑，B0 Even=2.516 是掩码环境口径，不与主表 Even=2.694 横向比较。
- **未纳入**：`zhao_ddpg_MRd_*` / `zhao_bench_K8_M_repair_dp`（`--repair-cmin --dist-power` 扩展，非本任务清单）；`zhao_hi_probe_*`、`zhao_sweep*_hi_*`、`zhao_sweepK_hi_fix_anchor_K8`（额外探针/重复锚点；图上锚点直接取 `zhao_sweepK_hi_fix_8` / `zhao_sweepv_hi_fix_50`）；`zhao_ddpg_v2`、`zhao_bench_K8`（960 步旧口径）、`zhao_mask_K8_smoke`、`zhao_smoke*` 均未用。旧 `zhao_bench_K8_M*`、旧 `zhao_sweepK_*`/`zhao_sweepv_*`、旧 `zhao_sens_*` 全部作废。

## 7. 自动化证据

- 最终全量运行 `python scripts/zhao_plot2.py`：9 图 + JSON 生成，退出 0；`warnings.filterwarnings("error", message=".*Glyph.*")` 下无缺字；9 张 PNG 均 2155 px 宽（7.18 in @300 dpi）。
- `fig_data_summary.json` 关键值：fig2 = 8.522/0.681/1.000, 5.920/0.191/0.994, 4.220/0.384/0.994, 2.694/0.224/1.000, 2.601/0.180/0.985；fig2b = 8.522/0.912, 5.669/0.240/0.880, 5.245/0.479/0.832, 4.221/0.756, 2.694/0.658, 2.601/0.571；fig3 = hi_fix 9 点，ANOVA F=1.7155 p=0.1122，K=8 Ref+ 9.0711±0.5200，低精度锚点 8.5223；fig4 = hi_fix 6 点，配对 t=0.2823 p=0.7859，v=50 Ref+ 同 9.0711±0.5200；fig5 = 97.055/373.438/+276.382/480-480/4-4；fig6 全部新值；fig7 同旧；fig8 = 5.669058→5.672209→5.920134，c_min 0.879688→0.986458→0.993750。
- 低精度与高精度数值、ANOVA 与配对 t 的统计量均在本文件与 `fig_data_summary.json` 中可追溯；W 与 mask 数据未变（`zhao_beam_K8_full`、`zhao_mask_K8`）。
- 本任务仅新增/更新 `scripts/zhao_plot2.py` 与 `figs/zhao_v2/`；未改 `scripts/zhao_plot.py` 与 `src/`；未 commit。
