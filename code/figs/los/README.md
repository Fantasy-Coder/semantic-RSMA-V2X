# V2X highway-LOS 主场景插图（`figs/los/`）—— 基础修复后重画（第十三批）

> 生成日期：2026-12-19（基础复核修复后的重画版，覆盖 2026-12-18 旧版）。
> 绘图脚本：`scripts/zhao_plot_los.py`（`fig_p0`～`fig_learning`、`fig_main_bar`、`fig_data_summary.json`）
> 与 `scripts/zhao_plot_hybrid.py`（`fig_hybrid`）。
> 数据只读 `results/` 下修复后重跑的真实 CSV；旧 tag 仅 `zhao_ddpg_los_s*`、`zhao_hybrid_ddpg_los2` 作为 os2 旧对照曲线/柱出现；未 commit。
> 图号：`fig_p0` = 图 5-1、`fig_pmax` = 图 5-2、`fig_bandwidth` = 图 5-3、`fig_noise` = 图 5-4、`fig_learning` = 图 5-5、`fig_hybrid` = 图 5-6；`fig_main_bar` 为备用主结果图（正文不编号，论文写作按“备用”处理）。

## 1. 本轮重画对应的三处修复

| 缺陷（修复前） | 修复后 | 本目录体现 |
|---|---|---|
| 动作编解码 logit clip ±3 → ρ 只能 [0.2856,0.9644]、a one-hot 泄漏 | clip 放宽到 **±8**，ρ 可到 0.995 | 全部解析扫描、DDPG/混合重算 |
| RSMA+ 的 p_c 网格 13 点，漏掉 0.96–0.999 | **24 点网格**（含 0.99/0.995/0.998/0.999） | 4 张扫描图；p_c 选择表全部来自 `rsmaplus_pc_choice.csv` |
| DDPG `out_scale=2` 把 p_c 限制到 ≤0.881 | 另重训 **out_scale=5**（4 seed × 24k） | `fig_learning`、`fig_hybrid`、`fig_main_bar` 的 os5 线 |

因此本目录与旧版相比：**RSMA+ 在所有扫描点均严格高于 NOMA（不再有 pc=1.00 并列）**；p0 / Pmax / B / noise 四类扫描的各线趋势均单调或几乎不变；噪声图不再有“pc 切换导致的非单调 artifact”注记；DDPG/混合改用 os5 重训值；图注百分数全部按新数据重算。

## 2. 文件清单与数据来源

| 文件（PNG + PDF） | 对应 | 内容 | 直接数据来源（`results/` 下） |
|---|---|---|---|
| `fig_p0.png/.pdf` | 图 5-1 | p0 扫描（6 点，0.001–0.05 W，对数 x，默认 0.005 W 竖虚线） | `zhao_los2_A/sweep_p0.csv`、`_summary.csv`、`_per_seed.csv`、`rsmaplus_pc_choice.csv` |
| `fig_pmax.png/.pdf` | 图 5-2 | Pmax 扫描（0.25/0.5/1/2/4 W，对数 x；1 W = 30 dBm） | `zhao_los2_A/sweep_pmax*.csv`、`rsmaplus_pc_choice.csv` |
| `fig_bandwidth.png/.pdf` | 图 5-3 | 带宽 B 扫描（5/10/20/40 MHz，对数 x） | `zhao_los2_B/sweep_bandwidth*.csv`、`rsmaplus_pc_choice.csv` |
| `fig_noise.png/.pdf` | 图 5-4 | 噪声功率倍数扫描（0.5/1/2/4×，对数 x；单调下降） | `zhao_los2_B/sweep_noise*.csv`、`rsmaplus_pc_choice.csv` |
| `fig_learning.png/.pdf` | 图 5-5 | DDPG-24k（os5）学习曲线：4 seed 均值 ± std 阴影带；★ = 24k 评估；RSMA+/NOMA 基线；灰色虚线 = 旧 os2 4-seed 训练均值对照 | `zhao_ddpg_los_os5_s{0..3}/train_curve.csv`、`eval_quick.csv`；`zhao_hybrid_ddpg_los_os5/bench.csv`；基线 = `zhao_los2_A/sweep_p0_summary.csv` 默认点；旧对照 = `zhao_ddpg_los_s{0..3}/train_curve.csv`、`eval_quick.csv` |
| `fig_hybrid.png/.pdf` | 图 5-6 | 混合策略 6 条柱（按 Σc 降序）：RSMA+、DDPG-A(os5)、NOMA、DDPG+闭式a(os5)、DDPG(os5)、DDPG-A(os2，旧，斜纹柱) | `zhao_los2_A/sweep_p0_summary.csv` 默认点（RSMA+/NOMA）；`zhao_hybrid_ddpg_los_os5/bench.csv`、`zhao_hybrid_ddpg_los2/bench.csv` |
| `fig_main_bar.png/.pdf` | 备用（正文不编号） | 主结果 10 条线横向条形（按 Σc 降序；精度 + 误差棒；Zhao-Ref 仅竖虚线参照） | `zhao_los2_A/sweep_p0_summary.csv` 默认点；`zhao_hybrid_ddpg_los_os5/bench.csv`；`zhao_bench_los2_repair/bench.csv` |
| `fig_data_summary.json` | — | 6 张 `zhao_plot_los.py` 图的关键数字、p_c 计数、全部断言/核对结果；`checks.hybrid_os5` / `hybrid_os2` 另收录混合图数据（供复核，不单独出图） | 同上 |
| `README.md` | — | 本文件 | — |

**导出规格（实测）**：全部 PNG 为 **300 dpi、宽 2155 px（7.18 in）**；`fig_p0/pmax/bandwidth/noise` = 2155×1087，`fig_learning` = 2155×1088，`fig_hybrid` = 2155×1150，`fig_main_bar` = 2155×1510。全部 PDF 单页、页宽 **517.4 pt ≈ 7.19 in**（高：4 扫描 261.0 pt、learning 261.2 pt、hybrid 276.2 pt、main_bar 362.6 pt），嵌入 **Arial / Arial-BoldMT / Microsoft YaHei / Microsoft YaHei Bold** 4 个 TrueType 子集（`pdf.fonttype=42`）。

## 3. 统一口径与画法

- **场景**：`configs/v2x_los.yaml`，V2X highway-LOS；K=8、M=4、v=50 km/h；默认 p0=0.005 W、Pmax=1 W、B=10 MHz、noise=1×、NF=7 dB；全部 `repair_cmin=True`。
- **解析 5 线**：`PSCom-RSMA+`、`PSCom-NOMA`、`PSCom-RSMA(0.2)`、`PSCom-SDMA`、`Non-semantic-RSMA`。RSMA+ 在 **24 点 p_c 网格**上取 Σc 最大，候选值含 `0.990 / 0.995 / 0.998 / 0.999`；各扫描点 `fallback_steps=0`、`mean_feasible_pc=24`。**修复后所有扫描点最优 p_c 都在 0.99–0.999，无一拍选 1.000**（见各图 p_c 计数）。
- **扫描评测与误差棒（解析线）**：每个扫描点 = 4 个评测 seed（2000–2003）× 4 episode × 30 step = **480 步/线/点**。误差棒 = **4 seed 标准差（ddof=1，n=4）**，数值取自 `sweep_*_summary.csv` 的 `sum_c_seed_std`；脚本用 `sweep_*_per_seed.csv` 重算核对：四套扫描 mean 最大差 ≤2.4×10⁻⁷ bps、std 最大差 0.0 bps（浮点舍入）。**没有用 step std 冒充 seed std。**
- **DDPG / 混合误差棒（ckpt std，2026-12-19 01:0x lead 定稿口径）**：`bench.csv` 的 `sum_c_ckpt_std` —— 4 个训练 ckpt 各自在 480 步评测集上求均值，再取这 4 个均值的 std（ddof=1，n=4）。os5：DDPG-24k **42.95e6**、DDPG+闭式a **30.37e6**、DDPG-A **19.16e6**；os2：DDPG-24k 9.96e6、DDPG+闭式a 6.30e6、DDPG-A 7.15e6。**旧 seed std（os5 14.82/9.36/1.70e6；os2 2.43/1.71/5.55e6）不再作误差棒**，只作脚注/文字（`fig_data_summary.json` 的 `seed_std` 字段仍保留供核对）。
  - 学习曲线的 ★ 评估误差棒同用 ckpt std：**4.168 ± 0.430×10⁸**（4 个 ckpt 均值 4.4483/4.5790/3.6393/4.0052；seed std 0.1482e8 不作误差棒）。
  - 4 个 `eval_quick.csv` 已核对：各 ckpt 的 `sum_c_mean` 均值 = bench 的 `sum_c_mean`，4 个 ckpt 均值的 ddof=1 std = bench 的 `sum_c_ckpt_std`（逐位一致，<1e-3 bps）；评测 seed=2000–2003，训练 seed=0–3，互不重叠。
- **约束**：4 套扫描全部 5 线 × 各点、主结果 10 条线、混合 6 条柱/3 策略、4 seed × 800 条训练 episode、以及全部 DDPG 评测，`c_min_ok` **全部 = 1.000**。学习曲线只画 Σc 单面板，不另画恒 1.0 的平线（标题注明 `c_min_ok 全程 1.000`）。
- **不再需要 x 微错位**：修复后 RSMA+ 在 19/19 个扫描点严格高于 NOMA（最小差距为 p0=0.05 W 的 +7.91%，仍远超误差棒），旧版 RSMA+×0.972 / NOMA×1.028 的防遮挡错位已删除；x 与真实刻度一致。
- **配色**（全目录一致）：RSMA+ 莓红 `#B5475B`（圆）、NOMA 琥珀 `#D89B3C`（方）、RSMA(0.2) 钢蓝 `#3F7FAE`（上三角）、SDMA 青绿 `#16857C`（菱）、Non-semantic 灰蓝 `#7F919B`（下三角 + 虚线）；DDPG 深青蓝 `#1F6F8B`；DDPG-A 绿 `#2E8B57`；DDPG+闭式a 中蓝 `#5B8FBE`；旧 os2 对照浅灰蓝/浅绿斜纹；Random 紫 `#8C74B8`、Even 浅灰蓝 `#B3BEC7`；Zhao-Ref 灰竖虚线。
- **风格**：Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、⁸、→ 等回退）；白底、浅灰 y 向网格（条形图为 x 向）、去上/右边框、300 dpi、PDF `fonttype=42`；脚本把 `Glyph ... missing` 警告升级为异常，全量运行无缺字。

## 4. 每图要点（数值均来自 CSV；单位 ×10⁸ bps）

### 图 5-1 `fig_p0.png` — p0 扫描（6 点）

- **数据**：`zhao_los2_A/sweep_p0_summary.csv`；x 对数刻度 0.001、0.002、0.005（默认，竖虚线 + “默认 p0=0.005 W”）、0.01、0.02、0.05 W；y 轴 0–7.0。
- **RSMA+（均值 ± seed std）**：6.1260±0.0843、6.1127±0.0848、6.0698±0.0859、5.9863±0.0851、5.7591±0.0875、4.7972±0.0910。
- **NOMA**：4.9196±0.1132、4.9048±0.1132、4.8477±0.1132、4.8090±0.1132、4.7207±0.1132、4.4455±0.1132。
- **其余**：RSMA(0.2) 2.4831→1.8722（−24.6%）；SDMA 2.0840→1.4860（−28.7%）；Non-semantic 全程 0.7087（恒定）。
- **要点**：p0 增大时 **5 线均不升**（RSMA+/NOMA 严格降）；RSMA+ 6.1260→4.7972（**−21.7%**）、NOMA 4.9196→4.4455（**−9.6%**）；**RSMA+ 6/6 点严格最高**，领先 NOMA 由默认 +25.2% 收窄至 0.05 W 的 +7.9%（0.001 W 时 +24.5%）。
- **p_c 选择（24 点网格）**：0.001 W：0.998×47 / 0.999×433；0.002：0.998×54 / 0.999×426；0.005：0.998×74 / 0.999×406；0.01：0.998×124 / 0.999×356；0.02：0.995×3 / 0.998×297 / 0.999×180；0.05：0.998×32 / 0.999×448。**无 1.000 拍**。
- **图内注**：`p0 增大 → Σc 下降：RSMA+ −21.7%，NOMA −9.6%；Non-sem 恒定` / `RSMA+ 领先 NOMA +25.2%（默认）→ +7.9%（0.05 W）；p_c 集中 0.998–0.999`。

### 图 5-2 `fig_pmax.png` — 最大发射功率 Pmax 扫描（5 点）

- **数据**：`zhao_los2_A/sweep_pmax_summary.csv`；x 对数刻度 0.25、0.5、1、2、4 W（=24/27/30/33/36 dBm）；y 轴 0–7.65（为左上方注记框留白）。
- **RSMA+**：4.9576±0.0835、5.5848±0.0893、6.0698±0.0859、6.4173±0.0605、6.6243±0.0368（**单调 +33.6%**）。
- **NOMA**：3.9220±0.1131、4.4096±0.1132、4.8477±0.1132、5.2896±0.1133、5.7150±0.1133（**单调 +45.7%**）。
- **其余**：RSMA(0.2) 2.4761→2.4839（+0.31%）；SDMA 2.0801→2.0844（+0.21%）；Non-semantic 0.7076→0.7090（+0.20%），几乎不变。
- **要点**：RSMA+ 与 NOMA 均单调上升（旧版 RSMA+ 先降后升、Pmax≥2 W 与 NOMA 并列的现象已消失）；**RSMA+ 5/5 点严格最高**：0.25 W 领先 +26.4%、0.5 W +26.7%、1 W +25.2%、2 W +21.3%、4 W +15.9%。
- **p_c 选择**：0.25 W：0.990×225 / 0.995×255；0.5 W：0.995×81 / 0.998×339 / 0.999×60；1 W：0.998×74 / 0.999×406；2 W、4 W：全部 0.999。**无 1.000 拍**。
- **图内注**：`Pmax ↑：RSMA+、NOMA 单调上升（+33.6% / +45.7%）；RSMA+ 全程最高` / `领先 NOMA +26.4%（0.25 W）→ +15.9%（4 W）；最优 p_c 由 0.990–0.995 升至 0.999`。

### 图 5-3 `fig_bandwidth.png` — 带宽 B 扫描（4 点）

- **数据**：`zhao_los2_B/sweep_bandwidth_summary.csv`；x 对数刻度 5、10、20、40 MHz；y 轴 0–24.0。
- **RSMA+**：3.1959±0.0315、6.0698±0.0859、11.3490±0.1800、21.0996±0.3403（**×6.602，+560.2%**）。
- **NOMA**：2.6222±0.0566、4.8477±0.1132、8.9465±0.2264、16.3379±0.4526（**×6.231，+523.1%**，明显亚线性）。
- **其余**：RSMA(0.2) 1.2418→9.9181（×7.987）；SDMA 1.0421→8.3278（×7.991）；Non-semantic 0.3545→2.8303（×7.985）——三线近似严格线性。
- **要点**：5 线均严格单调增；全部逐倍频比范围 **1.826–1.9997×**；RSMA+/NOMA 亚线性、其余三线 ≈×2.0；**RSMA+ 4/4 点严格最高**，领先 NOMA +21.9%（5 MHz）→ +25.2%（10 MHz）→ +26.9%（20 MHz）→ +29.1%（40 MHz），优势随 B 扩大（旧版“5 MHz 与 NOMA 并列、40 MHz +34.1%”已被修复后数据取代）。
- **p_c 选择**：5 MHz：0.999×480；10 MHz：0.998×74 / 0.999×406；20 MHz：0.995×46 / 0.998×295 / 0.999×139；40 MHz：0.990×8 / 0.995×292 / 0.998×180。随 B 增大平滑下移。
- **图内注**：`Σc 随 B 增长：RSMA+ ×6.60（亚线性），NOMA ×6.23；其余三线 ≈×7.99` / `RSMA+ 全程最高：领先 NOMA +21.9%（5 MHz）→ +29.1%（40 MHz）；p_c 由 0.999 移至 0.990–0.998`。

### 图 5-4 `fig_noise.png` — 噪声功率倍数扫描（4 点；**单调下降**）

- **数据**：`zhao_los2_B/sweep_noise_summary.csv`；x 对数刻度 0.5、1、2、4（× 标称噪声）；y 轴 0–7.0。**注记框为普通浅蓝框，不再有旧版橙色“非单调 artifact”警告。**
- **RSMA+**：6.3918±0.0630、6.0698±0.0859、5.6745±0.0900、5.2749±0.0851（**单调 −17.5%**）。
- **NOMA**：5.2472±0.1132、4.8477±0.1132、4.4483±0.1132、4.0489±0.1131（**单调 −22.8%**）。
- **其余**：RSMA(0.2) 2.4836→2.4795（−0.16%）；SDMA 2.0842→2.0820（−0.11%）；Non-semantic 0.7089→0.7076（−0.19%），几乎不变。
- **要点**：**5 线均严格单调下降**（RSMA+、NOMA 明显）；RSMA+ 4/4 点严格最高，领先 NOMA +21.8%（0.5×）→ +25.2%（1×）→ +27.6%（2×）→ +30.3%（4×）。
- **p_c 选择平滑下移**（24 点网格上）；加权均值 0.999 → 0.99885 → 0.99800 → 0.99604：
  0.5×：0.999×480；1×：0.998×74 / 0.999×406；2×：0.995×46 / 0.998×295 / 0.999×139；4×：0.990×8 / 0.995×292 / 0.998×180。**无不连续切换、无 1.000 拍**。
- **图内注**：`噪声 ↑：RSMA+ −17.5%、NOMA −22.8%（均单调下降）；其余三线几乎不变` / `RSMA+ 全程最高（领先 NOMA +21.8%→+30.3%）；p_c 由 0.999 平滑下移至 0.990–0.998`。

### 图 5-5 `fig_learning.png` — DDPG-24k（os5）学习曲线

- **数据**：`zhao_ddpg_los_os5_s{0..3}/train_curve.csv`，每 seed **800 行 episode 级记录**，step=30…24000，每 30 步一行（4 seed 同步；最后 step **24000**，不是 15000）；`c_min_ok` 3200/3200 = 1.000。旧对照 `zhao_ddpg_los_s{0..3}/train_curve.csv` 同结构（旧训练步数也是 24k）。
- **画法**：逐 seed 先做尾部 **25 episode 滑动平均**（只用当前及之前数据），再跨 4 seed 取均值与 ddof=1 std 阴影带；y 轴 **0.95–6.55**（覆盖 os5 阴影带上缘 5.53、RSMA+ 基线 6.07 与 6.13 的标签），x 轴 0–25.2×10³ 步；12k / 24k 竖虚线；RSMA+ 6.070、NOMA 4.848 两条水平虚线基线（与扫描图同色）。
- **曲线**：os5 训练滚动末值（24k）= **4.162 ± 0.392×10⁸**（4 seed 滚动均值 ± std）；训练早期在 ~1.3×10⁸，约 1.5–3.0k 步一度升至 ~5.0–5.1×10⁸（高于 NOMA 基线，后回落），4k 后围绕 4.2–4.5×10⁸ 波动，末段未见崩溃。灰色虚线 = 旧 os2 4-seed 训练均值（无阴影带），滚动末值 **2.427×10⁸**。
- **★ 24k 评估**：**4.168 ± 0.430×10⁸**（**ckpt std**；4 个 ckpt 各 480 步：4.4483 / 4.5790 / 3.6393 / 4.0052×10⁸；训练 seed 0–3，评测 seed 2000–2003）。= PSCom-RSMA+ 的 **68.7%**、NOMA 的 **86.0%**（旧版 67.7%/69.4% 已淘汰）。
- **旧 os2 对照**：训练滚动末值 2.427×10⁸；评估 **2.510×10⁸ ± 0.100×10⁸**（ckpt std，4 ckpt：2.3666/2.5794/2.5171/2.5761×10⁸；seed std 0.0243×10⁸ 仅脚注）。os5 比 os2 高 **+66.07%**（总表/正文写作 +66.0%；图内简写 +66%）。
- **图例**：DDPG-24k（os5）训练均值 / ±1 std（4 seed）/ DDPG-24k（os5）评估 24k / DDPG(os2) 旧均值（对照）。
- **图内注**：右上空白区（NOMA 基线以上、RSMA+ 基线以下）给出 `★ DDPG-24k（os5）评估 4.168 ± 0.430×10⁸（±1 ckpt std）`、`（PSCom-RSMA+ 的 68.7%；NOMA 的 86.0%）`、`旧 os2 评估 2.510×10⁸（+66%）`。

### 图 5-6 `fig_hybrid.png` — DDPG 与解析层混合策略（6 条柱）

- **数据**：RSMA+/NOMA 取 `zhao_los2_A/sweep_p0_summary.csv` 默认点（与 B=10 / noise=1 逐位一致）；混合 3 线取 `zhao_hybrid_ddpg_los_os5/bench.csv`；旧 `zhao_hybrid_ddpg_los2/bench.csv` 的 **DDPG-A(os2) 3.9898e8** 作为第 6 条对照柱（浅绿底 + 斜纹 `////`，与 os5 实心柱区分）。
- **6 条柱（按 Σc 降序；均值 ± 误差棒）**：

| # | 策略 | Σc（×10⁸ bps） | 误差棒（×10⁶ bps） | 类型 |
|---:|---|---:|---:|---|
| 1 | PSCom-RSMA+ | 6.0698 | 8.589 | seed std |
| 2 | DDPG-A(os5) | 5.4948 | 19.164 | ckpt std |
| 3 | PSCom-NOMA | 4.8477 | 11.323 | seed std |
| 4 | DDPG+闭式a(os5) | 4.7494 | 30.369 | ckpt std |
| 5 | DDPG(os5) | 4.1680 | 42.954 | ckpt std |
| 6 | DDPG-A(os2，旧) | 3.9898 | 7.146 | ckpt std |

- **要点**：DDPG(os5) → DDPG+闭式a(os5) → DDPG-A(os5)：4.168 → 4.749（+13.9%）→ 5.495×10⁸（再 +15.7%；整体 **+31.8%**）；**DDPG-A(os5) = RSMA+ 的 90.5%、NOMA 的 113.3%**（超过 NOMA 13.3%）；DDPG+闭式a(os5) = RSMA+ 的 78.2%、NOMA 的 98.0%；DDPG(os5) = RSMA+ 的 68.7%、NOMA 的 86.0%。
- **旧 os2 对照**：DDPG 2.5098 → +闭式a 2.6812（+6.8%）→ DDPG-A 3.9898×10⁸（比 DDPG(os2) +59.0%）；os5 的 DDPG-A 比 os2 的 DDPG-A 高 +37.7%，DDPG 高 +66.07%。全部 `c_min_ok=1.000`、`n_steps=1920`（4 ckpt × 4 seed × 4 ep × 30 步/柱）。
- **p_c 均值（反馈层）**：os5 DDPG 0.989、+闭式a 0.978、DDPG-A 0.988（os2：0.869/0.865/0.861）；DDPG-A 的 p_c 仍来自 actor，未做局域搜索。
- **图内注**：`os5 = out_scale=5 重训；DDPG(os5) → +闭式a → DDPG-A：4.168 → 4.749 → 5.495×10⁸（+31.8%）` / `DDPG-A(os5) = RSMA+ 的 90.5%，NOMA 的 113.3%；全部 6 条 c_min_ok = 1.000`。标题第二行注明 `误差棒：解析线 ±1 seed std，DDPG/混合 ±1 ckpt std（n=4）；斜纹柱 = 旧 os2 对照`。

### 备用 `fig_main_bar.png` — 主结果 10 条线横向条形

- **数据**：5 条解析线 = `zhao_los2_A/sweep_p0_summary.csv` 默认点（p0=0.005 W）；DDPG-A(os5)、DDPG+闭式a(os5)、DDPG(os5) = `zhao_hybrid_ddpg_los_os5/bench.csv`；Random、Even = `zhao_bench_los2_repair/bench.csv`（与扫描默认点逐位一致）；Zhao-Ref 仅竖虚线。**不再读旧 `los10_summary/main_table.csv`**（文件不参与本版）。
- **10 条线（按 Σc 降序；均值 ± 误差棒，×10⁸ bps）**：

| # | 策略 | Σc | 误差棒 | 类型 |
|---:|---|---:|---:|---|
| 1 | PSCom-RSMA+ | 6.0698 | ±0.0859（8.589e6） | seed std |
| 2 | DDPG-A(os5) | 5.4948 | ±0.1916（19.164e6） | ckpt std |
| 3 | PSCom-NOMA | 4.8477 | ±0.1132（11.323e6） | seed std |
| 4 | DDPG+闭式a(os5) | 4.7494 | ±0.3037（30.369e6） | ckpt std |
| 5 | DDPG(os5) | 4.1680 | ±0.4295（42.954e6） | ckpt std |
| 6 | PSCom-RSMA(0.2) | 2.4830 | ±0.00019（18.7e3） | seed std |
| 7 | PSCom-SDMA | 2.0839 | ±0.00008（8.4e3） | seed std |
| 8 | Random | 1.3676 | 不绘 | — |
| 9 | Even | 0.7441 | 不绘 | — |
| 10 | Non-semantic-RSMA | 0.7087 | ±0.00007（6.5e3） | seed std |

- **Random/Even 为何不绘误差棒**：`bench.csv` 只记录 480 步内的 `sum_c_std`（Random 2.93e7、Even 1.36e4，属于 step std），不是 seed std；主表/图中均不将其冒充 seed std。
- **Zhao-Ref（Alg.1）**：`zhao_bench_los2_repair/bench.csv` 的 **6.2155×10⁷ bps（0.6216×10⁸）**，仅竖虚线 + 标题标注，不占第 11 条柱；低于 Non-semantic 0.7087×10⁸。旧 6.4431×10⁷ 已淘汰。
- **其他注记**：DDPG 系 3 行加粗并用对应色（DDPG-A 绿、DDPG+闭式a 蓝、DDPG 深青蓝）；右侧注 `DDPG-A(os5) = RSMA+ 的 90.5%，NOMA 的 113.3%`、`DDPG(os5) = RSMA+ 的 68.7%，NOMA 的 86.0%`、`全部 10 条策略 c_min_ok = 1.000（约束全程满足）`；x 轴 0–7.25（刻度 0…7）。
- **不包含**：旧 os2 的 3 条学习/混合线（DDPG-A(os2) 3.9898、DDPG+闭式a(os2) 2.6812、DDPG(os2) 2.5098）不在 10 条内；os2 仅在 `fig_hybrid` 末柱和 `fig_learning` 灰虚线作对照，正文表 5-1 的 14 行完整名单见总表。

## 5. 自动核对与目检记录

### 5.1 `fig_data_summary.json` 的自动核对（`checks`，脚本运行时断言全部通过）

- **summary vs per_seed**：4 套扫描逐点重算 mean/std(ddof=1)：std 最大差 **0.0 bps**；mean 最大差 **2.38×10⁻⁷ bps**（浮点舍入）；`sweep_*.csv` 与 summary 均值一致；`n_steps=480`、`n_seeds=4`（seed 2000–2003）、`c_min_ok=1.000`、per-seed 行 `n_steps=120`（4 ep × 30 step）。
- **默认点一致**：p0=0.005 W、Pmax=1 W、B=10 MHz、noise=1× 四处 5 条解析线逐位相同（最大差 <1e-6 bps）。
- **主结果 10 行**：与 `docs/结果-Zhao-第十三批-基础复核总表.md` 锚点一致（≤1e4 bps）：RSMA+ 6.0698e8、DDPG-A(os5) 5.4948e8、NOMA 4.8477e8、DDPG+闭式a(os5) 4.7494e8、DDPG(os5) 4.1680e8、RSMA(0.2) 2.4830e8、SDMA 2.0839e8、Random 1.3676e8、Even 7.4413e7、NonSem 7.0872e7、Zhao-Ref 6.2155e7；10 行严格降序；全部 `c_min_ok=1.000`。
- **混合/ DDPG**：os5 3 行与 os2 3 行均逐项断言；DDPG 的 `mean` 与 `ckpt_std` 由 4 个 `eval_quick.csv` 重算核对：os5 4 ckpt 均值 [4.4483, 4.5790, 3.6393, 4.0052]e8 → mean 4.16796e8、ckpt std 42.954e6；os2 4 ckpt [2.3666, 2.5794, 2.5171, 2.5761]e8 → mean 2.50980e8、ckpt std 9.964e6。
- **学习曲线**：os5 与 os2 各 4 seed × 800 episode，step 30…24000 每 30 步；两套全部 6400 个 `c_min_ok` = 1.000；滚动尾值 os5 4.1619±0.3918、os2 2.4274±0.1333（×10⁸）。
- **p_c 诊断**：24 点网格逐行断言（`len=24`、`mean_feasible_pc=24`、`fallback_steps=0`、`Σ counts=480`、全部计数落在 0.99–0.999、无 1.000 拍）；各图 `derived.pc_choice_per_point` 保留逐点分布。
- **锚点防旧 tag**：解析默认点、混合/ DDPG、Random/Even/Zhao-Ref、旧 os2 均设数值锚点（总表值），避免误读旧 `zhao_los_A/B`、`los10_summary`。

### 5.2 导出/字体核对（用 `pypdf` + Pillow 实测）

- 7 个 PNG 全部 300 dpi、宽 2155 px（尺寸见 §2）。
- 7 个 PDF 全部单页、页宽 517.4 pt；各 PDF 均嵌入 4 个字族子集：Arial、Arial-BoldMT、Microsoft YaHei、Microsoft YaHei Bold（`Embedded` 4/4）。
- 全量运行在 `warnings.filterwarnings("error", message=".*Glyph.*")` 下 exit 0（无缺字）；`fig_data_summary.json` 成功重写（84 KB，6 张图 + checks）。

### 5.3 逐张 `read_image` 目检记录（最终版）

1. **fig_p0**：6 点 5 线完整；注记框在默认竖虚线右侧、NOMA 与 RSMA(0.2) 之间的空隙，右上不压 0.05 W 误差棒、下缘不碰 RSMA(0.2)；默认 p0 标签在顶部空白；y 轴上限 7.0 容纳 max 6.21。
2. **fig_pmax**：注记框在左上空白（y≈6.3–7.1），底边与 1 W 处 RSMA+ 误差棒上缘留 ~0.1 间隔，不压线；5 点 marker 全部可见，无旧版重合；GS 与轴刻度清晰。
3. **fig_bandwidth**：注记框在左上空白（曲线在该 x 范围 ≤8），40 MHz 点与误差棒未被遮挡（y 上限 24.0；max 21.44）；5 线分离清楚。
4. **fig_noise**：注记框置于 NOMA 与 RSMA(0.2) 之间的空白（y≈2.8–4.0），不压任何曲线；曲线全部单调下降，无旧版橙色 artifact 框；0.5×–4× 点、误差棒完整。
5. **fig_learning**：首版因标题第二行/图例过宽导致 PNG 宽 2284→2180 px，已精简第二行（`25 ep`、`os5 = out_scale=5 重训`）与图例文字，最终回到 2155 px；首版评估文字压在 os5 阴影带上，已移至 NOMA 基线以上、RSMA+ 以下的右上空白；★ 的 ckpt std 误差棒（3.74–4.60）可见；NOMA 标签放右侧避免与 1.5–3.5k 处越过 4.85 的 os5 曲线压字；旧 os2 灰虚线与图例完整。
6. **fig_hybrid**：首版 bar 的 errorbar 误把 (x,y) 参数对调（出现漂在右侧的离散误差棒），已修正为 `errorbar(x[i], vals[i], yerr=errs[i])`；修正后 6 条柱的 ckpt/seed 误差棒与数值标签均正确；浅绿斜纹旧 os2 柱与 5 条新柱可区分；右上注记框与 6.070 标签不重叠；标题第二行 2155 px 内。
7. **fig_main_bar**：首版标题第二行过长导致宽 2245 px，已精简为“横条 = 均值；误差棒：解析线 seed std，DDPG/混合 ckpt std；Random/Even 不绘”，恢复 2155 px；10 行标签（3 个 DDPG 系加粗着色）、数值、ckpt/seed 误差棒、Zhao-Ref 虚线、右下注记均不溢出；高度 1510 px（10 行，较旧 8 行 1309 px 高）合理。
8. 最终版逐张目检无缺字、无轴截断、无压字/出框；所有数值与 `fig_data_summary.json` 及总表一致。

## 6. 正文引用时的口径红线（给第 3–6 章 / 摘要 / 答辩）

- **先确认版本**：本目录所有数为“基础修复后（24 点 p_c、logit ±8、DDPG os5 重训）”；旧图/旧正文的 3.7086/3.6172/2.510/2.6098/3.4982 等（修复前 13 点 p_c + clip3）不可再用。旧 `zhao_hybrid_ddpg_los`（非 los2/os5）也不再引用。
- **误差棒**：解析线 = 4 seed std；**DDPG 系 6 行（os5/os2 的 DDPG-24k、DDPG+闭式a、DDPG-A）= 4 ckpt std**（os5 42.95/30.37/19.16e6；os2 9.96/6.30/7.15e6；学习曲线 ★ ±0.430e8）。**seed std（os5 14.82/9.36/1.70e6 等）只作脚注，不作误差棒**。Random/Even 无 seed std（bench 里的 `sum_c_std` 是 step std，不绘）。
- **无并列**：修复后 RSMA+ 在 p0/Pmax/B/noise 的 19/19 点均**严格**高于 NOMA（p0=0.05 W 最小 +7.9%）；**不要再写**“RSMA+/NOMA 在 p0=0.05 W、Pmax=2/4 W、B=5 MHz、noise=0.5× 并列（pc=1.00）”或“微错位防遮挡”——这些是修复前 13 点网格的旧现象，已消失。
- **各扫描单调性**：p0：5 线均不升（RSMA+ −21.7%、NOMA −9.6%、SDMA −28.7%、RSMA(0.2) −24.6%、NonSem 恒定）；Pmax：RSMA+ 与 NOMA 均单调升（+33.6%、+45.7%），其余三线基本不变（≤+0.31%）；B：5 线单调增（RSMA+ ×6.60、NOMA ×6.23、其余 ≈×7.99），逐倍频 1.826–1.9997×；噪声：5 线均单调降（RSMA+ −17.5%、NOMA −22.8%、其余 −0.11%~−0.19%）。
- **噪声图不得再写 artifact**：旧版“RSMA+ 0.5→1 略降、2/4 回升是 pc=1.00↔0.95 切换的非物理增益”**已失效**；现在 RSMA+ 随噪声 6.392→6.070→5.675→5.275e8 单调降，pc 在 24 点网格上由 0.999 平滑下移到 0.990–0.998，可正常写“加噪使所有策略下降/AT 几乎不变”。
- **学习曲线**：os5 评估 **4.168±0.430×10⁸**（ckpt std），= RSMA+ **68.7%**、NOMA **86.0%**；训练滚动末值 4.162±0.392（与评估不同口径，正文优先引评估值）；旧 os2 评估 2.510±0.100×10⁸（ckpt std），os5 比 os2 **+66.07%**（总表写 +66.0%）；旧版“67.7%/69.4%”作废。训练与评估 `c_min_ok` 均 1.000。
- **混合**：DDPG-A(os5) **5.4948±0.1916×10⁸**（ckpt std）= RSMA+ 90.5%、NOMA 113.3%；DDPG+闭式a(os5) 4.7494±0.3037、DDPG(os5) 4.1680±0.4295；DDPG-A(os2) 3.9898±0.0715 只作旧编码对照。**不要再写**修复前的 DDPG-A 3.4982e8 / 94.3% / +39.4% 或 +闭式a 2.6098 / 3.8e8 等数字。
- **p_c 故事**：24 点网格后 RSMA+ 最优 p_c 贴近 1 但**未取 1**（0.99–0.999；默认点 0.998×74 / 0.999×406）；Pmax≥2 W 才全取 0.999；B 或噪声增大时 p_c 下移。可写“p_c→1 的极限收益由 24 点网格捕捉”，不要写“选 pc=1.00 与 NOMA 端点”。
- **Zhao-Ref**：修后 6.2155×10⁷，低于 Non-semantic 7.0872×10⁷，仅主图虚线参照；不进入 10 条柱。

## 7. 复现

在 `code/` 目录、设置 UTF-8 后（Python：`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`）：

```powershell
$env:PYTHONIOENCODING='utf-8'
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_los.py
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_hybrid.py
# 只重画部分图（不覆盖 fig_data_summary.json）：
# ... scripts\zhao_plot_los.py --only fig_p0,fig_noise
```

- `zhao_plot_los.py` 全量运行依次核对 4 套扫描、24 点 p_c、DDPG 4 ckpt（os5 + 旧 os2 对照）、混合 os5/os2、Random/Even/Zhao-Ref，重写 6 张图（PNG+PDF）+ `fig_data_summary.json`；
- `zhao_plot_hybrid.py` 只读 os5/os2 混合与默认点解析值，重写 `fig_hybrid.png/.pdf`（6 条柱）；
- 不改 `results/`、不改其它脚本、不 commit。
