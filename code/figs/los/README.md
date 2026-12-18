# V2X highway-LOS 主场景定稿插图（`figs/los/`）

> 生成日期：2026-12-18。绘图脚本：`scripts/zhao_plot_los.py`（本轮新建；只读 `results/` 下真实 CSV；未改其它脚本；未 commit）。
> 图号对应：`fig_p0` = 图 5-1、`fig_pmax` = 图 5-2、`fig_bandwidth` = 图 5-3、`fig_noise` = 图 5-4、`fig_learning` = 图 5-5；`fig_main_bar` 为可选主结果图（表 5-1 附近）。

## 1. 文件清单

| 文件 | 对应 | 内容 | 直接数据来源（`results/` 下） |
|---|---|---|---|
| `fig_p0.png/.pdf` | 图 5-1 | p0 扫描（6 点，0.001–0.05 W，对数 x，默认 0.005 W 竖虚线） | `zhao_los_A/sweep_p0.csv`、`sweep_p0_summary.csv`、`sweep_p0_per_seed.csv`、`rsmaplus_pc_choice.csv` |
| `fig_pmax.png/.pdf` | 图 5-2 | Pmax 扫描（0.25/0.5/1/2/4 W，对数 x；1 W = 30 dBm） | `zhao_los_A/sweep_pmax.csv`、`sweep_pmax_summary.csv`、`sweep_pmax_per_seed.csv`、`rsmaplus_pc_choice.csv` |
| `fig_bandwidth.png/.pdf` | 图 5-3 | 带宽 B 扫描（5/10/20/40 MHz，对数 x） | `zhao_los_B/sweep_bandwidth.csv`、`sweep_bandwidth_summary.csv`、`sweep_bandwidth_per_seed.csv`、`rsmaplus_pc_choice.csv` |
| `fig_noise.png/.pdf` | 图 5-4 | 噪声功率倍数扫描（0.5/1/2/4×，对数 x；含 pc 切换注记） | `zhao_los_B/sweep_noise.csv`、`sweep_noise_summary.csv`、`sweep_noise_per_seed.csv`、`rsmaplus_pc_choice.csv`、`diag_noise_rsmaplus_seed2000_step0.txt`（仅辅助解读） |
| `fig_learning.png/.pdf` | 图 5-5 | DDPG-24k 学习曲线（4 seed 均值 ± std 阴影带；单面板 Σc；12k/24k；RSMA+/NOMA 基线；★=24k 评估） | `zhao_ddpg_los_s{0..3}/train_curve.csv`、`eval_quick.csv`；`los10_summary/main_table.csv`、`ddpg_per_seed.csv` |
| `fig_main_bar.png/.pdf` | 可选（表 5-1 附近） | 主表 8 条线横向条形（按 Σc 降序，数值 + seed std 误差棒；Zhao-Ref 仅竖虚线参照） | `los10_summary/main_table.csv`、`ddpg_per_seed.csv`、`zhao_bench_los_repair/bench.csv`、`zhao_los_A/sweep_p0_summary.csv` |
| `fig_data_summary.json` | — | 成图关键数字、pc 计数、自动核对结果（供正文/复核查数） | 同各图 |
| `README.md` | — | 本文件 | — |

全部图：**PNG 300 dpi + PDF 矢量**，双栏宽 7.2 in（PDF 页宽 517.4 pt ≈ 7.19 in；PNG 宽 2155 px）。
五张折线/学习曲线 PNG 为 **2155 × 1087 px**；`fig_main_bar.png` 为 **2155 × 1309 px**。PDF 单页、TrueType 子集嵌入（Arial、Arial-BoldMT、Microsoft YaHei、Microsoft YaHei Bold）。

## 2. 统一口径与画法

- **场景**：`configs/v2x_los.yaml`，V2X highway-LOS；K=8、M=4、v=50 km/h。默认 p0=0.005 W、Pmax=1 W、B=10 MHz、噪声 1×、NF=7 dB。全部 `repair_cmin=True`。
- **5 条解析线**（顺序与图例一致）：`PSCom-RSMA+`、`PSCom-NOMA`、`PSCom-RSMA(0.2)`、`PSCom-SDMA`、`Non-semantic-RSMA`。RSMA+ 在 13 点 pc 网格上取 Σc 最大；本批各点只选中 `pc=0.95` 与 `pc=1.00` 两档（`fallback_steps=0`、`mean_feasible_pc=13`）。
- **评测与误差棒**：每个扫描点 = 4 个评测 seed（2000–2003）× 4 episode × 30 step = **480 step/线/点**。误差棒 = **4 seed 标准差（ddof=1，n=4）**，数值取自 `sweep_*_summary.csv` 的 `sum_c_seed_std`；脚本再用 `sweep_*_per_seed.csv` 重算核对：std 逐位一致（最大差 0.0 bps），均值最大差 2.4×10⁻⁷ bps（浮点舍入）。**没有用 step std 冒充 seed std**。
- **DDPG-24k 误差棒**：4 个训练 seed 的 `eval_quick.csv`（每个 ckpt 4 eval seed × 4 episode × 30 step）先按 ckpt 取均值，再跨 4 ckpt 取均值 ± ddof=1 std；与 `los10_summary/main_table.csv`、`ddpg_per_seed.csv` 逐位一致：**2.5098×10⁸ ± 0.0996×10⁸ bps**。
- **约束**：4 张扫描图全部 5 线 × 各点、`main_table` 8 行、以及 4 seed × 800 条训练 episode 的 `c_min_ok` **全部 = 1.000**（约束全程松弛/满足）。因此学习曲线只画 Σc 单面板，不另画一条恒为 1.0 的平线（已在 suptitle 注明 `c_min_ok 全程 = 1.000`）。
- **防遮挡微错位**：原数据中 RSMA+ 与 NOMA 在若干点为精确并列（`pc=1.00` → NOMA 端点：p0=0.05 W；Pmax=2、4 W；B=5 MHz；noise=0.5×），在 0.001/0.002 W 也几乎重合。为避免 marker/误差棒互相盖住，这两条线的 x 仅作对称微错位：**RSMA+ ×0.972、NOMA ×1.028**（其它三线不动）；**y 与误差棒完全不变**。点仍紧邻真实刻度，图上 suptitle 与本节均已说明，属纯视觉处理。
- **配色**（4 张扫描图 + 学习曲线 + 主结果图一致）：RSMA+ 莓红 `#B5475B`（圆）、NOMA 琥珀 `#D89B3C`（方）、RSMA(0.2) 钢蓝 `#3F7FAE`（上三角）、SDMA 青绿 `#16857C`（菱）、Non-semantic 灰蓝 `#7F919B`（下三角 + 虚线）；DDPG-24k 深青蓝 `#1F6F8B`；主结果图 Random 紫 `#8C74B8`、Even 浅灰蓝 `#B3BEC7`。
- **风格**：Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、⁸、→ 等回退）；白底、浅灰 y 向网格（条形图为 x 向）、去上/右边框、300 dpi、PDF `fonttype=42`；脚本把 `Glyph ... missing` 警告升级为异常，成图无缺字。

## 3. 每图要点（数值均来自 CSV；单位 ×10⁸ bps）

### 图 5-1 `fig_p0.png` — p0 扫描（6 点）

- **数据**：`zhao_los_A/sweep_p0_summary.csv`（`sweep_p0.csv` 与 `per_seed` 已交叉核对）。x 为对数刻度：0.001、0.002、0.005（默认，竖虚线 + 标注“默认 p0=0.005 W”）、0.01、0.02、0.05 W；y 轴 0–4.9（×10⁸ bps）。
- **RSMA+ 均值 ± seed std**：4.3139±0.0967、4.3028±0.0954、3.7086±0.0482、3.7239±0.0762、3.6459±0.1582、3.2144±0.0812。
- **NOMA**：4.3121±0.0992、4.3000±0.0992、3.6172±0.0840、3.5890±0.0840、3.4128±0.0812、3.2144±0.0812。
- **其余**：RSMA(0.2) 2.1760→1.7486（−19.6%）；SDMA 1.8262→1.4273（−21.8%）；Non-semantic 全程 0.7087（相对极差 0.0%）。
- **要点**：p0 0.001→0.05 W，RSMA+ 与 NOMA 均下降约 **−25.5%**，整体随 p0 增大而下降；**Non-sem 恒定**；**RSMA+ 全程最高**（0.001/0.002 W 仅 +0.04%/+0.06%，几乎并列；0.005/0.01/0.02 W 为 +2.53%/+3.76%/+6.83%；**0.05 W 两者完全并列** 3.2144——RSMA+ 480/480 拍选 `pc=1.00`）。0.005→0.01 W 的 **+0.4% 小回弹在 seed std 内**（图注写“总体下降”）；p0 增大时 RSMA+ 的压缩功耗占比由 2.3% 升至 50.7%。
- **图内注**：`p0 增大 → Σc 总体下降；Non-sem 恒定；RSMA+ 最高` / `RSMA+ 0.001→0.05 W：−25.5%；0.05 W 与 NOMA 重合（全选 pc=1.00）`。

### 图 5-2 `fig_pmax.png` — 最大发射功率 Pmax 扫描（5 点）

- **数据**：`zhao_los_A/sweep_pmax_summary.csv`；x 为对数刻度 0.25、0.5、1、2、4 W（= 24、27、30、33、36 dBm；x 轴标注 **1 W = 30 dBm**）；y 轴 0–6.2。
- **RSMA+**：3.8941±0.0205、3.7679±0.0653、3.7086±0.0482、4.3014±0.0919、5.0093±0.0993。**NOMA**：2.8402±0.0811、3.2925±0.0840、3.6172±0.0840、4.3014±0.0919、5.0093±0.0993。
- **其余**：RSMA(0.2) 2.1703→2.1767；SDMA 1.8231→1.8266；Non-semantic 0.7076→0.7090（均 +0.2%~+0.3%，几乎不变）。
- **要点**：NOMA 随 Pmax **单调上升 +76.4%**；RSMA+ **非单调**（0.25→1 W 由 3.8941 降至 3.7086，−4.8%；1→4 W 再升至 5.0093，+35.1%）；**Pmax≥2 W 时 RSMA+ 480/480 拍选 `pc=1.00`，与 NOMA 逐位相等**（2 W、4 W 两线重合）；**0.25 W 时全选 `pc=0.95`**，RSMA+ 领先 NOMA **+37.1%**（全扫描最大领先）。
- **图内注**：`Pmax 增大：NOMA 单调上升；RSMA+ 在 1 W 后上升，2 W 起与 NOMA 重合（全选 pc=1.00）` / `0.25 W 时 RSMA+ 领先 NOMA +37.1%；RSMA(0.2)、SDMA、Non-sem 基本不变`。

### 图 5-3 `fig_bandwidth.png` — 带宽 B 扫描（4 点）

- **数据**：`zhao_los_B/sweep_bandwidth_summary.csv`；x 为对数刻度 5、10、20、40 MHz；y 轴 0–19.2。
- **RSMA+**：2.1367±0.0460、3.7086±0.0482、7.5017±0.1856、15.7488±0.0873；**NOMA**：2.1367±0.0460、3.6172±0.0840、6.6600±0.1681、11.7416±0.3245。
- **其余**：RSMA(0.2) 1.0882→8.6916；SDMA 0.9132→7.2980；Non-semantic 0.3545→2.8303。
- **要点**：5 线均随 B 单调增长，**近似线性**：所有策略的逐倍频比为 1.69–2.10×（SDMA/RSMA(0.2)/Non-sem 基本严格 ×2.0，RSMA+ 三段 ×1.74/×2.02/×2.10，NOMA ×1.69/×1.84/×1.76，整体亚线性）。**B=5 MHz 时 RSMA+ 全选 `pc=1.00`，与 NOMA 逐位相等**（2.1367）；**B 越大 RSMA+ 优势越大**：10 MHz +2.53%、20 MHz +12.6%、**40 MHz +34.1%**。
- **图内注**：`Σc 随 B 近似线性增长（B 翻倍 ≈ 1.7–2.1×）；RSMA+ 最高（5 MHz 与 NOMA 并列）` / `5 MHz 时 RSMA+ 全选 pc=1.00；40 MHz 时领先 NOMA +34.1%，优势随 B 扩大`。

### 图 5-4 `fig_noise.png` — 噪声功率倍数扫描（4 点；**必须保留的注记**）

- **数据**：`zhao_los_B/sweep_noise_summary.csv`；x 为对数刻度 0.5、1（默认）、2、4（× 标称噪声功率）；y 轴 0–5.5。
- **RSMA+**：3.9137±0.0841、3.7086±0.0482、3.7528±0.0853、3.9417±0.0133；**NOMA**：3.9137±0.0841、3.6172±0.0840、3.3207±0.0840、3.0243±0.0840。
- **其余**：RSMA(0.2) 2.1764→2.1729（−0.16%）；SDMA 1.8265→1.8245（−0.11%）；Non-semantic 0.7089→0.7076（−0.19%），均几乎持平。
- **要点/口径红线**：NOMA 随噪声**单调下降 −22.7%**；RSMA+ 非单调（0.5→1 略降 −5.2%，1→2 回升 +1.2%，2→4 再升 +5.0%；4× 比 1× 高 +6.3%，0.5↔4 的差在 seed std 内）。**这来自求解器在 `pc=1.00` 与 `0.95` 之间切换，不是加噪增益**：`rsmaplus_pc_choice.csv` 中 RSMA+ 选 `pc=0.95` 的拍数随 0.5→1→2→4 为 **0 → 68 → 257 → 480**（`pc=1.00` 为 480→412→223→0；0.5× 全选 `pc=1.00`，故与 NOMA 逐位并列 3.9137）。`diag_noise_rsmaplus_seed2000_step0.txt` 的补充诊断显示：**固定 `pc=0.95` 的实跑和仍随噪声单调下降**（seed 2000 step0：4.0033→3.9856→3.9513→3.8862），非单调来自求解器理想目标与执行编码的候选排序失配。正文必须按此写，不能写“噪声增大全部下降”或“RSMA+ 抗噪回升”。
- **图内注（原文）**：`注：RSMA+ 的 0.5→1 略降、2/4 回升，是求解器在 pc=1.00 与 0.95 之间切换的结果` / `（非物理增益；选 pc=0.95 的拍数 0→68→257→480）；NOMA 则随噪声单调下降。`（浅琥珀色框强调）。

### 图 5-5 `fig_learning.png` — DDPG-24k 学习曲线

- **数据**：`zhao_ddpg_los_s{0..3}/train_curve.csv`（每 seed 800 行 episode 级记录，step=30…24000，每 30 步一行；4 seed 同步）；`eval_quick.csv`（24k 评估）；RSMA+/NOMA 参考值来自 `los10_summary/main_table.csv`（与 p0=0.005 W 行逐位一致）。
- **画法**：逐 seed 先做尾部 **25 episode 滑动平均**（只用当前及之前数据），再跨 4 seed 取均值与 ddof=1 std 阴影带；y 轴 0.95–4.35（×10⁸ bps），x 轴 0–25.2×10³ 步。
- **曲线/评估**：训练滚动末值（24k）= **2.427±0.133×10⁸**；★ 24k 评估 = **2.510±0.100×10⁸**（4 ckpt × 4 eval seed × 4 episode；主表值 = `ddpg_per_seed.csv` 重算值 250980413.6078±9964219.3742）。**DDPG-24k 最终评估 2.510×10⁸ = PSCom-RSMA+（3.709×10⁸）的 67.7%、NOMA（3.617×10⁸）的 69.4%**，低于两条解析参照线；高于 RSMA(0.2) 2.176、SDMA 1.826、Random 1.368、Even 0.744、Non-semantic 0.709。
- **图内标注**：12k 与 24k 竖虚线（“12k”“24k”）；RSMA+ 3.709×10⁸（莓红虚线）、NOMA 3.617×10⁸（琥珀虚线）直接标注；★ 旁文字 `DDPG-24k 评估 2.510 ± 0.100×10⁸（PSCom-RSMA+ 的 67.7%；NOMA 的 69.4%）`；suptitle 注明 4 seed / 25 episode 滑动平均 / `c_min_ok 全程 = 1.000`。因为 4 seed × 800 条训练 episode 的 `c_min_ok` 全为 1.000，**不画第二面板**（避免一条无信息的平线）。
- 注：训练滚动末值（2.427）与 24k 评估（2.510）不是同一口径（训练 episode 滚动均值 vs 4 个独立评测 seed），图中分别用曲线末端与 ★ 明示；正文优先引用评估值 2.510×10⁸。

### 可选 `fig_main_bar.png` — 主结果横向条形（8 条线）

- **数据**：`los10_summary/main_table.csv`（8 行，按 `rank`/Σc 降序）。横轴 ×10⁸ bps，x 0–4.35；条形长度 = 4 seed 均值，右侧数值标签保留 3 位小数。
- **8 条线（数值 ×10⁸ bps；误差棒为 4 seed std）**：
  1. PSCom-RSMA+ **3.709 ± 0.048**（4.823×10⁶）
  2. PSCom-NOMA **3.617 ± 0.084**（8.405×10⁶）
  3. DDPG-24k **2.510 ± 0.100**（9.964×10⁶；4 训练 seed，主表 2.5098e8 ± 9.964e6）
  4. PSCom-RSMA(0.2) **2.176 ± 0.0002**
  5. PSCom-SDMA **1.826 ± 0.0001**
  6. Random **1.368**（无 seed std，不绘误差棒；`sum_c_step_std` 是 2.93×10⁷ 的逐 step std，**不是** seed std，未使用）
  7. Even **0.744**（无 seed std，不绘；step std 1.36×10⁴ 未使用）
  8. Non-semantic-RSMA **0.709 ± 0.0001**
- **误差棒来源**：前 5 条解析线的 seed std 来自 `zhao_los_A/sweep_p0_summary.csv` 的 p0=0.005 W 行（与主表/扫描默认点逐位一致）；DDPG 来自 `ddpg_per_seed.csv` 的 4 ckpt；Random/Even 来自 `zhao_bench_los_repair/bench.csv`，仅有 step std，故不绘误差棒（图中与 suptitle 均写明）。
- **Zhao-Ref 参照**：取 `zhao_bench_los_repair/bench.csv` 的 Zhao-Ref（Alg.1）**6.443×10⁷ bps（0.644×10⁸）**，仅以竖虚线 + suptitle/README 标注，**不占第 9 条柱**（主表 8 线之外；低于 Non-semantic 0.709×10⁸）。
- **其他注记**：DDPG-24k 行与数值加粗、深青蓝；右侧注 `= RSMA+ 的 67.7%`；右下注 `全部 8 条策略 c_min_ok = 1.000（约束全程满足）`；条色与扫描图一致，Random 紫、Even 浅灰蓝。

## 4. 自动核对与目检记录

`fig_data_summary.json` 的 `checks`（脚本运行时断言，全部通过）：

- **summary vs per_seed**：4 套扫描逐点重算 mean/std(ddof=1)：`max |std diff| = 0.0 bps`（4 套全部），`max |mean diff| ≤ 2.4×10⁻⁷ bps`（浮点舍入）；`sweep_*.csv` 与 summary 均值一致；`n_steps=480`、`n_seeds=4`、`c_min_ok=1.000`、per-seed 行 `n_steps=120`（4 episode × 30 step）。
- **默认点一致**：p0=0.005 W、Pmax=1 W、B=10 MHz、noise=1× 四处 5 条解析线逐位相同（最大差 <10⁻⁶ bps），并与 `main_table` 对应行一致。
- **DDPG 重算**：`ddpg_per_seed.csv` 4 值 = [2.36664e8, 2.57937e8, 2.51710e8, 2.57611e8] → mean 2.5098041361e8、std 9.9642193742e6，与 `main_table` 及 4 个 `eval_quick.csv` 一致；c_min_ok 全为 1.0。
- **主表**：8 行、rank 1–8、Σc 严格降序、全部 c_min_ok=1.000；Random/Even 与 bench 一致；Zhao-Ref=6.4431×10⁷。
- **pc 诊断**：`rsmaplus_pc_choice.csv` 各点计数合计 = 480、fallback=0；noise 的 `pc=0.95` 拍数 0→68→257→480；p0=0.05 W / Pmax=2、4 W / B=5 MHz / noise=0.5× 的 `pc=1.00`=480；Pmax=0.25 W 的 `pc=0.95`=480。
- **学习曲线**：4 seed × 800 episode，step 30…24000 每 30 步；全部 3200 个 `c_min_ok` = 1.000。
- **字体/导出**：`warnings.filterwarnings("error", message=".*Glyph.*")` 下全量运行 exit 0（无缺字）；PDF 单页、宽 517.4 pt；字体子集 Arial / Arial-BoldMT / Microsoft YaHei / Microsoft YaHei Bold 嵌入；6 张 PNG 最终尺寸符合预期（见 §1）。

**`read_image` 逐张目检与已修复问题**：

1. 初版 `fig_p0` 因 suptitle 第二行过长被 `bbox_inches="tight"` 撑到 **2368×1087 px**（超出 7.2 in 双栏宽）；删去副标题里与图内“默认 p0=0.005 W”重复的竖虚线说明后，恢复 **2155×1087**。宽度收缩后重新检查：注记框左缘仍在默认竖虚线右侧、不压线，上缘不碰 0.05 W 误差棒，下缘不碰 RSMA(0.2) 线。
2. 初版 `fig_main_bar` 因 suptitle 第二行过长被撑到 **2262×1309 px**；精简副标题（去掉重复的“（n=4）”与“参照”，竖虚线语义由副标题保留）后恢复 **2155×1309**；右下注记由“480 步/点”改为“约束全程满足”（避免与 DDPG-24k 聚合 1920 步的口径混淆）。
3. 学习曲线图例由“DDPG-24k 24k 评估（n=4）”改为“DDPG-24k 评估（24k，n=4）”，避免“24k”重复；其余标注逐项核对无压字/出框。
4. 自检脚本的 per-seed `n_steps` 断言初版误按 480 检查，实际 per-seed 行为 120（4 episode × 30 step，4 seed 合计 480）；已改为 `n_step // n_seed`，数据与图像数值不受影响。
5. 逐张目检最终版：4 张扫描图无缺字、无轴截断（y 上限均覆盖所有误差棒）；RSMA+/NOMA 在重合点经微错位后两者 marker 均可见；图内所有数值/百分比与 CSV 及 `fig_data_summary.json` 一致；图例 5 项完整、无压底；学习曲线阴影带、12k/24k、两条基线、★ 与文字均不重叠；主结果图 8 条柱、数值、误差棒、参照线、注记均不溢出。

## 5. 正文引用时的口径红线（给第 3–6 章）

- **默认点**：RSMA+ 3.7086e8 vs NOMA 3.6172e8，差 +2.53%；n=4 配对 t 检验 **p=0.236，不显著**（seed 2003 两者并列 3.7056e8，RSMA+ 在其余 3 seed 更高）。**不要仅凭默认点写“RSMA+ 显著领先 NOMA”**；Pmax=0.25/0.5 W 的领先（+37.1%/+14.4%）才大且稳定（文档：p=5.2×10⁻⁵/0.0057）。可写“RSMA+ 点估计最高、排序稳定；优势随 p0/B 增大、随 Pmax 减小而扩大”。默认点 RSMA+ 比 RSMA(0.2) 高 +70.4%、比 SDMA +103.1%、比 Non-semantic +423.3%（5.23×）。
- **“RSMA+ 最高”含并列点**：p0=0.05 W、Pmax=2/4 W、B=5 MHz、noise=0.5× 时 RSMA+ 与 NOMA **逐位相等**，原因是 RSMA+ 全部 480 拍选择 `pc=1.00`（NOMA 端点），不是两条线实现相同；p0=0.001/0.002 W、B=5 MHz 的并列/近似并列也应如实说明。**不要写“RSMA+ 在所有点严格高于 NOMA”**。
- **p0**：整体随 p0 增大而下降（−25.5%），但 0.005→0.01 W 有 +0.4% 微回弹（在 seed std 内），不要写成严格单调；Non-sem 恒定；p0 越大压缩功耗占比越高。
- **Pmax**：NOMA 单调上升 +76.4%；RSMA+ **非单调**（0.25→1 W −4.8%，1→4 W +35.1%），Pmax≥2 W 与 NOMA 重合；0.25 W 时 RSMA+ 领先 +37.1%。其余三线基本不变。
- **带宽**：5 线单调增、近似线性（逐倍频 1.69–2.10×），不是严格正比；RSMA+ 5→40 MHz ×7.37，NOMA ×5.50（明显亚线性）；B 越大 RSMA+ 相对 NOMA 优势越大（5 MHz 并列 → 40 MHz +34.1%）。
- **噪声**：只有 NOMA 明显单调下降（−22.7%）；RSMA+ 非单调 **是 pc 切换（1.00 ↔ 0.95）造成的求解器/编码效应，不是物理抗噪增益**（0.5→1 略降、2/4 回升；固定 pc=0.95 时仍单调下降）；RSMA(0.2)/SDMA/Non-sem 几乎不变（−0.11%~−0.19%）。**不能写“噪声增大所有策略下降”或“RSMA+ 抗噪性回升”**。
- **学习曲线**：DDPG-24k 最终评估 **2.510±0.100×10⁸**，是 RSMA+ 的 **67.7%**、NOMA 的 **69.4%**，即“明显高于 Random/Even/RSMA(0.2)/SDMA，但仍低于两条解析上限/参照”；不要写“接近或超过 RSMA+”；训练滚动末值 2.427 与评估值 2.510 口径不同，正文优先引用评估值。`c_min_ok` 全程 1.000（训练与评估）。
- **Random/Even**：主表/主结果图中无 seed std（只有 step std），故不绘误差棒；不要拿 step std 当 seed std 写上误差棒。
- **Zhao-Ref**：6.443×10⁷ 来自 `zhao_bench_los_repair/bench.csv`，低于 Non-semantic 7.087×10⁷；主图仅作参照竖虚线，不进入主表 8 条线。

## 6. 复现

在 `code/` 目录、设置 UTF-8 后：

```powershell
$env:PYTHONIOENCODING='utf-8'
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_los.py
# 只重画部分图（不覆盖 fig_data_summary.json）：
# ... scripts\zhao_plot_los.py --only fig_p0,fig_noise
```

全量运行会依次读取并核对 4 套扫描、pc 诊断、DDPG 4 个 ckpt 与主表，重写 6 张图（PNG+PDF）、`fig_data_summary.json`；不改 `results/`、不改其它脚本、不 commit。关键数字可在 `fig_data_summary.json` 中按 `figures.<fig>` 与 `checks` 查回。
