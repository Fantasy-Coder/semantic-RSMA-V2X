# V2X highway-LOS 主场景插图（`figs/los/`）—— 重校准后重画（第二十一批）+ 历史批次存档

> 生成日期：2026-12-19（第二十一批：**第二十批重校准定标点 p0=0.04 W、c_min=1×10⁷ bps 的数据重画全部论文插图**）。
> 绘图脚本：`scripts/zhao_plot_los.py`（图 5-1～5-5 + `fig_data_summary.json`）、`scripts/zhao_plot_hybrid.py`（图 5-6）、
> `scripts/zhao_plot_accuracy.py`（图 5-8，新增）；图 5-7 `fig_fair` 与附图 `fig_fig10` 保持第十五/十八批原样（数据未变，未重跑）。
> 未 commit；`fig_main_bar.png/.pdf` 为定标前批次遗留（备用图，正文不编号，其数据源 `zhao_los2_A` 已被重校准批次取代，引用时注意口径）。

## 0. 本批（重校准重画）文件清单与数据来源

| 文件（PNG + PDF） | 论文图号 | 内容 | 直接数据来源（`results/` 下） |
|---|---|---|---|
| `fig_p0.png/.pdf` | 图 5-1 | p0 扫描（5 点 0.01–0.05 W，线性 x，默认 0.04 W 竖虚线；五线均降；0.05 W 时 Alg.1 回落 336.4±51.7） | `zhao_v2x_recal/sweep_p0.csv` |
| `fig_pmax.png/.pdf` | 图 5-2 | Pmax 扫描（0.25–4 W，log2 x；**0.25 W 五线全部不可行**＝浅灰竖带；SDMA 0.5 W 不可行＝×；0.5 W 时 RSMA+ 265.3 反超 NOMA-B 240.2，1 W 起 NOMA-B 最高；2/4 W 两 RSMA 线重合 602.6/650.8） | `zhao_v2x_recal/sweep_pmax.csv` |
| `fig_bandwidth.png/.pdf` | 图 5-3 | 带宽 B 扫描（5–40 MHz，log2 x；NonSem 5 MHz 不可行＝×；逐倍频 ×1.84–×1.96 近线性） | `zhao_v2x_recal/sweep_bandwidth.csv` |
| `fig_noise.png/.pdf` | 图 5-4 | 噪声功率倍数扫描（0.5–4×，log2 x；五线单调下降；RSMA 两线各点差 ≤0.9%） | `zhao_v2x_recal/sweep_noise.csv` |
| `fig_learning.png/.pdf` | 图 5-5 | DDPG 重校准重训学习曲线（os5、`--p0 0.04 --cmin 1e7`；4 seed 细线 25-ep 滚动 + 4-seed 均值±std 阴影带；★ = 24k 训后评测 **425.2±9.4 Mbps（ckpt std）= RSMA(Alg.1) 482.5 的 88.1%**；主表参照 3 条水平线；训练期偶发 QoS 违约 0.77/1.31/0.01/0.01%） | `zhao_ddpg_recal_s{0..3}/train_curve.csv`；★ = `zhao_hybrid_recal/bench.csv` DDPG 行；参照线 = `zhao_v2x_recal/main_summary.csv` |
| `fig_hybrid.png/.pdf` | 图 5-6 | 混合策略 3 条柱（DDPG 425.2 → +闭式a 435.0 → DDPG-A 474.8 Mbps，+2.3%/+11.7%；误差棒 ±1 seed std，ckpt std 9.4/18.3/1.8 见注记）+ 主表参照 5 条虚/点线（NOMA-B 532.3 / RSMA+ 485.4 / Alg.1 482.5 / SDMA 202.0 / NonSem 148.4，右侧标注） | `zhao_hybrid_recal/bench.csv`；参照 = `zhao_v2x_recal/main_summary.csv` |
| `fig_fair.png/.pdf` | 图 5-7 | **保持第十五批原样**（W-opt/SCA 公平对照 + 低 SNR 探针，定标前批次；数据未变） | `zhao_beam_fair/`、`zhao_sca_K8_v2x/`（未动） |
| `fig_accuracy.png/.pdf` | **图 5-8（新增）** | 双面板：(a) DeepSC 实测 A(ρ)（3 档，词级 BLEU-1，SNR 0–20 dB 平均，误差棒 = 跨 SNR 范围）+ 幂律拟合 A(ρ)=0.5074·ρ^0.0605（R²=0.931）；右轴 = 信道符号维度 max(2,⌈16ρ⌉)（16/8/4）；(b) 逐用户 ρ 剖面：基线 A≡1 全贴 ρ_min=0.25 vs 实测 A 加权内点混合（3 个最弱 γ0 用户放松至 0.4）；Σc 404.4 → 198.1 Mbps（49.0%；假想 Zhang 型 317.1，78.4%） | `sem_deepsc/accuracy_curve.json`；`sem_rsma_fusion/fusion_results.json` |
| `fig_data_summary.json` | — | 5 张 `zhao_plot_los.py` 图的关键数字、派生量与核对结果 | 同上 |
| `fig_fig10.png/.pdf` | 附图 | 第十八批原样（Zhao 原设置 K=4/M=8 Fig.10 补做，非 5-x 编号） | `zhao_fig10/`（未动） |

**导出规格（实测）**：8 张 PNG 全部 **2155 px 宽、300 dpi**（`fig_p0/pmax/bandwidth/noise` = 2155×1087，`fig_learning` = 2155×1118，`fig_hybrid` = 2155×1165，`fig_fair` = 2155×1480，`fig_accuracy` = 2155×1345）；PDF 单页、页宽 517.4 pt ≈ 7.19 in（fair 355.4 pt、accuracy 323.0 pt、learning 268.4 pt、hybrid 279.8 pt、四张扫描 261.0 pt），嵌入字体子集（`pdf.fonttype=42`）。

## 0.1 统一口径与画法（本批）

- **场景/定标**：V2X highway-LOS，K=8、v=50 km/h、B=10 MHz、Pmax=1 W；**重校准定标 p0=0.04 W、c_min=1×10⁷ bps**（第二十批；4.1 节）。单位统一 **Mbps**（旧图为 ×10⁸ bps）。
- **解析 5 线**（新命名）：`PSCom-RSMA (Alg.1)`（主线，钢蓝实心三角 #3F7FAE）、`PSCom-RSMA+ (ref)`（坐标搜索上界参照，莓红**空心圆环** #B5475B——两线在 0.01–0.04 W 与 2/4 W 几乎重合时呈"圆环套三角"可分辨）、`PSCom-NOMA-B`（琥珀方 #D89B3C）、`PSCom-SDMA`（青绿菱 #16857C）、`Non-semantic-RSMA`（灰蓝虚线下三角 #7F919B）。DDPG 系深青蓝 #1F6F8B；DDPG+闭式a 中蓝 #5B8FBE；DDPG-A 绿 #2E8B57。
- **扫描协议**：4 评测 seed（2000–2003）× 1 episode × 30 步 = **120 步/点/方案**（少于主表 480 步，默认点数值与主表相差 ~3% 属协议差异，图内副标题已注明）；`mean_mbps` = 可行步均值；误差棒 = ±1 seed std（ddof=1，n=4）。**不可行点**：全不可行（Pmax 0.25 W 五线）画浅灰竖带＋旋转标注；个别线个别点（SDMA@0.5 W、NonSem@5 MHz）画同色 ×（注记框说明），线从首个可行点画起。
- **学习曲线（图 5-5）**：逐 seed 25-episode 尾部滚动（s0–s3 浅→深 4 档蓝细线）+ 4-seed 均值粗线 ±1 std 阴影带；★ = 24k 训后评测（bench.csv DDPG 行：4 ckpt × 480 步聚合，**±1 ckpt std 9.4**；seed std 5.8 另注）；水平线 = 主表参照（NOMA-B/RSMA+/Alg.1）。**`eval_quick.csv`（470.8/485.7/458.9/472.9）为旧定标口径、不用于本图**（5.6 节口径警示）。训练期 QoS 违约（0.77/1.31/0.01/0.01% 违约步）以左下脚注如实标注。
- **混合（图 5-6）**：3 条柱（升序）+ 主表 5 条参照虚/点线（右侧标注数值；RSMA+ 485.4 与 Alg.1 482.5 仅差 2.8 Mbps，标签上下错开）。误差棒 = ±1 seed std（与表 5-2 ± 列一致）；ckpt std（9.4/18.3/1.8）与 mean p_c≈0.993 在注记框。
- **精度感知（图 5-8）**：(a) 左轴词级 BLEU-1、右轴信道符号维度（k_v=16：ρ=1/0.5/0.25 → 16/8/4 维）；误差棒 = 5 个 SNR（0–20 dB）的最小–最大；(b) 基线全 0.25（贴边）vs 实测 A 加权 [0.25,0.4,0.25,0.4,0.25,0.25,0.25,0.4]（代表状态 0；融合协议 20 点 p_c 网格 × 坐标搜索，24 状态）。
- **风格**：与旧图一致（Arial + Microsoft YaHei + DejaVu 回退、白底浅灰 y 向网格、去上/右边框、300 dpi、7.2 in 宽 → PNG 2155 px、PDF fonttype 42）。为保证各图宽度一致，脚本先以 `fig.dpi=300` 完成布局再导出（`save()` 内 `fig.canvas.draw()`）。
- **自检（本批，替代 read_image 目检）**：本批生成会话的模型不支持图像输入（`read_image` 不可用），改用程序化等价检查（`fig_check.py`，渲染器 extents）：(i) 缺字——“Glyph … missing” 升级为异常，全量运行 exit 0；(ii) 出界——所有文本 artist 完整落在 figure bbox 内（容差 1.5 px）；(iii) 压字——任意两文本交集 >6% 小者面积即报；(iv) 遮挡——注记框（带 bbox 的文本）与框 x 范围内的数据线/误差棒/阴影带逐段求交。最终 7 张重绘图全部 0 出界 / 0 压字 / 0 遮挡（含对 0.25 W 灰带、× 标记、默认竖虚线、右轴刻度的核对）。**人工目检仍建议在支持图像的会话中补做一次**。

## 0.2 每图要点（数值均来自 CSV；单位 Mbps）

- **图 5-1 p0**：五线均降（NOMA-B −25.5%、RSMA+ −26.4%、Alg.1 −42.5%、SDMA −34.5%、NonSem −4.2%）；NOMA-B 5/5 点最高；Alg.1 与 RSMA+ 在 0.01–0.04 W 相差 ≤0.8%，0.05 W 时 Alg.1 回落至 336.4±51.7（RSMA+ 431.1）。
- **图 5-2 Pmax**：0.25 W 五线全不可行（120/120 步）；SDMA 0.5 W 不可行；0.5→4 W：NOMA-B +214%、RSMA+ +145%、Alg.1 +297%；0.5 W RSMA+ 265.3 > NOMA-B 240.2，1 W 起 NOMA-B 最高；2/4 W 时 Alg.1 = RSMA+（602.6/650.8）。
- **图 5-3 B**：五线近线性（逐倍 ×1.84–×1.96）；NOMA-B 283.2→2065.7（×7.29）；Alg.1 ×6.81 / RSMA+ ×6.77 / SDMA ×7.20；NonSem 5 MHz 不可行。
- **图 5-4 噪声**：五线单调降（NOMA-B −21.1%、RSMA+ −23.4%、Alg.1 −23.8%、SDMA −10.1%、NonSem −19.2%）；NOMA-B 4/4 点最高；RSMA 两线差 ≤0.9%。
- **图 5-5 学习**：4 seed 末 100 ep 均值 434.9/421.1/411.4/430.8（4-seed 均值 424.5）；★ 24k 评测 425.2±9.4（ckpt std；4 ckpt 430.0/430.8/411.2/428.9）= Alg.1 482.5 的 88.1%、NOMA-B 532.3 的 79.9%；训练期 QoS 违约步 0.77/1.31/0.01/0.01%，评测 c_min_ok=1.000。
- **图 5-6 混合**：DDPG 425.2±5.8 → +闭式a 435.0±10.4（+2.3%）→ DDPG-A 474.8±7.2（+11.7%）= Alg.1 的 98.4%、NOMA-B 的 89.2%；ckpt std 9.4/18.3/1.8（DDPG-A 最小：解析层抹平 ckpt 间 ρ/a 差异）。
- **图 5-8 精度**：A(1.0)=0.504、A(0.5)=0.493、A(0.25)=0.463（4 倍压缩仅 −8.2%；0 dB 时 −15.4%、20 dB 时 −6.3%）；拟合 R²=0.931、RMSE=0.0045；基线（A≡1）404.4 → 实测加权 198.1 Mbps（49.0%）、假想 Zhang 型 317.1（78.4%）；贴下界 66.7%→56.8%（均值 ρ 0.309→0.326）。

## 0.3 复现（在 code/ 目录，`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`）

```powershell
$env:PYTHONIOENCODING='utf-8'
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_los.py        # 图 5-1..5-5 + fig_data_summary.json
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_hybrid.py       # 图 5-6
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_accuracy.py    # 图 5-8
# 部分重画：... scripts\zhao_plot_los.py --only fig_p0,fig_noise
# 图 5-7 fig_fair / 附图 fig_fig10：脚本未改，文件保持原样（zhao_plot_fair.py / zhao_plot_fig10.py 仍可复现）
```

三个脚本均逐项断言数据锚点（扫描默认点四处一致、主表 482.5/485.4/532.3/202.0/148.4/74.4、混合 425.2/435.0/474.8 及两种 std、学习曲线末 100 ep 均值与违约步占比、A(ρ) 三点与拟合参数、fusion 基线/加权/假想三值），防误读旧 tag；只写 `figs/los/`，不改 `results/`，不 commit。

---

# 以下为定标前批次（第十三～十八批）的历史记录（口径：p0=0.005 W、c_min=2×10⁵ bps；旧五线命名 RSMA+/NOMA/RSMA(0.2)/SDMA/NonSem；单位 ×10⁸ bps；**与上表 5-1～5-8 重校准口径不可横向比较**）

> 原 README（第十三批基础复核修复后重画 + 第十五批 fig_fair + 第十八批 fig_fig10）——保留作历史存档与图 5-7/fig_fig10 的口径说明。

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
| `fig_fair.png/.pdf` | 图 5-7 | 双面板：（a）V2X-LOS 不同口径四方案 Σc 分组柱（标量 MRT/真-h MRT-realized/W-opt/SCA，480 步；NOMA-SCA 斜纹 †best-MRT，RSMA(0.2) SCA 留 —）；（b）低 SNR 探针 5 线 Σc vs 噪声倍数（10/30/100/300×，log x） | `zhao_beam_fair/summary.csv`、`prep_info.json`、`scheme_compare.csv`；`zhao_sca_K8_v2x/summary_v2x.csv`；低 SNR 探针表 = `docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md` §2（脚本硬编码，5 线 × 4 点） |
| `fig_fig10.png/.pdf` | 附图（Zhao Fig.10 补做；**非 V2X-LOS 5-x**） | 双面板：（a）Zhao 原设置（K=4、M=8）下 7 个 p0 的 Σc vs 计算功率占比（固定份额扫描；★=p0=.10/.20 峰值）；（b）p0=.05、seed2000/ep0 单信道 ρ_k 阶梯（f 断点 0.70/0.40/0.25 与角点占比 21.5/26.0/30.5%） | `zhao_fig10/fig10_share_scan.csv`、`fig10_share_scan_per_channel.csv`、`fig10_corner_slopes.csv` |
| `fig_main_bar.png/.pdf` | 备用（正文不编号） | 主结果 10 条线横向条形（按 Σc 降序；精度 + 误差棒；Zhao-Ref 仅竖虚线参照） | `zhao_los2_A/sweep_p0_summary.csv` 默认点；`zhao_hybrid_ddpg_los_os5/bench.csv`；`zhao_bench_los2_repair/bench.csv` |
| `fig_data_summary.json` | — | 6 张 `zhao_plot_los.py` 图的关键数字、p_c 计数、全部断言/核对结果；`checks.hybrid_os5` / `hybrid_os2` 另收录混合图数据（供复核，不单独出图） | 同上 |
| `README.md` | — | 本文件 | — |

**导出规格（实测）**：8 张 PNG 均为 **300 dpi、宽 2155 px（7.18 in）**；`fig_p0/pmax/bandwidth/noise` = 2155×1087，`fig_learning` = 2155×1088，`fig_hybrid` = 2155×1150，`fig_fair` = 2155×1480，`fig_main_bar` = 2155×1510。8 个 PDF 均单页、页宽 **517.4 pt ≈ 7.19 in**（高：4 扫描 261.0 pt、learning 261.2 pt、hybrid 276.2 pt、**fair 355.4 pt**、main_bar 362.6 pt），嵌入 **Arial / Arial-BoldMT / Microsoft YaHei / Microsoft YaHei Bold** 4 个字体子集（`pdf.fonttype=42`）。`fig_fair` 由独立脚本 `zhao_plot_fair.py` 生成并自检，不写入 `fig_data_summary.json`。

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
- **`fig_fair` 专用口径（图 5-7，2026-12-19 上午增补）**：
  - **(a) 分组柱**：**标量 MRT（主表口径）** 取 `zhao_beam_fair/prep_info.json` 的 `published_env_mean_bps`（= `zhao_los2_A` 默认点 env 执行值 606.98/248.30/208.39/484.77；不是 `summary.csv` 的直接标量式 607.59/248.55/208.60/487.75，两者差 ≤0.62%）；**真-h MRT-realized** 取 `summary.csv` 的 `mrt_realized_mean_mbps`；**W-opt（4×300，torch）** 取 `wopt_mean_mbps`；**SCA（式(43)/Alg.2，cvxpy，单起点 30 轮）** 取 `zhao_sca_K8_v2x/summary_v2x.csv` 的 `sca_mean_mbps`。
  - **(a) SCA 误差棒（2026-12-19 lead 定稿：统一 ddof=1）**：直接取 `summary_v2x.csv` 的 `sca_std_mbps` 列（**480 步样本 std，ddof=1，n=480**）= RSMA **170.46**、SDMA **115.01**、NOMA **30.30** Mbps（原值 170.4637/115.0139/30.2982；脚本断言到两位小数）。该 std 由 480 步逐点值（4 评测 seed × 4 ep × 30 step）计算，**不是** 4 个 seed 均值之间的 std（后者为 9.90/9.55/6.69，供辨析）；与主表解析线的 4 seed std 均为 ddof=1 口径，但样本单元不同，正文引用时写清“480 步样本 std（ddof=1）”。文档第十四批 §5 / 第十五批 §1 的 170.29/114.89/30.27 是总体 std（ddof=0，= ddof1×sqrt(479/480)），本图不再使用，仅保留对照。仅 SCA 柱有误差棒（任务设计；其余口径只画均值柱）。
  - **(a) NOMA-SCA = best-MRT 退化**：V2X-LOS 下 NOMA 的 (43) 首解 480 步全部失败（`sca_mean_n_iter=0`、`sca_converged_rate=0`；`feasible/cmin_ok=1` 仅指退化 MRT 解可行）；421.04 是 4 个 MRT 初值中的 best-feasible，不是 SCA 解。图中 NOMA 的 SCA 柱用浅紫斜纹 + 柱顶数值 `421.04†` + 上方 `†best-MRT`；`†` 脚注说明。**RSMA(0.2) 与 RSMA+ 的 ρ 全 480 步均为 0.25**（`rho_rsmaplus == rho_rsma02 == {"0.25": 3840}`），固定 ρ 下是同一子问题，SCA 只跑了 RSMA 一列，图中 RSMA(0.2) 的 SCA 位置留空并标 “—”（不重复画同一 SCA 值）。
  - **(b) 低 SNR 探针**：`docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md` §2 表（**硬编码**；文档 ×10⁸ bps ×100 → Mbps；10/30/100/300×；K=8；2 seed×2 ep = 120 步/点；repair 开；**文档未给 std/误差棒，图不画误差棒**）。脚本把 5 条线 × 4 点与文档 3 位小数表逐点核对（容差 5×10⁻⁴ e8），并断言 RSMA+ 全程最高、100× NOMA 略高于 SDMA 但低于 RSMA(0.2)、300× 排序 RSMA+ > RSMA(0.2) > SDMA > NOMA > NonSem。
  - **(a) 的“口径色”与 (b) 的“方案语义色”分开**：面板 (a) 四根柱依次为 浅灰蓝（标量 MRT）/钢蓝（真-h）/深青（W-opt）/紫（SCA）；面板 (b) 沿用本目录 RSMA+ 莓红、NOMA 琥珀、RSMA(0.2) 钢蓝、SDMA 青绿、NonSem 灰蓝虚线。面板 (a) 的 x 轴写方案名（PSCom-*），面板 (b) 的图例写完整方案名；两面板不共用同一颜色编码。
- **风格**：Arial（拉丁/数字）+ Microsoft YaHei（中文）+ DejaVu Sans（Σ、⁸、→ 等回退）；白底、浅灰 y 向网格（条形图为 x 向）、去上/右边框、300 dpi、PDF `fonttype=42`；脚本把 `Glyph ... missing` 警告升级为异常，全量运行无缺字。

## 4. 每图要点（数值均来自 CSV；单位 ×10⁸ bps；图 5-7 除外：为 Mbps，含第十五批文档低 SNR 硬编码表）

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

### 图 5-7 `fig_fair.png` — 波束 W 优化 / SCA 公平对照与低 SNR 探针（双面板）

- **数据**：面板 (a) `zhao_beam_fair/{summary.csv, prep_info.json, scheme_compare.csv}` + `zhao_sca_K8_v2x/summary_v2x.csv`（V2X-LOS，480 步 = 4 评测 seed × 4 ep × 30，K=8，v=50 km/h）；面板 (b) `docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md` §2 低 SNR 探针表（硬编码，10/30/100/300×，K=8，2 seed×2 ep=120 步/点，repair 开）。布局：横向双面板（左宽右窄，`width_ratios=[1.23, 1.0]`），图幅 7.2×4.95 in → 2155×1480 px @300 dpi；图内标题一行 + 面板标题 + 底部两行脚注。
- **面板 (a)：四方案 × 四口径 Σc（Mbps）**（SCA 误差棒 = ±1 **480 步样本 std，ddof=1**；“—”= 未单列）：

| 方案 | 标量 MRT（主表口径） | 真-h MRT-realized | W-opt（4×300，torch） | SCA（Alg.2，cvxpy，单起点 30 轮） |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 606.98 | 493.07 | 1724.58 | 1750.21 ± 170.46 |
| PSCom-RSMA(0.2) | 248.30 | 228.35 | 1735.94 | — |
| PSCom-SDMA | 208.39 | 223.46 | 1430.24 | 1526.53 ± 115.01 |
| PSCom-NOMA | 484.77 | 410.33 | 469.74 | 421.04 ± 30.30（†best-MRT） |

- **面板 (a) 要点**：主表标量口径 RSMA+ > NOMA > RSMA(0.2) > SDMA（606.98 > 484.77 > 248.30 > 208.39；RSMA+ 对 SDMA +191.3%、对 NOMA +25.21%）；真-h MRT-realized 下 RSMA+ 493.07 > NOMA 410.33 > RSMA(0.2) 228.35 ≈ SDMA 223.46；W-opt 下 **RSMA(0.2) 1735.94 与 RSMA+ 1724.58 几乎并列（+0.66%，同 ρ=0.25 的同一子问题，差为 Adam 局部最优噪声）**，SDMA 1430.24 次之，NOMA 469.74 最低；W-opt 口径 RSMA+/SDMA = **1.2058×（+20.58%）**、RSMA+/NOMA = **3.6713×（+267.13%）**（`scheme_compare.csv`，脚本与均值比互相核对）。SCA 下 RSMA+ 1750.21 > SDMA 1526.53（1.1465×，+14.65%）>> NOMA 421.04（†best-MRT 退化）。SCA 均值与 W-opt 接近：RSMA+ +1.49%、SDMA +6.73%，但 RSMA-SCA 仅 13.8% 收敛（415/480 达 30 轮上限）、SDMA 91.7%，是**单起点 30 轮首测/下界，不是全局最优**；NOMA-SCA 的 421.04 低于其 W-opt 469.74（−10.37%），不得当 SCA 结果引用。
- **面板 (b)：低 SNR 探针 Σc（Mbps）**（硬编码自文档表；文档以 ×10⁸ bps 给 3 位小数，脚本按 ×100 换算并核对）：

| 噪声倍数 | RSMA+ | NOMA | RSMA(0.2) | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 10× | 461.0 | 335.9 | 247.0 | 207.7 | 70.45 |
| 30× | 397.2 | 272.9 | 244.3 | 206.2 | 69.56 |
| 100× | 325.6 | 204.6 | 235.6 | 201.3 | 66.68 |
| 300× | 257.9 | 144.5 | 215.7 | 189.4 | 60.22 |

- **面板 (b) 要点**：5 线均随噪声倍数增大单调下降；**RSMA+ 4/4 点最高**，对 SDMA 倍数 2.22× → 1.93× → 1.62× → 1.36×（随噪声收窄，方向与 Zhao Fig.9 一致）；300× 时 RSMA+ 257.9 仍比 SDMA 189.4 高 36.2%、比 NOMA 144.5 高 78.5%（NOMA 的 1.78×）。NOMA 在 100× 时 204.6 仅略高于 SDMA 201.3、已低于 RSMA(0.2) 235.6；到 300× 跌至 **144.5 < SDMA 189.4 < RSMA(0.2) 215.7**，在五线中排第 4（仅高于 NonSem 60.22）。
- **图内标注**：(a) 图例横排 4 项（标量 MRT / 真-h MRT / W-opt / SCA），柱顶旋转数值（两位小数）+ SCA 误差棒；NOMA-SCA 斜纹柱 + `421.04†` + `†best-MRT`；RSMA(0.2) SCA 槽位 “—”。(b) 图例在右上，标题 “RSMA+ 全程最高”，5 条线；300× 端点数值 257.9/215.7/189.4/144.5/60.22；右下橙色注记框 + 箭头指向 NOMA 300× 点：“NOMA 100× 起低于 RSMA(0.2)，300× 为 144.5 < SDMA 189.4，跌至第 4”。底部脚注第一行为任务指定口径说明（标量 MRT=主表口径；真-h；W-opt=4×300；SCA=式(43)/Alg.2 单起点 30 轮；† 退化说明），第二行补充 RSMA(0.2) 同 ρ 未单列与 SCA 误差棒口径（480 步 = 4 seed×4 ep×30 样本 std，ddof=1）。
- **自检**：`zhao_plot_fair.py` 逐项断言（4 方案 × 4 口径两位小数锚点、`n=480`、K=8、v=50、ρ 统计、`scheme_compare` 比值、NOMA-SCA `n_iter=0/converged=0`、低 SNR 表与文档 3 位小数逐点一致、定性排序）；`Glyph ... missing` 升级为异常；全量运行无缺字。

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
- **`fig_fair` 自检**（`zhao_plot_fair.py`，独立于 `fig_data_summary.json`）：4 方案 × 4 口径逐项断言到两位小数（606.98/493.07/1724.58/1750.21 等）；`prep_info` 协议 K=8 / v=50 / 480=4×4×30；`rho_rsmaplus == rho_rsma02 == {"0.25": 3840}`；`scheme_compare.csv` 的 W-opt 比值 1.20579 / 3.67131 与均值比一致；NOMA-SCA `sca_mean_n_iter=0`、`sca_converged_rate=0`；SCA std 取 `sca_std_mbps` 原值（170.4637/115.0139/30.2982，ddof=1）并断言到 170.46/115.01/30.30；低 SNR 5 线 × 4 点与文档 e8 表逐点差 ≤5×10⁻⁴，且 300× 排序断言；运行 exit 0。

### 5.2 导出/字体核对（用 `pypdf` + Pillow 实测）

- 8 张 PNG 全部 300 dpi、宽 2155 px（尺寸见 §2；`fig_fair` = 2155×1480）。
- 8 个 PDF 全部单页、页宽 517.4 pt（`fig_fair` 页高 355.4 pt）；各 PDF 均嵌入 4 个字族子集：Arial、Arial-BoldMT、Microsoft YaHei、Microsoft YaHei Bold（`Embedded` 4/4；`fig_fair` 复核同为 4/4，`pypdf` 报 Type0 子集）。
- 全量运行在 `warnings.filterwarnings("error", message=".*Glyph.*")` 下 exit 0（无缺字）；`fig_data_summary.json` 成功重写（84 KB，6 张图 + checks）；`zhao_plot_fair.py` 独立运行 exit 0（缺字同样升级为异常）。

### 5.3 逐张 `read_image` 目检记录（最终版）

1. **fig_p0**：6 点 5 线完整；注记框在默认竖虚线右侧、NOMA 与 RSMA(0.2) 之间的空隙，右上不压 0.05 W 误差棒、下缘不碰 RSMA(0.2)；默认 p0 标签在顶部空白；y 轴上限 7.0 容纳 max 6.21。
2. **fig_pmax**：注记框在左上空白（y≈6.3–7.1），底边与 1 W 处 RSMA+ 误差棒上缘留 ~0.1 间隔，不压线；5 点 marker 全部可见，无旧版重合；GS 与轴刻度清晰。
3. **fig_bandwidth**：注记框在左上空白（曲线在该 x 范围 ≤8），40 MHz 点与误差棒未被遮挡（y 上限 24.0；max 21.44）；5 线分离清楚。
4. **fig_noise**：注记框置于 NOMA 与 RSMA(0.2) 之间的空白（y≈2.8–4.0），不压任何曲线；曲线全部单调下降，无旧版橙色 artifact 框；0.5×–4× 点、误差棒完整。
5. **fig_learning**：首版因标题第二行/图例过宽导致 PNG 宽 2284→2180 px，已精简第二行（`25 ep`、`os5 = out_scale=5 重训`）与图例文字，最终回到 2155 px；首版评估文字压在 os5 阴影带上，已移至 NOMA 基线以上、RSMA+ 以下的右上空白；★ 的 ckpt std 误差棒（3.74–4.60）可见；NOMA 标签放右侧避免与 1.5–3.5k 处越过 4.85 的 os5 曲线压字；旧 os2 灰虚线与图例完整。
6. **fig_hybrid**：首版 bar 的 errorbar 误把 (x,y) 参数对调（出现漂在右侧的离散误差棒），已修正为 `errorbar(x[i], vals[i], yerr=errs[i])`；修正后 6 条柱的 ckpt/seed 误差棒与数值标签均正确；浅绿斜纹旧 os2 柱与 5 条新柱可区分；右上注记框与 6.070 标签不重叠；标题第二行 2155 px 内。
7. **fig_main_bar**：首版标题第二行过长导致宽 2245 px，已精简为“横条 = 均值；误差棒：解析线 seed std，DDPG/混合 ckpt std；Random/Even 不绘”，恢复 2155 px；10 行标签（3 个 DDPG 系加粗着色）、数值、ckpt/seed 误差棒、Zhao-Ref 虚线、右下注记均不溢出；高度 1510 px（10 行，较旧 8 行 1309 px 高）合理。
8. **fig_fair**：双面板 2155×1480 px（300 dpi）。首版面板 (b) xlim=480 时 300× 端点标签（尤其 215.7）贴近右缘；已将 xlim 放宽到 520（端点数值仍紧随点右，留出右边距），PNG 宽仍 2155。目检：主标题一行 / 面板标题 / 两行脚注均完整不出界；面板 (a) 16 个旋转数值标签、3 个 SCA 误差棒（±170.46 / ±115.01 / ±30.30）、NOMA 斜纹柱 + `421.04†` + `†best-MRT`、RSMA(0.2) SCA 槽位 “—” 均清晰不压字；面板 (b) 5 线 / 300× 端点标签 / 右上图例（标题 “RSMA+ 全程最高”）/ 右下橙色注记框与箭头均不互相遮挡，注记框下缘不碰 NonSem、上缘不碰 NOMA 300× 点；两面板标题与 xlabel 不重叠。全量运行无 Glyph 警告。
9. 最终版逐张目检无缺字、无轴截断、无压字/出框；所有数值与 `fig_data_summary.json` 及总表一致。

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
- **`fig_fair`（图 5-7a，W-opt 公平口径）**：标量 MRT 主表口径用 **606.98/248.30/208.39/484.77**（`prep_info.published_env_mean_bps`，= `zhao_los2_A` env 执行值），不要与直接标量式 607.59/248.55/208.60/487.75 混用；W-opt 为 **1724.58/1735.94/1430.24/469.74**（RSMA(0.2) 略高于 RSMA+ +0.66%，同 ρ=0.25 的同一子问题）；W-opt 口径 RSMA+ 对 SDMA **1.2058×（+20.58%）**、对 NOMA **3.6713×（+267.13%）**；不要再把主表标量口径的 +191.3%/+25.21% 写成“算法本质优势”或“与 Zhao 排序一致”。
- **`fig_fair`（图 5-7a，SCA）是固定 ρ 的单起点 30 轮 (43) 首测，不是收敛值/全局最优，也不是 Alg.3 联合 ρ**：RSMA-SCA **1750.21±170.46**（仅 13.8% 收敛，415/480 达 30 轮上限）、SDMA-SCA **1526.53±115.01**（91.7% 收敛）、NOMA **421.04±30.30** 是 **†best-MRT 退化**（480 步首解全失败，`n_iter=0/converged=0`），不得写成“NOMA-SCA 结果”；RSMA(0.2) 与 RSMA+ 同 ρ=0.25，SCA 未单列（—）。SCA 与 W-opt 的预算/初值不同（SCA 单起点 30 轮；W-opt 4×300 多起点），不可用 SCA 均值替换 W-opt 值。
- **SCA 误差棒（图 5-7a）为 480 步样本 std（ddof=1，n=480）**：RSMA **170.46**、SDMA **115.01**、NOMA **30.30** Mbps，取 `summary_v2x.csv` 的 `sca_std_mbps`；文档第十四批 §5 / 第十五批 §1 的 170.29/114.89/30.27 是 ddof=0 总体 std，不可与图上/正文的 ddof=1 混写；该 std 的样本单元是 480 个 step 值，不是 4 个 seed 均值（后者 9.90/9.55/6.69）。
- **低 SNR 探针（图 5-7b）**：独立实验（噪声 10/30/100/300×，K=8，2 seed×2 ep=120 步/点，repair 开），不是 0.5–4× 主噪声扫描；文档未给 std，图无误差棒，不要套主表 4-seed 误差棒。可写“RSMA+ 4/4 点最高（300× 仍 257.9 Mbps）”“NOMA 300× 144.5 < SDMA 189.4，跌至第 4（仅高于 NonSem）”“100× 起 NOMA 已低于 RSMA(0.2)”；不要写“NOMA 全程第二”。RSMA+/SDMA 倍数 2.22×→1.93×→1.62×→1.36× 随噪声收窄。

## 6A. 增补：`fig_fig10` —— Zhao 原设置（K=4、M=8）Fig.10 补做（第十八批，2026-12-19）

- **口径**：与 V2X-LOS 主图无关。K=4、M=8、Pmax=1 W、B=10 MHz；16 条唯一静态信道（`zhao_orig_fixed/cache.npz` 的 4 seed×4 ep 去重）；标量 MRT、私有流等功率、**无 W 优化/SCA**；p0 ∈ {0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20} W；`f(ρ)`、ρ_min=0.25、c_min=2e5 均为本文设定（f 断点 `f(1)=1, f(.7)=1.3, f(.4)=2.2, f(.25)=3.1`）。
- **扫描定义（关键）**：给定 (p0, s)，**`p_comp≤s·Pmax` 且 `P_tx≤(1−s)·Pmax`**，在 ρ∈[ρ_min,1]^K、c_min 下最大化 Σc；最优点两约束取等 ⇒ `share_actual=s`（295/295 点，差 ≤2.0e−11）。**不是只给 p_comp 加 cap**：那种读法的扫描 = 本曲线的前缀最大值（先升后平），不会出现原文的「高占比急降」；「固定份额」是能对照原文的读法（原文未写扫描方法，见第十八批报告 §1.2）。
- **算法**：给定 p_c → 枚举 {ρ∈[ρ_min,1]^4 : p0Σf≤sPmax} 的顶点（4⁴+4·4³ ≤512 候选；f 凸、Σc(ρ) 凸 ⇒ 顶点即全局最优；c_min 不紧，`a_lo≡0`，min c_k=4.66e5）；p_c = 绝对/相对 1% 网格 ∪ RSMA+ 24 点 + 两轮局部细化。**ρ 为给定 p_c 的预算受限全局最优；整体为次优**（p_c 离散、等功率私有流、无 W/SCA/Alg.3）。
- **验证**：与 cache RSMA+ 同点（p0=.005、s=6.2%）：cache 5.080174e8 vs 本扫描 **5.085153e8**（+0.098%，**16/16 信道 ≥ cache**）；随机可行 ρ 采样 3 点均低于顶点枚举 2.8–5.6%；295/295 点 c_min_ok=1.000。
- **数值要点**：7 条 p0 曲线、295 点。`p0=.10`：40% 12.03→**64.0% 峰值 34.46×10⁷**→99.5% 15.98×10⁷（较峰 **−53.6%**）；`p0=.20`：80% 10.29→**89.0% 峰值 12.30×10⁷**→99.5% 6.92×10⁷（**−43.8%**）。**`p0≤.05` 只到上升段**（可达占比上限 12.4·p0/Pmax：6.2%/12.4%/24.8%/62%；p0=.05 末端仍 +19.4×10⁷/份额）。**分段**：斜率在 f 角点下跳（p0=.05：21.5% −44.1%、26.0% −28.9%、30.5% **−91.1%**；p0=.10：61→64% **−96.7%**，82% 后 −21.5→−374.6×10⁷/份额）；单信道 ρ 阶梯 1→.7→.4→.25（一次压一个用户）。**严格凹不成立（段内凸+断点下跳）；V8 判 PARTIAL，不能写 PASS/复现成功。**
- **文件**：`figs/los/fig_fig10.png/.pdf`（2155×1019 px，300 dpi，双面板）；数据 `results/zhao_fig10/`（`fig10_share_scan.csv` 295 行、`fig10_share_scan_per_channel.csv` 4720 行、`fig10_corner_slopes.csv` 138 行、`summary.json`、`summary.md`）；脚本 `scripts/zhao_fig10.py`（扫描）、`scripts/zhao_plot_fig10.py`（图）；报告 `docs/结果-Zhao-第十八批-Fig10计算功率占比扫描.md`。
- **图读法**：(a) 7 条 p0 曲线，x=占比（%），y=Σc（×10⁸ bps），★=p0=.10（64%，3.45×10⁸）与 p0=.20（89%，1.23×10⁸）；(b) p0=.05、seed 2000/ep 0 的 ρ_k 阶梯；水平虚线=断点 0.70/0.40/0.25，竖点线=角点占比 21.5%/26.0%/30.5%。

## 7. 复现

在 `code/` 目录、设置 UTF-8 后（Python：`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`）：

```powershell
$env:PYTHONIOENCODING='utf-8'
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_los.py
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_hybrid.py
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_fair.py
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_fig10.py        # Fig.10 补做扫描（第十八批，295 点，约 28 s）
E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_plot_fig10.py   # 重画 figs/los/fig_fig10.png/.pdf
# 只重画部分图（不覆盖 fig_data_summary.json）：
# ... scripts\zhao_plot_los.py --only fig_p0,fig_noise
```

- `zhao_plot_los.py` 全量运行依次核对 4 套扫描、24 点 p_c、DDPG 4 ckpt（os5 + 旧 os2 对照）、混合 os5/os2、Random/Even/Zhao-Ref，重写 6 张图（PNG+PDF）+ `fig_data_summary.json`；
- `zhao_plot_hybrid.py` 只读 os5/os2 混合与默认点解析值，重写 `fig_hybrid.png/.pdf`（6 条柱）；
- `zhao_plot_fair.py` 只读 `zhao_beam_fair/`、`zhao_sca_K8_v2x/` 与第十五批文档低 SNR 表（硬编码），逐项断言后重写 `fig_fair.png/.pdf`（双面板，2155×1480）；不写 `fig_data_summary.json`；
- 不改 `results/`、不改其它脚本、不 commit。
