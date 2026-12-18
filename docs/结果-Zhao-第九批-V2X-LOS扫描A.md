# Zhao 口径第九批：V2X highway-LOS 的 p0 与 Pmax 扫描（A）

> 2026-12-18；**V2X highway-LOS 主场景**（`configs/v2x_los.yaml`）；结果在 `code/results/zhao_los_A/`；未 commit。
>
> **一句话结论**：默认点（p0=0.005 W、Pmax=1 W）5 条解析线 Σc 为 **PSCom-RSMA+ 3.7086×10⁸ > PSCom-NOMA 3.6172×10⁸ > PSCom-RSMA(0.2) 2.1759×10⁸ > PSCom-SDMA 1.8262×10⁸ > Non-semantic-RSMA 0.7087×10⁸ bps**，与题述期望（RSMA+ > NOMA > SDMA > NonSem，RSMA(0.2) 居中）一致；p0 6 点 + Pmax 5 点共 **11/11 点**保持同一排序，逐 seed 亦 44/44 成立（允许端点并列）。

## 0. 口径

- **场景** `configs/v2x_los.yaml`：3GPP TR 37.885 highway LOS（86.2 dB @100 m、α=1.67、shadow 3 dB、d∈[30,300] m）；K=8、M=4、B=10 MHz、NF=7 dB、v=50 km/h；默认 p0=0.005 W、Pmax=1 W。
- **评测**：seeds 2000–2003 × 4 episode × 30 step = **480 step/策略/点**；`repair_cmin=True`。
- **5 条解析线**：`PSCom-RSMA+`（13 点 pc 网格 `{0,0.05,0.10,…,0.95,1.0}` × `solve_coord` 取 Σc 最大，端点 pin 精确表示）、`PSCom-RSMA(0.2)`（旧 Ref+，固定 p_c_frac=0.2）、`PSCom-NOMA`、`PSCom-SDMA`、`Non-semantic-RSMA`。
- **关于“6 条线”**：按题设命令带 `--no-ddpg`，本轮**没有** DDPG-24k 线，两个主 CSV 实际是 **5 条解析线**（`sweep_p0.csv` 30 行 = 5 线 × 6 点；`sweep_pmax.csv` 25 行 = 5 线 × 5 点；每行均 `n_steps=480`）。脚本第 2 步日志的“6 条线”与 `manifest.json` 的 `policies` 是含 `DDPG-24k` 标签的固定文案，文件里没有第 6 条线的行。DDPG-24k 重训结果见《结果-Zhao-第十批-V2X-LOS-DDPG与主表.md》§3（默认点 2.5098×10⁸，主表取第 3 名）；与扫描 B 文档口径一致。
- **表注**：Σc 为 4 个 seed 的 episode 均值 ± seed std（ddof=1，n=4），单位 ×10⁸ bps；std 四舍五入为 `0.0000` 表示 <5×10⁻⁵×10⁸。
- **约束**：5 线 × 11 点共 55 行的 `c_min_ok=1.0000`、`n_steps=480`；p0 扫描 `power_mean=1.000 W`，Pmax 扫描 `power_mean` 等于当前 Pmax。LOS 下 c_min 约束全程松弛。

## 1. 默认点（p0=0.005 W、Pmax=1 W；两套扫描的默认行逐位相同）

| 排名 | 策略 | Σc（×10⁸ bps） | c_min_ok | reward | p_comp share |
|---:|---|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **3.7086 ± 0.0482** | 1.0000 | +3.9838 ± 0.0652 | 6.78% |
| 2 | PSCom-NOMA | 3.6172 ± 0.0840 | 1.0000 | +3.8610 ± 0.1126 | 5.99% |
| 3 | PSCom-RSMA(0.2) | 2.1759 ± 0.0002 | 1.0000 | +1.9241 ± 0.0001 | 11.55% |
| 4 | PSCom-SDMA | 1.8262 ± 0.0001 | 1.0000 | +1.4541 ± 0.0001 | 11.55% |
| 5 | Non-semantic-RSMA | 0.7087 ± 0.0001 | 1.0000 | −0.0476 ± 0.0000 | 0.00% |

- 默认点 RSMA+ 比 NOMA 高 **+2.53%**，比 RSMA(0.2) 高 +70.4%，比 SDMA 高 +103.1%，比 Non-semantic 高 +423.3%（5.23×）。NOMA 比 SDMA 高 +98.1%。
- **统计注记**：默认点 RSMA+ 与 NOMA 的差在均值上成立，但 n=4 配对 t 不显著（+9.14×10⁶ bps，t=1.48，p=0.236；seed 2003 两者并列 3.7056×10⁸，RSMA+ 在其余 3 个 seed 更高）。不要仅凭默认点这一行把 2.53% 的差写成显著领先；Pmax=0.25/0.5 W 时 RSMA+ 的领先才大且稳定显著（+37.1%/+14.4%，配对 p=5.2×10⁻⁵/0.0057）。

## 2. p0 扫描（Zhao Fig.6 口径）

`p0 ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05} W`，默认 0.005 W。**表 2-1 Σc（×10⁸ bps，mean ± seed std，n=4）**

| 策略 \ p0 (W) | 0.001 | 0.002 | 0.005（默认） | 0.01 | 0.02 | 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 4.3139 ± 0.0967 | 4.3028 ± 0.0954 | 3.7086 ± 0.0482 | 3.7239 ± 0.0762 | 3.6459 ± 0.1582 | 3.2144 ± 0.0812 |
| PSCom-RSMA(0.2) | 2.1760 ± 0.0001 | 2.1760 ± 0.0002 | 2.1759 ± 0.0002 | 2.1758 ± 0.0002 | 2.1753 ± 0.0003 | 1.7486 ± 0.0022 |
| PSCom-NOMA | 4.3121 ± 0.0992 | 4.3000 ± 0.0992 | 3.6172 ± 0.0840 | 3.5890 ± 0.0840 | 3.4128 ± 0.0812 | 3.2144 ± 0.0812 |
| PSCom-SDMA | 1.8262 ± 0.0001 | 1.8262 ± 0.0001 | 1.8262 ± 0.0001 | 1.8261 ± 0.0001 | 1.8258 ± 0.0001 | 1.4273 ± 0.0009 |
| Non-semantic-RSMA | 0.7087 ± 0.0001 | 0.7087 ± 0.0001 | 0.7087 ± 0.0001 | 0.7087 ± 0.0001 | 0.7087 ± 0.0001 | 0.7087 ± 0.0001 |

**趋势**：p0 从 0.001→0.05 W，RSMA+ 与 NOMA 的 Σc 均下降约 **−25.5%**，SDMA −21.8%、RSMA(0.2) −19.6%，Non-semantic 恒定（0.0%）；RSMA+ 在 0.005→0.01 W 有 +0.4% 的小幅回弹（在 seed 波动范围内），整体仍随 p0 增大而下降（RSMA+ 的压缩功耗占比由 2.3% 升至 50.7%）。RSMA+ 对 NOMA 的优势在 p0=0.001/0.002 仅 +0.04%/+0.06%（几乎并列），在 0.005 起为 +2.53%/+3.76%/+6.83%，到 p0=0.05 因两者 480/480 拍均选 `pc=1.00` 而完全并列（3.2144×10⁸）。**6/6 点满足 RSMA+ ≥ NOMA > RSMA(0.2) > SDMA > Non-semantic。**

## 3. Pmax 扫描（Zhao Fig.7 口径）

`Pmax ∈ {0.25, 0.5, 1, 2, 4} W`，默认 1 W（p0 固定 0.005 W）。**表 3-1 Σc（×10⁸ bps，mean ± seed std，n=4）**

| 策略 \ Pmax (W) | 0.25 | 0.5 | 1（默认） | 2 | 4 |
|---|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 3.8941 ± 0.0205 | 3.7679 ± 0.0653 | 3.7086 ± 0.0482 | 4.3014 ± 0.0919 | 5.0093 ± 0.0993 |
| PSCom-RSMA(0.2) | 2.1703 ± 0.0011 | 2.1746 ± 0.0004 | 2.1759 ± 0.0002 | 2.1764 ± 0.0001 | 2.1767 ± 0.0000 |
| PSCom-NOMA | 2.8402 ± 0.0811 | 3.2925 ± 0.0840 | 3.6172 ± 0.0840 | 4.3014 ± 0.0919 | 5.0093 ± 0.0993 |
| PSCom-SDMA | 1.8231 ± 0.0005 | 1.8254 ± 0.0002 | 1.8262 ± 0.0001 | 1.8265 ± 0.0000 | 1.8266 ± 0.0000 |
| Non-semantic-RSMA | 0.7076 ± 0.0003 | 0.7083 ± 0.0001 | 0.7087 ± 0.0001 | 0.7089 ± 0.0000 | 0.7090 ± 0.0000 |

**趋势**：Pmax 0.25→4 W 时，NOMA 单调上升 **2.8402→5.0093×10⁸（+76.4%）**；RSMA+ 非单调（0.25→1 W 由 3.8941 降至 3.7086，−4.8%；1→4 W 再升至 5.0093，+35.1%；总 +28.6%），SDMA、RSMA(0.2)、Non-semantic 几乎不变（+0.2%～+0.3%）。Pmax≥2 W 时 RSMA+ 480/480 拍选 `pc=1.00`，与 NOMA **逐位相等**；Pmax=0.25 W 时全部选 `pc=0.95`，RSMA+ 以 3.8941 vs 2.8402 领先 NOMA **+37.1%**（全扫描最大领先）。**5/5 点满足 RSMA+ ≥ NOMA > RSMA(0.2) > SDMA > Non-semantic。**

## 4. RSMA+ 的候选选择与并列来源

`rsmaplus_pc_choice.csv`：全部 11 点 `fallback_steps=0`、`mean_feasible_pc=13.0`（13 个候选每拍均可行）。11 点 × 480 拍 = 5280 拍中只选中两档：`pc=0.95` **1221 拍**、`pc=1.00` **4059 拍**（包括 `pc=0` 在 SDMA 端点在内的其余 11 档均为 0 拍）。

| 扫描 | 点 | pc=0.95 拍数 | pc=1.00 拍数 | 备注 |
|---|---:|---:|---:|---|
| p0 (W) | 0.001 | 37 | 443 | RSMA+ 仅 +0.04% |
| p0 (W) | 0.002 | 45 | 435 | +0.06% |
| p0 (W) | 0.005 | 68 | 412 | 默认点，+2.53% |
| p0 (W) | 0.01 | 99 | 381 | +3.76% |
| p0 (W) | 0.02 | 142 | 338 | +6.83% |
| p0 (W) | 0.05 | 0 | 480 | 与 NOMA 逐位相等 |
| Pmax (W) | 0.25 | 480 | 0 | 全选 0.95，+37.1% |
| Pmax (W) | 0.5 | 282 | 198 | +14.4% |
| Pmax (W) | 1 | 68 | 412 | 默认点，+2.53% |
| Pmax (W) | 2 | 0 | 480 | 与 NOMA 逐位相等 |
| Pmax (W) | 4 | 0 | 480 | 与 NOMA 逐位相等 |

可见“RSMA+ = NOMA”并非两线实现相同，而是 RSMA+ 在该点 480/480 拍都选中了 `pc=1.00`（NOMA 端点）；`pc=0`（SDMA 端点）在全部 11 点未被选中。Pmax 0.25→1 W 的回落与候选由全选 `0.95` 切到以 `1.00` 为主同步发生，1 W 以上随 Pmax 增至 5.0093×10⁸。

## 5. 数据来源、复现与对账

### 5.1 复现命令（`code/` 下，`$env:PYTHONIOENCODING='utf-8'`，Python 为 `envs/rsma_sem/python.exe`）

```powershell
python scripts/zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los_A --no-ddpg --no-anchor-check
python scripts/zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los_A --workers 8
```

- 第 1 步（串行 5 线）：p0 507.1 s、Pmax 302.9 s，exit 0；第 2 步（8 workers 并行重算 RSMA+ 并合并）：169.8 s，exit 0。
- 日志：`run_log_zhao.txt`（第 1 步控制台）、`run_log_rsmaplus_console.txt`（第 2 步控制台）、`run_log_rsmaplus.txt`（逐点 RSMA+ 摘要与 pc 计数）。
- 环境：`configs/v2x_los.yaml`（已提交的 V2X highway-LOS 主场景）；本次未改 `src/`、`scripts/`、`configs/`，未 commit。工作区中 `scripts/zhao_sweep_rsmaplus.py` 的未提交兼容改动（另一个代理新增 `--no-anchor-check`、按实际 13 点网格输出 pc 诊断等，见扫描 B 文档）不触及数值计算/评分/合并逻辑。

### 5.2 落盘文件（`code/results/zhao_los_A/`）

| 文件 | 内容 |
|---|---|
| `sweep_p0.csv` / `sweep_pmax.csv` | 主表：30 行（6 点 × 5 线）/ 25 行（5 点 × 5 线）；列 `param_value,policy,sum_c_mean,c_min_ok,reward,n_steps` |
| `sweep_p0_summary.csv` / `sweep_pmax_summary.csv` | 含 `sum_c_seed_std`、`reward_seed_std`、`power_mean`、`p_comp_share_mean`、`n_steps=480`、`n_seeds=4` 的汇总（本文两张扫描表的直接来源） |
| `sweep_p0_per_seed.csv` / `sweep_pmax_per_seed.csv` | 每 seed 明细（120 / 100 行，seed 2000–2003） |
| `sweep_p0_rsmaplus.csv` / `sweep_pmax_rsmaplus.csv` | 仅 RSMA+ 行（6 / 5 行） |
| `rsmaplus_pc_choice.csv` | 11 点 pc 计数、`fallback_steps`、`mean_feasible_pc`（§4 来源） |
| `fig10_realized_comp_share_from_p0.csv` | p0 各点 realized `p_comp` 占比（由 summary 生成） |
| `prior_5line_backup/` | 第 1 步 5 线原始落盘备份；**与合并后最终文件逐字节相同** |
| `manifest.json` / `anchor_check.json` / `run_log_*.txt` | 清单、锚点对账与运行日志 |

主要文件 SHA256（前 16 位）：`sweep_p0.csv 655ca6b420724ed8`、`sweep_p0_summary.csv 3edc918e7ef42cf1`、`sweep_pmax.csv 49175f5b49c04205`、`sweep_pmax_summary.csv ee2573b32059b789`、`rsmaplus_pc_choice.csv 1352e2a1704a25a6`。

### 5.3 对账与说明

- **两次独立计算一致**：第 1 步 `zhao_sweep_zhao.py` 已含 RSMA+ 线；第 2 步 `zhao_sweep_rsmaplus.py` 用 8 进程独立重算 11 点 RSMA+ 后合并。合并前后的 6 个主/明细文件 SHA256 全部相同（RSMA+ 11 点两次计算逐位一致），`prior_5line_backup/` 即等价于最终结果。
- **默认点跨扫描一致**：p0=0.005 行与 Pmax=1.0 行 5 条线的 `sum_c_mean`、`reward`、`c_min_ok`、seed std 等全部逐位相同（max_abs_diff=0.0）。
- **与第十批 / 扫描 B 对账**：本目录 p0=0.005 行与 `results/zhao_los_default_self/bench_default_summary.csv` 5 线全部字段 max_abs_diff=0.0；与 `results/zhao_los_B/sweep_bandwidth.csv` 的 B=10 行 `sum_c_mean` max_abs_diff=0.0；第十批文档引用的 `sweep_p0_summary.csv` SHA256（`3edc918e…`）与当前文件一致。
- **`anchor_check.json` 的 `status=FAIL` 可忽略**：脚本拿旧 `results/zhao_bench_K8_fixed_repair/bench.csv`（`default.yaml`，UMa-NLOS/旧口径）作锚点，其 `ref_sum_c_mean=8.5223×10⁷` 与 LOS 的 `PSCom-RSMA(0.2)=2.1759×10⁸` 相差 1.32×10⁸；这是换 config 的预期结果，不是本批数值错误。检查项中 RSMA+ 相对于旧锚点的 `pass=true`，且本批另有上款三重对账。第 2 步因未传 `--no-anchor-check` 才写出该文件，退出码仍为 0。
- **局限**：4 seed × 4 episode（480 步/点）为 Zhao 式低精度口径；n=4 下默认点 RSMA+ 对 NOMA 的 +2.53% 不显著（p=0.236），解读默认点排序时应保留这一说明。解析线仍是本实现的 RSMA 速率模型（MRT 等私有功率、未做 W 波束优化；NOMA 的 ρ/a 编码存在已知实现损失，见第七/八批）。
