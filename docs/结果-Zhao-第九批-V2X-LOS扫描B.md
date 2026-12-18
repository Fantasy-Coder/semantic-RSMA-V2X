# Zhao 口径第九批：V2X highway-LOS 的带宽 B 与噪声功率扫描

> 2026-12-18；**V2X highway-LOS 主场景**（`configs/v2x_los.yaml`）。结果在 `code/results/zhao_los_B/`（未 commit）。
> 本轮只跑 bandwidth 与 noise 两套；按 `--no-ddpg` 未跑 DDPG-24k，故最终 CSV 为 **5 条解析线 × 4 点 = 20 行**（不是含 DDPG 的 6 线）。

## 0. 口径

- **场景** `configs/v2x_los.yaml`：3GPP TR 37.885 highway LOS，PL=38.77+16.7·log10(d_m)+18.2·log10(5.9) dB（86.2 dB @100 m），shadow 3 dB，d∈[30,300] m；K=8、M=4、Pmax=1 W、默认 B=10 MHz、噪声倍数 1×、NF=7 dB、v=50 km/h。
- **评测**：seeds 2000–2003 × 4 episode × 30 step = **480 step/策略/点**；`repair_cmin=True`；解析线全开 repair。
- **5 条解析线**：`PSCom-RSMA+`（proposed；`PC_FRAC_GRID_RSMAPLUS` 13 点 `{0,0.05,0.10,0.20,...,0.95,1.0}` × `solve_coord` 取 Σc 最大，pc=0/1 端点用 `env.rho_c_min/max` pin 精确表示）、`PSCom-RSMA(0.2)`（旧 Ref+，固定 p_c_frac=0.2）、`PSCom-NOMA`、`PSCom-SDMA`、`Non-semantic-RSMA`。本轮 RSMA+ 实际只选中 `0.95`/`1.00` 两档（其余 pc 0 拍），`fallback=0`、`mean_feasible_pc=13`。
- **表注**：Σc 为 4 个 seed 的 episode 均值 ± seed std（n=4），单位 ×10⁸ bps；seed std < 5×10⁻⁵×10⁸ 的项四舍五入显示为 `0.0000`。

## 1. 带宽 B 扫描（Zhao Fig.8 口径）

`B ∈ {5,10,20,40}` MHz；同时设 `env.p.B_hz` 与 `env.channel.bw_hz = B·10⁶`。

| B (MHz) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 5 | 2.1367 ± 0.0460 | 1.0882 ± 0.0000 | 2.1367 ± 0.0460 | 0.9132 ± 0.0000 | 0.3545 ± 0.0000 |
| 10（默认） | 3.7086 ± 0.0482 | 2.1759 ± 0.0002 | 3.6172 ± 0.0840 | 1.8262 ± 0.0001 | 0.7087 ± 0.0001 |
| 20 | 7.5017 ± 0.1856 | 4.3498 ± 0.0006 | 6.6600 ± 0.1681 | 3.6512 ± 0.0003 | 1.4167 ± 0.0003 |
| 40 | 15.7488 ± 0.0873 | 8.6916 ± 0.0026 | 11.7416 ± 0.3245 | 7.2980 ± 0.0012 | 2.8303 ± 0.0010 |

## 2. 噪声功率倍数扫描（Zhao Fig.9 口径）

默认噪声功率乘 `{0.5,1,2,4}`（`env.channel.n0_w_per_hz *= 倍数`；reset 不重建 channel）。

| 噪声倍数 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 3.9137 ± 0.0841 | 2.1764 ± 0.0001 | 3.9137 ± 0.0841 | 1.8265 ± 0.0000 | 0.7089 ± 0.0000 |
| 1（默认） | 3.7086 ± 0.0482 | 2.1759 ± 0.0002 | 3.6172 ± 0.0840 | 1.8262 ± 0.0001 | 0.7087 ± 0.0001 |
| 2 | 3.7528 ± 0.0853 | 2.1749 ± 0.0003 | 3.3207 ± 0.0840 | 1.8256 ± 0.0001 | 0.7083 ± 0.0001 |
| 4 | 3.9417 ± 0.0133 | 2.1729 ± 0.0006 | 3.0243 ± 0.0840 | 1.8245 ± 0.0003 | 0.7076 ± 0.0003 |

**趋势结论**：B 增大时 5 条线全部单调增长（SDMA、RSMA(0.2)、NonSem 近似严格线性 ×2/倍，RSMA+ 5→40 为 ×7.37（略亚线性），NOMA 明显亚线性 ×5.50）；噪声增大时只有 NOMA 明显单调下降（−22.7%），RSMA(0.2)/SDMA/NonSem 几乎持平（−0.11%～−0.19%），RSMA+ 非单调（0.5×→1× 降至 3.7086，随后 2×、4× 回升至 3.9417×10⁸）。因此 **“PSCom-RSMA+ 最高、Non-sem 最低”成立；但“NOMA 居中或接近 SDMA”与“噪声增大全部下降”不成立**。

## 3. 核对与偏差（重要）

- **排序**：全部 8 个点均满足 `PSCom-RSMA+ ≥ PSCom-NOMA > PSCom-RSMA(0.2) > PSCom-SDMA > Non-semantic-RSMA`。RSMA+ 在 6 个点独占最高；在 B=5 与 noise=0.5 两点，RSMA+ 480/480 拍选 `pc=1.00`（NOMA 端点），与 NOMA 逐位相同（2.1367×10⁸ / 3.9137×10⁸）。Non-sem 在所有点最低（✓）；但 **NOMA 是第二，不居中也不接近 SDMA**；SDMA 在全部 8 点排第四，且低于固定 0.2 的 RSMA 线。
- **B**：SDMA / RSMA(0.2) / NonSem 每翻倍分别为 ×2.000 / ×1.999 / ×1.998，5→40 为 ×7.98–7.99；RSMA+ 逐段 ×1.74 / ×2.02 / ×2.10（总 ×7.37）；NOMA 逐段 ×1.69 / ×1.84 / ×1.76（总 ×5.50）。
- **噪声**：NOMA 3.9137→3.6172→3.3207→3.0243（单调，−22.7%）；RSMA(0.2) −0.16%、SDMA −0.11%、NonSem −0.19%（几乎持平，LOS 高 SNR 下私有流速率受干扰限制）；RSMA+ 3.9137→3.7086→3.7528→3.9417（4× 比 1× 高 +6.3%，比 0.5× 高 +0.7%，0.5×↔4× 的差在 seed std 内）。
- **RSMA+ 噪声回升是候选切换，不是加噪增益**：随噪声 0.5→1→2→4 增大，选中 `pc=0.95` 的步数 0→68→257→480（`rsmaplus_pc_choice.csv`）；低噪选 `pc=1.00` 与 NOMA 并列，高噪切到 `0.95` 后均值高于 1×。固定 `pc=0.95` 的实跑和仍随噪声单调下降（seed 2000 首步：4.0033→3.9856→3.9513→3.8862×10⁸）；非单调来自 solver 理想目标与执行编码（ρ、`a_frac` ±3 截断 + repair）的候选排序失配，仅作为首步诊断，详见 `diag_noise_rsmaplus_seed2000_step0.txt`。
- **约束/功率**：所有 5 线 × 8 点的 `c_min_ok=1.0000`、`power_mean=1.000 W`；RSMA+ `fallback=0`。B=10 与 noise=1 的默认点在两套扫描间 5 线逐位一致；step 1 与 step 2 两次独立计算的 RSMA+ 8 个点 abs diff = 0.0。

## 4. 数据来源与复现

结果目录：`code/results/zhao_los_B/`（以下命令在 `code/` 下运行，`$env:PYTHONIOENCODING='utf-8'`）。

```powershell
python scripts/zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los_B --no-ddpg --no-anchor-check
python scripts/zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los_B --workers 8 --no-anchor-check
```

- **主表**：`sweep_bandwidth.csv`、`sweep_noise.csv`（各 20 行 = 5 线 × 4 点，列 `param_value,policy,sum_c_mean,c_min_ok,reward,n_steps`）；`sweep_*_summary.csv`（mean、`sum_c_seed_std`、reward/std、`power_mean`、`p_comp_share_mean`、`n_steps=480`、`n_seeds=4`）；`sweep_*_per_seed.csv`（各 80 行，seed 2000–2003）。
- **诊断/日志**：`rsmaplus_pc_choice.csv`（13 点 pc 计数、fallback、mean_feasible_pc）、`sweep_*_rsmaplus.csv`、`run_log_zhao.txt`（step1：带宽 407.8 s、噪声 207.6 s，exit 0）、`run_log_rsmaplus_console.txt` / `run_log_rsmaplus.txt`（8 点并行 120.3 s，exit 0）、`manifest.json`、`prior_5line_backup/`（step1 5 线原始落盘备份）、`diag_noise_rsmaplus_seed2000_step0.txt`（噪声非单调补充诊断）。
- **协议/实现**：`configs/v2x_los.yaml`、`scripts/zhao_sweep_zhao.py`、`scripts/zhao_sweep_rsmaplus.py`、`src/zhao_rsmaplus.py`（`PC_FRAC_GRID_RSMAPLUS`）、`src/zhao.py`、`src/zhao_env.py`、`scripts/zhao_bench.py`。
- **脚本兼容改动（未 commit，仅 `scripts/zhao_sweep_rsmaplus.py`）**：新增可选 `--no-anchor-check`；仅当 `sweep_p0_summary.csv` 存在时写 fig10（本 tag 只跑 B/noise，无 p0）；`rsmaplus_pc_choice.csv` 与 manifest 的 `pc_grid` 改按实际 13 点网格输出。原因：按原脚本，该 tag 会在第 7 步 fig10 的 `fig_rows[0]` 处 IndexError，且 anchor 会拿 default.yaml 锚点对 LOS 点误判 FAIL；上述改动不触及数值计算/评分/合并逻辑。
- **未 commit**；原始 step1 的 5 线 CSV 留存在 `prior_5line_backup/`；非 RSMA+ 行与备份逐位一致，RSMA+ 由 step2 重算并覆盖（两次独立计算结果逐位一致）。脚本合并日志中的“6 条线”是固定标签表的文案（含 DDPG-24k），本轮文件实际只有 5 条解析线。
