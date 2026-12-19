# zhao_beam_fair —— V2X highway-LOS 下 W 波束优化的公平对比（480 步）

> 生成：`scripts/zhao_beam_fair.py`；新模块 `src/zhao_beam_baselines.py`。
> 不改 `src/zhao.py`、`src/zhao_beam.py` 等既有文件，不 commit。
> 协议：`configs/v2x_los.yaml`；K=8，v=50 km/h，seeds 2000–2003，每 seed 4 episode × 30 步 = 480 步；
> 与修复后主表（`结果-Zhao-第十三批`，`zhao_los2_A`）相同时间索引；复用同一 480 步 gamma0/h。
> p_c∈[0,1] 24 点网格、ρ 7 点坐标搜索、闭式 a、clip ±8（主表口径）；
> W-opt 预算与旧 `zhao_beam_full.py` 相同：**4 restarts × 300 Adam**（1 个 MRT/最优 MRT 初始化 + 3 个随机；全不可行才 repair）。

## 1. 结论（先看）

1. **旧 W-opt 373.44 Mbps 不可与 6.0698e8 直接比**：旧 `zhao_beam_full.py` 调用 `load_config()` 无参数 = `configs/default.yaml`（UMa-NLOS；γ0 均值 58.3、约 17.7 dB），主表用 `configs/v2x_los.yaml`（γ0 均值 42535.5、约 46.3 dB，高 28.63 dB）。旧 373.44 是旧场景 + 旧 ρ 口径，不是修复后 V2X-LOS 的 W-opt 值。
2. **在修复后 V2X-LOS 下，W-opt 仍大幅高于新 RSMA+**：RSMA W-opt = **1724.58 Mbps**（ρ 取 RSMA+ 选出的 ρ），是主表 RSMA+ 606.98 Mbps 的 **2.84×**（+184%）；同协议用 `rho_c=0.2` 的 ρ 得 1735.94 Mbps（0.66% 差异见 §4）。
3. **给 SDMA / NOMA 同样 W 优化后**：RSMA+ W-opt **1724.58**、SDMA W-opt **1430.24**、NOMA W-opt **469.74 Mbps**。
   - RSMA+ 对 SDMA：主表 MRT 口径 +191.3% → W-opt 口径 **+20.6%**（SDMA 为 RSMA+ 的 82.9%；451/480 步 RSMA+ 更高）。
   - RSMA+ 对 NOMA：主表 +25.21% → W-opt 口径 **+267.1%**（NOMA 仅为 RSMA+ 的 27.2%；480/480 步 RSMA+ 更高）。
   - SDMA 反超 NOMA：SDMA W-opt 是 NOMA 的 **3.04×**（480/480 步）。
4. 因此 **原 +191.3% 主要是仅 RSMA 有 W 优化、SDMA 被 MRT 等功率削弱所致**；原 +25.21% 也不是稳健的"RSMA 略高于 NOMA"：W-opt 下 NOMA 因单波束 max-min 受限而远低于 SDMA。Zhao 原文"RSMA 最高、NOMA 略低、SDMA 紧随"在本 W-opt 口径下 **不成立**，实际为 **RSMA > SDMA >> NOMA**。
5. NOMA 的标量 MRT 值 484.77 Mbps 本身略高于其真-h W-opt（469.74，**−3.1%** vs 主表登记值；−3.7% vs 直接式 487.75）；RSMA+ 标量 607.59 与真-h MRT-realized 493.07 相比高估 23.2%；SDMA 标量 208.60 为真-h MRT-realized 223.46 的 93.4%。标量 1/M 等增益模型在 V2X-LOS 高 SNR 下对公共流方案并非逐实现可实现。

## 2. 480 步主结果（Mbps）

| 方案 | 标量 MRT（本脚本直接式） | 主表登记（env 解码） | 真-h MRT-realized（同 ρ） | **W-opt（4×300）** | W-opt / 标量 | W-opt / MRT-realized |
|---|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 607.59 | 606.98 | 493.07 | **1724.58** | 2.838× | 3.498× |
| PSCom-RSMA(0.2) | 248.55 | 248.30 | 228.35 | **1735.94** | 6.984× | 7.602× |
| PSCom-SDMA | 208.60 | 208.39 | 223.46 | **1430.24** | 6.856× | 6.400× |
| PSCom-NOMA | 487.75 | 484.77 | 410.33 | **469.74** | 0.963× | 1.145× |

- 直接式 vs 主表环境解码：RSMA+ +0.10%、RSMA(0.2) +0.10%、NOMA +0.62%、SDMA +0.10%（编码 clip/softmax 的微小差；ρ 全 0.25 对齐）。
- 可行率：四方案 W-opt 的 `feasible` 与 `c_min_ok` 均 **480/480**；平均功率 1.000 W。SDMA repair 72/480（均为初启全不可行后的罚权重跑，最终全部可行，且 repair 步均值反而更高）。RSMA+/NOMA repair 0/480。
- W-opt 解：RSMA+ 平均公共功率占比 1.75%（`p_c≈0.015 W`）；RSMA+/NOMA `min c` ≈ c_min=0.2 Mbps 边界（RSMA+ 平均 0.205、NOMA 0.200、SDMA 0.256 Mbps），说明仍是"Σc 最大 + c_min 约束"的强用户偏向解。

### 2.1 方案间对比（同 480 步配对）

| 对比 | 标量 MRT 均值比 / 差 | W-opt 均值比 / 差 | 真-h MRT-realized 比 |
|---|---:|---:|---:|
| RSMA+ vs SDMA | 2.913× / +191.3% | **1.206× / +20.6%** | 2.207× |
| RSMA+ vs NOMA | 1.246× / +25.2% | **3.671× / +267.1%** | 1.202× |
| SDMA vs NOMA | 0.428×（NOMA +133.8%） | **3.045×（SDMA +204.5%）** | 0.545× |

### 2.2 按 seed（W-opt 均值, Mbps）

| 方案 | 2000 | 2001 | 2002 | 2003 |
|---|---:|---:|---:|---:|
| RSMA+ W-opt | 1728.0 | 1714.6 | 1718.7 | 1737.0 |
| RSMA(0.2) W-opt | 1735.1 | 1724.5 | 1738.9 | 1745.4 |
| SDMA W-opt | 1446.4 | 1412.8 | 1436.8 | 1424.9 |
| NOMA W-opt | 457.5 | 473.2 | 471.1 | 477.3 |

## 3. 预算 / ρ 敏感性

- **预算核对（32 个均匀抽样 step，同 γ0/h/ρ 重算）**：4×300 → 8×600 的均值比：
  RSMA+ 1.0467（min 1.0001，max 1.3139）、RSMA(0.2) 1.0423、SDMA 1.0799（min 0.7796，max 1.4364）、NOMA 1.0011（max 1.0256）。
  → 主表 4×300 对 RSMA/SDMA **分别低估约 4.7% / 8.0%**，NOMA 几乎收敛；按抽查比例外推，RSMA+≈1806、SDMA≈1545、NOMA≈470，RSMA+ 对 SDMA 仍约 **+17%**（仍远小于 +191%）；NOMA 不受预算影响。
- **ρ 坐标搜索（仅 2 步抽查 `optimize_rho_coord`，4×300 + warm 250）**：step 0 1925.51→1936.34（+0.56%），step 100 1451.99→1462.19（+0.70%）；ρ 只把部分弱/中用户上调（如 0.25→0.7/0.85），固定 ρ 的 W-opt 略保守，结论不变。
- NOMA 的 W-opt 后再做 ρ 坐标搜索：结果与固定 ρ（标量 NOMA 的 `[0.7×7, 0.25]`）完全相同（469.74），ρ 选择集不变。
- 在 V2X-LOS 下，RSMA+ 的 24 点 p_c 选择为 0.998×74 + 0.999×406；RSMA+ / RSMA(0.2) / SDMA 的 ρ 全 480 步均为 0.25；NOMA 的 ρ 为 0.7×7 + 0.25。

## 4. 为什么 RSMA+ 与 RSMA(0.2) 的 W-opt 几乎相同

V2X-LOS 下两条标量 RSMA 线的 ρ 都全是 0.25（3840/3840），所以固定 ρ 后 W-opt 是**同一个优化问题**；区别只剩 `rho_c` 初始化（0.998/0.999 vs 0.2）和随机数。1724.58 vs 1735.94（0.66%）是 Adam 非凸 / 初值噪声，说明 **W-opt 对 p_c 初值不敏感**，也说明主表中 606.98 vs 248.30 的 2.44× p_c 差异在 W 优化下不再重要。

## 5. 审计要点（详见 `docs/审计-波束W优化与基线公平性.md`）

- `make_channel`：`h_k=sqrt(γ0_k)·u_k/||u_k||`，`u_k~CN(0,I_M)`；480 步实算 `||h_k||²/γ0_k` 最大相对误差 1.1e-15；非目标 MRT 交叉干扰样本均值 0.2458（理论 1/M=0.25）。但它是逐时隙独立瑞利方向、`γ0` 固定幅度，**不是**实测 V2X 小尺度信道；且公共流同一 `w0` 不可能同时对所有 k 达到 `p_c γ0_k`。
- 标量 1/M 模型与真-h MRT 的对照（480 步）：RSMA+ 607.59 vs 493.07（-18.9%）、RSMA(0.2) 248.55 vs 228.35（-8.9%）、NOMA 487.75 vs 410.33（-15.9%）、SDMA 208.60 vs 223.46（+7.1%）。因此主表的 MRT 标量线尤其公共流方案是**非逐实现可实现**；W-opt 的对照应以真-h MRT-realized 看（RSMA+ W-opt 是它的 3.50×）。
- W-opt 本身仍放大"总速率"视角：完整 CSI oracle、72 个实变量、稀有 `rho=0.25`（语义速率 ×4）、弱用户压 c_min；不能写成"所有用户都变好"或与 DRL 动作同口径。
- 旧 `zhao_beam.py` 的 `optimize()` 默认 8×600；全协议 4×300 只是预算折中，核对见 §3。`optimize_rho_coord()` 网格/趟数/末次完整多起点仍保留，但全 480 步只做了固定 ρ 主表 + 少量抽查。

## 6. 文件

- `src/zhao_beam_baselines.py`：SDMA/NOMA 的 `evaluate_W_sdma` / `mrt_sdma` / `optimize_sdma`、`evaluate_W_noma` / `mrt_noma` / `optimize_noma`、`noma_rho_coord`。
- `scripts/zhao_beam_fair.py`：复现 480 步、标量重算、并行 W-opt、汇总、预算核对。
- `bench.csv`（1920 行 = 4 方案 × 480 步，含标量/MRT-realized/W-opt 与可行性）；`summary.csv`；`paired_diff.csv`；`summary_by_seed.csv`；`scheme_compare.csv`；`budget_check.csv`；`scalar_summary.csv`；`cache.npz`（gamma0/h/各方案 ρ）；`prep_info.json`；`run_info.json`；`audit_checks.json`。
- 复现（在 `code/` 下）：
```powershell
$env:PYTHONIOENCODING='utf-8'
python scripts/zhao_beam_fair.py --stage prep --tag zhao_beam_fair
python scripts/zhao_beam_fair.py --stage run --tag zhao_beam_fair --workers 12 --chunk 40 --n-restarts 4 --n-iter 300
python scripts/zhao_beam_fair.py --stage summarize --tag zhao_beam_fair
python scripts/zhao_beam_fair.py --stage budget --tag zhao_beam_fair --workers 12 --budget-n 32 --budget-restarts 8 --budget-iters 600
```
