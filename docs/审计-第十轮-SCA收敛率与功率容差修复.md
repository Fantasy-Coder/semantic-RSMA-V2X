# 第十轮：SCA 收敛率根治 + 功率容差 bug 修复 + 重校准主表 v2

> 2026-12-20 02:20。接第九轮（重校准 joint ρ 主表 v1：995.9 / 588.8 / 293.7，1.691×）。
> 依据：`docs/诊断-SCA收敛.md`（子智能体 sca-converge 诊断）+ `docs/复核-交接与数据对账.md`（handoff-verify 对账）。

## 一、上轮遗留被查实的问题（三条，都很硬）

### 1. `_POWER_TOL=1e-9` W vs `solver_tol=1e-6` —— 大量可行迭代点被误拒（会改主表数值）

`zhao_sca.py` 的 `evaluate_*` 用 `power_used ≤ Pmax + 1e-9` 判 `power_ok`，而 Clarabel 只保证到
`solver_tol=1e-6`。6 状态默认复跑里：**RSMA 290/1537 个迭代点、SDMA 570/1108 个迭代点（51.4%，全是
power-only）被判不可行**，其实功率只超 1e-9–6.8e-6 W（Pmax=1 W）。后果：`best` 回退到初值——
如 SDMA step0 u0.30 轨迹算到 711.82 Mbps，因 `power_used=1.0000000668` 被拒 → 返回 174.61（best_iter=0）。

### 2. 「NOMA-SCA」其实不是 SCA

NOMA 的 4320 个候选 **3898 个 n_iter=0（90.2%）**：Clarabel 第一次求解就 SolverError
（`δ0` 达 3.6e4 的缩放病态）；被选 480/480 全是 scalar ρ、n_iter=0 → **第九轮 NOMA 列 = 4 个 MRT
初值里最好的那个**（exact optimal-a 评估），一次 SCA 迭代都没发生。改 tol/max_iter/patience/solver 都救不了。
而且它与第八轮的 NOMA 列逐位相同（293.6991）——进一步确认与 SCA 无关。

### 3. 其它（不改数值，但说法要改）

- `converged` 是「相对停滞」判据，**不是最优性证书、也不是可行性证书**（有 1 条 converged 但 infeasible）；
  且它与 Σc **负相关**（被选 RSMA converged 917.4 vs unconverged 1000.2）→ **不能拿 converged 筛**。
- 第九轮说「被 patience 停掉」是错的：`converged=True` 只在 small≥patience 时置位 → 被 patience 停 =
  已收敛；非收敛是**跑满 max_iter=30**（RSMA 455/455、SDMA 30/30）。
- 「三方案同参数」不严格：NOMA 显式 `margin_bps=0/0`，SDMA 的 margin 由第八轮 200 变 1200 bps
  （SDMA 的 `set_params` 把 margin+cmin_margin 相加）；SDMA 的 scalar ρ 恒 0.25，与 u0.25 重复（9 候选实际 8 个不同）。
- 「12960 次 SCA」实为 25920 次 solver 调用（NOMA 每候选 4 个初值）。
- 「feasible=100%」只在被选 1440/1440 成立；候选级 12946/12960（SDMA 14 条不可行）。
- 结果依赖调用顺序（problem 复用 + warm_start）——同脚本同顺序可逐位复现（重放 step0–5 与 CSV 差 1e-13）。

## 二、修了什么

1. **`code/src/zhao_sca.py` 新增 `_project_power(W, Ptx)`**：若 `Ptx < Σ|W|² ≤ Ptx·1.0001`
   （纯求解器容差量级）则把 W 整体缩放回 Ptx，再交给 `evaluate_*`；超得更多不投（照旧判不可行）。
   三个 solver 循环（RSMA/SDMA/NOMA）都在 evaluate 前调用；out 新增 `n_power_projected`。
   → 这不是"放宽可行性"：投影后功率严格 = Pmax，Σc 仅变 ~1e-7 相对量。
2. **`v2x_recal_joint_rho.py`：`SCA_KW` max_iter 30 → 200**（tol=1e-4, patience=2, solver_tol=1e-6 不变；
   三方案同一组）。理由：30 轮截断造成 RSMA 5.2% 收敛；6 状态扫描显示 200 轮 → RSMA 85.2%、SDMA 100%。
3. **重跑 v2**：`results/zhao_recal_joint_rho_v2/`（480 状态 × 9 候选 × 3 方案；8 分片，首个 wave 6 片，
   2 片因内存压力失败后单独重跑；每状态 ~15 s）。行里新增 `n_proj`。
4. 修订说法：`NOMA` 列改称 **「NOMA-MRT（4 初值最优；SCA 未启动）」**，不是 SCA 结果；
   `converged` 与 `feasible` 分开报；不按 converged 筛。

## 三、重校准主表 v2（480 状态；p0=0.04, cmin=1e7；同 h；同 9 候选 joint ρ；SCA max_iter=200 + 功率投影）

| 方案 | Σc (Mbps) | ±步 std | ±seed std (4 seed) | converged | 被选候选分布 |
|---|---:|---:|---:|---:|---|
| **RSMA-SCA v2** | **1054.5** | 117.1 | 24.4 | **89.6%** | u0.30 267、scalar 211、u0.35 2 |
| SDMA-SCA v2 | 706.9 | 76.1 | 13.8 | 100% | u0.30 457、scalar 23 |
| NOMA-MRT（4 初值） | 293.7 | 30.2 | 6.7 | 0%（n_iter=0） | scalar 480 |

- **RSMA/SDMA = 1.492×（ratio_of_means）**；逐状态比值 mean 1.500、median 1.490、min 1.121、max 2.131、**480/480 > 1**
- per-seed：RSMA 1084.8 / 1029.9 / 1062.8 / 1040.5；SDMA 719.3 / 688.6 / 704.2 / 715.4；NOMA 285.1 / 295.3 / 293.1 / 301.2
- 候选级：RSMA feasible 100%、converged 78.0%；SDMA feasible 99.70%、converged 99.70%；NOMA converged 8.75%（仅 u0.25）
- RSMA/NOMA = 3.59×（对 NOMA-MRT 基线，不是 SCA）

### 与 v1 对比（为什么变了）

| | RSMA | SDMA | NOMA | RSMA/SDMA |
|---|---:|---:|---:|---:|
| v1（30 轮、`_POWER_TOL=1e-9`） | 995.9 | 588.8 | 293.7 | 1.691× |
| **v2（200 轮 + 功率投影）** | **1054.5** | **706.9** | 293.7 | **1.492×** |

→ 投影让 SDMA 被压低的解得到释放（+20.0%），RSMA 也因 200 轮 +5.9%；**比值从 1.691× 降到 1.492×**。
v1 的 1.69× 作废，**以 v2 为准**。

## 五、W-opt 交叉验证（与 SCA 同一 ρ）

`v2x_recal_wopt_check.py`：对每个状态取 v2 被选中的**同一 ρ**（同 h、同标定 p0=0.04/cmin=1e7），
跑 W-opt（Adam，4 起点×300 步；RSMA `rho_c=0.5`；SDMA `optimize_sdma`；NOMA `optimize_noma`）。
480 状态 × 3 方案，6 分片，107 s。

| 方案 | SCA v2 | W-opt（同 ρ） | W-opt/SCA | W-opt feasible | W-opt p_c |
|---|---:|---:|---:|---:|---:|
| RSMA | 1054.5 | 929.1 | 0.881 | 480/480 | 0.425 |
| SDMA | 706.9 | 681.0 | 0.963 | 480/480 | 0 |
| NOMA* | 293.7（MRT 初值） | 342.5 | 1.166 | 480/480 | — |

- **W-opt 口径 RSMA/SDMA = 1.364×**（ratio_of_means；mean_of_ratio 1.376、median 1.333、min 0.86、max 2.38、468/480 >1）
- SCA 的 Σc 普遍高于同 ρ 的 W-opt：RSMA +12%（SCA 更强）、SDMA +3.8%；W-opt 的 p_c(RSMA)=0.425 与 SCA 的 0.446 同量级。
- 两个互相独立的优化器（SCA/cvxpy vs W-opt/Adam）给出**同一方向**：RSMA 高于 SDMA，幅度 1.36–1.49×。
  W-opt 的绝对 Σc 稍低（Adam 4×300 是更弱的局部优化）——「1.49× 不是 SCA 单方面造成的」。
- 顺带：W-opt NOMA = 342.5 > 4 初值 MRT 的 293.7 → NOMA 若做 W-opt 是 342.5 量级（不是 293.7）。

## 六、扩种子运行（进行中）

- 20 个新 seed（2004–2023）prep 已完成：2400 状态；gamma0 均值 44.29 dB（原 4 seed 43.48）；
  重校准标量解均值 RSMA+ 493.1 / SDMA 202.7 / NOMA-B 553.1 Mbps。
- 候选集精简：v2 的被选候选 100% 落在 {scalar, u0.30, u0.35}（RSMA）、{u0.30, scalar}（SDMA）、{scalar}（NOMA）；
  在 480 状态上**逐状态验证**「只用这 3 个候选」与 9 候选结果完全一致（0 个不一致）→
  扩展种子用这 3 个候选（成本 ~1/3），`--uniforms 0.30,0.35`，tag `zhao_expand_joint_rho`（2400 状态，6 分片）。
- 完成后：24 seed（2880 状态）seed 级均值 / CI / block bootstrap，取代 n=480 步级检验。

## 七、仍待做

- 扩种子 joint ρ 完成 → 24-seed 统计（seed 级均值 ± 95% CI、block bootstrap、配对）。
- per-user ρ 进一步精修（目前全是 uniform + scalar 混合；坐标搜索未做）。
- NOMA SCA 的缩放修复（或维持「NOMA-MRT 基线」标注）；W-opt 全 9 候选交叉验证（目前只同 ρ 单候选）。
- 参数敏感性（ρ_min/f/p0/cmin）与 CSIT 鲁棒设计（阶段 B）。

