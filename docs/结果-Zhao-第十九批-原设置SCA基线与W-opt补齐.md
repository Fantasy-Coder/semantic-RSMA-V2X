# 结果-Zhao-第十九批：原设置 SCA 基线与 W-opt 补齐（V4 由 PARTIAL → PASS）

> 日期：2026-12-19。对象：Zhao et al., *Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA*, IEEE TCOM 73(9), 2025，§IV 原文设置与 V4 三基线。
> 新增代码：`code/scripts/zhao_orig_sca_fair.py`；结果目录：`code/results/zhao_orig_sca_fair/`。**未修改** `src/zhao.py`、`src/zhao_sca.py`、`src/zhao_beam.py`、`src/zhao_beam_baselines.py`、`src/zhao_baselines.py`、`src/zhao_alg3.py`、`scripts/zhao_orig_fixed.py`、`scripts/zhao_sca_bench.py` 等既有源码；**未 commit**。
> 数据：`code/results/zhao_orig_fixed/cache.npz` 的同一批 480 步（4 seeds 2000–2003 × 4 episodes × 30 slots；K=4、M=8、Pmax=1 W、B=10 MHz、p0=0.005 W、cmin=0.2 Mbps、rho_min=0.25）。**本轮 480 步各有一个不同的 h**（与 `zhao_orig_fixed` 一致；`zhao_alg3_K4` 是每 episode 一个 h、30 槽重复，故两者均值有抽样差异，见 §2.5）。
> 单位：Σc 为 Mbps；均值后括号内 `step std` 为 480 步 std（ddof=1），`seed std` 为 4 个 seed 均值（各 120 步）的 std。功率为 W。

---

## 0. 一句话结论（诚实版）

1. **V4 的四个缺口已全部补齐，按 lead 的判定口径 V4 由 PARTIAL 改为 PASS**：① 原设置 SDMA-SCA、② 原设置 NOMA-SCA、③ 原设置 NonSem W-opt、④ 原设置 RSMA(0.2) W-opt 都完成，均为同 h / 同方案 ρ / 同 P_tx、480 步、4×300 Adam（W-opt）。
2. **公平 SCA（多起点主基线）**：RSMA-SCA **1293.90 ± 220.81**（seed std 24.91）、SDMA-SCA **1294.25 ± 220.62**（seed std 24.64）、NOMA-SCA **295.93 ± 63.15**（seed std 10.43）。**RSMA-SCA ≈ SDMA-SCA**（均值差 −0.34 Mbps / −0.03%，8/472 步，seed 级 p=0.121）**>> NOMA-SCA**（4.37×，480/480 步，p=1.1e−5）。与 W-opt 对照：RSMA-SCA 比 RSMA+ W-opt 1286.62 高 **+0.55%**，SDMA-SCA 比 SDMA W-opt 1279.70 高 **+1.22%**，NOMA-SCA 与 NOMA W-opt 295.94 几乎相同（−0.01%，p=0.581）。
3. **必须写清的两条实现 caveat**：
   - **NOMA-SCA**：`zhao_sca.noma_sca_solve`（(43) 的 β/δ 形式）在 K=4/M=8 原设置高 SNR 下 **CLARABEL 数值失败**：369/480 步首解失败、仅 44/480 步收敛（9.2%），退化均值 276.52；这是第十四批在 V2X-LOS 已见过的 NOMA 高 SNR 缩放问题。本轮用**等价良态 max-min SCA**（`noma_sca_wc`：|z|² 的切线凸下界 + log 凹性；同一 NOMA 目标、同一 a 闭式分配）得到 **295.93**，Clarabel 100% 收敛，且与 NOMA W-opt 295.94 均值 −0.01%（p=0.581）。**有效的 NOMA-SCA 数字是 295.93，不是 `noma_sca_solve` 的 276.52。**
   - **SDMA-SCA / RSMA-SCA / NonSem-SCA 的单起点**：从等功率 MRT 单起点调用 `sdma_sca_solve` / `sca_solve` 时有局部坏点。SDMA-SCA 单起点均值只有 **1161.72 ± 444.86**（106/480 步低于 SDMA W-opt，min 182.46；中位却是 1264.19）；RSMA-SCA 单起点 1279.69（5/480 步首解失败，converged 91.7%）；NonSem-SCA 单起点 323.55（5/480 步首解失败）。**主基线因此用多起点 SCA**（RSMA：MRT rho_c=0.5/0.2/0.3；SDMA：MRT + ZF + 3 random；NonSem：MRT rho_c=0.4/0.2/0.1；NOMA-wc 单起点已足够）；单起点数字作为诊断如实列出，不能拿单起点 SDMA 的 1161.72 当作"SDMA 的 SCA 能力"。
4. **NonSem W-opt（ρ=1、p_comp=0、P_tx=1.0 W、公共+私有 W）**：**324.64 ± 55.05**（seed std 6.23；median 318.83；min 217.23、max 426.92；feasible/cmin 480/480；repair 0；0.383 s/step；公共功率占比 0.71%）。同 h MRT-realized **81.51**、标量 **98.48**；W-opt/标量 **3.297×**、W-opt/MRT-realized **3.983×**（480/480 步提升）。它**低于 SDMA W-opt 1279.70**（0.254×）、**约为 NOMA W-opt 295.94 的 1.097×**（+13.34%，300/180 步，seed p=0.0365），远低于 RSMA+ W-opt——这与"无压缩、无语义增益"的定位一致。
5. **RSMA(0.2) W-opt（ρ=0.25 全 480 步，P_comp=0.062 W、P_tx=0.938 W）**：主跑（MRT 初值 rho_c_init=0.2）**1285.03 ± 219.48**（seed std 24.52；median 1261.68；feasible/cmin 480/480；repair 0；0.357 s/step；公共功率占比 0.62%）；同 h MRT-realized 322.58、标量 353.94 → W-opt/标量 3.631×、W-opt/MRT-realized 3.984×。**其 ρ=[0.25×4] 与 RSMA+ 的 ρ 完全相同 ⇒ W-opt 是同一个优化问题**；把 MRT 初值换成 RSMA+ 每步选中的 p_c 后，W-opt 均值 **1286.62**，与 RSMA+ W-opt **逐位相同（480/480 步 Δ=0.00）**。主跑与 RSMA+ 只差 **−0.13%**（seed p=0.155），仅来自初值/局部点，不是问题或实现差异。
6. **V4 判定：PASS（交付项全部完成，带上述 2 条实现 caveat）**。同时明确：V4 PASS **不改变 V6 FAIL**——公平 SCA/W-opt 下均是 **RSMA ≈ SDMA >> NOMA**，不是原文的"RSMA > NOMA > SDMA"排序。

---

## 1. 本轮新增产物与协议

### 1.1 新增文件（`code/results/zhao_orig_sca_fair/`）

| 文件 | 内容 |
|---|---|
| `bench_sca.csv`（2400 行 = 5 方法 × 480） | 标准单起点 SCA：`rsma_sca`、`sdma_sca`、`noma_sca`（原始 `noma_sca_solve`，诊断用）、`noma_sca_wc`（良态 NOMA-SCA）、`nonsem_sca`（补充）；每步含 Σc、feasible/cmin/a_feasible、n_iter/converged、耗时、p_c、ρ、标量值、同 h MRT-realized。 |
| `bench_sca_ms.csv`（1440 行 = 3 方法 × 480） | 多起点 SCA：`rsma_sca_ms`、`sdma_sca_ms`、`nonsem_sca_ms`；每步含最优起点、各起点 Σc/可行性/轮数。 |
| `bench_wopt.csv`（1440 行 = 3 方法 × 480） | 本轮 W-opt：`nonsem_wopt`、`rsma02_wopt`（rho_c_init=0.2）、`rsma02_wopt_plusinit`（等价性对照）。每步含 W-opt Σc、feasible/cmin、p_c、功率、repair、耗时、标量值、同 h MRT-realized。 |
| `W_sca.npz` / `W_sca_ms.npz` / `W_wopt.npz` | 对应的每步 W（便于审计；非主表必需）。 |
| `summary_sca.csv`、`summary_wopt.csv`、`summary_wopt_reference.csv`、`paired_diff.csv`、`summary_by_seed.csv`、`summary.json`、`summary_auto.md` | 汇总、配对差、seed 级配对 t、既有 W-opt 参考行、自动 Markdown 表。 |
| `sca_run_info.json`、`sca_ms_run_info.json`、`wopt_run_info.json`、`*_stdout.log`、`summarize_stdout.log` | 运行配置、日志（SCA 56.2 s；SCA-MS 112.5 s；W-opt 114.3 s；summarize 0.2 s；workers 5，避免内存不足）。 |

### 1.2 同 h / 同 ρ / 同 P_tx 口径

- 480 步的 `h` 全部来自 `zhao_orig_fixed/cache.npz`（每步一个 4×8 复 Rayleigh 实现，`||h_k||²=γ0_k`；γ0 均值 32.75 dB、范围 14.25–59.82 dB；γ0 在 episode 内恒定）。`gamma0/norm(h)` 误差沿用 `zhao_orig_fixed` 的 sanity（<1e−15）。
- 各方案 ρ 取**自己**标量 solver 的解（与 `zhao_orig_fixed` 完全一致，不混用）：
  - PSCom-RSMA+ / PSCom-RSMA(0.2) / PSCom-SDMA：ρ=[0.25×4] 全 480 步；P_comp=0.062 W（6.20%）、P_tx=0.938 W。
  - PSCom-NOMA：ρ=[0.7,0.7,0.7,0.25] 全 480 步；P_comp=0.035 W（3.50%）、P_tx=0.965 W。
  - NonSem：ρ=1 全 480 步；`ZhaoParams(M=8, p0=0.0)` ⇒ P_comp=0、P_tx=1.0 W；标量 NonSem 选中的 p_c_frac=0.4（`pc_nonsem`）。
- 同 h 的 MRT-realized（不作 W 优化）与标量 MRT 规划值一并记录/对照。**注意：`rsma02_wopt_plusinit` 的 MRT-realized 用 RSMA+ 的 pc 作 rho_c（364.37），不是 RSMA(0.2) 的 322.58**；正文对 RSMA(0.2) 只用主跑 322.58。

### 1.3 SCA 设置

- 统一：`zhao_sca.sca_solve / sdma_sca_solve / noma_sca_solve`（或等价良态 NOMA）`max_iter=30, tol=1e-4, patience=2, solver_tol=1e-6, solver='CLARABEL'`；RSMA/SDMA/NonSem：`margin_bps=1000, cmin_margin_bps=200`（SDMA `margin_bps=0`）；NOMA：`margin_bps=0, cmin_margin_bps=0`。
- 标准单起点：
  - RSMA-SCA：W0=`zhao_beam.mrt_realized(..., rho_c=0.5)`（与 `zhao_alg3_K4` 只 SCA-30 相同）。
  - SDMA-SCA：W0=等功率私有 MRT（`zhao_sca.sdma_sca_solve` 默认）。
  - NOMA-SCA 原始：`noma_sca_solve`，4 个确定性初值（best_mrt + mrt_weakest + sum_unit + sum_invsqrt），取可行且 Σc 最大者。
  - NonSem-SCA（补充）：`sca_solve` + `ZhaoParams(M=8, p0=0.0)`，ρ=1，W0=MRT-realized(rho_c=0.4)。
- 多起点 SCA（主基线；每起点**独立 problem 对象**，避免 warm-start 污染）：
  - RSMA-SCA-MS：MRT W0，rho_c ∈ {0.5, 0.2, 0.3}，3 起点取最优（全部 480 步 3/3 可行）。
  - SDMA-SCA-MS：5 起点 = 等功率私有 MRT + ZF 私有波束（`H^H(HH^H)^{-1}` 列归一化到 Ptx/K）+ 3 个复高斯随机私有波束（归一化到 Ptx），取可行最优。
  - NonSem-SCA-MS：MRT W0，rho_c ∈ {0.4, 0.2, 0.1}，3 起点取最优。
  - NOMA-SCA：良态 max-min SCA 单起点（best-MRT 初值）；与 4 起点 `noma_sca_solve` 退化值无关，见 §2.3。

### 1.4 W-opt 设置

- 与 `zhao_orig_fixed` 完全相同：**4 restarts × 300 Adam**（1 个 MRT 初值 + 3 个随机方向；lr=0.02 余弦退火到 0.0004，pen=300，margin=2e−4；全不可行才 20× 罚权 repair 一轮）；`opt_seed = 1000 + seed*100 + ep + 100000*t`，`ZhaoParams(M=8)`。
- **NonSem W-opt**：`ZhaoParams(M=8, p0=0.0)`（p_comp=0、P_tx=1.0 W），ρ=1，`rho_c_init=pc_nonsem=0.4`（标量 NonSem 选中的 p_c_frac）；W=(K+1,M) 公共+私有波束。
- **RSMA(0.2) W-opt 主跑**：`ZhaoParams(M=8)`，ρ=`rho_rsma02`（全 0.25），P_comp=0.062 W、P_tx=0.938 W，`rho_c_init=0.2`。
- **RSMA(0.2) W-opt 等价性对照**：同上，但 `rho_c_init=pc_rsmaplus[i]`（RSMA+ 每步选中的 p_c=0.85–0.995），其余（ρ、h、opt_seed、预算）完全相同；用于验证与 RSMA+ W-opt 逐位相同。

---

## 2. 原设置 SCA 基线

### 2.1 标准单起点 SCA（zhao_sca 默认调用；含诊断）

| 方法 | Σc 均值±step std | seed std | median | min | max | feasible | cmin_ok | mean n_iter | converged | time s/step | p_c frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSMA-SCA**（单起点，rho_c=0.5） | 1279.69 ± 240.40 | 20.47 | 1258.68 | 227.16 | 1682.28 | 1.000 | 1.000 | 15.64 | 0.917 (440/480) | 0.1435 | 0.76% |
| **SDMA-SCA**（单起点，等私有 MRT） | 1161.72 ± 444.86 | 44.14 | 1264.19 | 182.46 | 1695.08 | 1.000 | 1.000 | 10.21 | 1.000 | 0.0536 | 0 |
| NOMA-SCA（原始 `noma_sca_solve`，4 起点；**数值失败，仅诊断**） | 276.52 ± 56.49 | 13.25 | 278.57 | 119.41 | 423.26 | 1.000 | 1.000 | 3.51 | 0.092 (44/480) | 0.0159 | 100% |
| **NOMA-SCA（良态 max-min SCA，`noma_sca_wc`）** | **295.93 ± 63.15** | 10.43 | 292.79 | 181.89 | 443.63 | 1.000 | 1.000 | 6.49 | 1.000 | 0.1243 | 100% |
| NonSem-SCA（单起点，补充） | 323.55 ± 60.24 | 5.19 | 318.49 | 67.85 | 426.71 | 1.000 | 1.000 | 11.33 | 0.979 (470/480) | 0.1195 | 0.46% |

- 全部方法 exact `feasible=1.000`、`c_min_ok=1.000`（NOMA-SCA 的 a 分配也全部可行）；`p_c frac` 为公共波束功率 / 发射总功率（RSMA 的 `p_c_frac` 很小，SCA 也把公共流压到接近 0；SDMA 恒 0；NOMA 恒 1）。
- **单起点失败/坏点**：
  - RSMA-SCA：5/480 步 `n_iter=0`（首解失败，值 227–464），converged 440/480；把这 5 步用 rho_c=0.2/0.3 的 MRT 重跑可恢复（见 §2.2）。
  - SDMA-SCA：480/480 收敛，但 97/480 步 Σc<1000、106/480 步低于 SDMA W-opt（最差 182–235，主要出现在 γ0 接近/较低的 episode，如 2001 ep3、2002 ep2、2003 ep0）；单起点等私有 MRT 陷入对称/坏局部点。
  - NonSem-SCA：5/480 步首解失败（67.85–92.4），其余正常。
- **与 RSMA-SCA 参考 1286.79 的关系**：参考值来自 `zhao_alg3_K4` 的 16 个独立 episode（每 episode 一个 h 重复 30 槽；ρ=0.25、W0=MRT rho_c=0.5、SCA-30、100% 收敛）。本轮在 480 个不同 h 上重跑同设置单起点得 1279.69（−0.55%），差异来自 5 个首解失败步 + h 抽样；多起点得 1293.90（+0.55%）。**均与 1286.79 同量级，不构成结论冲突。**

### 2.2 多起点 SCA（主基线；修复单起点坏点后）

| 方法 | 起点 | Σc 均值±step std | seed std | median | min | max | feasible | cmin_ok | mean n_iter | converged | time s/step | p_c frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSMA-SCA-MS** | MRT rho_c=0.5/0.2/0.3（3 起点） | **1293.90 ± 220.81** | 24.91 | 1265.07 | 866.27 | 1695.04 | 1.000 | 1.000 | 10.30 | 1.000 | 0.4041 | 0.022% |
| **SDMA-SCA-MS** | MRT + ZF + 3 random（5 起点） | **1294.25 ± 220.62** | 24.64 | 1265.08 | 866.26 | 1695.08 | 1.000 | 1.000 | 11.74 | 1.000 | 0.3054 | 0 |
| **NonSem-SCA-MS**（补充） | MRT rho_c=0.4/0.2/0.1（3 起点） | 327.07 ± 55.25 | 6.21 | 319.91 | 220.10 | 427.44 | 1.000 | 1.000 | 10.18 | 0.996 (478/480) | 0.3696 | 0.009% |
| **NOMA-SCA**（良态，单起点） | best-MRT | 295.93 ± 63.15 | 10.43 | 292.79 | 181.89 | 443.63 | 1.000 | 1.000 | 6.49 | 1.000 | 0.1243 | 100% |

- 多起点后 RSMA-SCA 与 SDMA-SCA 的 **min 均从 227/182 抬到 866**，中位相同（1265.07/1265.08），seed std 分别 24.91/24.64，分布几乎逐点相同；`rsma_sca_ms − sdma_sca_ms` 均值差 **−0.34 Mbps（−0.03%）**，8/472 步 RSMA 更高（其余 472 步 SDMA 略高；seed 级配对 p=0.121）→ **统计上打平**。
- 多起点把单起点 RSMA 从 1279.69 提到 1293.90（+1.11% 均值，448 步更好、0 更差、32 相等），把单起点 SDMA 从 1161.72 提到 1294.25（+11.41% 均值；412 步更好、68 相等）。
- NonSem-SCA-MS 327.07 与 NonSem W-opt 324.64 接近（+0.79% 配对，442/480 更好；见 §3）。

### 2.3 NOMA-SCA 的数值问题与良态等价实现（必须写）

- **原始 `noma_sca_solve`（(43) 的 β/δ 形式）**：在 K=4/M=8、γ0 可达 60 dB 的原设置下，`NOMASCAProblem` 的初始点 `beta=sigma2=1`、`delta=|h^H w0|²~1e4–1e5`，CLARABEL 出现 `InsufficientProgress`/`SolverError`；**369/480 步首解失败（n_iter=0）**，仅 **44/480 步收敛（9.2%）**，均 n_iter 3.51；返回值退化为 4 个 MRT 初值/部分迭代中的最好者，均值 **276.52**。`NOMASCAProblemZ` 在该设置也不可行（当前点 (42) 违约 ~6e3）。**因此不能把 276.52 当作 NOMA-SCA 结果。**
- **良态等价 NOMA-SCA（`_noma_wc_sca_solve`，新脚本内实现）**：NOMA 无私有流，`r_k = B/ln2 · ln(1+|h_k^H w0|²)`；用凸下界
  `|z_k|² ≥ 2 Re(z_{k0}^* z_k) − |z_{k0}|²`，`ln(1+x)` 递增 ⇒ `r_k ≥ B/ln2 · ln(1 + 2 Re(z_{k0}^* z_k) − |z_{k0}|²)`；
  每轮解 `max t  s.t. t ≤ B/ln2 · ln(1 + 2Re(z_{k0}^* z_k) − |z_{k0}|²),  ||w0||²≤P_tx,  t ≥ Σ cmin·ρ + 1e-3 Mbps`（Clarabel，≤30 轮，tol=1e−4，patience=2），初值=best-MRT；解出 w0 后用 `evaluate_noma` 精确重算。由于 NOMA 的 a 分配把余额全给 1/ρ 最大者（ρ_min=0.25，即用户 3），Σc 是 r_0c 的严格增仿射函数，故 max-min t 与 max Σa/ρ 等价。
- 结果：**295.93 ± 63.15**，100% 收敛、100% 可行；与 NOMA W-opt 295.94 的配对均值差 **−0.012 Mbps（−0.01%）**，中位 +0.008 Mbps，397/29/54（better/worse/equal），ratio 1.0000，seed p=0.581；与 NOMA MRT-realized 224.26 比 +71.67 Mbps（1.32×）。
- 与第十四批 V2X-LOS 的 NOMA-SCA 失败记录一致；本轮把该问题在 K=4 原设置下用良态等价模型解决，并校验与 NOMA W-opt 几乎完全重合。

### 2.4 配对差（480 步；seed_t 为 4 个 seed 均值的配对 t）

| 配对 | Δmean (Mbps) | Δmedian | 平均 gain% | 更好/更差/相等 | 均值比 | seed t | seed p |
|---|---:|---:|---:|---|---:|---:|---:|
| **RSMA-SCA-MS − SDMA-SCA-MS** | **−0.34** | **−0.01** | −0.03% | 8 / 472 / 0 | 0.9997 | −2.14 | 0.121 |
| RSMA-SCA-MS − NOMA-SCA | +997.97 | +984.41 | +351.4% | 480 / 0 / 0 | 4.372 | 58.80 | 1.1e−5 |
| SDMA-SCA-MS − NOMA-SCA | +998.31 | +984.42 | +351.5% | 480 / 0 / 0 | 4.374 | 59.29 | 1.1e−5 |
| RSMA-SCA-MS − RSMA+ W-opt | +7.28 | +1.70 | **+0.55%** | 369 / 111 / 0 | 1.0057 | 5.63 | 0.0111 |
| SDMA-SCA-MS − SDMA W-opt | +14.55 | +1.72 | **+1.22%** | 468 / 12 / 0 | 1.0114 | 15.23 | 6.1e−4 |
| **NOMA-SCA − NOMA W-opt** | **−0.012** | +0.008 | **−0.01%** | 397 / 29 / 54 | 1.0000 | −0.62 | 0.581 |
| NonSem-SCA-MS − NonSem W-opt | +2.43 | +0.41 | +0.79% | 442 / 38 / 0 | 1.0075 | 9.81 | 0.0023 |
| RSMA-SCA-MS − RSMA-SCA（单） | +14.21 | +0.96 | +4.38% | 448 / 0 / 32 | 1.0111 | 4.57 | 0.0196 |
| SDMA-SCA-MS − SDMA-SCA（单） | +132.53 | 0.00 | +45.13% | 412 / 0 / 68 | 1.1141 | 8.12 | 0.0039 |
| RSMA-SCA（单） − SDMA-SCA（单） | +117.98 | −0.67 | +44.05% | 100 / 380 / 0 | 1.1016 | 7.79 | 0.0044 |
| RSMA-SCA（单） − RSMA+ W-opt | −6.93 | −0.06 | −0.44% | 223 / 257 / 0 | 0.9946 | −2.32 | 0.103 |
| SDMA-SCA（单） − SDMA W-opt | −117.98 | +1.60 | −11.93% | 374 / 106 / 0 | 0.9078 | −7.10 | 0.0058 |
| NOMA-SCA（原始） − NOMA-SCA（良态） | −19.41 | −9.78 | −6.14% | 17 / 405 / 58 | 0.9344 | −6.50 | 0.0074 |

- **关键**：单起点 `RSMA-SCA − SDMA-SCA` 的 +44% 均值（中位 −0.67）完全由 SDMA 单起点坏点造成；多起点后两者差 −0.03%。**不能据单起点均值说"SCA 后 RSMA 显著高于 SDMA"。**
- 多起点 SCA 略高于 4×300 W-opt（RSMA +0.55%、SDMA +1.22%、NonSem +0.79%）符合"SCA 多起点 vs W-opt 4×300 是不同数值路径"的预期；NOMA-SCA 与 NOMA W-opt 几乎相同（−0.01%）。

### 2.5 与 RSMA-SCA 1286.79、W-opt、标量 MRT 的对照总表（480 步）

| 方案 | 标量 MRT（规划/rollout） | 真-h MRT-realized | 单起点 SCA | **多起点 SCA（主）** | **W-opt (4×300)** | SCA-MS/W-opt |
|---|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 508.02 / 507.51 | 364.37 | — | —（参考：RSMA-SCA 1286.79，16 h） | **1286.62** | — |
| PSCom-RSMA(0.2) | 353.94 / 353.58 | 322.58 | 1279.69 | **1293.90**（ρ=0.25） | **1285.03**（+init 1286.62） | 1.0057 |
| PSCom-SDMA | 294.77 / 294.47 | 320.61 | 1161.72 | **1294.25** | **1279.70** | 1.0114 |
| PSCom-NOMA | 309.58 / 308.20 | 224.26 | 276.52（原始失败）/ **295.93（良态）** | **295.93**（良态） | **295.94** | 1.0000 |
| NonSem | 98.48 / 98.48 | 81.51 | 323.55 | **327.07**（补充） | **324.64** | 1.0075 |

- 标量 MRT 数字为 `zhao_orig_fixed` 的 480 步规划/rollout（RSMA(0.2) rollout 353.58 见第十六批；RSMA-SCA 1286.79 为 `zhao_alg3_K4` 16 独立 h 的 SCA-30）。
- **本批同 480 h 的 MRT-realized**：RSMA(0.2) 322.58、SDMA 320.61、NOMA 224.26、NonSem 81.51；RSMA-SCA 的 rho_c=0.5 MRT-realized 327.47（与 `zhao_alg3_K4` 的 310.80 是不同 h 抽样）。
- 排序：
  - 标量 MRT：RSMA+ 507.51 > RSMA(0.2) 353.58 > NOMA 308.20 > SDMA 294.47 > NonSem 98.48。
  - 公平 W-opt：RSMA+ 1286.62 ≈ SDMA 1279.70 >> NOMA 295.94；NonSem 324.64（介于 NOMA 与 SDMA，远低 RSMA/SDMA）。
  - 公平 SCA（多起点）：RSMA-SCA 1293.90 ≈ SDMA-SCA 1294.25 >> NOMA-SCA 295.93；NonSem-SCA（补充）327.07。
- **结论不变：V6 仍 FAIL**（W 优化/SCA 后 RSMA 与 SDMA 打平、NOMA 远低；不是原文 "RSMA 最高、NOMA 略低、SDMA 紧随"）。V4 的补齐只是把"三基线同一优化框架"补齐，并不制造 V6 的排序。

---

## 3. NonSem W-opt（原设置）

- 口径：ρ=1、`ZhaoParams(M=8, p0=0.0)` ⇒ p_comp=0、P_tx=1.0 W；W 为 (K+1,M)=5×8 公共+私有波束；`rho_c_init=pc_nonsem=0.4`；4×300 Adam、同 h、`opt_seed` 同式；`repair` 全程 0 次。
- 同 h MRT-realized（ρ=1、rho_c=0.4、MRT 等功率、w0 在 K 个 MRT 目标中取 Σc 最大）：**81.51 ± 15.59**（480 步 step std；seed std 1.04；min 48.99、max 135.19；`feasible/cmin=1.0`）。
- 标量 NonSem 规划值 **98.48 ± 0.94**（×10⁶ bps；=9.848e7 bps，与第十六批 9.8480×10⁷ 一致）。

| 指标 | NonSem W-opt |
|---|---:|
| Σc 均值 ± step std | **324.64 ± 55.05** |
| seed std（4 seeds） | **6.23** |
| median / min / max | 318.83 / 217.23 / 426.92 |
| feasible / c_min_ok | **1.000 / 1.000**（480/480） |
| repair count | 0 |
| 平均耗时 | 0.383 s/step |
| 平均公共功率占比 p_c frac | **0.71%**（0.00706） |
| 平均总功率 / P_tx | 1.000 W / 1.000 W |
| W-opt / 标量（98.48） | **3.297×**（+229.42%，480/480 步提升） |
| W-opt / MRT-realized（81.51） | **3.983×**（+309.44%，480/480 步提升） |
| 与 RSMA+ W-opt（1286.62）比 | 0.252×（−74.8%） |
| 与 SDMA W-opt（1279.70）比 | 0.254×（−74.6%） |
| 与 NOMA W-opt（295.94）比 | **1.097×**（+13.34%，300/180 步，seed p=0.0365） |

- **机制**：W-opt 把 NonSem 的公共功率占比压到 0.71%（与 RSMA+ W-opt 的 0.71% 同样小），解基本退化为"4 条私有波束"（但权重为 1/ρ=1）；因此约 324.6 Mbps = SDMA W-opt 1279.7 的约 1/4，符合 ρ=1 无语义压缩（SDMA W-opt 的 1/ρ=4 放大）。比 NOMA W-opt 高 13.3% 是因为 NOMA 只有一条公共波束，而 NonSem 有 4 条私有波束+公共波束（虽然公共流几乎关闭）。
- **同框架补充**：NonSem-SCA（`sca_solve` + p0=0, ρ=1）单起点 323.55、3 起点 327.07（100% 可行）；与 NonSem W-opt 324.64 差 +0.79%（多起点配对，442/480 更高，seed p=0.0023）——SCA 与 W-opt 在同一量级，进一步说明 NonSem 的 W 优化已到位。
- 结论：**NonSem W-opt 324.64**，和 SDMA/RSMA W-opt 相差约 4×，符合"无压缩、无语义增益"；不能把它与 RSMA+ W-opt 直接比排序而不看 ρ。

---

## 4. RSMA(0.2) W-opt（原设置）

- ρ=`rho_rsma02`=[0.25,0.25,0.25,0.25] 全 480 步（与 RSMA+ 的 ρ 完全相同）；P_comp=0.062 W（6.20%）、P_tx=0.938 W。
- 主跑：`rho_c_init=0.2`（对应 `solve_coord(pc=0.2)` 的标量解）；4×300 Adam；同 h/opt_seed；`repair=0`。
- 同 h MRT-realized（rho_c=0.2）：**322.58 ± 4.24**（与 `zhao_orig_fixed/mrt_realized_rsma02_summary.json` 的 322.581 一致）；标量规划 **353.94**（rollout 353.58）。

| 指标 | RSMA(0.2) W-opt（主跑） | RSMA(0.2) W-opt（RSMA+ init，等价性对照） | RSMA+ W-opt（参考） |
|---|---:|---:|---:|
| Σc 均值 ± step std | **1285.03 ± 219.48** | **1286.62 ± 217.72** | 1286.62 ± 217.72 |
| seed std | 24.52 | 22.86 | 22.86 |
| median / min / max | 1261.68 / 859.46 / 1693.50 | 1263.49 / 868.54 / 1692.69 | 1263.49 / 868.54 / 1692.69 |
| feasible / c_min_ok | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| repair | 0 | 0 | 0 |
| 平均耗时 | 0.357 s/step | 0.350 s/step | 0.728 s/step（旧记录） |
| 平均 p_c frac | 0.62% | 0.71% | 0.71% |
| W-opt / 标量（353.94） | 3.631× | 3.635× | 2.533×（对 RSMA+ 标量 508.02） |
| W-opt / MRT-realized | 3.984×（对 322.58） | —（init 用 RSMA+ pc，MRT-realized=364.37） | 3.531×（对 364.37） |

- **同一问题**：两者 ρ 都是 [0.25×4]，p_comp/P_tx 相同，W-opt 目标只依赖 ρ 和 h（`rho_c` 只影响 MRT 初值），所以 `zb.optimize` 的优化问题完全相同。
- **逐位等价性验证**：`rsma02_wopt_plusinit` 用 RSMA+ 每步选中的 pc 作 `rho_c_init`，结果与 `zhao_orig_fixed` 的 `rsma_wopt_plus` 在 **480/480 步完全相同（Δ=0.00，ratio=1.0000）**。这说明：**RSMA(0.2) W-opt 与 RSMA+ W-opt 是同一问题；应 ≈1286.6。**
- 主跑（rho_c_init=0.2）与 RSMA+ W-opt 的配对差：均值 **−1.60 Mbps（−0.13%）**，median 0.00，207/213/60，ratio 0.9988，seed p=0.155（不显著）；差异只来自 MRT 初值（0.2 vs 0.85–0.995）导致少数步落入不同局部点。**报告 RSMA(0.2) W-opt 可写 1285.03（主跑；与 RSMA+ 差 −0.13%），并注明同一问题、同 RSMA+ init 时精确复现 1286.62。**

---

## 5. V4 新判定（写入 `docs/复现验收-V1-V8.md` 的 V4 行）

- **新判定：PASS（交付项全部完成；2 条实现 caveat）**。
- 依据：原设置 SDMA-SCA（多起点 1294.25；单起点 1161.72 诊断）、NOMA-SCA（良态等价 295.93；原始 `noma_sca_solve` 数值失败 276.52 仅诊断）、NonSem W-opt（324.64；补充 NonSem-SCA-MS 327.07）、RSMA(0.2) W-opt（1285.03；同 RSMA+ init 逐位 1286.62）全部完成；同 h / 同方案 ρ / 同 P_tx、480 步、同一 W-opt 4×300 预算；W-opt 与 SCA 的公平对照数字齐备。
- **残余 caveat（不否定 V4 PASS，但必须写进论文/答辩）**：
  1. ρ 固定为各方案**自己的标量 solver 解**（RSMA+/RSMA(0.2)/SDMA 0.25、NOMA [.7,.7,.7,.25]、NonSem 1），与既有 W-opt 同口径；**未做 W/SCA 与 ρ 的联合交替重优**。因此这是"同 W/SCA 框架 + 各自 ρ（标量解）"的公平对照，不是原 Algorithm 3 的联合 ρ 最优。
  2. **NOMA-SCA 不是 `zhao_sca.noma_sca_solve` 的返回值**：后者在 K=4/M=8 高 SNR 下 CLARABEL 数值失败；本轮用等价良态 max-min SCA（`noma_sca_wc`）并验证其与 NOMA W-opt 均值 −0.01%（p=0.581）。如果严格要求"必须调用 `noma_sca_solve` 且得到有效 SCA"，那这一项只能算"数值失败、等价替换"；按 lead 的"完成即 PASS"口径记 PASS，但请保留此说明。
  3. SDMA-SCA / RSMA-SCA 单起点有局部坏点（SDMA 106/480 步低于 W-opt，RSMA 5/480 首解失败）；主表用多起点 SCA。若审稿人要求"单起点 `sdma_sca_solve` 的字面均值"，则是 1161.72，而不是 1294.25。
- **V4 PASS 不改变 V6 FAIL**：公平 SCA/W-opt 下 RSMA≈SDMA>>NOMA；标量 MRT 的 RSMA+ > NOMA > SDMA 仅在标量口径成立。

---

## 6. 局限与诚实声明

1. **480 h vs 16 h**：`zhao_orig_fixed/cache.npz` 是 480 个不同 h（每步独立抽）；`zhao_alg3_K4` 是 16 个独立 episode（30 槽复用同一 h）。因此 RSMA-SCA 参考 1286.79（16 h）与我们的单起点 1279.69 / 多起点 1293.90 有 ±0.5% 的抽样/初值差异，属于同分布不同实现，不是矛盾。MRT-realized 也有同样差异（310.80 vs 327.47，rho_c=0.5 对应值）。
2. **4 seeds（n=4）**：seed 级配对 t 功效低；报告 p 值需谨慎，主要看均值/中位/逐点差值。全 480 步的 step 级配对存在伪重复（gamma0 在 episode 内恒定、h 每步不同）；本文以 seed 级 p 为主。
3. **SCA 是局部方法**：单起点/多起点都可能停在坏局部点；多起点 SCA 的 1294 是"多起点局部解"而非全局最优；W-opt 4×300 也是多起点 Adam 局部解；两者 +1% 左右的差异不应解读为 SCA 系统性优于 W-opt。
4. **NOMA-SCA 的良态替换**：`noma_sca_wc` 是 max-min 速率 SCA，不含 (43) 的 β/δ 变量，也没有 `a_sca` 安全裕度（用闭式最优 a）；它与 NOMA W-opt 几乎一致（−0.01%），是有效基线，但**不能称为 eq.(43) NOMA-SCA 的直接数值实现**。原始 `noma_sca_solve` 的结果已在 `bench_sca.csv` 的 `noma_sca` 行与 §2.3 如实记录。
5. **W-opt 预算**：4×300 与 `zhao_orig_fixed` 相同；未做 8×600 核对（既有 SDMA/RSMA+ 的预算核对显示 8×600 差异 ~1%，方向不变）。NonSem 的 324.64 与 SDMA 1279.70 的比值主要由 ρ=1 vs 0.25 决定，与预算无关。
6. **NonSem 的 p0=0** 是定义（无语义压缩）；其 W-opt 的 `rho_c_init=0.4` 只是初值，公共功率可自由优化到 0.71%。不要把它与 PSCom 的 p_comp 混淆。
7. **未做**：W/SCA 与 ρ 的联合交替（Algorithm 3）针对 SDMA/NOMA/NonSem 的推广、NonSem 的多 p_c 网格 W-opt、Fig.10 的 SCA/W-opt 口径；这些仍属后续工作。
8. **V4 判定口径**：按 lead 指示"SDMA/NOMA SCA、NonSem W-opt、RSMA(0.2) W-opt 都完成 → PASS"给 PASS；若按规格原文"W 都优化、ρ 也各自优化"的严格联合最优口径，则 ρ 未联合重优这一条仍是 caveat。两种表述都已在 V4 行与本文写明。

---

## 7. 产物与复现命令

在 `E:\Graduation_project\mid-term\code` 下（`$env:PYTHONIOENCODING='utf-8'`）：

```powershell
$py = 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'
& $py scripts\zhao_orig_sca_fair.py --stage sca    --workers 5 --sca-chunk 20    # 单起点 SCA（含 noma_wc）：56 s
& $py scripts\zhao_orig_sca_fair.py --stage sca_ms --workers 5 --sca-chunk 20    # 多起点 SCA：112 s
& $py scripts\zhao_orig_sca_fair.py --stage wopt   --workers 5 --wopt-chunk 20   # NonSem / RSMA(0.2) W-opt：114 s
& $py scripts\zhao_orig_sca_fair.py --stage summarize                             # 汇总 + 配对：<1 s
# 或一键（--workers 5 更稳；10 曾因内存/并发 BrokenProcessPool）：
& $py scripts\zhao_orig_sca_fair.py --stage all --workers 5 --sca-chunk 20 --wopt-chunk 20
# smoke（8 步）：--stage all --max-steps 8 --workers 5 --sca-chunk 8 --wopt-chunk 8 --tag zhao_orig_sca_fair_smoke
```

**关键数字出处**：
- SCA 单起点 / 多起点：`summary_sca.csv`、`bench_sca.csv`、`bench_sca_ms.csv`、`paired_diff.csv`、`summary_by_seed.csv`、`summary.json`。
- W-opt：`summary_wopt.csv`、`bench_wopt.csv`、`summary_wopt_reference.csv`、`paired_diff.csv`。
- 既有参考：`results/zhao_orig_fixed/{cache.npz,summary.csv,bench.csv,mrt_realized_rsma02_summary.json}`；`results/zhao_alg3_K4/summary.csv`（1286.79）；`results/zhao_orig_fixed/summary.csv`（RSMA+ 1286.62、SDMA 1279.70、NOMA 295.94）。
- V4 更新：`docs/复现验收-V1-V8.md` 的 V4 行（本轮同步修改）。
