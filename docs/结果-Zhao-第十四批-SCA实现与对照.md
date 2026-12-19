# 结果-Zhao-第十四批：SCA 式(43)/Algorithm 2 的 cvxpy 实现与同 h/同 ρ 对照

> 日期：2026-12-19。对象：Zhao et al., *Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA*, IEEE TCOM 73(9), 2025，§III-B 式(43) 与 Algorithm 2。
> 新增代码：`code/src/zhao_sca.py`、`code/scripts/zhao_sca_bench.py`；未修改 `src/zhao.py`、`src/zhao_beam.py`、`src/zhao_env.py`，未 commit。
> 环境：`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`（Python 3.10.22，numpy 2.2.6，cvxpy 1.7.5，Clarabel 0.11.1，torch 2.14.1+cpu）。
> 结果目录：`code/results/zhao_sca_smoke/`（单步）、`code/results/zhao_sca_K8/`（旧 UMa-NLOS 低 SNR 480 步对照）、`code/results/zhao_sca_K8_v2x/`（**V2X-LOS 主场景 480 步**）；日志 `zhao_sca_K8_stdout.log`、`zhao_sca_K8_v2x_stdout.log`。
>
> **数据口径更正（重要）**：经 lead 核对，`results/zhao_beam_K8_full/channels.npz` 是**旧 UMa-NLOS**（低 SNR：γ0 均值 17.66 dB、min −13.9 dB），并非主表 V2X-LOS。§2–§4、§7 保留它作为**低 SNR 场景 SCA 对照**（它本身提供"低 SNR 下 RSMA-SCA 仅比 SDMA-SCA 高 16.2%"的证据）；主场景 **V2X-LOS 的正式 480 步对照**改用 `results/zhao_beam_fair/cache.npz`（γ0 范围 33.93–56.20 dB、均值 43.48 dB；480 步 4 seed 同时间索引），见 **§5**。

## 0. 一句话结论

1. **真正实现了 (43) + Algorithm 2 的 cvxpy/Clarabel SCA**：`prob.is_dcp()=True`（模块内 `assert`），且经实部/虚部拆分与变量归一化后 `is_dpp()=True`；每解一次 (43) 仅 ~5–20 ms，30 轮单步 ~0.3 s。单步（seed 2000 ep0 t0）从 MRT-realized 72.09 Mbps 经 30 轮 SCA 到 **428.78 Mbps**，逐轮精确 Σc 全部可行（`feasible=True`，`a_slack` ≥ 1.1e-3 Mbps，功率 1.000000 W）。
2. **低 SNR（旧 UMa-NLOS）480 步的 Q1 实测**：RSMA-SCA 372.28±125.66 vs W-opt 373.52±126.19（当前环境重算 4×300），均值 −0.29%、中位差 −0.02 Mbps、SCA 好 222/480；W-opt 8×600 子集只比 4×300 高 0.11%，SCA 从 W-opt8 热启动不再提升（+0.01%），说明 **给足预算的 W-opt 已接近 SCA 的局部固定点**；两者总体打平，大偏差来自局部最优（SCA 最差 −26.2%，最好 +17.8%）。详见 §3.4。
3. **低 SNR 的 SDMA/NOMA-SCA**：单步 RSMA-SCA 428.78 vs SDMA-SCA 419.57（仅高 2.2%）；480 步 SDMA-SCA 320.53 vs RSMA-SCA 372.28（均值 +16.1%，中位差 +10.50 Mbps / +2.69%，RSMA 好 452/480，SDMA 好 28/480）；NOMA-SCA 10.21 vs NOMA-MRT 5.79 Mbps。**W 优化后 SDMA 大幅追近 RSMA**，但均值上 RSMA 仍领先 ~16%。
4. **V2X-LOS 主场景 480 步（§5，`zhao_beam_fair/cache.npz`）**：RSMA-SCA **1750.21±170.29** vs W-opt **1724.58**（均值 +1.49%、中位配对差 −7.52 Mbps / −0.41%，SCA 好 230/480；分布很宽：p05 −276、p95 +334，最差 −84.6%、最好 +38.4%）；SDMA-SCA **1526.53±114.89** vs W-opt 1430.24（+6.73% 均值、中位 +4.31%，SCA 好 355/480）；NOMA-SCA 首解全部失败，退化为 best-MRT **421.04** vs W-opt 469.74（−10.37%）。**RSMA-SCA 对 SDMA-SCA 仍领先 +14.65%（均值比 1.1465，中位比 1.152，465/480 步更高；W-opt 口径比值 1.2058）**；对 NOMA 为 4.16×。即：V2X-LOS 下 W 优化后 SDMA 把差距从 W-opt 的 ~20.6% 缩到 ~14.7%，但没有追平；RSMA 的领先仍明确。
5. **必须记录的两处实现细节**：(a) (42) 必须写带系数 2 的一阶 Taylor（`rhs <= lhs`）；(b) 原始复变量+默认 Clarabel tol 会在本算例上 `InsufficientProgress`/`NumericalError`，且 `cvxpy` 对复参数会强制 `EvalParams` 使 DPP 缓存失效——本实现用 Mbps 缩放、α/β/γ/δ 归一化、W 实虚部拆分、实参数 DPP 复用解决。另：存档的 W-opt 4×300 结果 428.545 与当前 torch 2.14.1 重算的候选 428.542 相符但该候选在当前环境 a 约束违约 5.62 bps；当前环境 `zb.optimize` 会选严格可行的 425.197。主表因此**在当前环境重算 480 步 W-opt(4×300)** 作为主对照，同时保留旧记录作参考（见 §3.3）。

---

## 1. 实现：`code/src/zhao_sca.py`

### 1.1 式(43) 的 cvxpy 模型

固定 $\rho$、$h$、$B$、$\sigma^2$、$P_{\max}$、$P_{\rm comp}$、$c_{\min}$，每轮解

$$
\begin{aligned}
\max_{a,W,\alpha,\beta,\gamma,\delta}\ &\sum_k \frac{1}{\rho_k}\big[a_k+\frac{B}{\ln 2}\ln(1+\gamma_k)\big]\\
\text{s.t.}\ &\sum_{k=0}^{K}\|w_k\|^2\le P_{\max}-P_{\rm comp},\tag{43a}\\
&\sum_i a_i\le \frac{B}{\ln 2}\ln(1+\delta_k),\ \forall k,\tag{43b}\\
&\frac{a_k+\frac{B}{\ln2}\ln(1+\gamma_k)}{\rho_k}\ge c_{\min,k},\ \forall k,\tag{43c}\\
&\text{(34)(37)(40)(42)},\quad a,\alpha,\beta,\gamma,\delta\ge0.\tag{43e}
\end{aligned}
$$

其中 (34)(37)(40)(42) 按原文：

- (34) $\sum_{i\ne k}|h_k^H w_i|^2+\sigma^2\le\alpha_k$；
- (37) $\Re(h_k^H w_k)\ge\sqrt{\gamma_k^{(i)}\alpha_k^{(i)}}+\frac12\sqrt{\frac{\gamma_k^{(i)}}{\alpha_k^{(i)}}}(\alpha_k-\alpha_k^{(i)})+\frac12\sqrt{\frac{\alpha_k^{(i)}}{\gamma_k^{(i)}}}(\gamma_k-\gamma_k^{(i)})$；
- (40) $\sum_{i=1}^K|h_k^H w_i|^2+\sigma^2\le\beta_k$；
- (42) $2\Re\big((h_k^Hw_0^{(i)})^*h_k^Hw_0\big)-|h_k^Hw_0^{(i)}|^2\ \ge\ \frac14\big[(\delta_k+\beta_k)^2-2(\delta_k^{(i)}-\beta_k^{(i)})(\delta_k-\beta_k)+(\delta_k^{(i)}-\beta_k^{(i)})^2\big]$（**带系数 2**；原文抽取 L1026–1030 的中间项前缺 2，按一阶 Taylor 必须为 2；若不带 2 当前点不满足 (42)，SCA 会失去可行性与单调性）。

实现里把 (37) 写成等价齐次式（Taylor 展开常数项相消）：$\Re(h_k^Hw_k)\ge \frac12\sqrt{\gamma_k^{(i)}/\alpha_k^{(i)}}\,\alpha_k+\frac12\sqrt{\alpha_k^{(i)}/\gamma_k^{(i)}}\,\gamma_k$。

### 1.2 初值、迭代与停止

- 初值 $W^{(0)}$：`zhao_beam.mrt_realized(gamma0,h,rho,rho_c=0.2)`，即真实 h 上的 MRT 等功率（$p_c=0.2P_{\rm tx}$、私有等功率、$w_0$ 对准使精确 $\sum c$ 最大的用户 j）。单步 seed2000 t0 的 j=6，初始 Σc=72.0916 Mbps。
- 初值松弛：$\alpha_k^{(0)}=\sum_{i\ne k}|h_k^Hw_i^{(0)}|^2+\sigma^2$，$\beta_k^{(0)}=\sum_i|h_k^Hw_i^{(0)}|^2+\sigma^2$，$\gamma_k^{(0)}=|h_k^Hw_k^{(0)}|^2/\alpha_k^{(0)}$，$\delta_k^{(0)}=|h_k^Hw_0^{(0)}|^2/\beta_k^{(0)}$，均取 $\max(\cdot,10^{-12})$ 防除零（单步实际最小 $\gamma^{(0)}=4.67\times10^{-3}$，$\delta^{(0)}=3.46\times10^{-3}$，本就 >0）。
- $a^{(0)}$ 不参与迭代初值（(43) 中 a 是变量）；仅为记录用精确闭式 a。逐轮用 (43) 解出的 $W,\alpha,\beta,\gamma,\delta$ 作为下一轮线性化点（Algorithm 2 原意；不把 α/β/γ/δ 强行回代为精确紧值，以保持当前点对下一轮 (43) 可行与凸目标单调非降）。
- 停止：每轮用式(4)(5) 从 $W$ 精确重算 $r_k^c,r_k^p$、闭式 $a$（`ZhaoParams.optimal_a`）与精确 $\sum c$；当 (43) 凸目标与精确 $\sum c$ 的相对变化**同时** < $10^{-4}$ 连续 2 轮，或达到 `max_iter=30` 停止。返回所有轮中"精确可行且 Σc 最大"的迭代点（实际几乎都是末轮；smoke 为第 30 轮）。
- 精确评估函数 `evaluate_rsma` 在 $\sigma^2=1$ 时与 `zhao_beam.evaluate_W` 的 `sum_c / r_0c / sum_a_lo / power_used` 逐项一致（smoke 验证 <1e-9）。

### 1.3 数值实现（为什么需要这些，以及 DCP/DPP 实测）

1. **速率用 Mbps**：$B_m=B/10^6=10$，$c_{\min,m}=0.2$，$a,\gamma,\delta$ 及目标都以 Mbps 建模；避免 $10^7$–$10^8$ 与 1 W 功率混在一起。
2. **变量归一化**：$\alpha=\alpha^{(i)}\tilde\alpha$，$\beta=\beta^{(i)}\tilde\beta$，$\gamma=\gamma^{(i)}\tilde\gamma$，$\delta=\beta^{(i)}\tilde\delta$。于是
   - (34)(40) 化为 `priv/α0 + σ²/α0 ≤ α̃`、`comm/β0 + σ²/β0 ≤ β̃`；
   - (37) 化为 $\Re(h_a^H w_k)\ge \frac12(\tilde\alpha+\tilde\gamma)$，$h_a=h_k/\sqrt{\gamma_0\alpha_0}$；
   - (42) 两边同除 $\beta_0^2$ 化为
     $$2\Re(h_z w_0)-\text{zsq}\ \ge\ \tfrac14[(\tilde\delta+\tilde\beta)^2-2(s_0-1)(\tilde\delta-\tilde\beta)+(s_0-1)^2],$$
     $s_0=\delta_0/\beta_0$，$\text{zsq}=|z_0|^2/\beta_0^2$，$h_z=\operatorname{conj}(z_0)h_k^H/\beta_0^2$。
   - 注意 $h_z$ 必须除 $\beta_0^2$（$z_0$ 的尺度是 $|z_0|=\sqrt{\delta_0\beta_0}$，线性项 $2\Re(\operatorname{conj}(z_0)h_k^Hw_0)$ 与 $|z_0|^2$ 同除 $\beta_0^2$）。调试中曾漏除一次 β0 导致 (42) 梯度错、SCA "看似"升到 429 但精确 a_feasible=False；修正后全部轮可行。
3. **W 实/虚部拆分 + 实参数**：`cvxpy` 对含复参数的 DPP 问题会插入 `EvalParams`（见 `cvxpy/reductions/solvers/solving_chain.py`），使 DPP 缓存失效；把 $W=W_r+jW_i$、$h=H_r+jH_i$ 全部写成实变量/实参数后，`prob.is_dcp()=True`、`prob.is_dpp()=True`，同一 `Problem` 可跨 30 轮、跨 480 步复用，Clarabel 每次仅 ~5–20 ms（首次编译 ~80–200 ms）。
4. **求解器**：Clarabel 0.11.1。直接复变量 + 默认 tol 在该算例上会停在 `InsufficientProgress`/`NumericalError`；归一化后设 `tol_gap_abs=tol_gap_rel=tol_feas=1e-6, max_iter=200`，并支持失败时 warm_start=False 重试、tol×10 兜底。实测 smoke 30 轮 solver 迭代数 19–24 次/轮，全部 `optimal`。目标 epigraph：$t_k\le \frac{B_m}{\ln2}\ln(1+\gamma_0\tilde\gamma_k)$，目标 $\sum (a_k+t_k)/\rho_k$，使目标在参数下保持 DPP。
5. **安全裕度**：(43b) 中 `sum a + 0.001 Mbps <= ...`（1000 bps），(43c) 中 `... >= (cmin+0.0002 Mbps) ρ_k`（200 bps）。原因：最优解常把弱用户钉在 cmin，且 $r_0^c$ 与 $\sum a^{lo}$ 贴得很近（smoke 末轮 slack 仅 ~1e-5 Mbps 量级），数值残差会使精确 `a_feasible` 假失败；加 1000 bps/200 bps 裕度后 smoke 31 个点全部 `feasible=True`，`a_slack` ≥ 1.1e-3 Mbps，对目标影响 <0.01 Mbps（远小于收敛容差 0.043 Mbps）。可用参数关闭。
6. **`is_dcp` 断言**：`RSMASCAProblem._finish_build()` 中 `if not self.prob.is_dcp(): raise AssertionError(...)`；SDMA/NOMA 同类。三个模型实测均为 `True/True`。
7. 每轮历史包含：`sca_obj_mbps`（凸目标值，(43) 的速率下界）、`sum_c_mbps`（精确重算）、`sum_c_sca_a_mbps`（用 SCA 的 a 与精确 r_p 诊断）、`a_slack_mbps`、`feasible/a_feasible/c_min_ok/power_ok`、`p_c_frac`、`wall_s`、`solver_iters`。smoke 的逐轮表见 §2.2；全量 480 步只汇总每步的轮数/收敛标志/末轮残差（`bench.csv`）。

### 1.4 文件与接口

- `channel_real(gamma0, rng=None, seed=0, M=4)`：与 `zhao_beam.make_channel(normalize=True)` 同公式、同 RNG 消耗顺序（实测逐元素一致 0 差）。
- `sca_solve(h, rho, B, sigma2, Pmax, Pcomp, cmin, ...)`：RSMA Algorithm 2；默认 `params=ZhaoParams()` 时 B/Pmax/cmin 可省略；`W0` 可传入热启动；`problem=RSMASCAProblem` 可跨步复用；返回含 `W, a(闭式), a_sca, c, r_c, r_p, alpha, beta, gamma, delta, sum_c, feasible, history, n_iter, converged, time_s, is_dcp, is_dpp`。
- `sdma_sca_solve(...)`、`noma_sca_solve(...)`、`evaluate_sdma/evaluate_noma`、`mrt_sdma/mrt_noma`：见 §6。
- `sca_solve_rho_coord(...)`：可选的外层 ρ 坐标搜索（每候选 rho 调 SCA；**本次未纳入主对照，也未跑正式数字**；它不等同原文 Algorithm 1/(18)/(24)(26)，不能称 Algorithm 3 复现）。
- `code/scripts/zhao_sca_bench.py smoke` / `bench`：复现命令与产物见 §9。

---

## 2. Smoke：旧 UMa-NLOS 低 SNR 批 seed 2000 ep0 t0（同 h、同 ρ）

### 2.1 同 h 同 ρ 对照（单步）

数据：`code/results/zhao_sca_smoke/smoke_summary.csv`（来自 `zhao_beam_K8_full/channels.npz`，旧 UMa-NLOS 低 SNR 批；V2X-LOS 主场景见 §5）。`rho=[0.25×7, 0.40]`，$P_{\rm comp}=0.1195$ W，$P_{\rm tx}=0.8805$ W，$c_{\min}=0.2$ Mbps。所有 sum_c 单位 Mbps。

| 方法 | Σc (Mbps) | feasible | c_min_ok | power (W) | p_c 占比 | 轮数/步数 | 耗时 (s) | 说明 |
|---|---:|---|---|---:|---:|---:|---:|---|
| MRT-legacy（标量式） | 71.839 | True | True | 1.00000 | 0.200 | – | – | 与存档 71.839130 一致 |
| MRT-realized（同 h） | 72.092 | True | True | 0.999999 | 0.200 | – | – | w0 对准 j=6 |
| W-opt 存档（4×300，旧 torch） | 428.545 | True* | True* | 1.00000 | 0.2056 | 4×300 | 3.483 | *当前环境复算该候选 a 违约 5.62 bps，见 §3.3 |
| W-opt 重算 4×300（当前环境） | 425.197 | True | True | 1.00000 | 0.1847 | 4×300 | 3.22 | 当前 torch 2.14.1 选严格可行候选；含首次 import 开销 |
| W-opt 重算 8×600（当前环境） | 428.962 | True | True | 1.00000 | 0.2121 | 8×600 | 0.649 | 同一 seed 的多起点更强预算 |
| **RSMA-SCA（Alg 2，从 MRT）** | **428.776** | **True** | **True** | 0.999999 | 0.2138 | **30 轮** | **0.309** | is_dcp=True, is_dpp=True；a_slack=+1.11e-3 Mbps |
| RSMA-SCA 从 W-opt8 热启动 | 428.962 | True | True | 1.000000 | 0.2121 | 3 轮（取初值 best_iter=0） | 0.102 | SCA 第 1 轮降到 428.77 后稳定，未超过 W-opt8；见 §5 |
| SDMA-SCA（仅私有流） | 419.573 | True | True | 0.999999 | 0 | 16 轮 | 0.091 | 从 76.932 → 419.573 |
| NOMA-SCA（仅公共流，3 初值取最优） | 2.323 | True | True | 0.999997 | 1.0 | 26 轮（对应初值 sum_invsqrt） | 0.208（3 初值合计） | r0c=0.611 Mbps；3/3 初值可行 |
| SDMA-MRT | 76.932 | True | True | 1.00000 | 0 | – | – | MRT 等私有功率 |
| NOMA-MRT | 1.600 | **False** | True | 1.00000 | 1.0 | – | – | 最优 MRT 方向 r0c=0.115 < Σcminρ=0.43 Mbps，不可行 |

结论（单步）：
- SCA 从 MRT 单起点 0.309 s 把 Σc 从 72.09 提到 428.78（5.95×），略高于当前环境同预算 W-opt(4×300) 425.20（+0.84%），略低于 W-opt(8×600) 428.96（−0.04%）；
- SCA 从 W-opt(8×600) 热启动不再提升（428.96→428.77 后稳定），提示 W-opt 给足预算时已到与 SCA 相同的局部点；
- SDMA-SCA 419.57 仅比 RSMA-SCA 低 2.15%，而 NOMA-SCA 2.32 Mbps 远低；同 h 下 SDMA 的 W 优化收益极大（76.93→419.57，5.45×），但 RSMA-SCA 仍领先。

### 2.2 RSMA-SCA 逐轮收敛（seed 2000 ep0 t0）

`code/results/zhao_sca_smoke/smoke_history_rsma.csv` 全表（wall_ms 为 `prob.solve` 的墙钟；首轮含 CVXPY 首次编译 ~78 ms；solver 内部约 5 ms/轮、19–24 次迭代）。`iter=0` 是 MRT 初值。

| iter | (43)凸目标 | 精确 Σc | feasible | a_slack (Mbps) | p_c 占比 | wall_ms | solver iters |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | – | 72.092 | True | +0.0371 | 0.2000 | 0 | – |
| 1 | 118.915 | 201.591 | True | +0.0053 | 0.0775 | 78.4 | 22 |
| 2 | 205.099 | 310.214 | True | +0.0018 | 0.0619 | 5.6 | 20 |
| 3 | 295.076 | 388.179 | True | +0.0014 | 0.0642 | 1.7 | 24 |
| 4 | 371.055 | 411.889 | True | +0.0016 | 0.0768 | 1.6 | 24 |
| 5 | 407.888 | 414.836 | True | +0.0018 | 0.0934 | 0.0 | 23 |
| 6 | 415.651 | 416.073 | True | +0.0019 | 0.1128 | 2.6 | 21 |
| 7 | 417.133 | 417.240 | True | +0.0020 | 0.1329 | 7.4 | 22 |
| 8 | 418.265 | 418.347 | True | +0.0019 | 0.1524 | 0.0 | 21 |
| 9 | 419.301 | 419.370 | True | +0.0018 | 0.1703 | 15.6 | 20 |
| 10 | 420.226 | 420.286 | True | +0.0017 | 0.1862 | 0.0 | 20 |
| 11 | 421.037 | 421.091 | True | +0.0016 | 0.1996 | 16.5 | 20 |
| 12 | 421.728 | 421.779 | True | +0.0015 | 0.2106 | 6.1 | 20 |
| 13 | 422.304 | 422.351 | True | +0.0014 | 0.2193 | 0.0 | 21 |
| 14 | 422.771 | 422.817 | True | +0.0014 | 0.2260 | 8.0 | 19 |
| 15 | 423.143 | 423.188 | True | +0.0013 | 0.2312 | 0.0 | 20 |
| 16 | 423.420 | 423.467 | True | +0.0013 | 0.2350 | 16.9 | 21 |
| 17 | 423.598 | 423.634 | True | +0.0012 | 0.2381 | 10.4 | 21 |
| 18 | 423.718 | 423.743 | True | +0.0012 | 0.2405 | 7.3 | 20 |
| 19 | 423.813 | 423.834 | True | +0.0012 | 0.2422 | 7.6 | 22 |
| 20 | 423.891 | 423.908 | True | +0.0012 | 0.2435 | 8.0 | 23 |
| 21 | 423.982 | 423.996 | True | +0.0012 | 0.2443 | 0.8 | 21 |
| 22 | 424.194 | 424.206 | True | +0.0012 | 0.2438 | 8.7 | 22 |
| 23 | 425.740 | 425.756 | True | +0.0015 | 0.2338 | 8.9 | 23 |
| 24 | 428.312 | 428.333 | True | +0.0012 | 0.2161 | 7.4 | 22 |
| 25 | 428.561 | 428.567 | True | +0.0011 | 0.2148 | 7.3 | 20 |
| 26 | 428.640 | 428.646 | True | +0.0011 | 0.2145 | 8.0 | 24 |
| 27 | 428.699 | 428.704 | True | +0.0011 | 0.2142 | 0.0 | 24 |
| 28 | 428.749 | 428.754 | True | +0.0011 | 0.2139 | 16.2 | 22 |
| 29 | 428.767 | 428.772 | True | +0.0011 | 0.2138 | 8.9 | 24 |
| 30 | 428.771 | **428.776** | True | +0.0011 | 0.2138 | 0.0 | 23 |

观察：
- 前 4 轮提升最快（72→412），随后是一个长平台（412→424，p_c 占比从 0.06 重新爬回 0.24），第 23–24 轮出现一次跃升（425.8→428.3），之后 <0.1 Mbps 收敛。这正是 SCA 的典型行为：rate 变量 γ、δ 与波束相位/功率需要多轮同步；首轮 (43) 凸目标 118.9 远低于精确 201.6（Taylor 松弛，下界保守），到末轮两者几乎相等（428.771 vs 428.776，gap 0.005 Mbps）。
- 31 个点全部 `feasible=True`、`c_min_ok=True`、`power_ok=True`；a_slack 始终 ≥1.1e-3 Mbps；功率 0.999999–1.000000 W；p_c 占比先降后升，最后稳定在 0.214 左右（说明该局部点以私有流为主，公共流仅覆盖弱用户 cmin 并补充少量速率；与既有 W-opt 的 p_c 占比 ~0.21 一致）。
- 最后一轮变化：|Δsurr|/surr=1.4e-5，|Δexact|/exact=1.5e-5（都 <1e-4），满足停止条件。逐轮精确 Σc 在本例单调不降；注意理论上 SCA 只保证 (43) 凸目标单调，精确 Σc 不保证严格单调（本实现取 best feasible 保险）。

---

## 3. 低 SNR 对照（旧 UMa-NLOS）：480 步（同 h、同 ρ）

### 3.1 协议

> **口径说明**：本节数据来自 `results/zhao_beam_K8_full/channels.npz`，是旧 UMa-NLOS 低 SNR 批次（γ0 均值 17.66 dB，min −13.9 dB），**不是 V2X-LOS 主表**。保留它是因为它给出"低 SNR 下 SCA 与 W-opt 的差异"以及"低 SNR 下 SDMA-SCA 追到 RSMA-SCA 仅 +16%"的对照；V2X-LOS 主场景见 §5。

- 数据：`code/results/zhao_beam_K8_full/channels.npz`（480 步 = 4 评测 seed 2000–2003 × 4 episode × 30 step；v=50 km/h，K=8，M=4，p0=0.005，cmin=2e5，Pmax=1 W，B=10 MHz）。每步的 `h` 与 `rho` 与既有 `zhao_beam_K8_full` **完全相同**；`rho` 由 `ZhaoParams.solve_coord(gamma0, rho_c=0.2)` 给出（3740 个 0.25、93 个 0.40、7 个 0.55）。
- MRT-legacy：`zhao_beam.mrt_legacy(g0, rho, rho_c=0.2)`；本次重算与存档 480 步的最大相对差见 `run_info.json`（应为 <1e-9）。
- W-opt：主表使用**当前环境** `zhao_beam.optimize(g0,rho,rho_c=0.2,h=h,seed=1000+seed*100+ep+100000*t,n_restarts=4,n_iter=300)` 的重算结果（与 SCA 同 torch 2.14.1/cvxpy 环境；见 §3.3 为何不用旧存档作为主表）。同时保留 `zhao_beam_K8_full` 旧存档记录作参考。
- MRT-realized、SDMA-SCA、NOMA-SCA、SDMA-MRT、NOMA-MRT 本次实时计算；SDMA/NOMA 使用**同一 rho、同一 Pcomp/Ptx**（未对 SDMA/NOMA 单独优化 rho；这是限制，见 §8）。
- SCA 设置：`max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200, solver_tol=1e-6, solver=CLARABEL`；三个模型各自一个 DPP Problem 跨 480 步复用。
- NOMA-SCA 初值：3 个确定性波束（最弱用户 MRT；单位方向等权和；$1/\sqrt{\gamma_0}$ 加权和），各自跑最多 30 轮，取可行且 Σc 最大者；`margin_bps=0, cmin_margin_bps=0`（NOMA 的 cmin 约束本身很紧，加裕度会把可行初值推成不可行）。

### 3.2 480 步主结果（`code/results/zhao_sca_K8/summary.csv`）

所有方法同一批 h、同一 rho、同一 Pcomp/Ptx；sum_c 为精确 (4)(5) 重算的 Mbps。W-opt 为当前环境重算 4×300。

| 方法 | 均值 ± std | 中位 | 最小 | 最大 | feasible | c_min_ok | 平均耗时 (s/步) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MRT-legacy（标量式） | 97.06 ± 19.73 | 93.25 | 59.26 | 133.20 | 1.000 | 1.000 | ~0 |
| MRT-realized（同 h） | 99.28 ± 22.75 | 97.67 | 50.34 | 170.12 | 1.000 | 1.000 | 0.0008 |
| W-opt（4×300，当前环境重算） | **373.52 ± 126.19** | 359.91 | 131.34 | 647.61 | 1.000 | 1.000 | 0.328 |
| W-opt（4×300，旧存档参考） | 373.44 ± 126.14 | 359.91 | 131.47 | 647.70 | 1.000 | 1.000 | 0.579（旧） |
| **RSMA-SCA（Alg 2，(43)）** | **372.28 ± 125.66** | 359.83 | 131.62 | 646.04 | **1.000** | **1.000** | **0.136** |
| SDMA-SCA（仅私有流） | 320.53 ± 145.16 | 325.97 | 71.97 | 634.22 | 1.000 | 1.000 | 0.051 |
| NOMA-SCA（仅公共流，3 初值取最优） | 10.21 ± 7.31 | 7.43 | 1.60 | 27.34 | 0.990 | 1.000 | 0.058 |
| SDMA-MRT（等私有功率） | 105.12 ± 22.58 | 103.01 | 52.76 | 173.65 | 0.973 | 0.973 | ~0 |
| NOMA-MRT（K 个方向取最优） | 5.79 ± 4.61 | 4.00 | 1.60 | 24.96 | 0.875 | 1.000 | ~0 |

要点：
- RSMA-SCA 在全部 480 步 feasible=True、c_min_ok=True、power_ok=True；a_slack 最小 1.00015e-3 Mbps（即 1000 bps 裕度全程保持）；功率 0.999999–1.000000 W。
- RSMA-SCA 相对 MRT-legacy 均值 +275.22 Mbps（比值 3.836×，480/480 步提升）；相对 MRT-realized +273.00 Mbps（3.750×，480/480 步提升）。与既有 W-opt 相对 MRT-legacy 的 3.849× 同量级。
- **RSMA-SCA 的 p_c 功率占比均值仅 0.0554（std 0.0426，min 0.0004，max 0.2489）**，W-opt 的 p_c 占比均值 0.0540（max 0.2429）。这说明在固定 ρ、精确 Σc 目标、K=8/M=4/高 SNR 下，SCA 与 W-opt 都选择"以私有流为主、公共流只覆盖弱用户 c_min 或补少量速率"的局部点；它们不是 DDPG 主线里那个 p_c→1 的 RSMA+ 运行点。
- 耗时：RSMA-SCA 0.136 s/步（含 DPP 首次编译的摊销；单步首次 ~0.3 s，后续 0.09–0.25 s），比当前环境 W-opt 4×300 的 0.328 s/步快约 2.4×；SDMA-SCA 0.051 s/步，NOMA-SCA 3 初值合计 0.058 s/步。整个 `bench`（480 步 × W-opt + RSMA/SDMA/NOMA-SCA + 12 步子集复核）总耗时 289.4 s。

### 3.3 W-opt 旧存档与当前环境的可复现性（重要）

- MRT-legacy 重算与存档 `zhao_beam_K8_full/bench.csv` 480 步最大相对差 = 0.0（完全一致）。
- W-opt 当前 torch 2.14.1 重算 4×300 与旧存档（torch 2.11 时代的记录）总体几乎一致：均值 373.52 vs 373.44（+0.08 Mbps，+0.02%），但 348/480 步数值有 >1e-6 的差异，最大偏差 +16.37 Mbps（某个候选是否被选为 best 的翻转），157 步略降、191 步略升、132 步相同。**原因：W-opt 的罚项+marginal 可行性在边界上，个别候选的 a 约束只差几 bps；不同 torch 版本/数值路径会让"可行/不可行"翻转，`_is_better` 于是选到不同候选。**
- seed2000 t0 的实例最清楚：旧存档 428.545（对应候选 sum_c=428.542）在 torch 2.14.1 下 `a_violation=5.62 bps`，`_is_better` 视为不可行，改选严格可行的 425.197；8×600 重算得可行 428.962。因此**主表使用当前环境重算的 W-opt(4×300)**，避免拿"旧环境里恰好差 5 bps 可行的点"与 SCA 的严格可行点对比；旧存档仅作参考列保留。
- 结论：存档 W-opt 的 373.44 Mbps 在本环境基本可复现（差 0.02%），不影响宏观结论；但 Q1 的逐点/边际比较必须用同环境重算，且 W-opt 的可行性边界比 SCA 的显式裕度脆弱。

### 3.4 Q1 的第一次实测：SCA vs W-opt

`code/results/zhao_sca_K8/paired_diff.csv` 与 `bench.csv`：

| 配对（480 步） | 均值差 (Mbps) | 中位差 | p05 / p95 | 平均 gain% | 中位 gain% | SCA 更好 / 更差 / 相等 | 均值比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RSMA-SCA − W-opt(4×300 当前环境) | **−1.24** | **−0.02** | −7.94 / +0.33 | −0.29% | −0.01% | **222 / 258 / 0** | **0.9967** |
| RSMA-SCA − MRT-legacy | +275.22 | +264.29 | — | +286.6% | +299.7% | 480 / 0 / 0 | 3.836 |
| RSMA-SCA − MRT-realized | +273.00 | +267.18 | — | +279.7% | +277.4% | 480 / 0 / 0 | 3.750 |

逐点细节：
- **中位几乎持平**：差值中位 −0.02 Mbps、gain 中位 −0.01%；p25/p75 = −0.28 / +0.13 Mbps；|gain|>1% 的只有 46/480 步。绝大多数步 SCA 与 W-opt 收敛到同一局部点（或极接近）。
- **均值 W-opt 略高 1.24 Mbps（+0.29%）**：由少数步的 SCA 单起点局部最优损失拉低。8 步 SCA 比 W-opt 低 >5%：最差 step 209（−130.1 Mbps，−26.2%，seed2001 ep2 t29，SCA 11 轮就"收敛"到坏点）、step 412（−43.3，−8.3%）、411（−34.1，−5.9%）、409（−32.0，−6.6%）、415（−30.9，−6.1%）、313（−25.8，−11.1%）。
- **SCA 也有反超**：2 步 gain>5%：step 244（+66.8 Mbps，+17.8%，SCA 30 轮未达 1e-4 但 best 已很高）、step 121（+14.6，+6.8%）；另有 step 35 +8.8、76 +7.5。**W-opt 是多起点 Adam，SCA 是单起点 MRT，两者都可能停在不同局部点；这些大偏差是局部最优差异，不是实现 bug。**
- 子集（12 步）更强预算复核（`wopt_verify.csv`）：W-opt 4×300 均值 345.39 → 8×600 均值 345.80（+0.11%）；SCA 从 MRT 均值 344.63（比 w8 低 0.37%，比 w4 低 0.22%）；SCA 从 W-opt8 热启动均值 345.82（比 w8 高 0.01%，比 SCA-MRT 高 0.39%，11/12 步不降）。热启动 SCA 每次 3 轮内收敛，几乎不改进 w8：**给足预算的 W-opt 已位于 SCA 的局部固定点附近**。在 12 步中 step 218 的 SCA-from-MRT 是明显坏点（298.90 vs w8 311.64），热启动可恢复到 311.64；step 348 热启动 271.75 略高于 w8 271.63。

**Q1 回答（第一次实测，限定条件）**：在 4 seed×4 ep=480 步、同 h 同 rho、固定 W 优化子问题下，**RSMA-SCA（单起点 MRT，(43) 凸内近似，30 轮）与 W-opt（torch Adam 4×300 多起点，直接精确目标）总体几乎打平：均值 372.28 vs 373.52 Mbps（−0.29%），中位差 −0.02 Mbps，W-opt 在 258/480 步略高、SCA 在 222/480 步更高。差异来自局部最优：SCA 有 8 步因单起点陷坏点损失 >5%（最大 −26.2%），W-opt 有 2 步被 SCA 反超 >5%（最大 +17.8%）。W-opt 给到 8×600 时在 12 步子集上只比 4×300 高 0.11%，SCA 从该解热启动仅再高 0.01%——即"SCA 与 W-opt 的差"主要是预算/初值/局部点之差，不是某方法系统性更优。** 既不能说 W-opt≈SCA，也不能说 SCA 必然优于 W-opt；论文里应写"两种不同数值路径在固定 ρ 子问题上给出统计接近的局部解，SCA 有凸内近似与可行裕度保证，W-opt 无收敛保证但多起点可逃逸部分坏点"。

---

## 4. SCA 的迭代/收敛统计（480 步）

`bench.csv` 的 RSMA-SCA 列：

- 迭代轮数：均值 16.82，中位 15，min 8，max 30；`converged=True` 432/480 = **90.0%**，其余 52 步达到 `max_iter=30` 上限。
- 收敛步的末轮相对变化：`last_rel_exact` 均值 2.9e-5，最大 9.7e-5（均 <1e-4）；未收敛 52 步的末轮相对变化均值 5.2e-4、最大 3.0e-3（已很小；按题设 30 轮为合法停止，故未增加轮数）。若要全部达到 1e-4，可将 `max_iter` 提到 ~40–50；当前 30 轮已足够区分方法差异。
- 初值/首轮/末轮均值：MRT-realized 99.28 → 第 1 轮 203.55 → 最终 372.28 Mbps；前几轮贡献绝大部分增益，后续主要是功率/公共私有分配（p_c 占比）与局部波束调整。
- 每步最终 `a_slack` 最小 1.00015e-3 Mbps（安全裕度 1000 bps 全程保持）；`power_used` 0.999999–1.000000 W；`feasible`/`c_min_ok` 480/480 为 True。
- SDMA-SCA：均值 15.42 轮，converged 95.2%，全部可行；NOMA-SCA：均值 8.11 轮，converged 94.4%，可行 99.0%（5 步不可行：8, 9, 307, 311, 329）；NOMA 3 个初值平均 2.66 个可行，最优初值分布：mrt_weakest 266 步、sum_unit 83 步、sum_invsqrt 131 步。

---

## 5. V2X-LOS 主场景 480 步 SCA 对照（`zhao_beam_fair/cache.npz`）

### 5.1 数据与口径

- 数据：`code/results/zhao_beam_fair/cache.npz`：480 步（4 seed 2000–2003 × 4 ep × 30 step，同时间索引）；γ0 范围 33.93–56.20 dB、均值 43.48 dB（高 SNR，与旧 UMa-NLOS 的均值 17.66 dB 完全不同）。
- 每方案用同一 h、该方案自己的 ρ（来自 cache）：`rho_rsmaplus` 全 0.25（Pcomp=0.124 W，Ptx=0.876 W）；`rho_sdma` 全 0.25（Pcomp=0.124，Ptx=0.876）；`rho_noma` 多为 0.7、末用户 0.25（Pcomp=0.061，Ptx=0.939）。同 h 对照。
- 参考值：`results/zhao_beam_fair/summary.csv` 与 `bench.csv`（其 W-opt 与 MRT-realized 用相同 h、相同方案 ρ；W-opt 用 `zhao_beam_baselines.optimize_sdma/optimize_noma` 等对应实现）：W-opt RSMA+ **1724.58**、SDMA **1430.24**、NOMA **469.74** Mbps；MRT-realized 493.07 / 223.46 / 410.33；标量 MRT 607.59 / 208.60 / 487.75 Mbps；W-opt 平均耗时 0.659 / 0.560 / 0.443 s/步。
- 本次 SCA 设置：RSMA-SCA / SDMA-SCA `max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200, solver_tol=1e-6`；三个 Problem 各复用 480 步。
  - **RSMA-SCA 初值**：V2X-LOS 高 SNR 下若沿用低 SNR 的 `rho_c=0.2` MRT 初值，实测第 6 轮起精确 `a_feasible=False`（(42) 在 β0≈1e4、δ0≈0.1 的尺度下数值残差使 δ 虚高；step 0 的 best feasible 仅 728.2 vs W-opt 1925.5）。改用 `rho_c=0.5` 的 MRT 等功率初值（仍为 MRT：w0 对准使 Σc 最大的用户，私有等功率）后 step 0 可行且到 1862.9；480 步全部可行。这是**初值相关的数值稳健性限制**，见 §8。
  - **SDMA-SCA 初值**：等功率私有 MRT（默认）；480 步全部可行。
  - **NOMA-SCA**：试了 best-MRT + 3 个确定性初值（4 个初值）；**480 步的第一次 (43) 求解全部失败**（Clarabel `infeasible`/`SolverError`，n_iter 均为 0）。因此本表 NOMA "SCA" 实际是 **4 个 MRT 候选中的 best feasible 初值（退化为 best-MRT）**，不是真正的 SCA 改进；最佳初值分布：best_mrt 280 步、sum_invsqrt 136、sum_unit 56、mrt_weakest 8。NOMA-SCA 的 421.04 应读作"NOMA 最优 MRT 候选"，不是 (43) 解。

### 5.2 V2X-LOS 480 步结果（`code/results/zhao_sca_K8_v2x/summary_v2x.csv`）

| 方案 | SCA 均值 ± std | 中位 | 最小 | 最大 | feasible | n_iter 均值 | 收敛率 | 平均耗时 (s/步) | W-opt 均值 | MRT-realized 均值 | 标量 MRT | SCA/W-opt 均值比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RSMA+（rho=0.25） | **1750.21 ± 170.29** | 1757.69 | 228.20 | 2106.61 | 1.000 | 28.60 | 0.138（415/480 达 30 轮上限） | 0.281 | **1724.58** | 493.07 | 607.59 | **1.0149** |
| SDMA（rho=0.25） | **1526.53 ± 114.89** | 1523.99 | 1054.01 | 1821.09 | 1.000 | 19.85 | 0.917（42/480 达上限） | 0.077 | **1430.24** | 223.46 | 208.60 | **1.0673** |
| NOMA（rho=0.25/0.7） | 421.04 ± 30.27 | 422.82 | 320.95 | 491.54 | 1.000* | 0.00* | 0.000* | 0.017 | **469.74** | 410.33 | 487.75 | 0.8963 |

*NOMA 行为 best-MRT 退化值（首解全部失败，非真正 SCA），不可当 SCA 结果引用。

配对差（`paired_diff_v2x.csv`，480 步）：

| 配对 | 均值差 (Mbps) | 中位差 | 平均 gain% | 中位 gain% | 更好/更差 | 均值比 |
|---|---:|---:|---:|---:|---:|---:|
| RSMA-SCA − RSMA W-opt | **+25.63** | **−7.52** | +2.23% | −0.41% | 230 / 250 | 1.0149 |
| SDMA-SCA − SDMA W-opt | **+96.28** | **+62.77** | +8.16% | +4.31% | 355 / 125 | 1.0673 |
| NOMA-SCA − NOMA W-opt | −48.70 | −47.12 | −10.37% | −10.02% | 1 / 479 | 0.8963 |
| RSMA-SCA − MRT-realized | +1257.14 | +1267.46 | +255.8% | +257.4% | 479 / 1 | 3.55× |
| SDMA-SCA − MRT-realized | +1303.07 | +1303.69 | +589.9% | +582.4% | 480 / 0 | 6.83× |
| NOMA-SCA − MRT-realized | +10.71 | 0.00 | +2.76% | 0.00% | 233 / 247 | 1.026× |

V2X-LOS 关键观察：
- **RSMA-SCA vs W-opt：中心接近、分布很宽、方向混合**。均值 SCA 高 25.63 Mbps（+1.49%），但配对中位 −7.52 Mbps（−0.41%）；p05/p95 差 = −276.3 / +333.5 Mbps；171 步 SCA 高 >5%，110 步低 >5%。SCA 最差 step 337 −1257.6 Mbps（−84.6%）、step 10 −723.5（−37.7%）、410 −681.4、414 −580.5；SCA 最好 step 182 +535.4（+38.4%）、208 +520.9、38 +489.4、119 +480.1。**RSMA-SCA 在 V2X-LOS 高 SNR 下 30 轮只有 13.8% 达到 1e-4 收敛（415/480 达 30 轮上限），仍处于单起点局部优化中途；其 mean 不是 W-opt 的严格上界，也不是充分收敛值**；p_c 占比均值 0.208（std 0.146，min 0.005，max 0.595），远高于 fair W-opt 的 0.0175，进一步说明 30 轮高 SNR SCA 尚未到达低 p_c 的 W-opt 局部点。
- **SDMA-SCA vs W-opt：SCA 明显更好**：均值 1526.53 vs 1430.24（+6.73%），中位 +62.77 Mbps（+4.31%），355/480 更好；p05/p95 = −133.2 / +440.2。fair 的 SDMA W-opt 有 72 次 repair、均值 1430.24，可能预算/可行性边界拖低；我们的 SDMA-SCA 91.7% 在 30 轮内收敛、100% 可行。
- **RSMA vs SDMA（W 优化后）**：V2X-LOS 下 RSMA-SCA 均值 1750.21 vs SDMA-SCA 1526.53 = **+223.68 Mbps（均值比 1.1465，+14.65%）**；中位比值 1.152；465/480 步 RSMA 更高（15 步 SDMA 更高）。对照 W-opt：RSMA+ 1724.58 vs SDMA 1430.24 = 均值比 1.2058（+20.58%）。**SDMA 做 W 优化后把与 RSMA 的差距从 W-opt 的 ~20.6% 缩到 ~14.7%，但没有追平；RSMA 仍稳定领先**。与低 SNR 批（+16.1%）相比，V2X-LOS 的领先幅度接近，但注意 SCA 尚未充分收敛（RSMA 尤甚，mean 可能继续升）。
- **NOMA**：NOMA-SCA 的 (43) 首解在 V2X-LOS 全部失败，无法给出有效 SCA 曲线；以 best-MRT 421.04 计，低于 fair NOMA W-opt 469.74（−10.4%），也低于标量 NOMA 487.75；**不能把 NOMA 的结果用于"W 优化后 RSMA vs NOMA"的强结论**，只能说本实现下 NOMA-SCA 数值上未成功，NOMA W-opt 仍远低于 RSMA（469.74 vs 1724.58，3.67×）。
- **Q1 在 V2X-LOS 的回答**：与低 SNR 一致——**(43) SCA 与 W-opt 在同一固定 ρ 子问题上不是谁必然更强**：SCA 均值略高 1.5%、中位略低 0.4%，但方差远大于低 SNR，存在 −84.6% 级坏点；W-opt 多起点更稳。高 SNR 下 SCA 30 轮多数未收敛、对初值极敏感（p_c_init=0.2 会数值不可行，0.5 可行）；**因此 V2X-LOS 的 SCA 结果应作为"单起点 30 轮 (43) 的首次实测/下界"，不能当全局最优或最终算法结论**。

---

## 6. 可选的外层 rho：未纳入本批对照

- `sca_solve_rho_coord` 已实现（`sca_solve` 在每个 rho 候选上完整跑 Algorithm 2，做 rho 坐标搜索），但**没有跑正式数字**；它不等同原文 Algorithm 1（含 (18) 0–1 定段、(24)(26)）与 Algorithm 3 的逐字交替，不应称为 Algorithm 3 复现。
- 低 SNR 批的对照固定 `rho = ZhaoParams.solve_coord(gamma0, rho_c=0.2)["rho"]`，与 `zhao_beam_K8_full` 一致；V2X-LOS 批用 `zhao_beam_fair/cache.npz` 的各方案 rho（RSMA+ 0.25、SDMA 0.25、NOMA 0.25/0.7），与 `zhao_beam_fair` 一致。因此本文的 SCA 是 **固定 rho 的 Algorithm 2**，不是联合 (a,W,ρ) 的 Algorithm 3。若要补 Algorithm 3，需要另写 (18)/(24)/(26) 的定段/贪婪 ρ 更新并重跑；这是后续工作。
- 低 SNR 批的 SDMA/NOMA-SCA 沿用 RSMA 的 rho；V2X-LOS 批 SDMA/NOMA 用各自方案 rho（`rho_sdma`、`rho_noma`），但 NOMA-SCA 数值失败（见 §5），SDMA-SCA 是单起点。两批都未对 SDMA/NOMA 单独做 rho 搜索以外的联合优化；这是 §8 的限制之一。

---

## 7. 低 SNR（旧 UMa-NLOS）SDMA-SCA / NOMA-SCA：W 优化后基线与 RSMA-SCA 的差距

### 7.1 定义（同 h、同 rho、同 Ptx，与 `zhao_baselines` 口径对齐）

- **SDMA-SCA**：只有私有流 $w_1,\dots,w_K$，目标 $\max\sum_k (B/\ln2)\ln(1+\gamma_k)/\rho_k$，约束 (34)(37)、$\sum\|w_k\|^2\le P_{\rm tx}$、每用户 $(B/\ln2)\ln(1+\gamma_k)\ge c_{\min}\rho_k$。初值 = 等功率私有 MRT；30 轮内停；精确评估用 `evaluate_sdma`（$r_k^p$ 按 (5)，$c_k=r_k^p/\rho_k$，$c_k\ge c_{\min}$）。
- **NOMA-SCA**：只有公共流 $w_0$，目标 $\max\sum_k a_k/\rho_k$，约束 $\sum a_i\le (B/\ln2)\ln(1+\delta_k)$、$a_k\ge c_{\min}\rho_k$、$\sigma^2\le\beta_k$、(42)、$\|w_0\|^2\le P_{\rm tx}$。精确评估用 `evaluate_noma`（$r_{0c}=\min_k r_k^c$，$a$ 用 `ZhaoParams.optimal_a`，$c_k=a_k/\rho_k$），与 `zhao_baselines.noma_pack` 的 a 分配口径一致。因 NOMA 的 $c_{\min}$ 约束很紧（本批 $\sum c_{\min}\rho\in[0.40,0.43]$ Mbps），MRT 单方向经常不可行（NOMA-MRT 可行率 0.875）；NOMA-SCA 用 3 个确定性初值（最弱用户 MRT、单位方向等权和、$1/\sqrt{\gamma_0}$ 加权和），取可行且 Σc 最大者。

### 7.2 低 SNR 480 步结果与配对差

| 对照 | 均值差 (Mbps) | 中位差 | 平均 gain% | 中位 gain% | 更好/更差/相等 | 均值比 |
|---|---:|---:|---:|---:|---:|---:|
| RSMA-SCA − SDMA-SCA | **+51.75** | **+10.50** | +39.84% | **+2.69%** | 452 / 28 / 0 | **1.161×** |
| SDMA-SCA − SDMA-MRT | +215.41 | +212.61 | +212.0% | +226.5% | 388 / 0 / 92 | 3.049× |
| RSMA-SCA − NOMA-SCA | +362.07 | +348.84 | +6592% | +5240% | 480 / 0 / 0 | 36.45× |
| NOMA-SCA − NOMA-MRT | +4.43 | +3.27 | +87.7% | +71.1% | 399 / 5 / 76 | 1.765× |

解读：
- **SDMA 做 W 优化后大幅追近 RSMA**：SDMA-SCA 均值 320.53 vs SDMA-MRT 105.12（3.05×，中位 gain +226%）；可行率从 0.973 提到 1.000。它与 RSMA-SCA 的差距在**典型步上只有约 2.7%（中位配对差 +10.50 Mbps）**，不再是 MRT 时代"SDMA 只有 RSMA 的约 1/4"的差距。
- 但**按 480 步均值 RSMA-SCA 仍领先 +51.75 Mbps（+16.1%）**：SDMA-SCA 在 28/480 步反而高于 RSMA-SCA（最多 step 415：SDMA 497.2 vs RSMA 472.6），而 RSMA-SCA 在 SDMA 陷入坏点的步上优势很大（p95 配对差 +383.6 Mbps）。SDMA-SCA 的 min 71.97、均值 320.53 低于中位 325.97（左尾坏点），说明**单起点 SDMA-SCA 也会局部次优**；若给 SDMA 多起点优化，差距可能进一步收窄。这个"RSMA vs SDMA"的剩余差距应视为"两个单起点 SCA 局部解之差"，不能当成 RSMA 结构的普适优势。
- NOMA-SCA 均值为 10.21 Mbps（可行 0.990），远低于 RSMA-SCA；NOMA-MRT 均值为 5.79（可行 0.875）。NOMA 在低 SNR 批的 realized-h、单公共流、K=8 用户、c_min 约束下的可达率本来就低（公共速率受最弱用户限制），W 优化把均值提高 1.76×，但不改变量级。**RSMA+ 在 W 优化后对 NOMA 仍绝对领先**；对 SDMA 的领先则从 MRT 口径的 >3× 收窄到均值 16.1%/中位 2.7%。这与第九批"原 SDMA 208.39e6 是 MRT 等功率上限"的判断一致：一旦给 SDMA 做真实 W 优化，它的上限远高于 208e6（本批 SDMA-SCA 均值 320.53、中位 325.97）。

---

## 8. 局限与需要如实写的点

1. **两批数据不可混淆**：`zhao_beam_K8_full`（低 SNR、旧 UMa-NLOS、γ0 均值 17.66 dB）与 `zhao_beam_fair/cache.npz`（V2X-LOS、γ0 均值 43.48 dB）是不同信道场景；绝对数值不可横比。§3–§4、§7 是低 SNR 证据，§5 是主场景 V2X-LOS 证据。本文所有结果都是固定 ρ 的 **Algorithm 2/(43)**：低 SNR 批 ρ 来自 solve_coord；V2X-LOS 批 ρ 来自 fair cache；均未做 Algorithm 1/(18)(24)(26) 与 Algorithm 3 的联合 a,W,ρ 交替。因此不能称"复现 Zhao 的 Algorithm 3"或"联合最优"。
2. **SCA 是单起点（MRT）局部方法**：低 SNR 批 90% 在 30 轮内达 1e-4，52 步达 30 轮上限；少数步（8 步 >5%）SCA 比 W-opt 差（最差 step 209 −26.2%），2 步反超 >5%。V2X-LOS 批 RSMA-SCA 仅 13.8% 达 1e-4（415/480 达 30 轮上限），分布很宽：均值 +1.49% vs W-opt 但中位 −0.41%，p05 −276、p95 +334，最差 −84.6%、最好 +38.4%。这是局部次优与未收敛，不是 bug。理论上 Algorithm 2 只保证 (43) 凸目标非降（原文 L1093–1115），不保证精确 Σc 严格单调，也不保证全局最优；本实现按 best feasible 返回并在 smoke 里观察到逐轮精确单调不降，但不应推广为定理。
3. **V2X-LOS 高 SNR 的数值/初值敏感（必须如实写）**：在 V2X-LOS 下，沿用低 SNR 的 `rho_c=0.2` MRT 初值时，RSMA-SCA 第 6 轮起精确 `a_feasible=False`（β0≈1e4、δ0≈0.1 使 (42) 归一化后 RHS≈1e-4，Clarabel 绝对容差 1e-6 让 δ 虚高，step 0 的 best feasible 仅 728.2 vs W-opt 1925.5）。改 `rho_c=0.5` MRT 初值后 480/480 可行（step 0 1862.9），但 30 轮多数未收敛（p_c 占比均值 0.208 vs W-opt 0.0175），结果对初值/轮数敏感，不能当收敛值。NOMA-SCA 在 V2X-LOS 下 480 步首解全部失败（Clarabel infeasible/SolverError），表中 NOMA 421.04 是 best-MRT 退化值，不是 SCA；NOMA 的 (43) 高 SNR 缩放问题尚未解决。SDMA-SCA 无 (42)，V2X-LOS 480/480 可行、91.7% 收敛。我们试过 Z 归一等替代缩放/SOC 强化，未采用（会 infeasible 或更差），故不在主结果里。
4. **W-opt 的预算与可行性边界**：低 SNR 主表 W-opt 是当前环境重算 4×300 多起点；8×600 子集比 4×300 高 0.11%，SCA 热启动只再高 0.01%。旧存档 W-opt 在 torch 2.14.1 下个别候选的 a 约束只差 5.62 bps，出现可行/不可行翻转；主表已用当前环境重算。V2X-LOS 的 W-opt 参考值直接取 `zhao_beam_fair`（RSMA+ 4×300? 实现为 `optimize` 原预算；SDMA 有 72 次 repair；NOMA 469.74），未在本环境重算；SCA 与 W-opt 的预算/初值并不完全对等（SDMA-SCA 均值比 W-opt 高 6.7% 可能部分来自 fair W-opt 的预算/repair）。W-opt 无收敛/全局保证，SCA 也无全局保证；两者都不是原文算法 3 的替代品。
5. **SDMA/NOMA 对照的限制**：低 SNR 批沿用 RSMA rho，SDMA-SCA 是单起点 MRT，在 28/480 步高于 RSMA-SCA；NOMA-SCA 需要 3 个初值且仍有 5/480 步不可行。V2X-LOS 批 SDMA 用 `rho_sdma`、NOMA 用 `rho_noma`，但 NOMA-SCA 首解全失败（表中为 best-MRT）；SDMA-SCA 单起点、91.7% 收敛；未做 SDMA 多起点或 torch SDMA/NOMA W 优化交叉验证。两批 NOMA 的 a 分配口径均按仓库 `zhao_baselines.noma_pack`。NOMA 的数值不能与主表其他 NOMA 数字直接横比。
6. **数值设置**：所有速率以 Mbps 建模，`(43b)` 加 1000 bps、`(43c)` 加 200 bps 安全裕度；`solver_tol=1e-6`；低 SNR 批 480/480 精确可行；V2X-LOS 批 RSMA/SDMA 480/480 可行，但 RSMA 收敛率仅 13.8%。`sigma2=1` 与 `zhao_beam` 一致；信道为归一化 `h_k=sqrt(gamma0_k)u_k/||u_k||`；场景为 K=8,M=4、v=50 km/h（V2X-LOS）或旧 UMa-NLOS，p0=0.005 等。
7. **与 DDPG 主表的关系**：低 SNR 批 RSMA-SCA 的 p_c 占比均值 0.055（私有流为主）；V2X-LOS 批 RSMA-SCA 的 p_c 占比均值 0.208（未收敛、初值 p_c=0.5），两者都不是 DDPG 主线里 p_c→0.999 的 RSMA+ 运行点。不能用本文 SCA 结果直接替换主表 RSMA+ 线或声称"SCA 复现了 Zhao 的仿真结论"；它回答的是 Q1 的固定 ρ 子问题对照，以及"W 优化后 SDMA 是否追平 RSMA"的诊断问题。

---

## 9. 产物与复现

### 8.1 文件

- 代码：`code/src/zhao_sca.py`（实现）、`code/scripts/zhao_sca_bench.py`（smoke/bench 驱动与汇总）。
- Smoke：`code/results/zhao_sca_smoke/`：`smoke_summary.csv`、`smoke_history_rsma.csv`、`smoke_history_rsma_W.npz`、`smoke_history_rsma_warm.csv`、`smoke_history_sdma.csv`、`smoke_history_noma.csv`、`smoke_run_info.json`。
- 低 SNR 480 步（旧 UMa-NLOS）：`code/results/zhao_sca_K8/`：`bench.csv`（每步所有方法/配对差）、`summary.csv`、`paired_diff.csv`、`summary_by_seed.csv`、`wopt_verify.csv`、`W_sca.npz`（每步最终 W：RSMA、SDMA、NOMA w0）、`channels_ref.npz`（复制的 480 步 h/rho/gamma0）、`run_info.json`；运行日志 `code/results/zhao_sca_K8_stdout.log`。
- **V2X-LOS 主场景 480 步**：`code/results/zhao_sca_K8_v2x/`：`bench_v2x.csv`（每步三方案 SCA/W-opt/MRT-realized/标量）、`summary_v2x.csv`、`paired_diff_v2x.csv`、`W_sca_v2x.npz`（每步最终 W：RSMA、SDMA、NOMA w0）、`run_info_v2x.json`；日志 `code/results/zhao_sca_K8_v2x_stdout.log`。数据/参考来自 `code/results/zhao_beam_fair/cache.npz` 与 `bench.csv`。

### 8.2 复现命令（在 `E:\Graduation_project\mid-term\code` 下）

```powershell
$py = 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'
& $py scripts\zhao_sca_bench.py smoke
& $py scripts\zhao_sca_bench.py bench --rerun-wopt --verify-wopt 12 --tag zhao_sca_K8
& $py scripts\zhao_sca_bench.py v2x --tag zhao_sca_K8_v2x
```

说明：
- `smoke` 读取 `results/zhao_beam_K8_full/channels.npz` 的第 0 步（seed 2000 ep0 t0），重算 MRT、W-opt 4×300/8×600、RSMA-SCA（含逐轮历史）、SDMA-SCA、NOMA-SCA 与 MRT SDMA/NOMA；约 12 s（含 W-opt 首次 import）。
- `bench` 读取同一 `channels.npz` 全部 480 步；`--rerun-wopt` 在当前 torch 环境重算 W-opt(4×300)（推荐；否则主表用旧存档，旧存档与当前环境在 1 步上存在 5.62 bps 边界差异）；`--verify-wopt 12` 在 12 个等距步上额外重算 W-opt 8×600 并做 SCA 热启动。实测总耗时 289.4 s。
- `v2x` 读取 `results/zhao_beam_fair/cache.npz` 全部 480 步；RSMA-SCA 用 `rho_rsmaplus`、初始 `rho_c=0.5` MRT；SDMA-SCA 用 `rho_sdma`；NOMA-SCA 用 `rho_noma`（高 SNR 首解失败，退化为 best-MRT）。实测总耗时 180.8 s。
- `RSMASCAProblem/SDMASCAProblem/NOMASCAProblem.is_dcp` 与 `.is_dpp` 均为 True（`run_info.json` 记录）；`evaluate_rsma` 与 `zhao_beam.evaluate_W` 在 `sigma2=1` 下一致。
