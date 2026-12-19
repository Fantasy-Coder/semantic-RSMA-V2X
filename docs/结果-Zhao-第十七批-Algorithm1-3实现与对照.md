# 结果-Zhao-第十七批：Algorithm 1（ρ 子问题）与 Algorithm 3（Alg 1 ↔ Alg 2 交替）实现与对照

> 日期：2026-12-19。对象：Zhao et al., “Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA,” IEEE TCOM 73(9), 2025，§III-A（Algorithm 1：式 (18)(23)(24)(26)）、§III-C（Algorithm 3）。
> 新增代码：`code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`；**未修改** `src/zhao.py`、`zhao_env.py`、`zhao_sca.py`、`zhao_beam.py`；未 commit。
> 结果目录：`code/results/zhao_alg3_smoke/`（Algorithm 1 自检 + smoke）、`code/results/zhao_alg3_K4/`（Zhao 原设置 K=4,M=8 正式）、`code/results/zhao_alg3_v2x/`（V2X-LOS 480 步）。
> 环境：`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`（Python 3.10.22, numpy 2.2.6, cvxpy 1.7.5, Clarabel 0.11.1）。
> 单位：正文数字除特别注明外均为 Mbps（Mbps = 1e6 bps），功率为 W。

## 0. 一句话结论

1. **按原文实现了 Algorithm 1 的三步**：先穷举解 (18) 的 0–1 定段（D=3，K=4→3^4=81 组合；K=8→3^8=6561 组合），再按 (23) 初始化 ρ，按 R_k=a_k+r_k^p 降序 (21)(22)，for k 按 (26) 算 P_k、按 (24) 两分支更新 ρ_k，并保留 (20b)(20c) 的截断。**原文 Algorithm 1 摘要漏掉的 (18) 0–1 定段，本实现补上并作为第一步**；手算小例与 6 个 K=2 细网格随机例全部核对通过（§1.4，`alg1_selftest.json`）。
2. **按原文实现了 Algorithm 3**：`alg3_solve` 做「固定 (a,W) → Alg 1 得 ρ → 固定 ρ → Alg 2（`zhao_sca.sca_solve`，式 (43) SCA，以上一轮 W 热启动）得 (a,W)」的外层交替，E=4、外层 tol=1e-4（原文未给，本文设定）；逐轮记录精确 Σc、可行性、SCA 轮数、耗时。
3. **Smoke（seed 2000，ep0 与 ep3，K=4,M=8）**：两个状态都单调不降、逐点可行（`feasible=True, c_min_ok=True, power_ok=True`）：ep0 从 MRT 235.78 经第 1 轮 SCA 到 1236.63（Alg3 最终同为 1236.63）；ep3 从 268.00 → 第 1 轮 1207.35 → 第 2 轮 1207.43。**两例 ρ 都停在 0.25（初值就是 0.25），Alg 1 没有改变 ρ**；逐轮数字见 §2。
4. **Zhao 原设置正式（K=4,M=8，16 个独立 episode×30 时隙=480 步）**：MRT-realized **310.80±50.84**，只 SCA-30 **1286.79±231.97**，SCA-120 与 SCA-30 **完全相同**（16/16 在 30 轮内收敛，均值 15.06 轮），Alg3(E=4) **1287.07±232.05**。Alg3 相对只 SCA-30 均值 **+0.28 Mbps（+0.021%）、中位 +0.17、14/16 更好、0/16 更差、2/16 相等**；相对 MRT **+976.27 Mbps（4.141×）**。**全部 44 次 Alg 1 调用都给出 D_k=[3,3,3,3]、ρ=[0.25,0.25,0.25,0.25]（(23) 初值 0.4 → (24) 压到 0.25），没有一次改变初值 ρ0=0.25**；Alg3 的 +0.02% 只是逐轮重新线性化/热启动带来的微小数值差异，不是 Alg 1 带来的增益。**结论：在本参数设置下，Algorithm 3 与只 SCA（ρ 来自 solve_coord=0.25）实质相同，不能说"Alg 3 比只 SCA 好"。**
5. **初值敏感性（必须如实写）**：同一 ep0/ep3 改从 ρ0=0.40 出发，Alg 1 的 (18) 只能选到混合段，Alg3 收敛到另一个固定点，Σc 仅为 **950.98 / 1055.43**（比 ρ0=0.25 的 1236.63 / 1207.43 低 ~13–23%）；从 ρ0=1.00 出发时 (18a) 的**中点**可行域为空（预算 0.02 W < 4×p0×f(0.85)=0.023 W，尽管连续 rho=1 的 f(1)=1 是可行的），回退后 ρ 保持 1.0，Alg3 仅 **311.64 / 304.05**。**Algorithm 3 强烈依赖初值 ρ0；本文主结果用 ρ0=0.25，是因为它正好也是 `solve_coord` 与只 SCA 基线的 ρ。**
6. **V2X-LOS 480 步（`zhao_beam_fair/cache.npz`，480 个不同 h；K=8,M=4）**：MRT **493.07±29.72**，只 SCA-30 **1750.21±170.46**，Alg3(E=4) **1782.83±140.39**，W-opt 参考 **1724.58±178.93**。Alg3 相对只 SCA-30 均值 **+32.62 Mbps（+3.22%）、中位 +21.41（+1.19%）、455/480 步更好、24/480 更差、1 相等**；相对 W-opt 均值 +58.25（+4.17%）、中位 +23.36，但 265/480 更好、215/480 更差（p05 −220.7、p95 +353.5），并非一致更优。**Alg3 全程 rho 仍全部 0.25（rho_changed=0/480）；D_k 恒为 [3×8]；480 步的 Alg3 第 1 轮近似基线（中位差 +0.007 Mbps，去掉 2 个异常点后平均绝对差 1.75 Mbps）。增益主要来自更多 SCA 轮数（均值 90.2 轮 vs 28.6）与热启动/重新线性化偶尔逃出坏局部点：前 24 步单次 SCA-120 均值 1732.94 vs Alg3 1744.89，但 Alg3−SCA120 中位 −0.46、14/24 更差（+11.96 的均值被 step10 的 +305.7 一个点拉高）。** 因此也不能把 V2X 的 +3.22% 归功于 Algorithm 1。**（18b) 中点松弛在 V2X 是必需修补：1299/1779 次 Alg1 调用（全部 round≥2）触发；详见 §4。**
7. **"是否更接近原文排序"**：本批只在 RSMA 内部比较 Alg3 / 只 SCA / MRT，没有重跑 NOMA、SDMA 三基线，**不能回答原文 Fig.8 的排序问题**；请勿把本批当作 V6（PSCom-RSMA>NOMA>SDMA）的证据。W 优化后 RSMA vs SDMA 的对照仍看第十四批（V2X-LOS RSMA-SCA 1750.21 vs SDMA-SCA 1526.53，+14.65%）。

---

## 1. 实现：`code/src/zhao_alg3.py`

### 1.1 Algorithm 1（式 (18)(21)–(24)(26)）

给定 a（bps）、r_p（bps）、标量发射总功率 `p_tx = Σ_{k=0}^K ||w_k||²`（W），以及 `ZhaoParams` 的 `p0=0.005, Pmax=1 W, C=(1,0.70,0.40,0.25), A=(-1,-3,-6), B_seg=(2,3.4,4.6), c_min=2e5 bps, rho_min=0.25`：

1. **式 (17)(18) 0–1 定段**：段中点 `rho_mid = ((1+0.70)/2, (0.70+0.40)/2, (0.40+0.25)/2) = (0.85, 0.55, 0.325)`；穷举 `D^K` 个 (θ) 组合（K=4→81，K=8→6561），逐组合检查
   - (18a) `p0 Σ_k (A_{d_k} rho_mid + B_{d_k}) <= Pmax - p_tx`；
   - (18b) `rho_mid_{d_k} <= R_k/c_min`；
   - 目标 `Σ_k R_k / rho_mid_{d_k}` 取最大（R_k=a_k+r_k^p，(21)）。
   最优组合给出每用户的段号 `D_k`（0-based 内部下标，文档里写 1-based 的 1..3）。
2. **(23) 初始化**：`rho_k = min(R_k/c_min, C_{D_k-1})`，再截到段区间 `[C_{D_k}, C_{D_k-1}]`（内部数组 `C[D_k]` 是上界、`C[D_k+1]` 是下界）。
3. **(21)(22) 排序**：`order = argsort(-(a+r_p))`（R 大→小；相等时下标小者先，稳定排序）。
4. **for k in order**：
   - (26) 用当前 ρ（已更新用户用新值，未更新用户用 (23) 初值）算
     `P_k = Pmax - p_tx - p0 * Σ_{i≠k} (A_{D_i} rho_i + B_{D_i})`；
   - (24)：若 `p0*(A_{D_k} C_{D_k} + B_{D_k}) <= P_k`，取 `rho_k = C_{D_k}`；否则取 `rho_k = (P_k/p0 - B_{D_k})/A_{D_k}`；
   - (20b)(20c) 截断：`rho_k = min(rho_k, R_k/c_min)`，再 clip 到 `[C_{D_k}, C_{D_k-1}]`。
5. 返回 dict：`rho, D_k, D_k_1based, order, R, rho_init, obj, obj_mbps, seg_info, p_comp_w, power_used_w, p_k_budget_w, relaxed_18b_users, feasible, power_ok, c_min_ok`。

接口：`alg1_rho(a, r_p, p_tx, rho_min=0.25, *, params=None, cmin=None, Pmax=None, tol=1e-9, return_info=True)`。

**实现中必须如实记录的三处原文未明说/近似会破的地方**（详见 §5）：

- **(18) 的 0–1 定段不在原文 Algorithm 1 的摘要里**（摘要只有 (23) 初始化 + (24)(26) 循环）；原文 L739–L745 才说先解 (18) 得 D_k。本实现两步都做，且把 (18) 作为第一步。
- **(18b) 用段中点会误杀弱用户**：当 `R_k/c_min ∈ [0.25, 0.325)`（最浅中点 0.325 都大于 R_k/c_min）时，(18b) 对三个中点都不可行，但连续问题 (13)/(20) 在 `rho_k∈[0.25, R_k/c_min]` 上仍可行。本实现对这类用户**强制取最深段 D=3**、其余用户按 (18) 穷举，再在 (20b) 连续截断 `rho_k <= R_k/c_min`；标记 `relaxed_18b_users`。Zhao 原设置 16 个 episode 一次都没触发（`relaxed=0`）；V2X-LOS 的触发统计见 §4。
- **(18a) 用段中点也会在高发射功率时无可行组合**：当 `p_tx` 接近 Pmax，`Pmax-p_tx` 可能小于 `K p0 f(rho_mid)`（例如 K=4、p_tx=0.98 W 时预算 0.02 W < 4×0.005×1.15=0.023 W），尽管连续取 `rho=1`（f(1)=1，总 0.020 W）是可行的。此时 `alg1_rho` 返回 `feasible=False` 的回退 `rho=clip(R/c_min, 0.25, 1)`；Alg3 从 `rho0=1.0` 时会触发（§3.5）。

### 1.2 Algorithm 3（Alg 1 ↔ Alg 2 交替）

接口：`alg3_solve(h, rho0, gamma0=None, *, params=None, W0=None, rho_c_init=0.5, E=4, tol=1e-4, sca_kwargs=None, problem=None, verbose=False)`。

- 初值（原文未给，均本文设定）：`W^(0) = zhao_beam.mrt_realized(gamma0, h, rho0, rho_c=0.5)`；`a^(0)` 为 `evaluate_rsma` 的闭式最优 `optimal_a(rho0, r_p, r_0c)`；`rho0` 由调用方给（本文用 `ZhaoParams.solve_coord(gamma0, rho_c=0.5)["rho"]`，实测 16/16 都是 0.25）。
- 每轮 `j=1..E`：
  1. 固定 `a^(j-1), W^(j-1)`，`p_tx=Σ||W^(j-1)||²`，调用 `alg1_rho` → `rho^(j)`；记录 `sum_c`（精确 `evaluate_rsma` 重算，W 固定）与 Alg1 目标 `Σ R_k/rho_k`。
  2. 固定 `rho^(j)`，调用 `zhao_sca.sca_solve(h, rho^(j), W0=W^(j-1), ...)`（式 (43) SCA，Clarabel；默认 `max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200, solver_tol=1e-6`）→ 取 `W_sca`；精确 `evaluate_rsma` 得 `a^(j), r_p^(j), Σc^(j)`。
  3. 外层停止：精确 Σc 相对变化 `< 1e-4` 即停，或达到 E 轮；返回所有轮中**精确可行且 Σc 最大**的点（同时记录逐轮历史）。
- **a 的口径**：Alg 1 用的是固定 W、rho 下的**闭式最优 a**（`evaluate_rsma["a"]`，等价于 (43) 中 a 变量的精确最优值），不是 `a_sca`（SCA 的 a 变量带 1000 bps/200 bps 安全裕度，只用于 (43) 约束和诊断）。这样 Alg 1 目标 `Σ(a_k+r_k^p)/rho_k` 与 (12) 的精确 Σc 一致。原文 Algorithm 3 用上一轮解出的 `a^(j)`；本实现每轮 SCA 后用闭式 a 作下一轮 Alg 1 的输入（与 `evaluate_rsma` 的精确目标一致）。
- **SCA 安全裕度**：与第十四批一致（margin_bps=1000、cmin_margin_bps=200）。Zhao 原设置实测 `a_slack` 富余（c_min=0.2 Mbps, rho=0.25 时每用户只需 0.05 Mbps，r_p 远大于此），裕度没有造成不可行。
- 注意：`alg3_solve` 的 `rho0` 是**初值**；主实验里 `rho0=0.25` 正好等于只 SCA 基线的 rho（`solve_coord`），因此 Alg3 第 1 轮 `after_alg2` 与只 SCA-30 的轨迹相同（`alg3_round1_mbps` 与基线逐 episode 的差见 §3.3/§4）。

### 1.3 数值/可行性口径

- 精确 Σc、c_min_ok、power_ok、a_slack 全部用 `zhao_sca.evaluate_rsma`（由完整 h、W 按 (4)(5) 精确重算，闭式 a；sigma2=1 时与 `zhao_beam.evaluate_W` 逐项一致）。
- 功率：`power_used = ||W||_F² + p0 Σ_k f(rho_k)`，要求 `<= Pmax+1e-9`；`p_tx = ||W||_F²`。
- 每轮 SCA 的 `W` 来自 `sca_solve` 返回的 best feasible；若 SCA 返回不可行（本批未发生），Alg3 保留上一轮 W 并按 `stop_reason="sca_infeasible"` 停止。
- 说明：本实现没有修改 `zhao_sca.py` 的 (43) 模型、裕度、DPP 参数化；`alg3_solve` 只在外层调用它。

### 1.4 Algorithm 1 自检（`alg1_selftest()`，见 `results/zhao_alg3_smoke/alg1_selftest.json`）

两个**手算可核对**的小例（K=2, D=3, p0=0.005, cmin=0.2 Mbps, Pmax=1 W；a=[6,0] Mbps, r_p=[2,4] Mbps → R=[8,4] Mbps, R/cmin=[40,20]）：

| 例 | p_tx (W) | (18) 选段 D_k (1-based) | (23) rho 初值 | (24)(26) 结果 rho | Σc/r 目标 (Mbps) | 说明 |
|---|---:|---|---|---|---:|---|
| A（第一+第二分支） | 0.97000 | [3,3] | [0.4,0.4] | [0.25, **0.28333**] | 46.118 | k=0: P_0=0.019≥p0f(C_3)=0.0155→0.25；k=1: P_1=0.030-0.0155=0.0145<0.0155→第二分支 `(0.0145/0.005-4.6)/(-6)=0.28333` |
| B（第二分支+跨段） | 0.97875 | [3,1] | [0.4,1.0] | [0.25, **0.85**] | 36.706 | (18) 最优段组合中点目标 29.320 Mbps；(3.1+1.15)×0.005=0.02125 W 恰好可行；k=1 P_1=0.00575<p0f(0.7)=0.0065→`(1.15-2)/(-1)=0.85` |
| B 反序对照 | 0.97875 | [3,1] | — | [0.275,0.70] | 34.805 | 先弱后强：弱用户占 P_1=0.01025→0.70，强用户只剩 P_0=0.01475→0.275；**证明 (22) 降序排序的必要性**（正序 36.706 > 反序 34.805） |

随机 K=2 细网格核对（`verify_alg1_against_grid`, seed=20261219, 6 例，p_tx∈[0.80,0.98]）：
- 逐 k 按 (26)(24) 独立复算的 `rho_chk` 与返回 rho 全部一致（atol=1e-10）；
- 在 (18) 选定段的连续盒上以 201×201 网格搜索，没有任何格点目标超过 Alg1 的 `Σ R/rho`（容差 1e-4 Mbps）；
- 全部满足功率约束、c_min 约束、段边界。
- `alg1_selftest` 的 `checks` 六项全 True：A_rho_matches, A_obj_matches, B_rho_matches, B_obj_matches, B_order_better, grid_all_ok。例 A/B 的 D_k=[3,3]/[3,1]、rho=[0.25,0.28333]/[0.25,0.85]、obj=46.118/36.706 Mbps 与手算一致（误差 <1e-9）。

---

## 2. Smoke：seed 2000 的 ep0 与 ep3（K=4, M=8）

数据：`gamma0_per_episode.csv` 的 seed=2000 ep0（γ0_min=25.64 dB, mean=42.90 dB, h_seed=201000）与 ep3（γ0_min=14.25 dB, mean=41.25 dB, h_seed=201003）；`rho0 = solve_coord(g0, rho_c=0.5)['rho']=[0.25]*4`；W0=MRT-realized(rho_c=0.5)；SCA 设置同 §1.2；Alg3 E=4, tol=1e-4。产物：`results/zhao_alg3_smoke/smoke_summary.csv`、`smoke_rounds.csv`、`smoke_seed2000_ep{0,3}_history.json`。

| seed/ep | 方法/轮 | 阶段 | 精确 Σc (Mbps) | rho | D_k | SCA 轮数 | feasible / cmin_ok / power_ok |
|---:|---|---|---:|---|---|---:|---|
| 2000/0 | 初值 | MRT-realized | 235.7800 | [0.25×4] | — | — | True / True / True |
| 2000/0 | Alg3 r1 | after_alg1 | 235.7800 | [0.25×4] | [3,3,3,3] | — | True / True / True |
| 2000/0 | Alg3 r1 | after_alg2 | **1236.6325** | [0.25×4] | [3,3,3,3] | 14 (converged) | True / True / True |
| 2000/0 | Alg3 r2 | after_alg1 | 1236.6325 | [0.25×4] | [3,3,3,3] | — | True / True / True |
| 2000/0 | Alg3 r2 | after_alg2 | 1236.6325 | [0.25×4] | [3,3,3,3] | 30 (not conv) | True / True / True |
| 2000/3 | 初值 | MRT-realized | 267.9954 | [0.25×4] | — | — | True / True / True |
| 2000/3 | Alg3 r1 | after_alg1 | 267.9954 | [0.25×4] | [3,3,3,3] | — | True / True / True |
| 2000/3 | Alg3 r1 | after_alg2 | 1207.3489 | [0.25×4] | [3,3,3,3] | 17 (converged) | True / True / True |
| 2000/3 | Alg3 r2 | after_alg1 | 1207.3489 | [0.25×4] | [3,3,3,3] | — | True / True / True |
| 2000/3 | Alg3 r2 | after_alg2 | **1207.4310** | [0.25×4] | [3,3,3,3] | 3 (converged) | True / True / True |

对照只 SCA-30（同 W0、同 rho、fresh `RSMASCAProblem`）：ep0 **1236.6325**（14 轮收敛，0.116 s）；ep3 **1207.3489**（17 轮收敛，0.086 s）。Alg3：ep0 最终 1236.6325（2 轮，总 SCA 44 轮，0.283 s，best=round1），ep3 最终 1207.4310（2 轮，总 SCA 20 轮，0.106 s，best=round2），相对只 SCA **+0.082 Mbps（+0.0068%）**。

- **单调性**：两例的逐轮精确 Σc 全部不降（`after_alg1` >= 上一轮 `after_alg2`；`after_alg2` >= 同轮 `after_alg1`；差均在 0 或 +0.082 以内）。`(23)` 初值 ρ=0.4 经 (24) 压到 0.25 后，W 固定时 Σc 不变（Alg1 目标 = 精确 Σc = 235.78/268.00）；SCA 第 1 轮大幅升到 1236.63/1207.35。
- **可行性**：表中 10 个点的 `feasible=True, c_min_ok=True, power_ok=True`；`a_slack` 均为正。
- **ρ 是否变化**：`rho0` 已是 `0.25`；每轮 Alg1 的 (23) 初值都是 0.4，但 (24) 都把它压到 0.25，最终 ρ 与初值相同。D_k 始终为 [3,3,3,3]（全部 81 个 (18) 组合可行；`alg1_feasible_combos=81`）。
- **物理量**：ep0 初值 MRT p_c_frac=0.5；SCA 后 p_c_frac≈0.00084（几乎全功率给私有流；c_min=0.2 Mbps 很宽），ep3 SCA 后 p_c_frac≈0.00165。这是高 SNR、K=4/8 天线、c_min 较小导致的 SCA 局部点，**不是**原文 Fig. 中可能期望的公共流为主点。

---

## 3. 正式：Zhao 原设置 K=4, M=8（16 个独立 episode × 30 时隙 = 480 步）

### 3.1 数据与协议（重要口径）

- **γ0 来源**：`code/results/zhao_orig_setting/gamma0_per_episode.csv`，4 seeds (2000–2003) × 4 episodes = **16 个 episode**；逐 episode 的 γ0 由 ZhaoChannel（路损 128.1+37.6log10 d_km、shadow 4 dB、M=8、B=10 MHz、Pmax=1 W、d~U(50,500) m 自设）给出。
- **h 生成**：`zhao_beam.make_channel(gamma0, seed=1000+seed*100+episode, M=8)`，每个 episode 抽一次、30 个时隙复用同一 (γ0,h)。**ZhaoChannel 是静态 block fading**（episode 内不移动、γ0 不变；原文未提移动性），因此 480 步只有 **16 个独立信道实例**，各重复 30 次。`bench.csv` 为 480 行（按 t=0..29 逐项复制），`bench_unique.csv` 为 16 行；配对统计以 **n=16 独立 episode** 为主（480 行均值与 16 行均值相同）。
- **rho 来源**：`ZhaoParams(M=8).solve_coord(g0, rho_c=0.5)['rho']`。**16/16 都是 [0.25,0.25,0.25,0.25]**（另验 rho_c=0.2/0.5/0.9/0.95 也全部 0.25；高 SNR + c_min=0.2 Mbps 下计算功率预算很快到 rho_min）。只 SCA 基线用同一 rho。
- **W0**：`zhao_beam.mrt_realized(g0,h,rho0,rho_c=0.5)`（MRT 等功率，w0 对准使 Σc 最大的用户）。
- **只 SCA 基线**：`zhao_sca.sca_solve(h, rho, W0=mr['W'], max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200, solver_tol=1e-6, solver=CLARABEL)`；每个 episode 用 fresh `RSMASCAProblem(4,8,B,1.0)`。另跑 `max_iter=120` 的 SCA-120（同样 fresh problem，其余相同）检查"多给迭代"。
- **Alg3**：`alg3_solve(h, rho, gamma0=g0, params=ZhaoParams(M=8), W0=None (MRT-realized rho_c=0.5), E=4, tol=1e-4, sca_kwargs=SCA_KW)`；每个 episode 用 fresh `RSMASCAProblem`；每轮 inner SCA 30 轮、以上一轮 W 热启动。`a` 用闭式 `evaluate_rsma["a"]`。
- **MRT-realized**：同上 rho_c=0.5 的 `mrt_realized` 精确 Σc。
- **参数**：`p0=0.005, Pmax=1.0 W, B=10 MHz, c_min=2e5 bps, C=(1,0.70,0.40,0.25), A=(-1,-3,-6), B_seg=(2,3.4,4.6), rho_min=0.25, sigma2=1`（原文未给 [23] 数值；这些均为本文设定，见 `zhao.py`）。
- **产物**：`results/zhao_alg3_K4/`：`bench.csv`、`bench_unique.csv`、`summary.csv`、`paired_diff.csv`、`summary_by_seed.csv`、`alg3_rounds.csv`、`alg3_history.json`、`rho0_sensitivity.csv`、`W_alg3.npz`、`W_sca30.npz`、`W_sca120.npz`、`channels.npz`、`run_info.json`；日志 `results/zhao_alg3_K4_stdout.log`。

### 3.2 16 个独立 episode 主结果（`summary.csv`）

| 方法 | 均值 ± std (Mbps) | 中位 | min | max | p05 / p95 | feasible | c_min_ok | 平均耗时 s/ep | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MRT-realized | 310.80 ± 50.84 | 314.47 | 210.27 | 385.62 | 229.40 / 378.18 | 1.000 | 1.000 | 0.0006 | rho_c=0.5；p_c_frac=0.5 |
| 只 SCA-30 | **1286.79 ± 231.97** | 1249.57 | 975.06 | 1654.94 | 975.26 / 1593.15 | **1.000** | **1.000** | 0.0835 | 16/16 收敛，均值 15.06 轮；p_c_frac 0.00123 |
| 只 SCA-120 | **1286.79 ± 231.97** | 1249.57 | 975.06 | 1654.94 | 975.26 / 1593.15 | 1.000 | 1.000 | 0.0783 | 与 SCA-30 **逐 episode 完全相同**（16/16 在 15.06 轮即停） |
| **Alg3 (E=4)** | **1287.07 ± 232.05** | 1249.79 | 975.07 | 1655.81 | 975.42 / 1593.57 | **1.000** | **1.000** | 0.1164 | 2.75 轮均值；总 SCA 22.06 轮；p_c_frac 0.00289；rho_changed 0/16 |

- 480 步展开（16×30 逐项复制）的均值/std 与上表 16 行相同；`n_unique=16, n_steps_replicated=480`。
- 所有方法的可行率、c_min_ok 均为 1.000；Alg3 的 `power_used` 均值 0.999993 W（min 0.999949），`a_slack` 全部正；`alg3_a_feasible` 16/16 True。**注意**：`a_slack` 的最小值仅 **4.60e-5 Mbps（≈46 bps）**（`alg3_history.json` 的 after_alg2 点），即 SCA (43b) 的 1000 bps 裕度是加在 δ 变量上的，精确 W 重算后的 a_slack 不保证 ≥1000 bps；但 16/16 仍严格 `a_feasible=True`（slack>0），c_min_ok=1.000。
- Alg3 的 `mean_total_sca_iters` 22.06（因每轮 inner 30 + 热启动），多于只 SCA-30 的 15.06；但 SCA-120 与 SCA-30 完全相同说明只 SCA 已收敛，Alg3 多出的轮数没有再带来 SCA 目标的实质提升（见 §3.3/§3.4）。

### 3.3 配对差（n=16 独立 episode，`paired_diff.csv`）

| 配对 | 均值差 (Mbps) | 中位差 | p05 / p95 | 平均 gain% | 中位 gain% | 更好 / 更差 / 相等 | 均值比 |
|---|---:|---:|---:|---:|---:|---|---:|
| Alg3 − 只 SCA-30 | **+0.275** | +0.168 | 0.000 / +0.922 | **+0.0212%** | +0.0136% | **14 / 0 / 2** | 1.000214 |
| Alg3 − SCA-120 | +0.275 | +0.168 | 0.000 / +0.922 | +0.0212% | +0.0136% | 14 / 0 / 2 | 1.000214 |
| SCA-120 − SCA-30 | 0.000 | 0.000 | 0.000 / 0.000 | 0.000% | 0.000% | 0 / 0 / 16 | 1.000000 |
| Alg3 − MRT-realized | **+976.27** | +973.22 | +681.59 / +1263.47 | **+318.35%** | +323.98% | **16 / 0 / 0** | **4.1412** |
| 只 SCA-30 − MRT-realized | +975.99 | +973.01 | +681.44 / +1263.05 | +318.25% | +323.95% | 16 / 0 / 0 | 4.1403 |

- Alg3 相对只 SCA-30 的绝对差范围 0.000–1.068 Mbps（最大的是 seed 2001 ep0：1021.36→1022.43，+1.068；其次 2003 ep3 +0.873、2001 ep1 +0.649）；2 个相等的 episode 是 2000 ep0 与 2001 ep3。
- **解释**：16 个 episode 的 Alg3 第 1 轮 `after_alg2` 与 fresh SCA-30 的 Σc **逐 episode 完全相同**（16/16，max|Δ|=0）。之后的额外轮次（第 2–4 轮）用上一轮 W 热启动并重新用闭式 a/精确 αβγδ 线性化，会带来 0–1.07 Mbps 的微小差异；这**不是** ρ 改变带来的（ρ 始终 0.25），而是 SCA 重新线性化的数值路径差异。SCA-120 与 SCA-30 完全一致说明这不是"SCA 没收敛"造成的。**因此不能把 +0.02% 吹成 Alg 1/3 的算法优势。**

### 3.4 Algorithm 3 逐轮/可行性统计（`alg3_rounds.csv`, 16 episodes）

- Alg 1 调用总数 44（rounds 分布：2 轮 8 个、3 轮 4 个、4 轮 4 个；`alg3_converged` 13/16，3 个达到 E=4 上限；`stop_reason`：tol 13、max_rounds 3）。
- **每轮 Alg 1 的 (18) 结果**：44/44 都是 `D_k=[3,3,3,3]`；`alg1_feasible_combos=81/81`（K=4 全 81 组合均满足 (18a)(18b)）；`alg1_feasible=True` 44/44；`relaxed_18b` 44/44 False（未触发弱用户修补）。
- **(23) 初值**：44/44 都是 `rho_init=[0.4,0.4,0.4,0.4]`；**(24)(26) 输出** 44/44 都是 `rho=[0.25,0.25,0.25,0.25]`；每轮 W 固定时的 Alg1 目标 `ΣR/rho` 与精确 Σc 完全相等（rho 未变）。
- **单调性**：44 个 round 的 `after_alg1` 相对上一轮 `after_alg2` 无一降低；44 个 `after_alg2` 相对同轮 `after_alg1` 无一降低（阈 1e-6 Mbps）。Alg 1 本身在 rho 已经是 0.25 时是不动点；SCA 在固定 rho 下单调（本实现取 best feasible，逐点可行）。**注意：这是实测单调，不是全局定理。**
- **ρ 是否真的被 Alg 1 改变**：主实验没有（`rho_changed=0/16`，`alg3_final_rho=rho0` 全部 0.25）。Alg 1 做的实际工作是：从 (23) 的 0.4 初值压到 0.25；因为 rho0 本来就 0.25，所以对最终点没有影响。
- 平均 Alg 1 耗时 ~0.7 ms/次；平均 Alg3 总耗时 0.116 s/episode（SCA-30 0.0835 s/episode）；`alg3_sca_time_s` 平均 0.103 s（含首次 DPP 编译摊销后）。
- 功率/公共流：Alg3 `p_c_frac` 均值 0.00289（SCA-30 0.00123），即高 SNR 下解几乎全给私有流、公共流仅满足 c_min 的下界；Alg3 与 SCA 的功率分配几乎相同（SCA 的微小差异来自重新线性化）。`p_comp=0.062 W`（rho=0.25 时 4×3.1×0.005），`p_tx≈0.938 W`，总功率 0.99999 W。

### 3.5 初值敏感性：`rho0=0.25 / 0.40 / 1.00`（`rho0_sensitivity.csv`）

同一 ep0 / ep3（seed 2000，同一 h，W0=MRT-realized），只改 ρ0；其余同 Alg3(E=4)：

| episode | rho0 | 第 1 轮 Alg1 选段 D_k | (23) rho 初值 | 第 1 轮 Alg1 输出 rho | 第1轮 after_alg1 Σc | Alg3 最终 Σc | Alg3 最终 rho | 轮数 | converged |
|---|---:|---|---|---|---:|---:|---|---:|---|
| ep0 | 0.25 | [3,3,3,3] | [0.4,0.4,0.4,0.4] | [0.25,0.25,0.25,0.25] | 235.78 | **1236.63** | [0.25×4] | 2 | True |
| ep0 | 0.40 | [3,2,3,2] | [0.4,0.7,0.4,0.7] | [0.25,0.70,0.25,0.70] | 176.31 | **950.98** | [0.25,0.6997,0.25,0.70] | 3 | True |
| ep0 | 1.00 | 无可行段（回退） | [1,1,1,1] | [1,1,1,1] | 58.97 | **311.64** | [1×4] | 2 | True |
| ep3 | 0.25 | [3,3,3,3] | [0.4,0.4,0.4,0.4] | [0.25,0.25,0.25,0.25] | 268.00 | **1207.43** | [0.25×4] | 2 | True |
| ep3 | 0.40 | [3,3,2,2] | [0.4,0.4,0.7,0.7] | [0.25,0.25,0.70,0.70] | 193.46 | **1055.43** | [0.25,0.25,0.6963,0.70] | 4 | False (E=4) |
| ep3 | 1.00 | 无可行段（回退） | [1,1,1,1] | [1,1,1,1] | 67.19 | **304.05** | [1×4] | 2 | True |

**为什么会这样（照原文式 (18) 的中点的结构性后果）**：

- ρ0=0.40 时，W0=MRT-realized(rho0=0.40) 的发射功率被算成 `p_tx = 1 - 4×0.005×f(0.4)=1-0.044=0.956 W`，留给计算的预算只有 0.044 W；全选第 3 段的 (18a) 中点需要 `4×0.005×f(0.325)=0.053 W > 0.044 W`，故 (18) 只能选混合段（如 [3,2,3,2]）。之后 SCA 在 `rho=[0.25,0.70,...]` 下仍用满 `Ptx≈0.956 W`，Alg 1 下一轮预算仍不足 → 锁在混合段固定点。**ρ0 越低（0.25）才越可能全选最深段**；ρ0=0.40 的结果不是"Alg1 找到了更差的全局最优"，而是被 (18a) 中点 + SCA 用满功率锁死。
- ρ0=1.00 时，W0 的 `p_tx=0.98 W`，预算 0.02 W，而 (18) 的中点最小消耗 `4×0.005×f(0.85)=0.023 W`，**即使全部取最浅段的中点也不可行**；返回回退 rho=1（连续问题 rho=1 的 `4×0.005×f(1)=0.020 W` 本来就可行）。于是 Alg 3 停在 rho=1，Σc 仅 ~304–312 Mbps。
- **诚实结论**：Algorithm 3 的固定点强依赖 ρ0（以及 W0 决定的 p_tx）。本批主结果选 ρ0=0.25 是因为 `solve_coord` 与只 SCA 基线都用它；若从 ρ0=0.4/1.0 开始，Alg 3 会显著更差。原文没给初值，这属于本文设定的一部分，不能宣称 Algorithm 3 对任意初值都能找到好解。

---

## 4. V2X-LOS 480 步（`results/zhao_beam_fair/cache.npz`）

### 4.1 数据与协议

- **数据**：`code/results/zhao_beam_fair/cache.npz` 的 480 步（4 seed 2000–2003 × 4 episode × 30 step，每步一个不同的 `(gamma0,h)`）；K=8, M=4；γ0 均值 43.48 dB（高 SNR）；`rho_rsmaplus` 全 0.25。
- **只 SCA-30 基线**：直接取第十四批 `code/results/zhao_sca_K8_v2x/bench_v2x.csv` 的 `rsma_sca_*` 列（同 h、同 rho=0.25、W0=MRT-realized(rho_c=0.5)、30 轮、tol=1e-4、patience=2、margin_bps=1000、cmin_margin_bps=200、Clarabel tol=1e-6；每个 step 用同一个复用 `RSMASCAProblem(8,4)`）。该基线均值 1750.21±170.46，**数据来自第十四批原进程**。
- **Alg3**：`alg3_solve(h, rho_rsmaplus[i], gamma0=gamma0[i], params=ZhaoParams() (K=8,M=4), rho_c_init=0.5, E=4, tol=1e-4, sca_kwargs=同 SCA-30)`；一个 `RSMASCAProblem(8,4)` 跨 480 步复用；每轮 inner SCA 30 轮、以上一轮 W 热启动；a 用闭式最优。
- **MRT-realized** / **W-opt 参考**：`bench_v2x.csv` 的 `rsma_mrt_realized_mbps` / `rsma_wopt_mbps`（W-opt 为 fair 的参考值，不属于本批算法）。
- **SCA-120 子集**：对前 24 个 step 用 fresh `RSMASCAProblem(8,4)` 单次跑 `max_iter=120`（其余同 SCA-30，W0=MRT-realized rho_c=0.5），专门检验"Alg3 多出的 SCA 轮数"能否由单次长 SCA 复现；结果 `long_sca_subset_v2x.csv`。
- 实测耗时：480 步主任务 547.85 s（平均 1.141 s/step）+ 24 步长 SCA 约 17.5 s，整条 `v2x` 命令 565.4 s。产物目录 `results/zhao_alg3_v2x/`；日志 `results/zhao_alg3_v2x_stdout.log`。

### 4.2 V2X-LOS 480 步主结果（`summary_v2x.csv`）

| 方法 | 均值 ± std (Mbps) | 中位 | min | max | p05 / p95 | feasible | c_min_ok | 平均耗时 s/step | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MRT-realized | 493.07 ± 29.72 | 495.71 | 389.77 | 562.17 | 441.46 / 540.98 | 1.000* | 1.000* | ~0 | rho_c=0.5，rho=0.25 |
| 只 SCA-30（第十四批既有） | **1750.21 ± 170.46** | 1757.69 | 228.20 | 2106.61 | 1491.28 / 1982.17 | 1.000 | 1.000 | 0.281 | 均值 28.6 轮；收敛 13.75%；p_c_frac 0.208 |
| **Alg3 (E=4)** | **1782.83 ± 140.39** | 1781.79 | 1198.62 | 2121.29 | 1555.31 / 2004.28 | **1.000** | **1.000** | 1.141 | 均值 3.71 轮；总 SCA 迭代均值 90.18（min 17, max 120）；收敛 26.9%；p_c_frac 0.1186 |
| RSMA W-opt 参考（fair） | 1724.58 ± 178.93 | 1728.55 | 1280.47 | 2150.06 | 1449.42 / 1997.83 | 1.000 | — | fair | 多起点 Adam，不同预算/初值，仅作参照 |

*MRT-realized 的可行率未在 `summary_v2x.csv` 中单列；`results/zhao_beam_fair/bench.csv` 的 `mrt_realized_feasible`、`mrt_realized_c_min_ok` 列 480/480 为 True（MRT 均值 493.07 与第十四批 §5.2 一致）。Alg3 480/480 的 `feasible`、`c_min_ok`、`power_ok`、`a_feasible` 全 True；`power_used` 均值 0.999970 W（min 0.998941, max 0.9999997）。

### 4.3 配对差（n=480 个不同 step，`paired_diff_v2x.csv`）

| 配对 | 均值差 (Mbps) | 中位差 | p05 / p95 | 平均 gain% | 中位 gain% | 更好 / 更差 / 相等 | 均值比 |
|---|---:|---:|---:|---:|---:|---|---:|
| Alg3 − 只 SCA-30 | **+32.62** | **+21.41** | −0.0005 / +59.08 | **+3.22%** | **+1.19%** | **455 / 24 / 1** | **1.0186** |
| Alg3 − RSMA W-opt | +58.25 | +23.36 | −220.68 / +353.52 | +4.17% | +1.33% | 265 / 215 / 0 | 1.0338 |
| Alg3 − MRT-realized | +1289.76 | +1292.64 | +1067.32 / +1512.25 | +262.41% | +261.87% | 480 / 0 / 0 | 3.6158 |
| 只 SCA-30 − MRT-realized | +1257.14 | +1267.46 | +1004.72 / +1487.67 | +255.80% | +257.42% | 479 / 1 / 0 | 3.5496 |
| 只 SCA-30 − RSMA W-opt | +25.63 | −7.52 | −276.28 / +333.47 | +2.23% | −0.41% | 230 / 250 / 0 | 1.0149 |

- **必须看清的分布**：Alg3−SCA-30 的均值 +32.62 被少数 baseline 坏局部点放大：step337 基线 **228.2** → Alg3 **1639.3**（+1411.1）、step76 999.0 → 1822.9（+823.9）、step336 1047.1 → 1717.1（+670.0）、step93 1290.9 → 1870.7（+579.8）、step98 +400.9、step160 +381.3；反向 Alg3 更差的最大点是 step41 −401.0（1889.8→1488.8）、step239 −91.3、step259 −25.3。**5% trimmed mean +21.63 Mbps；去掉 top4 正增益与 top1 负增益后 +26.47；p5/p95 Winsor 均值 +22.42**——中位 +21.41 才是"典型步"的增益。Alg3 的 std 140.4 小于基线 170.5（min 1198.6 vs 228.2），即更多 SCA 轮次把最坏点抬高了，但典型步只多 ~1.2%。
- **Alg3 vs W-opt**：均值高 +58.25（+4.17%），但 265/480 更好、215/480 更差，p05 −220.7、p95 +353.5；W-opt 是不同预算/多起点参考，二者不是同一算法预算下的对比，不能称 Alg3 一致优于 W-opt。
- **Alg3 vs MRT**：480/480 提升，均值 +1289.76（3.616×）；只 SCA-30 为 3.550×。提升来自 W 的 SCA，不是 Alg1。

### 4.4 Alg 1 在 V2X 里做了什么（`alg3_rounds_v2x.csv`，1779 次 Alg1 调用）

- **ρ 从未改变**：1779/1779 次 `after_alg1` 的 `rho` 都是 **`[0.25×8]`**；480/480 步最终 rho 全是 0.25（`alg3_rho_changed=0/480`）。round1 的 (23) 初值全部 `[0.4×8]`；round≥2 的 (23) 初值有 111 种模式（部分弱用户为 0.25、其余 0.4），但 (24)(26) 每次都把它们压回 0.25。**Algorithm 1 在 V2X 仍然只是把 ρ 投影到 ρ_min，没有改变点。**
- **D_k 恒为 `[3,3,3,3,3,3,3,3]`**（1779/1779 次，全部 (18) 选到最深段）。
- **(18b) 中点松弛是 V2X 的必需修补**：**1299/1779 次 Alg1 调用**（全部 round≥2；round1 的 480 次没有）至少有 1 个弱用户使 `R_k/c_min<0.325`，字面 (18b) 对三个中点都不可行。触发分布：3 个用户 546 次、4 个用户 751 次、1 个用户 1 次、2 个用户 1 次；我们的补齐（强制 D=3 + (20b) 截断）使 (18) 仍能给出 D=3，随后 (24) 把 ρ 压到 0.25。`n_combos` 分布：6561（480 次，round1 全枚举）/243（513）/81（776）/162（8）/486（2）。**若严格按 (18b) 中点不做任何修补，Algorithm 1 在 480 步的 round≥2 会全部判定无可行段，Algorithm 3 无法继续。**
- **单调性**：1779 个 `after_alg1` 相对上一轮 `after_alg2` 无一降低；1779 个 `after_alg2` 相对同轮 `after_alg1` 无一降低（阈值 1e-5 Mbps）。**全部 480 步 feasible/c_min_ok/power_ok/a_feasible = 1.000**。
- **轮数/停止**：rounds 分布 2 轮 45 步、3 轮 51 步、4 轮 **384** 步；`stop_reason`: tol 129、max_rounds 351；`best_round`: 1→40、2→49、3→32、4→359（best stage 全是 after_alg2）。总 SCA 迭代均值 90.18（min 17, max 120），对比只 SCA-30 的均值 28.6；Alg3 平均耗时 1.141 s/step，是基线 0.281 s/step 的 ~4.1×。`p_c_frac` 均值 0.1186（SCA-30 为 0.2081，W-opt 0.0175）——更多 SCA 轮次把公共流占比往下压了一些，但仍远离 W-opt 的 0.0175。
- **round1 vs 既有 SCA-30 基线**（`alg3_round1_minus_base_mbps`）：均值 +4.62、平均绝对差 9.69、中位 +0.007、p05 −3.35、p95 +6.73、max|Δ|=1389.57；5 步完全相等，248 步 round1 更高、227 步更低。**去掉 top2 绝对差后**（470 步）：均值 +0.026、平均绝对差 1.75、中位 +0.006——大多数步 round1 与基线一致；少数步（337 +1389.6、336 +640.9、93 +458.4、41 −402.2、414 +242.1、115 +165.0、47 −154.3、49 −150.6）差异很大。**原因**：本 Alg3 的复用一个 `RSMASCAProblem` 在 round≥2 还被第 2–4 轮 SCA 调用过，下一步 round1 的 Clarabel 热启动状态与第十四批"每步只跑 1 次 SCA"不同；SCA 是单起点局部方法，数值路径差异会在少数步落到不同局部点（双向）。这不是输入/模型差异；也说明**不能用逐 step 的既有 SCA-30 数字作为"同一求解器状态"的严格对照**，但 470/480 步一致、整体均值差的方向仍可读。

### 4.5 前 24 步的单次 SCA-120 子集（`long_sca_subset_v2x.csv`）

| 指标（n=24） | 数值 |
|---|---:|
| 只 SCA-30 均值 | 1714.76 Mbps |
| 单次 SCA-120 均值 | 1732.94 Mbps（`sc120−sc30` 均值 +18.18，中位 +10.20，19/24 更好；收敛率 70.8%，均值 71.3 轮） |
| Alg3(E=4) 均值 | 1744.89 Mbps |
| Alg3 − SCA-120 | 均值 **+11.96**，中位 **−0.46**，min −6.98，max **+305.70**，9/24 更好、14/24 更差（1 相等） |
| Alg3 − SCA-120（去掉 step10 的 +305.7） | 均值 **−0.81**，中位 −0.46 |

**解读**：典型步上，单次 SCA-120 与 Alg3 几乎相同（Alg3 略低 0.46 Mbps）；Alg3 在 9/24 步更好，但 14/24 更差；+11.96 的均值完全由 step10 一个点（SCA-30 1196.2 → SCA-120 1233.7 → Alg3 **1539.4**）拉高——即 Alg3 的外层热启动/重新线性化偶尔能逃出一个 single-run SCA 逃不出的坏局部点。**所以 V2X 的 +3.22% 不是"Algorithm 1 优化了 ρ"的收益（ρ 从未改变），而是"更多 SCA 轮数 + 热启动重新线性化偶尔逃出坏局部点"的收益；在典型步上，这等价于把 SCA 从 30 轮加到 120 轮左右。**

### 4.6 V2X 小结

- 均值：Alg3 1782.83 > SCA-30 1750.21 > W-opt 1724.58 > MRT 493.07；Alg3 vs SCA-30 均值 +32.62（+3.22%），中位 +21.41（+1.19%），455/480 更好，但 24/480 更差且最大 −401.0；分布明显更紧（std 140.4 vs 170.5，min 1198.6 vs 228.2）。
- 原因不是 Algorithm 1：`rho` 全程 0.25、`changed=0/480`；D_k 恒为 [3×8]；Alg 1 的 (18b) 中点修补在 1299/1779 次调用中必需；round1 ≈ 基线（470/480 步平均绝对差 1.75 Mbps）；Alg3 比基线平均多跑 3.2 倍 SCA 迭代。前 24 步中 Alg3 ≈ SCA-120（中位 −0.46，去掉一个 outlier 后均值 −0.81）。
- 因此：**"Alg3 比只 SCA 好"在"更多 SCA 预算 + 热启动重线性化"这个窄意义上成立（V2X +3.22% 均值，K=4/M=8 下仅 +0.021%），但不能归功于 Algorithm 1（ρ 子问题）**；在 K=4/M=8 中甚至几乎为零。原文排序（V6）仍无法由本批回答。

---

## 5. 与原文的对照、局限与诚实结论

### 5.1 哪些是照原文的，哪些是本文设定/修补

| 项目 | 原文 | 本实现 |
|---|---|---|
| (18) 0–1 定段 | 用现有工具解 0–1 规划；摘要未列 | **穷举** 3^K 个组合（K=4→81，K=8→6561），精确，不用 MILP；标记为 `_alg1_enumerate_18` |
| (23) 初始化 | ρ_k=min{(a_k+r_p,k)/c_min, C_{D_k-1}} | 照做；再 clip 到段区间 |
| (21)(22) 排序 | R_k=a_k+r_k^p 降序 | `argsort(-R)`；手算反例证明降序优于反序（36.706 vs 34.805） |
| (24)(26) 贪心 | 两分支；P_k 扣掉其他用户计算功率和发射总功率 | 照做；另按 (20b)(20c) 截断（原文 (20) 有） |
| (24) 第二分支 | `(P_k/p0 - B_d)/A_d` | 照做；A_d<0 注意除法方向；截断到段区间 |
| Algorithm 1 初始化/步数 | 摘要只有 (23)+(24)(26) 循环 | 补 (18) 定段；无额外迭代，单趟 |
| Algorithm 3 | 交替 Alg1/Alg2，until (12) 目标收敛 | 照做；初值 W0=MRT-realized、a0=闭式、rho0=solve_coord；E=4，tol=1e-4（原文未给，本文设定） |
| Alg 2 | SCA (43)，含 (34)(37)(40)(42)、Taylor | 复用 `zhao_sca.sca_solve`（第十四批实现；带 2 的 (42)、安全裕度 1000/200 bps、Clarabel） |
| (18b) 中点 | `rho_d <= R_k/c_min` | 若 `R_k/c_min < 0.325` 无中点可行→强制最深段 D=3、再用 (20b) 连续截断；标记 `relaxed_18b_users`（Zhao 原设置 0 次；V2X 见 §4） |
| (18a) 中点 | `p0 Σ f(rho_d) <= Pmax-p_tx` | 若中点预算不够但连续可行→返回 `feasible=False` 回退（rho0=1.0 触发） |
| 参数 p0,D,A,B,C,ρmin,cmin | 原文说同 [23]，未给数值 | 本文设定（`zhao.py`）——所以本批是"算法结构照原文 + 参数本文设定"的实验，不是原文 Fig.6–10 的数值复现 |
| a 的口径 | Alg3 用上一轮 a | 用 SCA 后 W 的闭式最优 a（`evaluate_rsma["a"]`），不用带安全裕度的 `a_sca`；保证 Alg1 目标与精确 Σc 一致 |
| 初值/容差/求解器 | 原文未给 | 本文设定；见 §1.2 |

### 5.2 是否真比只 SCA 好？是否更接近原文排序？

- **Zhao 原设置（K=4,M=8，480 步展开）**：Alg3 1287.07 vs 只 SCA-30 1286.79，**+0.28 Mbps / +0.021%**，中位 +0.17，14/16 更好、2/16 相等、0/16 更差。差异来自 SCA 逐轮重新线性化 + 热启动的数值路径，**不是 ρ 变化**（Alg1 全程输出 ρ=0.25，与初值相同）；SCA-120 与 SCA-30 完全相同，说明也不是"SCA 多跑轮数"的收益。**结论：不能说 Algorithm 3 比只 SCA 好；它们在本设置下实质相同。**
- **为什么 ρ 不变**：`solve_coord`（高 SNR、cmin=0.2 Mbps、p0=0.005）在所有 16 个 episode 上都把 ρ 压到 ρ_min=0.25；Alg 1 的 (23) 从 0.4 出发、 (24) 把它压回 0.25，正好是同一个点。若原文 [23] 的参数使 ρ 的最优值不在 ρ_min（或初值给 0.4/1.0），则 Alg1 的行为可能不同——但从 ρ0=0.4/1.0 的实测看，**Alg1 的 (18) 中点近似会锁在差固定点**，所以也不能期待"任意初值下 Alg1 自动找到最优 ρ"。
- **与原文排序（V6）**：本批未重跑 NOMA/SDMA，不能回答"PSCom-RSMA > PSCom-NOMA > PSCom-SDMA"是否更接近。本批只回答 RSMA 内部 Alg3 vs 只 SCA vs MRT；W 优化后的 RSMA vs SDMA 对照仍看第十四批（V2X-LOS RSMA-SCA 1750.21 vs SDMA-SCA 1526.53，+14.65%；V2X W-opt 口径 +20.58%）。
- **MRT 对比**：Alg3 相对 MRT-realized 均值 +976.27 Mbps（4.141×），16/16 提升；与只 SCA 相当（4.140×）。这主要来自 W 的 SCA 优化，不是 Alg1。
- **V2X-LOS 480 步**：Alg3 1782.83 vs 只 SCA-30 1750.21，**+32.62 Mbps（+3.22% 均值，中位 +21.41/+1.19%，455/480 更好，24/480 更差，1 相等）**；但 **rho 全程 0.25（changed 0/480）、D_k 恒为 [3×8]**；round1 在 470/480 步与基线一致（去掉 2 个异常点后平均绝对差 1.75 Mbps）；Alg3 的均值增益主要来自 SCA 总轮数 90.2 vs 28.6 的续跑/热启动重新线性化，以及少数步逃出坏局部点（step337 228→1639 等）。前 24 步单次 SCA-120 均值 1732.94 vs Alg3 1744.89，Alg3−SCA120 中位 −0.46、14/24 更差（+11.96 均值被 step10 的 +305.7 拉高；去掉后 −0.81）。**所以 V2X 的 +3.22% 也不能归功于 Algorithm 1；在典型步上它等价于把 SCA 从 30 轮加到 ~120 轮。** 相对 W-opt：均值 +58.25（+4.17%）、中位 +23.36，但 265/480 更好、215/480 更差（p05 −220.7、p95 +353.5），不是一致更优。

### 5.3 局限（必须写进论文/后续）

1. **初值依赖**：见 §3.5；Algorithm 3 的固定点随 ρ0 剧烈变化（0.25→1236.63，0.4→950.98，1.0→311.64，ep0）。原文未给初值，这是本文设定；不能宣称 Alg3 对任意初值鲁棒。
2. **(18) 的中点近似**：(18b) 在弱用户（R_k/c_min<0.325）无可行中点，本实现强制最深段修补；V2X 的触发次数见 §4；这不是原文明文，是我们的实现处理。 (18a) 在高 p_tx 时中点无可行组合，从 ρ0=1.0 触发回退。
3. **SCA 本身的局部最优/数值问题**：只 SCA 在 16 个 episode 中全部收敛（均值 15.06 轮），但 p_c_frac≈0.001–0.003，几乎全给私有流；这不是全局最优，不能与 W-opt 全局（是多起点 Adam 局部）混为一谈。原文第 14 批已经记录 V2X 高 SNR 下 SCA 对初值/数值敏感。
4. **480 步的独立性**：Zhao 原设置静态 block fading → 16 个独立实例各重复 30 步；配对统计 n=16（不是 480 个独立样本）。V2X-LOS 是 480 个不同 (gamma0,h)（V2X 移动信道），所以 V2X 的 n=480 是独立实例。
5. **参数是本文设定**：p0=0.005、C/A/B、ρmin、cmin 原文未给（"same as [23]"）；本文结果不能当作原文 Fig.6–10 的数值复现。h 的小尺度实现（`make_channel`）与 MRT 初值/SCA 初值也是本文设定。
6. **没跑 SDMA/NOMA**，也没在 Alg3 中联合优化它们；原文排序（V6）未在本批检验。
7. **原文 Algorithm 3 的 (44) 收敛性**：只保证目标非降有界（在精确子问题求解下）；本实现的 Alg2 是 SCA 数值近似、有安全裕度与容差，单调性只是在实测 44 轮（K=4）+ 1779 轮（V2X）上成立，不是严格定理。
8. **V2X 的求解器路径与基线可比性**：V2X 的既有 SCA-30 基线来自第十四批原进程（每步只跑 1 次 SCA，复用同一 `RSMASCAProblem`）；本批 Alg3 的同一 `RSMASCAProblem` 在 round≥2 还被额外 3 轮 SCA 调用，故下一步 round1 的 Clarabel 热启动状态不同，少数步（如 step337、336、93、41）会落入不同局部点；470/480 步 round1 与基线平均绝对差 1.75 Mbps，整体均值仍可比但不能逐 step 当作"同求解器状态"的严格配对。日志出现少量 cvxpy/Clarabel `Solution may be inaccurate` 警告；所有返回点均用精确 `evaluate_rsma` 复核 `feasible=True, c_min_ok=True, power_ok=True`（480/480）。V2X 的 Alg3−SCA30 均值差由少数极端步主导（见 §4.3 的 trimmed mean / 去掉 outlier 统计），不能只报均值。

---

## 6. 产物与复现

### 6.1 文件

- 代码：`code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`。
- Smoke：`code/results/zhao_alg3_smoke/`：`alg1_selftest.json`、`smoke_summary.csv`、`smoke_rounds.csv`、`smoke_seed2000_ep0_history.json`、`smoke_seed2000_ep3_history.json`、`smoke_run_info.json`；日志 `code/results/zhao_alg3_smoke_stdout.log`。
- Zhao 原设置：`code/results/zhao_alg3_K4/`：`bench.csv`（480 行）、`bench_unique.csv`（16 行）、`summary.csv`、`paired_diff.csv`、`summary_by_seed.csv`、`alg3_rounds.csv`、`alg3_history.json`、`rho0_sensitivity.csv`、`W_alg3.npz`、`W_sca30.npz`、`W_sca120.npz`、`channels.npz`、`run_info.json`；日志 `code/results/zhao_alg3_K4_stdout.log`。
- V2X-LOS：`code/results/zhao_alg3_v2x/`（完成后）：`bench_v2x.csv`、`summary_v2x.csv`、`paired_diff_v2x.csv`、`summary_by_seed_v2x.csv`、`alg3_rounds_v2x.csv`、`long_sca_subset_v2x.csv`、`W_alg3_v2x.npz`、`run_info_v2x.json`；日志 `code/results/zhao_alg3_v2x_stdout.log`。

### 6.2 复现命令（在 `E:\Graduation_project\mid-term\code` 下）

```powershell
$py = 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'
& $py scripts\zhao_alg3_bench.py smoke
& $py scripts\zhao_alg3_bench.py orig --E 4
& $py scripts\zhao_alg3_bench.py sensitivity
& $py scripts\zhao_alg3_bench.py v2x --E 4 --long-subset 24
```

- `smoke`：Algorithm 1 自检 + seed 2000 ep0/ep3 的 Alg3 逐轮；约 3–5 s（含首次 cvxpy/Clarabel 编译）。
- `orig`：16 个独立 episode（480 步展开）；含只 SCA-30、SCA-120、Alg3(E=4)、MRT；实测 ~5 s。
- `sensitivity`：rho0=0.25/0.40/1.00 × ep0/ep3；约 4 s。
- `v2x`：480 个 cache 步；E=4；含前 24 步的 SCA-120 单次长跑对照；实测 565.4 s（~9.4 min）。

---

## 7. 附：关键数字出处

- 自检：`results/zhao_alg3_smoke/alg1_selftest.json`（`all_ok=true`）。
- Smoke：`results/zhao_alg3_smoke/smoke_summary.csv`、`smoke_rounds.csv`。
- 正式主表：`results/zhao_alg3_K4/summary.csv`；配对：`paired_diff.csv`；逐轮：`alg3_rounds.csv`；初值：`rho0_sensitivity.csv`；设置：`run_info.json`。
- 对应原文：`docs/Zhao2025-精读-可执行规格.md` §2.1（(18)–(26)）、§2.3（Algorithm 3）；第十四批 `docs/结果-Zhao-第十四批-SCA实现与对照.md`（`zhao_sca.py` 接口、SCA 设置与 V2X/K=8 对照）。
