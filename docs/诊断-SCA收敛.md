# 诊断：重校准 joint ρ 主表的 SCA 收敛率

> 2026-12-20。只读诊断：**未改 `src/` 或 `results/`**；临时脚本 `code/scripts/_scadbg_*` 已删除。
> 证据来源：`code/results/zhao_recal_joint_rho/part_*.csv`（12960 行候选级）、`bench.csv`（480 状态）、
> `code/src/zhao_sca.py`、`code/src/zhao_beam.py`、`zhao.py`，以及 6 状态（part_0 的 step 0–5）history 精确复现
> + 14 组设置的对照扫描。
>
> 复现基准：按主表相同调用顺序重放 `part_0.csv` 的 step 0–5（162 行）与 CSV **逐位一致**
> （`sum_c_mbps` 最大差 1.1e-13，`converged`/`n_iter`/`feasible` 全一致）。

## 0. 一句话结论（TL;DR）

1. **`converged` 是「相对停滞」判据，不是最优性证书，也不是可行性证书。** 判据：从第 2 轮起，SCA 凸子问题目标
   `sca_obj_mbps` 与精确重算的 `sum_c_mbps` **同时** 相对变化 < `tol`，连续 `patience` 轮 → `converged=True`。
   它不检查可行性（全表有 1 行 `converged=True & feasible=False`），也不要求 SCA 比初值好（6 状态默认样本中
   RSMA 10 个 converged 候选里 5 个 `best_iter=0`，返回的是 MRT 初值）。
2. **RSMA 5.2% 不是 Clarabel 解不准，也不是数值失败**：6 状态默认设置下 RSMA 1537 次迭代里
   `optimal` 1531 次、`optimal_inaccurate` 只有 6 次；44/54 个未收敛候选全部跑满 30 轮，**末轮相对变化中位数
   `rel_s=5.5e-4`、`rel_e=4.7e-4`（≈ 5 倍 tol）**，目标仍在缓慢上升（如 step0 scalar：it20 949.7 → it30 953.7）。
   「5.2%」主要是 `tol=1e-4` + `max_iter=30` 的停止判据卡出来的，**不是 SCA 失败**。
3. **SDMA 93.8%**：剩余的 6.2% 被选候选也主要是「30 轮还没到 1e-4」（未收敛 692/705 是 n_iter=30）；
   不可行只有 14/4320 条（13 条 n_iter=0 的 cmin 不可行 + 1 条 converged 但不可行）。
4. **NOMA 0% 不是 tol 问题**：3898/4320（90.2%）候选 **`n_iter=0`**——Clarabel 第一次求解就
   `SolverError`（`InsufficientProgress`/`NumericalError`）或 `infeasible_inaccurate`；**全表 480 个被选 NOMA 候选
   全部 n_iter=0、全是 scalar ρ**。主表的「NOMA-SCA」列 = **4 个 MRT 初值里取最好的那个（exact optimal-a 评估）**，
   一次 SCA 迭代都没发生。改 tol / max_iter / patience / solver_tol 都救不了（扫描里 NOMA 每一组设置都是 51/54 个
   `n_iter=0`，冷启动组 53/54）。
5. **反直觉、但很重要**：`converged` 与 `sum_c` 是**负相关**的。被选候选里 RSMA：converged 均值 917.4，
   unconverged 均值 1000.2；SDMA：586.0 vs 631.2。**不能拿 converged 当筛选条件**：只保留 converged 候选时，
   RSMA 均值会从 995.9 掉到 496.6（−50%，且 95/480 个状态一个 converged 候选都没有）；SDMA 588.8→583.9；
   NOMA 293.7→198.4。高价值候选恰恰是「跑 30 轮还没停」的那批。
6. **另发现一个比 tol 更根本的可行性口径问题（会动主表数值，建议 lead 优先看 §5.1）**：
   `evaluate_*` 的功率容差 `_POWER_TOL=1e-9` W 比 Clarabel 的 `solver_tol=1e-6` 严 3 个量级。6 状态默认复跑里，
   **RSMA 290/1537（18.9%；其中 232 条是 power）、SDMA 570/1108（51.4%，全是 power）的 SCA 迭代点被判为不可行**，
   但功率只超了 1e-9–6.8e-6 W（Pmax=1 W）！于是 `best` 回退到初值/早期点：如 SDMA step0 u0.30 的轨迹算到 711.8 Mbps，
   却因为末轮 `power_used=1.0000000668 W` 被拒，返回初值 174.61（`best_iter=0`）。在 6 状态前缀上，若只放开功率
   超限（其他可行性仍严），被选 SDMA 均值 668.5→718.5（+7.5%），RSMA 不变 → RSMA/SDMA 从 1.424→1.325（−7.0%）。
   **当前 1.69× 是否被这个口径影响，必须先在全表复核。**
7. **建议**（细节 §6）：
   - 先修 `_POWER_TOL`（或对 W 做功率投影），三方案同一规则；修完重跑主表并重报。
   - SCA 参数（调用层，无需改 src，三方案同一组值）：**保持严格判据**用
     `max_iter=200, tol=1e-4, patience=2, solver_tol=1e-6`（6 状态：RSMA 候选收敛 18.5%→85.2%、被选 6/6 收敛；
     SDMA 100%；均值 RSMA +5.5%、SDMA 0；wall 3.0×）；若接受把判据放宽 10 倍，可用
     `max_iter=100, tol=1e-3, patience=8, solver_tol=1e-6`（RSMA 96.3%、SDMA 100%；均值 +0.9%、0；wall 1.37×）。
   - 不重跑也行，但必须把 **feasible 与 converged 分开写**、写清判据、**不拿 converged 筛**；NOMA 不能叫 SCA。

---

## 1. `converged` 的判定标准（逐行读 `code/src/zhao_sca.py`）

### 1.1 判据

三个 solver 的循环完全同构（RSMA 1057–1066 行、SDMA 1157–1166 行、NOMA 1245–1254 行）：

```python
if prev_surr is not None and np.isfinite(surr) and np.isfinite(prev_surr):
    rel_s = abs(surr - prev_surr) / max(abs(prev_surr), 1e-15)          # 凸子问题目标
    rel_e = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)  # 精确重算 Σc
    if rel_s < tol and rel_e < tol:
        small += 1
    else:
        small = 0
    if small >= int(patience):
        converged = True
        break
```

要点：

- **两个量都要小于 `tol`（相对变化）**：`sca_obj_mbps`（cvxpy 求出的凸子问题最优值，`problem.prob.value`）与
  `sum_c_mbps`（用新 W 的精确 `evaluate_*` 重算；**a 用 `ZhaoParams.optimal_a` 闭式最优分配，不是 solver 的 a**）。
- 比较从 **第 2 轮** 才开始（第 1 轮 `prev_surr=None`）；`patience=2` 时最早在第 3 轮收敛。
- `converged=True` ⇔ 在 `max_iter` 以内出现了 ≥ `patience` 次**连续**的「双低」。
- **没有** KKT gap / 对偶证书 / 目标变化绝对阈值 / 可行性条件。
- `n_small` 只在 **RSMA** 的返回 dict 里（1076 行）；SDMA / NOMA 的 out 没有 `n_small`（诊断字段不齐，不影响数值）。
- 收敛后停在**第一次**满足 `small>=patience` 的迭代；**不保证 `best_iter` 是最后一轮**。

### 1.2 `n_iter` / `best_iter` / `history` / `best`

- `history[0]` = 初值行（status="init"，`sca_obj_mbps=None`）；之后每轮一行 `_metric_row`（862–888 行）：
  `iter, sca_obj_mbps, sum_c_bps, sum_c_mbps, feasible, a_feasible, c_min_ok, power_ok, power_used_w, tx_power_w,
  p_c_frac, r_0c_mbps, min_c_mbps, sum_a_lo_mbps, a_slack_mbps, sum_c_sca_a_mbps, status, wall_s, solver_iters` (+W)。
- **`n_iter = len(history)-1`** = 实际做过的 SCA 求解次数。三种停止方式：
  (a) `converged=True` 提前 break → `n_iter ≤ max_iter`；
  (b) 跑满 `max_iter` 仍未满足 → `converged=False, n_iter=max_iter`；
  (c) solver 返回非 `optimal/optimal_inaccurate`（或 `read_solution` 为 None）→ `break`，`converged=False,
  n_iter<max_iter`，`last_status` 记录 `"None: SolverError: ..."` 或 `"infeasible: ..."`。
- **`best` 的选法**：从 `history` 里取 **`feasible=True` 且 `sum_c_mbps` 最大**的那一行；没有可行点则 `best` 保持初值
  （`best_iter=0`）。返回的 `sum_c_mbps`、`feasible`、`W_sca` 都是这个 `best` 点再精确评估一遍。
  `best_iter` 是它的迭代号。**所以「返回的是 best feasible 点」，不是最后一轮。**
- `_best_row_index(history)`（891–900 行）实现的是同一逻辑，但 **在 `sca_solve/sdma_sca_solve/noma_sca_solve` 里从未被调用**
  （dead code；三处都是循环里在线维护 `best`）。
- 结果里的 `sum_c_mbps` 与 `history` 里的同一行一致；`sum_c_sca_a_mbps` 是「用 solver 的 a」算的对照，仅诊断。

### 1.3 `feasible`、margin 与 repair

- `feasible` 是精确评估（`evaluate_rsma/sdma/noma`，146–275 行）的三个与：
  - `a_feasible`：RSMA/NOMA 用闭式 `optimal_a`（`zhao.py:153–163`）：`sum(max(0, c_min·ρ−r_p)) ≤ r_0c + 1e-6`
    （**1e-6 是 bps**；失败时 a 回退为 a_lo，`sum_c` 仍会算出来但 `feasible=False`）；SDMA 恒 True（无 a）。
  - `c_min_ok`：`all(c ≥ c_min − 1e-6 bps)`（`_CMIN_TOL_BPS=1e-6`，99 行）。
  - `power_ok`：`power_used ≤ P_max + _POWER_TOL`，**`_POWER_TOL = 1e-9` W**（100、174/217/260 行）。
- **SCA 链路没有任何 repair / 投影**：`repair_used`、`repair_cmin` 只属于 `zhao_beam.py` 的 Adam W-opt
  与 `zhao_env` 的 DQN 动作投影（grep 可证：`zhao_sca.py` 里没有 repair 字样），主表没调用。
  因此「feasibility 依赖 repair」= 否；surrogate 求解完后仅凭 W 的精确重算判定，被拒的迭代点不会做任何修正。
- margin（`SCA_KW`，三方案**数值**相同但语义随模型结构不同）：
  - RSMA：`margin_bps=1000` 加在 (43b) 右端：`sum a + 0.001 Mbps ≤ B log2(1+δ)`；`cmin_margin_bps=200` 加在 (43c)
    每用户：`c_k ≥ c_min + 0.0002 Mbps`。
  - SDMA：`SDMASCAProblem.set_params` 里 `mar = margin_bps + cmin_margin_bps = 1200 bps` 加在每用户速率底线
    `tv ≥ c_min·ρ + 0.0012`（SDMA 没有 (43b)）。
  - **NOMA：`v2x_recal_joint_rho.py:101–104` 显式传 `margin_bps=0.0, cmin_margin_bps=0.0`** ——与 RSMA/SDMA 不一致。
    数值上只差 0.0012 Mbps，对目标可忽略；但 NOMA 在边界上 `feasible` 会抖（§3.5），且「三方案同协议」需要在
    表注里交代。建议：修复 NOMA 后统一传同一组 margin；当前至少写明。
- `_POWER_TOL` 的问题见 **§5.1**（这是本次诊断最意外的发现）。

### 1.4 可复现性：`problem` 复用 + `warm_start=True` → 结果依赖调用顺序

`_BaseSCAProblem.solve`（298–330 行）第一次尝试 `warm_start=True`；`v2x_recal_joint_rho.py` 每个进程内
**三种方案各复用一个 problem 对象**（`prob = {...}`，77–79 行），跨 candidate、跨 state 连续复用。
实测（同一台机、同一 Python）：

- **按主表顺序重放**（step 0→5，scheme 序 rsma→sdma→noma，candidate 序 scalar→u0.25→…→u0.60，共 162 行）：
  与 `part_0.csv` 的 `sum_c_mbps` 最大差 **1.1e-13**，`converged/n_iter/feasible` 全一致。→ 主表**可精确复现**，
  前提是调用顺序一致。
- **换顺序/冷启动就变**：同一 step1 scalar 若在全新 ctx 里首跑，得 `1003.59, n_iter=16`（主表为 `1003.96, n_iter=20`）。
  6 状态默认设置改成每次 `warm_start=False`：被选 SDMA 均值 668.5→628.6（**−6.0%**），RSMA 被选均值不变、
  候选均值 631.1→591.2（−6.3%）；6 个状态里有 4 个换了被选 SDMA 候选。
- 结论：**「可复现」= 同脚本、同状态/候选顺序、同 problem 复用方式**。改候选顺序、改候选数、或加冷启动，
  必须三方案一起重跑，不能混；不要只换某个方案。我们的扫描每组都新建 ctx、从 step 0 按主表顺序跑到 step 5
  （= part_0 的前缀），所以与主表同源可比。

### 1.5 其它小发现（不影响主表数值）

- **SDMA 的 scalar ρ 在 480/480 状态都 = 0.25**（全 8 维相同），与 u0.25 行**完全重复**（sum_c 最大差 0.0，
  converged/n_iter/取值全同）。所以 SDMA 的「9 个候选」实际只有 **8 个不同 ρ**；主表里 SDMA 被选候选没有
  scalar/u0.25（都是 u0.30–u0.50）。
- NOMA / RSMA 的 scalar ρ 有 100 / 51 个不同取值（不是 uniform）。
- `sca_solve` 的 `sum_c_sca_a_mbps`、`n_small` 等诊断字段三方案不齐（SDMA/NOMA 少了 `n_small`）；`_best_row_index` 未用。
- `evaluate_*` 里 `c_min` 的容差是 1e-6 **bps**（=1e-12 Mbps），非常紧；有 margin 时（RSMA/SDMA）无碍，
  NOMA 的 0/0 margin 边界会抖（§3.5）。

---

## 2. 全量 12960 候选的统计（`part_*.csv` + `bench.csv`）

### 2.1 收敛 / 可行 / n_iter（按方案 × 候选类型）

`ctype=scalar` 指该方案的标量 ρ；`uniform` 指 u0.25–u0.60 的 8 个均匀 ρ。

| 方案 | 类型 | n | converged | feasible | n_iter 均值 | n_iter 中位 | Σc 均值 (Mbps) | 平均耗时/cand |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RSMA | scalar | 480 | 6.7% | 100% | 29.48 | 30 | 955.7 | 0.363 s |
| RSMA | uniform | 3840 | 15.8% | 100% | 28.75 | 30 | 599.2 | 0.344 s |
| SDMA | scalar | 480 | 77.1% | 100% | 22.08 | 22 | 215.4 | 0.111 s |
| SDMA | uniform | 3840 | 84.5% | 99.6% | 21.10 | 20 | 373.1 | 0.089 s |
| NOMA | scalar | 480 | 0.0% | 100% | **0.00** | 0 | 293.7 | 0.030 s |
| NOMA | uniform | 3840 | 5.7% | 100% | 2.23 | 0 | 202.7 | 0.046 s |

按方案合计（各 4320 候选）：

| 方案 | converged | feasible | n_iter 均值 | 未收敛但 n_iter=30 | 未收敛且早停 (n_iter<30) | 耗时合计 (s) | 每状态 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RSMA | 637 (14.75%) | 4320 (100%) | 28.83 | 3675 | 8 | 1495.7 | 3.12 |
| SDMA | 3615 (83.68%) | 4306 (99.68%) | 21.21 | 692 | 13 | 394.0 | 0.82 |
| NOMA | 217 (5.02%) | 4320 (100%) | 1.98 | 143 | 3960 | 192.3 | 0.40 |

- 全表候选级耗时合计 **2082 s**（单进程；原 8 分片 ~5 min）。
- **未收敛的 n_iter 绝大多数 == max_iter=30**：RSMA 3675/3683（99.8%），SDMA 692/705（98.2%）。也就是说
  未收敛不是被 patience 停的（patience 只会让 converged=True），而是**跑满 30 轮没达到 1e-4**。
- RSMA 的 8 条早停（n_iter<30 且未收敛）：step113 u0.50(15), step123 u0.50(1), step213 u0.35(2), step241 u0.60(1),
  step287 u0.55(1), step365 u0.60(0), step372 u0.60(22), step429 scalar(2) —— 数量很小，未逐条追 last_status。
- SDMA 的 13 条 n_iter=0 全部是 **feasible=False**（cmin 不可行；u0.60 ×11、u0.55 ×2，均 n_iter=0），
  另有 1 条 **converged=True 但 feasible=False**：step318 u0.35，110.40 Mbps，n_iter=28。
  它不会被选（bench 选 feasible 的 u0.40=399.32），但它证明 **converged 不含可行性**。
- **`converged=True & feasible=False` 全表仅此 1 条**；`converged=True` 的 637+3615+217 = 4469 条，其中 feasible 4468。

### 2.2 按候选 ρ 看收敛率（全量 480 状态，每格 480 个）

| ρ 候选 | RSMA conv | SDMA conv | NOMA conv |
|---|---:|---:|---:|
| scalar | 6.7% | 77.1% | **0.0%** |
| u0.25 | **60.6%** | 77.1% | **45.2%** (217/480) |
| u0.30 | 7.9% | 59.6% | 0.0% |
| u0.35 | 13.3% | 88.3% | 0.0% |
| u0.40 | 12.5% | **99.0%** | 0.0% |
| u0.45 | 4.8% | 97.7% | 0.0% |
| u0.50 | 2.3% | 97.5% | 0.0% |
| u0.55 | 9.2% | 87.5% | 0.0% |
| u0.60 | 15.4% | 69.4% | 0.0% |

- RSMA 的 u0.25（平均 Σc 仅 242.6）收敛率 60.6%，而高价值 u0.30（792.6）只有 7.9%——**收敛率跟着「目标小/变化小」
  走，不跟「解得好」走**。u0.25 的 Pcomp 巨大（例：step0 u0.25 的 `Ptx=0.008 W`），目标量级小，容易满足相对判据。
- NOMA **只有 u0.25 能跑过第 1 轮**（422/480 个 u0.25 候选 n_iter>0，217 个收敛）；其余 8 类候选（含 scalar）全部
  `n_iter=0`。所以 NOMA 的 5.02% 候选级收敛率 = 217/4320。

### 2.3 被选候选（`bench.csv`：feasible 且 Σc 最大）

| 方案 | 被选 converged | 被选候选分布 | 被选均值 | converged 被选均值 | unconverged 被选均值 |
|---|---:|---|---:|---:|---:|
| RSMA | **25/480 = 5.21%** | scalar 290、u0.30 151、u0.35 38、u0.40 1 | 995.9 | 917.4 | 1000.2 |
| SDMA | **450/480 = 93.75%** | u0.35 224、u0.40 189、u0.45 45、u0.30 13、u0.50 9 | 588.8 | 586.0 | 631.2 |
| NOMA | **0/480 = 0%** | scalar 480 | 293.7 | — | 293.7 |

- 被选候选 `n_iter`：RSMA 455/480 停在 30；SDMA 38/480 停在 30；**NOMA 480/480 是 n_iter=0**。
- 被选 NOMA 的 `n_iter=0` 意味着它的数值 = 4 个初值（best_mrt、mrt_weakest、sum_unit、sum_invsqrt）里
  exact 评估最好的那个；`_mrt_noma_init` 的 best_mrt 还先在 K 个 MRT 方向里取最优。所以 **NOMA 列 = 多初值 MRT 基线**，
  不是 SCA 解（详见 §5.2）。

### 2.4 converged 与 Σc 的关系：不能按 converged 筛选

- 被选：RSMA converged 917.4 < unconverged 1000.2；SDMA converged 586.0 < unconverged 631.2。
- 候选级：RSMA converged 均值 470.9 vs unconverged 667.9；SDMA converged 375.8 vs unconverged（n_iter=30 的 692 条）255.5。
  （SDMA 的另一批 unconverged 是 13 条 n_iter=0 不可行，均值 70.6。）
- **若「只保留 converged 候选，再每状态取最大」**（演示这个筛选的破坏性）：

| 方案 | 有 ≥1 个 converged 候选的状态 | 最佳 converged 的均值 | 原 best-feasible 均值 | 比值 |
|---|---:|---:|---:|---:|
| RSMA | 385/480 | **496.6** | 995.9 | **0.499** |
| SDMA | 480/480 | 583.9 | 588.8 | 0.992 |
| NOMA | 217/480 | 198.4 | 293.7 | 0.675 |

→ 「converged-only 主表」会把 RSMA 砍半、把 95 个状态变成空，结论完全变样；**不可用**。

### 2.5 feasible 与不可行

- RSMA 4320/4320 feasible；NOMA 4320/4320 feasible；SDMA 4306/4320（14 不可行：13 条 n_iter=0 的 u0.55/u0.60
  + 1 条 step318 u0.35 converged）。
- **SCA 没有 repair**；feasible 是 W 的精确评估结果。被选规则是「feasible 且 Σc 最大」，不是「converged 且最大」。
- 注意：`feasible=True` 只说明**返回的那个点**可行；被丢弃的迭代点（以及 §5.1 的功率口径）是另一回事。

---

## 3. 6 状态 history 诊断（默认设置；精确复现 part_0 的 step 0–5）

### 3.1 样本与复现

- 样本：step 0–5（seed 2000 的 ep0 前缀），每方案 54 个候选（6×9），三方案共 162 行。
  默认设置 `SCA_KW = dict(max_iter=30, tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200, solver_tol=1e-6)`，
  RSMA `W0=MRT-realized(ρ_c=0.5)`，SDMA 默认初值，NOMA 4 初值取最好。
- 重放 162 行 → 与 `part_0.csv` **逐位一致**（最大差 1.1e-13）。
- **注意**：6 状态是前缀、不是随机抽样：其绝对均值（RSMA 952.2 / SDMA 668.5 / NOMA 264.6，比值 1.424）
  与 480 全表（995.9 / 588.8 / 293.7，1.691）不同；**只用它做同状态上的相对比较（Δ、收敛率变化）**。
- 默认 6 状态：RSMA 10/54 converged（18.5%），SDMA 48/54（88.9%），NOMA 1/54（1.9%）；
  被选收敛：RSMA 1/6、SDMA 5/6、NOMA 0/6。

### 3.2 代表性 history（default）

| case | 初值 → 返回 Σc | n_iter / best_iter | 末轮 rel_s / rel_e | 结论 |
|---|---|---:|---|---|
| RSMA s0 scalar | 159.77 → **953.68** | 30 / 30 | 2.67e-4 / 2.86e-4 | 30 轮全 `optimal`；目标还在涨；未收敛 |
| RSMA s0 u0.30 | 185.97 → **1082.26** | 30 / 30 | 6.47e-4 / 6.46e-4 | 同上（被选候选） |
| RSMA s1 scalar | 221.26 → **1003.96** | 20 / 20 | 7.83e-5 / 6.59e-5 | 第 19→20 轮双低，`converged=True` |
| RSMA s0 u0.25 | 200.48 → **200.48** | 20 / **0** | 7.50e-5 / 7.44e-5 | converged 但 best_iter=0：轨迹到 761.9 但全被 `power_ok=False` 拒 |
| SDMA s2 u0.30 | 171.18 → **822.50** | 30 / 29 | 1.33e-3 / 1.11e-3 | it29 可行 822.50；it30 精确 823.41 但 power 超限被拒 |
| SDMA s3 scalar | 199.43 → **199.43** | 30 / **0** | 3.23e-5 / 8.06e-7 | 轨迹到 526.0 但全被 power 超限拒；且 maxrun=1<patience=2 |
| SDMA s0 u0.35 | 150.07 → **652.37** | 26 / 26 | 5.81e-5 / 4.60e-5 | 前 15 轮 power 超限被拒，it20 起可行；26 轮收敛 |
| NOMA s0 u0.25 | 89.81 → **160.82** | 20 / 19 | 2.77e-6 / 9.22e-6 | sum_invsqrt 初值；4 次 inaccurate 警告；it20 可行=False（power）→ best=it19 |
| NOMA s0 scalar | 234.86 → **234.86** | **0** / 0 | — | 4 个初值首轮全部 `SolverError`；返回 best_mrt |

RSMA s0 scalar 的轨迹（节选）：it1 249.35 → it5 473.62 → it10 814.65 → it15 945.79 → it20 949.69 → it25 951.95
→ it27 952.42 → it28 952.91 → it29 953.40 → it30 953.68（`rel_s` 末 5 轮：5.14e-4, 5.14e-4, 1.15e-4, 5.14e-4, 2.67e-4）。
**没有震荡，也没有卡死；只是 1e-4 的线在 30 轮内够不着。**

### 3.3 判据卡在哪：rel_s vs rel_e

默认 6 状态 RSMA 的 44 个「跑满 30 轮未收敛」候选：

- 末轮 `rel_s`：10/25/50/75/90 分位 = 1.60e-4 / 3.19e-4 / **5.54e-4** / 1.35e-3 / 2.35e-3；
  末轮 `rel_e`：1.07e-4 / 2.17e-4 / **4.72e-4** / 8.87e-4 / 1.88e-3。
- 末轮 **双低（<1e-4）只有 1/44**；末轮 `rel_s<1e-3` 28/44，`rel_e<1e-3` 34/44。
- 1276 次「前后两轮比较」里：双低 1 次；**只 `rel_e<1e-4`（被 rel_s 卡）25 次**；只 `rel_s<1e-4` 2 次；两者都 ≥1e-4 1248 次。
  → 若只看精确目标，会稍早达标；**联合判据更常被 surrogate 的残差拖住**。
- 结论：`1e-4` 比末轮的真实相对步长小 3–13 倍；典型末轮 4–6e-4。**把 tol 放到 1e-3 恰好能覆盖这批**（见 §4）。
- SDMA 6 状态只有 6 个未收敛候选（全 n_iter=30）：step0 u0.30 末轮 3.57e-4；step2 u0.30 末轮 1.33e-3（途中曾到
  1.07e-4 又跳回）；step4 scalar/u0.25 末轮 ~1e-3；step3 scalar/u0.25 在 it30 才首次双低
  （`n_small_1e-4=1`, `maxrun=1`），**差一轮 `patience=2`**。到 60 轮（S1）SDMA 就 100% 收敛。

### 3.4 `converged` 不等于「SCA 改进了初值」

默认 6 状态里：

- RSMA：`best_iter==0` 的有 7/54（其中 **5 个是 converged**）；`best_iter==n_iter` 41/54。
- SDMA：`best_iter==0` 16/54（其中 **11 个 converged**）；`best_iter==n_iter` 34/54。
- NOMA：`best_iter==0` 52/54（51 个 n_iter=0 + 1 个 n_iter=1 但初值最好）。

即 **converged=True 可以只是「轨迹停了」而返回的是 MRT 初值**（u0.25 类候选尤其明显：SCA 的精确 Σc 一路升到 700+
但被 `power_ok=False` 拒 → best 仍是初值）。所以别把 converged 当「SCA 有用」的证据；也别把「返回初值」当作「SCA 没改善」。

### 3.5 NOMA 的 history

- 6 状态 54 个 NOMA 候选：**51 个 n_iter=0**（其中 30 个 `last_status = "None: SolverError: Solver 'CLARABEL' failed..."`，
  21 个 `infeasible_inaccurate`）；n_iter=1 两个（`infeasible_inaccurate`）；唯一 converged 是 step0 u0.25
  （u0.25 的 4 个初值里只有 `sum_invsqrt` 跑起来）。
- 唯一跑起来的轨迹是**剧烈震荡**：s0 u0.25 sum_invsqrt：89.81 → 118.36 → 129.65 → 147.24 → 152.55 → 159.74 →
  **156.43 → 153.82** → 159.29 → 158.24 → 158.19 → 160.08 → 158.88 → 160.51(不可行) → 160.60 → 160.73 →
  159.97 → 160.71(不可行) → 160.82(不可行) → 160.82(可行) → 160.84(不可行, it20)。
  4 次 `optimal_inaccurate`、4 次 "Solution may be inaccurate" 警告；最后 converged 是碰巧在 it19→20 连续两次
  <1e-4 的小变化。`best_iter=19`（it20 虽 exact 160.836 但 `feasible=False`——power 略超，NOMA margin=0 时边界更易抖）。
- 也就是说 NOMA 的 5.0% 候选级收敛（217/4320，全 u0.25；占 u0.25 的 45.2%）是**数值噪声里偶然撞上判据**，不可当正常 SCA 收敛。

---

## 4. 设置扫描（6 状态 × 14 组，三方案同一组参数）

### 4.1 设计

- 固定同一 6 状态（part_0 的 step 0–5）、同一候选集（9 个/方案）、同一顺序（同主表）、同一初值规则
  （RSMA `W0=MRT-realized(ρ_c=0.5)`；SDMA 默认；NOMA 4 初值取最好）、同一 margin（RSMA/SDMA 1000/200，NOMA 0/0）。
- **每一组设置三方案使用完全相同的 `max_iter / tol / patience / solver_tol`**；W0、margin、候选集、选优规则都不变。
- 每组新建 ctx（fresh problem），从 step0 按主表顺序跑；默认组 S0 与 CSV 完全一致（162/162）。
- 冷启动组（`cold=True`）把 `_BaseSCAProblem.solve` 的所有尝试都改成 `warm_start=False`，其余不变；仅作对照。
- 「均值」列是**每状态从 9 个可行候选里取 Σc 最大的那个**再对 6 状态平均（= 主表的选法，6 状态版）。
  6 状态绝对均值 ≠ 480 全表，只看 Δ 与收敛率变化。

### 4.2 结果总表

| 设置 | max_iter | tol | patience | solver_tol | cold | RSMA conv | SDMA conv | NOMA conv | RSMA 被选均值 | SDMA 被选均值 | ΔRSMA | ΔSDMA | wall (6状态) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S0 默认** | 30 | 1e-4 | 2 | 1e-6 | 否 | 18.5% | 88.9% | 1.9% | 952.2 | 668.5 | — | — | 20.5 s |
| S1 | 60 | 1e-4 | 2 | 1e-6 | 否 | 33.3% | 100% | 1.9% | 994.9 | 668.5 | +42.7 | 0 | 38.3 s |
| S2 | 100 | 1e-4 | 2 | 1e-6 | 否 | 50.0% | 100% | 1.9% | 1000.3 | 668.5 | +48.1 | 0 | 53.7 s |
| **S3** | **200** | **1e-4** | **2** | **1e-6** | 否 | **85.2%** | **100%** | **1.9%** | **1004.3** | **668.5** | **+52.1** | **0** | **60.9 s** |
| S4 | 60 | 1e-3 | 2 | 1e-6 | 否 | 96.3% | 100% | 1.9% | 954.5 | 648.5 | +2.3 | −19.9 | 21.2 s |
| S5 | 100 | 1e-3 | 2 | 1e-6 | 否 | 100% | 100% | 1.9% | 954.5 | 648.5 | +2.3 | −19.9 | 21.7 s |
| S6 | 100 | 1e-4 | 4 | 1e-6 | 否 | 42.6% | 100% | 1.9% | 1000.5 | 668.5 | +48.3 | 0 | 57.2 s |
| S7 | 60 | 1e-3 | 4 | 1e-6 | 否 | 92.6% | 100% | 1.9% | 958.1 | 648.7 | +5.9 | −19.8 | 24.4 s |
| S8 | 100 | 1e-4 | 2 | **1e-8** | 否 | 51.9% | 100% | 0.0% | 999.8 | 692.3 | +47.6 | +23.8 | 60.1 s |
| S9 | 100 | **3e-4** | 2 | 1e-6 | 否 | 79.6% | 100% | 1.9% | 994.3 | 656.7 | +42.1 | −11.8 | 36.1 s |
| **S10** | **100** | **1e-3** | **8** | **1e-6** | 否 | **96.3%** | **100%** | **1.9%** | **961.0** | **668.5** | **+8.8** | **0** | **28.0 s** |
| S11 | 200 | 1e-3 | 4 | 1e-6 | 否 | 100% | 100% | 1.9% | 958.1 | 648.7 | +5.9 | −19.8 | 23.9 s |
| S_cold | 30 | 1e-4 | 2 | 1e-6 | **是** | 13.0% | 87.0% | 0.0% | 952.2 | **628.6** | 0 | **−39.9** | 24.1 s |
| S_cold2 | 100 | 1e-3 | 4 | 1e-6 | **是** | 88.9% | 98.1% | 0.0% | 957.3 | 618.6 | +5.1 | −49.8 | 23.9 s |

> conv 为候选级（每方案 54 个）；「被选均值」= 6 状态每状态取 feasible 且 Σc 最大的候选。
> 被选候选的收敛率：S0 RSMA 1/6、SDMA 5/6、NOMA 0/6；S3 RSMA **6/6**、SDMA 6/6；S10 RSMA 6/6、SDMA 6/6；
> S4/S5/S9/S11 RSMA 6/6、S7 RSMA 5/6；S1 RSMA 1/6；S2 RSMA 3/6；S6 RSMA 2/6。
> 耗时：RSMA/SDMA 分开：S0 15.4/3.9 s；S3 55.2/4.4 s；S10 21.0/5.4 s；S8 53.6/5.1 s；S0 的 NOMA ~1.2 s（基本没跑）。

### 4.3 读表要点

1. **只加 max_iter、不动 tol（S1→S2→S3）**：RSMA 候选收敛 18.5% → 33.3% → 50.0% → **85.2%**；SDMA 在 60 轮就到 100%；
   NOMA 一动不动（1.9%，都是那个 u0.25 的偶然）。被选均值 RSMA +42.7 → +48.1 → **+52.1（+5.5%）**，SDMA 完全不变。
   耗时 20.5 → 60.9 s（**3.0×**，RSMA 占 55 s）。
   - S3 下仍剩 **8/54** 个 RSMA 候选没收敛：u0.55×2、u0.60×3、u0.35、u0.50、scalar（其中 7 个跑满 200 轮仍未达 1e-4；
     step2 scalar 只跑到 88 轮就 `SolverError` 早停，值 980.1）；多为低 ρ/低目标值；被选 6 个候选的 n_iter 为
     57/110/155/95/149/91，**全部 converged**。6 状态全表被选候选 6/6 收敛。
   - “最多 1.69× 的结论没变” — S3 下 SDMA 不变、RSMA +5.5%（6 状态），比值从 1.424 变 ~1.502；全表需重跑才知道。
2. **只放宽 tol 到 1e-3（S4/S5/S7）**：RSMA 收敛 96–100%，**但 SDMA 被选均值 −19.9（−3.0%）**：SDMA 会提前
   在 ~17 轮停，u0.30/u0.35 的候选值还没爬到 30 轮的水平（step1 649→602，step2 823→805，step4 740→687）。
   所以「tol=1e-3 + patience=2/4」会**系统性压低 SDMA**，把 RSMA/SDMA 比值推高（这是放宽判据引入的偏差，不是算法改进）。
3. **`tol=1e-3` + `patience=8`（S10）**：RSMA 96.3%、SDMA 100%，被选均值 RSMA +8.8（+0.9%）、**SDMA 恰好不变**；
   wall 28.0 s（1.37×）。原因：SDMA 的轨迹常有几次「小步停顿后又继续爬」的波动，p=8 让它继续；RSMA 也基本停稳。
   **这是「想要高收敛率且少改数值」的最便宜选项**——但这是把判据放宽 10 倍并要求连续 8 轮，**必须明说**；
   而且 patience=8 是 6 状态上选的，全表要复核。
4. **S9（tol=3e-4, p=2, max=100）**：RSMA 79.6%、SDMA 100%；被选均值 RSMA +42.1、SDMA −11.8（−1.8%）；36.1 s。中间档。
5. **patience=4 配 tol=1e-4（S6）**：42.6% < S2 的 50.0%（要求 4 连小更难）→ 不合算。
6. **solver_tol=1e-8（S8）**：RSMA 51.9% vs S2 50.0% — **基本没帮助**；SDMA 均值 +23.8（+3.6%，因为更严的 solver 让
   功率超限变少，见 §5.1）→ 不是解决方案，反而改变数值。耗时 60.1 s。
7. **冷启动（S_cold）**：RSMA 13.0%、SDMA 87.0%、NOMA 0%；SDMA 被选均值 **−39.9（−6.0%）**，RSMA 不变。
   → warm-start 复用对主表数值有实质影响（见 §1.4）；**不要只改这里**。
8. 所有设置下 NOMA 都是 51/54 个 n_iter=0（S8/冷启动 53/54）→ **NOMA 不是参数问题**（§5.2）。

### 4.4 关于「预期全表」

6 状态样本是 part_0 的前缀（seed 2000 开头 6 步），不是随机/分层样本；**不能拿它的绝对均值去预测 480 全表**，
但可作为同一状态上的 Δ 估计。若 lead 按 S3 或 S10 重跑全表（同一脚本的 8 分片），预计：
- S3：单进程 10.15 s/state ×480 ≈ 4870 s ≈ 8 分片 **~10–11 min**（原 ~4–5 min）；RSMA 候选收敛预计 ~80–90% 量级，
  SDMA ~100%，被选 RSMA 候选多数到 100% 收敛，均值约 +5%（6 状态 +5.5%）；NOMA 仍 ~0–2%。
- S10：4.67 s/state ×480 ≈ 2240 s ≈ 8 分片 **~5–6 min**；候选收敛 RSMA ~95%、SDMA 100%；均值约 +1%、0%。
- 实际以重跑后的数字为准；本报告不把 6 状态估计写成全表事实。

---

## 5. 两个更根本的数值问题（比调 tol 更要紧）

### 5.1 `_POWER_TOL=1e-9` W 与 `solver_tol=1e-6` 不匹配：大量可行迭代点被丢弃

**代码事实**：`_POWER_TOL = 1e-9`（`zhao_sca.py:100`），而 solver 的容差默认 `solver_tol=1e-6`（`_BaseSCAProblem.solve`：
`tol_gap_abs/tol_gap_rel/tol_feas = 1e-6`）。`evaluate_*` 用 `power_used ≤ P_max + 1e-9` 判 `power_ok`。
Clarabel 返回的 `optimal` 解只能保证功率约束到 `1e-6` 量级；于是很多迭代点的 `power_used` 只比 1 W 多
**1e-9–6.8e-6 W**，就被 `power_ok=False` 拒掉。

**6 状态默认复跑（S0）实测**（逐条迭代点统计）：

| 方案 | 迭代点 | feasible | power_ok=False | a_feasible=False | c_min_ok=False | 功率超限 (W) min / 中位 / p90 / max |
|---|---:|---:|---:|---:|---:|---|
| RSMA | 1537 | 1247 (81.1%) | **232** | 58 | 0 | 1.1e-9 / 1.55e-7 / 2.26e-6 / **6.80e-6** |
| SDMA | 1108 | 538 (48.6%) | **570** | 0 | 0 | 1.1e-9 / 4.28e-7 / 2.26e-6 / **5.25e-6** |
| NOMA | 22 | 17 (77.3%) | 5 | 0 | 0 | 6.7e-8 / 1.7e-7 / 2.2e-5 / 3.58e-5 |

- **SDMA 的 570 个不可行迭代 100% 是功率超限；RSMA 290 个里 232 个是功率超限。** 功率只超了 Pmax 的
  ~1e-7–1e-6 相对量（Pmax=1 W）——在数值上就是 solver 容差，物理上当然可行。
- 后果：`best` 只认 `feasible=True`，于是整条轨迹算出的高 Σc 被扔，`best` 回退到初值/早期点：
  - **SDMA step0 u0.30**：轨迹 Σc 174.6 → 419.7(it5) → 692.4(it20) → **711.82(it30)**，但 it1–30 全部 `pow=False`
    （超限 9e-9–5.3e-6 W）→ `best_iter=0`，**返回 174.61**。同理 step0 scalar/u0.25：轨迹到 634.5，返回 197.31。
  - **RSMA step0 u0.25**：轨迹 200.48 → 761.87(it20)，it1–20 全部 `pow=False`（超限 1.7e-7–5.6e-6 W）→ 返回 200.48。
  - **SDMA step2 u0.30**：it29=822.50 可行、it30=823.41 被拒 → 返回 822.50（best_iter=29）；step0 u0.35 前 15 轮被拒，it20 起可行。
- 6 状态默认中 **`best_iter==0` 且「忽略功率超限后最好值高 >10 Mbps」的候选：RSMA 7/54、SDMA 16/54**。
- **对主表的影响（关键！）**：若只放开功率超限（仍要求 `a_feasible & c_min_ok`，即把 `power_ok` 换成"超限 ≤ solver 容差"
  或做 W 功率投影），6 状态前缀上将 **SDMA 被选均值 668.5 → 718.5（+7.5%）**，4/6 个状态的被选候选从 u0.35/u0.40 变成 u0.30；
  RSMA 被选均值不变（952.2）；**RSMA/SDMA 从 1.424 → 1.325（−7.0%）**。
  全表的 SDMA 候选均值也有同样的嫌疑：u0.30 均值只有 **205.3**（≈ u0.25 的 215.4，初值量级），u0.35 却 442.7——
  这与「u0.30 大量被 power 拒→返回初值」一致。
- **结论**：当前主表把 SDMA 压低了（6 状态约 −7%），**1.69× 可能被高估**。必须在全表复核后才能写进论文。
- **修复建议（三方案统一）**：在把 `Wnew` 交给 `evaluate_*` 之前做一次功率投影：
  ```python
  tx = float(np.sum(np.abs(Wnew) ** 2))
  if tx > Ptx:                       # 只对求解器容差量级的超限投影，且记录
      Wnew = Wnew * np.sqrt(Ptx / tx)
  ```
  （缩 1e-7 量级，对 Σc 影响 ~1e-7 相对量），或者把 `_POWER_TOL` 改为与 solver 容差匹配（如 `1e-6` W），并**三方案同样处理**。
  同时 `_CMIN_TOL_BPS=1e-6` bps 也很紧；有 margin 时无碍，NOMA 修复时应给 margin 或同量级放宽。
  注意：改完要**全表重跑**，并与旧表对比（不能新收敛率配旧数值）。
- **这一条比 §4 的 tol 更要紧**：tol 只改 `converged` 标志，`_POWER_TOL` 改的是被选出来的解与主表数值本身。

补充：RSMA 的 58 个 `a_feasible=False`（a_slack −0.0005…−3.74 Mbps，中位 −0.047）也不是「大错」：探针（step1 u0.30, it7）
显示 `(42)` 归一化约束的量级 ~1.4e-4，被 solver 以 ~2.9e-6 的绝对残差满足（≈ solver_tol 量级），却使 δ 比精确
common SINR 高 ~1.8%（B log2 9.036 vs 8.915 Mbps）→ a_lo 不够，被判不可行。同属「求解容差 + 归一化尺度」问题，
幅度比 power 小（58/290）。NOMA 的 0/0 margin 下 5 个不可行也全是 power-only。

### 5.2 NOMA 0% 的根因：Clarabel 第一次求解就失败（不是 tol）

**证据（全量）**：

- 4320 个 NOMA 候选：**3898 个 n_iter=0（90.2%）**；`n_iter>0` 的 422 个**全部是 u0.25**；其他 8 类候选（含 480 个 scalar）
  **全部 n_iter=0**。
- 被选 NOMA（480/480）= scalar ρ，`n_iter=0`，被选 Σc 均值 293.7 → **主表 NOMA = 4 初值 MRT 基线**（最好的那个，含
  K 个 MRT 方向取最优的 best_mrt），**不是 SCA**。
- 6 状态默认 54 个候选：51 个 n_iter=0，`last_status`：30 个 `None: SolverError: Solver 'CLARABEL' failed...`、
  21 个 `infeasible_inaccurate`；其余仅为 1 个 converged u0.25（n_iter=20）和 2 个 n_iter=1。

**最小复现**（step0 scalar，即 `rho_noma_b[0]`，`best_mrt` 初值）：

```
o = zs.noma_sca_solve(h, rho, params=p, problem=zs.NOMASCAProblem(8,4,p.B_hz,1.0),
                      max_iter=30, tol=1e-4, patience=2, margin_bps=0.0,
                      cmin_margin_bps=0.0, solver_tol=1e-6)
# o["n_iter"] == 0, o["converged"] == False
# o["last_status"] == "None: SolverError: Solver 'CLARABEL' failed. Try another solver, ..."
```

把 `prob.prob.solve(solver="CLARABEL", verbose=True)` 打开：Clarabel 在约 20 步内 `dcost` 从 117 涨到 8.79e6、gap 1.7e5，
报 **`InsufficientProgress`**（另一些状态 `NumericalError`）。**不是 infeasible**：初值点本身是可行的
（`evaluate_noma` feasible=True；我们逐条算过 (42) 及 log 约束在初值处成立，violation ≤ 1e-12）。

**根因（数值尺度）**：NOMA 的 (42) 是以 `β0 = σ² = 1`、`δ0 = |h^H w0|²` 归一化的，而 NOMA 没有私有流干扰，
δ0 直接是接收信号功率：step0 scalar 的 best_mrt 初值处 δ0 ∈ [117, 3.61e4]。于是 (42) 中
`δ = δ0·et`、`β = β0·bt`；`s0 = δ0/β0 = δ0` 达 3.6e4。把 (42) 看成对 `(et, bt)` 的约束，其二次项系数 ~ s0 的量级，
在强用户处可行区间只有 δ 的 ~±1%（≈ ±1/√s0）。例如该点：σ²=1、Ptx=0.2 W、γ0∈[2.6e3,3.55e5]。
Clarabel 的对偶步长/正则化在这个尺度下发散（dcost 爆炸）→ InsufficientProgress。Clarabel verbose 输出显示
"problem: 58 variables, 141 constraints ... Exponential cone 8"，即指数锥+病态二次约束。

**改设置救不了（已实测）**：
- `solver_tol` 1e-8 / 1e-6 / 1e-5 / 1e-4（step0 scalar 的 best_mrt 初值）：4 个都首次求解失败；另 3 个 test 点
  （step0 u0.30、step0 u0.25、step1 scalar，1e-6）也都是首轮失败（3×SolverError、1×infeasible_inaccurate）；
- `max_iter` 60/100/200、`tol` 1e-3、`patience` 4/8 → 54 个候选仍是 51 个 n_iter=0（冷启动 53/54）；
- Clarabel 选项 `equilibrate_enable=False`、`equilibrate_max_iter=20`、`max_step_fraction=0.5` 仍失败；
- 换 `SCS`：能解，但返回 `optimal_inaccurate`（且会破坏三方案统一 solver 的口径，不建议）。

**要修 NOMA 得改模型/缩放**（超出本次「不改 src」范围）：
- 重写 NOMA 的 (42) 尺度（如换变量让二次项系数 O(1)、或对 δ 做开方/对数尺度），并保证初值点可行；
- 或换更稳健的 solver / 序列凸近似方案；或干脆把 NOMA 列改名为「NOMA-MRT（4 初值）」基线、不要写 SCA。
- **不建议**直接把未用的 `NOMASCAProblemZ` 切过来（它有 bug，见 §5.3；且修了 bug 也不够）。

### 5.3 `NOMASCAProblemZ` 的 bug（未使用；不要以为切过去就行）

`zhao_sca.py` 里的 `NOMASCAProblemZ`（"高 SNR 稳健版"）在 `_build` 的 (42) 里写的是：

```python
quad = cp.sum_squares(cp.multiply(self.sqrt_s0, self.et)
                      + cp.multiply(self.inv_sqrt_s0, self.bt))   # ← 对 K 维向量求和成标量！
rhs  = 0.25 * quad - ...
```

`cp.sum_squares` 把 8 个用户加成一个**标量**，`rhs <= lhs` 变成 8 个用户的 (42) 共用同一个总和（被 broadcast）。
后果：初值点处约束 (42) 的 violation = **1.06e4**，Clarabel 直接判 `infeasible`（对比：正常版 `NOMASCAProblem`
初值 violation 1.8e-12）。**主脚本用的是非 Z 版**（`v2x_recal_joint_rho.py:79` `zs.NOMASCAProblem`），所以
这个 bug **不影响主表**，但它正是之前想用来解决高 SNR 的版本——不能直接切。

- 最小复现：对 `NOMASCAProblemZ` 做 `set_params(w0,h,rho,Ptx,10.0, ones(8), |h^H w0|², 0, 0)`，赋
  `Wr0=w0.real, Wi0=w0.imag, av=a_init, bt=1, et=1`，逐条 `constraint.violation()`：前 4 条 0，第 5 条（(42)）
  violation=1.06e4；`prob.solve(solver="CLARABEL")` → `infeasible`。
- 一行修复：`quad = cp.square(...)`（逐元素平方）。我们本地改过一版验证：部分初值能跑（如 step0 scalar 的
  sum_invsqrt 跑到 30 轮、255.8 Mbps），但 24 个 start 里只有 6 个跑起来（其余 18 个 `SolverError`/`infeasible`）、
  且多伴 `optimal_inaccurate`；step0 u0.25 的 sum_invsqrt 只回到 89.81（best_iter=0）。→ **不是一行修复能救的**。
- 另：`RSMASCAProblemZ` 也未被任何脚本使用（仅存在代码里）。

---

## 6. 建议

### 6.1 推荐的统一 SCA 设置

前提：**先决定要不要修 §5.1 的 `_POWER_TOL`**。若修（推荐），下面的收敛结论/数值要在修后重跑一遍再看；
若不修：至少别把旧表数值当作「SCA 已收敛后的最优」来宣传。

**方案 A（推荐，保持严格判据 `tol=1e-4` 不变）**——只加预算，三方案同一组：

```python
SCA_KW = dict(max_iter=200, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
```

- 只需改 `code/scripts/v2x_recal_joint_rho.py` 的 `SCA_KW`（调用参数层，**不用改 `src/`**）；候选集、W0、NOMA 4 初值、
  选优规则、margin 全部照旧；三方案一致。
- 预期（6 状态样本）：候选收敛 RSMA 18.5% → **85.2%**、SDMA 88.9% → **100%**、NOMA 1.9%（不变）；
  被选候选收敛 RSMA 1/6 → **6/6**、SDMA 5/6 → **6/6**；被选均值 RSMA **+52.1（+5.5%）**、SDMA 0、NOMA 0；
  wall 20.5 → 60.9 s（**3.0×**）；全表 8 分片约 **10–11 min**（原 4–5 min）。
- 残留：8/54 RSMA 候选 200 轮仍不收敛（7 个跑满 200 + 1 个 SolverError 早停；多为低 ρ/低值）；NOMA 仍 1.9%。「统一提高」只对 RSMA/SDMA 成立；NOMA 另议。
- 风险：因为数值会变（RSMA 均值 +5.5%），**整表必须重跑**；RSMA/SDMA 比值在 6 状态 1.424→1.502，全表未知。

**方案 B（低成本，但放宽判据 10 倍；需明说）**：

```python
SCA_KW = dict(max_iter=100, tol=1e-3, patience=8, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6)
```

- 预期（6 状态）：候选收敛 RSMA **96.3%**、SDMA **100%**、NOMA 1.9%；被选 6/6、6/6；被选均值 RSMA **+8.8（+0.9%）**、
  SDMA **0**、NOMA 0；wall 28.0 s（1.37×）；全表 8 分片 ~5–6 min。
- 代价：`tol` 从 1e-4 放到 1e-3，`converged` 的含义变成「连续 8 轮相对变化 <1e-3」；必须在论文/表注写明。
  **不要用 tol=1e-3 + patience=2/4**：S4/S5/S7 会把 SDMA 被选均值压低 3%（−19.9）——那是判据改变造成的偏差。
- 建议：若用 B，同时报告 A 的 6 状态敏感性或至少说明「tol 从 1e-4 改为 1e-3，主表数值变化 +0.9%/0%」。

**若时间不允许重跑**：保留 S0 的 30 轮主表，但**不要改口叫「收敛」**——如实写「固定 30 轮预算；feasible=100%；
converged（定义…）=5.2%/93.8%/0%」。并在正文/附录写清这是 stopping rule 卡住而非 SCA 失败（§0 第 2 条、§3.2、§4）。
NOMA 列必须改注。

**明确不推荐**：
- `solver_tol=1e-8`（S8）：收敛率 50→51.9%（噪声），SDMA 均值反被抬高 +23.8（路径变化），无收益；
- `patience=4` 配 `tol=1e-4`（S6）：42.6% < S2 的 50%；只增耗时不增收敛；
- **冷启动**改法：会改数值（SDMA −6%）——要做就三方案一起、全表重做；不要混。

### 6.2 feasible vs converged 怎么写（论文/汇报口径）

1. **分开定义、分开报**：
   - `feasible`：返回的 W 经 `evaluate_*` 精确重算，满足 `c_k≥c_min`、`Σp+P_comp≤P_max`、a 可分配；
     主表 480/480 全部 feasible（RSMA/NOMA 4320/4320 候选；SDMA 4306/4320）。
   - `converged`：**停止判据达标**（`sca_obj` 与精确 `Σc` 相对变化同时 < `tol` 连续 `patience` 轮）；
     不是最优性证书，也不是可行证书（全表 1 条 converged 但不可行）；且**不一定比初值好**（6 状态默认样本的
     10 个 converged RSMA 候选里 5 个 `best_iter=0`，返回 MRT 初值）。
2. **主表选优规则写清楚**：「每状态在 9 个候选 ρ 中，取 feasible 且 Σc 最大者」——**不按 converged 筛**。
   可同时给一张小表：

   | 方案 | 可行率（候选） | 被选候选 feasible | 被选候选 converged | 被选候选均值 |
   |---|---:|---:|---:|---:|
   | RSMA | 100% | 480/480 | 25/480 (5.2%) | 995.9 |
   | SDMA | 99.68% | 480/480 | 450/480 (93.8%) | 588.8 |
   | NOMA | 100% | 480/480 | 0/480 (0%)* | 293.7 |

   *NOMA 那 0% 其实是 n_iter=0：不能写成「SCA 未收敛」，要写「SCA 未启动（Clarabel 首轮失败），数值为 4 初值 MRT 最优」。
3. **必须明说（若用旧 30 轮表）**：「每候选最多 30 轮 SCA；`converged` 是相对停滞指示；RSMA 仅 5.2% 被选候选在
   30 轮内达到 tol=1e-4——我们核查了 6 状态 history：未收敛者 30 轮末相对变化多在 2e-4–2e-3，目标仍在上升，属于
   **预算截断**而非失败；把预算加到 200 轮（同一 tol）后 6 状态 RSMA 候选收敛 85%、被选 6/6（+5.5%），SDMA 100%，
   但 NOMA 不变。」——这是如实报告又不丢信息的方式。
4. **不要做 converged-only 表**（RSMA 995.9→496.6，−50%），也不要用「converged 率」证明算法好坏。
5. **NOMA 的诚实写法（二选一）**：
   (a) 若暂不修：把列名改为「NOMA（4 初值 MRT 基线；SCA 未启动）」或放 baseline 区，正文注明 90.2% 候选 n_iter=0、
       被选 480/480 n_iter=0；或
   (b) 修好缩放后重跑，再称 NOMA-SCA。**不要**把 293.7 写成 NOMA-SCA 的收敛结果。
6. **SDMA 的 14 个不可行**：13 条 u0.55/u0.60 初值 cmin 不可行（被选规则排除，无碍主表）；1 条 converged&infeasible
   （step318 u0.35）可一句带过。
7. 若采纳 §5.1 的功率修复：主表须重算（6 状态 SDMA 均值 +7.5%、RSMA 不变，比值下降约 7%），**重算后再写 1.69×**。
   在未复核前，建议把 1.69× 标为「待复核（功率可行性口径）」。

### 6.3 要不要改 `src/zhao_sca.py`？修什么？

- **SCA 设置（max_iter/tol/patience/solver_tol）**：全部是 `sca_solve(...)` 的现成参数；改
  `v2x_recal_joint_rho.py` 的 `SCA_KW` 即可，**不需要改 `src/`**。
- **建议改（数值口径，三方案一起）**：
  1. 功率超限处理：在 `sca_solve`/`sdma_sca_solve`/`noma_sca_solve` 把 `Wnew` 交给 `evaluate_*` 前做
     `if tx>Ptx: Wnew *= sqrt(Ptx/tx)`（或把 `_POWER_TOL` 调到与 `solver_tol` 同量级如 1e-6 W），并记录是否投影。
     这会改变主表数值（6 状态 SDMA +7.5%），必须全表重跑对比。
  2. NOMA 的 (42) 尺度：需要重新推导缩放/变量（非一行改动能解决）；修好后再把 NOMA 叫 SCA。
  3. `NOMASCAProblemZ` 的 `cp.sum_squares → cp.square`（一行；当前 dead code，不影响主表；修了也不够，见 §5.3）。
- **可不改（诊断小项）**：SDMA/NOMA 的 out 补 `n_small`；删/用 `_best_row_index`；统一注释里 `n_small` 只在 RSMA。
- **建议不动**：warm-start + problem 复用（这是当前主表协议，且可精确复现——只要顺序一致）；如果改，必须三方案一起重跑。
- **不要**只给某一个方案单独调 tol/max_iter/solver_tol/tol 或单独修 tolerance（三方案保持一致）。

### 6.4 候选集与「三方案一致」的备注

- 候选集确实是三方案同构的 9 点（scalar + 8 uniform）。但 **SDMA 的 scalar 与 u0.25 完全重复** → 实际 8 个不同 ρ；
  如果论文说「每方案 9 个候选」，SDMA 这 9 个只有 8 个不同——写清楚或去重。
- margin 数值虽同传入，但 RSMA/SDMA 的 margin 语义不同（公共速率余量 vs 每用户底线余量），NOMA 明确为 0/0；
  「同一设置」目前是「同一组数字」，表注要说明；修 NOMA 后建议统一传 1000/200。
- 复现性：主表数值依赖「同脚本同顺序 + 复用 problem 的 warm start」；任何候选顺序/数量的变动都请三方案一起重跑并说明。

---

## 7. 复现

环境：`cd E:\Graduation_project\mid-term\code`；`$env:PYTHONIOENCODING='utf-8'`；`$env:PYTHONDONTWRITEBYTECODE='1'`；
`..\envs\rsma_sem\python.exe`（Py3.12、cvxpy 1.7.5、clarabel 0.11.1）。数据：
`results/zhao_beam_fair/cache.npz`（`h`,`gamma0`）、`results/zhao_v2x_recal/rho_profiles.npz`
（`rho_rsmaplus`,`rho_sdma`,`rho_noma_b`）。

### 7.1 复现单条 history（RSMA step0 scalar；应得 953.6754 / False / 30 / 30 / optimal）

```python
import numpy as np
from src.zhao import ZhaoParams
from src import zhao_beam as zb, zhao_sca as zs

p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
z = np.load("results/zhao_beam_fair/cache.npz")
rp = np.load("results/zhao_v2x_recal/rho_profiles.npz")
h = z["h"][0]; rho = rp["rho_rsmaplus"][0]
mr = zb.mrt_realized(z["gamma0"][0], h, rho, rho_c=0.5, params=p)
o = zs.sca_solve(h, rho, params=p, problem=zs.RSMASCAProblem(8, 4, p.B_hz, 1.0), W0=mr["W"],
                 max_iter=30, tol=1e-4, patience=2, margin_bps=1000.0,
                 cmin_margin_bps=200.0, solver_tol=1e-6)
print(o["sum_c_mbps"], o["feasible"], o["converged"], o["n_iter"], o["best_iter"], o["last_status"])
# 953.6754164907601 True False 30 30 optimal
for row in o["history"]:
    print(row["iter"], row["sca_obj_mbps"], row["sum_c_mbps"], row["feasible"], row["status"])
```

> 注：`problem` 对象复用 + 首轮 `warm_start=True` 时结果依赖调用顺序；要逐位复现主表某行，需从 part 起点按
> 主表顺序（step→scheme→cand）重放。上例是 part_0 的第一条 RSMA 调用，冷新进程可直接复现。

### 7.2 复现 NOMA 的 SolverError（step0 scalar，best_mrt 初值）

```python
from src.zhao import ZhaoParams
from src import zhao_sca as zs
import numpy as np
p = ZhaoParams(p0=0.04, c_min=1e7); p.M = 4
z = np.load("results/zhao_beam_fair/cache.npz"); rp = np.load("results/zhao_v2x_recal/rho_profiles.npz")
h = z["h"][0]; rho = rp["rho_noma_b"][0]
o = zs.noma_sca_solve(h, rho, params=p, problem=zs.NOMASCAProblem(8, 4, p.B_hz, 1.0),
                      max_iter=30, tol=1e-4, patience=2, margin_bps=0.0,
                      cmin_margin_bps=0.0, solver_tol=1e-6)
print(o["n_iter"], o["converged"], o["last_status"])
# 0 False None: SolverError: Solver 'CLARABEL' failed. Try another solver, ...
# 打开 verbose：Clarabel 在 ~20 步 InsufficientProgress，dcost 涨到 8.8e6
```

### 7.3 复现 6 状态扫描 / 功率超限

- 6 状态 = `part_0.csv` 的 step 0–5；按主表顺序（每步 `rsma→sdma→noma`，每方案 `scalar,u0.25,...,u0.60`），
  用 `zs.RSMASCAProblem / SDMASCAProblem / NOMASCAProblem` 各复用 1 个对象；RSMA `W0=zb.mrt_realized(...,rho_c=0.5)`；
  NOMA 4 个初值（`_mrt_noma_init` 的 best + `mrt_weakest` + `sum_unit` + `sum_invsqrt`）取 exact 最好。
  默认组得到 162 行，与 `part_0.csv` 完全一致。
- 每组设置把 `SCA_KW` 的 `max_iter/tol/patience/solver_tol` 同步替换（三方案同值）；NOMA 仍传 margin 0/0；
  冷启动组把 `_BaseSCAProblem.solve` 的 `warm_start` 全部改 False。
- 功率超限的最小验证：跑上面 SDMA step0 的 9 个候选（顺序同主表），看 `u0.30` 的 `history[-1]`：
  `sum_c_mbps=711.82`、`feasible=False`、`power_used_w=1.0000000668`（Pmax=1）、`a_feasible=True`、`c_min_ok=True`；
  `o["best_iter"]=0`、返回 `sum_c_mbps=174.61`。对比 `_POWER_TOL=1e-9`：超限 6.68e-8 W 就被拒。

### 7.4 局限

- history 级诊断只做了 6 状态（part_0 前缀，seed 2000 的前 6 步），非随机抽样；绝对均值不能代表 480 全表；
  Δ / 收敛率变化是同一状态上的对照，全表数字需重跑确认。
- 全表 480 的「末轮相对变化」不可得（CSV 只有 n_iter/converged）；§3.3 的数字来自 6 状态样本。
- §5.1 的「若放开功率超限」是 6 状态、把 `power_ok` 换成「只允许功率超限」的离线估计，**未做真正的 W 投影重算**；
  投影后 Σc 会略降（~1e-7 相对量，可忽略但需实测）。
- 14 组扫描的 wall 是 4 个后台进程并行跑的（单组内部单进程）；全表估时按 ×480/6 线性外推，受分片/机器影响。
- 未改任何 `src/`、未重跑 480 主表、未实现 NOMA 修复。
