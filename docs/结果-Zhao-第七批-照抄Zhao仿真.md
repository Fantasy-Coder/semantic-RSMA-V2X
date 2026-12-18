# Zhao 口径第七批：照抄 Zhao §IV 的单变量扫描（修订版：新增 proposed PSCom-RSMA+）

> 2026-12-18 **修订**（回应 lead：固定 p_c=0.2 的 Ref+ 不是完整的 RSMA；SDMA 是 p_c=0 的可行集内点）。
>
> 本版在首轮 5 条线（PSCom-RSMA=Ref+ 固定 p_c=0.2、NOMA、SDMA、Non-semantic、DDPG-24k）基础上**新增 `PSCom-RSMA+`**：
> `p_c_frac ∈ {0.05,0.10,0.20,0.30,0.40,0.50}` 小网格 × 每点 `env.p.solve_coord(g0, rho_c=pc)`，取 Σc 最大；
> 用 `_encode_solver_action(env, sol, rho_c=sol['p_c_frac'])` 编码（不改 env 的 p_c 映射）。
> 旧 `PSCom-RSMA` 改名为 `PSCom-RSMA(0.2)` 保留对照；首轮 5 线原始 CSV 备份在 `results/zhao_zhao_style/prior_5line_backup/`。
> 4 个扫描、其余基线、DDPG 与协议均未变；首轮解析线数值逐位复用（锚点已复核）。
>
> 先声明：Zhao 原文只点名 3 个 benchmark，**未给显式速率公式**；本报告按 RSMA 标准特例实现（NOMA=仅公共流、SDMA=仅私有流、Non-semantic=无语义压缩的 1-layer RSMA），这是本文的显式化，不是原文逐字公式。所有数值都是真实跑出的，未 commit。

## 0. 产物、口径与锚点

### 0.1 本轮更新文件

| 文件 | 状态 | 内容 |
|---|---|---|
| `src/zhao_rsmaplus.py` | **新** | `PSComRSMAPlusPolicy`（指定 pc 网格×solve_coord）；另含诊断用 `PSComRSMAPlusBoundaryPolicy`（额外加 p_c=0 边界，仅用于定位原因） |
| `scripts/zhao_sweep_rsmaplus.py` | **新** | 并行补算 RSMA+ 并合并 6 线 CSV；写 pc 选择诊断、锚点、manifest、备份 |
| `scripts/zhao_sweep_zhao.py` | 更新 | 默认 6 线（新增 RSMA+；旧行改标 `PSCom-RSMA(0.2)`）；`verify_anchor` 增加 RSMA+≥锚点检查 |
| `results/zhao_zhao_style/sweep_{p0,pmax,bandwidth,noise}.csv` | **已覆盖为 6 线** | 必需 6 列；p0 36 行 / pmax 30 / B 24 / noise 24 |
| `.../sweep_<scan>_rsmaplus.csv` | 新 | RSMA+ 单线 6 列副本 |
| `.../sweep_<scan>_per_seed.csv` / `_summary.csv` | 已覆盖 6 线 | 误差棒/配对检验数据；summary 含 p_comp share |
| `.../prior_5line_backup/` | 新 | 首轮 5 线 CSV、anchor、fig10、log、manifest 原样备份 |
| `.../anchor_check.json` / `anchor_check_rsmaplus.json` | 更新 | 旧 0.2 行与锚点 diff 0.0；RSMA+ 默认点 87,878,913.7054 ≥ 85,222,775.9395；DDPG 锚点仍 PASS |
| `.../rsmaplus_pc_choice.csv` | 新 | 每点 480 拍选中的 pc 计数、回退拍数、平均可行 pc 数 |
| `.../rsmaplus_boundary_diagnostic.txt` | 新 | 默认点 pinned-pc=0 边界诊断、480 步 solve_coord(pc=0)≡solve_sdma 校验、首步细网格探针 |
| `.../fig10_realized_comp_share_from_p0.csv` | 更新 | 6 线的 p0 realized p_comp share |
| `.../run_log_rsmaplus.txt` / `run_log_rsmaplus_console.txt` | 新 | RSMA+ 计算日志 |
| `.../README.md` | 更新 | 文件/口径速查 |
| `docs/结果-Zhao-第七批-照抄Zhao仿真.md` | 本文件 | 修订版 |

首轮正文（5 线）与全部推导仍适用于 `PSCom-RSMA(0.2)`；本版所有表格/结论已按 6 线重写。

### 0.2 协议（与 `zhao_bench_K8_fixed_repair` 一致；解析线 4×4=480 步）

| 项 | 取值 |
|---|---|
| K / 车速 / 时隙 | 8 / 50 km/h / 5 ms（30 step/episode） |
| 评测 seed × episode | 2000–2003 × 4 = 480 step/策略/点；DDPG-24k = 4 ckpt × 480 = 1920（zero-shot，**无 repair**） |
| repair_cmin | 解析线全开；DDPG 关 |
| 默认参数 | p0=0.005 W，P_max=1 W，B=10 MHz，噪声倍数=1，rho_min=0.25，c_min=2×10⁵ bps，M=4 |
| 6 条线 | `PSCom-RSMA+`（新 proposed） / `PSCom-RSMA(0.2)`（旧 Ref+，固定0.2） / `PSCom-NOMA` / `PSCom-SDMA` / `Non-semantic-RSMA` / `DDPG-24k` |

### 0.3 锚点（PASS）

- **`PSCom-RSMA(0.2)` 默认点**：4 个扫描均 = **85,222,775.93950042**，与 `results/zhao_bench_K8_fixed_repair/bench.csv` 的 `Zhao-Ref+` 行逐位相同（`max_abs_diff=0.0`；c_min_ok/reward diff=0.0）。
- **`PSCom-RSMA+` 默认点**：**87,878,913.70543508**，比锚点 **+2,656,137.7659**（+3.12%，配对 p=0.0018）；`anchor_check.json` 的 `rsmaplus.pass=True`（≥锚点）。4 个扫描默认点相同。
- **DDPG-24k** 默认点 = 56,690,576.32554085，与 4 个 `eval_quick.csv` 均值差 7.45e-9。
- 全部点 `power_mean` 符合功率设置；解析线无越界功率。smoke（1×1）见 `results/zhao_zhao_style_smoke/`。

### 0.4 一句话结论（修订）

**默认点 6 线排序（×10⁷ bps）：PSCom-SDMA 8.8602 > PSCom-RSMA+ 8.7879 > PSCom-RSMA(0.2) 8.5223 > DDPG-24k 5.6691 > Non-semantic-RSMA 2.5660 > PSCom-NOMA 1.0360。**

- **`PSCom-RSMA+` 相对旧固定 0.2 在全部 19 个扫描点都提升**（+0.10～+1.26×10⁷，配对 p 全 <0.05；默认 +3.12%）。
- **但按指定 pc 网格，`PSCom-RSMA+ ≥ PSCom-SDMA` 仍不成立**：默认 87.8789 < 88.6018（−0.723×10⁶，−0.82%，配对 p=0.0029）；p0≤0.02、B=10/20/40 也显著低于 SDMA。仅在 p0=0.05、Pmax=0.25、Pmax=4 等点显著高于 SDMA；其余点估计高/低但 ns。
- **根因不是 a 闭式/约束/编码，也不是网格不够细，而是候选集缺少 `p_c=0` 边界**（默认 env 只能表示 p_c_frac≥0.0475，网格下限 0.05；SDMA 是 p_c=0 且用 env 对齐执行）。证据：默认 480 拍中 **462 拍选中网格下界 0.05**；B=20/40 全部 480 拍选中 0.05；在 480 步上 `solve_coord(g0, rho_c=0.0)` 与 `solve_sdma` 的 `sum_c/ρ/c_min_ok` **逐位相同**；把 `p_c=0` 作为额外候选（仅该拍 pin env p_c 映射）后，默认点 **88,620,467.91 > SDMA 88,601,802.74**（+18,665 bps，+0.021%，c_min_ok=1.0）。→ RSMA 模型确实包含 SDMA 点；是指定网格排除了它、且默认 env 无法表示它。详见 §2。

---

## 1. 基线与 PSCom-RSMA+ 的定义

### 1.1 PSCom-RSMA+（proposed；本次新增）

```
PSCom-RSMA+ = argmax_{pc ∈ {0.05, 0.10, 0.20, 0.30, 0.40, 0.50}}
                env.p.solve_coord(g0, rho_c=pc)
```

- 每个 pc 调同一 `ZhaoParams.solve_coord`：ρ 网格 `{1,.85,.7,.55,.4,.3,.25}`，均匀初值 + 2 趟逐用户坐标搜索，可行优先、Σc 最大，`optimal_a` 闭式分配；取 `sum_c` 最大者。
- 编码：`sol["p_c_frac"]=best_pc`，`_encode_solver_action(env, sol, rho_c=sol["p_c_frac"])`。6 个 pc 都在默认 env 可表示区间 `[0.047507, 0.572493]` 内（logit 在 ±3 内），**未改 env 的 p_c 映射**。
- `act` 记录每拍选中 pc、可行 pc 数；全部 pc 均不可行时与 `ZhaoCoordPolicy` 一样回退 `EvenPolicy`（全 19 点共 62/9120 拍，集中在 p0=.05 的 8 拍、Pmax=.25 的 53 拍、噪声 4× 的 1 拍；见 `rsmaplus_pc_choice.csv`）。
- 旧 `PSCom-RSMA(0.2)` = `zhao_bench.ZhaoCoordPolicy`（固定 p_c_frac=0.2），仍保留作参照；两者关系：RSMA+ 的候选集（除 pc=0 边界外）包含 0.2 点，所以 `PSCom-RSMA+ ≥ PSCom-RSMA(0.2)` 在所有点成立（本数据 19/19 成立，配对 p<0.05）。

### 1.2 三个基线（标准特例；原文未给显式公式）

| 基线 | 公共/私有流 | 功率 | ρ 与语义速率 | 公共速率分配 a |
|---|---|---|---|---|
| **PSCom-SDMA** | `p_c=0`；K 条私有流等功率 `p_k=P_tx/K` | `P_tx=max(P_max−p0Σf(ρ),1e-9)` | ρ 坐标搜索；`c_k=r_k^p/ρ_k`，`a=0` | 无 |
| **PSCom-NOMA** | `p_k=0`；全功率公共 `p_c=P_tx` | 同上（保留语义压缩计算功耗） | ρ 坐标搜索；`c_k=a_k/ρ_k` | `r_0c=min_k r_c,k`；`a_k≥c_minρ_k`；余额给 `1/ρ_k` 最大者（`optimal_a` 同逻辑，`r_p=0`） |
| **Non-semantic-RSMA** | 标准 RSMA：`p_c=αP_max`，`p_k=(1−α)P_max/K` | `ρ≡1`，`p_comp=0`，`P_tx=P_max` | 无压缩；`c_k=a_k+r_k^p` | `a_lo,k=max(0,c_min−r_k^p)`；余额均分；`Σc=r_0c+Σr_p` 与 a 分配无关 |

- 频率/速率均用同一 `ZhaoParams.rsma_rates(g0, p_c, p_k)`（1/M 干扰口径）；SDMA 取 `rsma_rates(g0,0,p_k)` 的 `r_p`；NOMA 取 `rsma_rates(g0,P_tx,0)` 的 `r_c`；Non-semantic 正常 RSMA。
- Non-semantic 的 `p_c_frac` 在 `{0.1,0.2,0.3,0.4}` 上逐拍取可行且 Σc 最大（原文未给 p_c；固定 0.2 会人为压低该基线；小网格成本低、是更强基线）。
- 可行性：SDMA `Σ[c_minρ−r_p]_+≤1e-6`；NOMA `Σa_lo≤r_0c+1e-6`；Non-sem 同；另要求功率≤P_max+1e-6。全部候选不可行时按 `可行优先→Σc→min_k c_k/c_min 最大→Σc` 字典序兜底，`c_min_ok=False` 如实记录。
- 公式审计：`formula_audit.txt` 对三基线 pack vs 手算逐用户 c 最大绝对差 0.0。

### 1.3 默认 env 的动作区间与环境对齐（透明声明）

默认 `p_c_frac = 0.02+0.58σ(a0)`、`ρ=0.25+0.75σ(a_ρ)`、`clip(a,±3)` ⇒ 实际 `p_c_frac ∈ [0.047507, 0.572493]`、`ρ ∈ [0.285569, 0.964431]`。因此：

- **PSCom-RSMA+ 不做任何 env 改动**：其 pc 网格全部落在默认可表示区间（0.05 的 logit 为 −2.908，未触 −3）。
- SDMA 的 `p_c=0`、NOMA 的 `p_c=P_tx` 都在默认区间外：基线策略在 `act()` 里把 `env.rho_c_min/max` 钉到 `target±1e-4`（实例属性）后再 `_encode_solver_action`，实测解码 `p_c_frac=0.0` / `1.0`；Non-semantic 另临时 `env.p.p0=0`、`rho_min=1−1e-6` 并在每集开头恢复原始 p0 重算 `c_scale`（3 集抽查一致）。
- **注意**：RSMA+ 定义里不含 p_c=0，因此它并不包含 SDMA 的 p_c=0 执行点；这就是 §2 的根因。若把 p_c=0 加入 RSMA+ 候选，该拍也必须像 SDMA 一样对齐 env 映射（诊断线 `PSComRSMAPlusBoundaryPolicy` 如此做）。
- 诊断线 `PSCom-RSMA+(含p_c=0边界)` 只在默认点跑（480 步），用来定位原因；**不作为 4 个扫描的 proposed 线**，因为 lead 指定的 RSMA+ 网格没有 0。
- 所有策略中 ρ 端点 0.25/1.0 的编码 clip（→0.285569/0.964431）对 Ref+、SDMA、NOMA、RSMA+ 一视同仁；Non-semantic 的 ρ≡1 是定义，单独对齐。协议其余不变。

---

## 2. 关键问题：PSCom-RSMA+ ≥ PSCom-SDMA 吗？——否（按指定网格），根因是缺 p_c=0 边界

### 2.1 答案与逐点对照

- 默认点：**RSMA+ 87.8789 < SDMA 88.6018**（差 −0.723×10⁶，−0.82%，同 seed 配对 t p=0.0029）；相对旧固定 0.2 的 85.2223 是 +3.12%。
- 19 个扫描点中 RSMA+ 点估计高于 SDMA 的 9 个：p0=0.05、Pmax=0.25/0.5/2/4、B=5、噪声 0.5/2/4；低于 SDMA 的 10 个：p0=0.001/0.002/0.005/0.01/0.02、Pmax=1、B=10/20/40、噪声 1。显著高于 SDMA：p0=0.05（+0.723×10⁷，p=0.0051）、Pmax=0.25（+0.784×10⁷，p=0.046）、Pmax=4（+0.481×10⁷，p=0.0069）；显著低于：p0=0.001–0.01、Pmax=1、B=10/20/40、噪声1（同名默认点 p=0.0029）。其余为 ns。
- **这不是"RSMA 模型不如 SDMA"**：RSMA+ 在约束紧的点（高 p0、低/高 Pmax、高噪声）显著优于 SDMA（例如 Pmax=0.25：4.184 vs 3.400×10⁷，+23%；p0=0.05：4.474 vs 3.751，+19%；噪声 4×：5.413 vs 4.119，+31% 点估计）；但在约束松、功率/带宽充足的点，SDMA 用满 100% 私有功率、无公共流开销，而 RSMA+ 的 pc 下限被卡在 0.05。

### 2.2 根因证据（`rsmaplus_boundary_diagnostic.txt` / `rsmaplus_pc_choice.csv`）

1. **网格下限 binding**：默认 480 拍中 `pc=0.05` 被选中 **462 拍（96.25%）**，pc=0.10 8 拍、pc=0.20 10 拍；B=20/40 各 **480/480** 拍选 0.05；p0=0.001–0.02 选 0.05 为 447–479/480；噪声 2× 473/480。即 RSMA+ 几乎总在网格最左端——若 0 可用，它很可能会选更小的 pc。
2. **网格不够细不是原因**：seed2000 首步求解显示 Σc 随 pc 单调下降：pc=0.000 → 7.6612e7（= SDMA pack 7.6612e7）、0.01 → 7.6396e7、0.02 → 7.6178e7、0.05 → 7.5513e7、0.10 → 7.4354e7、0.20 → 7.1839e7、0.50 → 6.2159e7。插更多 0.01–0.04 点也到不了 pc=0 的最优值；问题在缺少边界点，不是分辨率。
3. **p_c=0 处 RSMA 与 SDMA 完全等价**：对默认 480 步逐步比较 `env.p.solve_coord(g0, rho_c=0.0)` 与 `solve_sdma(env.p,g0)`：`max|Δsum_c|=0.0`、`max|Δρ|=0.0`、`c_min_ok` 不一致 0 步、None 0 步。→ a 的闭式分配（`optimal_a`）、`a≥c_minρ` 约束、编码均不是原因；p_c=0 时 `r_0c=0` → a=0，闭式解退化为 SDMA。
4. **加入 p_c=0 候选后的验证**：诊断线 `PSCom-RSMA+(含p_c=0边界)` 在默认点（4×4=480）得 **88,620,467.91**、c_min_ok=1.000、reward=+2.484745，**高于 SDMA 88,601,802.74（+18,665 bps，+0.021%）**；其 480 拍中选 pc=0 为 450 拍、0.05 12 拍、0.10 8 拍、0.20 10 拍。→ 只要把 p_c=0 纳入可行集，RSMA+ ≥ SDMA 成立；理论上的"SDMA 是 RSMA 可行集内点"正确，但默认 env/指定网格把它排除了。
5. **编码舍入**：RSMA+ 的 6 个 pc 均为可表示区间内的不过界值，解码误差为浮点级；p_c=0 则根本没有可表示的 logit（默认下限 0.047507）。因此不是编码舍入导致。
6. **默认点 RSMA+ 默认点 ≥ 旧锚点**：87,878,913.7054 ≥ 85,222,775.9395（+2.656×10⁶，+3.12%，配对 p=0.0018）——满足 lead 的"≥ 8.5223e7"要求（对旧锚点；对 SDMA 仍差 0.82%）。

**给主线程的选择**：(A) 采用规定的 `PSCom-RSMA+`（pc≥0.05，不改 env），如实报告 default 仍 < SDMA，根因是 p_c=0 边界；或 (B) 把 proposed 改为"RSMA+ 候选集含 p_c=0 边界"（该拍需像 SDMA 一样 pin env p_c 映射）——默认点即可 ≥ SDMA；但这是新的定义，需 lead 确认。本轮把 A 作为正式 RSMA+ 落盘，B 只作默认点诊断，不混入 6 线主表。

---

## 3. 扫描 ①：p0（Zhao Fig.6）

`p0 ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05}` W；`sweep_p0.csv`（36 行=6 点×6 线）。

**表 3-1 Σc（×10⁷ bps，均值 ± seed std，n=4；DDPG n=4 ckpt）**

| p0 (W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 9.0441 ± 0.6326 | 8.7898 ± 0.6773 | 1.1314 ± 0.1990 | 9.1106 ± 0.6174 | 2.5660 ± 0.2033 | 5.7988 ± 0.3647 |
| 0.002 | 8.9821 ± 0.6350 | 8.7251 ± 0.6783 | 1.1085 ± 0.1947 | 9.0502 ± 0.6201 | 2.5660 ± 0.2033 | 5.7671 ± 0.3644 |
| 0.005（默认） | 8.7879 ± 0.6416 | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 0.01 | 8.4372 ± 0.6475 | 8.1568 ± 0.6777 | 0.8794 ± 0.1591 | 8.5138 ± 0.6387 | 2.5660 ± 0.2033 | 5.4947 ± 0.3614 |
| 0.02 | 7.6289 ± 0.6883 | 7.3515 ± 0.6899 | 0.6642 ± 0.1087 | 7.6695 ± 0.7329 | 2.5660 ± 0.2033 | 5.0944 ± 0.3556 |
| 0.05 | 4.4740 ± 0.6321 | 4.0304 ± 0.8873 | 0.3095 ± 0.0399 | 3.7512 ± 0.7021 | 2.5660 ± 0.2033 | 2.8612 ± 0.3559 |

**表 3-2 c_min_ok**

| p0 (W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8969 |
| 0.002 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8943 |
| 0.005 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 0.01 | 1.0000 | 1.0000 | 0.9979 | 0.9979 | 1.0000 | 0.8526 |
| 0.02 | 1.0000 | 1.0000 | 0.9042 | 0.9271 | 1.0000 | 0.7807 |
| 0.05 | 0.9729 | 0.8562 | 0.5396 | 0.6562 | 1.0000 | 0.3141 |

**发现**

- **RSMA+ 随 p0 仍单调下降**（9.0441→4.4740，−50.5%，降幅小于旧 0.2 的 −54.1% 和 SDMA 的 −58.8%）。相对旧 0.2 全点提升 +0.25～+0.44×10⁷（+2.9%～+11.0%，配对 p≤0.045）。Non-sem 恒 2.5660；NOMA 1.1314→0.3095（−72.6%）；DDPG 5.7988→2.8612。
- **与 SDMA 的关系随 p0 翻转**：p0≤0.01 时 RSMA+ 显著低于 SDMA（差 −0.066～−0.077×10⁷，p=0.0013–0.0048）；p0=0.02 时 −0.041×10⁷（p=0.226，ns）；**p0=0.05 时 RSMA+ 44.74M > SDMA 37.51M（+0.723×10⁷，+19.3%，p=0.0051）**，且 RSMA+ > 旧 0.2 40.30M。→ 算力昂贵时优化公共/私有功率分配非常值钱；p0 低时压缩几乎免费、SDMA 的满私有功率更优，RSMA+ 被 pc=0 边界卡住（§2）。
- **c_min_ok**：p0≤0.02 时 RSMA+ 全 1.000（旧 0.2 也 1.000；NOMA/SDMA 已降到 0.904/0.927）；p0=0.05 时 RSMA+ 0.9729 > 旧 0.2 0.8562 > SDMA 0.6562 > NOMA 0.5396，Non-sem 1.000、DDPG 0.3141。RSMA+ 的 pc 优化在高端明显改善弱用户可行性（选择更高 pc 的拍更多：0.05 仅 169/480，0.2–0.5 占多数）。
- reward 跨 p0 仍受 Even 基准 c_scale 影响，跨点比较以 Σc 为准（同前版）。

---

## 4. 扫描 ②：Pmax（Zhao Fig.7）

`Pmax ∈ {0.25, 0.5, 1, 2, 4}` W；`sweep_pmax.csv`（30 行）。

**表 4-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| Pmax (W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 4.1839 ± 0.8309 | 3.5232 ± 1.1368 | 0.1771 ± 0.0302 | 3.3996 ± 1.2738 | 1.5065 ± 0.1737 | 2.9853 ± 0.2386 |
| 0.5 | 6.7355 ± 0.6555 | 6.4289 ± 0.6347 | 0.4815 ± 0.0858 | 6.2141 ± 1.5448 | 2.0027 ± 0.2482 | 4.3200 ± 0.3184 |
| 1（默认） | 8.7879 ± 0.6416 | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 2 | 10.8325 ± 0.5567 | 10.6354 ± 0.6283 | 1.9319 ± 0.3499 | 10.7823 ± 0.5192 | 3.1279 ± 0.1644 | 7.0689 ± 0.3750 |
| 4 | 13.0545 ± 0.5360 | 12.7651 ± 0.5705 | 3.2678 ± 0.6016 | 12.5731 ± 0.4068 | 3.7369 ± 0.1568 | 8.5064 ± 0.3817 |

**表 4-2 c_min_ok**

| Pmax (W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.8646 | 0.6792 | 0.4583 | 0.4833 | 0.5000 | 0.3172 |
| 0.5 | 0.9521 | 1.0000 | 0.7521 | 0.7542 | 0.8187 | 0.5974 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9891 |
| 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**发现**

- **RSMA+ 4.1839→13.0545（×3.12，+212%），全点高于旧 0.2（+0.20～+0.66×10⁷）**。相对 SDMA：Pmax=0.25 +0.784×10⁷（+23.1%，p=0.0461）、0.5 +0.521×10⁷（+8.4%，p=0.355 ns）、1 −0.072×10⁷（p=0.0029）、2 +0.050×10⁷（p=0.179）、4 +0.481×10⁷（+3.8%，p=0.0069）。→ RSMA+ 在 4/5 点估计高于 SDMA（其中 2 点显著）；唯默认 1 W 因 pc=0 边界显著低于 SDMA。
- **低功率的 c_min 救回更明显**：Pmax=0.25 时 RSMA+ c_min_ok 0.8646（旧 0.6792、SDMA 0.4833、NOMA 0.4583、Non-sem 0.5）；Pmax=0.5 时 0.9521 > SDMA 0.7542，但略低于旧 0.2 的 1.000（RSMA+ 逐拍选 Σc 最大的候选，个别拍更激进；见下）。
- **c_min_ok 的小回落**：Pmax=0.5 时 RSMA+ 0.9521 < 旧 0.2 的 1.000，而 Σc 从 6.429 升到 6.736×10⁷。原因是 `solve_coord` 的可行容差（`Σa_lo≤r_0c+1e-6`）与 env repair 的触发阈值（`≤r_0c+1e-9`）及 ρ 编码 clip 不完全一致，选 Σc 最大的候选在少数拍把可行性压到边界；仍高于 SDMA 0.7542，属可接受的 tradeoff，但若正文以 c_min_ok 为硬指标应说明。
- NOMA 仍最低（Pmax=4 为 3.268×10⁷，约 RSMA+ 的 25.0%）；Non-sem ×2.48（1.5065→3.7369×10⁷）慢于 PSCom。
- DDPG 无 repair 仍全点低于 RSMA+；Pmax=4 时 8.506×10⁷。

---

## 5. 扫描 ③：带宽 B（Zhao Fig.8）

`B ∈ {5, 10, 20, 40}` MHz；同时设 `env.p.B_hz` 与 `env.channel.bw_hz=B·10⁶`（reset 不重建 channel）；`sweep_bandwidth.csv`（24 行）。

**表 5-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| B (MHz) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 5.3256 ± 0.2815 | 5.2264 ± 0.3171 | 0.9196 ± 0.1661 | 5.3108 ± 0.2649 | 1.5575 ± 0.0926 | 3.4788 ± 0.2058 |
| 10（默认） | 8.7879 ± 0.6416 | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 20 | 14.1399 ± 1.3046 | 13.5104 ± 1.3018 | 1.0977 ± 0.1967 | 14.3238 ± 1.3022 | 4.1291 ± 0.4069 | 8.8596 ± 0.6889 |
| 40 | 21.9982 ± 2.2296 | 20.7399 ± 2.1046 | 1.1334 ± 0.2018 | 22.3738 ± 2.2651 | 6.4325 ± 0.6937 | 13.4961 ± 1.3557 |

**表 5-2 c_min_ok**（6 条解析线全 1.0000；DDPG 0.8661/0.8797/0.8734/0.8781）

**发现**

- **RSMA+ 5.3256→21.9982（×4.13），全点高于旧 0.2**；但相对 SDMA 仅在 B=5 点估计微高（5.3256 vs 5.3108，+0.0149×10⁷，p=0.332 ns）；B=10 低 0.072×10⁷（p=0.0029）、B=20 低 0.184×10⁷（p=0.0004）、B=40 低 0.376×10⁷（p=0.0014）。→ pc=0 边界在带宽大、SNR 高时同样 binding：B=20/40 的 480 拍 **全部选 0.05**；带宽越大，公共流 5% 发射开销越不划算，SDMA 的满私有功率优势越大（差距从 B10 −0.82% 拉到 B40 −1.68%，但比旧 0.2 的 −7.9% 已大幅缩小）。
- **所有解析线 c_min_ok=1.0**（B 不触发约束）；DDPG 0.866–0.880。
- **半导体/亚线性**：RSMA+ ×4.13、SDMA ×4.21、Non-sem ×4.13、DDPG ×3.88，NOMA 仅 ×1.23（0.9196→1.1334）。根因仍是 `γ0∝1/B` 的带宽–噪声耦合：低 SNR 弱链 `B log2(1+c/B)→常数`，强链按 B log B 增；不可能 8 倍 B 得 8 倍速率。Zhao Fig.8 的"近似线性 + RSMA>NOMA>SDMA"在本文均未复现：实际是 SDMA ≳ RSMA+(B≥10) >> Non-sem > NOMA。
- NOMA 平坦：`r_0c=min_k B log2(1+P_tx γ0_k)` 被最弱用户锁死，B→∞时趋于常数；1/ρ 最多 ×4，仍仅 ~1e7。Non-sem 与 RSMA+ 比值 3.3× 稳定。

---

## 6. 扫描 ④：噪声功率倍数（Zhao Fig.9）

默认噪声功率乘 `{0.5,1,2,4}`（`env.channel.n0_w_per_hz *= 倍数`；reset 不重建 channel）；`sweep_noise.csv`（24 行）。

**表 6-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| 噪声倍数 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 10.6513 ± 0.5630 | 10.4529 ± 0.6342 | 1.7663 ± 0.3294 | 10.6216 ± 0.5297 | 3.1279 ± 0.1644 | 6.9577 ± 0.4117 |
| 1（默认） | 8.7879 ± 0.6416 | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 2 | 7.0671 ± 0.6556 | 6.7540 ± 0.6519 | 0.5599 ± 0.0952 | 6.7253 ± 1.3665 | 2.0027 ± 0.2482 | 4.4298 ± 0.3444 |
| 4 | 5.4133 ± 0.6315 | 5.0064 ± 0.7564 | 0.2921 ± 0.0487 | 4.1187 ± 1.6084 | 1.5065 ± 0.1737 | 3.3740 ± 0.3389 |

**表 6-2 c_min_ok**

| 噪声倍数 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9776 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 2 | 0.9458 | 1.0000 | 0.8042 | 0.8104 | 0.8187 | 0.6448 |
| 4 | 0.8042 | 0.9000 | 0.5604 | 0.5604 | 0.5000 | 0.4078 |

**发现**

- **RSMA+ 10.6513→5.4133（−49.2%），全点高于旧 0.2**（+0.20～+0.41×10⁷）。相对 SDMA：噪声 0.5× +0.030×10⁷（p=0.332 ns）、1× −0.072×10⁷（p=0.0029）、2× +0.342×10⁷（p=0.446 ns）、4× **+1.295×10⁷（+31.4%，p=0.0789 ns）**。方向仍与 Zhao "低噪声 RSMA 优势更明显、高噪声收窄"相反（低噪声打平/略高，高噪声 RSMA+ 点估计大幅领先）。
- **c_min 主导高噪声**：4× 时 RSMA+ c_min_ok 0.8042 > SDMA/NOMA 0.5604，但 **低于旧 0.2 的 0.900**——同样是选 Σc 最大候选的代价（p0=.05 之外的另一处 c_min 回落）；SDMA 只剩 0.5604，Non-sem 0.5。2× 时 RSMA+ 0.9458 < 旧 1.000，仍 > SDMA 0.8104。高噪声下 480 步逐拍最弱 γ0 中位数 −7.1 dB、30.8% 拍 <−10 dB（min −13.9 dB），弱用户靠私有流达不到 0.2 Mbps；RSMA+ 的公共流分配可定向补弱用户。峰值约束使"选大 pc"的拍增多（4×：0.2 有 69 拍、0.1 41 拍、0.3 28 拍）。
- NOMA 崩塌最快（−83.5%），4× 仅 0.292×10⁷（RSMA+ 的 5.4%）；Non-sem −51.8%（3.128→1.507×10⁷）；DDPG −51.5%（6.958→3.374×10⁷，c_min_ok 0.408）。
- 若以 c_min_ok 硬指标，旧 0.2 在高噪声的 0.900 反而比 RSMA+ 的 0.804 更稳；主指标 Σc 则是 RSMA+ 明显更高（5.413 vs 5.006），两者取舍需正文说明。

---

## 7. 扫描 ⑤：计算功率占比（Zhao Fig.10）——仍按允许跳过

同前版：`p_comp=p0Σf(ρ)` 是内生量；默认 p0 下 ρ 已多顶在 ρ_min=0.25（锚点 4 seed 首步 32 用户中 31 个 ρ=0.25），p0 增大只烧功率，realized share 与 Σc 单调降（PSCom-RSMA+ 的 share：p0=.001 2.31%→.05 61.5% 同旧线），无 Fig.10 先升后降的凹形。若要做 Fig.10 等价图，只能把 `fig10_realized_comp_share_from_p0.csv`（已更新 6 线）当 p0 诱发的诊断，并注明非独立扫描；或调参/新增计算预算变量另开实验。

---

## 8. 与 Zhao Fig.6–10 对应（修订）

| Zhao 图（正文定性） | 本文文件 | 修订后观测 | 判断 |
|---|---|---|---|
| **Fig.6** p0↑：PSCom 两线降、Non-sem 持平且最低；RSMA>SDMA | `sweep_p0.csv` | RSMA+ / 旧0.2 / SDMA 均降（−50.5%/−54.1%/−58.8%）；Non-sem 恒 2.566；NOMA 更低，故 Non-sem 不最低；低 p0 SDMA 显著 > RSMA+，p0=.05 RSMA+ 44.74 > SDMA 37.51 显著 | 趋势"PSCom 降/非语义持平"复现；**"Non-sem 最低"与"RSMA>SDMA"未复现**（RSMA+ 在 p0=.05 才反超） |
| **Fig.7** Pmax↑：均升；PSCom 增长更快；NOMA 未点名 | `sweep_pmax.csv` | 均升；RSMA+ ×3.12、SDMA ×3.70、Non-sem ×2.48；RSMA+ 4/5 点 > SDMA（.25、4 显著），仅 1W 低于 SDMA | 大方向复现；RSMA+ 比旧 0.2 明显更贴合理想，但默认 1W 仍受 pc=0 边界拖累 |
| **Fig.8** B↑：近似线性；RSMA>NOMA>SDMA | `sweep_bandwidth.csv` | 全增但亚线性（γ0∝1/B）；NOMA ×1.23 近持平；SDMA 在 B≥10 显著 > RSMA+（B5 点估计 RSMA+ 微高 ns） | "近似线性 + RSMA>NOMA>SDMA"未复现；RSMA+ 把旧 0.2 对 SDMA 的差距从 −7.9% 缩到 −1.7%（B40），但仍未反超 |
| **Fig.9** 噪声↑：均降；RSMA 优势低噪声更明显、高噪声收窄 | `sweep_noise.csv` | 均降；低噪声 RSMA+/SDMA 打平，2× 起 RSMA+ 点估计高，4× +31% 点估计（p=.079 ns）；c_min_ok 4× RSMA+ .804 vs SDMA .560 | 趋势"均降"复现；交叉方向与 Zhao 相反仍成立；高噪声收益来自 c_min 兜底 |
| **Fig.10** 计算功率占比凹形 | 跳过（§7） | realized share 由 p0 扫描 2.3%→61.5%，Σc 单调降，无凹形 | 未复现（按允许跳过）；诊断表仅供另派 |

口径差异（同前版）：Zhao 是 K=4、M=8、Pmax=30 dBm、3GPP 128.1+37.6lg d、参数未给；本文 K=8、M=4、Pmax=1 W、UMa-NLOS V2X、自设 p0=.005/D=3/A=(−1,−3,−6)/ρ_min=.25/c_min=.2 Mbps，MRT 等功率、不做 SCA；"同构"仅指自变量与比较结构。

---

## 9. 主要发现（修订）

1. **默认点排序**：SDMA 8.8602 > **RSMA+ 8.7879** > RSMA(0.2) 8.5223 > DDPG 5.6691 > Non-sem 2.5660 > NOMA 1.0360（×10⁷）。RSMA+ 比固定 0.2 提升 **+3.12%**，但仍比 SDMA 低 **0.82%**（配对 p=.0029）。前三名差距在 1% 量级；旧版"RSMA=8.5223 显著低于 SDMA 3.96%"的结论主要来自固定 p_c=0.2，**RSMA+ 已把差距缩到不显著的 1% 以内（但默认 p 仍显著）**。
2. **为什么 RSMA+ 仍略低于 SDMA**：指定网格不含 p_c=0，而 SDMA 是 p_c=0 边界；默认/低 p0/B≥10 时最优 pc→0（0.05 被选 96%–100%）；p_c=0 的 `solve_coord` 与 SDMA 逐位相同（480/480）；加 pc=0 候选后默认 88.6205 > SDMA 88.6018。**这是离散网格/动作空间边界问题，不是 RSMA 模型或 a 闭式/约束/编码问题**。若正文要写"RSMA ≥ SDMA"，建议把 p_c=0 纳入候选（需 env 对齐）并作为 proposed；只按 {0.05..0.50} 网格必须如实报 default 低 0.82%。
3. **RSMA+ 的收益与代价**：全 19 点高于旧 0.2（+0.10–1.26×10⁷，配对 p<0.05）；在约束紧处（p0=.05、Pmax=.25/0.5/2/4、高噪声）点估计优于 SDMA（.25、4 等显著）；在约束松处（p0 低、B≥10、Pmax=1）SDMA 满私有功率仍占优。**"RSMA vs SDMA"取决于 c_min 是否绑定与 pc 是否可到 0/优化**，不能一句话定论。
4. **NOMA 结构性弱**：公共流受最弱用户限制，默认 1.036×10⁷（RSMA+ 的 11.8%），Pmax=4 W 仍 3.27×10⁷（Non-sem 3.74×10⁷，p=.128 ns）；B 几乎不涨；高噪声 −83.5%。弱用户深衰（逐拍最弱 γ0 中位 −7.1 dB、30.8% 拍 <−10 dB）是根因。
5. **Non-semantic 与算力**：p0 扫描恒 2.566×10⁷；RSMA+/Non-sem 从默认 3.42× 缩到 p0=.05 的 1.74×；Pmax=4 时 3.49×（13.0545/3.7369）；B=40 时 3.42×；噪声 4× 3.59×。语义压缩仍约 3× 量级，但高 p0 侵蚀明显；Non-sem 始终低于 RSMA+/SDMA。
6. **c_min_ok 的代价**：RSMA+ 在 Pmax=.5（.9521 vs 旧 1.000）、噪声 2×（.9458 vs 1.000）、4×（.8042 vs .900）略低于旧 0.2，但仍全点 ≥ SDMA；原因是选 Σc 最大候选时 solver 可行性容差 1e-6 与 env repair 阈值 1e-9 / ρ 编码 clip 的边界差。若硬约束优先，可加 1e-9 容差或在 `solve_coord` 候选中显式按 env 重算；本轮未改既有 solver/环境。
7. **DDPG-24k**：默认 5.669×10⁷、c_min_ok .8797；低于 RSMA+/SDMA 但高于 Non-sem/NOMA；p0=.05 时 2.861×10⁷、c_min_ok .314、reward −1.805；高噪声 4× 3.374×10⁷；仍仅作 zero-shot 参考（无 repair，4 ckpt），不能与 repair 解析线当同协议强比较。

统计口径：n=4 的 seed 均值±std 见表；跨线比较用同 seed 配对 t（df=3，未做多重校正，探索性）；"显著"仅名义 p<0.05。高噪声 4×、B40、Pmax 低端 seed 方差大，点估计交叉须谨慎。

---

## 10. 局限、复现与文件清单

### 10.1 局限

- PSCom-RSMA+ 仍是次优解：pc 只在 6 点网格上选、ρ 只在 7 点网格上坐标搜索、a 用闭式，不是全局最优；且它不含 p_c=0（硬限制），故默认仍 < SDMA。诊断线（含 pc=0）需 pin env、未跑 4 扫描全点（只在默认点 480 步验证）。
- 三个基线是标准特例的显式化（Zhao 未给公式）；环境对齐（基线的 p_c=0/1、Non-sem p0=0/ρ=1；诊断线 p_c=0 的 env pin）已 §1.3 声明。RSMA+ 本身未改 env。
- 未做 Fig.10 第⑤扫描（§7）；无图（按指示留给主线程）。
- 首轮 5 线原始结果仍在 `prior_5line_backup/`，若需引用旧数字请以备份为准；当前主 CSV 均为 6 线。

### 10.2 复现

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'
# 全新一键：6 线（RSMA+ + 旧 0.2 + NOMA + SDMA + Non-sem + DDPG），4 扫描
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --tag zhao_zhao_style
# 或（本版实际执行）：只补算 RSMA+ 并合并首轮 5 线（并行 8 worker，约 90s）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_rsmaplus.py --workers 8
# smoke
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --seeds 1 --episodes 1 --scans p0 --tag zhao_zhao_style_smoke
```

### 10.3 关键产物

- `src/zhao_rsmaplus.py`（RSMA+ 与边界诊断策略）、`scripts/zhao_sweep_rsmaplus.py`、更新后的 `scripts/zhao_sweep_zhao.py`
- `results/zhao_zhao_style/sweep_{p0,pmax,bandwidth,noise}.csv`（6 线主表）、`*_rsmaplus.csv`、`*_per_seed.csv`、`*_summary.csv`
- `results/zhao_zhao_style/anchor_check.json`、`anchor_check_rsmaplus.json`、`rsmaplus_pc_choice.csv`、`rsmaplus_boundary_diagnostic.txt`、`run_log_rsmaplus.txt`、`manifest.json`
- `results/zhao_zhao_style/prior_5line_backup/`（首轮 5 线原件）
- `results/zhao_zhao_style_smoke/`、`checks.txt`、`formula_audit.txt`、`README.md`、`fig10_realized_comp_share_from_p0.csv`
