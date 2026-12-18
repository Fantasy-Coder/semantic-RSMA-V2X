# Zhao 口径第七批：照抄 Zhao §IV 的单变量扫描（4 类实测 + Fig.10 跳过说明；首次补齐 3 个基线）

> 2026-12-18。目的：回到"照抄 Zhao"——把 Zhao 2025 §IV（Fig.6–10）的单变量扫描在本文 V2X/MRT 口径下重做，并**首次实现** Zhao 文中点名的 3 个基线：PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA。另附 DDPG-24k 无 repair 权重的 zero-shot 线。
>
> **先声明**：Zhao 原文只点名了这 3 个 benchmark，**没有给出它们的显式速率公式**；本文按 RSMA 的标准特例实现（NOMA=仅公共流、SDMA=仅私有流、Non-semantic=无语义压缩的 1-layer RSMA），这是本文的显式化，不是原文逐字公式。所有数值都是本轮真实跑出的（`results/zhao_zhao_style/`），未 commit。
>
> **没有修改** `src/zhao.py`、`src/zhao_env.py`、`scripts/zhao_bench.py`；只新建 `src/zhao_baselines.py`、`scripts/zhao_sweep_zhao.py`、结果文件与本报告。

## 0. 产物、口径校验与一句话结论

### 0.1 新增文件

| 文件 | 内容 |
|---|---|
| `src/zhao_baselines.py` | 3 个基线的速率/语义速率计算、可行性规则、`solve_*` 与 3 个策略类（`act(obs, env)` 接口同 `zhao_bench`，统一调用 `zhao_bench._encode_solver_action`） |
| `scripts/zhao_sweep_zhao.py` | 与 Zhao §IV 同构的单变量扫描；`--seeds/--episodes/--scans/--tag/--no-ddpg`；每点写 CSV、per-seed、summary、manifest、anchor_check |
| `results/zhao_zhao_style/sweep_{p0,pmax,bandwidth,noise}.csv` | **任务要求的 6 列**：`param_value, policy, sum_c_mean, c_min_ok, reward, n_steps` |
| `results/zhao_zhao_style/sweep_*_per_seed.csv` | 每 (点, policy, eval seed) 一行（DDPG 为 4 ckpt 的 seed 均值），供误差棒/配对检验 |
| `results/zhao_zhao_style/sweep_*_summary.csv` | 主表 + `sum_c_seed_std`、`c_min_ok_seed_std`、`reward_seed_std`、`power_mean`、`p_comp_share_mean` |
| `results/zhao_zhao_style/anchor_check.json` | 与 `zhao_bench_K8_fixed_repair` / DDPG `eval_quick.csv` 的锚点对账（PASS） |
| `results/zhao_zhao_style/checks.txt` | 动作空间饱和值、p_c/rho 对齐抽查、Non-semantic 的 `c_scale` 恢复抽查（全 True） |
| `results/zhao_zhao_style/formula_audit.txt` | 3 个基线的 pack 输出 vs 按公式手算（SDMA/NOMA/Non-sem 逐用户 c 的最大绝对差均为 0.0） |
| `results/zhao_zhao_style/fig10_realized_comp_share_from_p0.csv` | 从 p0 扫描抽出的 realized `p_comp/P_max` 诊断表（供 Fig.10 参考，**不是**独立第⑤扫描） |
| `results/zhao_zhao_style/run_log.txt` / `manifest.json` | 完整运行日志 / 扫描配置与锚点结果 |
| `results/zhao_zhao_style_smoke/` | 1 seed × 1 episode smoke（仅用于确认代码可跑，**不引用其数值**） |

`results/zhao_zhao_style/*.csv` 的 `n_steps` 规则：4 条解析线 = 4 seeds × 4 episodes × 30 step = **480**；DDPG 线 = 4 ckpt × 480 = **1920**（每 ckpt 480 步，均值取 4 个 ckpt 的等权平均，同 `zhao_evalrepair` 口径）。

### 0.2 协议（与 `zhao_bench_K8_fixed_repair` 一致）

| 项 | 取值 |
|---|---|
| K / 车速 / 时隙 | 8 / 50 km/h / 5 ms（30 step/episode） |
| 评测 seed × episode | 2000–2003 × 4 = 480 step/策略/点 |
| repair_cmin | 解析线全开（`env.p.repair_cmin=True`）；DDPG-24k 为无 repair 权重 zero-shot，按定义 **repair=False** |
| 默认参数 | p0=0.005 W，P_max=1 W，B=10 MHz，噪声倍数=1，rho_min=0.25，c_min=2×10⁵ bps，M=4 |
| 参照线 | `PSCom-RSMA` = `zhao_bench.ZhaoCoordPolicy`（Ref+：ρ 坐标搜索＋闭式 a，p_c_frac=0.2；非 Zhao 原文 Algorithm 1） |
| DDPG 线（可选，已加） | `checkpoints/zhao_ddpg_M24_s{0,1,2,3}/agent.pt`；每 ckpt 重载（避免 `_norm_obs` 漂移），zero-shot、无 repair，4 ckpt 合计 1920 步 |

### 0.3 锚点校验（PASS）

- 4 个扫描的默认点（p0=0.005 / Pmax=1 / B=10 / 噪声×1）上，`PSCom-RSMA` 的 `sum_c_mean` 均 =
  **85,222,775.93950042**，与 `results/zhao_bench_K8_fixed_repair/bench.csv` 的 `Zhao-Ref+` 行**逐位相同**（`max_abs_diff = 0.0`；`c_min_ok_diff=0.0`、`reward_diff=0.0`）。→ 协议、seed 顺序、episode 数、repair 开关与锚点一致。
- DDPG 默认点 = **56,690,576.32554085**，与 4 个 `results/zhao_ddpg_M24_s*/eval_quick.csv` 的 DDPG 行均值 56,690,576.32554084 差 **7.45e-9**（浮点聚合顺序）。
- 所有扫描 `power_mean` 符合预期：p0 / B / 噪声扫描恒为 1.000 W；Pmax 扫描恒为所设 Pmax（0.25–4.0 W）。解析线所有点均无越界功率。
- smoke（1 seed×1 episode，`--tag zhao_zhao_style_smoke`）已跑通 6 个 p0 点 × 5 条线；正式数字全部来自 `zhao_zhao_style`。公式审计（`formula_audit.txt`）对 SDMA/NOMA/Non-sem 各取一组 (g, ρ) 按原始公式手算并与 pack 逐元素比较，最大绝对差 0.0。校验明细见 `checks.txt` / `anchor_check.json` / `run_log.txt`。

### 0.4 一句话结论

**默认点（p0=0.005, Pmax=1 W, B=10 MHz, 噪声×1）：PSCom-SDMA 8.860e7 > PSCom-RSMA 8.522e7 > DDPG-24k(no repair) 5.669e7 > Non-semantic-RSMA 2.566e7 > PSCom-NOMA 1.036e7；4 条解析线 c_min_ok 全为 1.000。** 在本文 V2X/MRT 口径与当前求解器下，**Zhao 原文"RSMA > NOMA > SDMA"的定性排序没有复现**：SDMA 在默认点以及 p0≤0.02 的所有点上显著高于 Ref+，B 扫描所有点上点估计高于（5 MHz 边缘 p=0.057，其余 p≤0.002）；NOMA 因弱用户公共流瓶颈低一个量级；噪声趋势也与原文相反（低噪声 SDMA 略优，高噪声 RSMA 点估计反超）。详见 §7–§8。

---

## 1. 三个基线的定义与实现（标准 RSMA 特例，本文显式化）

> 原文 §IV 只写"PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA"三个名字，未给公式。以下为**本文按标准特例的实现定义**，不得写成 Zhao 原文公式。

### 1.1 速率/语义速率计算

| 基线 | 公共/私有流 | 发射功率 | ρ 与语义速率 | 公共速率分配 a |
|---|---|---|---|---|
| **PSCom-SDMA** | 无公共流 `p_c=0`；K 条私有流等功率 `p_k=P_tx/K` | `P_tx=max(P_max−p0Σf(ρ),1e-9)`（保留语义压缩的计算功耗） | ρ 坐标搜索；`c_k=r_k^p/ρ_k`，`a=0` | 无 |
| **PSCom-NOMA** | 无私有流 `p_k=0`；全功率公共 `p_c=P_tx` | 同左（保留语义压缩的计算功耗） | ρ 坐标搜索；`c_k=a_k/ρ_k` | `r_0c=min_k r_c,k`；`a_lo,k=c_minρ_k`；`Σa_lo≤r_0c` 时余额全给 `1/ρ_k` 最大者（与 `optimal_a` 同逻辑，`r_p=0`） |
| **Non-semantic-RSMA** | 标准 1-layer RSMA：`p_c=αP_max`，`p_k=(1−α)P_max/K` | `ρ≡1`，`p_comp=0`，**全功率用于发射** `P_tx=P_max` | 无压缩；`c_k=a_k+r_k^p` | `a_lo,k=max(0,c_min−r_k^p)`；`Σa_lo≤r_0c` 时余额均分（ρ≡1 时各用户 1/ρ 相同，均分与"给 1/ρ 最大者"同为最优）；`Σc=r_0c+Σr_p` 与 a 分配无关 |

其中三个基线都调用同一 `ZhaoParams.rsma_rates(g0, p_c, p_k)`（含 1/M 干扰口径）：

- SDMA：`r_c, r_p, r_0c = rsma_rates(g0, 0.0, p_k)`，取 `r_p`；`a=0`。
- NOMA：`r_c, r_p, r_0c = rsma_rates(g0, P_tx, zeros)`，取 `r_c` 与 `r_0c=min r_c`（`r_p≡0`）。
- Non-semantic：正常 RSMA 的 `rsma_rates(g0, p_c, p_k)`。

**ρ 坐标搜索**：严格同 `ZhaoParams.solve_coord`：网格 `{1, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25}`，先均匀初值择优，再 2 趟逐用户坐标搜索，仅严格增大 Σc 才接受，目标为 Σc，可行性优先。Non-semantic 固定 ρ=1 不搜索。

**Non-semantic 的 `p_c_frac` 选择**：原文未给 p_c 取值。**固定 0.2 会人为压低非语义基线**，故在 `{0.1, 0.2, 0.3, 0.4}` 上逐拍取可行且 Σc 最大者（小网格搜索；成本低，且使 Non-semantic 成为更强的基线）。这解释了为什么 §2 中即使 p0 很大，Non-semantic 仍不是"最弱"的一条：NOMA 才更弱。

**c_min 可行性规则**：

- SDMA：`Σ_k [c_min·ρ_k − r_k^p]_+ ≤ 1e-6`（即 `_pack` 里 `optimal_a` 的 `Σ a_lo ≤ r_0c` 在 `r_0c=0` 的特例）；
- NOMA：`Σ_k a_lo,k ≤ r_0c + 1e-6`（即 `optimal_a(rho, 0, r_0c)` 非 None）；
- Non-semantic：`Σ_k max(0, c_min−r_k^p) ≤ r_0c + 1e-6`；
- 以上都另要求 `p_comp + P_tx ≤ P_max + 1e-6`。

**不可行兜底**（低 P_max / 高噪声 / 高 p0 时会出现整点不可行，不能返回 None）：不退回 Even，按字典序 `可行优先 → 可行时 Σc 最大 → 不可行时 min_k c_k/c_min 最大（最小违反）→ Σc 最大` 继续坐标搜索/选点。SDMA 无可分配变量，选最小违反的 ρ；NOMA 令 `a_k=r_0c·ρ_k/Σρ` 使各 `c_k` 相等；Non-semantic 用 max-min 注水抬高弱用户。不可行拍的 `c_min_ok=False` 如实进 CSV 与 reward 罚项，不隐藏。§2–§5 中 `c_min_ok<1` 的点正是这些。

### 1.2 动作编码与环境对齐（必须透明声明）

`ZhaoSemanticEnv` 默认映射为 `p_c_frac = 0.02 + 0.58·σ(a0)`、`ρ_k = 0.25 + 0.75·σ(a_ρ)`，而 `decode_action` 先 `clip(a, −3, 3)`。因此**默认动作空间实际只能取**：

- `p_c_frac ∈ [0.047507, 0.572493]`（不是标称的 [0.02, 0.6]）；
- `ρ ∈ [0.285569, 0.964431]`（ρ=0.25/1.0 在网格端点会被夹到这两个值）。

若把 SDMA 的 `p_c=0`、NOMA 的 `p_c=P_tx` 直接交给 `_encode_solver_action`，会被**静默截断**：SDMA 实际变成 p_c_frac=0.0475；NOMA 实际只有 p_c_frac=0.5725（变成 57% 公共流的 RSMA），已不是 NOMA/SDMA。为让基线在**同一个评测环境**里真正按定义执行，三个策略在 `act()` 里只改 `env` 实例属性（不改源码；`zhao_bench.evaluate` 每个策略新建 env，不会串到 Ref+）：

| 基线 | 策略在 `act()` 中设置 | 效果（`checks.txt` 抽查） |
|---|---|---|
| PSCom-SDMA | `env.rho_c_min/max = −1e-4/+1e-4`（`target±_PC_EPS`），再用 `_encode_solver_action(env, sol, rho_c=0.0)` | 解码 `p_c_frac=0.00000000`；`a_sum/r_0c=0`；`power=1.000000`；`rho=0.285569`（ρ=0.25 端点同 Ref+ 的 clip） |
| PSCom-NOMA | `env.rho_c_min/max = 1−1e-4/1+1e-4`，再用 `_encode_solver_action(env, sol, rho_c=1.0)` | 解码 `p_c_frac=1.00000000`；`p_k=0`；`a_sum/r_0c=1.000000`；`power=1.000000` |
| Non-semantic-RSMA | 临时 `env.p.p0=0`（无语义压缩 ⇒ p_comp=0、P_tx=P_max）；`env.p.rho_min=1−1e-6` 使 ρ 解码 ≈1；**每集开头先恢复原始 p0 并按 `reset` 同式重算 `c_scale`**，再置回 p0=0 | `p_c_frac=0.20000000`（网格内，默认映射可表示）；`rho=1.000000`；`p_comp=0`；`c_scale` 与"未改 p0 的 reset"逐位一致（3 集抽查全 True） |

说明：

1. 所有策略仍统一用 `zhao_bench._encode_solver_action` 做**仿射反解**（p_c 与 ρ 都用 `env.rho_c_min/max`、`env.p.rho_min` 当前值）。
2. **ρ 端点 clip 对 PSCom 各线一视同仁**：Ref+、SDMA、NOMA 都使用默认 ρ 映射，solver 的 0.25/1.0 会被夹到 0.285569/0.964431（这也是锚点 Ref+ 的既有口径；不改）。Non-semantic 的 ρ≡1 是**定义的一部分**，故单独对齐为 ≈1；否则 ρ=0.9644 会白送 3.7% 语义速率，且 env 会对 ρ=1 收 `p0Σf(ρ)` 计算功耗（默认 4% P_max，p0=0.05 时达 40%），与"非语义、全部功率用于传输"矛盾。
3. 上述 env 实例属性修改是可复现的；数值均由 `env.step` 的真实 `info` 统计。若主线程要引用"RSMA vs baseline"的强结论，建议在文中一句声明这是"在评测环境里对齐到标准特例"的口径。

### 1.3 与 Ref+ 的接口一致性

- 三个策略类均实现 `reset()` 与 `act(obs, env)`，返回 `env.act_dim`（K=8 时为 17）维动作；可直接传入 `zhao_bench.evaluate`（已用 `zhao_bench.evaluate` 与自写同循环两种方式验证过 smoke）。
- 基线不会调用/修改 `ZhaoParams.solve*`；Ref+ 仍由 `ZhaoCoordPolicy` 原样提供。输出 CSV 中 `PSCom-RSMA` 行是 `Zhao-Ref+` 的标签（锚点已证逐位一致）。
- 由于 Non-semantic 策略改了 `env.p.p0`/`rho_min`，**同一 env 实例只应评测一个策略**；`zhao_bench.evaluate` 与 `zhao_sweep_zhao.evaluate_policy` 都是每 seed 新建 env，满足这一条件。不要拿同一个 env 跨策略复用。

---

## 2. 扫描 ①：计算功率系数 p0（对应 Zhao Fig.6）

`p0 ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05}` W；其余默认。文件：`results/zhao_zhao_style/sweep_p0.csv`。

**表 2-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| p0 (W) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k（no repair, 4 ckpt） |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 8.7898 ± 0.6773 | 1.1314 ± 0.1990 | 9.1106 ± 0.6174 | 2.5660 ± 0.2033 | 5.7988 ± 0.3647 |
| 0.002 | 8.7251 ± 0.6783 | 1.1085 ± 0.1947 | 9.0502 ± 0.6201 | 2.5660 ± 0.2033 | 5.7671 ± 0.3644 |
| 0.005（默认） | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 0.01 | 8.1568 ± 0.6777 | 0.8794 ± 0.1591 | 8.5138 ± 0.6387 | 2.5660 ± 0.2033 | 5.4947 ± 0.3614 |
| 0.02 | 7.3515 ± 0.6899 | 0.6642 ± 0.1087 | 7.6695 ± 0.7329 | 2.5660 ± 0.2033 | 5.0944 ± 0.3556 |
| 0.05 | 4.0304 ± 0.8873 | 0.3095 ± 0.0399 | 3.7512 ± 0.7021 | 2.5660 ± 0.2033 | 2.8612 ± 0.3559 |

**表 2-2 c_min_ok（480 步满足率）**

| p0 (W) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8969 |
| 0.002 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8943 |
| 0.005 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 0.01 | 1.0000 | 0.9979 | 0.9979 | 1.0000 | 0.8526 |
| 0.02 | 1.0000 | 0.9042 | 0.9271 | 1.0000 | 0.7807 |
| 0.05 | 0.8562 | 0.5396 | 0.6562 | 1.0000 | 0.3141 |

**发现**

- **PSCom 各线随 p0 单调下降，Non-semantic 持平**：RSMA 8.7898→4.0304（−54.1%），SDMA 9.1106→3.7512（−58.8%），NOMA 1.1314→0.3095（−72.6%），DDPG 5.7988→2.8612（−50.7%）；Non-semantic 恒 2.5660（p_comp=0，物理上不随 p0 变，只是 reward 的 Even 基准随 p0 变，见下）。定性方向与 Zhao Fig.6 "PSCom 两线降、非语义持平"一致。
- **RSMA vs SDMA：低 p0 时 SDMA 更高，p0=0.05 才出现点估计交叉但配对不显著**。p0≤0.02 的每一点 SDMA−RSMA = +0.32～+0.36×10⁷（配对 t，p=0.001–0.004）；默认点 SDMA 高 3.96%。p0=0.02 时 SDMA 7.6695 > RSMA 7.3515。p0=0.05 时 RSMA 4.0304 > SDMA 3.7512（点估计 +7.4%），但配对差 −0.279 ± 0.269×10⁷、p=0.129（n=4，不显著）。**不能据此宣称 RSMA 在 p0 扫描中稳健超过 SDMA**。
- **p0 越大，语义压缩越不划算**：realized `p_comp/P_max`（PSCom-RSMA）从 p0=0.001 的 2.31% 涨到 0.002 的 4.62%、默认的 11.47%、0.01 的 21.92%、0.02 的 39.65%、0.05 的 61.49%。默认点求解中 ρ 多已顶在 ρ_min 下界（§6），再增大 p0 只能白烧发射功率、不能把 ρ 压得更低，所以 Σc 掉得很快。
- **c_min 是 p0 高端的第二重打击**：p0=0.02 时 NOMA/SDMA 满足率已降到 0.904/0.927，RSMA 仍 1.000；p0=0.05 时 RSMA 0.856、SDMA 0.656、NOMA 0.540，**只有 Non-semantic 仍 1.000**。原因是计算功耗挤占 P_tx 后，压缩比又下不去（ρ 已达下界），弱用户既无足够发射功率、又无更深压缩来补。此时 RSMA 的公共流/闭式 a 机制对弱用户更友好，故 p0=.05 处 RSMA 点估计同时高于 SDMA 与 NOMA；但 n=4 下 SDMA−RSMA 不显著，NOMA 仍显著最低（NOMA−Non-sem = −2.257×10⁷，p<0.001）。
- **Non-semantic 不是最低**：它在 p0=.001–.05 都比 RSMA/SDMA 低（默认仅 RSMA 的 30.1%），但在 p0 全段高于 NOMA（默认 2.48×，p<0.001）；p0=.05 时 Non-sem 2.566 低于 SDMA 3.751、RSMA 4.030，但差距从默认的 3.45×（SDMA/Non-sem）缩到 1.46×。这来自计算功耗惩罚 PSCom，而非非语义本身强。
- **reward 跨 p0 不宜直接比**：`env.reset` 的 `c_scale`（reward 归一化基准）是同一拍 Even 的 Σc，而 Even 受 p0 影响。Non-semantic 的 Σc 恒 2.566e7，但 reward 从 −0.0053（p0=.001）升到 +0.2407（p0=.05），纯属 c_scale 变小；跨点比较请用 `sum_c_mean`。`reward` 仍在 CSV/summary 中（同点内与罚项一致）。

---

## 3. 扫描 ②：最大功率 Pmax（对应 Zhao Fig.7）

`Pmax ∈ {0.25, 0.5, 1, 2, 4}` W；其余默认。文件：`results/zhao_zhao_style/sweep_pmax.csv`。

**表 3-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| Pmax (W) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 3.5232 ± 1.1368 | 0.1771 ± 0.0302 | 3.3996 ± 1.2738 | 1.5065 ± 0.1737 | 2.9853 ± 0.2386 |
| 0.5 | 6.4289 ± 0.6347 | 0.4815 ± 0.0858 | 6.2141 ± 1.5448 | 2.0027 ± 0.2482 | 4.3200 ± 0.3184 |
| 1（默认） | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 2 | 10.6354 ± 0.6283 | 1.9319 ± 0.3499 | 10.7823 ± 0.5192 | 3.1279 ± 0.1644 | 7.0689 ± 0.3750 |
| 4 | 12.7651 ± 0.5705 | 3.2678 ± 0.6016 | 12.5731 ± 0.4068 | 3.7369 ± 0.1568 | 8.5064 ± 0.3817 |

**表 3-2 c_min_ok**

| Pmax (W) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.6792 | 0.4583 | 0.4833 | 0.5000 | 0.3172 |
| 0.5 | 1.0000 | 0.7521 | 0.7542 | 0.8187 | 0.5974 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9891 |
| 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**发现**

- **全部随 Pmax 上升**：RSMA 3.5232→12.7651（×3.62，+262%），SDMA 3.3996→12.5731（×3.70，+270%），NOMA 0.1771→3.2678（×18.45，+1745%），Non-semantic 1.5065→3.7369（×2.48，+148%），DDPG 2.9853→8.5064（×2.85，+185%）。方向与 Zhao Fig.7 "all increase"一致；PSCom-RSMA/SDMA 的绝对增幅（+9.24/+9.17×10⁷）明显大于 Non-semantic（+2.23×10⁷），也符合"PSCom 增长更快、非语义受干扰/固定压缩增益拖累"的直觉。NOMA 相对增速最大，只是因为起点极低（0.177e7）。
- **RSMA/SDMA 交叉（点估计，非单调）**：Pmax=0.25/0.5 时 RSMA 点估计略高（3.523 vs 3.400，p=0.573；6.429 vs 6.214，p=0.696，均不显著）；Pmax=1 时 SDMA 显著高（8.860 vs 8.522，+3.96%，p=0.002）；Pmax=2 时 SDMA 点估计仍高（10.782 vs 10.635，+1.38%，p=0.086）；Pmax=4 时 RSMA 点估计反超（12.765 vs 12.573，+1.5%，p=0.114，不显著）。**只有默认 1 W 的 SDMA 领先是名义显著的；两端交叉都不能在 n=4 下称显著。**
- **c_min 在低 Pmax 主导排序**：0.25 W 时 RSMA 的满足率 0.679 最高，SDMA 0.483、NOMA 0.458、Non-sem 0.500、DDPG 0.317；0.5 W 时 RSMA 已 1.000，而 SDMA .754 / NOMA .752 / Non-sem .819。说明低功率区 RSMA 的公共流给弱用户"兜底"确实有价值：在同样的 Pmax 下它比 SDMA 多救回约 20 个百分点的拍，Σc 优势也来自此处（0.25W 高 3.523 vs 3.400，但不显著）。Pmax≥1 W 后解析线约束不再绑定（均 1.000），SDMA 无 20% 公共流功率开销，于是默认点反超 RSMA 3.96%；到 4 W，公共流在强用户上的复用/压缩增益重新体现，RSMA 点估计微超（但 n=4 不显著）。
- **NOMA 始终最低**：即使到 4 W 也只有 3.268×10⁷，约为 RSMA 的 25.6%、Non-sem 的 87.4%；4 W 时 NOMA−Non-sem 差 −0.469 ± 0.450×10⁷（p=0.128，不显著），2 W 时仍显著（p=0.001）。其机理见 §6。

---

## 4. 扫描 ③：带宽 B（对应 Zhao Fig.8）

`B ∈ {5, 10, 20, 40}` MHz；其余默认。**同时设** `env.p.B_hz=B·10⁶` 与 `env.channel.bw_hz=B·10⁶`（`V2XChannel.snr_linear` 用 `self.bw_hz` 算噪声；`reset()` 不重建 channel、不覆盖 `bw_hz`，已核对）。文件：`results/zhao_zhao_style/sweep_bandwidth.csv`。

**表 4-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| B (MHz) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 5 | 5.2264 ± 0.3171 | 0.9196 ± 0.1661 | 5.3108 ± 0.2649 | 1.5575 ± 0.0926 | 3.4788 ± 0.2058 |
| 10（默认） | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 20 | 13.5104 ± 1.3018 | 1.0977 ± 0.1967 | 14.3238 ± 1.3022 | 4.1291 ± 0.4069 | 8.8596 ± 0.6889 |
| 40 | 20.7399 ± 2.1046 | 1.1334 ± 0.2018 | 22.3738 ± 2.2651 | 6.4325 ± 0.6937 | 13.4961 ± 1.3557 |

**表 4-2 c_min_ok**

| B (MHz) | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8661 |
| 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 20 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8734 |
| 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8781 |

**发现**

- **所有线都随 B 增大，但明显亚线性，且分化很大**：5→40 MHz（×8）：RSMA 5.2264→20.7399（×3.97）、SDMA 5.3108→22.3738（×4.21）、Non-sem 1.5575→6.4325（×4.13）、DDPG 3.4788→13.4961（×3.88）；**NOMA 仅 ×1.23（0.9196→1.1334）**，几乎持平。Zhao Fig.8 的"近似线性"没有复现，原因在本文带宽与噪声的耦合：`snr_linear` 里 `noise_total=n0·bw_hz`，`γ0 ∝ 1/B`；速率 `B log2(1+Pγ0)` 在低 SNR 弱链路上约为常数、在强链路上约按 `B log B` 增长，故不可能 8 倍 B 换 8 倍速率。所有解析线 `c_min_ok=1.0`（带宽扫描不触发 c_min）；DDPG 仍只有 0.866–0.880（无 repair）。
- **SDMA > PSCom-RSMA 在所有 B 上成立，且差距随 B 拉大**：配对差 SDMA−RSMA：B=5 +0.084±0.056×10⁷（+1.6%，p=0.057）；B=10 +0.338±0.066（+3.96%，p=0.002）；B=20 +0.813±0.092（+6.0%，p<0.001）；B=40 +1.634±0.291（+7.9%，p=0.002）。→ Zhao 的 **RSMA>NOMA>SDMA 排序在本文完全没复现**：实际是 SDMA > RSMA >> Non-sem > NOMA，且 NOMA 在 B 上几乎不涨。
- **NOMA 的平坦机理**：NOMA 的 `r_0c=min_k B log2(1+P_tx γ0_k)` 由最弱用户决定；在 `γ0∝1/B` 下，`B log2(1+c/B) → c/ln2`（B→∞），所以带宽白送给最弱用户也补不了多少；加上 1/ρ 最多 ×4，其 Σc 被锁在 ~1e7 量级。RSMA/SDMA 每个用户的私有速率随 B 增长（强用户还能吃到 `log(1+B·SNR)` 的对数增益），因此差距越拉越大。
- **Non-sem 与 PSCom 的比值稳定**：RSMA/Non-sem 在 B=5/10/20/40 分别为 3.36/3.32/3.27/3.22×；带宽变大只是同时抬高两者，语义压缩的固定乘数（1/ρ）与 RSMA 公共流分配仍带来 ~3.2× 优势。

---

## 5. 扫描 ④：噪声功率倍数（对应 Zhao Fig.9）

默认噪声功率乘 `{0.5, 1, 2, 4}`（实现：`env.channel.n0_w_per_hz *= 倍数`；`snr_linear` 用 `self.n0_w_per_hz`，`reset()` 不重建 channel，已核对）。文件：`results/zhao_zhao_style/sweep_noise.csv`。倍数 0.5≈+3 dB SNR，4≈−6 dB SNR。

**表 5-1 Σc（×10⁷ bps，均值 ± seed std，n=4）**

| 噪声倍数 | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 10.4529 ± 0.6342 | 1.7663 ± 0.3294 | 10.6216 ± 0.5297 | 3.1279 ± 0.1644 | 6.9577 ± 0.4117 |
| 1（默认） | 8.5223 ± 0.6806 | 1.0360 ± 0.1847 | 8.8602 ± 0.6282 | 2.5660 ± 0.2033 | 5.6691 ± 0.3634 |
| 2 | 6.7540 ± 0.6519 | 0.5599 ± 0.0952 | 6.7253 ± 1.3665 | 2.0027 ± 0.2482 | 4.4298 ± 0.3444 |
| 4 | 5.0064 ± 0.7564 | 0.2921 ± 0.0487 | 4.1187 ± 1.6084 | 1.5065 ± 0.1737 | 3.3740 ± 0.3389 |

**表 5-2 c_min_ok**

| 噪声倍数 | PSCom-RSMA | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA | DDPG-24k |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9776 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8797 |
| 2 | 1.0000 | 0.8042 | 0.8104 | 0.8187 | 0.6448 |
| 4 | 0.9000 | 0.5604 | 0.5604 | 0.5000 | 0.4078 |

**发现**

- **全部随噪声下降**：RSMA 10.4529→5.0064（−52.1%），SDMA 10.6216→4.1187（−61.2%），NOMA 1.7663→0.2921（−83.5%），Non-sem 3.1279→1.5065（−51.8%），DDPG 6.9577→3.3740（−51.5%）。方向与 Zhao Fig.9 "all decrease"一致。
- **RSMA vs SDMA 的交叉方向与 Zhao 相反**：低噪声 0.5×/1× 时 SDMA 点估计更高（+1.6% p=0.057；+3.96% p=0.002），2× 时两者打平（6.7540 vs 6.7253，RSMA +0.4%，p=0.948），4× 时 **RSMA 点估计反超 21.5%**（5.0064 vs 4.1187；配对差 RSMA−SDMA = +0.888 ± 0.905×10⁷，p=0.145，n=4 未达显著；SDMA 的 seed std 达 1.6084×10⁷）。Zhao 原文说"RSMA 相对 SDMA 的优势在低噪声更明显、高噪声收窄"；本文从"低噪声 SDMA 略优/打平"变为"高噪声 RSMA 点估计领先"，方向反了。注意高噪声点的 p=0.145 只是趋势，不能称显著。
- **c_min 重新解释高噪声**：2× 时 RSMA 仍 1.000，SDMA .810、NOMA .804、Non-sem .819；4× 时 RSMA .900，而 SDMA/NOMA 只剩 .560、Non-sem .500。高噪声下弱用户（480 步里逐拍最弱 γ0 的中位数仅 −7.1 dB，30.8% 的拍弱于 −10 dB，最弱 −13.9 dB）靠 SDMA 的私有流已达不到 0.2 Mbps；RSMA 的公共流 a 可以定向补弱用户，避免罚项，所以点估计与约束率都明显抬升。低噪声时约束全满足，SDMA 无公共流 20% 功率开销，反而略优。**"高噪声让 RSMA 更有用"的机理成立，但方向是相对约束可行性，不是 Zhao 的吞吐饱和解释。**
- **NOMA 崩塌最快（−83.5%）**：其瓶颈 `r_0c=min_k r_c` 直接由最弱用户决定，噪声翻倍最弱 `γ0` 折半；4× 时 NOMA 只剩 0.292×10⁷（RSMA 的 5.8%），c_min_ok 0.560。1/ρ 最大 4× 的压缩增益救不了公共流被最弱用户卡死。Non-sem 也跌 ~52%，4× 时 Σc 1.5065×10⁷（仍高于 NOMA 的 0.292×10⁷），但 c_min_ok 只有 0.500。DDPG 4× 时 3.3740×10⁷，低于 RSMA/SDMA 但高于 Non-sem，且 c_min_ok 仅 0.408（无 repair）。

---

## 6. 扫描 ⑤：计算功率占比（Zhao Fig.10）——按任务允许跳过，原因与诊断

**结论：当前模型下"计算功率占比"不是独立外生扫描变量，故不设第 5 个扫描点；用 p0 扫描的 realized share 作为诊断。**

理由：

1. 本文模型的计算功率是 `p_comp = p0·Σ_k f(ρ_k)`（式(11)），它由 ρ 和 p0 **内生**决定；不是式(12)里可独立设定的常数。若强行把"占比"当参数扫，只能（a）改 p0（这就是扫描①），或（b）加一条原问题 (12) 没有的 `p_comp = sP_max` 约束（改变问题口径）；两者都不再是"照抄 Zhao 的同一问题"。
2. 更关键的是，**默认 p0=0.005 下 Ref+ 的最优 ρ 已经顶在 ρ_min（0.25）下界**：锚点 4 个 seed 的第一步共 32 个用户中 31 个 ρ=0.25（唯一例外 seed2000 一个 0.4）；公开评测中 p_comp 占比就这样被锁在 ~11.5%。想靠增大"算力占比"把 ρ 压到 0.25 以下换语义增益是不可能的（下界不允许）；增大 p0 只会提高 p_comp 而 ρ 不动或反升，所以**看不到 Fig.10 的"先升后降"凹形**，只看到单调下降（下表）。
3. Zhao Fig.10 的凹形来自"低占比段：多给算力→更低 ρ→语义收益；高占比段：算力边际收益递减+通信功率被挤占"。要复现右侧下降，需要 p0 较大时 ρ 仍不在下界、且算力占比可继续外推；本文参数（ρ_min=.25、f(ρ_min)=3.1、p0=.005 时已 11.5%）把操作点放在"压缩已经到底"的角点，故该扫描在当前参数下不自然。若主线程要补 Fig.10，应先做参数标定（降低 ρ_min 或调整 A/C 使算力占比可覆盖低端），或把"计算功率预算"作为新问题变量——那属于新实验，不宜塞进本轮"照抄"扫描。

**诊断表 6-1（PSCom-RSMA，由 p0 扫描抽出的 realized `p_comp/P_max`；×10⁷ bps）**

| p0 (W) | realized p_comp/P_max | Σc（PSCom-RSMA） |
|---:|---:|---:|
| 0.001 | 0.0231 | 8.7898 |
| 0.002 | 0.0462 | 8.7251 |
| 0.005 | 0.1147 | 8.5223 |
| 0.01 | 0.2192 | 8.1568 |
| 0.02 | 0.3965 | 7.3515 |
| 0.05 | 0.6149 | 4.0304 |

（完整 5 条线的 realized share 见 `fig10_realized_comp_share_from_p0.csv`，由 `sweep_p0_summary.csv` 生成；注意横轴是 p0 引起的 realized share，不是独立的第⑤扫描，不能当 Zhao Fig.10 的等价复现。）在 B / 噪声扫描中 realized share 近似不变（RSMA 0.108–0.116），也印证它不是独立扫描维度。

---

## 7. 与 Zhao 原文 Fig.6–10 的对应关系（哪些复现、哪些没复现）

| Zhao 图（正文定性，L1170–1262） | 本文扫描 / 文件 | 本文观测 | 对应判断 |
|---|---|---|---|
| **Fig.6** p0↑：PSCom 线降、Non-sem 持平且最低；RSMA>SDMA | 扫描① / `sweep_p0.csv` | PSCom 各线降（RSMA −54.1%、SDMA −58.8%、NOMA −72.6%），Non-sem 恒 2.566e7；但 Non-sem 不是最低（NOMA 在全部 p0 点低于它）；低 p0 SDMA 显著 > RSMA，p0=.05 RSMA 点估计才反超（p=.129） | 趋势"PSCom 降/非语义持平"复现；**"Non-sem 最低"与"RSMA>SDMA"没复现** |
| **Fig.7** Pmax↑：均升；PSCom 增长更快，非语义受干扰拖累；NOMA 未点名 | 扫描② / `sweep_pmax.csv` | 均升；RSMA/SDMA ×3.62/3.70，Non-sem ×2.48（PSCom 更快，符合）；NOMA 从极低点 ×18.45 但仍最低；RSMA/SDMA 在中功率 SDMA 更高、两端点估计交叉 | 大方向复现；**RSMA>SDMA 的排序只在部分点成立且多不显著** |
| **Fig.8** B↑：all schemes 近似线性增；RSMA>NOMA>SDMA | 扫描③ / `sweep_bandwidth.csv` | 均增但亚线性（主因 `γ0∝1/B` 的带宽-噪声耦合）；NOMA 几乎平（×1.23）；**SDMA 在所有 B 上点估计 > RSMA**（+1.6%→+7.9%；B≥10 显著，B=5 边缘 p=.057），NOMA 远低 | **"近似线性"与"RSMA>NOMA>SDMA"均未复现**；机制见 §4 |
| **Fig.9** 噪声↑：all schemes 降；RSMA 对 SDMA 优势低噪声更明显、高噪声收窄；NOMA 未点名 | 扫描④ / `sweep_noise.csv` | 均降；低噪声 SDMA 略高（0.5×/1×），2× 打平，4× RSMA 点估计高 21.5%（p=.145）；c_min_ok 4× 时 RSMA .90 vs SDMA .560 | **趋势"均降"复现；RSMA/SDMA 交叉方向与原文相反**，由 c_min 在高端约束驱动 |
| **Fig.10** 计算功率占比 vs Σc：凹形，按 p0 分族，分段来自 f(ρ) | 按允许跳过（§6） | realized share 由 p0 扫描得 2.31%→61.49%，Σc 单调降；无"先升"段（ρ 已顶下界） | **未复现（按任务允许跳过）**；诊断表 6-1 仅供主线程决定是否另派 |

**必须强调的口径差异（不是"Zhao 的数值"）**：Zhao §IV 是 K=4、M=8、Pmax=30 dBm、3GPP 路损 128.1+37.6lg d、未给 p0/D/A/B/C/ρ_min/c_min 数值；本文是 K=8、M=4、Pmax=1 W、3GPP UMa-NLOS（α=3.9 参考距离式）V2X、自设 p0=.005/D=3/C=(1,.7,.4,.25)/A=(−1,−3,−6)/ρ_min=.25/c_min=.2 Mbps，且波束固定 MRT 等功率、`p_c_frac` 固定 0.2（Ref+ 不做 Zhao 的 SCA 联合优化）。所以"同构"仅指扫描的**自变量与比较结构**，不是逐点数值复刻；本文出现与 Zhao 相反的排序/趋势，应如实报告，不能拿原文图去覆盖。

---

## 8. 发现、交叉与机理（本轮最值得主线程写进正文的点）

1. **默认点排序（480 步真实均值，×10⁷ bps）**：PSCom-SDMA **8.8602** > PSCom-RSMA **8.5223** > DDPG-24k(no repair) **5.6691** > Non-semantic-RSMA **2.5660** > PSCom-NOMA **1.0360**。RSMA/SDMA 比 Non-sem 高 3.32×/3.45×，比 NOMA 高 8.23×/8.55×；Non-sem 比 NOMA 高 2.48×。解析线 c_min_ok 均 1.000；DDPG 0.8797（修复协议差异见 §1）。
2. **PSCom-NOMA 在本文 V2X 口径下系统性最弱**：NOMA 的公共流必须由最弱用户解出，`r_0c=min_k B log2(1+P_tx γ0_k)`；480 步中逐拍最弱 γ0 中位数仅 −7.1 dB、30.8% 的拍 <−10 dB（min −13.9 dB）。NOMA 的 `Σc = r_0c/ρ`（a 分配到各用户后总和不变）最多被 1/ρ_min=4× 放大，仍被最弱链路锁在 ~1e7；Pmax 从 1→4 W 也只涨到 3.27e7，仍低于 Non-sem 3.74e7（p=.128）。→ 在"弱用户 13 dB 深衰"的 UMa-NLOS V2X 中，只有公共流的 NOMA 不适配；这是比 Zhao 原文更尖锐的对比，值得在正文明确为"本文 V2X 参数下的结构性瓶颈"，而非泛泛说 NOMA 弱。
3. **RSMA vs SDMA 没有稳定的"RSMA 更高"**：默认点 SDMA 显著高 3.96%（配对 p=.002）；p0≤.02 与全部 B 扫描 SDMA 显著更高（p≤.004 / p≤.002）；Pmax=1 显著高、Pmax=2 边缘（p=.086）；Pmax=4、p0=.05、噪声 4× 时点估计反超的是 RSMA，但 n=4 配对均不显著（p=.114/.129/.145）。机理：我们的 Ref+ 把 `p_c_frac` 固定 0.2（未优化），公共流占 20% 发射功率，其速率又受最弱用户限制（分散到 a 后对强用户的 1/ρ 增益有限）；当约束松、功率充裕时，SDMA 没有这 20% 开销，因此更优；当约束紧（低 Pmax、高 p0、高噪声、高 p0 下高计算功耗）时，RSMA 的公共流能把弱用户从 c_min 失败中拉回来（c_min_ok：Pmax .25 时 RSMA .679 vs SDMA .483；噪声 4× 时 .900 vs .560；p0 .05 时 .856 vs .656），所以 RSMA 反超/缩小差距。**"RSMA 是否优于 SDMA"在本模型中取决于 c_min 是否绑定与 p_c_frac 是否优化；不能用默认单点下结论。**
4. **算力—通信折中（p0）**：p0 从 .001→.05 时 PSCom-RSMA Σc −54.1%、SDMA −58.8%、NOMA −72.6%，Non-sem 不变；realized p_comp share 从 2.31% 涨到 61.49%。默认 p0=.005 时 ρ 已在 ρ_min=0.25，压缩已达最深；此后加 p0 只能烧掉发射功率，故单调下降（p0=.05 时 Non-sem 2.566e7 已接近 SDMA 3.751e7、RSMA 4.030e7，且只有 Non-sem 的 c_min_ok 保持 1.000）。这支持"算力不是越多越好，ρ 与功率要联合定"的定性结论，但**凹形 Fig.10 在本文参数下没有出现**（§6）。
5. **带宽与噪声的耦合是本轮与 Zhao 定性相反的主因**：`snr_linear` 里 `γ0∝1/B`、噪声按 `n0·B` 进入，所以 B 扫描亚线性、NOMA 近持平；高噪声把弱用户推下 c_min，RSMA 的公共流兜底更有价值（RSMA 优势在高噪声更大，而非 Zhao 的低噪声更大）。写正文时应把这一"本文信道实现细节"讲清楚，否则直接与 Zhao Fig.8/9 对照会误导读者。
6. **Non-semantic 的角色**：p_comp=0、P_tx=P_max 使其 p0 扫描恒平；p0 增大时与 PSCom 的差距从默认 3.32×（RSMA/Non-sem）缩到 1.57×（p0=.05），但仍未超过 RSMA/SDMA；Pmax 4 W 时 RSMA 是 Non-sem 的 3.42×（12.765 vs 3.737）；B=40 时 3.22×；噪声 4× 时 3.32×。→ 语义压缩的增益在本文参数下始终存在（约 3× 量级），但在高 p0 会被计算功耗侵蚀。
7. **DDPG-24k（zero-shot, no repair）**：默认 5.669e7、c_min_ok=0.8797，低于 RSMA/SDMA（配对 p<0.001）、高于 Non-sem/NOMA；p0=.05 时 DDPG 2.861e7，仍高于 Non-sem 2.566e7 但 c_min_ok 只有 .314（reward −1.805，因罚项）；高噪声 4× 时 DDPG 3.374e7 高于 Non-sem 1.507e7、低于 SDMA 4.119e7，c_min_ok .408。它在这轮只是"零样本参考线"：**无 repair** 与解析线的 repair 协议不同，不能据此说"解析解 > DRL"；同 repair 的 DDPG 对照需另跑 `zhao_evalrepair` 类评测。

**统计口径提醒**：n=4 个 eval seed 的均值±seed std（ddof=1）已列；跨线比较用同 seed 配对 t 检验（df=3，未做多重比较校正，探索性）；"显著"仅指名义 p<0.05。n=4 下高噪声 4× 等大方差点不能凭点估计下强结论。

---

## 9. 局限与复现

### 9.1 局限

- **Ref+ 不是全局最优**：`PSCom-RSMA` 用 `ZhaoCoordPolicy`（ρ 网格坐标搜索 2 趟 + 闭式 a，`p_c_frac=0.2` 固定）；它不优化 `p_c_frac`、不做 SCA/波束、ρ 网格离散且端点被动作 clip 到 0.2856/0.9644。因此"SDMA 在部分点高于 Ref+"不等于"RSMA 模型一定差于 SDMA"；只说明"本文这套求解器/参数"下。
- **三个基线是标准特例的显式化**（原文未给公式）；p_c 网格、可行性兜底、Non-sem p_c 网格选择都是本文设定，已在 §1 交代。
- **环境对齐**（§1.2）：为让 p_c=0/1、ρ=1 可执行，基线策略修改 env 实例的映射/属性；Ref+ 与锚点保持原样。若主线程要求"完全不改 env 属性"，则 NOMA/SDMA 只能取被截断的近似（NOMA 只剩 57.25% 公共流），那将不是标准 NOMA/SDMA；本文选择忠实执行定义并透明声明。
- **DDPG 线协议不同**（no repair、4 ckpt、zero-shot、obs 对 p0/B/噪声分布偏移）；只能作参考，不作主对比。
- **第⑤扫描跳过**（§6）；没有 Fig.10 等价图。
- 本轮**没有画图**（按指示留给主线程另派）；所有误差棒数据已备好在 per_seed/summary CSV。

### 9.2 复现命令（在 `E:\Graduation_project\mid-term\code` 下）

```powershell
$env:PYTHONIOENCODING='utf-8'
# 正式（4 seeds × 4 episodes，默认 4 扫描 + DDPG，约 4 分钟）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --tag zhao_zhao_style
# smoke（1 seed × 1 episode）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --seeds 1 --episodes 1 --scans p0 --tag zhao_zhao_style_smoke
# 不跑 DDPG
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --no-ddpg --tag zhao_zhao_style_nod
```

产物路径：`results/zhao_zhao_style/`（正式）、`results/zhao_zhao_style_smoke/`（smoke）。`anchor_check.json` 的 `status` 应为 `PASS`；`run_log.txt` 记录每点每线 Σc/c_min_ok/reward/p_comp%/n。脚本可重入、确定性（无随机策略；DDPG 确定性 select；seed 顺序固定）。

### 9.3 给主线程的后续建议（图件，不在本轮做）

- Fig.6–9 对应图：用 `sweep_{p0,pmax,bandwidth,noise}_summary.csv` 的 `sum_c_mean ± sum_c_seed_std`；横轴 `param_value`；5 条线固定图例顺序 `PSCom-RSMA/PSCom-NOMA/PSCom-SDMA/Non-semantic-RSMA/DDPG-24k`；DDPG 需在图注标"zero-shot, no repair, 4 ckpt"。
- 若做 Fig.10 类图：只能用 `fig10_realized_comp_share_from_p0.csv` 作"p0 诱发的 realized share"诊断图，需注明非独立扫描、且本参数下无凹形；或先标定参数另开实验。
- 正文表述建议把"RSMA 未稳定超过 SDMA"作为本文 V2X/MRT + c_min 口径的发现来写（配 c_min_ok 表），不要写成"复现了 Zhao 的 RSMA>SDMA"。
